import path from "node:path";

import { getEnvironment } from "../config/env.js";
import { writeCsv } from "../exporters/csv.exporter.js";
import { readJson, writeJson, writeText } from "../utils/file.js";
import { sleep } from "../utils/sleep.js";
import type {
  LiveChatDiscoveryInput,
  LiveChatSource,
  RawLiveChatMessage,
} from "../youtube/live-chat.types.js";
import { YouTubeRequestError } from "../youtube/types.js";
import {
  analyzePrescanStream,
  rankPrescanReports,
  selectPrescanCandidates,
  youtubeWatchUrl,
  type PrescanAnalysis,
  type PrescanStreamReport,
  type SeverityThresholds,
} from "./stream-score.js";

export interface LivePrescanOptions {
  limit?: number;
  videoId?: string;
  top?: number;
  force: boolean;
  verbose: boolean;
}

export interface LivePrescanSettings {
  targetMessages: number;
  maxDurationMilliseconds: number;
  concurrency: number;
  cacheTtlMilliseconds: number;
  promotionScore: number;
  uncertainScore: number;
  minimumStreamScore: number;
  severity: SeverityThresholds;
}

export interface PrescanProgress {
  completed: string[];
  ended: string[];
  failed: Array<{ videoId: string; reason: string }>;
  lastUpdated: string;
}

export interface LivePrescanObserver {
  onStart?(stream: LiveChatDiscoveryInput, index: number, total: number): void;
  onComplete?(analysis: PrescanAnalysis): void;
  onCached?(report: PrescanStreamReport): void;
  onEnded?(stream: LiveChatDiscoveryInput, reason: string): void;
  onFailed?(stream: LiveChatDiscoveryInput, reason: string): void;
}

export interface LivePrescanOutcome {
  reports: PrescanStreamReport[];
  candidates: PrescanStreamReport[];
  scanned: number;
  cached: number;
  ended: number;
  failed: number;
  messagesSampled: number;
  criticalError?: string;
}

interface SampleResult {
  messages: RawLiveChatMessage[];
  ended: boolean;
}

function defaultSettings(): LivePrescanSettings {
  const environment = getEnvironment();
  return {
    targetMessages: environment.PRESCAN_MESSAGES_PER_LIVE,
    maxDurationMilliseconds: environment.PRESCAN_MAX_DURATION_SECONDS * 1_000,
    concurrency: environment.LIVE_COLLECTION_CONCURRENCY,
    cacheTtlMilliseconds: environment.PRESCAN_CACHE_TTL_MINUTES * 60_000,
    promotionScore: environment.PRESCAN_PROMOTION_SCORE,
    uncertainScore: environment.PRESCAN_UNCERTAIN_SCORE,
    minimumStreamScore: environment.PRESCAN_MIN_STREAM_SCORE,
    severity: {
      medium: environment.PRESCAN_MEDIUM_SCORE,
      high: environment.PRESCAN_HIGH_SCORE,
      veryHigh: environment.PRESCAN_VERY_HIGH_SCORE,
    },
  };
}

export async function sampleLiveChatForPrescan(
  source: LiveChatSource,
  stream: LiveChatDiscoveryInput,
  targetMessages: number,
  maxDurationMilliseconds: number,
  now: () => number = () => Date.now(),
  sleeper: (milliseconds: number) => Promise<void> = sleep,
): Promise<SampleResult> {
  const startedAt = now();
  const messages: RawLiveChatMessage[] = [];
  const seen = new Set<string>();
  let pageToken: string | undefined;

  do {
    const page = await source.fetchPage(stream.videoId, stream.activeLiveChatId, pageToken);
    for (const message of page.messages) {
      if (seen.has(message.messageId)) continue;
      seen.add(message.messageId);
      messages.push(message);
      if (messages.length >= targetMessages) break;
    }
    if (page.offlineAt) return { messages, ended: true };
    pageToken = page.nextPageToken;
    if (messages.length >= targetMessages || !pageToken) break;
    const remaining = maxDurationMilliseconds - (now() - startedAt);
    if (remaining <= 0) break;
    await sleeper(Math.min(page.pollingIntervalMillis, remaining));
  } while (now() - startedAt < maxDurationMilliseconds);

  return { messages, ended: false };
}

export class LivePrescanService {
  private progressWrite: Promise<void> = Promise.resolve();
  private stopped = false;

  constructor(
    private readonly source: LiveChatSource,
    private readonly outputRoot: string,
    private readonly settings: LivePrescanSettings = defaultSettings(),
    private readonly now: () => number = () => Date.now(),
    private readonly sleeper: (milliseconds: number) => Promise<void> = sleep,
  ) {
    if (settings.uncertainScore > settings.promotionScore) {
      throw new Error("PRESCAN_UNCERTAIN_SCORE must not exceed PRESCAN_PROMOTION_SCORE.");
    }
    if (!(settings.severity.medium <= settings.severity.high
      && settings.severity.high <= settings.severity.veryHigh)) {
      throw new Error("Prescan severity thresholds must be ordered MEDIUM <= HIGH <= VERY_HIGH.");
    }
  }

  async run(
    streams: LiveChatDiscoveryInput[],
    options: LivePrescanOptions,
    observer: LivePrescanObserver = {},
  ): Promise<LivePrescanOutcome> {
    const root = path.resolve(this.outputRoot);
    const progressPath = path.join(root, "prescan/progress.json");
    const progress = await readJson<PrescanProgress>(progressPath, {
      completed: [],
      ended: [],
      failed: [],
      lastUpdated: new Date(this.now()).toISOString(),
    });
    const selected = this.selectStreams(streams, options);
    const queue = [...selected];
    const reports: PrescanStreamReport[] = [];
    let scanned = 0;
    let cached = 0;
    let ended = 0;
    let failed = 0;
    let nextIndex = 0;
    let criticalError: string | undefined;

    const worker = async (): Promise<void> => {
      while (!this.stopped) {
        const stream = queue.shift();
        if (!stream) return;
        const index = nextIndex;
        nextIndex += 1;
        const reportPath = path.join(root, "prescan/live", `${stream.videoId}.json`);
        if (!options.force) {
          const cachedReport = await this.freshReport(reportPath);
          if (cachedReport) {
            reports.push(cachedReport);
            cached += 1;
            observer.onCached?.(cachedReport);
            continue;
          }
          if (progress.ended.includes(stream.videoId)) {
            ended += 1;
            observer.onEnded?.(stream, "cached-ended");
            continue;
          }
        }

        observer.onStart?.(stream, index + 1, selected.length);
        try {
          const sample = await sampleLiveChatForPrescan(
            this.source,
            stream,
            this.settings.targetMessages,
            this.settings.maxDurationMilliseconds,
            this.now,
            this.sleeper,
          );
          if (sample.ended) {
            ended += 1;
            await this.updateProgress(progress, progressPath, stream.videoId, "ENDED");
            observer.onEnded?.(stream, "offlineAt");
            continue;
          }
          const analysis = analyzePrescanStream(
            stream,
            sample.messages,
            { promotion: this.settings.promotionScore, uncertain: this.settings.uncertainScore },
            this.settings.severity,
            new Date(this.now()).toISOString(),
          );
          reports.push(analysis.report);
          scanned += 1;
          await writeJson(reportPath, analysis.report);
          await this.updateProgress(progress, progressPath, stream.videoId, "COMPLETED");
          observer.onComplete?.(analysis);
        } catch (error) {
          const reason = error instanceof YouTubeRequestError ? error.kind : error instanceof Error ? error.message : String(error);
          const isEnded = error instanceof YouTubeRequestError
            && ["liveChatEnded", "liveChatNotFound", "liveChatDisabled", "videoNotFound"].includes(error.kind);
          if (isEnded) {
            ended += 1;
            await this.updateProgress(progress, progressPath, stream.videoId, "ENDED");
            observer.onEnded?.(stream, reason);
          } else {
            failed += 1;
            await this.updateProgress(progress, progressPath, stream.videoId, "FAILED", reason);
            observer.onFailed?.(stream, reason);
          }
          if (error instanceof YouTubeRequestError
            && ["quotaExceeded", "invalidApiKey", "localBudgetExceeded"].includes(error.kind)) {
            criticalError = error.kind;
            this.stopped = true;
          }
        }
      }
    };

    await Promise.all(Array.from(
      { length: Math.min(this.settings.concurrency, selected.length) },
      worker,
    ));
    await this.progressWrite;
    const ranking = rankPrescanReports(reports);
    const candidates = selectPrescanCandidates(
      ranking,
      this.settings.minimumStreamScore,
      options.top,
    );
    await this.writeGlobalOutputs(root, ranking, candidates);
    return {
      reports: ranking,
      candidates,
      scanned,
      cached,
      ended,
      failed,
      messagesSampled: ranking.reduce((total, report) => total + report.sampleSize, 0),
      ...(criticalError ? { criticalError } : {}),
    };
  }

  private selectStreams(
    streams: LiveChatDiscoveryInput[],
    options: LivePrescanOptions,
  ): LiveChatDiscoveryInput[] {
    let selected = [...new Map(streams.map((stream) => [stream.videoId, stream])).values()];
    const invalid = selected.find((stream) => !/^[A-Za-z0-9_-]{6,20}$/u.test(stream.videoId));
    if (invalid) throw new Error(`Unsafe or invalid YouTube video ID: ${invalid.videoId}`);
    if (options.videoId) {
      selected = selected.filter((stream) => stream.videoId === options.videoId);
      if (selected.length === 0) throw new Error(`Video ${options.videoId} is not present in live-with-chat.json.`);
    }
    return options.limit === undefined ? selected : selected.slice(0, options.limit);
  }

  private async freshReport(filePath: string): Promise<PrescanStreamReport | undefined> {
    try {
      const stored = await readJson<PrescanStreamReport>(filePath);
      const youtubeUrl = youtubeWatchUrl(stored.videoId);
      const report = stored.youtubeUrl === youtubeUrl ? stored : { ...stored, youtubeUrl };
      if (report !== stored) await writeJson(filePath, report);
      const age = this.now() - Date.parse(report.scannedAt);
      return Number.isFinite(age) && age >= 0 && age <= this.settings.cacheTtlMilliseconds
        ? report
        : undefined;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
      throw error;
    }
  }

  private async updateProgress(
    progress: PrescanProgress,
    progressPath: string,
    videoId: string,
    status: "COMPLETED" | "ENDED" | "FAILED",
    reason?: string,
  ): Promise<void> {
    progress.completed = progress.completed.filter((id) => id !== videoId);
    progress.ended = progress.ended.filter((id) => id !== videoId);
    progress.failed = progress.failed.filter((item) => item.videoId !== videoId);
    if (status === "COMPLETED") progress.completed.push(videoId);
    else if (status === "ENDED") progress.ended.push(videoId);
    else progress.failed.push({ videoId, reason: reason ?? "unknown" });
    progress.lastUpdated = new Date(this.now()).toISOString();
    const snapshot: PrescanProgress = {
      completed: [...progress.completed],
      ended: [...progress.ended],
      failed: progress.failed.map((item) => ({ ...item })),
      lastUpdated: progress.lastUpdated,
    };
    this.progressWrite = this.progressWrite.then(() => writeJson(progressPath, snapshot));
    await this.progressWrite;
  }

  private async writeGlobalOutputs(
    root: string,
    ranking: PrescanStreamReport[],
    candidates: PrescanStreamReport[],
  ): Promise<void> {
    const rankedJson = ranking.map((report, index) => ({ rank: index + 1, ...report }));
    await Promise.all([
      writeJson(path.join(root, "reports/live-judol-ranking.json"), rankedJson),
      writeCsv(
        path.join(root, "reports/live-judol-ranking.csv"),
        [
          "rank",
          "videoId",
          "youtubeUrl",
          "title",
          "channelTitle",
          "concurrentViewers",
          "sampleSize",
          "promotionCount",
          "promotionRate",
          "highConfidencePromotionCount",
          "suspiciousUrlCount",
          "repeatedSpamClusters",
          "judolScore",
          "severity",
        ],
        rankedJson,
      ),
      writeText(
        path.join(root, "input/top-live-candidates.txt"),
        candidates.map((report) => report.videoId).join("\n") + (candidates.length > 0 ? "\n" : ""),
      ),
      writeJson(
        path.join(root, "input/top-live-candidates.json"),
        candidates.map((report) => ({
          videoId: report.videoId,
          youtubeUrl: report.youtubeUrl,
          title: report.title,
          channelTitle: report.channelTitle,
          concurrentViewers: report.concurrentViewers,
          judolScore: report.judolScore,
          severity: report.severity,
        })),
      ),
    ]);
  }
}
