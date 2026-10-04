import path from "node:path";

import type { LivePrescanOutcome } from "../prescan/live-prescan.service.js";
import { LivePrescanService } from "../prescan/live-prescan.service.js";
import type { PrescanStreamReport } from "../prescan/stream-score.js";
import { readJson } from "../utils/file.js";
import { LiveChatCollector } from "../youtube/live-chat.collector.js";
import type { LiveChatCollectionReport } from "../youtube/live-chat.combine.js";
import { LiveChatCombiner } from "../youtube/live-chat.combine.js";
import { PollingLiveChatSource } from "../youtube/live-chat.source.js";
import { LiveChatStorage } from "../youtube/live-chat.storage.js";
import type {
  LiveChatDiscoveryInput,
  StreamCollectionResult,
} from "../youtube/live-chat.types.js";
import {
  writeLiveDiscoveryOutputs,
} from "../youtube/live-discovery.output.js";
import { LiveService } from "../youtube/live.service.js";
import type { DiscoveredLivestream, YouTubeFailureKind } from "../youtube/types.js";
import { YouTubeClient } from "../youtube/youtube.client.js";
import {
  ContinuousApiBudget,
  type ApiRequestCounts,
} from "./api-budget.js";

export interface ContinuousDiscoveryResult {
  streams: DiscoveredLivestream[];
  refreshed: boolean;
}

export interface ContinuousPrescanResult extends LivePrescanOutcome {
  scannedVideoIds: string[];
  cachedVideoIds: string[];
  endedVideoIds: string[];
  failedVideoIds: string[];
}

export interface ContinuousCollectionResult {
  results: StreamCollectionResult[];
  messagesAdded: number;
  criticalError?: YouTubeFailureKind;
}

export interface ContinuousPipeline {
  startCycle(): void;
  discover(refresh: boolean): Promise<ContinuousDiscoveryResult>;
  prescan(streams: LiveChatDiscoveryInput[], verbose: boolean): Promise<ContinuousPrescanResult>;
  collect(streams: LiveChatDiscoveryInput[]): Promise<ContinuousCollectionResult>;
  combine(): Promise<LiveChatCollectionReport>;
  cycleApiRequests(): ApiRequestCounts;
  runApiRequests(): ApiRequestCounts;
  lastSuccessfulApiCall(): string | undefined;
  requestShutdown(): void;
}

function isDiscoveredLivestream(value: unknown): value is DiscoveredLivestream {
  if (typeof value !== "object" || value === null) return false;
  const record = value as Record<string, unknown>;
  return typeof record.videoId === "string"
    && typeof record.title === "string"
    && typeof record.channelId === "string"
    && typeof record.channelTitle === "string"
    && typeof record.concurrentViewers === "number"
    && typeof record.discoveredAt === "string";
}

function criticalCollectorError(results: StreamCollectionResult[]): YouTubeFailureKind | undefined {
  for (const result of results) {
    if (["quotaExceeded", "invalidApiKey", "localBudgetExceeded"].includes(result.errorReason ?? "")) {
      return result.errorReason as YouTubeFailureKind;
    }
  }
  return undefined;
}

export class YouTubeContinuousPipeline implements ContinuousPipeline {
  private readonly budget: ContinuousApiBudget;
  private readonly liveService: LiveService;
  private readonly source: PollingLiveChatSource;
  private readonly liveStorage: LiveChatStorage;
  private activeCollector: LiveChatCollector | undefined;
  private shutdownRequested = false;

  constructor(
    private readonly outputRoot: string,
    maximumRequestsPerCycle: number,
    maximumRequestsPerRun: number,
    client: Pick<YouTubeClient, "get"> = new YouTubeClient(),
  ) {
    this.budget = new ContinuousApiBudget(client, maximumRequestsPerCycle, maximumRequestsPerRun);
    this.liveService = new LiveService(this.budget);
    this.source = new PollingLiveChatSource(this.budget);
    this.liveStorage = new LiveChatStorage(outputRoot);
  }

  startCycle(): void {
    this.budget.startCycle();
  }

  async discover(refresh: boolean): Promise<ContinuousDiscoveryResult> {
    if (!refresh) {
      const cached = await this.readDiscoveryCache();
      if (cached) return { streams: cached, refreshed: false };
    }

    const streams = await this.liveService.discoverIndonesianLivestreams();
    await writeLiveDiscoveryOutputs(path.resolve(this.outputRoot), streams);
    return { streams, refreshed: true };
  }

  async prescan(
    streams: LiveChatDiscoveryInput[],
    verbose: boolean,
  ): Promise<ContinuousPrescanResult> {
    const scannedVideoIds: string[] = [];
    const cachedVideoIds: string[] = [];
    const endedVideoIds: string[] = [];
    const failedVideoIds: string[] = [];
    const outcome = await new LivePrescanService(this.source, this.outputRoot).run(
      streams,
      { force: false, verbose },
      {
        onComplete: ({ report }) => scannedVideoIds.push(report.videoId),
        onCached: (report) => cachedVideoIds.push(report.videoId),
        onEnded: (stream) => endedVideoIds.push(stream.videoId),
        onFailed: (stream) => failedVideoIds.push(stream.videoId),
      },
    );
    return {
      ...outcome,
      scannedVideoIds,
      cachedVideoIds,
      endedVideoIds,
      failedVideoIds,
    };
  }

  async collect(streams: LiveChatDiscoveryInput[]): Promise<ContinuousCollectionResult> {
    const before = new Map<string, number>();
    for (const stream of streams) {
      before.set(stream.videoId, (await this.liveStorage.loadMessages(stream.videoId)).length);
    }

    const collector = new LiveChatCollector(this.source, this.liveStorage);
    this.activeCollector = collector;
    if (this.shutdownRequested) collector.requestShutdown();
    try {
      const results = await collector.collect(streams, {
        mode: "monitor",
        force: false,
        resumeCompleted: true,
      });
      const criticalError = criticalCollectorError(results);
      return {
        results,
        messagesAdded: results.reduce(
          (total, result) => total + Math.max(0, result.messagesCollected - (before.get(result.videoId) ?? 0)),
          0,
        ),
        ...(criticalError ? { criticalError } : {}),
      };
    } finally {
      if (this.activeCollector === collector) this.activeCollector = undefined;
    }
  }

  combine(): Promise<LiveChatCollectionReport> {
    return new LiveChatCombiner(this.outputRoot).combine();
  }

  cycleApiRequests(): ApiRequestCounts {
    return this.budget.cycleCounts();
  }

  runApiRequests(): ApiRequestCounts {
    return this.budget.runCounts();
  }

  lastSuccessfulApiCall(): string | undefined {
    return this.budget.lastSuccessfulAt();
  }

  requestShutdown(): void {
    this.shutdownRequested = true;
    this.activeCollector?.requestShutdown();
  }

  private async readDiscoveryCache(): Promise<DiscoveredLivestream[] | undefined> {
    try {
      const value = await readJson<unknown>(
        path.resolve(this.outputRoot, "raw/youtube/discovered-live.json"),
      );
      if (!Array.isArray(value) || !value.every(isDiscoveredLivestream)) return undefined;
      return value;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
      throw error;
    }
  }
}

export function toLiveChatInputs(streams: DiscoveredLivestream[]): LiveChatDiscoveryInput[] {
  return streams.flatMap((stream) => {
    if (!stream.liveChatAvailable || !stream.activeLiveChatId) return [];
    return [{
      videoId: stream.videoId,
      activeLiveChatId: stream.activeLiveChatId,
      title: stream.title,
      channelTitle: stream.channelTitle,
      concurrentViewers: stream.concurrentViewers,
      ...(stream.country ? { country: stream.country } : {}),
    }];
  });
}

export function reportsByVideoId(reports: PrescanStreamReport[]): Map<string, PrescanStreamReport> {
  return new Map(reports.map((report) => [report.videoId, report]));
}
