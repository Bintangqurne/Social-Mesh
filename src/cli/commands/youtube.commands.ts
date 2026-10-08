import path from "node:path";

import { getEnvironment } from "../../config/env.js";
import { readJson, readNonEmptyLines, writeJson } from "../../utils/file.js";
import { logger } from "../../utils/logger.js";
import { ChannelProfileService } from "../../youtube/channel-profile.service.js";
import { CollectorService } from "../../youtube/collector.service.js";
import { CommentService } from "../../youtube/comment.service.js";
import { DiscoveryService } from "../../youtube/discovery.service.js";
import { LiveChatCollector, type LiveChatCollectorObserver } from "../../youtube/live-chat.collector.js";
import { LiveChatCombiner } from "../../youtube/live-chat.combine.js";
import { PollingLiveChatSource } from "../../youtube/live-chat.source.js";
import { LiveChatStorage } from "../../youtube/live-chat.storage.js";
import type {
  LiveChatDiscoveryInput,
  LiveCollectionOptions,
  StreamCollectionResult,
} from "../../youtube/live-chat.types.js";
import type { VideoCollectionOptions } from "../../youtube/types.js";
import {
  LiveService,
  type LiveDiscoveryObserver,
} from "../../youtube/live.service.js";
import type { DiscoveredLivestream } from "../../youtube/types.js";
import { YouTubeRequestError } from "../../youtube/types.js";
import { VideoService } from "../../youtube/video.service.js";
import { YouTubeClient } from "../../youtube/youtube.client.js";
import {
  readLiveDiscoveryInput,
  writeLiveDiscoveryOutputs,
} from "../../youtube/live-discovery.output.js";
import {
  LivePrescanService,
  type LivePrescanObserver,
  type LivePrescanOptions,
} from "../../prescan/live-prescan.service.js";

export class YouTubeCommands {
  private static readonly LIVE_CACHE_MAX_AGE_MS = 15 * 60 * 1_000;

  constructor(
    private readonly client: Pick<YouTubeClient, "get" | "getRequestCount"> = new YouTubeClient(),
  ) {}

  async discoverVideos(): Promise<void> {
    const records = await new DiscoveryService(this.client).discoverPopularIndonesia();
    const output = path.resolve(getEnvironment().OUTPUT_DIR, "raw/youtube/discovered-videos.json");
    await writeJson(output, records);
    logger.info(`Discovered ${records.length} popular Indonesian videos -> ${output}`);
    this.printQuota();
  }

  async discoverLive(force = false): Promise<void> {
    const root = path.resolve(getEnvironment().OUTPUT_DIR);
    const discoveredPath = path.join(root, "raw/youtube/discovered-live.json");
    logger.info("YouTube Indonesia Live Discovery\n");

    let records = force ? undefined : await this.readFreshLiveCache(discoveredPath);
    if (records) {
      logger.info(`Using fresh discovery cache from ${records[0]?.discoveredAt ?? discoveredPath}.`);
    } else {
      logger.info("Searching:");
      records = await new LiveService(this.client).discoverIndonesianLivestreams(
        this.liveDiscoveryObserver(),
      );
    }

    const outputs = await writeLiveDiscoveryOutputs(root, records);
    this.printLiveSummary(records, outputs.withChat.length, outputs.paths);
    this.printQuota();
  }

  async collectVideos(options: VideoCollectionOptions): Promise<void> {
    const collector = new CollectorService(
      new CommentService(this.client),
      new VideoService(this.client),
      new ChannelProfileService(this.client),
    );
    await collector.collectFromInput(options);
    this.printQuota();
  }

  async collectLive(options: LiveCollectionOptions): Promise<void> {
    const root = path.resolve(getEnvironment().OUTPUT_DIR);
    const inputPath = path.join(root, "raw/youtube/live-with-chat.json");
    let streams = await readLiveDiscoveryInput(inputPath);
    if (options.inputPath) {
      const customInputPath = path.resolve(options.inputPath);
      if (path.extname(customInputPath).toLowerCase() === ".json") {
        streams = await this.readLiveChatCandidates(customInputPath);
      } else {
        const ids = await readNonEmptyLines(customInputPath);
        const byId = new Map(streams.map((stream) => [stream.videoId, stream]));
        const missing = ids.filter((id) => !byId.has(id));
        if (missing.length > 0) logger.warn(`${missing.length} input video ID(s) are absent from live-with-chat.json.`);
        streams = ids.flatMap((id) => {
          const stream = byId.get(id);
          return stream ? [stream] : [];
        });
      }
      if (streams.length === 0) throw new Error(`No discovered livestream matched ${customInputPath}.`);
    }

    const storage = new LiveChatStorage(root);
    const collector = new LiveChatCollector(new PollingLiveChatSource(this.client), storage);
    let signalReceived: NodeJS.Signals | undefined;
    const shutdown = (signal: NodeJS.Signals): void => {
      signalReceived = signal;
      logger.warn(`\n${signal} received. Finishing current requests and saving checkpoints...`);
      collector.requestShutdown();
    };
    const onSigint = (): void => shutdown("SIGINT");
    const onSigterm = (): void => shutdown("SIGTERM");
    process.once("SIGINT", onSigint);
    process.once("SIGTERM", onSigterm);

    logger.info("YouTube Live Chat Collector\n");
    logger.info(`Mode: ${options.mode}`);
    logger.info(`Streams available: ${streams.length}\n`);
    let results: StreamCollectionResult[] = [];
    try {
      results = await collector.collect(streams, options, this.liveCollectorObserver(storage));
    } finally {
      process.off("SIGINT", onSigint);
      process.off("SIGTERM", onSigterm);
    }
    const textMessages = results.reduce((total, result) => total + result.textMessages, 0);
    logger.info("\nCollection summary:");
    logger.info(`Streams processed: ${results.length}`);
    logger.info(`Messages collected: ${results.reduce((total, result) => total + result.messagesCollected, 0)}`);
    logger.info(`Unique text messages: ${textMessages}`);
    logger.info(`Failed streams: ${results.filter((result) => result.status === "FAILED").length}`);
    logger.info(`Ended streams: ${results.filter((result) => result.status === "ENDED").length}`);
    this.printQuota();
    if (signalReceived) process.exitCode = signalReceived === "SIGINT" ? 130 : 143;
  }

  async prescanLive(options: LivePrescanOptions): Promise<void> {
    const root = path.resolve(getEnvironment().OUTPUT_DIR);
    const inputPath = path.join(root, "raw/youtube/live-with-chat.json");
    const streams = await readLiveDiscoveryInput(inputPath);
    const service = new LivePrescanService(new PollingLiveChatSource(this.client), root);
    logger.info("YouTube Judol Live Pre-Scan\n");
    logger.info(`Streams available: ${streams.length}`);
    logger.info(`Sample target: ${getEnvironment().PRESCAN_MESSAGES_PER_LIVE} messages\n`);
    const outcome = await service.run(streams, options, this.livePrescanObserver(options.verbose));
    const severities = new Map<string, number>();
    for (const report of outcome.reports) {
      severities.set(report.severity, (severities.get(report.severity) ?? 0) + 1);
    }
    logger.info("\n====================================\n");
    logger.info("PRESCAN COMPLETE\n");
    logger.info(`Streams scanned:      ${outcome.scanned}`);
    logger.info(`Cached:               ${outcome.cached}`);
    logger.info(`Ended:                ${outcome.ended}`);
    logger.info(`Failed:               ${outcome.failed}`);
    logger.info(`Messages sampled:     ${outcome.messagesSampled}`);
    for (const severity of ["VERY_HIGH", "HIGH", "MEDIUM", "LOW"]) {
      logger.info(`${severity.padEnd(22)}${severities.get(severity) ?? 0}`);
    }
    logger.info(`Top candidates:       ${outcome.candidates.length}`);
    const signalCounts = new Map<string, number>();
    for (const report of outcome.reports) {
      for (const item of report.topSignals) {
        signalCounts.set(item.signal, (signalCounts.get(item.signal) ?? 0) + item.count);
      }
    }
    const topSignals = [...signalCounts.entries()].sort((left, right) => right[1] - left[1]).slice(0, 5);
    if (topSignals.length > 0) {
      logger.info("\nTop detected signals:");
      for (const [signal, count] of topSignals) logger.info(`${signal}: ${count}`);
    }
    logger.info("\nOutput:");
    logger.info(path.join(root, "reports/live-judol-ranking.csv"));
    logger.info(path.join(root, "reports/live-judol-ranking.json"));
    logger.info(path.join(root, "input/top-live-candidates.txt"));
    this.printQuota();
  }

  async combineLive(): Promise<void> {
    const report = await new LiveChatCombiner(getEnvironment().OUTPUT_DIR).combine();
    logger.info(`Combined ${report.uniqueMessages} unique live-chat messages.`);
    logger.info(`Text-message events: ${report.textMessages}`);
    logger.info(`Report: ${path.resolve(getEnvironment().OUTPUT_DIR, "reports/live-chat-collection.json")}`);
  }

  printQuota(): void {
    logger.info(`Estimated YouTube requests in current run: ${this.client.getRequestCount()}`);
  }

  private liveDiscoveryObserver(): LiveDiscoveryObserver {
    return {
      onSearchStart: (query, index, total) => logger.info(`[${index}/${total}] ${query}`),
      onSearchResult: (_query, found) => logger.info(`Found: ${found}\n`),
      onSearchError: (query, error) => logger.warn(`Search failed for "${query}": ${this.errorMessage(error)}\n`),
      onSearchComplete: (unique) => logger.info(`Unique livestreams: ${unique}\n\nFetching livestream details...`),
      onVideoBatch: (index, total) => logger.info(`Batch ${index}/${total}`),
      onVideoBatchError: (index, error) => logger.warn(`Video batch ${index} failed: ${this.errorMessage(error)}`),
      onChannelBatchError: (index, error) => logger.warn(`Channel batch ${index} skipped: ${this.errorMessage(error)}`),
    };
  }

  private async readFreshLiveCache(filePath: string): Promise<DiscoveredLivestream[] | undefined> {
    try {
      const value = await readJson<unknown>(filePath);
      if (!Array.isArray(value) || value.length === 0) return undefined;
      const records = value.filter(
        (item): item is DiscoveredLivestream => typeof item === "object"
          && item !== null
          && typeof (item as { videoId?: unknown }).videoId === "string"
          && typeof (item as { discoveredAt?: unknown }).discoveredAt === "string",
      );
      if (records.length !== value.length) return undefined;
      const age = Date.now() - Date.parse(records[0]?.discoveredAt ?? "");
      return Number.isFinite(age) && age >= 0 && age <= YouTubeCommands.LIVE_CACHE_MAX_AGE_MS
        ? records
        : undefined;
    } catch {
      return undefined;
    }
  }

  private async readLiveChatCandidates(filePath: string): Promise<LiveChatDiscoveryInput[]> {
    const value = await readJson<unknown>(filePath);
    const records = Array.isArray(value)
      ? value
      : typeof value === "object" && value !== null && Array.isArray((value as { videos?: unknown }).videos)
        ? (value as { videos: unknown[] }).videos
        : undefined;
    if (!records) throw new Error(`Expected a JSON array or { videos: [] } in ${filePath}.`);
    const candidates = records.flatMap((record): LiveChatDiscoveryInput[] => {
      if (typeof record !== "object" || record === null) return [];
      const item = record as Record<string, unknown>;
      if (typeof item.videoId !== "string" || typeof item.activeLiveChatId !== "string") return [];
      return [{
        videoId: item.videoId,
        activeLiveChatId: item.activeLiveChatId,
        title: typeof item.title === "string" ? item.title : "",
        channelTitle: typeof item.channelName === "string" ? item.channelName : "",
        concurrentViewers: 0,
      }];
    });
    logger.info(`Live-chat candidates with an active chat ID: ${candidates.length}`);
    return candidates;
  }

  private printLiveSummary(
    records: DiscoveredLivestream[],
    withChatCount: number,
    paths: { discovered: string; csv: string; withChat: string; ids: string },
  ): void {
    logger.info("\nDiscovery complete.\n");
    logger.info(`Streams found:       ${records.length}`);
    logger.info(`With active chat:    ${withChatCount}`);
    logger.info(`Indonesian channel:  ${records.filter((record) => record.isIndonesianChannel).length}`);
    logger.info(`Unknown country:     ${records.filter((record) => record.isIndonesianChannel === null).length}`);
    if (records.length > 0) {
      logger.info("\nTop streams:\n");
      for (const [index, record] of records.slice(0, 5).entries()) {
        const title = record.title.replace(/\s+/gu, " ").slice(0, 90);
        logger.info(`${index + 1}. ${record.concurrentViewers.toLocaleString("en-US")} viewers | ${record.channelTitle} | ${title}`);
      }
    }
    logger.info("\nOutput:");
    logger.info(paths.discovered);
    logger.info(paths.csv);
    logger.info(paths.withChat);
    logger.info(paths.ids);
  }

  private errorMessage(error: unknown): string {
    if (error instanceof YouTubeRequestError) return `${error.kind}: ${error.message}`;
    return error instanceof Error ? error.message : String(error);
  }

  private liveCollectorObserver(storage: LiveChatStorage): LiveChatCollectorObserver {
    return {
      onStreamStart: (stream, index, total) => {
        logger.info(`\n[${index}/${total}]`);
        logger.info(`Channel: ${stream.channelTitle}`);
        logger.info(`Video: ${stream.videoId}`);
        logger.info(`Viewers at discovery: ${stream.concurrentViewers.toLocaleString("en-US")}`);
      },
      onStreamComplete: (stream, result) => {
        logger.info(`Messages retrieved: ${result.messagesCollected}`);
        logger.info(`Text messages: ${result.textMessages}`);
        logger.info(`Status: ${result.status}${result.endReason ? ` (${result.endReason})` : ""}`);
        logger.info(`Saved: ${path.join(storage.streamDirectory(stream.videoId), "messages.csv")}`);
      },
      onStreamSkipped: (stream, status) => {
        logger.info(`Skipping ${stream.videoId}: checkpoint status ${status}.`);
      },
    };
  }

  private livePrescanObserver(verbose: boolean): LivePrescanObserver {
    let examplesPrinted = 0;
    return {
      onStart: (stream, index, total) => logger.info(`\n[${index}/${total}]\n${stream.channelTitle}`),
      onCached: (report) => logger.info(`Cached ${report.videoId}: score ${report.judolScore} (${report.severity})`),
      onComplete: (analysis) => {
        const report = analysis.report;
        logger.info(`Sample: ${report.sampleSize}`);
        logger.info(`Promotion: ${report.promotionCount}`);
        logger.info(`Discussion: ${report.discussionCount}`);
        logger.info(`Uncertain: ${report.uncertainCount}`);
        logger.info(`Promotion rate: ${(report.promotionRate * 100).toFixed(1)}%`);
        logger.info(`Repeated spam: ${report.repeatedSpamMessages} messages`);
        logger.info(`Suspicious URLs: ${report.suspiciousUrlCount}`);
        logger.info(`Judol score: ${report.judolScore}`);
        logger.info(`Severity: ${report.severity}`);
        if (verbose) {
          for (const example of analysis.examples) {
            if (examplesPrinted >= 5) break;
            examplesPrinted += 1;
            logger.info(`\n[JUDOL_PROMOTION] score=${example.detection.score}`);
            logger.info(`Matched: ${example.detection.matchedSignals.join(", ")}`);
            logger.info(`Example: ${example.text.replace(/\s+/gu, " ").slice(0, 200)}`);
          }
        }
      },
      onEnded: (stream, reason) => logger.warn(`${stream.videoId} ended: ${reason}`),
      onFailed: (stream, reason) => logger.warn(`${stream.videoId} failed: ${reason}`),
    };
  }

}
