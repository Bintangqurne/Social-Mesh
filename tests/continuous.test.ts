import { mkdtemp, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import { describe, expect, it } from "vitest";

import { ContinuousApiBudget } from "../src/continuous/api-budget.js";
import type {
  ContinuousCollectionResult,
  ContinuousDiscoveryResult,
  ContinuousPipeline,
  ContinuousPrescanResult,
} from "../src/continuous/continuous.pipeline.js";
import {
  ContinuousRunner,
  mergeDiscoveredStreams,
  selectContinuousCandidates,
  type ContinuousRunnerSettings,
} from "../src/continuous/continuous-runner.js";
import { ContinuousStorage } from "../src/continuous/continuous.storage.js";
import type { ContinuousSeenVideo } from "../src/continuous/continuous.types.js";
import type { PrescanStreamReport } from "../src/prescan/stream-score.js";
import type { LiveChatCollectionReport } from "../src/youtube/live-chat.combine.js";
import type { DiscoveredLivestream } from "../src/youtube/types.js";

const settings: ContinuousRunnerSettings = {
  discoveryIntervalMilliseconds: 15 * 60_000,
  cycleIntervalMilliseconds: 15 * 60_000,
  topCandidates: 2,
  collectMediumRisk: false,
  minimumStreamScore: 50,
  mediumRiskScore: 20,
  maximumApiRequestsPerRun: 50,
};

function stream(videoId = "live-video"): DiscoveredLivestream {
  return {
    videoId,
    title: "Live Indonesia",
    channelId: "channel-id",
    channelTitle: "Channel",
    publishedAt: "2026-01-01T00:00:00Z",
    concurrentViewers: 100,
    viewCount: 1_000,
    commentCount: 20,
    activeLiveChatId: "active-chat",
    liveChatAvailable: true,
    country: "ID",
    isIndonesianChannel: true,
    discoveredFrom: ["query"],
    discoveredAt: "2026-01-01T00:00:00Z",
  };
}

function report(videoId = "live-video", judolScore = 90): PrescanStreamReport {
  return {
    videoId,
    youtubeUrl: `https://www.youtube.com/watch?v=${videoId}`,
    title: videoId,
    channelTitle: "Channel",
    concurrentViewers: 100,
    sampleSize: 20,
    promotionCount: 10,
    discussionCount: 0,
    uncertainCount: 0,
    nonJudolCount: 10,
    promotionRate: 0.5,
    discussionRate: 0,
    uncertainRate: 0,
    highConfidencePromotionCount: 5,
    messagesWithUrl: 5,
    suspiciousUrlCount: 5,
    repeatedSpamMessages: 3,
    repeatedSpamClusters: 1,
    uniqueJudolSignals: 5,
    topSignals: [],
    topSuspiciousTerms: [],
    judolScore,
    severity: "VERY_HIGH",
    scannedAt: "2026-01-01T00:00:00Z",
  };
}

function emptyPrescan(): ContinuousPrescanResult {
  return {
    reports: [],
    candidates: [],
    scanned: 0,
    cached: 0,
    ended: 0,
    failed: 0,
    messagesSampled: 0,
    scannedVideoIds: [],
    cachedVideoIds: [],
    endedVideoIds: [],
    failedVideoIds: [],
  };
}

class FakePipeline implements ContinuousPipeline {
  starts = 0;
  collected = 0;
  shutdown = false;

  constructor(
    private readonly discovery: ContinuousDiscoveryResult = { streams: [stream()], refreshed: true },
    private readonly prescanResult: ContinuousPrescanResult = {
      ...emptyPrescan(),
      reports: [report()],
      candidates: [report()],
      scanned: 1,
      messagesSampled: 20,
      scannedVideoIds: ["live-video"],
    },
  ) {}

  startCycle(): void { this.starts += 1; }
  async discover(): Promise<ContinuousDiscoveryResult> { return this.discovery; }
  async prescan(): Promise<ContinuousPrescanResult> {
    return this.prescanResult;
  }
  async collect(): Promise<ContinuousCollectionResult> {
    this.collected += 1;
    return {
      results: [{
        videoId: "live-video",
        status: "COMPLETED",
        messagesCollected: 3,
        textMessages: 3,
      }],
      messagesAdded: 3,
    };
  }
  async combine(): Promise<LiveChatCollectionReport> {
    return {
      streamsProcessed: this.collected,
      streamsCompleted: this.collected,
      streamsEnded: 0,
      streamsFailed: 0,
      totalMessages: this.collected * 3,
      textMessages: this.collected * 3,
      uniqueMessages: this.collected * 3,
      averageMessagesPerStream: this.collected * 3,
      topStreams: [],
      collectedAt: "2026-01-01T00:00:00Z",
    };
  }
  cycleApiRequests() { return { searchRequests: 1, videoDetailRequests: 1, channelRequests: 0, liveChatRequests: 1, otherRequests: 0, total: 3 }; }
  runApiRequests() { return this.cycleApiRequests(); }
  lastSuccessfulApiCall(): string | undefined { return "2026-01-01T00:00:00Z"; }
  requestShutdown(): void { this.shutdown = true; }
}

function runtime() {
  let current = Date.parse("2026-01-01T00:00:00Z");
  return {
    now: () => current,
    sleep: async (milliseconds: number) => { current += milliseconds; },
    info: () => {},
    warn: () => {},
  };
}

describe("continuous runner", () => {
  it("counts API requests by category and enforces local cycle/run guards", async () => {
    const client = { get: async <T>() => ({ ok: true }) as T };
    const budget = new ContinuousApiBudget(client, 2, 3);
    await budget.get("search", {});
    await budget.get("videos", {});
    expect(budget.cycleCounts()).toMatchObject({ searchRequests: 1, videoDetailRequests: 1, total: 2 });
    await expect(budget.get("liveChat/messages", {})).rejects.toMatchObject({ kind: "localBudgetExceeded" });
    budget.startCycle();
    await budget.get("channels", {});
    await expect(budget.get("channels", {})).rejects.toMatchObject({ kind: "localBudgetExceeded" });
    expect(budget.runCounts()).toMatchObject({ channelRequests: 1, total: 3 });
  });

  it("merges discovery records by video ID while preserving first seen time", () => {
    const first = mergeDiscoveredStreams({}, [stream()], "2026-01-01T00:00:00Z", true).registry;
    const merged = mergeDiscoveredStreams(first, [{ ...stream(), title: "Updated", concurrentViewers: 300 }], "2026-01-01T01:00:00Z", true);
    expect(Object.keys(merged.registry)).toEqual(["live-video"]);
    expect(merged.registry["live-video"]).toMatchObject({
      firstSeenAt: "2026-01-01T00:00:00Z",
      lastSeenAt: "2026-01-01T01:00:00Z",
      title: "Updated",
      concurrentViewers: 300,
      youtubeUrl: "https://www.youtube.com/watch?v=live-video",
    });
  });

  it("selects only eligible high-risk streams in deterministic priority order", () => {
    const registry: Record<string, ContinuousSeenVideo> = {
      aaaaaa: { videoId: "aaaaaa", youtubeUrl: "https://www.youtube.com/watch?v=aaaaaa", title: "a", channelId: "a", channelTitle: "a", concurrentViewers: 1, firstSeenAt: "2026-01-01T00:00:00Z", lastSeenAt: "2026-01-01T00:00:00Z", prescanCount: 0, collectionCount: 0, messagesCollected: 20, status: "ACTIVE" },
      bbbbbb: { videoId: "bbbbbb", youtubeUrl: "https://www.youtube.com/watch?v=bbbbbb", title: "b", channelId: "b", channelTitle: "b", concurrentViewers: 1, firstSeenAt: "2026-01-02T00:00:00Z", lastSeenAt: "2026-01-02T00:00:00Z", prescanCount: 0, collectionCount: 0, messagesCollected: 2, status: "ACTIVE" },
      cccccc: { videoId: "cccccc", youtubeUrl: "https://www.youtube.com/watch?v=cccccc", title: "c", channelId: "c", channelTitle: "c", concurrentViewers: 1, firstSeenAt: "2026-01-03T00:00:00Z", lastSeenAt: "2026-01-03T00:00:00Z", prescanCount: 0, collectionCount: 0, messagesCollected: 0, status: "ENDED" },
    };
    const selected = selectContinuousCandidates(
      [report("aaaaaa", 80), report("bbbbbb", 80), report("cccccc", 99), report("missing", 99), report("low", 49)],
      registry,
      settings,
    );
    expect(selected.map((item) => item.videoId)).toEqual(["bbbbbb", "aaaaaa"]);
  });

  it("writes one bounded cycle's state, reports, and human-readable links", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "judol-continuous-"));
    const pipeline = new FakePipeline();
    const runner = new ContinuousRunner(pipeline, new ContinuousStorage(path.join(root, "data")), settings, runtime());
    await expect(runner.run({ cycles: 1, verbose: false })).resolves.toMatchObject({
      cycleNumber: 1,
      status: "STOPPED",
      totalUniqueMessages: 3,
    });
    const cycle = JSON.parse(await readFile(path.join(root, "data/reports/continuous/cycle-0001.json"), "utf8")) as { candidateStreams: Array<{ youtubeUrl: string }>; uniqueMessagesAdded: number };
    const links = await readFile(path.join(root, "data/reports/youtube-live-links.csv"), "utf8");
    const health = JSON.parse(await readFile(path.join(root, "data/state/health.json"), "utf8")) as { lastSuccessfulApiCall: string };
    expect(cycle.candidateStreams[0]?.youtubeUrl).toBe("https://www.youtube.com/watch?v=live-video");
    expect(cycle.uniqueMessagesAdded).toBe(3);
    expect(links).toContain("https://www.youtube.com/watch?v=live-video");
    expect(health.lastSuccessfulApiCall).toBe("2026-01-01T00:00:00Z");
  });

  it("does not fabricate candidates or recollect streams marked ended", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "judol-continuous-"));
    const ended = { ...emptyPrescan(), ended: 1, endedVideoIds: ["live-video"] };
    const pipeline = new FakePipeline({ streams: [stream()], refreshed: true }, ended);
    const runner = new ContinuousRunner(pipeline, new ContinuousStorage(path.join(root, "data")), settings, runtime());
    await runner.run({ cycles: 1, verbose: false });
    expect(pipeline.collected).toBe(0);
    const state = JSON.parse(await readFile(path.join(root, "data/state/continuous-seen-videos.json"), "utf8")) as Record<string, { status: string }>;
    expect(state["live-video"]?.status).toBe("ENDED");
  });
});
