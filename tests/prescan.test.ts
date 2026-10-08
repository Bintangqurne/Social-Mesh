import { mkdtemp, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import { describe, expect, it } from "vitest";

import { detectJudolMessage } from "../src/detector/judol-detector.js";
import { extractSuspiciousTerms, extractUrls } from "../src/detector/judol-signals.js";
import { LivePrescanService, type LivePrescanSettings } from "../src/prescan/live-prescan.service.js";
import {
  analyzePrescanStream,
  rankPrescanReports,
  selectPrescanCandidates,
  severityForScore,
  type PrescanStreamReport,
} from "../src/prescan/stream-score.js";
import { clusterExactNormalizedSpam } from "../src/processing/spam-clustering.js";
import type {
  LiveChatDiscoveryInput,
  LiveChatPage,
  LiveChatSource,
  RawLiveChatMessage,
} from "../src/youtube/live-chat.types.js";
import { YouTubeRequestError } from "../src/youtube/types.js";

const stream: LiveChatDiscoveryInput = {
  videoId: "video01",
  activeLiveChatId: "chat-01",
  title: "Live",
  channelTitle: "Channel",
  concurrentViewers: 100,
};

function message(id: string, text: string): RawLiveChatMessage {
  return {
    messageId: id,
    videoId: stream.videoId,
    liveChatId: stream.activeLiveChatId,
    text,
    publishedAt: "2026-01-01T00:00:00Z",
    messageType: "textMessageEvent",
    collectedAt: "2026-01-01T00:00:01Z",
  };
}

function report(videoId: string, judolScore: number, promotionRate: number): PrescanStreamReport {
  return {
    videoId,
    youtubeUrl: `https://www.youtube.com/watch?v=${videoId}`,
    title: videoId,
    channelTitle: "Channel",
    concurrentViewers: 1,
    sampleSize: 1,
    promotionCount: 0,
    discussionCount: 0,
    uncertainCount: 0,
    nonJudolCount: 1,
    promotionRate,
    discussionRate: 0,
    uncertainRate: 0,
    highConfidencePromotionCount: 0,
    messagesWithUrl: 0,
    suspiciousUrlCount: 0,
    repeatedSpamMessages: 0,
    repeatedSpamClusters: 0,
    uniqueJudolSignals: 0,
    topSignals: [],
    topSuspiciousTerms: [],
    judolScore,
    severity: "LOW",
    scannedAt: "2026-01-01T00:00:00Z",
  };
}

const settings: LivePrescanSettings = {
  targetMessages: 300,
  maxDurationMilliseconds: 30_000,
  concurrency: 1,
  cacheTtlMilliseconds: 60_000,
  promotionScore: 70,
  uncertainScore: 40,
  minimumStreamScore: 50,
  severity: { medium: 20, high: 50, veryHigh: 75 },
};

class CountingSource implements LiveChatSource {
  calls = 0;

  constructor(private readonly page: LiveChatPage | Error) {}

  async fetchPage(): Promise<LiveChatPage> {
    this.calls += 1;
    if (this.page instanceof Error) throw this.page;
    return this.page;
  }
}

describe("explainable judol detector", () => {
  it("detects promotion keyword combinations", () => {
    expect(detectJudolMessage("slot gacor bonus depo sekarang").category).toBe("JUDOL_PROMOTION");
  });

  it("detects obfuscated gambling keywords conservatively", () => {
    const result = detectJudolMessage("s1ot g4cor bonus member");
    expect(result.category).toBe("JUDOL_PROMOTION");
    expect(result.matchedSignals).toContain("obfuscated:slot");
  });

  it("detects multiple money claims", () => {
    expect(detectJudolMessage("modal 20k tadi wd 2 juta")).toMatchObject({
      category: "JUDOL_PROMOTION",
    });
  });

  it("does not flag ordinary words that merely end in win, slot, or bet", () => {
    expect(extractSuspiciousTerms("twin edwin darwin better debet")).toEqual([]);
    expect(extractSuspiciousTerms("cadas138 berkah99 menangwin88")).toEqual(["cadas138", "berkah99", "menangwin88"]);
  });

  it("recognises togel and lottery promotion as gambling", () => {
    expect(detectJudolMessage("LIVE DRAW TOTO MACAU hari ini bandar togel depo 10rb").matchedSignals)
      .toEqual(expect.arrayContaining(["gambling:togel", "gambling:live-draw", "gambling:toto-market"]));
    expect(detectJudolMessage("kita nonton twin towers bareng").matchedSignals).toEqual([]);
  });

  it("extracts URL and destination forms", () => {
    expect(extractUrls("cek https://xyz88.com atau t.me/promonya")).toHaveLength(2);
  });

  it("extracts suspicious gambling-like brand tokens without standalone numbers", () => {
    expect(extractSuspiciousTerms("xyz88 abcbet gacor77 slot99 88 better wing beta")).toEqual([
      "xyz88",
      "abcbet",
      "gacor77",
      "slot99",
    ]);
  });

  it.each([
    "pemerintah harus memberantas judi online",
    "iklan judi online makin meresahkan",
  ])("classifies anti-judol context as discussion: %s", (text) => {
    expect(detectJudolMessage(text).category).toBe("JUDOL_DISCUSSION");
  });

  it("penalizes slot RAM hardware context", () => {
    expect(detectJudolMessage("slot RAM laptop saya cuma satu")).toMatchObject({
      category: "NON_JUDOL",
      score: 0,
    });
  });

  it("penalizes bird and gacor context", () => {
    expect(detectJudolMessage("burung murai saya gacor")).toMatchObject({
      category: "NON_JUDOL",
      score: 0,
    });
  });

  it("uses configurable category thresholds", () => {
    expect(detectJudolMessage("slot", { promotion: 20, uncertain: 10 }).category)
      .toBe("JUDOL_PROMOTION");
    expect(detectJudolMessage("video ini bagus banget").category).toBe("NON_JUDOL");
  });
});

describe("stream scoring and ranking", () => {
  it("produces a deterministic stream score between zero and one hundred", () => {
    const analysis = analyzePrescanStream(
      stream,
      [
        message("1", "slot gacor bonus depo https://xyz88.com"),
        message("2", "slot gacor bonus depo https://xyz88.com"),
        message("3", "video bagus"),
      ],
      { promotion: 70, uncertain: 40 },
      settings.severity,
    );
    expect(analysis.report.judolScore).toBeGreaterThan(0);
    expect(analysis.report.judolScore).toBeLessThanOrEqual(100);
    expect(analysis.report.youtubeUrl).toBe("https://www.youtube.com/watch?v=video01");
    expect(analysis.report.repeatedSpamClusters).toBe(1);
  });

  it("maps configurable severity thresholds", () => {
    expect(severityForScore(19, settings.severity)).toBe("LOW");
    expect(severityForScore(20, settings.severity)).toBe("MEDIUM");
    expect(severityForScore(50, settings.severity)).toBe("HIGH");
    expect(severityForScore(75, settings.severity)).toBe("VERY_HIGH");
  });

  it("groups exact spam after punctuation and obfuscation normalization", () => {
    const result = clusterExactNormalizedSpam([
      "XYZ88 GACOR!!!",
      "XYZ88 g4cor 🔥",
      "xyz88 gacor",
    ]);
    expect(result).toMatchObject({ repeatedSpamMessages: 3, repeatedSpamClusters: 1 });
  });

  it("sorts ranking by score then promotion rate", () => {
    expect(rankPrescanReports([
      report("video-a", 50, 0.1),
      report("video-b", 80, 0.1),
      report("video-c", 50, 0.2),
    ]).map((item) => item.videoId)).toEqual(["video-b", "video-c", "video-a"]);
  });

  it("applies candidate score threshold and top-N", () => {
    expect(selectPrescanCandidates([
      report("video-a", 40, 0.1),
      report("video-b", 90, 0.3),
      report("video-c", 70, 0.2),
    ], 50, 1).map((item) => item.videoId)).toEqual(["video-b"]);
  });
});

describe("prescan cache and ended streams", () => {
  it("reuses a fresh per-stream report without another API call", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "judol-prescan-"));
    const source = new CountingSource({
      messages: [message("one", "slot gacor bonus depo")],
      pollingIntervalMillis: 0,
    });
    const now = () => Date.parse("2026-01-01T00:00:00Z");
    const service = new LivePrescanService(source, root, settings, now, async () => {});
    const options = { force: false, verbose: false };
    const first = await service.run([stream], options);
    const perStream = JSON.parse(
      await readFile(path.join(root, "prescan/live/video01.json"), "utf8"),
    ) as { youtubeUrl: string };
    const ranking = JSON.parse(
      await readFile(path.join(root, "reports/live-judol-ranking.json"), "utf8"),
    ) as Array<{ youtubeUrl: string }>;
    const rankingCsv = await readFile(path.join(root, "reports/live-judol-ranking.csv"), "utf8");
    const candidates = JSON.parse(
      await readFile(path.join(root, "input/top-live-candidates.json"), "utf8"),
    ) as Array<{ youtubeUrl: string }>;
    const second = await service.run([stream], options);
    expect(first.scanned).toBe(1);
    expect(perStream.youtubeUrl).toBe("https://www.youtube.com/watch?v=video01");
    expect(ranking[0]?.youtubeUrl).toBe("https://www.youtube.com/watch?v=video01");
    expect(rankingCsv).toContain("videoId,youtubeUrl,title");
    expect(rankingCsv).toContain("https://www.youtube.com/watch?v=video01");
    expect(candidates[0]?.youtubeUrl).toBe("https://www.youtube.com/watch?v=video01");
    expect(second.cached).toBe(1);
    expect(source.calls).toBe(1);
  });

  it("marks an ended chat and continues without a report", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "judol-prescan-"));
    const source = new CountingSource(new YouTubeRequestError("liveChatEnded", "ended"));
    const service = new LivePrescanService(source, root, settings);
    const outcome = await service.run([stream], { force: false, verbose: false });
    expect(outcome).toMatchObject({ ended: 1, failed: 0, reports: [] });
  });
});
