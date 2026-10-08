import path from "node:path";

import { describe, expect, it } from "vitest";

import { progressPathForInput, validateVideoIds } from "../src/youtube/collector.service.js";
import { DiscoveryService } from "../src/youtube/discovery.service.js";

describe("YouTube phase", () => {
  it("validates and deduplicates manual video IDs", () => {
    expect(validateVideoIds(["abcDEF_1234", "abcDEF_1234", "xyz-9876543"])).toEqual([
      "abcDEF_1234",
      "xyz-9876543",
    ]);
    expect(() => validateVideoIds(["../../escape"])).toThrow("Invalid YouTube video ID");
  });

  it("maps official video discovery responses without personal data", async () => {
    const client = {
      get: async <T>() => ({
        items: [
          {
            id: "abcDEF_1234",
            snippet: { title: "Title", channelTitle: "Channel", publishedAt: "2026-01-01T00:00:00Z" },
            statistics: { viewCount: "10", commentCount: "2" },
          },
        ],
      }) as T,
    };

    await expect(new DiscoveryService(client).discoverPopularIndonesia()).resolves.toEqual([
      {
        videoId: "abcDEF_1234",
        title: "Title",
        channelTitle: "Channel",
        publishedAt: "2026-01-01T00:00:00Z",
        viewCount: 10,
        commentCount: 2,
      },
    ]);
  });

  it("uses an isolated progress file for a custom input list", () => {
    expect(progressPathForInput("/tmp/raw/youtube", "/tmp/input/news-ids.txt", false))
      .toMatch(/progress-news-ids-[a-f0-9]{12}\.json$/u);
    expect(progressPathForInput("/tmp/raw/youtube", "/tmp/input/videos.txt", true))
      .toBe(path.join("/tmp/raw/youtube", "progress.json"));
  });
});
