import { describe, expect, it } from "vitest";

import { authorKey, hasBrandPattern } from "../src/utils/author-key.js";
import { ChannelProfileService } from "../src/youtube/channel-profile.service.js";
import { applyAccountAge } from "../src/youtube/collector.service.js";
import { CommentService } from "../src/youtube/comment.service.js";
import type { YouTubeCommentRecord } from "../src/youtube/types.js";

const SALT = "test-salt";

describe("pseudonymous author keys", () => {
  it("matches the Python collectors byte for byte", () => {
    // Same fixture as references/x-collector/test_collector.py.
    expect(authorKey("x", "42", SALT)).toBe("4676bbcd16576efc3a18");
  });

  it("is stable per account and separated by platform and salt", () => {
    expect(authorKey("youtube", "UC1", SALT)).toBe(authorKey("youtube", " UC1 ", SALT));
    expect(authorKey("youtube", "UC1", SALT)).not.toBe(authorKey("youtube", "UC2", SALT));
    expect(authorKey("youtube", "UC1", SALT)).not.toBe(authorKey("x", "UC1", SALT));
    expect(authorKey("youtube", "UC1", SALT)).not.toBe(authorKey("youtube", "UC1", "other-salt"));
    expect(authorKey("youtube", undefined, SALT)).toBeUndefined();
    expect(authorKey("youtube", "  ", SALT)).toBeUndefined();
  });

  it("flags gambling brand shapes without flagging ordinary names", () => {
    expect(["SLOT88 GACOR", "win88id", "Raja JP77", "GARUDA99", "Pulau 777", "BANTENG HOKI"].map(hasBrandPattern)).toEqual([true, true, true, true, true, true]);
    expect(["edwin", "budi123", "toto_wolff", "garuda_pancasila", "pulau_jawa", undefined].map(hasBrandPattern)).toEqual([false, false, false, false, false, false]);
  });
});

describe("YouTube author capture", () => {
  it("stores a pseudonym on comments and never the channel ID", async () => {
    process.env.AUTHOR_HASH_SALT = SALT;
    const service = new CommentService({
      get: async <T>() => ({
        items: [{
          snippet: {
            topLevelComment: {
              id: "c1",
              snippet: { textDisplay: "halo", authorChannelId: { value: "UC_SECRET_CHANNEL" } },
            },
          },
          replies: { comments: [{ id: "c1.r1", snippet: { textDisplay: "balas" } }] },
        }],
      }) as T,
    });
    const records = await service.collect("video01");
    expect(records[0]?.metadata.authorKey).toBe(authorKey("youtube", "UC_SECRET_CHANNEL", SALT));
    expect(records[1]?.metadata.authorKey).toBeUndefined();
    expect(JSON.stringify(records)).not.toContain("UC_SECRET_CHANNEL");
    expect([...service.collectedAuthors().values()]).toEqual(["UC_SECRET_CHANNEL"]);
  });

  it("snapshots author channels in batches of 50 keyed by pseudonym", async () => {
    const requests: string[] = [];
    const service = new ChannelProfileService({
      get: async <T>(_resource: string, params: Record<string, string | number>) => {
        const ids = String(params.id).split(",");
        requests.push(String(params.id));
        return {
          items: ids.map((id) => ({
            id,
            snippet: { title: "SLOT88 GACOR", description: " ", publishedAt: "2026-01-01T00:00:00Z" },
            statistics: { subscriberCount: "3", videoCount: "0", hiddenSubscriberCount: false },
          })),
        } as T;
      },
    }, () => new Date("2026-02-01T00:00:00Z"));
    const authors = new Map(Array.from({ length: 51 }, (_, index) => [`key${index}`, `UC${index}`]));
    const snapshots = await service.snapshots(authors);
    expect(requests.map((ids) => ids.split(",").length)).toEqual([50, 1]);
    expect(snapshots).toHaveLength(51);
    expect(snapshots[0]).toEqual({
      authorKey: "key0",
      platform: "youtube",
      accountCreatedAt: "2026-01-01T00:00:00Z",
      subscriberCount: 3,
      hiddenSubscriberCount: false,
      videoCount: 0,
      hasBio: false,
      displayNameHasBrandPattern: true,
      observedAt: "2026-02-01T00:00:00.000Z",
    });
    expect(JSON.stringify(snapshots)).not.toContain("UC0");

    await service.snapshots(authors);
    expect(requests).toHaveLength(2);
  });

  it("derives account age at posting time", () => {
    const record: YouTubeCommentRecord = {
      id: "c1",
      text: "halo",
      normalizedText: "",
      source: "youtube",
      videoId: "video01",
      publishedAt: "2026-01-11T12:00:00Z",
      metadata: { youtubeCommentId: "c1", likeCount: 0, authorKey: "key0" },
    };
    applyAccountAge([record], [{
      authorKey: "key0",
      platform: "youtube",
      accountCreatedAt: "2026-01-01T00:00:00Z",
      hiddenSubscriberCount: false,
      hasBio: false,
      displayNameHasBrandPattern: false,
      observedAt: "2026-02-01T00:00:00Z",
    }]);
    expect(record.metadata.accountAgeDaysAtPost).toBe(10);
  });
});
