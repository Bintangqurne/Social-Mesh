import { mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import { describe, expect, it } from "vitest";

import {
  deduplicateLiveChatMessages,
  LiveChatCollector,
  textLiveChatMessages,
} from "../src/youtube/live-chat.collector.js";
import { combineLiveChatMessages } from "../src/youtube/live-chat.combine.js";
import { PollingLiveChatSource } from "../src/youtube/live-chat.source.js";
import { LiveChatStorage } from "../src/youtube/live-chat.storage.js";
import type {
  LiveChatCheckpoint,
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
  country: "ID",
};

function message(id: string, type = "textMessageEvent", text = `text-${id}`): RawLiveChatMessage {
  return {
    messageId: id,
    videoId: stream.videoId,
    liveChatId: stream.activeLiveChatId,
    text,
    publishedAt: "2026-01-01T00:00:00Z",
    messageType: type,
    collectedAt: "2026-01-01T00:00:01Z",
  };
}

async function storage(): Promise<LiveChatStorage> {
  return new LiveChatStorage(await mkdtemp(path.join(tmpdir(), "judol-live-chat-")));
}

class QueueSource implements LiveChatSource {
  readonly tokens: Array<string | undefined> = [];

  constructor(private readonly pages: Array<LiveChatPage | Error>) {}

  async fetchPage(
    _videoId: string,
    _liveChatId: string,
    pageToken?: string,
  ): Promise<LiveChatPage> {
    this.tokens.push(pageToken);
    const page = this.pages.shift();
    if (!page) throw new Error("Unexpected fetch");
    if (page instanceof Error) throw page;
    return page;
  }
}

const snapshot = { mode: "snapshot", force: false } as const;

describe("live-chat collection", () => {
  it("deduplicates messages by messageId", () => {
    expect(deduplicateLiveChatMessages([message("a")], [message("a"), message("b")], 10)
      .map((item) => item.messageId)).toEqual(["a", "b"]);
  });

  it("keeps only non-empty textMessageEvent records for the text dataset", () => {
    expect(textLiveChatMessages([
      message("a"),
      message("b", "superChatEvent", "paid"),
      message("c", "textMessageEvent", "  "),
    ]).map((item) => item.messageId)).toEqual(["a"]);
  });

  it("serializes and restores checkpoints", async () => {
    const target = await storage();
    const checkpoint: LiveChatCheckpoint = {
      videoId: stream.videoId,
      liveChatId: stream.activeLiveChatId,
      nextPageToken: "next-token",
      messagesCollected: 1,
      lastCollectedAt: "2026-01-01T00:00:00Z",
      status: "IN_PROGRESS",
      messageTypeCounts: { textMessageEvent: 1 },
    };
    await target.saveCheckpoint(checkpoint);
    await expect(target.loadCheckpoint(stream.videoId)).resolves.toEqual(checkpoint);
  });

  it("resumes from the checkpoint page token without duplicating stored messages", async () => {
    const target = await storage();
    const checkpoint: LiveChatCheckpoint = {
      videoId: stream.videoId,
      liveChatId: stream.activeLiveChatId,
      nextPageToken: "resume-token",
      messagesCollected: 1,
      lastCollectedAt: "2026-01-01T00:00:00Z",
      status: "IN_PROGRESS",
      messageTypeCounts: { textMessageEvent: 1 },
    };
    await target.saveStream(stream.videoId, [message("existing")], checkpoint, {
      videoId: stream.videoId,
      liveChatId: stream.activeLiveChatId,
      title: stream.title,
      channelTitle: stream.channelTitle,
      concurrentViewersAtDiscovery: stream.concurrentViewers,
      collectionMode: "monitor",
      collectionStartedAt: "2026-01-01T00:00:00Z",
      messagesCollected: 1,
    });
    const source = new QueueSource([{
      messages: [message("existing"), message("new")],
      pollingIntervalMillis: 0,
    }]);
    const collector = new LiveChatCollector(source, target, {
      maxMessages: 10,
      durationMilliseconds: 10_000,
      concurrency: 1,
    });
    const results = await collector.collect([stream], { mode: "monitor", force: false });
    expect(source.tokens).toEqual(["resume-token"]);
    expect(results[0]?.messagesCollected).toBe(2);
  });

  it("marks liveChatEnded as ENDED instead of crashing the batch", async () => {
    const target = await storage();
    const source = new QueueSource([
      new YouTubeRequestError("liveChatEnded", "The live chat has ended."),
    ]);
    const collector = new LiveChatCollector(source, target, {
      maxMessages: 10,
      durationMilliseconds: 10_000,
      concurrency: 1,
    });
    const results = await collector.collect([stream], snapshot);
    expect(results[0]).toMatchObject({ status: "ENDED", endReason: "liveChatEnded" });
  });

  it("handles API items with missing display text", async () => {
    const source = new PollingLiveChatSource({
      get: async <T>() => ({
        items: [{ id: "missing-text", snippet: { type: "textMessageEvent" } }],
        pollingIntervalMillis: 1000,
      }) as T,
    }, () => new Date("2026-01-01T00:00:00Z"));
    const page = await source.fetchPage(stream.videoId, stream.activeLiveChatId);
    expect(page.messages[0]?.text).toBe("");
    expect(textLiveChatMessages(page.messages)).toEqual([]);
  });

  it("stores a pseudonymous author and chat roles instead of the channel ID", async () => {
    process.env.AUTHOR_HASH_SALT = "test-salt";
    const source = new PollingLiveChatSource({
      get: async <T>() => ({
        items: [{
          id: "with-author",
          snippet: { type: "textMessageEvent", displayMessage: "halo" },
          authorDetails: { channelId: "UC_SECRET_CHANNEL", isChatModerator: true },
        }],
      }) as T,
    }, () => new Date("2026-01-01T00:00:00Z"));
    const page = await source.fetchPage(stream.videoId, stream.activeLiveChatId);
    expect(page.messages[0]).toMatchObject({
      authorIsVerified: false,
      authorIsChatModerator: true,
      authorIsChatOwner: false,
    });
    expect(page.messages[0]?.authorKey).toMatch(/^[0-9a-f]{20}$/u);
    expect(JSON.stringify(page.messages)).not.toContain("UC_SECRET_CHANNEL");
  });

  it("stops at the configured maximum message count", async () => {
    const target = await storage();
    const source = new QueueSource([{
      messages: [message("a"), message("b"), message("c")],
      nextPageToken: "more",
      pollingIntervalMillis: 0,
    }]);
    const collector = new LiveChatCollector(source, target, {
      maxMessages: 2,
      durationMilliseconds: 10_000,
      concurrency: 1,
    });
    const results = await collector.collect([stream], { mode: "monitor", force: false });
    expect(results[0]).toMatchObject({ status: "COMPLETED", messagesCollected: 2 });
    expect(source.tokens).toHaveLength(1);
  });

  it("stops monitor mode when the duration is reached", async () => {
    const target = await storage();
    const source = new QueueSource([{
      messages: [message("a")],
      nextPageToken: "more",
      pollingIntervalMillis: 1_000,
    }]);
    let time = 0;
    const collector = new LiveChatCollector(
      source,
      target,
      { maxMessages: 10, durationMilliseconds: 500, concurrency: 1 },
      () => time,
      async (milliseconds) => { time += milliseconds; },
    );
    const results = await collector.collect([stream], { mode: "monitor", force: false });
    expect(results[0]?.status).toBe("COMPLETED");
    expect(source.tokens).toHaveLength(1);
  });

  it("waits for the polling interval before requesting the next page", async () => {
    const target = await storage();
    const source = new QueueSource([
      { messages: [message("a")], nextPageToken: "next", pollingIntervalMillis: 750 },
      { messages: [message("b")], pollingIntervalMillis: 750 },
    ]);
    let time = 0;
    const sleeps: number[] = [];
    const collector = new LiveChatCollector(
      source,
      target,
      { maxMessages: 10, durationMilliseconds: 10_000, concurrency: 1 },
      () => time,
      async (milliseconds) => { sleeps.push(milliseconds); time += milliseconds; },
    );
    await collector.collect([stream], { mode: "monitor", force: false });
    expect(sleeps).toEqual([750]);
    expect(source.tokens).toEqual([undefined, "next"]);
  });

  it("deduplicates message IDs again while combining streams", () => {
    const result = combineLiveChatMessages([
      [message("same"), message("one")],
      [message("same"), message("two")],
    ]);
    expect(result.totalMessages).toBe(4);
    expect(result.messages.map((item) => item.messageId)).toEqual(["same", "one", "two"]);
  });
});
