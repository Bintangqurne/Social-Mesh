import { mkdtemp, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import { beforeAll, describe, expect, it } from "vitest";

let outputRoot = "";

beforeAll(async () => {
  outputRoot = await mkdtemp(path.join(tmpdir(), "judol-live-command-"));
  process.env.OUTPUT_DIR = outputRoot;
});

describe("livestream discovery command outputs", () => {
  it("writes JSON, CSV, chat-only JSON, and collector-ready video IDs", async () => {
    let requestCount = 0;
    const client = {
      get: async <T>(resource: string): Promise<T> => {
        requestCount += 1;
        if (resource === "search") {
          return { items: [{ id: { videoId: "live-video" } }] } as T;
        }
        if (resource === "videos") {
          return {
            items: [{
              id: "live-video",
              snippet: {
                channelId: "channel-id",
                title: "Live Indonesia",
                channelTitle: "Channel",
                publishedAt: "2026-01-01T00:00:00Z",
              },
              statistics: { viewCount: "1000", commentCount: "20" },
              liveStreamingDetails: {
                concurrentViewers: "100",
                activeLiveChatId: "active-chat",
              },
            }],
          } as T;
        }
        return { items: [{ id: "channel-id", snippet: { country: "ID" } }] } as T;
      },
      getRequestCount: () => requestCount,
    };
    const { YouTubeCommands } = await import("../src/cli/commands/youtube.commands.js");
    const command = new YouTubeCommands(client);
    await command.discoverLive(true);

    const discovered = JSON.parse(
      await readFile(path.join(outputRoot, "raw/youtube/discovered-live.json"), "utf8"),
    ) as Array<{ videoId: string; discoveredFrom: string[] }>;
    const withChat = JSON.parse(
      await readFile(path.join(outputRoot, "raw/youtube/live-with-chat.json"), "utf8"),
    ) as Array<{ activeLiveChatId: string }>;
    const csv = await readFile(path.join(outputRoot, "raw/youtube/discovered-live.csv"), "utf8");
    const ids = await readFile(path.join(outputRoot, "input/live-video-ids.txt"), "utf8");

    expect(discovered).toHaveLength(1);
    expect(discovered[0]).toMatchObject({ videoId: "live-video" });
    expect(discovered[0]?.discoveredFrom).toHaveLength(7);
    expect(withChat).toEqual([expect.objectContaining({ activeLiveChatId: "active-chat" })]);
    expect(csv).toContain("videoId,youtubeUrl,title,channelTitle,concurrentViewers");
    expect(csv).toContain("https://www.youtube.com/watch?v=live-video");
    expect(ids).toBe("live-video\n");

    const requestsAfterDiscovery = requestCount;
    await command.discoverLive(false);
    expect(requestCount).toBe(requestsAfterDiscovery);
  });
});
