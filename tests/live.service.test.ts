import { describe, expect, it } from "vitest";

import {
  filterLivestreamsWithChat,
  LiveService,
  sortLivestreams,
} from "../src/youtube/live.service.js";
import type { DiscoveredLivestream } from "../src/youtube/types.js";

type RequestHandler = (
  resource: string,
  params: Record<string, string | number>,
) => unknown | Promise<unknown>;

function client(handler: RequestHandler) {
  return {
    get: async <T>(resource: string, params: Record<string, string | number>): Promise<T> => (
      await handler(resource, params) as T
    ),
  };
}

function stream(
  videoId: string,
  concurrentViewers: number,
  overrides: Partial<DiscoveredLivestream> = {},
): DiscoveredLivestream {
  return {
    videoId,
    title: videoId,
    channelId: `channel-${videoId}`,
    channelTitle: `Channel ${videoId}`,
    publishedAt: "2026-01-01T00:00:00Z",
    concurrentViewers,
    viewCount: 0,
    commentCount: 0,
    liveChatAvailable: false,
    isIndonesianChannel: null,
    discoveredFrom: ["query"],
    discoveredAt: "2026-01-01T00:00:00Z",
    ...overrides,
  };
}

describe("livestream discovery", () => {
  it("deduplicates video IDs found by multiple unique queries", async () => {
    const requestedQueries: string[] = [];
    const service = new LiveService(client((_resource, params) => {
      requestedQueries.push(String(params.q));
      return {
        items: params.q === "query one"
          ? [{ id: { videoId: "video-a" } }]
          : [{ id: { videoId: "video-a" } }, { id: { videoId: "video-b" } }],
      };
    }), ["query one", "query two", "query one"]);

    const hits = await service.searchLiveStreams();
    expect(hits.map((hit) => hit.videoId)).toEqual(["video-a", "video-b"]);
    expect(requestedQueries).toEqual(["query one", "query two"]);
  });

  it("merges every discovery query into discoveredFrom", async () => {
    const service = new LiveService(client(() => ({ items: [{ id: { videoId: "same-video" } }] })), [
      "live indonesia",
      "berita live",
    ]);
    await expect(service.searchLiveStreams()).resolves.toEqual([
      { videoId: "same-video", discoveredFrom: ["live indonesia", "berita live"] },
    ]);
  });

  it("sorts primarily by concurrent viewers", () => {
    const sorted = sortLivestreams([stream("low", 5), stream("high", 900), stream("mid", 100)]);
    expect(sorted.map((record) => record.videoId)).toEqual(["high", "mid", "low"]);
  });

  it("maps missing concurrent viewers and statistics to zero", async () => {
    const service = new LiveService(client((resource) => {
      if (resource === "videos") {
        return {
          items: [{
            id: "video-a",
            snippet: { channelId: "channel-a", title: "Live", channelTitle: "A" },
            liveStreamingDetails: {},
          }],
        };
      }
      return { items: [] };
    }));
    const details = await service.getVideoDetails([
      { videoId: "video-a", discoveredFrom: ["query"] },
    ]);
    expect(details[0]).toMatchObject({ concurrentViewers: 0, viewCount: 0, commentCount: 0 });
  });

  it("filters only streams that expose an active live chat", () => {
    const records = [
      stream("chat", 1, { activeLiveChatId: "chat-id", liveChatAvailable: true }),
      stream("no-chat", 2),
    ];
    expect(filterLivestreamsWithChat(records).map((record) => record.videoId)).toEqual(["chat"]);
  });

  it("enriches channel country without excluding unknown countries", async () => {
    const service = new LiveService(client((resource) => {
      if (resource === "search") {
        return { items: [{ id: { videoId: "video-id" } }, { id: { videoId: "video-unknown" } }] };
      }
      if (resource === "videos") {
        return {
          items: [
            {
              id: "video-id",
              snippet: { channelId: "channel-id", title: "ID", channelTitle: "Channel ID" },
              statistics: {},
              liveStreamingDetails: { concurrentViewers: "10", activeLiveChatId: "chat-id" },
            },
            {
              id: "video-unknown",
              snippet: { channelId: "channel-unknown", title: "Unknown", channelTitle: "Unknown" },
              statistics: {},
              liveStreamingDetails: {},
            },
          ],
        };
      }
      return {
        items: [
          { id: "channel-id", snippet: { country: "ID" } },
          { id: "channel-unknown", snippet: {} },
        ],
      };
    }), ["query"]);

    const records = await service.discoverIndonesianLivestreams();
    expect(records).toHaveLength(2);
    expect(records[0]).toMatchObject({
      videoId: "video-id",
      country: "ID",
      isIndonesianChannel: true,
      liveChatAvailable: true,
    });
    expect(records[1]).toMatchObject({
      videoId: "video-unknown",
      isIndonesianChannel: null,
      liveChatAvailable: false,
    });
  });

  it("fetches video details in batches of at most 50 IDs", async () => {
    const batchSizes: number[] = [];
    const service = new LiveService(client((_resource, params) => {
      const ids = String(params.id).split(",");
      batchSizes.push(ids.length);
      return { items: ids.map((id) => ({ id, snippet: {}, statistics: {}, liveStreamingDetails: {} })) };
    }));
    const hits = Array.from({ length: 51 }, (_, index) => ({
      videoId: `video-${index}`,
      discoveredFrom: ["query"],
    }));
    await service.getVideoDetails(hits);
    expect(batchSizes).toEqual([50, 1]);
  });

  it("continues after a non-fatal search failure", async () => {
    const service = new LiveService(client((_resource, params) => {
      if (params.q === "broken") throw new Error("temporary mock failure");
      return { items: [{ id: { videoId: "working-video" } }] };
    }), ["broken", "working"]);
    await expect(service.searchLiveStreams()).resolves.toEqual([
      { videoId: "working-video", discoveredFrom: ["working"] },
    ]);
  });
});
