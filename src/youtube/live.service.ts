import type {
  DiscoveredLivestream,
  YouTubeChannelItem,
  YouTubeListResponse,
  YouTubeSearchItem,
  YouTubeVideoItem,
} from "./types.js";
import { YouTubeRequestError } from "./types.js";
import { LIVE_SEARCH_QUERIES } from "./live.config.js";
import type { YouTubeClient } from "./youtube.client.js";

const YOUTUBE_BATCH_SIZE = 50;

export interface LiveSearchHit {
  videoId: string;
  discoveredFrom: string[];
}

export interface LiveDiscoveryObserver {
  onSearchStart?(query: string, index: number, total: number): void;
  onSearchResult?(query: string, found: number): void;
  onSearchError?(query: string, error: unknown): void;
  onSearchComplete?(unique: number): void;
  onVideoBatch?(index: number, total: number): void;
  onVideoBatchError?(index: number, error: unknown): void;
  onChannelBatch?(index: number, total: number): void;
  onChannelBatchError?(index: number, error: unknown): void;
}

interface LiveVideoDetails {
  videoId: string;
  title: string;
  channelId: string;
  channelTitle: string;
  publishedAt: string;
  concurrentViewers: number;
  viewCount: number;
  commentCount: number;
  actualStartTime?: string;
  activeLiveChatId?: string;
  thumbnailUrl?: string;
  discoveredFrom: string[];
}

function batches<T>(items: T[]): T[][] {
  const result: T[][] = [];
  for (let index = 0; index < items.length; index += YOUTUBE_BATCH_SIZE) {
    result.push(items.slice(index, index + YOUTUBE_BATCH_SIZE));
  }
  return result;
}

function numericValue(value: string | undefined): number {
  const parsed = Number(value ?? 0);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : 0;
}

function isFatalDiscoveryError(error: unknown): boolean {
  return error instanceof YouTubeRequestError
    && ["quotaExceeded", "invalidApiKey", "localBudgetExceeded"].includes(error.kind);
}

function bestThumbnail(thumbnails: Record<string, { url?: string }> | undefined): string | undefined {
  if (!thumbnails) return undefined;
  for (const size of ["maxres", "standard", "high", "medium", "default"]) {
    const url = thumbnails[size]?.url;
    if (url) return url;
  }
  return undefined;
}

export function sortLivestreams(streams: DiscoveredLivestream[]): DiscoveredLivestream[] {
  return [...streams].sort(
    (left, right) => right.concurrentViewers - left.concurrentViewers
      || Number(right.liveChatAvailable) - Number(left.liveChatAvailable)
      || left.videoId.localeCompare(right.videoId),
  );
}

export function filterLivestreamsWithChat(
  streams: DiscoveredLivestream[],
): DiscoveredLivestream[] {
  return streams.filter((stream) => stream.liveChatAvailable && Boolean(stream.activeLiveChatId));
}

export class LiveService {
  constructor(
    private readonly client: Pick<YouTubeClient, "get">,
    private readonly searchQueries: readonly string[] = LIVE_SEARCH_QUERIES,
  ) {}

  async searchLiveStreams(observer: LiveDiscoveryObserver = {}): Promise<LiveSearchHit[]> {
    const queries = [...new Set(this.searchQueries.map((query) => query.trim()).filter(Boolean))];
    const discovered = new Map<string, Set<string>>();

    for (const [index, query] of queries.entries()) {
      observer.onSearchStart?.(query, index + 1, queries.length);
      try {
        const response = await this.client.get<YouTubeListResponse<YouTubeSearchItem>>("search", {
          part: "snippet",
          type: "video",
          eventType: "live",
          regionCode: "ID",
          relevanceLanguage: "id",
          order: "viewCount",
          maxResults: 50,
          q: query,
        });
        const videoIds = response.items.flatMap((item) => (item.id.videoId ? [item.id.videoId] : []));
        observer.onSearchResult?.(query, videoIds.length);
        for (const videoId of videoIds) {
          const sources = discovered.get(videoId) ?? new Set<string>();
          sources.add(query);
          discovered.set(videoId, sources);
        }
      } catch (error) {
        observer.onSearchError?.(query, error);
        if (isFatalDiscoveryError(error)) throw error;
      }
    }

    observer.onSearchComplete?.(discovered.size);
    return [...discovered.entries()].map(([videoId, sources]) => ({
      videoId,
      discoveredFrom: [...sources],
    }));
  }

  async getVideoDetails(
    hits: LiveSearchHit[],
    observer: LiveDiscoveryObserver = {},
  ): Promise<LiveVideoDetails[]> {
    const hitById = new Map(hits.map((hit) => [hit.videoId, hit]));
    const videoBatches = batches(hits.map((hit) => hit.videoId));
    const details: LiveVideoDetails[] = [];

    for (const [index, videoIds] of videoBatches.entries()) {
      observer.onVideoBatch?.(index + 1, videoBatches.length);
      try {
        const response = await this.client.get<YouTubeListResponse<YouTubeVideoItem>>("videos", {
          part: "snippet,statistics,liveStreamingDetails",
          id: videoIds.join(","),
          maxResults: 50,
        });
        for (const item of response.items) {
          const hit = hitById.get(item.id);
          if (!hit) continue;
          const base: LiveVideoDetails = {
            videoId: item.id,
            title: item.snippet?.title ?? "",
            channelId: item.snippet?.channelId ?? "",
            channelTitle: item.snippet?.channelTitle ?? "",
            publishedAt: item.snippet?.publishedAt ?? "",
            concurrentViewers: numericValue(item.liveStreamingDetails?.concurrentViewers),
            viewCount: numericValue(item.statistics?.viewCount),
            commentCount: numericValue(item.statistics?.commentCount),
            discoveredFrom: hit.discoveredFrom,
          };
          const actualStartTime = item.liveStreamingDetails?.actualStartTime;
          const activeLiveChatId = item.liveStreamingDetails?.activeLiveChatId;
          const thumbnailUrl = bestThumbnail(item.snippet?.thumbnails);
          details.push({
            ...base,
            ...(actualStartTime ? { actualStartTime } : {}),
            ...(activeLiveChatId ? { activeLiveChatId } : {}),
            ...(thumbnailUrl ? { thumbnailUrl } : {}),
          });
        }
      } catch (error) {
        observer.onVideoBatchError?.(index + 1, error);
        if (isFatalDiscoveryError(error)) throw error;
      }
    }

    return details;
  }

  async getChannelDetails(
    channelIds: string[],
    observer: LiveDiscoveryObserver = {},
  ): Promise<Map<string, string | undefined>> {
    const uniqueIds = [...new Set(channelIds.filter(Boolean))];
    const channelBatches = batches(uniqueIds);
    const countries = new Map<string, string | undefined>();

    for (const [index, ids] of channelBatches.entries()) {
      observer.onChannelBatch?.(index + 1, channelBatches.length);
      try {
        const response = await this.client.get<YouTubeListResponse<YouTubeChannelItem>>("channels", {
          part: "snippet",
          id: ids.join(","),
          maxResults: 50,
        });
        for (const item of response.items) countries.set(item.id, item.snippet?.country);
      } catch (error) {
        observer.onChannelBatchError?.(index + 1, error);
        if (isFatalDiscoveryError(error)) throw error;
      }
    }

    return countries;
  }

  async discoverIndonesianLivestreams(
    observer: LiveDiscoveryObserver = {},
  ): Promise<DiscoveredLivestream[]> {
    const hits = await this.searchLiveStreams(observer);
    if (hits.length === 0) return [];
    const details = await this.getVideoDetails(hits, observer);
    const countries = await this.getChannelDetails(
      details.map((stream) => stream.channelId),
      observer,
    );
    const discoveredAt = new Date().toISOString();

    return sortLivestreams(details.map((stream) => {
      const country = countries.get(stream.channelId);
      return {
        ...stream,
        liveChatAvailable: Boolean(stream.activeLiveChatId),
        ...(country ? { country } : {}),
        isIndonesianChannel: country ? country === "ID" : null,
        discoveredAt,
      };
    }));
  }

  async discoverIndonesia(observer: LiveDiscoveryObserver = {}): Promise<DiscoveredLivestream[]> {
    return this.discoverIndonesianLivestreams(observer);
  }

  // Live chat collection intentionally remains out of V1. This service owns that future boundary.
}
