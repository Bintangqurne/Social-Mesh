import { hasBrandPattern } from "../utils/author-key.js";
import type { YouTubeAccountSnapshot, YouTubeChannelItem, YouTubeListResponse } from "./types.js";
import type { YouTubeClient } from "./youtube.client.js";

const BATCH_SIZE = 50;

function count(value: string | undefined): number | undefined {
  const parsed = Number(value);
  return value !== undefined && Number.isFinite(parsed) ? parsed : undefined;
}

/**
 * Looks up comment authors' channels while their IDs are still in memory.
 * Output is keyed by pseudonym, so the lookup cannot be repeated later from stored data.
 */
export class ChannelProfileService {
  private readonly cache = new Map<string, YouTubeAccountSnapshot>();

  constructor(
    private readonly client: Pick<YouTubeClient, "get">,
    private readonly now: () => Date = () => new Date(),
  ) {}

  /** `authors` maps authorKey to channel ID. Each batch of 50 channels is one API request. */
  async snapshots(authors: Map<string, string>): Promise<YouTubeAccountSnapshot[]> {
    const keyByChannel = new Map(
      [...authors].filter(([key]) => !this.cache.has(key)).map(([key, channelId]) => [channelId, key]),
    );
    const pending = [...keyByChannel.keys()];
    for (let index = 0; index < pending.length; index += BATCH_SIZE) {
      const response = await this.client.get<YouTubeListResponse<YouTubeChannelItem>>("channels", {
        part: "snippet,statistics",
        id: pending.slice(index, index + BATCH_SIZE).join(","),
        maxResults: BATCH_SIZE,
      });
      const observedAt = this.now().toISOString();
      for (const item of response.items ?? []) {
        const key = keyByChannel.get(item.id);
        if (!key) continue;
        const subscriberCount = count(item.statistics?.subscriberCount);
        const videoCount = count(item.statistics?.videoCount);
        const viewCount = count(item.statistics?.viewCount);
        this.cache.set(key, {
          authorKey: key,
          platform: "youtube",
          ...(item.snippet?.publishedAt ? { accountCreatedAt: item.snippet.publishedAt } : {}),
          ...(subscriberCount === undefined ? {} : { subscriberCount }),
          hiddenSubscriberCount: item.statistics?.hiddenSubscriberCount === true,
          ...(videoCount === undefined ? {} : { videoCount }),
          ...(viewCount === undefined ? {} : { viewCount }),
          ...(item.snippet?.country ? { country: item.snippet.country } : {}),
          hasBio: Boolean(item.snippet?.description?.trim()),
          displayNameHasBrandPattern: hasBrandPattern(item.snippet?.title),
          observedAt,
        });
      }
    }
    return [...authors.keys()].flatMap((key) => {
      const snapshot = this.cache.get(key);
      return snapshot ? [snapshot] : [];
    });
  }
}
