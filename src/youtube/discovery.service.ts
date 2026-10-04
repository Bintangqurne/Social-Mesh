import type { DiscoveredVideo, YouTubeListResponse, YouTubeVideoItem } from "./types.js";
import type { YouTubeClient } from "./youtube.client.js";

export class DiscoveryService {
  constructor(private readonly client: Pick<YouTubeClient, "get">) {}

  async discoverPopularIndonesia(): Promise<DiscoveredVideo[]> {
    const response = await this.client.get<YouTubeListResponse<YouTubeVideoItem>>("videos", {
      part: "snippet,statistics",
      chart: "mostPopular",
      regionCode: "ID",
      maxResults: 50,
    });

    return response.items.map((item) => ({
      videoId: item.id,
      title: item.snippet?.title ?? "",
      channelTitle: item.snippet?.channelTitle ?? "",
      publishedAt: item.snippet?.publishedAt ?? "",
      viewCount: Number(item.statistics?.viewCount ?? 0),
      commentCount: Number(item.statistics?.commentCount ?? 0),
    }));
  }
}
