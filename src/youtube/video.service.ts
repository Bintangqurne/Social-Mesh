import type { VideoMetadata, YouTubeListResponse, YouTubeVideoItem } from "./types.js";
import { YouTubeRequestError } from "./types.js";
import type { YouTubeClient } from "./youtube.client.js";

export class VideoService {
  constructor(private readonly client: Pick<YouTubeClient, "get">) {}

  async getMetadata(videoId: string): Promise<VideoMetadata> {
    const response = await this.client.get<YouTubeListResponse<YouTubeVideoItem>>("videos", {
      part: "snippet,statistics",
      id: videoId,
      maxResults: 1,
    });
    const item = response.items[0];
    if (!item) throw new YouTubeRequestError("videoNotFound", `Video ${videoId} was not found.`);

    return {
      videoId,
      title: item.snippet?.title ?? "",
      channelTitle: item.snippet?.channelTitle ?? "",
      publishedAt: item.snippet?.publishedAt ?? "",
      viewCount: Number(item.statistics?.viewCount ?? 0),
      commentCount: Number(item.statistics?.commentCount ?? 0),
    };
  }
}
