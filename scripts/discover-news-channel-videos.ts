import path from "node:path";

import type { YouTubeListResponse, YouTubeVideoItem } from "../src/youtube/types.js";
import { YouTubeClient } from "../src/youtube/youtube.client.js";
import { writeJson, writeText } from "../src/utils/file.js";

const NEWS_CHANNELS = [
  { name: "CNN Indonesia", handle: "@CNNIndonesia" },
  { name: "Kompas TV", handle: "@KompasTV" },
  { name: "Metro TV", handle: "@MetroTVNews" },
  { name: "tvOne", handle: "@tvOneNews" },
  { name: "Liputan6", handle: "@liputan6" },
  { name: "detikcom", handle: "@detikcom" },
  { name: "Kompas.com", handle: "@KOMPASdotcom" },
] as const;

const DEFAULT_VIDEOS_PER_CHANNEL = 1_000;
const MAX_VIDEOS_PER_CHANNEL = 5_000;
const YOUTUBE_BATCH_SIZE = 50;

interface ChannelItem {
  id: string;
  snippet?: { title?: string };
  contentDetails?: { relatedPlaylists?: { uploads?: string } };
}

interface PlaylistItem {
  contentDetails?: { videoId?: string; videoPublishedAt?: string };
  snippet?: { title?: string; publishedAt?: string; resourceId?: { videoId?: string } };
}

interface SearchItem {
  id?: { channelId?: string; videoId?: string };
}

interface NewsChannelVideo {
  videoId: string;
  youtubeUrl: string;
  channelId: string;
  channelHandle: string;
  channelName: string;
  title: string;
  publishedAt: string;
  actualStartTime?: string;
  activeLiveChatId?: string;
}

function flagValue(name: string): string | undefined {
  const index = process.argv.indexOf(name);
  return index === -1 ? undefined : process.argv[index + 1];
}

function videoLimit(): number {
  const raw = flagValue("--limit");
  if (raw === undefined) return DEFAULT_VIDEOS_PER_CHANNEL;
  const limit = Number(raw);
  if (!Number.isInteger(limit) || limit < 1 || limit > MAX_VIDEOS_PER_CHANNEL) {
    throw new Error(`--limit must be an integer from 1 to ${MAX_VIDEOS_PER_CHANNEL}.`);
  }
  return limit;
}

function batches<T>(items: readonly T[]): T[][] {
  const result: T[][] = [];
  for (let index = 0; index < items.length; index += YOUTUBE_BATCH_SIZE) {
    result.push([...items.slice(index, index + YOUTUBE_BATCH_SIZE)]);
  }
  return result;
}

async function channelUploads(
  client: YouTubeClient,
  uploadsPlaylistId: string,
  limit: number,
): Promise<PlaylistItem[]> {
  const results: PlaylistItem[] = [];
  let pageToken: string | undefined;
  while (results.length < limit) {
    const response = await client.get<YouTubeListResponse<PlaylistItem>>("playlistItems", {
      part: "snippet,contentDetails",
      playlistId: uploadsPlaylistId,
      maxResults: Math.min(YOUTUBE_BATCH_SIZE, limit - results.length),
      ...(pageToken ? { pageToken } : {}),
    });
    results.push(...(response.items ?? []));
    pageToken = response.nextPageToken;
    if (!pageToken || response.items.length === 0) break;
  }
  return results;
}

async function resolveChannel(client: YouTubeClient, name: string, handle: string): Promise<ChannelItem | undefined> {
  const byHandle = await client.get<YouTubeListResponse<ChannelItem>>("channels", {
    part: "snippet,contentDetails",
    forHandle: handle,
  });
  const resolved = byHandle.items?.[0];
  if (resolved) return resolved;

  const search = await client.get<YouTubeListResponse<SearchItem>>("search", {
    part: "snippet",
    q: name,
    type: "channel",
    maxResults: 1,
  });
  const channelId = search.items?.[0]?.id?.channelId;
  if (!channelId) return undefined;
  const byId = await client.get<YouTubeListResponse<ChannelItem>>("channels", {
    part: "snippet,contentDetails",
    id: channelId,
  });
  return byId.items?.[0];
}

async function channelSearchVideos(
  client: YouTubeClient,
  channelId: string,
  limit: number,
): Promise<PlaylistItem[]> {
  const results: PlaylistItem[] = [];
  let pageToken: string | undefined;
  while (results.length < limit) {
    const response = await client.get<YouTubeListResponse<SearchItem & PlaylistItem>>("search", {
      part: "snippet",
      channelId,
      type: "video",
      order: "date",
      maxResults: Math.min(YOUTUBE_BATCH_SIZE, limit - results.length),
      ...(pageToken ? { pageToken } : {}),
    });
    for (const item of response.items ?? []) {
      const videoId = item.id?.videoId;
      if (!videoId) continue;
      results.push({
        contentDetails: { videoId },
        snippet: item.snippet,
      });
    }
    pageToken = response.nextPageToken;
    if (!pageToken || (response.items?.length ?? 0) === 0) break;
  }
  return results;
}

async function main(): Promise<void> {
  const limit = videoLimit();
  const client = new YouTubeClient();
  const results = await Promise.all(NEWS_CHANNELS.map(async (channel) => {
    console.info(`Resolving ${channel.name} (${channel.handle})...`);
    try {
      const resolved = await resolveChannel(client, channel.name, channel.handle);
      const uploadsPlaylistId = resolved?.contentDetails?.relatedPlaylists?.uploads;
      if (!resolved) {
        console.warn(`No public channel found for ${channel.handle}.`);
        return { videos: [] as NewsChannelVideo[], report: { ...channel, status: "NOT_FOUND", videos: 0 } };
      }

      let uploads: PlaylistItem[];
      let retrieval = "uploads-playlist";
      try {
        if (!uploadsPlaylistId) throw new Error("No public uploads playlist found.");
        uploads = await channelUploads(client, uploadsPlaylistId, limit);
      } catch {
        retrieval = "channel-search";
        console.warn(`${channel.name}: uploads playlist unavailable; using channel video search.`);
        uploads = await channelSearchVideos(client, resolved.id, limit);
      }
      const byId = new Map<string, PlaylistItem>();
      for (const upload of uploads) {
        const videoId = upload.contentDetails?.videoId ?? upload.snippet?.resourceId?.videoId;
        if (videoId) byId.set(videoId, upload);
      }

      const channelVideos: NewsChannelVideo[] = [];
      for (const ids of batches([...byId.keys()])) {
        const detailResponse = await client.get<YouTubeListResponse<YouTubeVideoItem>>("videos", {
          part: "snippet,liveStreamingDetails",
          id: ids.join(","),
          maxResults: ids.length,
        });
        for (const video of detailResponse.items) {
          const fallback = byId.get(video.id);
          const actualStartTime = video.liveStreamingDetails?.actualStartTime;
          const activeLiveChatId = video.liveStreamingDetails?.activeLiveChatId;
          channelVideos.push({
            videoId: video.id,
            youtubeUrl: `https://www.youtube.com/watch?v=${video.id}`,
            channelId: resolved.id,
            channelHandle: channel.handle,
            channelName: video.snippet?.channelTitle ?? resolved.snippet?.title ?? channel.name,
            title: video.snippet?.title ?? fallback?.snippet?.title ?? "",
            publishedAt: video.snippet?.publishedAt ?? fallback?.contentDetails?.videoPublishedAt ?? fallback?.snippet?.publishedAt ?? "",
            ...(actualStartTime ? { actualStartTime } : {}),
            ...(activeLiveChatId ? { activeLiveChatId } : {}),
          });
        }
      }
      console.info(`${channel.name}: ${byId.size} video URL(s).`);
      return {
        videos: channelVideos,
        report: {
          ...channel,
          channelId: resolved.id,
          uploadsPlaylistId,
          retrieval,
          status: "OK",
          videos: byId.size,
        },
      };
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.warn(`${channel.name} skipped: ${message}`);
      return { videos: [] as NewsChannelVideo[], report: { ...channel, status: "ERROR", videos: 0, error: message } };
    }
  }));
  const videos = results.flatMap((result) => result.videos);
  const channelReports = results.map((result) => result.report);

  const root = path.resolve("data/input");
  const uniqueVideos = [...new Map(videos.map((video) => [video.videoId, video])).values()]
    .sort((left, right) => right.publishedAt.localeCompare(left.publishedAt));
  const jsonPath = path.join(root, "news-channel-video-links.json");
  const idsPath = path.join(root, "news-channel-video-ids.txt");
  await Promise.all([
    writeJson(jsonPath, {
      generatedAt: new Date().toISOString(),
      requestedVideosPerChannel: limit,
      channels: channelReports,
      videos: uniqueVideos,
    }),
    writeText(idsPath, `${uniqueVideos.map((video) => video.videoId).join("\n")}\n`),
  ]);
  console.info(`Saved ${uniqueVideos.length} direct video links -> ${jsonPath}`);
  console.info(`Saved video IDs for the existing comment collector -> ${idsPath}`);
  console.info(`Active live chats at discovery: ${uniqueVideos.filter((video) => video.activeLiveChatId).length}`);
  console.info(`Estimated YouTube requests: ${client.getRequestCount()}`);
}

await main();
