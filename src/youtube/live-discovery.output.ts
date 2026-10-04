import path from "node:path";

import { writeCsv } from "../exporters/csv.exporter.js";
import { readJson, writeJson, writeText } from "../utils/file.js";
import { youtubeWatchUrl } from "../prescan/stream-score.js";
import { filterLivestreamsWithChat } from "./live.service.js";
import type { LiveChatDiscoveryInput } from "./live-chat.types.js";
import type { DiscoveredLivestream } from "./types.js";

export async function writeLiveDiscoveryOutputs(
  root: string,
  records: DiscoveredLivestream[],
): Promise<{
  withChat: DiscoveredLivestream[];
  paths: { discovered: string; csv: string; withChat: string; ids: string };
}> {
  const paths = {
    discovered: path.join(root, "raw/youtube/discovered-live.json"),
    csv: path.join(root, "raw/youtube/discovered-live.csv"),
    withChat: path.join(root, "raw/youtube/live-with-chat.json"),
    ids: path.join(root, "input/live-video-ids.txt"),
  };
  const enriched = records.map((record) => ({
    ...record,
    youtubeUrl: youtubeWatchUrl(record.videoId),
  }));
  const withChat = filterLivestreamsWithChat(enriched);
  await Promise.all([
    writeJson(paths.discovered, enriched),
    writeCsv(
      paths.csv,
      [
        "videoId",
        "youtubeUrl",
        "title",
        "channelTitle",
        "concurrentViewers",
        "viewCount",
        "commentCount",
        "liveChatAvailable",
        "activeLiveChatId",
        "country",
        "publishedAt",
        "actualStartTime",
        "discoveredFrom",
      ],
      enriched.map((record) => ({
        ...record,
        activeLiveChatId: record.activeLiveChatId ?? "",
        country: record.country ?? "",
        actualStartTime: record.actualStartTime ?? "",
        discoveredFrom: record.discoveredFrom.join("|"),
      })),
    ),
    writeJson(paths.withChat, withChat),
    writeText(paths.ids, withChat.map((record) => record.videoId).join("\n") + (withChat.length > 0 ? "\n" : "")),
  ]);
  return { withChat, paths };
}

export async function readLiveDiscoveryInput(inputPath: string): Promise<LiveChatDiscoveryInput[]> {
  const input = await readJson<unknown>(inputPath);
  if (!Array.isArray(input)) throw new Error(`${inputPath} must contain a JSON array.`);
  const streams = input.flatMap((value): LiveChatDiscoveryInput[] => {
    if (typeof value !== "object" || value === null) return [];
    const record = value as Record<string, unknown>;
    if (typeof record.videoId !== "string" || typeof record.activeLiveChatId !== "string") return [];
    return [{
      videoId: record.videoId,
      activeLiveChatId: record.activeLiveChatId,
      title: typeof record.title === "string" ? record.title : "",
      channelTitle: typeof record.channelTitle === "string" ? record.channelTitle : "",
      concurrentViewers: typeof record.concurrentViewers === "number" ? record.concurrentViewers : 0,
      ...(typeof record.country === "string" ? { country: record.country } : {}),
    }];
  });
  if (streams.length === 0) {
    throw new Error(`No livestream with activeLiveChatId was found in ${inputPath}.`);
  }
  return streams;
}
