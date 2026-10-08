import { readdir } from "node:fs/promises";
import path from "node:path";

import { writeCsv } from "../exporters/csv.exporter.js";
import { writeJsonExport } from "../exporters/json.exporter.js";
import { readCsvRows } from "../importers/csv.importer.js";
import { readJson, writeJson } from "../utils/file.js";
import { textLiveChatMessages } from "./live-chat.collector.js";
import { LIVE_CHAT_CSV_HEADERS, liveChatMessageToCsvRow } from "./live-chat.storage.js";
import type {
  LiveChatGlobalProgress,
  RawLiveChatMessage,
} from "./live-chat.types.js";

export interface LiveChatCollectionReport {
  streamsProcessed: number;
  streamsCompleted: number;
  streamsEnded: number;
  streamsFailed: number;
  totalMessages: number;
  textMessages: number;
  uniqueMessages: number;
  averageMessagesPerStream: number;
  topStreams: Array<{ videoId: string; messages: number }>;
  collectedAt: string;
}

function rowToMessage(row: Record<string, unknown>): RawLiveChatMessage | undefined {
  const messageId = String(row.messageId ?? "");
  const videoId = String(row.videoId ?? "");
  if (!messageId || !videoId) return undefined;
  const flag = (value: unknown): boolean => String(value) === "true";
  const author = String(row.authorKey ?? "");
  return {
    ...(author
      ? {
          authorKey: author,
          authorIsVerified: flag(row.authorIsVerified),
          authorIsChatOwner: flag(row.authorIsChatOwner),
          authorIsChatModerator: flag(row.authorIsChatModerator),
          authorIsChatSponsor: flag(row.authorIsChatSponsor),
        }
      : {}),
    messageId,
    videoId,
    liveChatId: String(row.liveChatId ?? ""),
    text: String(row.text ?? ""),
    publishedAt: String(row.publishedAt ?? ""),
    messageType: String(row.messageType ?? "unknown"),
    collectedAt: String(row.collectedAt ?? ""),
  };
}

export function combineLiveChatMessages(
  streams: RawLiveChatMessage[][],
): { messages: RawLiveChatMessage[]; totalMessages: number } {
  const unique = new Map<string, RawLiveChatMessage>();
  let totalMessages = 0;
  for (const messages of streams) {
    for (const message of messages) {
      totalMessages += 1;
      if (!unique.has(message.messageId)) unique.set(message.messageId, message);
    }
  }
  return { messages: [...unique.values()], totalMessages };
}

export class LiveChatCombiner {
  constructor(private readonly outputRoot: string) {}

  async combine(): Promise<LiveChatCollectionReport> {
    const root = path.resolve(this.outputRoot);
    const liveChatRoot = path.join(root, "raw/youtube/live-chat");
    let streamDirectories: string[] = [];
    try {
      streamDirectories = (await readdir(liveChatRoot, { withFileTypes: true }))
        .filter((entry) => entry.isDirectory())
        .map((entry) => entry.name)
        .sort();
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }

    const perStream: RawLiveChatMessage[][] = [];
    for (const videoId of streamDirectories) {
      try {
        const rows = await readCsvRows(path.join(liveChatRoot, videoId, "messages.csv"));
        perStream.push(rows.flatMap((row) => {
          const message = rowToMessage(row);
          return message ? [message] : [];
        }));
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
      }
    }

    const combined = combineLiveChatMessages(perStream);
    const textMessages = textLiveChatMessages(combined.messages);
    const progress = await readJson<LiveChatGlobalProgress>(path.join(liveChatRoot, "progress.json"), {
      completed: [],
      ended: [],
      failed: [],
      inProgress: [],
      lastUpdated: "",
    });
    const countsByVideo = new Map<string, number>();
    for (const message of combined.messages) {
      countsByVideo.set(message.videoId, (countsByVideo.get(message.videoId) ?? 0) + 1);
    }
    const report: LiveChatCollectionReport = {
      streamsProcessed: new Set([
        ...progress.completed,
        ...progress.ended,
        ...progress.failed,
        ...progress.inProgress,
      ]).size,
      streamsCompleted: progress.completed.length,
      streamsEnded: progress.ended.length,
      streamsFailed: progress.failed.length,
      totalMessages: combined.totalMessages,
      textMessages: textMessages.length,
      uniqueMessages: combined.messages.length,
      averageMessagesPerStream: streamDirectories.length === 0
        ? 0
        : Number((combined.messages.length / streamDirectories.length).toFixed(2)),
      topStreams: [...countsByVideo.entries()]
        .sort((left, right) => right[1] - left[1])
        .slice(0, 20)
        .map(([videoId, messages]) => ({ videoId, messages })),
      collectedAt: new Date().toISOString(),
    };

    await Promise.all([
      writeCsv(
        path.join(root, "raw/youtube/all-live-chat.csv"),
        LIVE_CHAT_CSV_HEADERS,
        combined.messages.map(liveChatMessageToCsvRow),
      ),
      writeJsonExport(path.join(root, "raw/youtube/all-live-chat.json"), combined.messages),
      writeCsv(
        path.join(root, "raw/youtube/live-chat-text.csv"),
        ["messageId", "videoId", "text", "publishedAt", "collectedAt", "authorKey"],
        textMessages.map((message) => ({
          messageId: message.messageId,
          videoId: message.videoId,
          text: message.text,
          publishedAt: message.publishedAt,
          collectedAt: message.collectedAt,
          authorKey: message.authorKey ?? "",
        })),
      ),
      writeJson(path.join(root, "reports/live-chat-collection.json"), report),
    ]);
    return report;
  }
}
