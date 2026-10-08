import path from "node:path";

import { writeCsv } from "../exporters/csv.exporter.js";
import { readJson, writeJson } from "../utils/file.js";
import type {
  LiveChatCheckpoint,
  LiveChatGlobalProgress,
  LiveChatMetadata,
  RawLiveChatMessage,
} from "./live-chat.types.js";

const VIDEO_ID_PATTERN = /^[A-Za-z0-9_-]{6,20}$/u;
export const LIVE_CHAT_CSV_HEADERS = [
  "messageId",
  "videoId",
  "liveChatId",
  "text",
  "publishedAt",
  "messageType",
  "collectedAt",
  "authorKey",
  "authorIsVerified",
  "authorIsChatOwner",
  "authorIsChatModerator",
  "authorIsChatSponsor",
];

export function liveChatMessageToCsvRow(
  message: RawLiveChatMessage,
): Record<string, unknown> {
  return {
    messageId: message.messageId,
    videoId: message.videoId,
    liveChatId: message.liveChatId,
    text: message.text,
    publishedAt: message.publishedAt,
    messageType: message.messageType,
    collectedAt: message.collectedAt,
    authorKey: message.authorKey ?? "",
    authorIsVerified: message.authorIsVerified ?? "",
    authorIsChatOwner: message.authorIsChatOwner ?? "",
    authorIsChatModerator: message.authorIsChatModerator ?? "",
    authorIsChatSponsor: message.authorIsChatSponsor ?? "",
  };
}

function assertVideoId(videoId: string): void {
  if (!VIDEO_ID_PATTERN.test(videoId)) {
    throw new Error(`Unsafe or invalid YouTube video ID: ${videoId}`);
  }
}

export class LiveChatStorage {
  readonly liveChatRoot: string;
  readonly progressPath: string;

  constructor(outputRoot: string) {
    this.liveChatRoot = path.resolve(outputRoot, "raw/youtube/live-chat");
    this.progressPath = path.join(this.liveChatRoot, "progress.json");
  }

  streamDirectory(videoId: string): string {
    assertVideoId(videoId);
    return path.join(this.liveChatRoot, videoId);
  }

  async loadMessages(videoId: string): Promise<RawLiveChatMessage[]> {
    return readJson<RawLiveChatMessage[]>(
      path.join(this.streamDirectory(videoId), "messages.json"),
      [],
    );
  }

  async loadCheckpoint(videoId: string): Promise<LiveChatCheckpoint | undefined> {
    try {
      return await readJson<LiveChatCheckpoint>(
        path.join(this.streamDirectory(videoId), "checkpoint.json"),
      );
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
      throw error;
    }
  }

  async saveCheckpoint(checkpoint: LiveChatCheckpoint): Promise<void> {
    await writeJson(
      path.join(this.streamDirectory(checkpoint.videoId), "checkpoint.json"),
      checkpoint,
    );
  }

  async saveStream(
    videoId: string,
    messages: RawLiveChatMessage[],
    checkpoint: LiveChatCheckpoint,
    metadata: LiveChatMetadata,
  ): Promise<void> {
    const directory = this.streamDirectory(videoId);
    await Promise.all([
      writeJson(path.join(directory, "messages.json"), messages),
      writeCsv(
        path.join(directory, "messages.csv"),
        LIVE_CHAT_CSV_HEADERS,
        messages.map(liveChatMessageToCsvRow),
      ),
      writeJson(path.join(directory, "checkpoint.json"), checkpoint),
      writeJson(path.join(directory, "metadata.json"), metadata),
    ]);
  }

  async loadProgress(): Promise<LiveChatGlobalProgress> {
    return readJson<LiveChatGlobalProgress>(this.progressPath, {
      completed: [],
      ended: [],
      failed: [],
      inProgress: [],
      lastUpdated: new Date().toISOString(),
    });
  }

  async saveProgress(progress: LiveChatGlobalProgress): Promise<void> {
    await writeJson(this.progressPath, progress);
  }
}
