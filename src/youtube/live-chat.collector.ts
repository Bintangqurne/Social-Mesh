import { getEnvironment } from "../config/env.js";
import { sleep } from "../utils/sleep.js";
import type {
  LiveChatCheckpoint,
  LiveChatDiscoveryInput,
  LiveChatGlobalProgress,
  LiveChatMetadata,
  LiveChatSource,
  LiveCollectionOptions,
  LiveCollectionStatus,
  RawLiveChatMessage,
  StreamCollectionResult,
} from "./live-chat.types.js";
import { LiveChatStorage } from "./live-chat.storage.js";
import { YouTubeRequestError } from "./types.js";

export interface LiveChatCollectorSettings {
  maxMessages: number;
  durationMilliseconds: number;
  concurrency: number;
}

export interface LiveChatCollectorObserver {
  onStreamStart?(stream: LiveChatDiscoveryInput, index: number, total: number): void;
  onStreamComplete?(stream: LiveChatDiscoveryInput, result: StreamCollectionResult): void;
  onStreamSkipped?(stream: LiveChatDiscoveryInput, status: LiveCollectionStatus): void;
}

function defaultSettings(): LiveChatCollectorSettings {
  const environment = getEnvironment();
  return {
    maxMessages: environment.MAX_MESSAGES_PER_LIVE,
    durationMilliseconds: environment.LIVE_COLLECTION_DURATION_SECONDS * 1_000,
    concurrency: environment.LIVE_COLLECTION_CONCURRENCY,
  };
}

function countMessageTypes(messages: RawLiveChatMessage[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const message of messages) {
    counts[message.messageType] = (counts[message.messageType] ?? 0) + 1;
  }
  return counts;
}

function statusCategory(status: LiveCollectionStatus): keyof Pick<
  LiveChatGlobalProgress,
  "completed" | "ended" | "failed" | "inProgress"
> {
  if (status === "COMPLETED") return "completed";
  if (status === "ENDED") return "ended";
  if (status === "FAILED") return "failed";
  return "inProgress";
}

export function deduplicateLiveChatMessages(
  existing: RawLiveChatMessage[],
  incoming: RawLiveChatMessage[],
  maximum: number,
): RawLiveChatMessage[] {
  const seen = new Set(existing.map((message) => message.messageId));
  const merged = [...existing];
  for (const message of incoming) {
    if (seen.has(message.messageId)) continue;
    seen.add(message.messageId);
    merged.push(message);
    if (merged.length >= maximum) break;
  }
  return merged;
}

export function textLiveChatMessages(messages: RawLiveChatMessage[]): RawLiveChatMessage[] {
  return messages.filter(
    (message) => message.messageType === "textMessageEvent" && message.text.trim().length > 0,
  );
}

export class LiveChatCollector {
  private shutdownRequested = false;
  private readonly shutdownWaiters = new Set<() => void>();
  private progressWrite: Promise<void> = Promise.resolve();

  constructor(
    private readonly source: LiveChatSource,
    private readonly storage: LiveChatStorage,
    private readonly settings: LiveChatCollectorSettings = defaultSettings(),
    private readonly now: () => number = () => Date.now(),
    private readonly sleeper: (milliseconds: number) => Promise<void> = sleep,
  ) {}

  requestShutdown(): void {
    this.shutdownRequested = true;
    for (const wake of this.shutdownWaiters) wake();
    this.shutdownWaiters.clear();
  }

  async collect(
    streams: LiveChatDiscoveryInput[],
    options: LiveCollectionOptions,
    observer: LiveChatCollectorObserver = {},
  ): Promise<StreamCollectionResult[]> {
    const selected = this.selectStreams(streams, options);
    const progress = await this.storage.loadProgress();
    const queue = [...selected];
    const results: StreamCollectionResult[] = [];
    let nextIndex = 0;

    const worker = async (): Promise<void> => {
      while (!this.shutdownRequested) {
        const stream = queue.shift();
        if (!stream) return;
        const index = nextIndex;
        nextIndex += 1;
        const checkpoint = await this.storage.loadCheckpoint(stream.videoId);
        const shouldSkipEnded = !options.force && checkpoint?.status === "ENDED";
        const shouldSkipCompleted = !options.force
          && !options.resumeCompleted
          && checkpoint?.status === "COMPLETED";
        if (checkpoint && (shouldSkipEnded || shouldSkipCompleted)) {
          observer.onStreamSkipped?.(stream, checkpoint.status);
          await this.updateProgress(progress, stream.videoId, checkpoint.status);
          continue;
        }

        observer.onStreamStart?.(stream, index + 1, selected.length);
        const result = await this.collectStream(stream, options, checkpoint);
        results.push(result);
        observer.onStreamComplete?.(stream, result);
        await this.updateProgress(progress, stream.videoId, result.status);
        if (this.shutdownRequested) return;
      }
    };

    const workerCount = Math.min(this.settings.concurrency, selected.length);
    await Promise.all(Array.from({ length: workerCount }, worker));
    await this.progressWrite;
    progress.lastUpdated = new Date(this.now()).toISOString();
    await this.storage.saveProgress(progress);
    return results;
  }

  private selectStreams(
    streams: LiveChatDiscoveryInput[],
    options: LiveCollectionOptions,
  ): LiveChatDiscoveryInput[] {
    let selected = streams.filter((stream) => Boolean(stream.activeLiveChatId));
    if (options.videoId) {
      selected = selected.filter((stream) => stream.videoId === options.videoId);
      if (selected.length === 0) {
        throw new Error(`Video ${options.videoId} is not present in live-with-chat.json.`);
      }
    }
    if (options.limit !== undefined) selected = selected.slice(0, options.limit);
    return selected;
  }

  private async collectStream(
    stream: LiveChatDiscoveryInput,
    options: LiveCollectionOptions,
    previous?: LiveChatCheckpoint,
  ): Promise<StreamCollectionResult> {
    const existing = await this.storage.loadMessages(stream.videoId);
    let messages = deduplicateLiveChatMessages([], existing, this.settings.maxMessages);
    const collectionStartedAt = new Date(this.now()).toISOString();
    const startedAt = this.now();
    let checkpoint: LiveChatCheckpoint = {
      videoId: stream.videoId,
      liveChatId: stream.activeLiveChatId,
      ...(previous?.nextPageToken && !options.force ? { nextPageToken: previous.nextPageToken } : {}),
      messagesCollected: messages.length,
      lastCollectedAt: collectionStartedAt,
      status: "IN_PROGRESS",
      messageTypeCounts: countMessageTypes(messages),
    };
    let metadata = this.metadata(stream, options.mode, collectionStartedAt, messages.length);
    await this.storage.saveStream(stream.videoId, messages, checkpoint, metadata);

    try {
      while (!this.shutdownRequested) {
        if (messages.length >= this.settings.maxMessages) {
          checkpoint = { ...checkpoint, status: "COMPLETED" };
          break;
        }
        if (this.now() - startedAt >= this.settings.durationMilliseconds && options.mode === "monitor") {
          checkpoint = { ...checkpoint, status: "COMPLETED" };
          break;
        }

        const page = await this.source.fetchPage(
          stream.videoId,
          stream.activeLiveChatId,
          checkpoint.nextPageToken,
        );
        messages = deduplicateLiveChatMessages(messages, page.messages, this.settings.maxMessages);
        checkpoint = {
          videoId: stream.videoId,
          liveChatId: stream.activeLiveChatId,
          ...(page.nextPageToken ? { nextPageToken: page.nextPageToken } : {}),
          messagesCollected: messages.length,
          lastCollectedAt: new Date(this.now()).toISOString(),
          status: "IN_PROGRESS",
          messageTypeCounts: countMessageTypes(messages),
        };
        metadata = { ...metadata, messagesCollected: messages.length };
        await this.storage.saveStream(stream.videoId, messages, checkpoint, metadata);

        if (page.offlineAt) {
          checkpoint = { ...checkpoint, status: "ENDED", endReason: "offlineAt" };
          break;
        }
        if (options.mode === "snapshot" || messages.length >= this.settings.maxMessages || !page.nextPageToken) {
          checkpoint = { ...checkpoint, status: "COMPLETED" };
          break;
        }

        const remaining = this.settings.durationMilliseconds - (this.now() - startedAt);
        if (remaining <= 0) {
          checkpoint = { ...checkpoint, status: "COMPLETED" };
          break;
        }
        await this.waitForPoll(Math.min(page.pollingIntervalMillis, remaining));
      }

      if (this.shutdownRequested && checkpoint.status === "IN_PROGRESS") {
        checkpoint = { ...checkpoint, status: "IN_PROGRESS" };
      } else if (checkpoint.status === "IN_PROGRESS") {
        checkpoint = { ...checkpoint, status: "COMPLETED" };
      }
    } catch (error) {
      const reason = error instanceof YouTubeRequestError ? error.kind : error instanceof Error ? error.message : String(error);
      const ended = error instanceof YouTubeRequestError
        && ["liveChatEnded", "liveChatDisabled", "liveChatNotFound"].includes(error.kind);
      checkpoint = {
        ...checkpoint,
        status: ended ? "ENDED" : "FAILED",
        ...(ended ? { endReason: reason } : { lastError: reason }),
        lastCollectedAt: new Date(this.now()).toISOString(),
      };
      if (error instanceof YouTubeRequestError
        && ["quotaExceeded", "invalidApiKey", "localBudgetExceeded"].includes(error.kind)) {
        this.requestShutdown();
      }
    }

    const finished = checkpoint.status !== "IN_PROGRESS";
    metadata = {
      ...metadata,
      messagesCollected: messages.length,
      ...(finished ? { collectionFinishedAt: new Date(this.now()).toISOString() } : {}),
    };
    await this.storage.saveStream(stream.videoId, messages, checkpoint, metadata);
    return {
      videoId: stream.videoId,
      status: checkpoint.status,
      messagesCollected: messages.length,
      textMessages: textLiveChatMessages(messages).length,
      ...(checkpoint.endReason ? { endReason: checkpoint.endReason } : {}),
      ...(checkpoint.lastError ? { errorReason: checkpoint.lastError } : {}),
    };
  }

  private metadata(
    stream: LiveChatDiscoveryInput,
    mode: LiveCollectionOptions["mode"],
    collectionStartedAt: string,
    messagesCollected: number,
  ): LiveChatMetadata {
    return {
      videoId: stream.videoId,
      liveChatId: stream.activeLiveChatId,
      title: stream.title,
      channelTitle: stream.channelTitle,
      ...(stream.country ? { country: stream.country } : {}),
      concurrentViewersAtDiscovery: stream.concurrentViewers,
      collectionMode: mode,
      collectionStartedAt,
      messagesCollected,
    };
  }

  private async updateProgress(
    progress: LiveChatGlobalProgress,
    videoId: string,
    status: LiveCollectionStatus,
  ): Promise<void> {
    for (const category of ["completed", "ended", "failed", "inProgress"] as const) {
      progress[category] = progress[category].filter((id) => id !== videoId);
    }
    progress[statusCategory(status)].push(videoId);
    progress.lastUpdated = new Date(this.now()).toISOString();
    const snapshot: LiveChatGlobalProgress = {
      completed: [...progress.completed],
      ended: [...progress.ended],
      failed: [...progress.failed],
      inProgress: [...progress.inProgress],
      lastUpdated: progress.lastUpdated,
    };
    this.progressWrite = this.progressWrite.then(() => this.storage.saveProgress(snapshot));
    await this.progressWrite;
  }

  private async waitForPoll(milliseconds: number): Promise<void> {
    if (milliseconds <= 0 || this.shutdownRequested) return;
    let wake: (() => void) | undefined;
    try {
      await Promise.race([
        this.sleeper(milliseconds),
        new Promise<void>((resolve) => {
          wake = resolve;
          this.shutdownWaiters.add(resolve);
        }),
      ]);
    } finally {
      if (wake) this.shutdownWaiters.delete(wake);
    }
  }
}
