export interface RawLiveChatMessage {
  messageId: string;
  videoId: string;
  liveChatId: string;
  text: string;
  publishedAt: string;
  messageType: string;
  collectedAt: string;
  hasDisplayContent?: boolean;
  authorKey?: string;
  authorIsVerified?: boolean;
  authorIsChatOwner?: boolean;
  authorIsChatModerator?: boolean;
  authorIsChatSponsor?: boolean;
}

export interface YouTubeLiveChatMessageItem {
  id?: string;
  snippet?: {
    type?: string;
    publishedAt?: string;
    displayMessage?: string;
    hasDisplayContent?: boolean;
  };
  authorDetails?: {
    channelId?: string;
    isVerified?: boolean;
    isChatOwner?: boolean;
    isChatModerator?: boolean;
    isChatSponsor?: boolean;
  };
}

export interface YouTubeLiveChatResponse {
  items: YouTubeLiveChatMessageItem[];
  nextPageToken?: string;
  pollingIntervalMillis?: number;
  offlineAt?: string;
}

export interface LiveChatPage {
  messages: RawLiveChatMessage[];
  nextPageToken?: string;
  pollingIntervalMillis: number;
  offlineAt?: string;
}

export interface LiveChatSource {
  fetchPage(
    videoId: string,
    liveChatId: string,
    pageToken?: string,
  ): Promise<LiveChatPage>;
}

export type LiveCollectionMode = "snapshot" | "monitor";
export type LiveCollectionStatus = "PENDING" | "IN_PROGRESS" | "COMPLETED" | "ENDED" | "FAILED";

export interface LiveChatCheckpoint {
  videoId: string;
  liveChatId: string;
  nextPageToken?: string;
  messagesCollected: number;
  lastCollectedAt: string;
  status: LiveCollectionStatus;
  messageTypeCounts: Record<string, number>;
  endReason?: string;
  lastError?: string;
}

export interface LiveChatMetadata {
  videoId: string;
  liveChatId: string;
  title: string;
  channelTitle: string;
  country?: string;
  concurrentViewersAtDiscovery: number;
  collectionMode: LiveCollectionMode;
  collectionStartedAt: string;
  collectionFinishedAt?: string;
  messagesCollected: number;
}

export interface LiveChatDiscoveryInput {
  videoId: string;
  activeLiveChatId: string;
  title: string;
  channelTitle: string;
  concurrentViewers: number;
  country?: string;
}

export interface LiveChatGlobalProgress {
  completed: string[];
  ended: string[];
  failed: string[];
  inProgress: string[];
  lastUpdated: string;
}

export interface LiveCollectionOptions {
  mode: LiveCollectionMode;
  limit?: number;
  videoId?: string;
  inputPath?: string;
  resumeCompleted?: boolean;
  force: boolean;
}

export interface StreamCollectionResult {
  videoId: string;
  status: LiveCollectionStatus;
  messagesCollected: number;
  textMessages: number;
  endReason?: string;
  errorReason?: string;
}
