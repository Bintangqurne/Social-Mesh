import type { DatasetRecord } from "../datasets/dataset.types.js";

export interface YouTubeListResponse<T> {
  items: T[];
  nextPageToken?: string;
  pageInfo?: { totalResults: number; resultsPerPage: number };
}

export interface YouTubeVideoItem {
  id: string;
  snippet?: {
    title?: string;
    channelTitle?: string;
    channelId?: string;
    publishedAt?: string;
    thumbnails?: Record<string, { url?: string }>;
  };
  statistics?: {
    viewCount?: string;
    commentCount?: string;
  };
  liveStreamingDetails?: {
    concurrentViewers?: string;
    activeLiveChatId?: string;
    actualStartTime?: string;
  };
}

export interface YouTubeSearchItem {
  id: { videoId?: string };
}

export interface YouTubeCommentThreadItem {
  snippet?: {
    topLevelComment?: {
      id?: string;
      snippet?: {
        textDisplay?: string;
        publishedAt?: string;
        likeCount?: number;
        authorChannelId?: { value?: string };
      };
    };
    totalReplyCount?: number;
  };
  replies?: { comments?: YouTubeCommentItem[] };
}

export interface YouTubeCommentItem {
  id?: string;
  snippet?: {
    textDisplay?: string;
    publishedAt?: string;
    likeCount?: number;
    authorChannelId?: { value?: string };
  };
}

export interface DiscoveredVideo {
  videoId: string;
  title: string;
  channelTitle: string;
  publishedAt: string;
  viewCount: number;
  commentCount: number;
}

export interface DiscoveredLivestream {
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
  liveChatAvailable: boolean;
  thumbnailUrl?: string;
  country?: string;
  isIndonesianChannel: boolean | null;
  discoveredFrom: string[];
  discoveredAt: string;
}

export type DiscoveredLiveVideo = DiscoveredLivestream;

export interface YouTubeChannelItem {
  id: string;
  snippet?: {
    title?: string;
    description?: string;
    publishedAt?: string;
    country?: string;
  };
  statistics?: {
    subscriberCount?: string;
    hiddenSubscriberCount?: boolean;
    videoCount?: string;
    viewCount?: string;
  };
}

/** Channel features of one comment author, keyed by pseudonym instead of channel ID. */
export interface YouTubeAccountSnapshot {
  authorKey: string;
  platform: "youtube";
  accountCreatedAt?: string;
  subscriberCount?: number;
  hiddenSubscriberCount: boolean;
  videoCount?: number;
  viewCount?: number;
  country?: string;
  hasBio: boolean;
  displayNameHasBrandPattern: boolean;
  observedAt: string;
}

export interface VideoMetadata {
  videoId: string;
  title: string;
  channelTitle: string;
  publishedAt: string;
  viewCount: number;
  commentCount: number;
}

export interface YouTubeCommentRecord extends DatasetRecord {
  source: "youtube";
  videoId: string;
  metadata: {
    youtubeCommentId: string;
    likeCount: number;
    parentCommentId?: string;
    authorKey?: string;
    accountAgeDaysAtPost?: number;
  };
}

export type YouTubeFailureKind =
  | "commentsDisabled"
  | "videoNotFound"
  | "videoPrivate"
  | "quotaExceeded"
  | "rateLimitExceeded"
  | "localBudgetExceeded"
  | "invalidApiKey"
  | "liveChatDisabled"
  | "liveChatEnded"
  | "liveChatNotFound"
  | "forbidden"
  | "networkError"
  | "temporaryServerError"
  | "apiError";

export class YouTubeRequestError extends Error {
  constructor(
    public readonly kind: YouTubeFailureKind,
    message: string,
    public readonly status?: number,
  ) {
    super(message);
    this.name = "YouTubeRequestError";
  }
}

export interface CollectionProgress {
  completedVideos: string[];
  failedVideos: Array<{ videoId: string; reason: string }>;
  lastUpdated: string;
}

export interface VideoCollectionOptions {
  force: boolean;
  inputPath?: string;
  limit?: number;
  allComments?: boolean;
  withAuthors?: boolean;
}
