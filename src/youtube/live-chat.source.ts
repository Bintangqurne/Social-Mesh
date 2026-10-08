import { getEnvironment } from "../config/env.js";
import { authorKey } from "../utils/author-key.js";
import type {
  LiveChatPage,
  LiveChatSource,
  RawLiveChatMessage,
  YouTubeLiveChatResponse,
} from "./live-chat.types.js";
import type { YouTubeClient } from "./youtube.client.js";

export class PollingLiveChatSource implements LiveChatSource {
  constructor(
    private readonly client: Pick<YouTubeClient, "get">,
    private readonly now: () => Date = () => new Date(),
  ) {}

  async fetchPage(
    videoId: string,
    liveChatId: string,
    pageToken?: string,
  ): Promise<LiveChatPage> {
    const params: Record<string, string | number> = {
      liveChatId,
      part: "snippet,authorDetails",
      maxResults: getEnvironment().LIVE_CHAT_MAX_RESULTS,
    };
    if (pageToken) params.pageToken = pageToken;
    const response = await this.client.get<YouTubeLiveChatResponse>("liveChat/messages", params);
    const collectedAt = this.now().toISOString();
    const messages: RawLiveChatMessage[] = [];

    for (const item of response.items ?? []) {
      const messageId = item.id;
      const snippet = item.snippet;
      if (!messageId || !snippet) continue;
      const message: RawLiveChatMessage = {
        messageId,
        videoId,
        liveChatId,
        text: snippet.displayMessage ?? "",
        publishedAt: snippet.publishedAt ?? "",
        messageType: snippet.type ?? "unknown",
        collectedAt,
      };
      const author = item.authorDetails;
      const key = authorKey("youtube", author?.channelId);
      if (key) {
        message.authorKey = key;
        message.authorIsVerified = author?.isVerified === true;
        message.authorIsChatOwner = author?.isChatOwner === true;
        message.authorIsChatModerator = author?.isChatModerator === true;
        message.authorIsChatSponsor = author?.isChatSponsor === true;
      }
      messages.push(
        snippet.hasDisplayContent === undefined
          ? message
          : { ...message, hasDisplayContent: snippet.hasDisplayContent },
      );
    }

    return {
      messages,
      pollingIntervalMillis: Math.max(0, response.pollingIntervalMillis ?? 0),
      ...(response.nextPageToken ? { nextPageToken: response.nextPageToken } : {}),
      ...(response.offlineAt ? { offlineAt: response.offlineAt } : {}),
    };
  }
}
