import { randomUUID } from "node:crypto";

import { getEnvironment } from "../config/env.js";
import { authorKey } from "../utils/author-key.js";
import { sleep } from "../utils/sleep.js";
import type {
  YouTubeCommentItem,
  YouTubeCommentRecord,
  YouTubeCommentThreadItem,
  YouTubeListResponse,
} from "./types.js";
import type { YouTubeClient } from "./youtube.client.js";

export class CommentService {
  constructor(private readonly client: Pick<YouTubeClient, "get">) {}

  /** Channel IDs seen during the last collect(), keyed by pseudonym; never persisted. */
  private authors = new Map<string, string>();

  collectedAuthors(): Map<string, string> {
    return this.authors;
  }

  async collect(videoId: string, allComments = false): Promise<YouTubeCommentRecord[]> {
    this.authors = new Map();
    const { MAX_COMMENTS_PER_VIDEO, COMMENT_REQUEST_DELAY_MS } = getEnvironment();
    const maximum = allComments ? Number.POSITIVE_INFINITY : MAX_COMMENTS_PER_VIDEO;
    const records: YouTubeCommentRecord[] = [];
    const seen = new Set<string>();
    let pageToken: string | undefined;

    do {
      const remaining = maximum - records.length;
      const params: Record<string, string | number> = {
        part: "snippet,replies",
        maxResults: Math.min(100, remaining),
        textFormat: "plainText",
        videoId,
      };
      if (pageToken) params.pageToken = pageToken;

      const page = await this.client.get<YouTubeListResponse<YouTubeCommentThreadItem>>(
        "commentThreads",
        params,
      );
      for (const item of page.items) {
        const comment = item.snippet?.topLevelComment;
        const topLevelId = this.appendComment(records, seen, videoId, comment, undefined, maximum);
        if (records.length >= maximum) break;

        const embeddedReplies = item.replies?.comments ?? [];
        for (const reply of embeddedReplies) {
          this.appendComment(records, seen, videoId, reply, topLevelId, maximum);
          if (records.length >= maximum) break;
        }
        if (records.length >= maximum) break;

        const totalReplies = item.snippet?.totalReplyCount ?? 0;
        if (topLevelId && totalReplies > embeddedReplies.length) {
          await this.collectRemainingReplies(videoId, topLevelId, records, seen, maximum);
          if (records.length >= maximum) break;
        }
      }

      pageToken = page.nextPageToken;
      if (pageToken && records.length < maximum && COMMENT_REQUEST_DELAY_MS > 0) {
        await sleep(COMMENT_REQUEST_DELAY_MS);
      }
    } while (pageToken && records.length < maximum);

    return records;
  }

  private appendComment(
    records: YouTubeCommentRecord[],
    seen: Set<string>,
    videoId: string,
    comment: YouTubeCommentItem | undefined,
    parentCommentId: string | undefined,
    maximum: number,
  ): string | undefined {
    const snippet = comment?.snippet;
    if (!snippet?.textDisplay || records.length >= maximum) return comment?.id;
    const youtubeCommentId = comment?.id ?? randomUUID();
    if (seen.has(youtubeCommentId)) return youtubeCommentId;
    seen.add(youtubeCommentId);
    const channelId = snippet.authorChannelId?.value;
    const key = authorKey("youtube", channelId);
    if (key && channelId) this.authors.set(key, channelId);
    records.push({
      id: youtubeCommentId,
      text: snippet.textDisplay,
      normalizedText: "",
      source: "youtube",
      videoId,
      ...(snippet.publishedAt ? { publishedAt: snippet.publishedAt } : {}),
      metadata: {
        youtubeCommentId,
        likeCount: snippet.likeCount ?? 0,
        ...(parentCommentId ? { parentCommentId } : {}),
        ...(key ? { authorKey: key } : {}),
      },
    });
    return youtubeCommentId;
  }

  private async collectRemainingReplies(
    videoId: string,
    parentCommentId: string,
    records: YouTubeCommentRecord[],
    seen: Set<string>,
    maximum: number,
  ): Promise<void> {
    const { COMMENT_REQUEST_DELAY_MS } = getEnvironment();
    let pageToken: string | undefined;
    do {
      const page = await this.client.get<YouTubeListResponse<YouTubeCommentItem>>("comments", {
        part: "snippet",
        parentId: parentCommentId,
        maxResults: Math.min(100, maximum - records.length),
        textFormat: "plainText",
        ...(pageToken ? { pageToken } : {}),
      });
      for (const reply of page.items) {
        this.appendComment(records, seen, videoId, reply, parentCommentId, maximum);
        if (records.length >= maximum) return;
      }
      pageToken = page.nextPageToken;
      if (pageToken && records.length < maximum && COMMENT_REQUEST_DELAY_MS > 0) {
        await sleep(COMMENT_REQUEST_DELAY_MS);
      }
    } while (pageToken && records.length < maximum);
  }
}
