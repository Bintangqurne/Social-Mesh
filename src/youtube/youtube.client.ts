import axios from "axios";

import { getEnvironment, requireYouTubeApiKey } from "../config/env.js";
import { withRetry } from "../utils/retry.js";
import { YouTubeRequestError, type YouTubeFailureKind } from "./types.js";

interface GoogleApiErrorBody {
  error?: {
    message?: string;
    errors?: Array<{ reason?: string }>;
  };
}

function classifyYouTubeError(error: unknown): YouTubeRequestError {
  if (!axios.isAxiosError<GoogleApiErrorBody>(error)) {
    return new YouTubeRequestError("apiError", error instanceof Error ? error.message : String(error));
  }

  const status = error.response?.status;
  const reason = error.response?.data?.error?.errors?.[0]?.reason ?? "";
  const message = error.response?.data?.error?.message ?? error.message;
  let kind: YouTubeFailureKind = "apiError";

  if (["quotaExceeded", "dailyLimitExceeded"].includes(reason)) kind = "quotaExceeded";
  else if (["rateLimitExceeded", "userRequestsExceedRateLimit"].includes(reason)) kind = "rateLimitExceeded";
  else if (["keyInvalid", "ipRefererBlocked", "accessNotConfigured"].includes(reason) || status === 401) kind = "invalidApiKey";
  else if (reason === "liveChatDisabled") kind = "liveChatDisabled";
  else if (reason === "liveChatEnded") kind = "liveChatEnded";
  else if (reason === "liveChatNotFound") kind = "liveChatNotFound";
  else if (reason === "commentsDisabled") kind = "commentsDisabled";
  else if (reason === "videoNotFound" || status === 404) kind = "videoNotFound";
  else if (reason === "forbidden" || status === 403) kind = "forbidden";
  else if (!error.response) kind = "networkError";
  else if ([429, 500, 502, 503, 504].includes(status ?? 0)) kind = "temporaryServerError";

  return new YouTubeRequestError(kind, message, status);
}

export class YouTubeClient {
  private requestCount = 0;

  async get<T>(resource: string, params: Record<string, string | number>): Promise<T> {
    const environment = getEnvironment();
    try {
      return await withRetry(async () => {
        this.requestCount += 1;
        const response = await axios.get<T>(`https://www.googleapis.com/youtube/v3/${resource}`, {
          params: { ...params, key: requireYouTubeApiKey() },
          timeout: 15_000,
        });
        return response.data;
      }, environment.REQUEST_RETRY_COUNT);
    } catch (error) {
      throw classifyYouTubeError(error);
    }
  }

  getRequestCount(): number {
    return this.requestCount;
  }
}
