import axios from "axios";

import { sleep } from "./sleep.js";

const RETRYABLE_STATUS_CODES = new Set([429, 500, 502, 503, 504]);
const RETRYABLE_API_REASONS = new Set(["rateLimitExceeded", "userRequestsExceedRateLimit"]);

export function isRetryableError(error: unknown): boolean {
  if (!axios.isAxiosError(error)) return false;
  if (!error.response) return error.code === "ECONNABORTED" || error.code === "ETIMEDOUT" || error.code === "ECONNRESET";
  const data = error.response.data as { error?: { errors?: Array<{ reason?: string }> } } | undefined;
  const reason = data?.error?.errors?.[0]?.reason;
  if (reason && RETRYABLE_API_REASONS.has(reason)) return true;
  return RETRYABLE_STATUS_CODES.has(error.response.status);
}

export async function withRetry<T>(operation: () => Promise<T>, retryCount: number): Promise<T> {
  let retries = 0;
  while (true) {
    try {
      return await operation();
    } catch (error) {
      if (!isRetryableError(error) || retries >= retryCount) throw error;
      await sleep(1_000 * 2 ** retries);
      retries += 1;
    }
  }
}
