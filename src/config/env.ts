import "dotenv/config";

import { z } from "zod";

const numberFromEnv = (fallback: number) =>
  z.preprocess(
    (value) => (value === undefined || value === "" ? fallback : value),
    z.coerce.number().int().nonnegative(),
  );

const booleanFromEnv = (fallback: boolean) => z.preprocess(
  (value) => (value === undefined || value === "" ? String(fallback) : value),
  z.enum(["true", "false"]).transform((value) => value === "true"),
);

const ratioFromEnv = (fallback: number) => z.preprocess(
  (value) => (value === undefined || value === "" ? fallback : value),
  z.coerce.number().min(0).max(1),
);

const envSchema = z.object({
  YOUTUBE_API_KEY: z.string().trim().optional().transform((value) => value || undefined),
  MAX_COMMENTS_PER_VIDEO: numberFromEnv(1_000).pipe(z.number().positive()),
  MAX_VIDEOS_PER_RUN: numberFromEnv(100).pipe(z.number().positive()),
  COMMENT_REQUEST_DELAY_MS: numberFromEnv(100),
  REQUEST_RETRY_COUNT: numberFromEnv(3),
  MAX_MESSAGES_PER_LIVE: numberFromEnv(5_000).pipe(z.number().positive()),
  LIVE_COLLECTION_DURATION_SECONDS: numberFromEnv(300).pipe(z.number().positive()),
  LIVE_COLLECTION_CONCURRENCY: numberFromEnv(3).pipe(z.number().positive().max(10)),
  LIVE_CHAT_MAX_RESULTS: numberFromEnv(2_000).pipe(z.number().positive().max(2_000)),
  PRESCAN_MESSAGES_PER_LIVE: numberFromEnv(300).pipe(z.number().positive()),
  PRESCAN_MAX_DURATION_SECONDS: numberFromEnv(30).pipe(z.number().positive()),
  PRESCAN_PROMOTION_SCORE: numberFromEnv(70).pipe(z.number().max(100)),
  PRESCAN_UNCERTAIN_SCORE: numberFromEnv(40).pipe(z.number().max(100)),
  PRESCAN_MIN_STREAM_SCORE: numberFromEnv(50).pipe(z.number().max(100)),
  PRESCAN_CACHE_TTL_MINUTES: numberFromEnv(60).pipe(z.number().positive()),
  PRESCAN_MEDIUM_SCORE: numberFromEnv(20).pipe(z.number().max(100)),
  PRESCAN_HIGH_SCORE: numberFromEnv(50).pipe(z.number().max(100)),
  PRESCAN_VERY_HIGH_SCORE: numberFromEnv(75).pipe(z.number().max(100)),
  CONTINUOUS_DISCOVERY_INTERVAL_MINUTES: numberFromEnv(15).pipe(z.number().positive()),
  CONTINUOUS_CYCLE_INTERVAL_MINUTES: numberFromEnv(15).pipe(z.number().positive()),
  CONTINUOUS_TOP_CANDIDATES: numberFromEnv(20).pipe(z.number().positive()),
  CONTINUOUS_COLLECT_MEDIUM_RISK: booleanFromEnv(false),
  CONTINUOUS_MAX_API_REQUESTS_PER_CYCLE: numberFromEnv(500).pipe(z.number().positive()),
  CONTINUOUS_MAX_API_REQUESTS_PER_RUN: numberFromEnv(5_000).pipe(z.number().positive()),
  SYNTHETIC_SEED: numberFromEnv(1_337),
  SYNTHETIC_DATASET_SIZE: numberFromEnv(20_000).pipe(z.number().positive()),
  SYNTHETIC_PROMOTION_RATIO: ratioFromEnv(0.45),
  SYNTHETIC_DISCUSSION_RATIO: ratioFromEnv(0.15),
  SYNTHETIC_NON_JUDOL_RATIO: ratioFromEnv(0.30),
  SYNTHETIC_UNCERTAIN_RATIO: ratioFromEnv(0.10),
  SYNTHETIC_OBFUSCATION_RATE: ratioFromEnv(0.25),
  SYNTHETIC_TYPO_RATE: ratioFromEnv(0.10),
  SYNTHETIC_EMOJI_RATE: ratioFromEnv(0.25),
  SYNTHETIC_MIN_TEXT_LENGTH: numberFromEnv(8).pipe(z.number().positive()),
  HARD_NEGATIVE_SIZE: numberFromEnv(5_000).pipe(z.number().positive()),
  MAX_SYNTHETIC_RATIO: ratioFromEnv(0.40),
  CANDIDATE_THRESHOLD: numberFromEnv(40),
  NEGATIVE_SAMPLE_SIZE: numberFromEnv(10_000),
  RANDOM_SEED: numberFromEnv(2026),
  OUTPUT_DIR: z.string().trim().min(1).default("./data"),
});

export type Environment = z.infer<typeof envSchema>;

let cachedEnvironment: Environment | undefined;

export function getEnvironment(): Environment {
  if (cachedEnvironment) return cachedEnvironment;

  const result = envSchema.safeParse(process.env);
  if (!result.success) {
    const details = result.error.issues
      .map((issue) => `${issue.path.join(".")}: ${issue.message}`)
      .join("; ");
    throw new Error(`Invalid environment configuration: ${details}`);
  }

  cachedEnvironment = result.data;
  return cachedEnvironment;
}

export function requireYouTubeApiKey(): string {
  const key = getEnvironment().YOUTUBE_API_KEY;
  if (!key) {
    throw new Error("YOUTUBE_API_KEY is required for YouTube commands. Add it to .env.");
  }
  return key;
}
