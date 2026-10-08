import { createHash } from "node:crypto";
import path from "node:path";

import { getEnvironment } from "../config/env.js";
import { writeCsv } from "../exporters/csv.exporter.js";
import { logger } from "../utils/logger.js";
import { readJson, readNonEmptyLines, writeJson } from "../utils/file.js";
import type { ChannelProfileService } from "./channel-profile.service.js";
import { CommentService } from "./comment.service.js";
import type {
  CollectionProgress,
  VideoCollectionOptions,
  YouTubeAccountSnapshot,
  YouTubeCommentRecord,
} from "./types.js";
import { YouTubeRequestError } from "./types.js";
import { VideoService } from "./video.service.js";

const VIDEO_ID_PATTERN = /^[A-Za-z0-9_-]{6,20}$/u;

export function validateVideoIds(lines: string[]): string[] {
  const invalid = lines.filter((line) => !VIDEO_ID_PATTERN.test(line));
  if (invalid.length > 0) {
    throw new Error(`Invalid YouTube video ID(s): ${invalid.join(", ")}`);
  }
  return [...new Set(lines)];
}

export function progressPathForInput(youtubeRoot: string, inputPath: string, isDefaultInput: boolean): string {
  if (isDefaultInput) return path.join(youtubeRoot, "progress.json");
  const basename = path.basename(inputPath, path.extname(inputPath)).replace(/[^A-Za-z0-9_-]/gu, "_");
  const fingerprint = createHash("sha256").update(path.resolve(inputPath)).digest("hex").slice(0, 12);
  return path.join(youtubeRoot, `progress-${basename}-${fingerprint}.json`);
}

function emptyProgress(): CollectionProgress {
  return { completedVideos: [], failedVideos: [], lastUpdated: new Date().toISOString() };
}

function rawCommentCsvRow(record: YouTubeCommentRecord): Record<string, unknown> {
  return {
    id: record.id,
    text: record.text,
    videoId: record.videoId,
    publishedAt: record.publishedAt ?? "",
    likeCount: record.metadata.likeCount,
    authorKey: record.metadata.authorKey ?? "",
  };
}

const DAY_MILLISECONDS = 86_400_000;

export function applyAccountAge(
  records: YouTubeCommentRecord[],
  accounts: YouTubeAccountSnapshot[],
): void {
  const createdAt = new Map(accounts.map((account) => [account.authorKey, account.accountCreatedAt]));
  for (const record of records) {
    const posted = Date.parse(record.publishedAt ?? "");
    const joined = Date.parse(createdAt.get(record.metadata.authorKey ?? "") ?? "");
    if (Number.isFinite(posted) && Number.isFinite(joined)) {
      record.metadata.accountAgeDaysAtPost = Math.floor((posted - joined) / DAY_MILLISECONDS);
    }
  }
}

export class CollectorService {
  constructor(
    private readonly comments: CommentService,
    private readonly videos: VideoService,
    private readonly profiles?: ChannelProfileService,
  ) {}

  async collectFromInput(options: VideoCollectionOptions): Promise<void> {
    const environment = getEnvironment();
    const youtubeRoot = path.resolve(environment.OUTPUT_DIR, "raw/youtube");
    const defaultInputPath = path.resolve(environment.OUTPUT_DIR, "input/videos.txt");
    const inputPath = options.inputPath ? path.resolve(options.inputPath) : defaultInputPath;
    const progressPath = progressPathForInput(youtubeRoot, inputPath, inputPath === defaultInputPath);
    const allIds = validateVideoIds(await readNonEmptyLines(inputPath));
    const progress = await readJson<CollectionProgress>(progressPath, emptyProgress());
    const completed = new Set(progress.completedVideos);
    const selected = allIds
      .filter((videoId) => options.force || !completed.has(videoId))
      .slice(0, options.limit ?? environment.MAX_VIDEOS_PER_RUN);

    if (selected.length === 0) {
      logger.info("No pending videos to collect. Add IDs to the input list or use --force.");
      return;
    }

    let totalCollected = 0;
    let stoppedForQuota = false;

    for (const [index, videoId] of selected.entries()) {
      logger.info(`[${index + 1}/${selected.length}] ${videoId}`);
      try {
        const metadata = await this.videos.getMetadata(videoId);
        const records = await this.comments.collect(videoId, options.allComments);
        const videoDirectory = path.join(youtubeRoot, "videos", videoId);
        if (options.withAuthors && this.profiles) {
          const accounts = await this.profiles.snapshots(this.comments.collectedAuthors());
          applyAccountAge(records, accounts);
          await writeJson(path.join(videoDirectory, "accounts.json"), accounts);
          logger.info(`Author snapshots: ${accounts.length}`);
        }
        await writeJson(path.join(videoDirectory, "metadata.json"), metadata);
        await writeJson(path.join(videoDirectory, "comments.json"), records);
        await writeCsv(
          path.join(videoDirectory, "comments.csv"),
          ["id", "text", "videoId", "publishedAt", "likeCount", "authorKey"],
          records.map(rawCommentCsvRow),
        );

        completed.add(videoId);
        progress.completedVideos = [...completed];
        progress.failedVideos = progress.failedVideos.filter((failure) => failure.videoId !== videoId);
        totalCollected += records.length;
        logger.info(`Collected: ${records.length}`);
      } catch (error) {
        const reason = error instanceof YouTubeRequestError ? error.kind : error instanceof Error ? error.message : String(error);
        progress.failedVideos = [
          ...progress.failedVideos.filter((failure) => failure.videoId !== videoId),
          { videoId, reason },
        ];
        logger.warn(`Failed: ${videoId} (${reason})`);
        if (error instanceof YouTubeRequestError && ["quotaExceeded", "invalidApiKey"].includes(error.kind)) {
          stoppedForQuota = error.kind === "quotaExceeded";
          progress.lastUpdated = new Date().toISOString();
          await writeJson(progressPath, progress);
          logger.warn(error.kind === "quotaExceeded" ? "YouTube quota exhausted; stopping safely." : "Invalid API key; stopping batch.");
          break;
        }
      }

      progress.lastUpdated = new Date().toISOString();
      await writeJson(progressPath, progress);
    }

    logger.info(`Total collected: ${totalCollected}`);
    logger.info(`Failed videos: ${progress.failedVideos.length}`);
    logger.info(`Progress: ${progressPath}`);
    if (stoppedForQuota) logger.info("Resume after quota is available; completed videos will be skipped.");
  }
}
