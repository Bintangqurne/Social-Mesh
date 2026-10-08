import { logger } from "../utils/logger.js";
import { getEnvironment } from "../config/env.js";
import { YouTubeContinuousPipeline } from "../continuous/continuous.pipeline.js";
import { ContinuousRunner } from "../continuous/continuous-runner.js";
import { ContinuousStorage } from "../continuous/continuous.storage.js";
import type { ContinuousRunOptions } from "../continuous/continuous.types.js";
import { DatasetCommands } from "./commands/dataset.commands.js";
import { YouTubeCommands } from "./commands/youtube.commands.js";
import type { LiveCollectionMode, LiveCollectionOptions } from "../youtube/live-chat.types.js";
import type { LivePrescanOptions } from "../prescan/live-prescan.service.js";
import { syntheticLabels, type SyntheticDifficulty, type SyntheticLabel } from "../synthetic/templates.js";
import type { SyntheticCommandOptions } from "../datasets/dataset.service.js";
import type { VideoCollectionOptions } from "../youtube/types.js";

const HELP = `Judol Dataset Builder

Usage: npm run dataset -- <command> [options]

YouTube commands:
  discover:videos   Discover popular videos in Indonesia
  discover:live     Discover active livestreams in Indonesia
  prescan:live      Rank livestreams by judol promotion indications
  collect:videos    Collect comments and replies from a video-ID list
                    (--authors also snapshots each author's channel age and size)
  collect:live      Collect live-chat messages (snapshot by default)
  run:continuous    Discover, prescan, collect, and combine until stopped
  generate:synthetic Generate deterministic synthetic Indonesian training data
  generate:hard-negatives Generate targeted synthetic hard negatives
  quota             Show the local YouTube request counter

Dataset commands:
  import            Import configured local CSV/JSON files
  combine:youtube   Combine collected per-video comments
  combine:live      Combine collected live-chat messages
  normalize         Normalize raw records while preserving text
  dedupe            Remove duplicate IDs and normalized text
  candidates        Score and export candidate records
  merge             Create the merged dataset
  sample:negative   Export a reproducible low-score sample
  stats             Print and save dataset statistics
  export            Export final CSV and JSON
  pipeline          Run import through export (never collects YouTube)

Continuous options:
  --hours <number>  Stop after approximately this many hours
  --cycles <number> Stop after this many cycles
  --verbose         Print detailed phase logs to the terminal

Synthetic options:
  --size <integer>  Override generated record count
  --seed <integer>  Override deterministic generation seed
  --label <label>   Generate one target label only
  --difficulty <level> Generate easy, medium, or hard templates
  --include-synthetic Include generated records in merge`;

function flagValue(flags: string[], name: string): string | undefined {
  const index = flags.indexOf(name);
  return index >= 0 ? flags[index + 1] : undefined;
}

function liveCollectionOptions(flags: string[]): LiveCollectionOptions {
  const mode = flagValue(flags, "--mode") ?? "snapshot";
  if (!(["snapshot", "monitor"] as string[]).includes(mode)) {
    throw new Error(`Invalid --mode ${mode}. Use snapshot or monitor.`);
  }
  const rawLimit = flagValue(flags, "--limit");
  const limit = rawLimit === undefined ? undefined : Number(rawLimit);
  if (limit !== undefined && (!Number.isInteger(limit) || limit <= 0)) {
    throw new Error("--limit must be a positive integer.");
  }
  const videoId = flagValue(flags, "--video");
  const inputPath = flagValue(flags, "--input");
  return {
    mode: mode as LiveCollectionMode,
    ...(limit === undefined ? {} : { limit }),
    ...(videoId ? { videoId } : {}),
    ...(inputPath ? { inputPath } : {}),
    force: flags.includes("--force"),
  };
}

function videoCollectionOptions(flags: string[]): VideoCollectionOptions {
  const all = flags.includes("--all");
  const limit = positiveIntegerFlag(flags, "--limit");
  if (all && limit !== undefined) throw new Error("Use either --all or --limit, not both.");
  const inputPath = flagValue(flags, "--input");
  return {
    force: flags.includes("--force"),
    withAuthors: flags.includes("--authors"),
    ...(inputPath ? { inputPath } : {}),
    ...(all ? { limit: Number.MAX_SAFE_INTEGER, allComments: true } : limit === undefined ? {} : { limit }),
  };
}

function positiveIntegerFlag(flags: string[], name: string): number | undefined {
  const raw = flagValue(flags, name);
  if (raw === undefined) return undefined;
  const value = Number(raw);
  if (!Number.isInteger(value) || value <= 0) throw new Error(`${name} must be a positive integer.`);
  return value;
}

function positiveNumberFlag(flags: string[], name: string): number | undefined {
  const raw = flagValue(flags, name);
  if (raw === undefined) return undefined;
  const value = Number(raw);
  if (!Number.isFinite(value) || value <= 0) throw new Error(`${name} must be a positive number.`);
  return value;
}

function nonNegativeIntegerFlag(flags: string[], name: string): number | undefined {
  const raw = flagValue(flags, name);
  if (raw === undefined) return undefined;
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 0) throw new Error(`${name} must be a non-negative integer.`);
  return value;
}

function syntheticOptions(flags: string[]): SyntheticCommandOptions {
  const size = positiveIntegerFlag(flags, "--size");
  const seed = nonNegativeIntegerFlag(flags, "--seed");
  const rawLabel = flagValue(flags, "--label");
  const label = rawLabel?.toUpperCase();
  if (label !== undefined && !syntheticLabels.includes(label as SyntheticLabel)) {
    throw new Error(`Invalid --label ${rawLabel}. Use one of: ${syntheticLabels.join(", ")}.`);
  }
  const rawDifficulty = flagValue(flags, "--difficulty");
  const difficulty = rawDifficulty?.toUpperCase();
  if (difficulty !== undefined && !(["EASY", "MEDIUM", "HARD"] as string[]).includes(difficulty)) {
    throw new Error("Invalid --difficulty. Use easy, medium, or hard.");
  }
  return {
    ...(size === undefined ? {} : { size }),
    ...(seed === undefined ? {} : { seed }),
    ...(label === undefined ? {} : { label: label as SyntheticLabel }),
    ...(difficulty === undefined ? {} : { difficulty: difficulty as SyntheticDifficulty }),
  };
}

function continuousOptions(flags: string[]): ContinuousRunOptions {
  const hours = positiveNumberFlag(flags, "--hours");
  const cycles = positiveIntegerFlag(flags, "--cycles");
  return {
    ...(hours === undefined ? {} : { hours }),
    ...(cycles === undefined ? {} : { cycles }),
    verbose: flags.includes("--verbose"),
  };
}

async function runContinuous(options: ContinuousRunOptions): Promise<void> {
  const environment = getEnvironment();
  const pipeline = new YouTubeContinuousPipeline(
    environment.OUTPUT_DIR,
    environment.CONTINUOUS_MAX_API_REQUESTS_PER_CYCLE,
    environment.CONTINUOUS_MAX_API_REQUESTS_PER_RUN,
  );
  const runner = new ContinuousRunner(
    pipeline,
    new ContinuousStorage(environment.OUTPUT_DIR),
    {
      discoveryIntervalMilliseconds: environment.CONTINUOUS_DISCOVERY_INTERVAL_MINUTES * 60_000,
      cycleIntervalMilliseconds: environment.CONTINUOUS_CYCLE_INTERVAL_MINUTES * 60_000,
      topCandidates: environment.CONTINUOUS_TOP_CANDIDATES,
      collectMediumRisk: environment.CONTINUOUS_COLLECT_MEDIUM_RISK,
      minimumStreamScore: environment.PRESCAN_MIN_STREAM_SCORE,
      mediumRiskScore: environment.PRESCAN_MEDIUM_SCORE,
      maximumApiRequestsPerRun: environment.CONTINUOUS_MAX_API_REQUESTS_PER_RUN,
    },
  );
  const shutdown = (signal: "SIGINT" | "SIGTERM"): void => {
    logger.warn(`\n${signal} received. Saving continuous-runner state and checkpoints...`);
    runner.requestShutdown();
  };
  const onSigint = (): void => shutdown("SIGINT");
  const onSigterm = (): void => shutdown("SIGTERM");
  process.once("SIGINT", onSigint);
  process.once("SIGTERM", onSigterm);
  logger.info("Judol Dataset Builder continuous runner started.");
  try {
    await runner.run(options);
  } finally {
    process.off("SIGINT", onSigint);
    process.off("SIGTERM", onSigterm);
  }
}

function livePrescanOptions(flags: string[]): LivePrescanOptions {
  const limit = positiveIntegerFlag(flags, "--limit");
  const top = positiveIntegerFlag(flags, "--top");
  const videoId = flagValue(flags, "--video");
  return {
    ...(limit === undefined ? {} : { limit }),
    ...(top === undefined ? {} : { top }),
    ...(videoId ? { videoId } : {}),
    force: flags.includes("--force"),
    verbose: flags.includes("--verbose"),
  };
}

export async function runCli(arguments_: string[]): Promise<void> {
  const [command, ...flags] = arguments_;
  const youtube = new YouTubeCommands();
  const datasets = new DatasetCommands();

  switch (command) {
    case "discover:videos":
      await youtube.discoverVideos();
      break;
    case "discover:live":
      await youtube.discoverLive(flags.includes("--force"));
      break;
    case "prescan:live":
      await youtube.prescanLive(livePrescanOptions(flags));
      break;
    case "collect:videos":
      await youtube.collectVideos(videoCollectionOptions(flags));
      break;
    case "collect:live":
      await youtube.collectLive(liveCollectionOptions(flags));
      break;
    case "generate:synthetic":
      await datasets.generateSynthetic(syntheticOptions(flags));
      break;
    case "generate:hard-negatives": {
      const { size, seed } = syntheticOptions(flags);
      await datasets.generateHardNegatives({
        ...(size === undefined ? {} : { size }),
        ...(seed === undefined ? {} : { seed }),
      });
      break;
    }
    case "run:continuous":
      await runContinuous(continuousOptions(flags));
      break;
    case "quota":
      youtube.printQuota();
      break;
    case "import":
      await datasets.import();
      break;
    case "combine:youtube":
      await datasets.combineYouTube();
      break;
    case "combine:live":
      await youtube.combineLive();
      break;
    case "normalize":
      await datasets.normalize();
      break;
    case "dedupe":
      await datasets.deduplicate();
      break;
    case "candidates":
      await datasets.candidates();
      break;
    case "merge":
      await datasets.merge(flags.includes("--include-synthetic"));
      break;
    case "sample:negative":
      await datasets.sampleNegatives();
      break;
    case "stats":
      await datasets.statistics();
      break;
    case "export":
      await datasets.export();
      break;
    case "pipeline":
      await datasets.pipeline();
      break;
    case "help":
    case "--help":
    case "-h":
    case undefined:
      logger.info(HELP);
      break;
    default:
      throw new Error(`Unknown command: ${command}. Run with --help to list commands.`);
  }
}
