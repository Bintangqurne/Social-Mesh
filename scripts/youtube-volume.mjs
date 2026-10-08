// Collect as many YouTube comments as the daily API quota allows, then wait for the reset and continue.
//   node scripts/youtube-volume.mjs [--once] [--min-comments 30]
//
// Each cycle: (1) re-collect videos that were cut off at 1,000 comments, with author snapshots;
// (2) look up comment counts for videos not yet known (50 per request);
// (3) collect every video with enough comments, most-commented first, without author snapshots
// (those cost about as many requests as the comments themselves).
// Quota resets at midnight Pacific time (07:00 UTC). Progress is kept by the collector, so this can
// be stopped and started at any time.
import "dotenv/config";
import { spawn } from "node:child_process";
import { existsSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import path from "node:path";

const ROOT = process.cwd();
const VIDEOS = path.join(ROOT, "data/raw/youtube/videos");
const LINKS = path.join(ROOT, "data/input/news-channel-video-links.json");
const CACHE = path.join(ROOT, "data/input/video-stats-cache.json");
const SEED = path.join(ROOT, "data/input/news-video-stats.json");
const CAPPED = path.join(ROOT, "data/input/capped-ids.txt");
const QUEUE = path.join(ROOT, "data/input/api-queue.txt");
const RESET_HOUR_UTC = 7;

const once = process.argv.includes("--once");
const minimumFlag = process.argv.indexOf("--min-comments");
const minimumComments = minimumFlag >= 0 ? Number(process.argv[minimumFlag + 1]) : 30;
const key = process.env.YOUTUBE_API_KEY;
if (!key) {
  console.error("YOUTUBE_API_KEY is not set in .env");
  process.exit(1);
}

const log = (message) => console.log(`[${new Date().toLocaleTimeString()}] ${message}`);
const readJson = (file, fallback) => {
  try {
    return JSON.parse(readFileSync(file, "utf8"));
  } catch {
    return fallback;
  }
};
const lines = (file) => (existsSync(file) ? readFileSync(file, "utf8").split(/\r?\n/u).filter(Boolean) : []);

function collectedIds() {
  return new Set(readdirSync(VIDEOS).filter((id) => existsSync(path.join(VIDEOS, id, "comments.json"))));
}

/** Returns true when every requested video was looked up, false when the quota ran out. */
async function refreshStats(cache) {
  const known = new Set(Object.keys(cache));
  const wanted = (readJson(LINKS, { videos: [] }).videos ?? []).map((video) => video.videoId).filter((id) => id && !known.has(id));
  log(`stats: ${wanted.length} video(s) without a comment count`);
  for (let index = 0; index < wanted.length; index += 50) {
    const ids = wanted.slice(index, index + 50);
    const response = await globalThis.fetch(`https://www.googleapis.com/youtube/v3/videos?part=statistics&id=${ids.join(",")}&key=${key}`);
    const body = await response.json();
    if (body.error) {
      log(`stats stopped: ${/quota/iu.test(body.error.message ?? "") ? "quota exceeded" : body.error.message}`);
      writeFileSync(CACHE, JSON.stringify(cache));
      return false;
    }
    for (const id of ids) cache[id] = 0; // deleted or private videos stay at 0 so they are not asked again
    for (const item of body.items ?? []) cache[item.id] = Number(item.statistics?.commentCount ?? 0);
  }
  writeFileSync(CACHE, JSON.stringify(cache));
  return true;
}

/** Runs the collector; resolves "quota" when the API quota is spent, otherwise "done". */
function runCollect(label, input, extra) {
  return new Promise((resolve) => {
    log(`${label}: collecting ${lines(input).length} video(s)`);
    const child = spawn(process.execPath, ["--import", "tsx", "src/index.ts", "collect:videos", "--input", input, "--all", ...extra], {
      stdio: ["ignore", "pipe", "pipe"],
    });
    let quota = false;
    let collected = 0;
    const watch = (chunk) => {
      const text = chunk.toString();
      if (/quota exhausted|quotaExceeded/u.test(text)) quota = true;
      for (const match of text.matchAll(/^Collected: (\d+)/gmu)) collected += Number(match[1]);
      process.stdout.write(text.replace(/^(?!\[|Collected|Author|Total|Failed|Progress).*\n/gmu, ""));
    };
    child.stdout.on("data", watch);
    child.stderr.on("data", watch);
    child.on("exit", () => {
      log(`${label}: +${collected} comments${quota ? " (quota exhausted)" : ""}`);
      resolve(quota ? "quota" : "done");
    });
    for (const signal of ["SIGINT", "SIGTERM"]) process.once(signal, () => child.kill(signal));
  });
}

async function cycle() {
  if (existsSync(CAPPED) && lines(CAPPED).length > 0) {
    const state = await runCollect("capped videos", CAPPED, ["--authors"]);
    if (state === "quota") return "quota";
  }
  const seed = readJson(SEED, []);
  const cache = { ...Object.fromEntries(seed.map((entry) => [entry.id, entry.c])), ...readJson(CACHE, {}) };
  const complete = await refreshStats(cache);
  const have = collectedIds();
  const capped = new Set(lines(CAPPED));
  const queue = Object.entries(cache)
    .filter(([id, count]) => count >= minimumComments && !have.has(id) && !capped.has(id))
    .sort((a, b) => b[1] - a[1]);
  const reported = queue.reduce((sum, [, count]) => sum + count, 0);
  log(`queue: ${queue.length} video(s), ${reported.toLocaleString("en-US")} comments reported`);
  if (queue.length > 0) {
    writeFileSync(QUEUE, `${queue.map(([id]) => id).join("\n")}\n`);
    const state = await runCollect("volume", QUEUE, []);
    if (state === "quota") return "quota";
  }
  return complete ? "done" : "quota";
}

function millisecondsUntilReset() {
  const now = new Date();
  const next = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate(), RESET_HOUR_UTC, 3));
  if (next <= now) next.setUTCDate(next.getUTCDate() + 1);
  return next - now;
}

for (;;) {
  const state = await cycle();
  if (state === "done" || once) {
    log(state === "done" ? "nothing left to collect" : "stopping after one cycle");
    break;
  }
  const wait = millisecondsUntilReset();
  log(`quota spent; waiting ${Math.round(wait / 60000)} minute(s) for the reset`);
  await new Promise((resolve) => setTimeout(resolve, wait));
}
