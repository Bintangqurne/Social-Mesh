// Start (or resume) every collector at once: npm run collect:all
// Each collector keeps its own checkpoint, so stopping this and running it again continues the work.
// Logs go to logs/collect/<name>.log; totals: npm run collection:status
import { spawn } from "node:child_process";
import { createWriteStream, existsSync, mkdirSync } from "node:fs";
import path from "node:path";

const LOGS = path.resolve("logs/collect");
const QUERIES = "data/input/x-queries.txt";
const node = process.execPath;
const python = (venv, ...args) => [node, ["scripts/py.mjs", "run", venv, ...args]];

const collectors = {
  // Uses the whole daily API quota, waits for the reset, and carries on until every video is collected.
  "youtube-volume": [node, ["scripts/youtube-volume.mjs"]],
  "youtube-no-api": python("references/.youtube-collect-venv", "scripts/collect-youtube-without-api.py", "--delay", "0.5", "--workers", "4"),
  x: python("references/x-collector/.venv", "references/x-collector/search.py", "--queries-file", QUERIES,
    "--tab", "top,live", "--scrolls", "20", "--reply-posts", "8", "--reply-scrolls", "12", "--pause", "45",
    "--deepen", "150", "--deepen-scrolls", "80"),
  // Threads has its own, longer list (it answers different topics than X does).
  threads: python("references/threads-collector/.venv", "references/threads-collector/find_posts.py",
    "--queries-file", existsSync("data/input/threads-queries.txt") ? "data/input/threads-queries.txt" : QUERIES,
    "--scrolls", "25", "--limit", "30", "--collect"),
  tiktok: python("references/TikTokLive/.venv", "scripts/check-tiktok-live.py", "--watch", "15", "--delay", "5"),
};

const only = process.argv.slice(2);
const unknown = only.filter((name) => !(name in collectors));
if (unknown.length > 0) {
  console.error(`Unknown collector(s): ${unknown.join(", ")}. Choose from: ${Object.keys(collectors).join(", ")}`);
  process.exit(2);
}
if (!existsSync(QUERIES)) console.warn(`${QUERIES} is missing; the X and Threads collectors will stop immediately.`);

mkdirSync(LOGS, { recursive: true });
const children = [];
for (const [name, [command, args]] of Object.entries(collectors)) {
  if (only.length > 0 && !only.includes(name)) continue;
  const log = createWriteStream(path.join(LOGS, `${name}.log`), { flags: "a" });
  log.write(`\n=== started ${new Date().toISOString()}\n`);
  const child = spawn(command, args, { stdio: ["ignore", "pipe", "pipe"] });
  child.stdout.pipe(log, { end: false });
  child.stderr.pipe(log, { end: false });
  child.on("exit", (code) => {
    console.info(`[${new Date().toLocaleTimeString()}] ${name} stopped (exit ${code}). See logs/collect/${name}.log`);
    log.end();
  });
  children.push(child);
  console.info(`Started ${name} -> logs/collect/${name}.log`);
}
console.info("Collectors are running. Press Ctrl+C to stop; run this command again to resume.");

for (const signal of ["SIGINT", "SIGTERM"]) {
  process.on(signal, () => {
    for (const child of children) child.kill(signal);
  });
}
