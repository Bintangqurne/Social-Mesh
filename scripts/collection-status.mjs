// Print how much raw data each collector has stored: npm run collection:status
import { existsSync, readdirSync, readFileSync } from "node:fs";
import path from "node:path";

const root = path.resolve(process.env.OUTPUT_DIR ?? "data", "raw");

function readJson(file, fallback) {
  try {
    return JSON.parse(readFileSync(file, "utf8"));
  } catch {
    return fallback;
  }
}

function directories(directory) {
  if (!existsSync(directory)) return [];
  return readdirSync(directory, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => path.join(directory, entry.name));
}

function tally(directory, recordFile, keyOf) {
  const ids = new Set();
  const authors = new Set();
  let sources = 0;
  for (const source of directories(directory)) {
    const records = readJson(path.join(source, recordFile), []);
    if (records.length > 0) sources += 1;
    for (const record of records) {
      ids.add(record.id ?? record.messageId);
      const key = keyOf(record);
      if (key) authors.add(key);
    }
  }
  return { sources, records: ids.size, authors: authors.size };
}

const rows = {
  "YouTube comments": tally(path.join(root, "youtube/videos"), "comments.json", (record) => record.metadata?.authorKey),
  "YouTube live chat": tally(path.join(root, "youtube/live-chat"), "messages.json", (record) => record.authorKey),
  X: tally(path.join(root, "x"), "records.json", (record) => record.authorKey),
  Threads: tally(path.join(root, "threads"), "records.json", (record) => record.authorKey),
};
const tiktokDirectory = path.join(root, "tiktok");
const tiktok = { sources: 0, ids: new Set(), authors: new Set() };
for (const name of existsSync(tiktokDirectory) ? readdirSync(tiktokDirectory) : []) {
  if (!name.endsWith(".jsonl")) continue;
  tiktok.sources += 1;
  for (const line of readFileSync(path.join(tiktokDirectory, name), "utf8").split("\n")) {
    if (!line.trim()) continue;
    const record = JSON.parse(line);
    tiktok.ids.add(record.id);
    if (record.authorKey) tiktok.authors.add(record.authorKey);
  }
}
rows["TikTok LIVE chat"] = { sources: tiktok.sources, records: tiktok.ids.size, authors: tiktok.authors.size };
console.table(rows);
const total = Object.values(rows).reduce((sum, row) => sum + row.records, 0);
console.log(`Total records: ${total.toLocaleString("en-US")}`);
