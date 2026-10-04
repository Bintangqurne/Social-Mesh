import { existsSync } from "node:fs";

const DEFAULT_SECONDS = 60;
const MAX_SECONDS = 3_600;

function flagValue(name) {
  const index = process.argv.indexOf(name);
  return index === -1 ? undefined : process.argv[index + 1];
}

function usage() {
  console.error("Usage: npm run tiktok:test:connector -- --username <TikTok username or LIVE URL> [--seconds 60]");
}

function duration() {
  const raw = flagValue("--seconds");
  if (raw === undefined) return DEFAULT_SECONDS;
  const seconds = Number(raw);
  if (!Number.isInteger(seconds) || seconds < 1 || seconds > MAX_SECONDS) {
    throw new Error(`--seconds must be an integer from 1 to ${MAX_SECONDS}.`);
  }
  return seconds;
}

const uniqueId = flagValue("--username");
if (!uniqueId) {
  usage();
  process.exitCode = 2;
} else {
  const seconds = duration();
  const connectorPath = new URL("../references/TikTok-Live-Connector/dist/index.js", import.meta.url);

  if (!existsSync(connectorPath)) {
    throw new Error("Connector belum dibangun. Jalankan: npm run tiktok:setup:connector");
  }

  const { ControlEvent, TikTokLiveConnection, WebcastEvent } = await import(connectorPath.href);
  const connection = new TikTokLiveConnection(uniqueId, { processInitialData: false });
  let comments = 0;
  let stopping = false;
  let timer;

  const stop = async (reason) => {
    if (stopping) return;
    stopping = true;
    if (timer) clearTimeout(timer);
    await connection.disconnect();
    console.info(`Stopped (${reason}). New chat messages received: ${comments}. No chat was written to disk.`);
  };

  connection.on(WebcastEvent.CHAT, (event) => {
    comments += 1;
    const comment = String(event.comment ?? "").replace(/\s+/gu, " ").trim().slice(0, 280);
    console.info(`[chat ${comments}] ${comment}`);
  });
  connection.on(ControlEvent.ERROR, (error) => console.error("Connector error:", error));
  connection.on(WebcastEvent.STREAM_END, () => void stop("stream ended"));
  process.once("SIGINT", () => void stop("SIGINT"));

  try {
    const state = await connection.connect();
    console.info(`Connected to room ${state.roomId}. Reading new chat for ${seconds} seconds...`);
    timer = setTimeout(() => void stop("time limit"), seconds * 1_000);
  } catch (error) {
    await stop("connection failed");
    throw error;
  }
}
