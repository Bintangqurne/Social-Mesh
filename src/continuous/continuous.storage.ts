import { appendFile } from "node:fs/promises";
import path from "node:path";

import { writeCsv } from "../exporters/csv.exporter.js";
import { ensureParent, readJson, writeJson } from "../utils/file.js";
import type {
  ContinuousCycleReport,
  ContinuousHealth,
  ContinuousRunnerState,
  ContinuousSeenVideo,
  ContinuousSummary,
} from "./continuous.types.js";

export class ContinuousStorage {
  private readonly root: string;
  private readonly logPath: string;

  constructor(outputRoot: string) {
    this.root = path.resolve(outputRoot);
    this.logPath = path.resolve(this.root, "..", "logs/continuous.log");
  }

  async loadState(now: string): Promise<ContinuousRunnerState> {
    return readJson<ContinuousRunnerState>(this.path("state/continuous-runner.json"), {
      startedAt: now,
      cycleNumber: 0,
      totalStreamsDiscovered: 0,
      totalStreamsPrescanned: 0,
      totalCandidatesSelected: 0,
      totalMessagesCollected: 0,
      totalUniqueMessages: 0,
      status: "STOPPED",
    });
  }

  saveState(state: ContinuousRunnerState): Promise<void> {
    return writeJson(this.path("state/continuous-runner.json"), state);
  }

  loadRegistry(): Promise<Record<string, ContinuousSeenVideo>> {
    return readJson<Record<string, ContinuousSeenVideo>>(
      this.path("state/continuous-seen-videos.json"),
      {},
    );
  }

  saveRegistry(registry: Record<string, ContinuousSeenVideo>): Promise<void> {
    return writeJson(this.path("state/continuous-seen-videos.json"), registry);
  }

  loadHealth(): Promise<ContinuousHealth> {
    return readJson<ContinuousHealth>(this.path("state/health.json"), {
      lastSuccessfulApiCall: null,
      lastSuccessfulDiscovery: null,
      lastSuccessfulCollection: null,
      lastError: null,
      quotaError: null,
    });
  }

  saveHealth(health: ContinuousHealth): Promise<void> {
    return writeJson(this.path("state/health.json"), health);
  }

  saveCycle(report: ContinuousCycleReport): Promise<void> {
    const name = `cycle-${String(report.cycle).padStart(4, "0")}.json`;
    return writeJson(this.path(`reports/continuous/${name}`), report);
  }

  saveSummary(summary: ContinuousSummary): Promise<void> {
    return writeJson(this.path("reports/continuous-summary.json"), summary);
  }

  async saveLinks(
    registry: Record<string, ContinuousSeenVideo>,
    minimumHighRiskScore: number,
  ): Promise<void> {
    const headers = [
      "videoId",
      "youtubeUrl",
      "title",
      "channelTitle",
      "country",
      "concurrentViewers",
      "judolScore",
      "severity",
      "firstSeenAt",
      "lastSeenAt",
      "status",
    ];
    const records = Object.values(registry)
      .sort((left, right) => (right.lastJudolScore ?? -1) - (left.lastJudolScore ?? -1)
        || right.concurrentViewers - left.concurrentViewers)
      .map((record): Record<string, unknown> => ({
        videoId: record.videoId,
        youtubeUrl: record.youtubeUrl,
        title: record.title,
        channelTitle: record.channelTitle,
        country: record.country ?? "",
        concurrentViewers: record.concurrentViewers,
        judolScore: record.lastJudolScore ?? "",
        severity: record.severity ?? "",
        firstSeenAt: record.firstSeenAt,
        lastSeenAt: record.lastSeenAt,
        status: record.status,
      }));
    const highRisk = records.filter((record) => (
      typeof record.judolScore === "number" && record.judolScore >= minimumHighRiskScore
    ));
    await Promise.all([
      writeCsv(this.path("reports/youtube-live-links.csv"), headers, records),
      writeCsv(this.path("reports/high-judol-live-links.csv"), headers, highRisk),
    ]);
  }

  async appendLog(line: string): Promise<void> {
    await ensureParent(this.logPath);
    await appendFile(this.logPath, `${line}\n`, "utf8");
  }

  private path(relativePath: string): string {
    return path.join(this.root, relativePath);
  }
}
