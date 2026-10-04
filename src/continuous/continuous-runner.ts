import { logger } from "../utils/logger.js";
import { sleep } from "../utils/sleep.js";
import type { StreamCollectionResult } from "../youtube/live-chat.types.js";
import type { DiscoveredLivestream, YouTubeFailureKind } from "../youtube/types.js";
import { YouTubeRequestError } from "../youtube/types.js";
import type { PrescanStreamReport } from "../prescan/stream-score.js";
import { youtubeWatchUrl } from "../prescan/stream-score.js";
import type { ApiRequestCounts } from "./api-budget.js";
import {
  reportsByVideoId,
  toLiveChatInputs,
  type ContinuousPipeline,
  type ContinuousPrescanResult,
} from "./continuous.pipeline.js";
import { ContinuousStorage } from "./continuous.storage.js";
import type {
  ContinuousCandidate,
  ContinuousCycleReport,
  ContinuousHealth,
  ContinuousRunOptions,
  ContinuousRunnerState,
  ContinuousSeenVideo,
  ContinuousSummary,
} from "./continuous.types.js";

export interface ContinuousRunnerSettings {
  discoveryIntervalMilliseconds: number;
  cycleIntervalMilliseconds: number;
  topCandidates: number;
  collectMediumRisk: boolean;
  minimumStreamScore: number;
  mediumRiskScore: number;
  maximumApiRequestsPerRun: number;
}

export interface ContinuousRunnerRuntime {
  now(): number;
  sleep(milliseconds: number): Promise<void>;
  info(message: string): void;
  warn(message: string): void;
}

interface MergeResult {
  registry: Record<string, ContinuousSeenVideo>;
  newLivestreams: number;
}

const defaultRuntime: ContinuousRunnerRuntime = {
  now: () => Date.now(),
  sleep,
  info: (message) => logger.info(message),
  warn: (message) => logger.warn(message),
};

function emptyApiRequests(): ApiRequestCounts {
  return {
    searchRequests: 0,
    videoDetailRequests: 0,
    channelRequests: 0,
    liveChatRequests: 0,
    otherRequests: 0,
    total: 0,
  };
}

function validTimestamp(value: string | undefined, fallback: string): string {
  return value && Number.isFinite(Date.parse(value)) ? value : fallback;
}

export function mergeDiscoveredStreams(
  registry: Record<string, ContinuousSeenVideo>,
  streams: DiscoveredLivestream[],
  observedAt: string,
  authoritative: boolean,
): MergeResult {
  const merged: Record<string, ContinuousSeenVideo> = Object.fromEntries(
    Object.entries(registry).map(([videoId, record]) => [videoId, { ...record }]),
  );
  const currentIds = new Set(streams.map((stream) => stream.videoId));
  let newLivestreams = 0;

  if (authoritative) {
    for (const record of Object.values(merged)) {
      if (record.status === "ACTIVE" && !currentIds.has(record.videoId)) record.status = "IGNORED";
    }
  }

  for (const stream of streams) {
    const previous = merged[stream.videoId];
    if (!previous) newLivestreams += 1;
    const firstSeenAt = previous?.firstSeenAt
      ?? validTimestamp(stream.discoveredAt, observedAt);
    merged[stream.videoId] = {
      videoId: stream.videoId,
      youtubeUrl: youtubeWatchUrl(stream.videoId),
      title: stream.title,
      channelId: stream.channelId,
      channelTitle: stream.channelTitle,
      ...(stream.country ? { country: stream.country } : {}),
      concurrentViewers: stream.concurrentViewers,
      ...(stream.activeLiveChatId ? { activeLiveChatId: stream.activeLiveChatId } : {}),
      firstSeenAt,
      lastSeenAt: observedAt,
      prescanCount: previous?.prescanCount ?? 0,
      collectionCount: previous?.collectionCount ?? 0,
      ...(previous?.lastJudolScore === undefined ? {} : { lastJudolScore: previous.lastJudolScore }),
      ...(previous?.severity === undefined ? {} : { severity: previous.severity }),
      ...(previous?.sampleSize === undefined ? {} : { sampleSize: previous.sampleSize }),
      messagesCollected: previous?.messagesCollected ?? 0,
      status: previous?.status === "ENDED" ? "ENDED" : "ACTIVE",
    };
  }

  return { registry: merged, newLivestreams };
}

export function selectContinuousCandidates(
  reports: PrescanStreamReport[],
  registry: Record<string, ContinuousSeenVideo>,
  settings: Pick<
    ContinuousRunnerSettings,
    "topCandidates" | "collectMediumRisk" | "minimumStreamScore" | "mediumRiskScore"
  >,
): PrescanStreamReport[] {
  const threshold = settings.collectMediumRisk
    ? Math.min(settings.minimumStreamScore, settings.mediumRiskScore)
    : settings.minimumStreamScore;
  return [...new Map(reports.map((report) => [report.videoId, report])).values()]
    .filter((report) => report.judolScore >= threshold && registry[report.videoId]?.status === "ACTIVE")
    .sort((left, right) => {
      const leftSeen = registry[left.videoId];
      const rightSeen = registry[right.videoId];
      return right.judolScore - left.judolScore
        || (leftSeen?.messagesCollected ?? 0) - (rightSeen?.messagesCollected ?? 0)
        || Date.parse(rightSeen?.firstSeenAt ?? "") - Date.parse(leftSeen?.firstSeenAt ?? "")
        || right.sampleSize - left.sampleSize
        || right.concurrentViewers - left.concurrentViewers
        || left.videoId.localeCompare(right.videoId);
    })
    .slice(0, settings.topCandidates);
}

function applyPrescanToRegistry(
  registry: Record<string, ContinuousSeenVideo>,
  outcome: ContinuousPrescanResult,
): void {
  const scanned = new Set(outcome.scannedVideoIds);
  for (const report of outcome.reports) {
    const record = registry[report.videoId];
    if (!record) continue;
    record.lastJudolScore = report.judolScore;
    record.severity = report.severity;
    record.sampleSize = report.sampleSize;
    if (scanned.has(report.videoId)) record.prescanCount += 1;
  }
  for (const videoId of outcome.endedVideoIds) {
    const record = registry[videoId];
    if (record) record.status = "ENDED";
  }
  for (const videoId of outcome.failedVideoIds) {
    const record = registry[videoId];
    if (record && record.status !== "ENDED") record.status = "FAILED";
  }
}

function applyCollectionToRegistry(
  registry: Record<string, ContinuousSeenVideo>,
  results: StreamCollectionResult[],
): void {
  for (const result of results) {
    const record = registry[result.videoId];
    if (!record) continue;
    record.collectionCount += 1;
    record.messagesCollected = Math.max(record.messagesCollected, result.messagesCollected);
    if (result.status === "ENDED") record.status = "ENDED";
    else if (result.status === "FAILED") record.status = "FAILED";
    else if (record.status !== "ENDED") record.status = "ACTIVE";
  }
}

function isCriticalKind(value: string | undefined): value is Extract<
  YouTubeFailureKind,
  "invalidApiKey" | "quotaExceeded" | "localBudgetExceeded"
> {
  return value === "invalidApiKey" || value === "quotaExceeded" || value === "localBudgetExceeded";
}

function errorKind(error: unknown): YouTubeFailureKind | undefined {
  return error instanceof YouTubeRequestError ? error.kind : undefined;
}

function errorMessage(error: unknown): string {
  if (error instanceof YouTubeRequestError) return `${error.kind}: ${error.message}`;
  return error instanceof Error ? error.message : String(error);
}

export class ContinuousRunner {
  private shutdownRequested = false;
  private readonly waiters = new Set<() => void>();
  private runStartedAt = 0;

  constructor(
    private readonly pipeline: ContinuousPipeline,
    private readonly storage: ContinuousStorage,
    private readonly settings: ContinuousRunnerSettings,
    private readonly runtime: ContinuousRunnerRuntime = defaultRuntime,
  ) {}

  requestShutdown(): void {
    if (this.shutdownRequested) return;
    this.shutdownRequested = true;
    this.pipeline.requestShutdown();
    for (const wake of this.waiters) wake();
    this.waiters.clear();
  }

  async run(options: ContinuousRunOptions): Promise<ContinuousRunnerState> {
    this.runStartedAt = this.runtime.now();
    const startedAt = new Date(this.runStartedAt).toISOString();
    const state = await this.storage.loadState(startedAt);
    let registry = await this.storage.loadRegistry();
    const health = await this.storage.loadHealth();
    state.startedAt = startedAt;
    state.status = "RUNNING";
    await Promise.all([
      this.storage.saveState(state),
      this.storage.saveRegistry(registry),
      this.storage.saveHealth(health),
    ]);

    const deadline = options.hours === undefined
      ? undefined
      : this.runStartedAt + options.hours * 60 * 60 * 1_000;
    let deadlineTimer: NodeJS.Timeout | undefined;
    if (deadline !== undefined) {
      deadlineTimer = setTimeout(
        () => this.requestShutdown(),
        Math.min(Math.max(0, deadline - this.runtime.now()), 2_147_483_647),
      );
    }
    let cyclesThisRun = 0;

    try {
      while (!this.shutdownRequested) {
        if (deadline !== undefined && this.runtime.now() >= deadline) break;
        if (options.cycles !== undefined && cyclesThisRun >= options.cycles) break;
        registry = await this.runCycle(state, registry, health, options.verbose);
        cyclesThisRun += 1;
        if (this.shutdownRequested) break;
        if (options.cycles !== undefined && cyclesThisRun >= options.cycles) break;
        if (deadline !== undefined && this.runtime.now() >= deadline) break;
        this.runtime.info(`Next cycle in ${this.formatMinutes(this.settings.cycleIntervalMilliseconds)} minutes.`);
        await this.interruptibleWait(this.settings.cycleIntervalMilliseconds);
      }
      state.status = "STOPPED";
      return state;
    } catch (error) {
      state.status = "FAILED";
      health.lastError = errorMessage(error);
      await Promise.all([
        this.storage.saveHealth(health),
        this.storage.appendLog(`${new Date(this.runtime.now()).toISOString()} FATAL ${health.lastError}`),
      ]);
      throw error;
    } finally {
      if (deadlineTimer) clearTimeout(deadlineTimer);
      this.pipeline.requestShutdown();
      if (state.status === "RUNNING") state.status = "STOPPED";
      await Promise.all([
        this.storage.saveState(state),
        this.storage.saveRegistry(registry),
        this.storage.saveHealth(health),
        this.storage.saveLinks(registry, this.settings.minimumStreamScore),
      ]);
      this.runtime.info(
        `Continuous runner stopped after ${cyclesThisRun} cycle(s); ${state.totalUniqueMessages} unique messages available.`,
      );
    }
  }

  private async runCycle(
    state: ContinuousRunnerState,
    currentRegistry: Record<string, ContinuousSeenVideo>,
    health: ContinuousHealth,
    verbose: boolean,
  ): Promise<Record<string, ContinuousSeenVideo>> {
    this.pipeline.startCycle();
    const cycle = state.cycleNumber + 1;
    const startedAt = new Date(this.runtime.now()).toISOString();
    state.cycleNumber = cycle;
    state.lastCycleStartedAt = startedAt;
    await this.storage.saveState(state);
    await this.log(`[Cycle ${cycle}] started`, verbose);

    let registry = currentRegistry;
    let discovered: DiscoveredLivestream[] = [];
    let newLivestreams = 0;
    let streamsPrescanned = 0;
    let selectedReports: PrescanStreamReport[] = [];
    let messagesCollected = 0;
    const previousUniqueMessages = state.totalUniqueMessages;
    let totalMessages = state.totalUniqueMessages;
    let uniqueMessages = state.totalUniqueMessages;
    let stopAfterCycle = false;
    let skipRemainingApiWork = false;
    let fatalError: Error | undefined;

    const registerCritical = (kind: YouTubeFailureKind, message: string): void => {
      health.lastError = message;
      if (kind === "invalidApiKey") {
        fatalError = new Error(message);
        skipRemainingApiWork = true;
      } else if (kind === "quotaExceeded") {
        health.quotaError = message;
        stopAfterCycle = true;
        skipRemainingApiWork = true;
      } else if (kind === "localBudgetExceeded") {
        skipRemainingApiWork = true;
        stopAfterCycle = this.pipeline.runApiRequests().total >= this.settings.maximumApiRequestsPerRun;
      }
    };

    try {
      const lastDiscovery = health.lastSuccessfulDiscovery
        ? Date.parse(health.lastSuccessfulDiscovery)
        : Number.NaN;
      const refreshDiscovery = !Number.isFinite(lastDiscovery)
        || this.runtime.now() - lastDiscovery >= this.settings.discoveryIntervalMilliseconds;
      try {
        const discovery = await this.pipeline.discover(refreshDiscovery);
        discovered = discovery.streams;
        const merged = mergeDiscoveredStreams(
          registry,
          discovered,
          new Date(this.runtime.now()).toISOString(),
          discovery.refreshed,
        );
        registry = merged.registry;
        newLivestreams = merged.newLivestreams;
        state.totalStreamsDiscovered = Object.keys(registry).length;
        if (discovery.refreshed) health.lastSuccessfulDiscovery = new Date(this.runtime.now()).toISOString();
        this.updateApiHealth(health);
        await this.persistPhase(state, registry, health);
        await this.log(
          `Cycle ${cycle} discovery: ${discovered.length} live, ${newLivestreams} new, refresh=${discovery.refreshed}`,
          verbose,
        );
      } catch (error) {
        const kind = errorKind(error);
        if (kind && isCriticalKind(kind)) registerCritical(kind, errorMessage(error));
        else health.lastError = errorMessage(error);
      }

      let prescan: ContinuousPrescanResult | undefined;
      if (!skipRemainingApiWork && !this.shutdownRequested) {
        const eligibleIds = new Set(
          Object.values(registry)
            .filter((record) => record.status === "ACTIVE" && Boolean(record.activeLiveChatId))
            .map((record) => record.videoId),
        );
        const eligible = toLiveChatInputs(discovered).filter((stream) => eligibleIds.has(stream.videoId));
        prescan = await this.pipeline.prescan(eligible, verbose);
        applyPrescanToRegistry(registry, prescan);
        streamsPrescanned = prescan.scanned;
        state.totalStreamsPrescanned += prescan.scanned;
        this.updateApiHealth(health);
        if (prescan.failed > 0) health.lastError = `${prescan.failed} prescan stream(s) failed.`;
        if (prescan.criticalError && isCriticalKind(prescan.criticalError)) {
          registerCritical(prescan.criticalError, `Prescan stopped: ${prescan.criticalError}`);
        }
        await this.persistPhase(state, registry, health);
        await this.log(
          `Cycle ${cycle} prescan: ${prescan.scanned} scanned, ${prescan.cached} cached, ${prescan.ended} ended`,
          verbose,
        );
      }

      if (!skipRemainingApiWork && !this.shutdownRequested && prescan) {
        selectedReports = selectContinuousCandidates(prescan.reports, registry, this.settings);
        state.totalCandidatesSelected += selectedReports.length;
        const reportMap = reportsByVideoId(selectedReports);
        const candidateStreams = toLiveChatInputs(discovered).filter((stream) => reportMap.has(stream.videoId));
        await this.storage.saveState(state);

        if (candidateStreams.length > 0) {
          const collection = await this.pipeline.collect(candidateStreams);
          applyCollectionToRegistry(registry, collection.results);
          messagesCollected = collection.messagesAdded;
          state.totalMessagesCollected += collection.messagesAdded;
          if (collection.results.some((result) => result.status === "COMPLETED" || result.status === "ENDED")) {
            health.lastSuccessfulCollection = new Date(this.runtime.now()).toISOString();
          }
          const failed = collection.results.filter((result) => result.status === "FAILED");
          if (failed.length > 0) {
            health.lastError = `${failed.length} collection stream(s) failed: ${failed.map((item) => item.errorReason ?? item.videoId).join(", ")}`;
          }
          if (collection.criticalError && isCriticalKind(collection.criticalError)) {
            registerCritical(collection.criticalError, `Collection stopped: ${collection.criticalError}`);
          }
          this.updateApiHealth(health);
          await this.persistPhase(state, registry, health);
        }
      }

      const combined = await this.pipeline.combine();
      totalMessages = combined.totalMessages;
      uniqueMessages = combined.uniqueMessages;
      state.totalUniqueMessages = combined.uniqueMessages;
      this.updateApiHealth(health);
      if (!health.quotaError && !fatalError && !skipRemainingApiWork) health.lastError = null;
    } catch (error) {
      const kind = errorKind(error);
      if (kind && isCriticalKind(kind)) registerCritical(kind, errorMessage(error));
      else health.lastError = errorMessage(error);
    }

    const finishedAt = new Date(this.runtime.now()).toISOString();
    state.lastCycleFinishedAt = finishedAt;
    const candidateStreams: ContinuousCandidate[] = selectedReports.map((report) => ({
      videoId: report.videoId,
      youtubeUrl: youtubeWatchUrl(report.videoId),
      judolScore: report.judolScore,
      severity: report.severity,
    }));
    const report: ContinuousCycleReport = {
      cycle,
      startedAt,
      finishedAt,
      livestreamsDiscovered: discovered.length,
      livestreamsWithActiveChat: discovered.filter((stream) => Boolean(stream.activeLiveChatId)).length,
      newLivestreams,
      streamsPrescanned,
      candidates: selectedReports.length,
      messagesCollected,
      uniqueMessagesAdded: Math.max(0, uniqueMessages - previousUniqueMessages),
      totalUniqueMessages: uniqueMessages,
      apiRequests: this.pipeline.cycleApiRequests() ?? emptyApiRequests(),
      candidateStreams,
    };
    const summary = this.summary(state, registry, totalMessages, uniqueMessages);
    this.updateApiHealth(health);
    await Promise.all([
      this.storage.saveState(state),
      this.storage.saveRegistry(registry),
      this.storage.saveHealth(health),
      this.storage.saveCycle(report),
      this.storage.saveSummary(summary),
      this.storage.saveLinks(registry, this.settings.minimumStreamScore),
    ]);
    await this.log(
      `Cycle ${cycle} complete: ${discovered.length} live, ${selectedReports.length} candidates, ${messagesCollected} new messages, ${uniqueMessages} unique total`,
      verbose,
    );
    this.runtime.info(
      `[Cycle ${cycle}] ${discovered.length} live (${newLivestreams} new), ${streamsPrescanned} prescanned, ${selectedReports.length} candidates, ${messagesCollected} new messages, ${uniqueMessages} unique total.`,
    );

    if (stopAfterCycle) this.requestShutdown();
    if (fatalError) throw fatalError;
    return registry;
  }

  private updateApiHealth(health: ContinuousHealth): void {
    const lastSuccessful = this.pipeline.lastSuccessfulApiCall();
    if (lastSuccessful) health.lastSuccessfulApiCall = lastSuccessful;
  }

  private persistPhase(
    state: ContinuousRunnerState,
    registry: Record<string, ContinuousSeenVideo>,
    health: ContinuousHealth,
  ): Promise<void[]> {
    return Promise.all([
      this.storage.saveState(state),
      this.storage.saveRegistry(registry),
      this.storage.saveHealth(health),
      this.storage.saveLinks(registry, this.settings.minimumStreamScore),
    ]);
  }

  private summary(
    state: ContinuousRunnerState,
    registry: Record<string, ContinuousSeenVideo>,
    totalMessages: number,
    uniqueMessages: number,
  ): ContinuousSummary {
    const records = Object.values(registry);
    return {
      totalCycles: state.cycleNumber,
      uniqueStreamsFound: records.length,
      streamsContainingActiveChat: records.filter((record) => Boolean(record.activeLiveChatId)).length,
      streamsPrescanned: records.filter((record) => record.prescanCount > 0).length,
      highRiskCandidateCount: records.filter(
        (record) => (record.lastJudolScore ?? -1) >= this.settings.minimumStreamScore,
      ).length,
      totalRawMessages: totalMessages,
      totalUniqueMessages: uniqueMessages,
      currentDatasetSize: uniqueMessages,
      currentProcessUptimeSeconds: Math.max(0, Math.floor((this.runtime.now() - this.runStartedAt) / 1_000)),
      updatedAt: new Date(this.runtime.now()).toISOString(),
    };
  }

  private async interruptibleWait(milliseconds: number): Promise<void> {
    if (milliseconds <= 0 || this.shutdownRequested) return;
    let wake: (() => void) | undefined;
    try {
      await Promise.race([
        this.runtime.sleep(milliseconds),
        new Promise<void>((resolve) => {
          wake = resolve;
          this.waiters.add(resolve);
        }),
      ]);
    } finally {
      if (wake) this.waiters.delete(wake);
    }
  }

  private async log(message: string, verbose: boolean): Promise<void> {
    await this.storage.appendLog(`${new Date(this.runtime.now()).toISOString()} ${message}`);
    if (verbose) this.runtime.info(message);
  }

  private formatMinutes(milliseconds: number): string {
    return Number((milliseconds / 60_000).toFixed(2)).toString();
  }
}
