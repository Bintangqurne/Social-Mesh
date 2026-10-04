import type { ApiRequestCounts } from "./api-budget.js";

export type ContinuousVideoStatus = "ACTIVE" | "ENDED" | "FAILED" | "IGNORED";

export interface ContinuousSeenVideo {
  videoId: string;
  youtubeUrl: string;
  title: string;
  channelId: string;
  channelTitle: string;
  country?: string;
  concurrentViewers: number;
  activeLiveChatId?: string;
  firstSeenAt: string;
  lastSeenAt: string;
  prescanCount: number;
  collectionCount: number;
  lastJudolScore?: number;
  severity?: string;
  sampleSize?: number;
  messagesCollected: number;
  status: ContinuousVideoStatus;
}

export type ContinuousRunnerStatus = "RUNNING" | "STOPPED" | "FAILED";

export interface ContinuousRunnerState {
  startedAt: string;
  lastCycleStartedAt?: string;
  lastCycleFinishedAt?: string;
  cycleNumber: number;
  totalStreamsDiscovered: number;
  totalStreamsPrescanned: number;
  totalCandidatesSelected: number;
  totalMessagesCollected: number;
  totalUniqueMessages: number;
  status: ContinuousRunnerStatus;
}

export interface ContinuousHealth {
  lastSuccessfulApiCall: string | null;
  lastSuccessfulDiscovery: string | null;
  lastSuccessfulCollection: string | null;
  lastError: string | null;
  quotaError: string | null;
}

export interface ContinuousCandidate {
  videoId: string;
  youtubeUrl: string;
  judolScore: number;
  severity: string;
}

export interface ContinuousCycleReport {
  cycle: number;
  startedAt: string;
  finishedAt: string;
  livestreamsDiscovered: number;
  livestreamsWithActiveChat: number;
  newLivestreams: number;
  streamsPrescanned: number;
  candidates: number;
  messagesCollected: number;
  uniqueMessagesAdded: number;
  totalUniqueMessages: number;
  apiRequests: ApiRequestCounts;
  candidateStreams: ContinuousCandidate[];
}

export interface ContinuousSummary {
  totalCycles: number;
  uniqueStreamsFound: number;
  streamsContainingActiveChat: number;
  streamsPrescanned: number;
  highRiskCandidateCount: number;
  totalRawMessages: number;
  totalUniqueMessages: number;
  currentDatasetSize: number;
  currentProcessUptimeSeconds: number;
  updatedAt: string;
}

export interface ContinuousRunOptions {
  hours?: number;
  cycles?: number;
  verbose: boolean;
}
