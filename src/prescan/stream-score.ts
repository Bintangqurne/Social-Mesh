import {
  detectJudolMessage,
  type JudolDetectionResult,
  type JudolDetectorThresholds,
} from "../detector/judol-detector.js";
import { extractSuspiciousTerms } from "../detector/judol-signals.js";
import { clusterExactNormalizedSpam } from "../processing/spam-clustering.js";
import type { LiveChatDiscoveryInput, RawLiveChatMessage } from "../youtube/live-chat.types.js";

export type JudolRiskSeverity = "LOW" | "MEDIUM" | "HIGH" | "VERY_HIGH";

export interface SeverityThresholds {
  medium: number;
  high: number;
  veryHigh: number;
}

export interface SignalFrequency {
  signal: string;
  count: number;
}

export interface SuspiciousTermFrequency {
  term: string;
  count: number;
}

export interface PrescanStreamReport {
  videoId: string;
  youtubeUrl: string;
  title: string;
  channelTitle: string;
  concurrentViewers: number;
  country?: string;
  sampleSize: number;
  promotionCount: number;
  discussionCount: number;
  uncertainCount: number;
  nonJudolCount: number;
  promotionRate: number;
  discussionRate: number;
  uncertainRate: number;
  highConfidencePromotionCount: number;
  messagesWithUrl: number;
  suspiciousUrlCount: number;
  repeatedSpamMessages: number;
  repeatedSpamClusters: number;
  uniqueJudolSignals: number;
  topSignals: SignalFrequency[];
  topSuspiciousTerms: SuspiciousTermFrequency[];
  judolScore: number;
  severity: JudolRiskSeverity;
  scannedAt: string;
}

export function youtubeWatchUrl(videoId: string): string {
  return `https://www.youtube.com/watch?v=${videoId}`;
}

export interface PrescanAnalysis {
  report: PrescanStreamReport;
  examples: Array<{ text: string; detection: JudolDetectionResult }>;
}

export function severityForScore(
  score: number,
  thresholds: SeverityThresholds,
): JudolRiskSeverity {
  if (score >= thresholds.veryHigh) return "VERY_HIGH";
  if (score >= thresholds.high) return "HIGH";
  if (score >= thresholds.medium) return "MEDIUM";
  return "LOW";
}

function rate(count: number, total: number): number {
  return total === 0 ? 0 : Number((count / total).toFixed(4));
}

function frequencies(values: string[], limit = 20): SignalFrequency[] {
  const counts = new Map<string, number>();
  for (const value of values) counts.set(value, (counts.get(value) ?? 0) + 1);
  return [...counts.entries()]
    .sort((left, right) => right[1] - left[1] || left[0].localeCompare(right[0]))
    .slice(0, limit)
    .map(([signal, count]) => ({ signal, count }));
}

export function analyzePrescanStream(
  stream: LiveChatDiscoveryInput,
  messages: RawLiveChatMessage[],
  detectorThresholds: JudolDetectorThresholds,
  severityThresholds: SeverityThresholds,
  scannedAt = new Date().toISOString(),
): PrescanAnalysis {
  const textMessages = messages.filter(
    (message) => message.messageType === "textMessageEvent" && message.text.trim().length > 0,
  );
  const analyzed = textMessages.map((message) => ({
    message,
    detection: detectJudolMessage(message.text, detectorThresholds),
  }));
  const promotion = analyzed.filter(({ detection }) => detection.category === "JUDOL_PROMOTION");
  const discussion = analyzed.filter(({ detection }) => detection.category === "JUDOL_DISCUSSION");
  const uncertain = analyzed.filter(({ detection }) => detection.category === "UNCERTAIN");
  const nonJudol = analyzed.filter(({ detection }) => detection.category === "NON_JUDOL");
  const highConfidencePromotionCount = promotion.filter(({ detection }) => detection.score >= 90).length;
  const messagesWithUrl = analyzed.filter(({ detection }) => detection.matchedSignals.includes("destination:url")).length;
  const suspiciousUrlCount = analyzed.filter(({ detection }) => (
    detection.matchedSignals.includes("destination:url")
    && detection.matchedSignals.some((signal) => (
      signal.startsWith("gambling:")
      || signal.startsWith("obfuscated:")
      || signal.startsWith("promotion:")
      || signal.startsWith("suspicious:")
    ))
  )).length;
  const spamCandidates = analyzed.filter(({ detection }) => (
    detection.category === "JUDOL_PROMOTION" || detection.category === "UNCERTAIN"
  ));
  const spam = clusterExactNormalizedSpam(spamCandidates.map(({ message }) => message.text));
  const allSignals = analyzed.flatMap(({ detection }) => detection.matchedSignals);
  const suspiciousTerms = analyzed.flatMap(({ message }) => extractSuspiciousTerms(message.text));
  const sampleSize = analyzed.length;
  const promotionRate = rate(promotion.length, sampleSize);
  const highConfidenceRate = rate(highConfidencePromotionCount, sampleSize);
  const suspiciousUrlRate = rate(suspiciousUrlCount, sampleSize);
  const repeatedSpamRate = rate(spam.repeatedSpamMessages, sampleSize);
  const uniqueSignals = new Set(allSignals.filter((signal) => !signal.startsWith("discussion:")));
  const judolScore = Number(Math.min(100,
    Math.min(promotionRate / 0.3, 1) * 50
    + Math.min(highConfidenceRate / 0.2, 1) * 20
    + Math.min(suspiciousUrlRate / 0.15, 1) * 15
    + Math.min(repeatedSpamRate / 0.2, 1) * 10
    + Math.min(uniqueSignals.size / 10, 1) * 5,
  ).toFixed(2));

  const report: PrescanStreamReport = {
    videoId: stream.videoId,
    youtubeUrl: youtubeWatchUrl(stream.videoId),
    title: stream.title,
    channelTitle: stream.channelTitle,
    concurrentViewers: stream.concurrentViewers,
    ...(stream.country ? { country: stream.country } : {}),
    sampleSize,
    promotionCount: promotion.length,
    discussionCount: discussion.length,
    uncertainCount: uncertain.length,
    nonJudolCount: nonJudol.length,
    promotionRate,
    discussionRate: rate(discussion.length, sampleSize),
    uncertainRate: rate(uncertain.length, sampleSize),
    highConfidencePromotionCount,
    messagesWithUrl,
    suspiciousUrlCount,
    repeatedSpamMessages: spam.repeatedSpamMessages,
    repeatedSpamClusters: spam.repeatedSpamClusters,
    uniqueJudolSignals: uniqueSignals.size,
    topSignals: frequencies(allSignals),
    topSuspiciousTerms: frequencies(suspiciousTerms).map(({ signal, count }) => ({ term: signal, count })),
    judolScore,
    severity: severityForScore(judolScore, severityThresholds),
    scannedAt,
  };

  return {
    report,
    examples: promotion.slice(0, 3).map(({ message, detection }) => ({
      text: message.text,
      detection,
    })),
  };
}

export function rankPrescanReports(reports: PrescanStreamReport[]): PrescanStreamReport[] {
  return [...new Map(reports.map((report) => [report.videoId, report])).values()].sort(
    (left, right) => right.judolScore - left.judolScore
      || right.promotionRate - left.promotionRate
      || right.concurrentViewers - left.concurrentViewers
      || left.videoId.localeCompare(right.videoId),
  );
}

export function selectPrescanCandidates(
  reports: PrescanStreamReport[],
  minimumScore: number,
  top?: number,
): PrescanStreamReport[] {
  const candidates = rankPrescanReports(reports).filter((report) => report.judolScore >= minimumScore);
  return top === undefined ? candidates : candidates.slice(0, top);
}
