import { normalizeObfuscatedGamblingTerms, normalizeText } from "../processing/normalize.js";
import {
  BIRD_CONTEXT_PATTERN,
  DISCUSSION_PATTERNS,
  extractSuspiciousTerms,
  extractUrls,
  GAMBLING_PATTERNS,
  HARDWARE_CONTEXT_PATTERN,
  matchNamedPatterns,
  MONEY_CLAIM_PATTERNS,
  PROMOTION_PATTERNS,
  TRANSACTION_PATTERNS,
} from "./judol-signals.js";

export type JudolCategory = "JUDOL_PROMOTION" | "JUDOL_DISCUSSION" | "UNCERTAIN" | "NON_JUDOL";

export interface JudolDetectionResult {
  score: number;
  category: JudolCategory;
  matchedSignals: string[];
  penalties: string[];
  normalizedText: string;
}

export interface JudolDetectorThresholds {
  promotion: number;
  uncertain: number;
}

export const DEFAULT_JUDOL_THRESHOLDS: JudolDetectorThresholds = {
  promotion: 70,
  uncertain: 40,
};

export function detectJudolMessage(
  text: string,
  thresholds: JudolDetectorThresholds = DEFAULT_JUDOL_THRESHOLDS,
): JudolDetectionResult {
  const normalized = normalizeText(text);
  const deobfuscated = normalizeObfuscatedGamblingTerms(normalized);
  const explicitGambling = matchNamedPatterns(normalized, GAMBLING_PATTERNS);
  const allGambling = matchNamedPatterns(deobfuscated, GAMBLING_PATTERNS);
  const explicitSet = new Set(explicitGambling);
  const obfuscatedGambling = allGambling.filter((signal) => !explicitSet.has(signal));
  const transaction = matchNamedPatterns(deobfuscated, TRANSACTION_PATTERNS);
  const promotion = matchNamedPatterns(deobfuscated, PROMOTION_PATTERNS);
  const discussion = matchNamedPatterns(deobfuscated, DISCUSSION_PATTERNS);
  const moneyClaimCount = MONEY_CLAIM_PATTERNS.filter((pattern) => pattern.test(deobfuscated)).length;
  const urls = extractUrls(deobfuscated);
  const suspiciousTerms = extractSuspiciousTerms(deobfuscated);
  const hasHardwareContext = HARDWARE_CONTEXT_PATTERN.test(deobfuscated);
  const hasBirdContext = allGambling.includes("gacor") && BIRD_CONTEXT_PATTERN.test(deobfuscated);
  const matchedSignals = [
    ...explicitGambling.map((signal) => `gambling:${signal}`),
    ...obfuscatedGambling.map((signal) => `obfuscated:${signal}`),
    ...transaction.map((signal) => `transaction:${signal}`),
    ...promotion.map((signal) => `promotion:${signal}`),
    ...discussion.map((signal) => `discussion:${signal}`),
    ...(moneyClaimCount > 0 ? ["money-claim"] : []),
    ...(urls.length > 0 ? ["destination:url"] : []),
    ...suspiciousTerms.map((term) => `suspicious:${term}`),
  ];
  const penalties: string[] = [];
  let score = 0;

  if (allGambling.length > 0) score += obfuscatedGambling.length > 0 ? 30 : 25;
  if (transaction.length > 0) score += 20;
  if (promotion.length > 0) score += 25;
  score += Math.min(moneyClaimCount, 2) * 20;
  if (urls.length > 0) score += 10;
  if (suspiciousTerms.length > 0) score += 15;
  if (allGambling.length > 0 && urls.length > 0) {
    score += 20;
    matchedSignals.push("combo:gambling-url");
  }
  if (allGambling.length > 0 && transaction.length > 0) {
    score += 15;
    matchedSignals.push("combo:gambling-transaction");
  }
  if (allGambling.length > 0 && promotion.length > 0) {
    score += 20;
    matchedSignals.push("combo:gambling-promotion");
  }
  if (promotion.length > 0 && transaction.length > 0) {
    score += 15;
    matchedSignals.push("combo:promotion-transaction");
  }
  if (promotion.length > 0 && moneyClaimCount > 0) {
    score += 15;
    matchedSignals.push("combo:promotion-money");
  }
  if (transaction.length > 0 && moneyClaimCount > 0) {
    score += 20;
    matchedSignals.push("combo:transaction-money");
  }
  if (discussion.length > 0) {
    score -= 40;
    penalties.push("anti-judol-discussion:-40");
  }
  if (hasHardwareContext) {
    score -= 35;
    penalties.push("computer-hardware-context:-35");
  }
  if (hasBirdContext) {
    score -= 30;
    penalties.push("bird-context:-30");
  }

  score = Math.max(0, Math.min(100, score));
  let category: JudolCategory;
  if (discussion.length > 0 && allGambling.length > 0) category = "JUDOL_DISCUSSION";
  else if (score >= thresholds.promotion) category = "JUDOL_PROMOTION";
  else if (score >= thresholds.uncertain) category = "UNCERTAIN";
  else category = "NON_JUDOL";

  return {
    score,
    category,
    matchedSignals: [...new Set(matchedSignals)],
    penalties,
    normalizedText: deobfuscated,
  };
}
