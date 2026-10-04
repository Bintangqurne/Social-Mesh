import type { CandidateResult } from "../datasets/dataset.types.js";
import { normalizeObfuscatedGamblingTerms, normalizeText } from "./normalize.js";

const GAMBLING_SIGNALS: Array<[string, RegExp]> = [
  ["judi online", /\bjudi\s+online\b/u],
  ["maxwin", /\bmax\s*win\b/u],
  ["jackpot", /\bjackpot\b/u],
  ["casino", /\bcasino\b/u],
  ["betting", /\bbetting\b/u],
  ["judol", /\bjudol\b/u],
  ["slot", /\bslot\b/u],
  ["gacor", /\bgacor\b/u],
  ["bet", /\bbet\b/u],
];

const TRANSACTION_SIGNALS: Array<[string, RegExp]> = [
  ["deposit", /\bdeposit\b/u],
  ["withdrawal", /\bwithdrawal\b/u],
  ["withdraw", /\bwithdraw\b/u],
  ["depo", /\bdepo\b/u],
  ["wd", /\bwd\b/u],
];

const PROMOTION_SIGNALS: Array<[string, RegExp]> = [
  ["bonus new member", /\bbonus\s+new\s+member\b/u],
  ["bonus member", /\bbonus\s+member\b/u],
  ["bonus deposit", /\bbonus\s+deposit\b/u],
  ["link alternatif", /\blink\s+alternatif\b/u],
  ["link bio", /\blink\s+(?:di\s+)?bio\b/u],
  ["claim bonus", /\bclaim\s+bonus\b/u],
  ["register", /\bregister\b/u],
  ["daftar", /\bdaftar\b/u],
];

const CONTACT_SIGNALS: Array<[string, RegExp]> = [
  ["telegram", /(?:\bt\.me\b|\btelegram\b)/u],
  ["whatsapp", /(?:\bwa\.me\b|\bwhatsapp\b)/u],
  ["website", /\bwebsite\b/u],
  ["link", /\blink\b/u],
];

const URL_PATTERN = /(?:https?:\/\/|www\.|\b(?:bit\.ly|t\.me|wa\.me)\/|\b[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)+\b)/iu;
const MONEY_CLAIM_PATTERNS = [
  /\bmodal\s+\d+[\s.]*(?:k|rb|ribu)?\b/u,
  /\bjadi\s+\d+[\s.]*(?:jt|juta|k|rb|ribu)\b/u,
  /\bwd\s+\d+[\s.]*(?:jt|juta|k|rb|ribu)\b/u,
  /\bcuan\s+\d+\s*x\b/u,
];
const SUSPICIOUS_NAME_PATTERN = /\b(?:[a-z0-9]*(?:slot|bet|win|gacor)[a-z0-9]*(?:77|88|99)|[a-z0-9]*(?:77|88|99)[a-z0-9]*(?:slot|bet|win|gacor)[a-z0-9]*)\b/u;

function matches(text: string, patterns: Array<[string, RegExp]>): string[] {
  return patterns.filter(([, pattern]) => pattern.test(text)).map(([name]) => name);
}

export function detectCandidate(text: string, threshold: number): CandidateResult {
  const normalized = normalizeText(text);
  const deobfuscated = normalizeObfuscatedGamblingTerms(normalized);
  const wasObfuscated = deobfuscated !== normalized;
  const gambling = matches(deobfuscated, GAMBLING_SIGNALS);
  const transaction = matches(deobfuscated, TRANSACTION_SIGNALS);
  const promotion = matches(deobfuscated, PROMOTION_SIGNALS);
  const contact = matches(deobfuscated, CONTACT_SIGNALS);
  const hasMoneyClaim = MONEY_CLAIM_PATTERNS.some((pattern) => pattern.test(deobfuscated));
  const hasUrl = URL_PATTERN.test(deobfuscated);
  const hasSuspiciousName = SUSPICIOUS_NAME_PATTERN.test(deobfuscated);
  const matchedSignals = [
    ...gambling.map((signal) => (wasObfuscated && !matches(normalized, GAMBLING_SIGNALS).includes(signal) ? `obfuscated:${signal}` : signal)),
    ...transaction,
    ...promotion,
    ...contact,
    ...(hasMoneyClaim ? ["money-claim"] : []),
    ...(hasUrl ? ["url"] : []),
    ...(hasSuspiciousName ? ["suspicious-name"] : []),
  ];

  let score = 0;
  if (gambling.length > 0) score += wasObfuscated ? 35 : 30;
  if (transaction.length > 0) score += 20;
  if (promotion.length > 0) score += 25;
  if (hasMoneyClaim) score += 20;
  if (hasUrl) score += 10;
  else if (contact.length > 0) score += 5;
  if (hasSuspiciousName) score += 5;
  if (gambling.length > 0 && hasUrl) score += 20;
  if (promotion.length > 0 && transaction.length > 0) score += 15;

  return { score, isCandidate: score >= threshold, matchedSignals: [...new Set(matchedSignals)] };
}
