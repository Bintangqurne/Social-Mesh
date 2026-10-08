export type NamedPattern = readonly [name: string, pattern: RegExp];

export const GAMBLING_PATTERNS: NamedPattern[] = [
  ["judi-online", /\bjudi\s+online\b/u],
  ["maxwin", /\bmax\s*win\b/u],
  ["jackpot", /\bjackpot\b/u],
  ["pragmatic", /\bpragmatic\b/u],
  ["scatter", /\bscatter\b/u],
  ["betting", /\bbetting\b/u],
  ["casino", /\bcasino\b/u],
  ["judol", /\bjudol\b/u],
  ["togel", /\btogel\b/u],
  ["toto-market", /\btoto\s+(?:macau|hk|sgp|sdy|hongkong)\b/u],
  ["live-draw", /\blive\s+draw\b/u],
  ["lotto", /\blotto\b/u],
  ["bandar", /\bbandar\s+(?:togel|bola|slot|judi|casino)\b/u],
  ["slot", /\bslot\b/u],
  ["gacor", /\bgacor\b/u],
  ["bet", /\bbet\b/u],
];

export const TRANSACTION_PATTERNS: NamedPattern[] = [
  ["withdrawal", /\bwithdrawal\b/u],
  ["withdraw", /\bwithdraw\b/u],
  ["deposit", /\bdeposit\b/u],
  ["topup", /\btop\s*up\b/u],
  ["depo", /\bdepo\b/u],
  ["wd", /\bwd\b/u],
];

export const PROMOTION_PATTERNS: NamedPattern[] = [
  ["bonus-new-member", /\bbonus\s+new\s+member\b/u],
  ["bonus-member", /\bbonus\s+member\b/u],
  ["bonus-deposit", /\bbonus\s+(?:deposit|depo)\b/u],
  ["daftar-sekarang", /\bdaftar\s+sekarang\b/u],
  ["link-alternatif", /\blink\s+alternatif\b/u],
  ["link-bio", /\blink\s+(?:di\s+)?bio\b/u],
  ["claim-bonus", /\bclaim\s+bonus\b/u],
  ["promo-member", /\bpromo\s+member\b/u],
  ["bonus-harian", /\bbonus\s+harian\b/u],
  ["register", /\bregister\b/u],
  ["bonus", /\bbonus\b/u],
];

export const MONEY_CLAIM_PATTERNS: RegExp[] = [
  /\bmodal\s+(?:\d+[\s.]*(?:k|rb|ribu)?|receh)\b/u,
  /\bjadi\s+\d+[\s.]*(?:jt|juta|k|rb|ribu)\b/u,
  /\bwd\s+\d+[\s.]*(?:jt|juta|k|rb|ribu)\b/u,
  /\bcuan\s+\d+\s*x\b/u,
];

export const DISCUSSION_PATTERNS: NamedPattern[] = [
  ["memberantas", /\bmemberantas\b/u],
  ["blokir", /\bblokir\b/u],
  ["bahaya", /\bbahaya\b/u],
  ["meresahkan", /\bmeresahkan\b/u],
  ["korban-judi", /\bkorban\s+judi\b/u],
  ["kecanduan-judi", /\bkecanduan\s+judi\b/u],
  ["stop-judi", /\bstop\s+judi\b/u],
  ["jangan-main", /\bjangan\s+main\b/u],
  ["dilarang", /\bdilarang\b/u],
  ["pidana", /\bpidana\b/u],
  ["penipuan-judi", /\bpenipuan\s+judi\b/u],
  ["iklan-mengganggu", /\biklan\s+judi(?:\s+online)?\s+(?:makin\s+)?mengganggu\b/u],
];

export const HARDWARE_CONTEXT_PATTERN = /\bslot\s+(?:ram|ssd|pcie|kartu)\b/u;
export const BIRD_CONTEXT_PATTERN = /\b(?:burung|murai|kenari|kicau)\b/u;

export const URL_PATTERN = /(?:https?:\/\/[^\s]+|www\.[^\s]+|\b(?:t\.me|wa\.me|bit\.ly)\/[^\s]+|\b[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)+(?:\/[^\s]*)?)/giu;

export function matchNamedPatterns(text: string, patterns: NamedPattern[]): string[] {
  return patterns.filter(([, pattern]) => pattern.test(text)).map(([name]) => name);
}

export function extractUrls(text: string): string[] {
  return [...text.matchAll(URL_PATTERN)].map((match) => match[0]);
}

export function extractSuspiciousTerms(text: string): string[] {
  const tokens = text.match(/[a-z0-9]+/gu) ?? [];
  const suspicious = tokens.filter((token) => {
    if (/^[a-z]+(?:\d+)?(?:77|88|99|123|138|168|188|303|777|789|888|999)$/u.test(token)) return true;
    // Plain words end in "win" or "slot" too ("twin", "edwin"), so those suffixes need a number.
    return /^(?:[a-z0-9]{3,}bet|[a-z0-9]+(?:win|slot|gacor)\d+|(?:bet|slot|win|gacor)\d+)$/u.test(token);
  });
  return [...new Set(suspicious)];
}
