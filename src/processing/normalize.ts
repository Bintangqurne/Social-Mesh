const ZERO_WIDTH_CHARACTERS = /[\u200B-\u200D\u2060\uFEFF]/gu;

const OBFUSCATED_GAMBLING_PATTERNS: Array<[RegExp, string]> = [
  [/\bs[1i|]ot\b/giu, "slot"],
  [/\bsl[0o]t\b/giu, "slot"],
  [/\bg[4a@]cor\b/giu, "gacor"],
  [/\bm[4a]x\s*w[1i]n\b/giu, "maxwin"],
  [/\bj[0o]d[0o]l\b/giu, "judol"],
];

export function normalizeText(text: string): string {
  return text
    .normalize("NFKC")
    .replace(ZERO_WIDTH_CHARACTERS, "")
    .replace(/\r\n?/gu, "\n")
    .toLocaleLowerCase("id-ID")
    .replace(/\s+/gu, " ")
    .trim();
}

export function normalizeObfuscatedGamblingTerms(text: string): string {
  return OBFUSCATED_GAMBLING_PATTERNS.reduce(
    (current, [pattern, replacement]) => current.replace(pattern, replacement),
    text,
  );
}
