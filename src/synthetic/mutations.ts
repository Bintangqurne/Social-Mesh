import { promotionalEmoji } from "./emoji.js";

export interface SyntheticRandom {
  next(): number;
  int(maximumExclusive: number): number;
  pick<T>(items: readonly T[]): T | undefined;
  chance(probability: number): boolean;
}

const TYPO_REPLACEMENTS: Array<[RegExp, string]> = [
  [/\bdeposit\b/iu, "depsoit"],
  [/\bdepo\b/iu, "deppo"],
  [/\bbonus\b/iu, "bonuss"],
  [/\bgacor\b/iu, "gacorr"],
  [/\bdaftar\b/iu, "dftar"],
];

export function applyTypo(text: string, random: SyntheticRandom): string {
  const options = TYPO_REPLACEMENTS.filter(([pattern]) => pattern.test(text));
  const selected = random.pick(options);
  return selected ? text.replace(selected[0], selected[1]) : text;
}

export function applyPresentationMutation(text: string, random: SyntheticRandom): {
  text: string;
  variation: string;
} {
  const style = random.int(9);
  if (style === 0) return { text: text.toUpperCase(), variation: "uppercase" };
  if (style === 1) return { text: text.replace(/\s+/gu, "   "), variation: "wide-whitespace" };
  if (style === 2) {
    return text.includes("@")
      ? { text: text.replace(/\s+/gu, "   "), variation: "wide-whitespace" }
      : { text: text.replace(/\s+/gu, "-"), variation: "hyphenated" };
  }
  if (style === 3) {
    return text.includes("@")
      ? { text: text.replace(/\s+/gu, "   "), variation: "wide-whitespace" }
      : { text: text.replace(/\s+/gu, "..."), variation: "punctuated" };
  }
  if (style === 4) {
    return {
      text: text.split("").map((character, index) => (
        index % 2 === 0 ? character.toUpperCase() : character.toLowerCase()
      )).join(""),
      variation: "mixed-case",
    };
  }
  if (style === 5) {
    return text.includes("@")
      ? { text: text.replace(/\s+/gu, "   "), variation: "wide-whitespace" }
      : { text: text.replace(/\s+/gu, "_"), variation: "underscored" };
  }
  if (style === 6) return { text: `${text}!!!`, variation: "exclamatory" };
  if (style === 7) {
    const firstSpace = text.indexOf(" ");
    return firstSpace < 0
      ? { text, variation: "clean" }
      : { text: `${text.slice(0, firstSpace)}, ${text.slice(firstSpace + 1)}`, variation: "comma-pause" };
  }
  return { text, variation: "clean" };
}

export function appendEmoji(text: string, random: SyntheticRandom): string {
  const emoji = random.pick(promotionalEmoji);
  return emoji ? `${text} ${emoji}` : text;
}
