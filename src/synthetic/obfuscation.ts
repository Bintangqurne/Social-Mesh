import type { SyntheticRandom } from "./mutations.js";

const OBFUSCATIONS: Record<string, readonly string[]> = {
  slot: ["sl0t", "s1ot", "s|ot", "s.l.o.t", "s l o t"],
  gacor: ["g4cor", "g@cor", "g a c o r"],
  maxwin: ["m4xwin", "max win", "m a x w i n"],
  judol: ["jud0l", "j u d o l"],
};

export function obfuscateGamblingTerm(text: string, random: SyntheticRandom): string {
  const candidates = Object.keys(OBFUSCATIONS).filter((term) => new RegExp(`\\b${term}\\b`, "iu").test(text));
  const term = random.pick(candidates);
  if (!term) return text;
  const replacement = random.pick(OBFUSCATIONS[term] ?? []);
  return replacement ? text.replace(new RegExp(`\\b${term}\\b`, "iu"), replacement) : text;
}
