import { createHash } from "node:crypto";

import type { DatasetRecord } from "../datasets/dataset.types.js";
import { normalizeText } from "../processing/normalize.js";
import { obfuscateGamblingTerm } from "./obfuscation.js";
import { appendEmoji, applyPresentationMutation, applyTypo, type SyntheticRandom } from "./mutations.js";
import { createGenerationReport, type SyntheticGenerationReport } from "./report.js";
import {
  syntheticLabels,
  templatesByLabel,
  type SyntheticDifficulty,
  type SyntheticLabel,
  type SyntheticTemplate,
} from "./templates.js";

export interface SyntheticRecord extends DatasetRecord {
  source: "synthetic";
  synthetic: true;
  templateId: string;
  variationType: string;
  generationSeed: number;
  difficulty: SyntheticDifficulty;
  matchedConcepts: string[];
}

export interface SyntheticRatios {
  JUDOL_PROMOTION: number;
  JUDOL_DISCUSSION: number;
  NON_JUDOL: number;
  UNCERTAIN: number;
}

export interface SyntheticGeneratorOptions {
  size: number;
  seed: number;
  ratios: SyntheticRatios;
  obfuscationRate: number;
  typoRate: number;
  emojiRate: number;
  minimumTextLength: number;
  label?: SyntheticLabel;
  difficulty?: SyntheticDifficulty;
  templates?: Partial<Record<SyntheticLabel, SyntheticTemplate[]>>;
}

export interface SyntheticGenerationResult {
  records: SyntheticRecord[];
  report: SyntheticGenerationReport;
}

class Mulberry32 implements SyntheticRandom {
  private state: number;

  constructor(seed: number) {
    this.state = seed >>> 0;
  }

  next(): number {
    let value = this.state += 0x6D2B79F5;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4_294_967_296;
  }

  int(maximumExclusive: number): number {
    return maximumExclusive <= 0 ? 0 : Math.floor(this.next() * maximumExclusive);
  }

  pick<T>(items: readonly T[]): T | undefined {
    return items.length === 0 ? undefined : items[this.int(items.length)];
  }

  chance(probability: number): boolean {
    return this.next() < probability;
  }
}

function assertOptions(options: SyntheticGeneratorOptions): void {
  if (!Number.isInteger(options.size) || options.size <= 0) throw new Error("Synthetic size must be a positive integer.");
  if (!Number.isInteger(options.seed) || options.seed < 0) throw new Error("Synthetic seed must be a non-negative integer.");
  if (!Number.isInteger(options.minimumTextLength) || options.minimumTextLength <= 0) {
    throw new Error("SYNTHETIC_MIN_TEXT_LENGTH must be a positive integer.");
  }
  for (const [name, rate] of Object.entries({
    obfuscation: options.obfuscationRate,
    typo: options.typoRate,
    emoji: options.emojiRate,
  })) {
    if (rate < 0 || rate > 1) throw new Error(`${name} rate must be between zero and one.`);
  }
  const total = syntheticLabels.reduce((sum, label) => sum + options.ratios[label], 0);
  if (Math.abs(total - 1) > 0.000_001) throw new Error("Synthetic label ratios must sum to exactly 1.");
}

function quotas(size: number, ratios: SyntheticRatios, label?: SyntheticLabel): Record<SyntheticLabel, number> {
  if (label) {
    return Object.fromEntries(syntheticLabels.map((item) => [item, item === label ? size : 0])) as Record<SyntheticLabel, number>;
  }
  const raw = syntheticLabels.map((item) => ({ label: item, exact: size * ratios[item] }));
  const allocated = Object.fromEntries(raw.map(({ label, exact }) => [label, Math.floor(exact)])) as Record<SyntheticLabel, number>;
  let remaining = size - Object.values(allocated).reduce((sum, value) => sum + value, 0);
  for (const item of [...raw].sort((left, right) => (right.exact % 1) - (left.exact % 1) || left.label.localeCompare(right.label))) {
    if (remaining <= 0) break;
    allocated[item.label] += 1;
    remaining -= 1;
  }
  return allocated;
}

function chooseTemplate(
  label: SyntheticLabel,
  options: SyntheticGeneratorOptions,
  random: SyntheticRandom,
): SyntheticTemplate {
  const available = (options.templates?.[label] ?? templatesByLabel[label])
    .filter((template) => !options.difficulty || template.difficulty === options.difficulty);
  const template = random.pick(available);
  if (!template) throw new Error(`No synthetic template is available for ${label}.`);
  return template;
}

function syntheticId(seed: number, index: number, text: string): string {
  return `synthetic-${createHash("sha256")
    .update(`${seed}\0${index}\0${text}`)
    .digest("hex")
    .slice(0, 24)}`;
}

function applyMutations(
  template: SyntheticTemplate,
  random: SyntheticRandom,
  options: SyntheticGeneratorOptions,
): { text: string; variationType: string } {
  let text = template.render(random).replace(/\s+/gu, " ").trim();
  const variations: string[] = [];
  if (random.chance(0.7)) {
    const tail = random.pick([
      "nih", "bang", "ya", "dong", "bro", "sih", "hari ini", "deh", "teman-teman",
      "buat yang nanya", "menurut kalian", "di live ini", "tadi pagi", "malam ini", "besok lagi",
      "kayaknya", "menurutku", "serius", "lumayan", "beneran", "coba lihat", "jangan kelewatan",
      "udah cek belum", "biar tahu", "sambil santai", "buat referensi", "ramai juga", "lagi dibahas",
      "di komentar", "pada setuju", "semoga membantu", "makasih", "mantap", "keren", "gimana nih",
      "wkwk", "hehe", "loh", "kok bisa", "ya kan", "betul banget",
    ]);
    if (tail) {
      text = `${text} ${tail}`;
      variations.push("casual-tail");
    }
  }
  if (template.label === "JUDOL_PROMOTION" && random.chance(options.obfuscationRate)) {
    const changed = obfuscateGamblingTerm(text, random);
    if (changed !== text) variations.push("obfuscation");
    text = changed;
  }
  if (random.chance(options.typoRate)) {
    const changed = applyTypo(text, random);
    if (changed !== text) variations.push("typo");
    text = changed;
  }
  const presentation = applyPresentationMutation(text, random);
  text = presentation.text;
  if (presentation.variation !== "clean") variations.push(presentation.variation);
  if (random.chance(options.emojiRate)) {
    text = appendEmoji(text, random);
    variations.push("emoji");
  }
  return { text, variationType: variations.length === 0 ? "clean" : variations.join("+") };
}

function isSafeText(text: string, minimumTextLength: number): boolean {
  if (text.trim().length < minimumTextLength) return false;
  if (/\b(?:https?:\/\/|www\.)/iu.test(text)) return false;
  const domains = text.match(/\b[a-z][a-z0-9-]*\.example\.[a-z]+\b/giu) ?? [];
  return domains.every((domain) => domain.endsWith(".example.invalid"));
}

export function generateSyntheticDataset(options: SyntheticGeneratorOptions): SyntheticGenerationResult {
  assertOptions(options);
  const random = new Mulberry32(options.seed);
  const targets = quotas(options.size, options.ratios, options.label);
  const pending = syntheticLabels.flatMap((label) => Array.from({ length: targets[label] }, () => label));
  const records: SyntheticRecord[] = [];
  const normalizedTexts = new Set<string>();
  let duplicatesRejected = 0;
  let attempts = 0;
  const maximumAttempts = options.size * 200;

  for (const label of pending) {
    let generated: SyntheticRecord | undefined;
    while (!generated && attempts < maximumAttempts) {
      attempts += 1;
      const template = chooseTemplate(label, options, random);
      const mutation = applyMutations(template, random, options);
      const normalizedText = normalizeText(mutation.text);
      if (!isSafeText(mutation.text, options.minimumTextLength)) continue;
      if (normalizedTexts.has(normalizedText)) {
        duplicatesRejected += 1;
        continue;
      }
      normalizedTexts.add(normalizedText);
      const fictionalBrand = template.concepts.includes("fictional_brand") || mutation.text.includes(".example.invalid");
      generated = {
        id: syntheticId(options.seed, records.length, mutation.text),
        text: mutation.text,
        normalizedText,
        label,
        source: "synthetic",
        synthetic: true,
        templateId: template.id,
        variationType: mutation.variationType,
        generationSeed: options.seed,
        difficulty: template.difficulty,
        matchedConcepts: [...template.concepts],
        metadata: {
          concepts: [...template.concepts],
          ...(template.context ? { context: template.context } : {}),
          ...(template.ambiguousTerm ? { ambiguousTerm: template.ambiguousTerm } : {}),
          ...(fictionalBrand ? { fictionalBrand: true } : {}),
        },
      };
    }
    if (!generated) throw new Error(`Unable to generate ${options.size} unique synthetic records within the attempt limit.`);
    records.push(generated);
  }

  return {
    records,
    report: createGenerationReport(records, options.seed, options.size, duplicatesRejected),
  };
}
