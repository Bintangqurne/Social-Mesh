import type { SyntheticRecord } from "./generator.js";

export interface SyntheticGenerationReport {
  seed: number;
  requestedRecords: number;
  generatedRecords: number;
  duplicatesRejected: number;
  labelDistribution: Record<string, number>;
  difficultyDistribution: Record<string, number>;
  variationDistribution: Record<string, number>;
  obfuscationCount: number;
  typoCount: number;
  emojiCount: number;
  topTemplates: Array<{ templateId: string; count: number }>;
  averageLength: number;
}

function increment(counts: Record<string, number>, key: string): void {
  counts[key] = (counts[key] ?? 0) + 1;
}

export function createGenerationReport(
  records: SyntheticRecord[],
  seed: number,
  requestedRecords: number,
  duplicatesRejected: number,
): SyntheticGenerationReport {
  const labelDistribution: Record<string, number> = {};
  const difficultyDistribution: Record<string, number> = {};
  const variationDistribution: Record<string, number> = {};
  const templates: Record<string, number> = {};
  let obfuscationCount = 0;
  let typoCount = 0;
  let emojiCount = 0;
  let totalLength = 0;

  for (const record of records) {
    increment(labelDistribution, record.label ?? "UNKNOWN");
    increment(difficultyDistribution, record.difficulty ?? "UNKNOWN");
    increment(variationDistribution, record.variationType ?? "clean");
    increment(templates, record.templateId ?? "unknown");
    if (record.variationType?.includes("obfuscation")) obfuscationCount += 1;
    if (record.variationType?.includes("typo")) typoCount += 1;
    if (record.variationType?.includes("emoji")) emojiCount += 1;
    totalLength += record.text.length;
  }

  return {
    seed,
    requestedRecords,
    generatedRecords: records.length,
    duplicatesRejected,
    labelDistribution,
    difficultyDistribution,
    variationDistribution,
    obfuscationCount,
    typoCount,
    emojiCount,
    topTemplates: Object.entries(templates)
      .sort((left, right) => right[1] - left[1] || left[0].localeCompare(right[0]))
      .slice(0, 20)
      .map(([templateId, count]) => ({ templateId, count })),
    averageLength: records.length === 0 ? 0 : Number((totalLength / records.length).toFixed(2)),
  };
}
