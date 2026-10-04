import type { DatasetRecord } from "../datasets/dataset.types.js";

export interface DeduplicationResult {
  records: DatasetRecord[];
  duplicateCount: number;
}

export function deduplicateRecords(records: DatasetRecord[]): DeduplicationResult {
  const ids = new Set<string>();
  const normalizedTexts = new Map<string, number>();
  const unique: DatasetRecord[] = [];
  let duplicateCount = 0;

  for (const record of records) {
    const normalizedText = record.normalizedText;
    if (ids.has(record.id)) {
      duplicateCount += 1;
      continue;
    }
    const existingIndex = normalizedText.length > 0 ? normalizedTexts.get(normalizedText) : undefined;
    if (existingIndex !== undefined) {
      const existing = unique[existingIndex];
      if (record.label && existing && !existing.label) unique[existingIndex] = record;
      ids.add(record.id);
      duplicateCount += 1;
      continue;
    }
    ids.add(record.id);
    if (normalizedText.length > 0) normalizedTexts.set(normalizedText, unique.length);
    unique.push(record);
  }

  return { records: unique, duplicateCount };
}
