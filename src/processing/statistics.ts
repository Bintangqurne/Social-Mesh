import type { DatasetRecord } from "../datasets/dataset.types.js";

export interface DatasetStatistics {
  totalRecords: number;
  sources: Record<string, number>;
  candidates: number;
  nonCandidates: number;
  duplicateRemoved: number;
  averageTextLength: number;
  topDetectedSignals: Array<{ signal: string; count: number }>;
}

export function calculateStatistics(
  records: DatasetRecord[],
  duplicateRemoved = 0,
): DatasetStatistics {
  const sources: Record<string, number> = {};
  const signals = new Map<string, number>();
  let candidates = 0;
  let totalTextLength = 0;

  for (const record of records) {
    sources[record.source] = (sources[record.source] ?? 0) + 1;
    if (record.isCandidate) candidates += 1;
    totalTextLength += record.text.length;
    for (const signal of record.matchedSignals ?? []) {
      signals.set(signal, (signals.get(signal) ?? 0) + 1);
    }
  }

  return {
    totalRecords: records.length,
    sources,
    candidates,
    nonCandidates: records.length - candidates,
    duplicateRemoved,
    averageTextLength: records.length === 0 ? 0 : Number((totalTextLength / records.length).toFixed(2)),
    topDetectedSignals: [...signals.entries()]
      .sort((left, right) => right[1] - left[1] || left[0].localeCompare(right[0]))
      .slice(0, 50)
      .map(([signal, count]) => ({ signal, count })),
  };
}
