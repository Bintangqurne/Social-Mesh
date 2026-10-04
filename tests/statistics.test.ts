import { describe, expect, it } from "vitest";

import type { DatasetRecord } from "../src/datasets/dataset.types.js";
import { sampleLowScoreRecords } from "../src/processing/sample.js";
import { calculateStatistics } from "../src/processing/statistics.js";

const records: DatasetRecord[] = [
  { id: "1", text: "slot promo", normalizedText: "slot promo", source: "youtube", candidateScore: 55, isCandidate: true, matchedSignals: ["slot"] },
  { id: "2", text: "biasa", normalizedText: "biasa", source: "manual", candidateScore: 0, isCandidate: false, matchedSignals: [] },
  { id: "3", text: "gacor", normalizedText: "gacor", source: "youtube", candidateScore: 30, isCandidate: false, matchedSignals: ["gacor"] },
];

describe("statistics and sampling", () => {
  it("counts sources, candidates, duplicates and signals", () => {
    expect(calculateStatistics(records, 4)).toMatchObject({
      totalRecords: 3,
      sources: { youtube: 2, manual: 1 },
      candidates: 1,
      nonCandidates: 2,
      duplicateRemoved: 4,
    });
  });

  it("samples only low-score records reproducibly", () => {
    const expanded = Array.from({ length: 20 }, (_, index): DatasetRecord => ({
      id: String(index),
      text: String(index),
      normalizedText: String(index),
      source: "manual",
      candidateScore: index,
    }));
    const first = sampleLowScoreRecords(expanded, 5, 123).map((record) => record.id);
    const second = sampleLowScoreRecords(expanded, 5, 123).map((record) => record.id);
    expect(first).toEqual(second);
    expect(first).toHaveLength(5);
  });
});
