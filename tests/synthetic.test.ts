import { describe, expect, it } from "vitest";

import { generateSyntheticDataset, type SyntheticGeneratorOptions } from "../src/synthetic/generator.js";
import { antiJudolTemplates, hardNegativeTemplates } from "../src/synthetic/hard-negative.js";

const options: SyntheticGeneratorOptions = {
  size: 400,
  seed: 42,
  ratios: {
    JUDOL_PROMOTION: 0.45,
    JUDOL_DISCUSSION: 0.15,
    NON_JUDOL: 0.30,
    UNCERTAIN: 0.10,
  },
  obfuscationRate: 0.25,
  typoRate: 0.10,
  emojiRate: 0.25,
  minimumTextLength: 8,
};

describe("synthetic dataset generator", () => {
  it("is deterministic for a fixed seed and varies for a different seed", () => {
    const first = generateSyntheticDataset(options);
    const second = generateSyntheticDataset(options);
    const changed = generateSyntheticDataset({ ...options, seed: 43 });
    expect(first.records).toEqual(second.records);
    expect(first.records.map((record) => record.text)).not.toEqual(changed.records.map((record) => record.text));
  });

  it("uses exact target labels and rejects duplicate normalized text", () => {
    const result = generateSyntheticDataset({ ...options, size: 1_000 });
    expect(result.report.labelDistribution).toEqual({
      JUDOL_PROMOTION: 450,
      JUDOL_DISCUSSION: 150,
      NON_JUDOL: 300,
      UNCERTAIN: 100,
    });
    expect(new Set(result.records.map((record) => record.normalizedText)).size).toBe(1_000);
    expect(result.report.generatedRecords).toBe(1_000);
    expect(result.report.duplicatesRejected).toBeGreaterThanOrEqual(0);
  });

  it("keeps promotion, discussion, and hard-negative provenance distinct", () => {
    const result = generateSyntheticDataset(options);
    const promotion = result.records.filter((record) => record.label === "JUDOL_PROMOTION");
    const discussion = result.records.filter((record) => record.label === "JUDOL_DISCUSSION");
    const hardware = result.records.find((record) => record.metadata?.context === "computer_hardware");
    const bird = result.records.find((record) => record.metadata?.context === "bird");
    expect(promotion.every((record) => (record.matchedConcepts?.length ?? 0) >= 2)).toBe(true);
    expect(discussion.every((record) => record.matchedConcepts?.includes("anti_judol"))).toBe(true);
    expect(hardware).toMatchObject({ label: "NON_JUDOL", text: expect.stringMatching(/slot/i) });
    expect(bird).toMatchObject({ label: "NON_JUDOL", text: expect.stringMatching(/gacor/i) });
  });

  it("creates controlled obfuscation, typo, and safe fictional destinations", () => {
    const result = generateSyntheticDataset({
      ...options,
      size: 200,
      label: "JUDOL_PROMOTION",
      obfuscationRate: 1,
      typoRate: 1,
      emojiRate: 1,
    });
    expect(result.records.some((record) => record.variationType.includes("obfuscation"))).toBe(true);
    expect(result.records.some((record) => record.variationType.includes("typo"))).toBe(true);
    expect(result.records.some((record) => record.variationType.includes("emoji"))).toBe(true);
    const destinations = result.records.filter((record) => record.text.includes(".example.invalid"));
    expect(destinations.length).toBeGreaterThan(0);
    expect(destinations.every((record) => record.metadata?.fictionalBrand === true)).toBe(true);
    expect(result.records.every((record) => !/\b(?:https?:\/\/|www\.)/iu.test(record.text))).toBe(true);
    expect(result.records.every((record) => !/\b(?:\+62|08)\d{7,}\b/u.test(record.text))).toBe(true);
    expect(result.records.every((record) => !/\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b/iu.test(record.text))).toBe(true);
  });

  it("generates targeted hard negatives with anti-judol discussion labeled separately", () => {
    const result = generateSyntheticDataset({
      ...options,
      size: 120,
      ratios: { JUDOL_PROMOTION: 0, JUDOL_DISCUSSION: 1 / 6, NON_JUDOL: 5 / 6, UNCERTAIN: 0 },
      obfuscationRate: 0,
      emojiRate: 0,
      templates: { JUDOL_DISCUSSION: antiJudolTemplates, NON_JUDOL: hardNegativeTemplates },
    });
    expect(result.records.filter((record) => record.label === "JUDOL_DISCUSSION")).toHaveLength(20);
    expect(result.records.filter((record) => record.label === "NON_JUDOL")).toHaveLength(100);
    expect(result.records.some((record) => record.metadata?.context === "computer_hardware")).toBe(true);
    expect(result.records.some((record) => record.metadata?.context === "bird")).toBe(true);
  });

  it("marks every output as synthetic and reports matching totals", () => {
    const result = generateSyntheticDataset(options);
    expect(result.records.every((record) => record.source === "synthetic" && record.synthetic)).toBe(true);
    expect(result.report.generatedRecords).toBe(result.records.length);
    expect(Object.values(result.report.labelDistribution).reduce((sum, count) => sum + count, 0))
      .toBe(result.records.length);
  });
});
