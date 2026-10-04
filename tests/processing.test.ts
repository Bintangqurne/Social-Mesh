import { describe, expect, it } from "vitest";

import type { DatasetRecord } from "../src/datasets/dataset.types.js";
import { detectCandidate } from "../src/processing/candidate-detector.js";
import { deduplicateRecords } from "../src/processing/deduplicate.js";
import { normalizeObfuscatedGamblingTerms, normalizeText } from "../src/processing/normalize.js";

describe("normalization", () => {
  it("normalizes case, whitespace, line endings, and zero-width characters", () => {
    expect(normalizeText("  SLOT\u200B  \r\n GACOR  ")).toBe("slot gacor");
  });

  it("only deobfuscates known gambling-term patterns", () => {
    expect(normalizeObfuscatedGamblingTerms("s1ot g4cor modal 10"))
      .toBe("slot gacor modal 10");
    expect(normalizeObfuscatedGamblingTerms("tahun 2024 nilai 10"))
      .toBe("tahun 2024 nilai 10");
  });
});

describe("candidate detector", () => {
  it.each([
    "slot gacor bonus depo sekarang",
    "modal 20k bisa wd 2jt",
  ])("marks multi-signal text as a candidate: %s", (text) => {
    expect(detectCandidate(text, 40).isCandidate).toBe(true);
  });

  it.each([
    "video ini bagus banget",
    "slot RAM laptop saya dua",
    "burung saya gacor banget",
    "pemerintah harus memberantas judi online",
    "jangan main slot, bikin kecanduan",
  ])("does not make low-context or hard-negative text high confidence: %s", (text) => {
    expect(detectCandidate(text, 40).isCandidate).toBe(false);
  });

  it("recognizes conservative gambling obfuscation", () => {
    const result = detectCandidate("s1ot g4cor bonus depo", 40);
    expect(result.isCandidate).toBe(true);
    expect(result.matchedSignals).toContain("obfuscated:slot");
  });

  it("does not treat suspicious numbers alone as a strong signal", () => {
    expect(detectCandidate("angkatan 88", 40).matchedSignals).not.toContain("suspicious-name");
    expect(detectCandidate("promo situs menangbet88.com", 40).matchedSignals).toContain("suspicious-name");
  });
});

describe("deduplication", () => {
  it("deduplicates exact IDs and normalized text in linear passes", () => {
    const texts = ["hello", "hello", "Hello", " hello "];
    const records: DatasetRecord[] = texts.map((text, index) => ({
      id: String(index),
      text,
      normalizedText: normalizeText(text),
      source: "manual",
    }));
    const result = deduplicateRecords(records);
    expect(result.records).toHaveLength(1);
    expect(result.duplicateCount).toBe(3);
  });

  it("keeps a public label when duplicate text is otherwise identical", () => {
    const result = deduplicateRecords([
      { id: "youtube", text: "sama", normalizedText: "sama", source: "youtube" },
      { id: "public", text: "Sama", normalizedText: "sama", source: "kaggle", label: "NON_JUDOL" },
    ]);
    expect(result.records[0]).toMatchObject({ id: "public", label: "NON_JUDOL" });
    expect(result.duplicateCount).toBe(1);
  });
});
