import type { DatasetRecord } from "../datasets/dataset.types.js";

function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4_294_967_296;
  };
}

export function sampleLowScoreRecords(
  records: DatasetRecord[],
  sampleSize: number,
  seed: number,
): DatasetRecord[] {
  const random = seededRandom(seed);
  const sample: DatasetRecord[] = [];
  let eligibleCount = 0;
  for (const record of records) {
    if ((record.candidateScore ?? 0) >= 20) continue;
    eligibleCount += 1;
    if (sample.length < sampleSize) {
      sample.push(record);
      continue;
    }
    const target = Math.floor(random() * eligibleCount);
    if (target < sampleSize) sample[target] = record;
  }
  return sample;
}
