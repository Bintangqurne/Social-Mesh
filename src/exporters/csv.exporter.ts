import { createWriteStream } from "node:fs";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";

import { stringify } from "csv-stringify";

import type { DatasetRecord } from "../datasets/dataset.types.js";
import { ensureParent } from "../utils/file.js";

export async function writeCsv(
  filePath: string,
  headers: string[],
  rows: Iterable<Record<string, unknown>>,
): Promise<void> {
  await ensureParent(filePath);
  const stringifier = stringify({ header: true, columns: headers });
  await pipeline(Readable.from(rows), stringifier, createWriteStream(filePath));
}

export const DATASET_CSV_HEADERS = [
  "id",
  "text",
  "normalizedText",
  "source",
  "sourceDataset",
  "videoId",
  "publishedAt",
  "label",
  "candidateScore",
  "isCandidate",
  "matchedSignals",
];

export function datasetRecordToCsv(record: DatasetRecord): Record<string, unknown> {
  return {
    ...record,
    sourceDataset: record.sourceDataset ?? "",
    videoId: record.videoId ?? "",
    publishedAt: record.publishedAt ?? "",
    label: record.label ?? "",
    candidateScore: record.candidateScore ?? "",
    isCandidate: record.isCandidate ?? "",
    matchedSignals: record.matchedSignals?.join("|") ?? "",
  };
}

export async function writeDatasetCsv(filePath: string, records: DatasetRecord[]): Promise<void> {
  function* rows(): Generator<Record<string, unknown>> {
    for (const record of records) yield datasetRecordToCsv(record);
  }
  await writeCsv(filePath, DATASET_CSV_HEADERS, rows());
}
