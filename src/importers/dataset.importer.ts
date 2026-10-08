import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import path from "node:path";

import type { DatasetRecord, DatasetSource } from "../datasets/dataset.types.js";
import { readJson } from "../utils/file.js";
import { logger } from "../utils/logger.js";
import { readCsvRows } from "./csv.importer.js";
import { readJsonRows } from "./json.importer.js";
import { datasetConfigSchema, type DatasetConfig, type DatasetMapping } from "./types.js";

function inferSource(mapping: DatasetMapping): DatasetSource {
  if (mapping.source) return mapping.source;
  const hint = `${mapping.name} ${mapping.file}`.toLowerCase();
  if (hint.includes("kaggle")) return "kaggle";
  if (hint.includes("huggingface") || hint.includes("hugging-face") || hint.includes("hf-")) return "huggingface";
  return "manual";
}

function deterministicId(datasetName: string, rowIndex: number, text: string): string {
  return createHash("sha256")
    .update(`${datasetName}\0${rowIndex}\0${text}`)
    .digest("hex")
    .slice(0, 24);
}

function ensureInsideDirectory(root: string, candidate: string): void {
  if (candidate !== root && !candidate.startsWith(`${root}${path.sep}`)) {
    throw new Error(`Dataset file must stay inside ${root}.`);
  }
}

async function readRows(filePath: string): Promise<Record<string, unknown>[]> {
  const extension = path.extname(filePath).toLowerCase();
  if (extension === ".csv") return readCsvRows(filePath);
  if (extension === ".json") return readJsonRows(filePath);
  throw new Error(`Unsupported dataset format: ${extension || "no extension"}. Use CSV or JSON.`);
}

export class DatasetImporter {
  async import(configPath: string, importedDirectory: string): Promise<DatasetRecord[]> {
    const parsed = datasetConfigSchema.safeParse(await readJson<unknown>(configPath));
    if (!parsed.success) {
      const details = parsed.error.issues.map((issue) => `${issue.path.join(".")}: ${issue.message}`).join("; ");
      throw new Error(`Invalid dataset.config.json: ${details}`);
    }
    return this.importConfiguredDatasets(parsed.data, importedDirectory);
  }

  private async importConfiguredDatasets(
    config: DatasetConfig,
    importedDirectory: string,
  ): Promise<DatasetRecord[]> {
    const root = path.resolve(importedDirectory);
    const records: DatasetRecord[] = [];

    for (const mapping of config.datasets) {
      const filePath = path.resolve(root, mapping.file);
      ensureInsideDirectory(root, filePath);
      if (!existsSync(filePath)) {
        // The same config is shared by machines that hold different downloads.
        logger.warn(`Skipping ${mapping.name}: ${mapping.file} is not in ${root}.`);
        continue;
      }
      const rows = await readRows(filePath);
      const source = inferSource(mapping);

      for (const [rowIndex, row] of rows.entries()) {
        const rawText = row[mapping.textColumn];
        if (rawText === undefined || rawText === null || String(rawText).trim() === "") continue;
        const text = String(rawText);
        const rawLabel = mapping.labelColumn ? row[mapping.labelColumn] : undefined;
        const label = rawLabel === undefined || rawLabel === null || String(rawLabel) === "" ? undefined : String(rawLabel);
        records.push({
          id: deterministicId(mapping.name, rowIndex, text),
          text,
          normalizedText: "",
          source,
          sourceDataset: mapping.name,
          ...(label ? { label } : {}),
          ...(label ? { metadata: { originalLabel: label } } : {}),
        });
      }
    }

    return records;
  }
}
