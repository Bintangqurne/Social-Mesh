import { readFile } from "node:fs/promises";

function isRow(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export async function readJsonRows(filePath: string): Promise<Record<string, unknown>[]> {
  const value: unknown = JSON.parse(await readFile(filePath, "utf8"));
  if (Array.isArray(value) && value.every(isRow)) return value;
  if (isRow(value)) {
    for (const key of ["data", "records", "items"]) {
      const nested = value[key];
      if (Array.isArray(nested) && nested.every(isRow)) return nested;
    }
  }
  throw new Error(`JSON dataset ${filePath} must be an array, or contain a data/records/items array.`);
}
