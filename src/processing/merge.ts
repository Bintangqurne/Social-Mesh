import type { DatasetRecord } from "../datasets/dataset.types.js";

export function mergeDatasets(...datasets: DatasetRecord[][]): DatasetRecord[] {
  return datasets.flat();
}
