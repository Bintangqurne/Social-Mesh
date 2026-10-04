import { z } from "zod";

import { datasetSources } from "../datasets/dataset.types.js";

export const datasetMappingSchema = z.object({
  name: z.string().trim().min(1),
  file: z.string().trim().min(1),
  textColumn: z.string().trim().min(1),
  labelColumn: z.string().trim().min(1).optional(),
  source: z.enum(datasetSources).optional(),
});

export const datasetConfigSchema = z.object({
  datasets: z.array(datasetMappingSchema),
});

export type DatasetMapping = z.infer<typeof datasetMappingSchema>;
export type DatasetConfig = z.infer<typeof datasetConfigSchema>;
