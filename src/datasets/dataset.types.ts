export const datasetSources = ["youtube", "tiktok", "kaggle", "huggingface", "manual", "synthetic", "unknown"] as const;

export type DatasetSource = (typeof datasetSources)[number];

export interface DatasetRecord {
  id: string;
  text: string;
  normalizedText: string;
  source: DatasetSource;
  sourceDataset?: string;
  videoId?: string;
  publishedAt?: string;
  candidateScore?: number;
  isCandidate?: boolean;
  matchedSignals?: string[];
  label?: string;
  synthetic?: boolean;
  templateId?: string;
  variationType?: string;
  generationSeed?: number;
  difficulty?: "EASY" | "MEDIUM" | "HARD";
  matchedConcepts?: string[];
  metadata?: Record<string, unknown>;
}

export interface CandidateResult {
  score: number;
  isCandidate: boolean;
  matchedSignals: string[];
}
