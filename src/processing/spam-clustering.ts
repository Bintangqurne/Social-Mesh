import { normalizeObfuscatedGamblingTerms, normalizeText } from "./normalize.js";

export interface SpamCluster {
  normalizedText: string;
  count: number;
}

export interface SpamClusteringResult {
  repeatedSpamMessages: number;
  repeatedSpamClusters: number;
  clusters: SpamCluster[];
}

export function normalizeForSpamClustering(text: string): string {
  return normalizeObfuscatedGamblingTerms(normalizeText(text))
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .replace(/\s+/gu, " ")
    .trim();
}

export function clusterExactNormalizedSpam(texts: string[]): SpamClusteringResult {
  const frequency = new Map<string, number>();
  for (const text of texts) {
    const normalized = normalizeForSpamClustering(text);
    if (!normalized) continue;
    frequency.set(normalized, (frequency.get(normalized) ?? 0) + 1);
  }
  const clusters = [...frequency.entries()]
    .filter(([, count]) => count > 1)
    .sort((left, right) => right[1] - left[1] || left[0].localeCompare(right[0]))
    .map(([normalizedText, count]) => ({ normalizedText, count }));
  return {
    repeatedSpamMessages: clusters.reduce((total, cluster) => total + cluster.count, 0),
    repeatedSpamClusters: clusters.length,
    clusters,
  };
}
