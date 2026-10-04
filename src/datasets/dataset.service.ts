import { readdir } from "node:fs/promises";
import path from "node:path";

import { getEnvironment } from "../config/env.js";
import { writeDatasetCsv } from "../exporters/csv.exporter.js";
import { writeCsv } from "../exporters/csv.exporter.js";
import { writeJsonExport } from "../exporters/json.exporter.js";
import { DatasetImporter } from "../importers/dataset.importer.js";
import { detectCandidate } from "../processing/candidate-detector.js";
import { deduplicateRecords } from "../processing/deduplicate.js";
import { mergeDatasets } from "../processing/merge.js";
import { normalizeText } from "../processing/normalize.js";
import { sampleLowScoreRecords } from "../processing/sample.js";
import { calculateStatistics, type DatasetStatistics } from "../processing/statistics.js";
import { readJson, writeJson } from "../utils/file.js";
import { logger } from "../utils/logger.js";
import {
  generateSyntheticDataset,
  type SyntheticGenerationResult,
} from "../synthetic/generator.js";
import { antiJudolTemplates, hardNegativeTemplates } from "../synthetic/hard-negative.js";
import type { SyntheticDifficulty, SyntheticLabel } from "../synthetic/templates.js";
import type { DatasetRecord } from "./dataset.types.js";

export interface SyntheticCommandOptions {
  size?: number;
  seed?: number;
  label?: SyntheticLabel;
  difficulty?: SyntheticDifficulty;
}

export class DatasetService {
  private readonly root = path.resolve(getEnvironment().OUTPUT_DIR);

  async importPublicDatasets(): Promise<DatasetRecord[]> {
    const records = await new DatasetImporter().import(
      path.join(this.root, "input/dataset.config.json"),
      path.join(this.root, "input/imported"),
    );
    await this.writePair("raw/imported/all-imported", records);
    logger.info(`Imported ${records.length} records from configured local datasets.`);
    return records;
  }

  async combineYouTube(): Promise<DatasetRecord[]> {
    const videosRoot = path.join(this.root, "raw/youtube/videos");
    let directories: string[] = [];
    try {
      directories = (await readdir(videosRoot, { withFileTypes: true }))
        .filter((entry) => entry.isDirectory())
        .map((entry) => entry.name)
        .sort();
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }

    const seenIds = new Set<string>();
    const records: DatasetRecord[] = [];
    for (const videoId of directories) {
      const comments = await readJson<DatasetRecord[]>(
        path.join(videosRoot, videoId, "comments.json"),
        [],
      );
      for (const comment of comments) {
        if (seenIds.has(comment.id)) continue;
        seenIds.add(comment.id);
        records.push(comment);
      }
    }

    await this.writePair("raw/youtube/all-comments", records);
    logger.info(`Combined ${records.length} unique YouTube comments.`);
    return records;
  }

  async normalize(): Promise<DatasetRecord[]> {
    const records = await this.loadRawRecords();
    const normalized = records.map((record) => ({
      ...record,
      normalizedText: normalizeText(record.text),
    }));
    await this.writePair("normalized/dataset", normalized);
    logger.info(`Normalized ${normalized.length} records.`);
    return normalized;
  }

  async deduplicate(): Promise<DatasetRecord[]> {
    const input = await readJson<DatasetRecord[]>(path.join(this.root, "normalized/dataset.json"), []);
    const result = deduplicateRecords(input);
    await this.writePair("normalized/deduplicated", result.records);
    await writeJson(path.join(this.root, "reports/deduplication.json"), {
      inputRecords: input.length,
      outputRecords: result.records.length,
      duplicateRemoved: result.duplicateCount,
    });
    logger.info(`Deduplicated ${input.length} records; removed ${result.duplicateCount}.`);
    return result.records;
  }

  async scoreCandidates(): Promise<DatasetRecord[]> {
    const { CANDIDATE_THRESHOLD } = getEnvironment();
    const input = await readJson<DatasetRecord[]>(path.join(this.root, "normalized/deduplicated.json"), []);
    const scored = input.map((record) => {
      const result = detectCandidate(record.normalizedText || record.text, CANDIDATE_THRESHOLD);
      return {
        ...record,
        candidateScore: result.score,
        isCandidate: result.isCandidate,
        matchedSignals: result.matchedSignals,
      };
    });
    const candidates = scored
      .filter((record) => record.isCandidate)
      .sort((left, right) => (right.candidateScore ?? 0) - (left.candidateScore ?? 0));
    await this.writePair("candidates/all-records", scored);
    await writeDatasetCsv(path.join(this.root, "candidates/judol-candidates.csv"), candidates);
    logger.info(`Detected ${candidates.length} candidates from ${scored.length} records.`);
    return scored;
  }

  async generateSynthetic(options: SyntheticCommandOptions = {}): Promise<SyntheticGenerationResult> {
    const environment = getEnvironment();
    const result = generateSyntheticDataset({
      size: options.size ?? environment.SYNTHETIC_DATASET_SIZE,
      seed: options.seed ?? environment.SYNTHETIC_SEED,
      ratios: {
        JUDOL_PROMOTION: environment.SYNTHETIC_PROMOTION_RATIO,
        JUDOL_DISCUSSION: environment.SYNTHETIC_DISCUSSION_RATIO,
        NON_JUDOL: environment.SYNTHETIC_NON_JUDOL_RATIO,
        UNCERTAIN: environment.SYNTHETIC_UNCERTAIN_RATIO,
      },
      obfuscationRate: environment.SYNTHETIC_OBFUSCATION_RATE,
      typoRate: environment.SYNTHETIC_TYPO_RATE,
      emojiRate: environment.SYNTHETIC_EMOJI_RATE,
      minimumTextLength: environment.SYNTHETIC_MIN_TEXT_LENGTH,
      ...(options.label ? { label: options.label } : {}),
      ...(options.difficulty ? { difficulty: options.difficulty } : {}),
    });
    await Promise.all([
      writeJsonExport(path.join(this.root, "synthetic/synthetic-judol.json"), result.records),
      this.writeSyntheticCsv("synthetic/synthetic-judol.csv", result.records),
      writeJson(path.join(this.root, "synthetic/generation-report.json"), result.report),
    ]);
    logger.info(`Generated ${result.records.length} deterministic synthetic records.`);
    return result;
  }

  async generateHardNegatives(options: Pick<SyntheticCommandOptions, "size" | "seed"> = {}): Promise<SyntheticGenerationResult> {
    const environment = getEnvironment();
    const result = generateSyntheticDataset({
      size: options.size ?? environment.HARD_NEGATIVE_SIZE,
      seed: options.seed ?? environment.SYNTHETIC_SEED,
      ratios: {
        JUDOL_PROMOTION: 0,
        JUDOL_DISCUSSION: 1 / 6,
        NON_JUDOL: 5 / 6,
        UNCERTAIN: 0,
      },
      obfuscationRate: 0,
      typoRate: environment.SYNTHETIC_TYPO_RATE,
      emojiRate: 0,
      minimumTextLength: environment.SYNTHETIC_MIN_TEXT_LENGTH,
      templates: {
        JUDOL_DISCUSSION: antiJudolTemplates,
        NON_JUDOL: hardNegativeTemplates,
      },
    });
    await Promise.all([
      this.writeSyntheticCsv("synthetic/hard-negatives.csv", result.records),
      writeJson(path.join(this.root, "synthetic/hard-negatives-report.json"), result.report),
    ]);
    logger.info(`Generated ${result.records.length} targeted synthetic hard negatives.`);
    return result;
  }

  async merge(includeSynthetic = false): Promise<DatasetRecord[]> {
    const scored = await readJson<DatasetRecord[]>(path.join(this.root, "candidates/all-records.json"), []);
    const synthetic = includeSynthetic
      ? await readJson<DatasetRecord[]>(path.join(this.root, "synthetic/synthetic-judol.json"), [])
      : [];
    const records = mergeDatasets(scored, synthetic);
    await this.writePair("merged/dataset", records);
    if (includeSynthetic && records.length > 0) {
      const syntheticRatio = synthetic.length / records.length;
      if (syntheticRatio > getEnvironment().MAX_SYNTHETIC_RATIO) {
        logger.warn(
          `Synthetic records are ${(syntheticRatio * 100).toFixed(1)}% of this merge; configured guidance is ${(getEnvironment().MAX_SYNTHETIC_RATIO * 100).toFixed(1)}%.`,
        );
      }
    }
    logger.info(`Merged ${records.length} source-tagged records.`);
    return records;
  }

  async sampleNegatives(): Promise<DatasetRecord[]> {
    const { NEGATIVE_SAMPLE_SIZE, RANDOM_SEED } = getEnvironment();
    const records = await readJson<DatasetRecord[]>(path.join(this.root, "merged/dataset.json"), []);
    const sample = sampleLowScoreRecords(records, NEGATIVE_SAMPLE_SIZE, RANDOM_SEED);
    await writeDatasetCsv(path.join(this.root, "candidates/non-candidate-sample.csv"), sample);
    logger.info(`Exported ${sample.length} reproducible low-score samples.`);
    return sample;
  }

  async statistics(): Promise<DatasetStatistics> {
    const records = await readJson<DatasetRecord[]>(path.join(this.root, "merged/dataset.json"), []);
    const deduplication = await readJson<{ duplicateRemoved?: number }>(
      path.join(this.root, "reports/deduplication.json"),
      {},
    );
    const statistics = calculateStatistics(records, deduplication.duplicateRemoved ?? 0);
    await writeJson(path.join(this.root, "reports/stats.json"), statistics);

    logger.info("Dataset Statistics");
    logger.info(`Total records: ${statistics.totalRecords.toLocaleString("en-US")}`);
    logger.info(`Candidates: ${statistics.candidates.toLocaleString("en-US")}`);
    logger.info(`Non candidates: ${statistics.nonCandidates.toLocaleString("en-US")}`);
    logger.info(`Duplicate removed: ${statistics.duplicateRemoved.toLocaleString("en-US")}`);
    logger.info(`Average text length: ${statistics.averageTextLength}`);
    return statistics;
  }

  async exportFinal(): Promise<DatasetRecord[]> {
    const records = await readJson<DatasetRecord[]>(path.join(this.root, "merged/dataset.json"), []);
    await this.writePair("final/dataset", records);
    logger.info(`Exported ${records.length} final records.`);
    return records;
  }

  async runPipeline(): Promise<void> {
    await this.importPublicDatasets();
    await this.combineYouTube();
    await this.normalize();
    await this.deduplicate();
    await this.scoreCandidates();
    await this.merge();
    await this.statistics();
    await this.exportFinal();
  }

  private async loadRawRecords(): Promise<DatasetRecord[]> {
    const youtube = await readJson<DatasetRecord[]>(path.join(this.root, "raw/youtube/all-comments.json"), []);
    const imported = await readJson<DatasetRecord[]>(path.join(this.root, "raw/imported/all-imported.json"), []);
    return mergeDatasets(youtube, imported);
  }

  private async writePair(relativeBase: string, records: DatasetRecord[]): Promise<void> {
    await Promise.all([
      writeJsonExport(path.join(this.root, `${relativeBase}.json`), records),
      writeDatasetCsv(path.join(this.root, `${relativeBase}.csv`), records),
    ]);
  }

  private writeSyntheticCsv(relativePath: string, records: DatasetRecord[]): Promise<void> {
    return writeCsv(
      path.join(this.root, relativePath),
      [
        "id",
        "text",
        "normalizedText",
        "label",
        "source",
        "synthetic",
        "templateId",
        "variationType",
        "generationSeed",
        "matchedConcepts",
        "difficulty",
        "metadata",
      ],
      records.map((record) => ({
        id: record.id,
        text: record.text,
        normalizedText: record.normalizedText,
        label: record.label ?? "",
        source: record.source,
        synthetic: record.synthetic ?? false,
        templateId: record.templateId ?? "",
        variationType: record.variationType ?? "",
        generationSeed: record.generationSeed ?? "",
        matchedConcepts: record.matchedConcepts?.join("|") ?? "",
        difficulty: record.difficulty ?? "",
        metadata: JSON.stringify(record.metadata ?? {}),
      })),
    );
  }
}
