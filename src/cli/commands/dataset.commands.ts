import { DatasetService, type SyntheticCommandOptions } from "../../datasets/dataset.service.js";

export class DatasetCommands {
  constructor(private readonly datasets = new DatasetService()) {}

  import(): Promise<unknown> {
    return this.datasets.importPublicDatasets();
  }

  combineYouTube(): Promise<unknown> {
    return this.datasets.combineYouTube();
  }

  normalize(): Promise<unknown> {
    return this.datasets.normalize();
  }

  deduplicate(): Promise<unknown> {
    return this.datasets.deduplicate();
  }

  candidates(): Promise<unknown> {
    return this.datasets.scoreCandidates();
  }

  merge(includeSynthetic = false): Promise<unknown> {
    return this.datasets.merge(includeSynthetic);
  }

  sampleNegatives(): Promise<unknown> {
    return this.datasets.sampleNegatives();
  }

  statistics(): Promise<unknown> {
    return this.datasets.statistics();
  }

  export(): Promise<unknown> {
    return this.datasets.exportFinal();
  }

  generateSynthetic(options: SyntheticCommandOptions): Promise<unknown> {
    return this.datasets.generateSynthetic(options);
  }

  generateHardNegatives(options: Pick<SyntheticCommandOptions, "size" | "seed">): Promise<unknown> {
    return this.datasets.generateHardNegatives(options);
  }

  pipeline(): Promise<void> {
    return this.datasets.runPipeline();
  }
}
