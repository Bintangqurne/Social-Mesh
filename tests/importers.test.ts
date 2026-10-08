import { mkdtemp, mkdir, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import { describe, expect, it } from "vitest";

import { DatasetImporter } from "../src/importers/dataset.importer.js";

describe("local dataset importer", () => {
  it("imports mapped CSV and JSON while preserving raw labels", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "judol-import-"));
    const imported = path.join(root, "imported");
    await mkdir(imported);
    await writeFile(path.join(imported, "judol-kaggle.csv"), "message,label\nSLOT promo,positive\n", "utf8");
    await writeFile(path.join(imported, "hf.json"), JSON.stringify([{ content: "Diskusi biasa", class: "0" }]), "utf8");
    const configPath = path.join(root, "dataset.config.json");
    await writeFile(configPath, JSON.stringify({
      datasets: [
        { name: "judol-kaggle", file: "judol-kaggle.csv", textColumn: "message", labelColumn: "label" },
        { name: "huggingface-export", file: "hf.json", textColumn: "content", labelColumn: "class" },
      ],
    }), "utf8");

    const records = await new DatasetImporter().import(configPath, imported);
    expect(records).toHaveLength(2);
    expect(records[0]).toMatchObject({ text: "SLOT promo", source: "kaggle", label: "positive" });
    expect(records[0]?.metadata).toEqual({ originalLabel: "positive" });
    expect(records[1]).toMatchObject({ source: "huggingface", sourceDataset: "huggingface-export" });
  });

  it("skips configured files that are not on this machine instead of failing", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "judol-import-"));
    const imported = path.join(root, "imported");
    await mkdir(imported);
    await writeFile(path.join(imported, "here.csv"), "text,label\nhalo,0\n", "utf8");
    const configPath = path.join(root, "dataset.config.json");
    await writeFile(configPath, JSON.stringify({
      datasets: [
        { name: "elsewhere", file: "only-on-linux.csv", textColumn: "text" },
        { name: "here", file: "here.csv", textColumn: "text", labelColumn: "label" },
      ],
    }), "utf8");
    const records = await new DatasetImporter().import(configPath, imported);
    expect(records.map((record) => record.sourceDataset)).toEqual(["here"]);
  });

  it("rejects mappings that escape the imported directory", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "judol-import-"));
    const imported = path.join(root, "imported");
    await mkdir(imported);
    const configPath = path.join(root, "dataset.config.json");
    await writeFile(configPath, JSON.stringify({
      datasets: [{ name: "bad", file: "../outside.csv", textColumn: "text" }],
    }), "utf8");
    await expect(new DatasetImporter().import(configPath, imported)).rejects.toThrow("must stay inside");
  });
});
