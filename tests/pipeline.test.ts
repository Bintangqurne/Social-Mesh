import { access, mkdtemp, mkdir, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import { beforeAll, describe, expect, it } from "vitest";

let outputRoot = "";

beforeAll(async () => {
  outputRoot = await mkdtemp(path.join(tmpdir(), "judol-pipeline-"));
  process.env.OUTPUT_DIR = outputRoot;
  await mkdir(path.join(outputRoot, "input/imported"), { recursive: true });
  await mkdir(path.join(outputRoot, "raw/youtube/videos/video01"), { recursive: true });
  await writeFile(path.join(outputRoot, "input/imported/public.csv"), "message,label\nvideo ini bagus,NON_JUDOL\n", "utf8");
  await writeFile(path.join(outputRoot, "input/dataset.config.json"), JSON.stringify({
    datasets: [{ name: "manual-public", file: "public.csv", textColumn: "message", labelColumn: "label" }],
  }), "utf8");
  await writeFile(path.join(outputRoot, "raw/youtube/videos/video01/comments.json"), JSON.stringify([
    { id: "yt-1", text: "slot gacor bonus depo sekarang", normalizedText: "", source: "youtube", videoId: "video01", metadata: { youtubeCommentId: "yt-1", likeCount: 0 } },
    { id: "yt-2", text: " video ini bagus ", normalizedText: "", source: "youtube", videoId: "video01", metadata: { youtubeCommentId: "yt-2", likeCount: 0 } },
  ]), "utf8");
});

describe("complete local pipeline", () => {
  it("produces a deduplicated final CSV and statistics without YouTube collection", async () => {
    const { DatasetService } = await import("../src/datasets/dataset.service.js");
    await new DatasetService().runPipeline();
    await expect(access(path.join(outputRoot, "final/dataset.csv"))).resolves.toBeUndefined();
    const statistics = JSON.parse(await readFile(path.join(outputRoot, "reports/stats.json"), "utf8")) as {
      totalRecords: number;
      candidates: number;
      duplicateRemoved: number;
    };
    expect(statistics).toMatchObject({ totalRecords: 2, candidates: 1, duplicateRemoved: 1 });
  });
});
