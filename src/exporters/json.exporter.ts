import { createWriteStream } from "node:fs";
import { rename } from "node:fs/promises";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";

import { ensureParent, writeJson } from "../utils/file.js";

export async function writeJsonExport(filePath: string, value: unknown): Promise<void> {
  if (!Array.isArray(value)) {
    await writeJson(filePath, value);
    return;
  }
  const items: unknown[] = value;

  await ensureParent(filePath);
  const temporaryPath = `${filePath}.${process.pid}.tmp`;
  function* chunks(): Generator<string> {
    yield "[\n";
    for (const [index, item] of items.entries()) {
      if (index > 0) yield ",\n";
      yield JSON.stringify(item);
    }
    yield "\n]\n";
  }
  await pipeline(Readable.from(chunks()), createWriteStream(temporaryPath));
  await rename(temporaryPath, filePath);
}
