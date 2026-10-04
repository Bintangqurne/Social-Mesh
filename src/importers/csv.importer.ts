import { createReadStream } from "node:fs";

import { parse } from "csv-parse";

export async function readCsvRows(filePath: string): Promise<Record<string, unknown>[]> {
  const parser = createReadStream(filePath).pipe(
    parse({
      columns: true,
      bom: true,
      skip_empty_lines: true,
      relax_column_count: true,
      trim: false,
    }),
  );
  const rows: Record<string, unknown>[] = [];
  for await (const row of parser) rows.push(row as Record<string, unknown>);
  return rows;
}
