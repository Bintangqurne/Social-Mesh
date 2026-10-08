import { createHmac, randomBytes } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

import { getEnvironment } from "../config/env.js";

const KEY_LENGTH = 20;
const BRAND_PATTERN = /slot|gacor|togel|judi|casino|maxwin|jackpot|scatter|(?:bet|win|toto|jp)\d{2,}|\d{2,}(?:bet|win|toto)|(?:garuda|pulau|banteng|berkah|petarung|mantul|weton|gajah|harta|receh|supermoney|probet|lesti|puas|foya|viabola|dewadora)[a-z]{0,6}\d{2,4}|hoki|freebet|pstoto|vikingtoto|agustoto|pulauwin/u;
let cachedSalt: string | undefined;

// Must stay byte-compatible with references/shared/author_key.py so one account
// receives the same key from the TypeScript and Python collectors.
function loadSalt(): string {
  if (cachedSalt) return cachedSalt;
  let value = process.env.AUTHOR_HASH_SALT?.trim() ?? "";
  const saltPath = path.resolve(getEnvironment().OUTPUT_DIR, "private/author-salt.txt");
  if (!value) {
    try {
      value = readFileSync(saltPath, "utf8").trim();
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
  }
  if (!value) {
    value = randomBytes(32).toString("hex");
    mkdirSync(path.dirname(saltPath), { recursive: true });
    writeFileSync(saltPath, `${value}\n`, "utf8");
  }
  cachedSalt = value;
  return value;
}

export function hasBrandPattern(value: string | undefined | null): boolean {
  return BRAND_PATTERN.test((value ?? "").toLowerCase().replace(/[^a-z0-9]/gu, ""));
}

export function authorKey(
  platform: string,
  userId: string | undefined | null,
  salt?: string,
): string | undefined {
  const id = userId?.trim();
  if (!id) return undefined;
  return createHmac("sha256", salt ?? loadSalt())
    .update(`${platform}:${id}`)
    .digest("hex")
    .slice(0, KEY_LENGTH);
}
