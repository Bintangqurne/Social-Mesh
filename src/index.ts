#!/usr/bin/env node

import { runCli } from "./cli/runner.js";
import { logger } from "./utils/logger.js";

runCli(process.argv.slice(2)).catch((error: unknown) => {
  logger.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
});
