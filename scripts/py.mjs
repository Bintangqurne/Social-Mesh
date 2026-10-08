// Cross-platform launcher for the Python reference collectors.
//   node scripts/py.mjs setup <venv> <pip install args...>
//   node scripts/py.mjs run <venv> <python args...>
import { spawn, spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";

const PYTHON_VERSION = process.env.PYTHON_VERSION ?? "3.12";
const [command, venv, ...rest] = process.argv.slice(2);

function usage() {
  console.error("Usage: node scripts/py.mjs <setup|run> <venv> [args...]");
  process.exit(2);
}

function venvPython(directory) {
  return process.platform === "win32"
    ? path.join(directory, "Scripts", "python.exe")
    : path.join(directory, "bin", "python");
}

function available(binary, args = ["--version"]) {
  return spawnSync(binary, args, { stdio: "ignore" }).status === 0;
}

function must(binary, args) {
  const result = spawnSync(binary, args, { stdio: "inherit" });
  if (result.status !== 0) process.exit(result.status ?? 1);
}

function setup(directory, pipArgs) {
  const python = venvPython(directory);
  const hasUv = available("uv");
  if (!existsSync(python)) {
    if (hasUv) {
      must("uv", ["venv", "--python", PYTHON_VERSION, directory]);
    } else {
      const system = ["python3", "python"].find((binary) => available(binary));
      if (!system) {
        console.error("Python was not found. Install uv (https://docs.astral.sh/uv/) or Python 3.10+.");
        process.exit(1);
      }
      must(system, ["-m", "venv", directory]);
    }
  }
  if (pipArgs.length === 0) return;
  if (hasUv) must("uv", ["pip", "install", "--python", python, ...pipArgs]);
  else must(python, ["-m", "pip", "install", ...pipArgs]);
}

function run(directory, args) {
  const python = venvPython(directory);
  if (!existsSync(python)) {
    console.error(`Python environment ${directory} does not exist yet; run the matching setup script first.`);
    process.exit(1);
  }
  // Collectors print Indonesian text and emoji; force UTF-8 so Windows consoles do not raise.
  const env = { ...process.env, PYTHONUTF8: "1", PYTHONIOENCODING: "utf-8" };
  const child = spawn(python, args, { stdio: "inherit", env });
  // The child shares the terminal and handles interrupts itself (checkpoint, then exit).
  for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => {});
  child.on("error", (error) => {
    console.error(error.message);
    process.exit(1);
  });
  child.on("exit", (code, signal) => process.exit(code ?? (signal ? 1 : 0)));
}

if (!venv) usage();
if (command === "setup") setup(venv, rest);
else if (command === "run") run(venv, rest);
else usage();
