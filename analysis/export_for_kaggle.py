#!/usr/bin/env python3
"""Prepare the two Kaggle datasets for tagging YouTube messages with the fine-tuned encoder.

  python export_for_kaggle.py [--part-size 250000]

Writes  data/kaggle/youtube-text/part-000.jsonl ...   {"id", "text"} only: no author key, no account data, no
                                                      metadata; @mentions are masked and the text is already
                                                      normalised exactly as the model saw it in training
        data/kaggle/encoder-model[-v2]/               weights.pt, config.json (thresholds), tokenizer files and the
                                                      base model's architecture config (no internet needed on Kaggle)

Upload each folder as its own private Kaggle dataset (see kaggle/README.md).
Run with the GPU venv: node scripts/py.mjs run analysis/.venv-gpu analysis/export_for_kaggle.py
"""

import argparse
import json
from pathlib import Path
import re
import shutil

from transformers import AutoConfig

import train_silver as silver

PROJECT_ROOT = silver.PROJECT_ROOT
MODEL_SOURCE = PROJECT_ROOT / "analysis/models/encoder"
OUT = PROJECT_ROOT / "data/kaggle"
PLATFORMS = {"youtube", "youtube-live"}
MENTION = re.compile(r"@[\w.]+")


def export_text(part_size, name="youtube-text", platforms=None):
    platforms = platforms or PLATFORMS
    folder = OUT / name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    part, count, total, stream = 0, 0, 0, None
    with (silver.CORPUS / "messages.jsonl").open(encoding="utf-8") as source:
        for line in source:
            message = json.loads(line)
            if message["platform"] not in platforms:
                continue
            if stream is None or count >= part_size:
                if stream:
                    stream.close()
                stream = (folder / f"part-{part:03d}.jsonl").open("w", encoding="utf-8")
                part, count = part + 1, 0
            stream.write(json.dumps({"id": message["id"], "text": silver.normalise(MENTION.sub("@user", message["text"] or ""))},
                                    ensure_ascii=False) + "\n")
            count += 1
            total += 1
    if stream:
        stream.close()
    print(f"{total:,} messages in {part} part(s) -> {folder}")


def export_model(source, name):
    folder = OUT / name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for file_name in ("weights.pt", "config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(source / file_name, folder / file_name)  # checkpoint.pt (training state, 1.3 GB) stays behind
    report = json.loads((source / "config.json").read_text(encoding="utf-8"))
    AutoConfig.from_pretrained(report["model"]).save_pretrained(folder / "base")
    print(f"model -> {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-size", type=int, default=250_000)
    parser.add_argument("--model", choices=["encoder", "encoder-v2", "encoder-v3"], default="encoder", help="which fine-tuned model to export")
    parser.add_argument("--platforms", help="export these platforms instead of YouTube, as a dataset named by --name (e.g. x,threads,tiktok)")
    parser.add_argument("--name", default="other-text", help="folder (and Kaggle dataset) name used with --platforms")
    parser.add_argument("--text-only", action="store_true", help="export the text only, not the model")
    parser.add_argument("--model-only", action="store_true", help="the text parts are already uploaded; export the model only")
    arguments = parser.parse_args()
    if not arguments.text_only:
        export_model(MODEL_SOURCE.parent / arguments.model, arguments.model.replace("encoder", "encoder-model", 1))
    if arguments.platforms:
        export_text(arguments.part_size, arguments.name, set(arguments.platforms.split(",")))
    elif not arguments.model_only:
        export_text(arguments.part_size)
