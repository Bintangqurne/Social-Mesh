#!/usr/bin/env python3
"""Tag YouTube messages with the fine-tuned encoder on Kaggle (one process per GPU, resumable).

  python tag_youtube.py --smoke-test        score the first 20,000 messages of part 0 and print messages/second
  python tag_youtube.py                     tag every part; parts already in /kaggle/working/out are skipped

Inputs (add both datasets to the notebook, found automatically under /kaggle/input):
  encoder-model/   weights.pt, config.json, tokenizer files, base/ (architecture config)
  youtube-text/    part-000.jsonl ...   {"id", "text"}  text already normalised

Output: /kaggle/working/out/part-NNN.jsonl and labels-encoder-youtube.zip. With the first model the records match
analysis/train_encoder.py tag:  {"message_id", "labels", "label_source": "encoder", "scores", "other_scores"};
with the second model (encoder-model-v2) they are raw scores {"id", "s": [score per label]} for
analysis/train_encoder_v2.py compose.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))  # the overrides only exist for a dry run on a laptop
WORK = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
OUT = WORK / "out"
MAX_LEN, CHUNK, BATCH = 128, 4_000, 256
OTHER_FLOOR = 0.2  # scores of labels that did not qualify are kept from this value up


def find_dir(marker):
    hits = sorted(INPUT.rglob(marker))
    if not hits:
        sys.exit(f"{marker} not found under {INPUT}: add the matching dataset to this notebook (Add Input).")
    return hits[0].parent


def load_model(model_dir, device):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    class Classifier(torch.nn.Module):
        def __init__(self, config, n_labels):
            super().__init__()
            self.encoder = AutoModel.from_config(config)
            self.head = torch.nn.Linear(config.hidden_size, n_labels)

        def forward(self, **batch):
            return self.head(self.encoder(**batch).last_hidden_state[:, 0])

    report = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model = Classifier(AutoConfig.from_pretrained(model_dir / "base"), len(report["labelNames"]))
    model.load_state_dict(torch.load(model_dir / "weights.pt", map_location="cpu"))
    model = model.to(device).half().eval()
    return model, AutoTokenizer.from_pretrained(model_dir), report


def score(model, tokenizer, texts, device):
    import numpy as np
    import torch

    order = np.argsort([len(t) for t in texts])  # similar lengths together: far less padding
    out = np.zeros((len(texts), model.head.out_features), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(texts), BATCH):
            index = order[start:start + BATCH]
            batch = tokenizer([texts[i] for i in index], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
            logits = model(**{k: v.to(device) for k, v in batch.items()})
            out[index] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


def records(ids, scores, report):
    if "thresholds" not in report:
        # Second model: its labels are decided later, together with the TF-IDF scores (train_encoder_v2.py compose),
        # so every label's score is kept, in labelNames order.
        for n, message_id in enumerate(ids):
            yield {"id": message_id, "s": [round(float(s), 3) for s in scores[n]]}
        return
    labels, thresholds = report["labelNames"], report["thresholds"]
    use = [i for i, name in enumerate(labels) if report["labels"][name]["written"]]
    for n, message_id in enumerate(ids):
        hit = {labels[i]: round(float(scores[n, i]), 3) for i in use if scores[n, i] >= thresholds[labels[i]]}
        found = sorted(hit, key=hit.get, reverse=True) or ["NONE"]
        record = {"message_id": message_id, "labels": found, "label_source": "encoder"}
        if hit:
            record["scores"] = hit
        rest = {labels[i]: round(float(scores[n, i]), 2) for i in range(len(labels)) if labels[i] not in hit and scores[n, i] >= OTHER_FLOOR}
        if rest:
            record["other_scores"] = rest
        yield record


def tag_part(path, model, tokenizer, report, device, limit=0):
    destination = OUT / f"{path.parent.name}-{path.name}"
    if destination.exists() and not limit:
        print(f"{path.name}: already done, skipped", flush=True)
        return 0
    temporary = destination.with_suffix(".tmp")
    done, totals, started = 0, Counter(), time.time()
    with path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as out:
        ids, texts = [], []

        def flush():
            nonlocal done
            if not ids:
                return
            for record in records(ids, score(model, tokenizer, texts, device), report):
                totals.update(record.get("labels", ()))
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            done += len(ids)
            ids.clear()
            texts.clear()
            if done % 40_000 < CHUNK:
                print(f"{path.name}: {done:,} done, {done / (time.time() - started):.0f} msg/s", flush=True)

        for line in source:
            row = json.loads(line)
            ids.append(row["id"])
            texts.append(row["text"])
            if len(ids) >= CHUNK:
                flush()
            if limit and done >= limit:
                break
        flush()
    if limit:
        temporary.unlink()
        print(f"smoke test: {done:,} messages in {time.time() - started:.0f}s = {done / (time.time() - started):.0f} msg/s; {dict(totals.most_common())}")
    else:
        temporary.replace(destination)  # a part only appears once complete, so a restart never trusts a half file
        print(f"{path.name}: finished {done:,}  {dict(totals.most_common())}", flush=True)
    return done


def text_parts():
    """Every text dataset added to the notebook; an output part is named <dataset>-part-NNN so two datasets never clash."""
    return sorted(path for path in INPUT.rglob("part-*.jsonl") if path.is_file())


def worker(args):
    import torch

    device = torch.device("cuda")
    model, tokenizer, report = load_model(find_dir("weights.pt"), device)
    parts = text_parts()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.smoke_test:
        tag_part(parts[0], model, tokenizer, report, device, limit=20_000)
        return
    for index, path in enumerate(parts):
        if index % args.workers == args.worker:
            tag_part(path, model, tokenizer, report, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--worker", type=int, help="internal: index of this GPU worker")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.worker is not None:
        return worker(args)

    import torch

    gpus = max(1, torch.cuda.device_count())
    print(f"{gpus} GPU(s) found")
    flags = ["--smoke-test"] if args.smoke_test else []
    children = [subprocess.Popen([sys.executable, __file__, "--worker", str(i), "--workers", str(gpus), *flags],
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i in range(gpus)]
    codes = [child.wait() for child in children]
    if any(codes):
        sys.exit(f"a worker failed (exit codes {codes}); run again to continue, finished parts are kept")
    if not args.smoke_test:
        finished = sorted(OUT.glob("*part-*.jsonl"))
        with zipfile.ZipFile(WORK / "labels-encoder-youtube.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in finished:
                archive.write(path, path.name)
        print(f"{len(finished)} part(s) zipped -> {WORK / 'labels-encoder-youtube.zip'}")


if __name__ == "__main__":
    main()
