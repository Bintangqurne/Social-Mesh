#!/usr/bin/env python3
"""Fine-tune an Indonesian BERT on the AI-labelled sample, compare it with the TF-IDF model, tag the corpus.

  python train_encoder.py train [--epochs 3] [--model indolem/indobertweet-base-uncased]
  python train_encoder.py tag   [--limit N] [--platforms x,threads,tiktok]

train  fits on split "train", picks per-label thresholds on "validation", reports on "test" (per label and per
       platform group) next to TF-IDF on the same split -> data/corpus/encoder-report.json, analysis/models/encoder
tag    scores every message in messages.jsonl -> data/corpus/labels-encoder.jsonl (label_source "encoder")

Encoder labels are model guesses learned from AI labels: never merged with human labels, like the silver ones.
Run with the GPU venv: node scripts/py.mjs run analysis/.venv-gpu analysis/train_encoder.py train
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoModel, AutoTokenizer

import train_silver as silver

CORPUS = silver.CORPUS
MODEL_DIR = Path(__file__).resolve().parent / "models" / "encoder"
MAX_LEN, BATCH, SEED = 128, 16, 7
CHECKPOINT_EVERY = 300
MIN_PRECISION, MIN_RECALL = silver.MIN_PRECISION, silver.MIN_RECALL
GROUPS = {"youtube": {"youtube"}, "x-threads": {"x", "threads"}, "live": {"tiktok", "youtube-live", "tiktok-live"}}


def group_of(platform):
    return next((name for name, members in GROUPS.items() if platform in members), "other")


class Classifier(torch.nn.Module):
    def __init__(self, name, n_labels):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, n_labels)

    def forward(self, **batch):
        hidden = self.encoder(**batch).last_hidden_state[:, 0]
        return self.head(torch.nn.functional.dropout(hidden, 0.1, self.training))


def encode(tokenizer, texts, device):
    batch = tokenizer(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def predict(model, tokenizer, texts, device, batch_size=64):
    model.eval()
    order = np.argsort([len(t) for t in texts])  # similar lengths together: far less padding
    out = np.zeros((len(texts), model.head.out_features), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        index = order[start:start + batch_size]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**encode(tokenizer, [texts[i] for i in index], device))
        out[index] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


def best_threshold(truth, score):
    """Lowest-cost threshold that reaches the precision floor, else the F1-best one."""
    best, best_f1, floor = 0.5, -1.0, None
    for t in np.arange(0.1, 0.95, 0.05):
        p, r, f, _ = precision_recall_fscore_support(truth, score >= t, average="binary", zero_division=0)
        if p >= MIN_PRECISION and r >= MIN_RECALL and floor is None:
            floor = float(t)
        if f > best_f1:
            best, best_f1 = float(t), f
    return floor if floor is not None else best


def metrics(truth, predicted):
    p, r, f, _ = precision_recall_fscore_support(truth, predicted, average="binary", zero_division=0)
    return {"examples": int(truth.sum()), "precision": round(float(p), 3), "recall": round(float(r), 3), "f1": round(float(f), 3)}


def train(args):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = silver.load_training()
    counts = Counter(label for r in rows for label in r[3])
    labels = sorted(label for label, n in counts.items() if n >= silver.MIN_POSITIVES)
    part = {name: [r for r in rows if r[2] == name] for name in ("train", "validation", "test")}
    print(f"{len(rows)} rows; labels {labels}; device {device}; " + ", ".join(f"{k} {len(v)}" for k, v in part.items()))
    y = {k: np.array([[l in r[3] for l in labels] for r in v], dtype=np.float32) for k, v in part.items()}
    texts = {k: [r[0] for r in v] for k, v in part.items()}

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = Classifier(args.model, len(labels)).to(device)
    positives = y["train"].sum(0).clip(1)
    pos_weight = torch.tensor(np.sqrt((len(y["train"]) - positives) / positives), dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    steps = args.epochs * ((len(texts["train"]) + BATCH - 1) // BATCH)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(1.0, s / (0.06 * steps)) * max(0.0, (steps - s) / steps))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    # Resumable: state is saved every CHECKPOINT_EVERY steps; each epoch's shuffle depends only on SEED + epoch,
    # so a restart skips exactly the batches already trained on.
    checkpoint = MODEL_DIR / "checkpoint.pt"
    done = 0
    if checkpoint.exists() and not args.fresh:
        state = torch.load(checkpoint, map_location=device)
        if state["model"] == args.model and state["labels"] == labels and state["epochs"] == args.epochs:
            model.load_state_dict(state["weights"])
            optimiser.load_state_dict(state["optimiser"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            done = state["done"]
            print(f"resumed from checkpoint at step {done}/{steps}", flush=True)
        else:
            print("checkpoint does not match this run (model, labels or epochs changed); starting fresh", flush=True)
    batches_per_epoch = (len(texts["train"]) + BATCH - 1) // BATCH
    for epoch in range(done // batches_per_epoch, args.epochs):
        model.train()
        order = np.random.RandomState(SEED + epoch).permutation(len(texts["train"]))
        for start in range(((done - epoch * batches_per_epoch) if done > epoch * batches_per_epoch else 0) * BATCH, len(order), BATCH):
            index = order[start:start + BATCH]
            batch = encode(tokenizer, [texts["train"][i] for i in index], device)
            target = torch.tensor(y["train"][index], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch)
            loss = loss_fn(logits.float(), target)
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            done += 1
            if done % 200 == 0:
                print(f"epoch {epoch + 1}/{args.epochs} step {done}/{steps} loss {loss.item():.4f}", flush=True)
            if done % CHECKPOINT_EVERY == 0:
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                temporary = checkpoint.with_suffix(".tmp")
                torch.save({"model": args.model, "labels": labels, "epochs": args.epochs, "done": done,
                            "weights": model.state_dict(), "optimiser": optimiser.state_dict(),
                            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()}, temporary)
                temporary.replace(checkpoint)  # atomic: a crash mid-save never corrupts the last good checkpoint

    valid_scores = predict(model, tokenizer, texts["validation"], device)
    thresholds = {l: best_threshold(y["validation"][:, i] > 0, valid_scores[:, i]) for i, l in enumerate(labels)}
    test_scores = predict(model, tokenizer, texts["test"], device)

    # TF-IDF baseline on exactly the same split.
    transform = silver.vectorise(texts["train"])
    x_train, x_test = transform(texts["train"]), transform(texts["test"])
    groups = np.array([group_of(r[1]) for r in part["test"]])
    report = {"model": args.model, "epochs": args.epochs, "thresholds": thresholds, "labels": {}}
    for i, label in enumerate(labels):
        truth = y["test"][:, i] > 0
        base = LogisticRegression(C=8.0, class_weight="balanced", max_iter=2000).fit(x_train, y["train"][:, i] > 0)
        base_pred = base.predict_proba(x_test)[:, 1] >= 0.5
        enc_pred = test_scores[:, i] >= thresholds[label]
        entry = {"encoder": metrics(truth, enc_pred), "tfidf": metrics(truth, base_pred), "byGroup": {}}
        entry["written"] = entry["encoder"]["precision"] >= MIN_PRECISION and entry["encoder"]["recall"] >= MIN_RECALL
        for name in GROUPS:
            mask = groups == name
            if truth[mask].sum() >= 5:
                entry["byGroup"][name] = {"encoder": metrics(truth[mask], enc_pred[mask]), "tfidf": metrics(truth[mask], base_pred[mask])}
        report["labels"][label] = entry
        e, b = entry["encoder"], entry["tfidf"]
        print(f"  {label:16s} n={e['examples']:4d}  encoder P={e['precision']:.2f} R={e['recall']:.2f} F1={e['f1']:.2f}"
              f"  | tfidf P={b['precision']:.2f} R={b['recall']:.2f} F1={b['f1']:.2f}  {'WRITE' if entry['written'] else 'skip'}")
    report["labelNames"] = labels
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / "weights.pt")
    tokenizer.save_pretrained(MODEL_DIR)
    (MODEL_DIR / "config.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (CORPUS / "encoder-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def tag(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    labels = report["labelNames"]
    use = [i for i, l in enumerate(labels) if report["labels"][l]["written"]]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = Classifier(report["model"], len(labels)).to(device)
    model.load_state_dict(torch.load(MODEL_DIR / "weights.pt", map_location=device))
    wanted = set(args.platforms.split(",")) if args.platforms else None
    totals, seen = Counter(), 0
    with (CORPUS / "messages.jsonl").open(encoding="utf-8") as source, \
            (CORPUS / "labels-encoder.jsonl").open("w", encoding="utf-8") as out:
        ids, texts = [], []

        def flush():
            nonlocal seen
            if not ids:
                return
            scores = predict(model, tokenizer, texts, device, batch_size=128)
            for n, message_id in enumerate(ids):
                hit = {labels[i]: round(float(scores[n, i]), 3) for i in use if scores[n, i] >= report["thresholds"][labels[i]]}
                found = sorted(hit, key=hit.get, reverse=True) or ["NONE"]
                totals.update(found)
                record = {"message_id": message_id, "labels": found, "label_source": "encoder"}
                if hit:
                    record["scores"] = hit
                # Scores of labels that did not qualify (below their threshold, or not trusted yet), so a threshold
                # or the trusted set can change later without scoring the corpus again.
                rest = {labels[i]: round(float(scores[n, i]), 2) for i in range(len(labels))
                        if labels[i] not in hit and scores[n, i] >= 0.2}
                if rest:
                    record["other_scores"] = rest
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            seen += len(ids)
            ids.clear()
            texts.clear()
            if seen % 20_000 < 2_000:
                print(f"  tagged {seen:,}", file=sys.stderr, flush=True)

        for line in source:
            message = json.loads(line)
            if wanted and message["platform"] not in wanted:
                continue
            ids.append(message["id"])
            texts.append(silver.normalise(message["text"]))
            if len(ids) >= 2_000:
                flush()
            if args.limit and seen >= args.limit:
                break
        flush()
    print("encoder label counts:", dict(totals.most_common()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "tag"])
    parser.add_argument("--model", default="indolem/indobertweet-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--platforms", help="tag: comma-separated platforms to tag, e.g. x,threads,tiktok (default: all)")
    parser.add_argument("--fresh", action="store_true", help="ignore any checkpoint and train from scratch")
    arguments = parser.parse_args()
    train(arguments) if arguments.command == "train" else tag(arguments)
