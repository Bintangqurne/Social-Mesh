#!/usr/bin/env python3
"""Third encoder: the sharper label definitions (labeling-guide.md), learned without contradicting older labels.

  python train_encoder_v3.py train       fine-tune from the second model
  python train_encoder_v3.py evaluate    thresholds + held-out numbers -> analysis/models/encoder-v3/config.json
  python train_encoder_v3.py score-encoder [--platforms x,threads,tiktok]
  python train_encoder_v3.py score-tfidf
  python train_encoder_v3.py compose     final labels -> data/corpus/labels-v3.jsonl (label_source "model-v3")

What changed from v2. KEKERASAN, TUDUHAN and SARA were narrowed and HUKUMAN_MATI was split off; the audit and the
targeted round were re-judged to match, but the 36k-row labelled sample still carries the old, looser meaning.
So each training row says, per label, whether its value is known:
  audit-train and targeted rounds   every label known (new definitions)
  older sample rows                 KEKERASAN / TUDUHAN / SARA unknown: skipped in the loss for those labels
                                    HUKUMAN_MATI known where a rule is certain (see old_death_penalty), else unknown
                                    every other label known, as before
Thresholds and numbers come from the audit rows held out of training, weighted back to the corpus as in v2.
Run with the GPU venv: node scripts/py.mjs run analysis/.venv-gpu analysis/train_encoder_v3.py <command>
"""

import argparse
from collections import Counter
import json
import re
import sys

import numpy as np
from scipy.sparse import vstack
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer

import audit_encoder as audit
import train_encoder as v1
import train_encoder_v2 as v2
import train_silver as silver

CORPUS = silver.CORPUS
V3_DIR = v2.V2_DIR.parent / "encoder-v3"
V3_SCORES = audit.AUDIT / "scores-v3.json"
REPORT = CORPUS / "encoder-v3-report.json"
ENCODER_SCORES = CORPUS / "scores-v3-encoder.jsonl"
TFIDF_SCORES = CORPUS / "scores-v3-tfidf.jsonl"
KAGGLE_SCORES = CORPUS / "scores-v3-youtube"
REDEFINED = ("KEKERASAN", "TUDUHAN", "SARA")  # narrowed: an older label of this name no longer says anything certain
NEW = "HUKUMAN_MATI"
DEATH_PENALTY = re.compile(r"hukum(an)?\s*mati|di\s*hukum\s*mati|hukum\s*gantung")
ROUND_COPIES = 2


def old_death_penalty(text, labels):
    """HUKUMAN_MATI for a row labelled before the label existed: 1, 0, or None when the old label cannot tell."""
    mentions = bool(DEATH_PENALTY.search(text))
    if mentions:
        return 1 if "KEKERASAN" in labels else None  # it was filed under KEKERASAN then; unlabelled mentions stay unknown
    return 0


def training_rows(audit_rows):
    """(text, {label: 0/1}) per row; a label missing from the dict is unknown for that row."""
    rows = []
    for r in silver.load_training():
        if r[2] == "test":
            continue
        known = {l: 1 for l in r[3] if l not in v2.NOT_LEARNED and l not in REDEFINED}
        rows.append((r[0], known, set(REDEFINED), old_death_penalty(r[0], r[3])))
    clean = [(r["text"], r["labels"]) for r in audit_rows if r["part"] == "train"] * v2.AUDIT_COPIES + v2.extra_rounds() * ROUND_COPIES
    return rows, clean


def matrices(old, clean, labels):
    texts = [t for t, *_ in old] + [t for t, _ in clean]
    y = np.zeros((len(texts), len(labels)), dtype=np.float32)
    mask = np.ones_like(y)
    for i, (_, known, unknown, death) in enumerate(old):
        for j, label in enumerate(labels):
            if label == NEW:
                y[i, j], mask[i, j] = (death or 0), (0 if death is None else 1)
            elif label in unknown:
                mask[i, j] = 0
            else:
                y[i, j] = known.get(label, 0)
    for i, (_, row_labels) in enumerate(clean, start=len(old)):
        for j, label in enumerate(labels):
            y[i, j] = label in row_labels
    return texts, y, mask


def label_names(old, clean):
    counts = Counter(l for _, known, *_ in old for l in known) + Counter(l for _, ls in clean for l in ls)
    return sorted(l for l, n in counts.items() if n >= silver.MIN_POSITIVES)


def train(args):
    torch.manual_seed(v1.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    old, clean = training_rows(v2.load_audit())
    labels = label_names(old, clean)
    texts, y, mask = matrices(old, clean, labels)
    print(f"{len(texts)} training rows ({len(clean)} with the new definitions); labels {labels}; device {device}", flush=True)
    print("known rows / positives per label:", {l: (int(mask[:, j].sum()), int((y[:, j] * mask[:, j]).sum())) for j, l in enumerate(labels)}, flush=True)

    previous = json.loads((v2.V2_DIR / "labels.json").read_text(encoding="utf-8"))
    base = json.loads((v2.V2_DIR / "base.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(v2.V2_DIR)
    model = v1.Classifier(base, len(labels)).to(device)
    state = torch.load(v2.V2_DIR / "weights.pt", map_location=device)
    head_w, head_b = state.pop("head.weight"), state.pop("head.bias")
    model.load_state_dict(state, strict=False)
    with torch.no_grad():
        for i, label in enumerate(labels):
            if label in previous:
                model.head.weight[i], model.head.bias[i] = head_w[previous.index(label)], head_b[previous.index(label)]

    known, positives = mask.sum(0).clip(1), (y * mask).sum(0).clip(1)
    pos_weight = torch.tensor(np.sqrt((known - positives) / positives), dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    per_epoch = (len(texts) + v1.BATCH - 1) // v1.BATCH
    steps = args.epochs * per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(1.0, s / (0.06 * steps)) * max(0.0, (steps - s) / steps))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    V3_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint, done = V3_DIR / "checkpoint.pt", 0
    if checkpoint.exists() and not args.fresh:
        saved = torch.load(checkpoint, map_location=device)
        if saved["labels"] == labels and saved["steps"] == steps:
            model.load_state_dict(saved["weights"])
            optimiser.load_state_dict(saved["optimiser"])
            scheduler.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            done = saved["done"]
            print(f"resumed from checkpoint at step {done}/{steps}", flush=True)
    for epoch in range(done // per_epoch, args.epochs):
        model.train()
        order = np.random.RandomState(v1.SEED + epoch).permutation(len(texts))
        for start in range(max(0, done - epoch * per_epoch) * v1.BATCH, len(order), v1.BATCH):
            index = order[start:start + v1.BATCH]
            batch = v1.encode(tokenizer, [texts[i] for i in index], device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch)
            weight = torch.tensor(mask[index], device=device)
            loss = (loss_fn(logits.float(), torch.tensor(y[index], device=device)) * weight).sum() / weight.sum().clamp(min=1)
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
            if done % v1.CHECKPOINT_EVERY == 0:
                temporary = checkpoint.with_suffix(".tmp")
                torch.save({"labels": labels, "steps": steps, "done": done, "weights": model.state_dict(),
                            "optimiser": optimiser.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()}, temporary)
                temporary.replace(checkpoint)
    torch.save(model.state_dict(), V3_DIR / "weights.pt")
    tokenizer.save_pretrained(V3_DIR)
    (V3_DIR / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (V3_DIR / "base.json").write_text(json.dumps(base), encoding="utf-8")
    (V3_DIR / "config.json").unlink(missing_ok=True)
    V3_SCORES.unlink(missing_ok=True)
    print("training finished", flush=True)


def tfidf_models(old, clean, labels):
    """One TF-IDF model per label, each fitted only on the rows where that label is known."""
    texts, y, mask = matrices(old, clean, labels)
    transform = silver.vectorise(texts)
    x = transform(texts)
    models = []
    for j in range(len(labels)):
        rows = np.where(mask[:, j] > 0)[0]
        models.append(LogisticRegression(C=8.0, class_weight="balanced", max_iter=2000).fit(x[rows], y[rows, j] > 0))
    return transform, models


def tfidf_score(transform, models, texts):
    x = transform(texts)
    return np.stack([m.predict_proba(x)[:, 1] for m in models], axis=1)


def evaluate(_args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = v2.load_audit()
    old, clean = training_rows(rows)
    labels = label_names(old, clean)
    names3, scores3 = v2.cached_scores(V3_SCORES, V3_DIR, rows, device)
    names2, scores2 = v2.cached_scores(v2.V2_SCORES, v2.V2_DIR, rows, device)
    transform, models = tfidf_models(old, clean, labels)
    tfidf = tfidf_score(transform, models, [r["text"] for r in rows])
    mixed = (scores3[:, [names3.index(l) for l in labels]] + tfidf) / 2
    previous = json.loads((v2.V2_DIR / "config.json").read_text(encoding="utf-8"))["rules"]

    weight = v2.corpus_weights(rows)
    held = np.array([r["part"] != "train" for r in rows])
    groups = np.array([f"{r['platform']}/{r['stratum']}" for r in rows])
    platform = np.array([r["platform"] for r in rows])
    rules = {}
    print(f"rule = encoder v3 + TF-IDF, precision floor {v2.SHIP_PRECISION}, on {int(held.sum())} held-out rows "
          "(10th-90th percentile bootstrap interval in brackets):")
    for label in labels:
        truth = np.array([label in r["labels"] for r in rows])
        score = mixed[:, labels.index(label)]
        threshold = v2.THRESHOLD_OVERRIDE.get(label) or v2.calibrate(truth[held], score[held], weight[held], v2.SHIP_PRECISION)
        encoder_only = v2.calibrate(truth[held], scores3[:, names3.index(label)][held], weight[held], v2.SHIP_PRECISION)
        before = previous.get(label, {})
        real = int((truth & held).sum())
        if threshold is None:
            rules[label] = {"variant": None, "realHeldRows": real}
            print(f"  {label:18s} n={real:3d} not written (no threshold holds {v2.SHIP_PRECISION}; encoder alone: {encoder_only})")
            continue
        predicted = score >= threshold
        result = v2.weighted(truth[held], predicted[held], weight[held])
        low_high = v2.interval(truth[held], predicted[held], weight[held], groups[held])
        by_platform = {name: v2.weighted(truth[held & (platform == name)], predicted[held & (platform == name)], weight[held & (platform == name)])
                       for name in audit.PLATFORMS}
        rules[label] = {"variant": "v3+tfidf", "threshold": threshold, "held": result, "interval": low_high, "byPlatform": by_platform,
                        "realHeldRows": real}
        was = f"v2: t={before['threshold']} P={before['held']['precision']} R={before['held']['recall']}" if before.get("variant") else "v2: not written"
        print(f"  {label:18s} n={real:3d} t={threshold:.2f} P={result['precision']:.2f} {low_high['precision']} R={result['recall']:.2f} {low_high['recall']} "
              f"({result['correctRows']}/{result['predictedRows']}) | {was}")
        print("  " + " " * 23 + "  ".join(f"{name}: P={v['precision']} ({v['correctRows']}/{v['predictedRows']})" for name, v in by_platform.items()))
    config = {"model": json.loads((V3_DIR / "base.json").read_text(encoding="utf-8")), "labelNames": names3, "rules": rules,
              "templatMinCopies": v2.TEMPLAT_MIN_COPIES, "definitions": "labeling-guide.md (KEKERASAN/TUDUHAN/SARA narrowed, HUKUMAN_MATI split off)"}
    (V3_DIR / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    REPORT.write_text(json.dumps({"rules": rules}, indent=2), encoding="utf-8")


def use_v3_paths():
    """compose and the encoder scorer live in v2; point them at this model's files."""
    v2.V2_DIR, v2.ENCODER_SCORES, v2.TFIDF_SCORES, v2.KAGGLE_SCORES = V3_DIR, ENCODER_SCORES, TFIDF_SCORES, KAGGLE_SCORES
    v2.LABELS_OUT, v2.SCORE_LABELS, v2.LABEL_SOURCE = CORPUS / "labels-v3.jsonl", CORPUS / "scores-v3-labels.json", "model-v3"


def score_tfidf(_args):
    old, clean = training_rows(v2.load_audit())
    labels = label_names(old, clean)
    transform, models = tfidf_models(old, clean, labels)
    (CORPUS / "scores-v3-labels.json").write_text(json.dumps(labels), encoding="utf-8")
    v2.write_scores(TFIDF_SCORES, None, silver.CHUNK, lambda texts: tfidf_score(transform, models, texts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "evaluate", "score-encoder", "score-tfidf", "compose"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--platforms", default="x,threads,tiktok")
    arguments = parser.parse_args()
    if arguments.command == "train":
        train(arguments)
    elif arguments.command == "evaluate":
        evaluate(arguments)
    elif arguments.command == "score-tfidf":
        score_tfidf(arguments)
    else:
        use_v3_paths()
        {"score-encoder": v2.score_encoder, "compose": v2.compose}[arguments.command](arguments)
