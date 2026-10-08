#!/usr/bin/env python3
"""Queue of rows where the cheap model and the existing label disagree, or where the model is unsure.

  python review_queue.py relabel [--count 1000]   labelled rows to look at again with the full text
  python review_queue.py new     [--count 1000]   unlabelled rows the model cannot decide on

relabel  Finds rows whose label was probably set from a clipped view: the stratum keyword sits past the first
         100 characters and the stratum label is missing, or the out-of-fold score contradicts the label.
         Writes data/corpus/review-relabelN.csv. Label it with `label_tool.py --sample ... show --relabeled`
         and `apply --relabel`.
new      Pulls unlabelled rows from corpus.sqlite and keeps those scored 0.35-0.65 on some label,
         balanced across labels and platforms. Writes data/corpus/annotation-uncertainN.csv.

The model's guess goes into the label_notes column, which label_tool.py shows after "M:".
"""

import argparse
import csv
import json
from pathlib import Path
import random
import re
import sqlite3
import sys
import unicodedata

import numpy as np
from sklearn.linear_model import LogisticRegression

from build_corpus import SAMPLE_COLUMNS, cluster_key
import pick_targeted
import train_silver as silver

CORPUS = silver.CORPUS
CLIP = 100  # characters the old display showed
STRATUM_LABEL = {
    "target_toxic": lambda labels: "TOXIC" in labels, "target_tuduhan": lambda labels: "TUDUHAN" in labels,
    "target_sara": lambda labels: "SARA" in labels, "target_kekerasan": lambda labels: "KEKERASAN" in labels,
    "target_scam": lambda labels: "SCAM" in labels, "target_judol": lambda labels: any(l.startswith("JUDOL") for l in labels),
}
POOL = 60_000
BAND = (0.35, 0.65)


def flat(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").lower().split())


def lexicon_patterns():
    found = {}
    for stratum, words in pick_targeted.LEXICONS.items():
        parts = [(r"\b" + re.escape(w.strip()) + r"\b") if " " in w else (r"\b" + re.escape(w.strip())) for w in words]
        found[stratum] = re.compile("|".join(parts))
    return found


def next_path(prefix):
    n = 1
    while (CORPUS / f"{prefix}{n}.csv").exists():
        n += 1
    return CORPUS / f"{prefix}{n}.csv"


def source_rows():
    """message_id -> full sample row, from every sample file."""
    rows = {}
    for path in silver.SAMPLES:
        if path.exists():
            with path.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    rows.setdefault(row["message_id"], row)
    return rows


def latest_labels():
    latest = {}
    for line in silver.LABELS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            latest[item["message_id"]] = item
    return latest


def score_text(item):
    return ", ".join(f"{label} {score:.2f}".replace(".", ",") for label, score in item)


def relabel(args):
    rows = silver.load_training()
    counts = {}
    for r in rows:
        for label in r[3]:
            counts[label] = counts.get(label, 0) + 1
    labels = sorted(label for label, n in counts.items() if n >= silver.MIN_POSITIVES)
    print(f"cross-validating {len(rows)} rows ...", file=sys.stderr)
    truth, scores = silver.cross_validate(rows, labels)
    sources, latest, patterns = source_rows(), latest_labels(), lexicon_patterns()

    candidates = []
    for i, r in enumerate(rows):
        message_id = r[4]
        item, source = latest[message_id], sources.get(message_id)
        if source is None or item.get("view") == "full" or len(flat(source["text"])) <= CLIP:
            continue
        text = flat(source["text"])
        hidden = []
        for stratum in source["strata"].split("|"):
            if stratum in patterns and not STRATUM_LABEL[stratum](item["labels"]):
                match = patterns[stratum].search(text)
                if match and match.start() >= CLIP - 5:
                    hidden.append(f"{match.group(0)}@{match.start()}")
        gaps = {label: float(scores[label][i]) for label in labels
                if (scores[label][i] >= 0.6 and not truth[label][i]) or (scores[label][i] <= 0.15 and truth[label][i])}
        if not hidden and not gaps:
            continue
        magnitude = max((abs(float(scores[label][i]) - float(truth[label][i])) for label in gaps), default=0.0)
        candidates.append((magnitude + (0.5 if hidden else 0.0), i, hidden, gaps))
    candidates.sort(key=lambda c: -c[0])
    chosen = candidates[: args.count]
    print(f"{len(candidates)} candidates, writing {len(chosen)}", file=sys.stderr)

    out = next_path("review-relabel")
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SAMPLE_COLUMNS)
        writer.writeheader()
        for _, i, hidden, gaps in chosen:
            r = rows[i]
            source = dict(sources[r[4]])
            item = latest[r[4]]
            guess = score_text(sorted(((l, float(scores[l][i])) for l in labels if scores[l][i] >= 0.35), key=lambda x: -x[1]))
            note = f"lama: {'|'.join(item['labels'])}/{item.get('confidence', '?')} | model: {guess or 'tidak ada'}"
            if hidden:
                note += f" | kunci tersembunyi: {', '.join(hidden[:3])}"
            source["label_notes"] = note
            writer.writerow({column: source.get(column, "") for column in SAMPLE_COLUMNS})
    print(f"wrote {len(chosen)} rows to {out}")


def fit_models(rows, labels):
    transform = silver.vectorise([r[0] for r in rows])
    x = transform([r[0] for r in rows])
    models = {label: LogisticRegression(C=8.0, class_weight="balanced", max_iter=2000).fit(x, np.array([label in r[3] for r in rows]))
              for label in labels}
    return transform, models


def new(args):
    rows = silver.load_training()
    counts = {}
    for r in rows:
        for label in r[3]:
            counts[label] = counts.get(label, 0) + 1
    labels = sorted(label for label, n in counts.items() if n >= silver.MIN_POSITIVES)
    print("fitting models ...", file=sys.stderr)
    transform, models = fit_models(rows, labels)

    db = sqlite3.connect(CORPUS / "corpus.sqlite")
    seen_ids, seen_keys = pick_targeted.labelled_ids(), set()
    pool = []
    for platform, share in pick_targeted.PLATFORM_SHARE.items():
        found = db.execute(
            """SELECT m.id, m.platform, m.thread_id, m.split, m.source_type, m.created_at, m.account_age_days,
                      m.cluster_size, m.cluster_authors, m.text, p.text AS parent_text
                 FROM messages m LEFT JOIN messages p ON p.id = m.parent_id
                WHERE m.platform = ? AND length(m.text) BETWEEN 15 AND 420
                ORDER BY m.shuffle LIMIT ?""", (platform, int(POOL * share))).fetchall()
        for row in found:
            key = cluster_key(row[9]) or row[9]
            if row[0] in seen_ids or key in seen_keys:
                continue
            seen_keys.add(key)
            pool.append(row)
    print(f"scoring {len(pool)} unlabelled rows ...", file=sys.stderr)
    matrix = transform([silver.normalise(row[9]) for row in pool])
    probs = {label: models[label].predict_proba(matrix)[:, 1] for label in labels}

    lo, hi = BAND
    by_label = {label: [] for label in labels}
    for i in range(len(pool)):
        unsure = [(label, float(probs[label][i])) for label in labels if lo <= probs[label][i] <= hi]
        if unsure:
            label, score = min(unsure, key=lambda x: abs(x[1] - 0.5))
            by_label[label].append((abs(score - 0.5), i))
    rng = random.Random(args.seed)
    for items in by_label.values():
        rng.shuffle(items)
        items.sort(key=lambda x: x[0] // 0.05)  # near 0.5 first, ties shuffled
    chosen, taken = [], set()
    while len(chosen) < args.count and any(by_label.values()):
        for label in labels:
            while by_label[label] and by_label[label][0][1] in taken:
                by_label[label].pop(0)
            if by_label[label] and len(chosen) < args.count:
                _, i = by_label[label].pop(0)
                taken.add(i)
                chosen.append(i)
    rng.shuffle(chosen)

    out = next_path("annotation-uncertain")
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SAMPLE_COLUMNS)
        writer.writeheader()
        for i in chosen:
            row = pool[i]
            guess = score_text(sorted(((l, float(probs[l][i])) for l in labels if probs[l][i] >= 0.2), key=lambda x: -x[1]))
            writer.writerow({
                "message_id": row[0], "platform": row[1], "thread_id": row[2], "split": row[3], "strata": "model_uncertain",
                "source_type": row[4], "created_at": row[5], "account_age_days_at_post": row[6] if row[6] is not None else "",
                "cluster_size": row[7], "cluster_authors": row[8], "text": row[9], "parent_text": row[10] or "",
                "segments": "", "label_notes": f"model ragu: {guess}"})
    print(f"wrote {len(chosen)} rows to {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["relabel", "new"])
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()
    {"relabel": relabel, "new": new}[args.mode](args)


if __name__ == "__main__":
    main()
