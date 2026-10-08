#!/usr/bin/env python3
"""Train a classical (non-transformer) classifier on the AI-labelled sample and tag every corpus message.

  python train_silver.py [--threshold 0.5] [--no-apply]

Reads   data/corpus/labels-ai.jsonl + the annotation samples (corpus and corpus-v1) for training text
Writes  data/corpus/labels-silver.jsonl   one row per message: labels, per-label score, label_source "silver"
        data/corpus/silver-report.json    per-label precision / recall on the held-out test split

Silver labels are model guesses learned from AI labels. They are never merged with human labels and carry
no more trust than the AI labels they came from, so use them for exploration and weak supervision only.
"""

import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import sys
import unicodedata
import zlib

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_recall_fscore_support

csv.field_size_limit(2**30)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS = PROJECT_ROOT / "data/corpus"
SAMPLES = sorted(CORPUS.glob("annotation-*.csv")) + sorted(CORPUS.glob("review-*.csv")) + [
    PROJECT_ROOT / "data/corpus-v1/annotation-sample.csv",
]
BENCHMARK = CORPUS / "benchmark-ids.txt"  # when present, metrics are measured on these ids only
LABELS = CORPUS / "labels-ai.jsonl"
CHUNK = 100_000
MIN_PRECISION, MIN_RECALL = 0.65, 0.3  # written only if its guesses are mostly right; missing some is acceptable
MIN_POSITIVES = 12  # labels rarer than this are reported but not predicted (too few examples to learn from)
# A label has to be learnable from text; these two only mean "no label" or "unknown".
SKIP = {"NONE", "UNCERTAIN"}


def normalise(text):
    return unicodedata.normalize("NFKC", text or "").lower()[:600]


def load_training():
    texts = {}
    for path in SAMPLES:
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                texts.setdefault(row["message_id"], (row["text"], row["platform"], row["split"], row.get("source_type", "")))
    latest = {}  # a relabelled row appears more than once; the last record wins
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            latest[item["message_id"]] = item
    rows = []
    for message_id, item in latest.items():
        if "UNCERTAIN" in item["labels"] or message_id not in texts:
            continue
        text, platform, split, source_type = texts[message_id]
        rows.append((normalise(text), platform, split, [label for label in item["labels"] if label not in SKIP], message_id, source_type))
    return rows


def vectorise(fit_texts):
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300_000, sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=400_000, sublinear_tf=True)
    words.fit(fit_texts)
    chars.fit(fit_texts)

    def transform(texts):
        return hstack([words.transform(texts), chars.transform(texts)]).tocsr()

    transform.words, transform.chars = words, chars
    return transform


def cross_validate(rows, labels, train_filter=None, text_of=lambda r: r[0], folds=5):
    """Out-of-fold scores per label. Identical texts share a fold (stable crc32, so every run splits the same way).

    train_filter(row) -> bool restricts which rows a fold may train on; every row is still scored.
    """
    groups = np.array([zlib.crc32(r[0][:80].encode("utf-8")) for r in rows])
    truth = {label: np.array([label in r[3] for r in rows]) for label in labels}
    scores = {label: np.zeros(len(rows)) for label in labels}
    allowed = np.array([True if train_filter is None else bool(train_filter(r)) for r in rows])
    for fold_train, fold_test in GroupKFold(n_splits=folds).split(np.zeros(len(rows)), groups=groups):
        fold_train = fold_train[allowed[fold_train]]
        transform = vectorise([text_of(rows[i]) for i in fold_train])
        x_train, x_test = transform([text_of(rows[i]) for i in fold_train]), transform([text_of(rows[i]) for i in fold_test])
        for label in labels:
            y = truth[label][fold_train]
            if y.sum() < 2:
                continue
            model = LogisticRegression(C=8.0, class_weight="balanced", max_iter=2000).fit(x_train, y)
            scores[label][fold_test] = model.predict_proba(x_test)[:, 1]
    return truth, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-apply", action="store_true")
    args = parser.parse_args()

    rows = load_training()
    counts = Counter(label for r in rows for label in r[3])
    labels = sorted(label for label, n in counts.items() if n >= MIN_POSITIVES)
    print(f"{len(rows)} labelled rows; learnable labels: {labels}")

    # 5-fold cross-validation, grouped by text so identical copies never sit on both sides of a split.
    truth, scores = cross_validate(rows, labels)
    measured = np.ones(len(rows), dtype=bool)
    if BENCHMARK.exists():
        benchmark = set(BENCHMARK.read_text(encoding="utf-8").split())
        measured = np.array([r[4] in benchmark for r in rows])
        print(f"metrics on {int(measured.sum())} benchmark rows (training uses all {len(rows)})")
    report, reliable = {}, []
    for label in labels:
        predicted = scores[label][measured] >= args.threshold
        precision, recall, f1, _ = precision_recall_fscore_support(truth[label][measured], predicted, average="binary", zero_division=0)
        trusted = bool(precision >= MIN_PRECISION and recall >= MIN_RECALL)
        if trusted:
            reliable.append(label)
        report[label] = {"examples": int(truth[label][measured].sum()), "precision": round(float(precision), 3),
                         "recall": round(float(recall), 3), "f1": round(float(f1), 3), "written": trusted}
        print(f"  {label:18s} n={report[label]['examples']:4d} P={precision:.2f} R={recall:.2f} F1={f1:.2f} {'WRITTEN' if trusted else 'skipped (unreliable)'}")
    (CORPUS / "silver-report.json").write_text(json.dumps(
        {"method": "5-fold grouped cross-validation", "threshold": args.threshold, "labelledRows": len(rows),
         "labels": report}, indent=2), encoding="utf-8")
    if args.no_apply:
        return

    models = {}
    # Refit on every labelled row before tagging the corpus: the test split has served its purpose.
    transform = vectorise([r[0] for r in rows])
    x_all = transform([r[0] for r in rows])
    for label in reliable:
        models[label] = LogisticRegression(C=8.0, class_weight="balanced", max_iter=2000).fit(x_all, truth[label])

    totals = Counter()
    out_path = CORPUS / "labels-silver.jsonl"
    with (CORPUS / "messages.jsonl").open(encoding="utf-8") as source, out_path.open("w", encoding="utf-8") as out:
        ids, texts = [], []

        def flush():
            if not ids:
                return
            matrix = transform(texts)
            scores = {label: model.predict_proba(matrix)[:, 1] for label, model in models.items()}
            for i, message_id in enumerate(ids):
                hit = {label: round(float(s[i]), 3) for label, s in scores.items() if s[i] >= args.threshold}
                found = sorted(hit, key=hit.get, reverse=True) or ["NONE"]
                totals.update(found)
                record = {"message_id": message_id, "labels": found, "label_source": "silver"}
                if hit:
                    record["scores"] = hit
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            ids.clear()
            texts.clear()
            print(f"  tagged {sum(totals.values()):,} label slots", file=sys.stderr)

        for line in source:
            message = json.loads(line)
            ids.append(message["id"])
            texts.append(normalise(message["text"]))
            if len(ids) >= CHUNK:
                flush()
        flush()
    print("silver label counts:", dict(totals.most_common()))


if __name__ == "__main__":
    main()
