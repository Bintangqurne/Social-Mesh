#!/usr/bin/env python3
"""Judol detector for YouTube live chat: TF-IDF + logistic regression, grouped cross-validation, one saved model.

  python train_live.py evaluate        5-fold CV grouped by normalised text, live-only vs live + other platforms
  python train_live.py train           fit on everything and save models/live-judol/model.joblib + report.json

Labels come from labels-ai.jsonl and the audit sets (live1). Identical texts (spam copies) always fall in the same
fold, so a repeated advert cannot appear in both train and test.
"""

import json
import re
import sys
import zlib

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

import audit_encoder as audit
import train_silver as silver

CORPUS = silver.CORPUS
OUT = silver.PROJECT_ROOT / "analysis/models/live-judol"
TARGETS = ("JUDOL_PROMO", "JUDOL_PARTISIPASI", "JUDOL_DISKUSI")
JUDOL = "JUDOL"  # any of the three: "is this chat message about gambling at all"
MENTION = re.compile(r"@[\w.]+")
EMOJI_CODE = re.compile(r":[a-z0-9_-]{3,}:")


def clean(text):
    text = silver.normalise(MENTION.sub("@user", text or ""))
    return EMOJI_CODE.sub(" ", text)


def group_key(text):
    return re.sub(r"\W+", " ", text.lower()).strip()[:80]


def load():
    labels = {}
    for path in (CORPUS / "labels-ai.jsonl", audit.AUDIT / "live1-labels.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                labels[record["message_id"]] = set(record["labels"])
    rows = []
    with (CORPUS / "messages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if audit.message_id_of(line) in labels:
                message = json.loads(line)
                rows.append((message["id"], message["platform"], clean(message["text"]), labels[message["id"]]))
    return rows


def vectoriser():
    return (TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000))


def fit_matrix(texts):
    char, word = vectoriser()
    matrix = hstack([char.fit_transform(texts), word.fit_transform(texts)]).tocsr()
    return (char, word), matrix


def transform(vectors, texts):
    return hstack([vectors[0].transform(texts), vectors[1].transform(texts)]).tocsr()


def target(rows, name):
    return np.array([(bool(r[3] & set(TARGETS)) if name == JUDOL else name in r[3]) for r in rows], dtype=int)


def fit_model(matrix, y, weight):
    model = LogisticRegression(C=8, class_weight="balanced", max_iter=2000)
    model.fit(matrix, y, sample_weight=weight)
    return model


def sample_weights(rows):
    """Spam copies would dominate: each distinct text counts once in total."""
    counts = {}
    for row in rows:
        counts[group_key(row[2])] = counts.get(group_key(row[2]), 0) + 1
    return np.array([1.0 / counts[group_key(r[2])] ** 0.5 for r in rows])


def best_threshold(y, score, floor=0.8):
    best = (0.5, 0, 0)
    for t in np.arange(0.1, 0.96, 0.05):
        p, r, _, _ = precision_recall_fscore_support(y, score >= t, average="binary", zero_division=0)
        if p >= floor and r >= best[2]:
            best = (round(float(t), 2), p, r)
    return best


def evaluate(_args):
    rows = load()
    live = [r for r in rows if r[1] == "youtube-live"]
    other = [r for r in rows if r[1] != "youtube-live"]
    print(f"{len(live)} live rows, {len(other)} other-platform rows with judgements")
    folds = np.array([zlib.crc32(group_key(r[2]).encode()) % 5 for r in live])
    names = (JUDOL, *TARGETS)
    for mode in ("live", "live+other"):
        print(f"\n== training on {mode}")
        scores = {n: np.zeros(len(live)) for n in names}
        for fold in range(5):
            train = [r for r, f in zip(live, folds) if f != fold] + (other if mode == "live+other" else [])
            test_index = np.where(folds == fold)[0]
            vectors, matrix = fit_matrix([r[2] for r in train])
            test = transform(vectors, [live[i][2] for i in test_index])
            weight = sample_weights(train)
            for name in names:
                scores[name][test_index] = fit_model(matrix, target(train, name), weight).predict_proba(test)[:, 1]
        for name in names:
            y = target(live, name)
            if y.sum() < 5:
                continue
            threshold, precision, recall = best_threshold(y, scores[name])
            unique = {}
            for r, s in zip(live, scores[name]):
                unique.setdefault(group_key(r[2]), (target([r], name)[0], s))
            uy = np.array([v[0] for v in unique.values()])
            us = np.array([v[1] for v in unique.values()])
            up, ur, _, _ = precision_recall_fscore_support(uy, us >= threshold, average="binary", zero_division=0)
            print(f"{name:18s} n={y.sum():4d} AP={average_precision_score(y, scores[name]):.2f}  t={threshold}: P={precision:.2f} R={recall:.2f}"
                  f"   | distinct texts only ({int(uy.sum())} pos): P={up:.2f} R={ur:.2f}")


def train(_args):
    rows = [r for r in load() if r[1] == "youtube-live"]  # live-only was better in evaluate
    vectors, matrix = fit_matrix([r[2] for r in rows])
    weight = sample_weights(rows)
    report = {"rows": len(rows), "labels": {}}
    models = {}
    for name in (JUDOL, *TARGETS):
        y = target(rows, name)
        models[name] = fit_model(matrix, y, weight)
        report["labels"][name] = int(y.sum())
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectors": vectors, "models": models}, OUT / "model.joblib")
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved -> {OUT}", report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"evaluate": evaluate, "train": train}[sys.argv[1]](sys.argv[2:])
