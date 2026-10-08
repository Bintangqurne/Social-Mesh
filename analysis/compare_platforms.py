#!/usr/bin/env python3
"""Does one model for every platform beat one model per platform?  (Eldwin's question)

  python compare_platforms.py [--export]

Groups: youtube (comments and replies), x-threads (X and Threads share a format), live (TikTok live + YouTube live).
Per label and per test group it trains three ways, with identical folds:
  gabungan  train on every group, test on this one
  terpisah  train only on this group
  silang    train on the other groups only
Then it lists the words that carry each label in each group and checks how well the platform can be guessed from text.

Writes data/corpus/platform-report.md and platform-report.json; with --export also
data/corpus/datasets/{gabungan,youtube,x-threads,live}.csv (text is normalised: lower-cased, no styled unicode).
"""

import argparse
import csv
from collections import Counter, defaultdict
import json
import random

import numpy as np
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
import zlib

import train_silver as silver

GROUPS = {"youtube": {"youtube"}, "x-threads": {"x", "threads"}, "live": {"tiktok", "youtube-live"}}
MIN_POSITIVES = 100  # fewer positive training rows than this and a cell is reported as "n kecil"
TOP_WORDS = 15


def group_of(platform):
    return next(name for name, members in GROUPS.items() if platform in members)


def metrics(truth, score):
    if truth.sum() == 0:
        return None
    p, r, f, _ = precision_recall_fscore_support(truth, score >= 0.5, average="binary", zero_division=0)
    return {"P": round(float(p), 3), "R": round(float(r), 3), "F1": round(float(f), 3),
            "AP": round(float(average_precision_score(truth, score)), 3), "n": int(truth.sum())}


def top_words(rows, label, mask):
    """Words with the largest positive weight for a label in a model trained on one group."""
    texts = [r[0] for r, keep in zip(rows, mask) if keep]
    y = np.array([label in r[3] for r, keep in zip(rows, mask) if keep])
    transform = silver.vectorise(texts)
    model = LogisticRegression(C=8.0, class_weight="balanced", max_iter=2000).fit(transform(texts), y)
    names = transform.words.get_feature_names_out()
    weights = model.coef_[0][: len(names)]
    return [names[i] for i in np.argsort(weights)[::-1][:100]]


def platform_guess(rows, per_class=700, seed=3):
    """Five-way platform classifier on a balanced sample: how different do the platforms read?"""
    rng = random.Random(seed)
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r[1]].append(i)
    picked = []
    for platform, ids in sorted(by.items()):
        picked.extend(rng.sample(ids, min(per_class, len(ids))))
    texts = [rows[i][0] for i in picked]
    y = np.array([rows[i][1] for i in picked])
    groups = np.array([zlib.crc32(t[:80].encode("utf-8")) for t in texts])
    predicted = np.empty(len(picked), dtype=object)
    for train, test in GroupKFold(n_splits=5).split(texts, groups=groups):
        transform = silver.vectorise([texts[i] for i in train])
        model = LogisticRegression(C=8.0, max_iter=2000).fit(transform([texts[i] for i in train]), y[train])
        predicted[test] = model.predict(transform([texts[i] for i in test]))
    classes = sorted(set(y))
    return classes, confusion_matrix(y, predicted, labels=classes).tolist(), float((predicted == y).mean())


def export(rows):
    out = silver.CORPUS / "datasets"
    out.mkdir(exist_ok=True)
    handles = {}
    try:
        for name in ["gabungan", *GROUPS]:
            handles[name] = (out / f"{name}.csv").open("w", encoding="utf-8", newline="")
            csv.writer(handles[name]).writerow(["message_id", "platform", "source_type", "split", "text", "labels"])
        for text, platform, split, labels, message_id, source_type in rows:
            line = [message_id, platform, source_type, split, text, "|".join(labels) or "NONE"]
            csv.writer(handles["gabungan"]).writerow(line)
            csv.writer(handles[group_of(platform)]).writerow(line)
    finally:
        for handle in handles.values():
            handle.close()
    print(f"datasets written to {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    rows = silver.load_training()
    counts = Counter(label for r in rows for label in r[3])
    labels = sorted(label for label, n in counts.items() if n >= silver.MIN_POSITIVES)
    group = np.array([group_of(r[1]) for r in rows])
    report = {"rows": len(rows), "groups": {g: int((group == g).sum()) for g in GROUPS}}

    distribution = {g: Counter(label for r, name in zip(rows, group) if name == g for label in (r[3] or ["NONE"])) for g in GROUPS}
    report["distribution"] = {g: dict(c.most_common()) for g, c in distribution.items()}

    print("gabungan ...", flush=True)
    truth, combined = silver.cross_validate(rows, labels)
    runs = {"gabungan": combined}
    for g in GROUPS:
        print(f"terpisah/silang {g} ...", flush=True)
        _, runs[f"terpisah:{g}"] = silver.cross_validate(rows, labels, train_filter=lambda r, g=g: group_of(r[1]) == g)
        _, runs[f"silang:{g}"] = silver.cross_validate(rows, labels, train_filter=lambda r, g=g: group_of(r[1]) != g)

    table = {}
    for g in GROUPS:
        mask = group == g
        for label in labels:
            positives_here = int(truth[label][mask].sum())
            cell = {"positives_in_test_group": positives_here}
            if positives_here < 30:
                cell["note"] = "n kecil di grup uji"
            else:
                for mode, scores in (("gabungan", combined), ("terpisah", runs[f"terpisah:{g}"]), ("silang", runs[f"silang:{g}"])):
                    train_positives = {
                        "gabungan": int(truth[label].sum()),
                        "terpisah": positives_here,
                        "silang": int(truth[label].sum()) - positives_here,
                    }[mode]
                    cell[mode] = metrics(truth[label][mask], scores[label][mask]) if train_positives >= MIN_POSITIVES else "n kecil"
            table[f"{g}/{label}"] = cell
    report["models"] = table

    words = {}
    for g in GROUPS:
        mask = group == g
        for label in labels:
            if sum(label in r[3] for r, keep in zip(rows, mask) if keep) >= MIN_POSITIVES:
                words[f"{g}/{label}"] = top_words(rows, label, mask)
    report["top_words"] = {k: v[:TOP_WORDS] for k, v in words.items()}
    overlap = {}
    for label in labels:
        have = [g for g in GROUPS if f"{g}/{label}" in words]
        for i, a in enumerate(have):
            for b in have[i + 1:]:
                overlap[f"{label}: {a} vs {b}"] = len(set(words[f"{a}/{label}"]) & set(words[f"{b}/{label}"]))
    report["top100_overlap"] = overlap

    print("tebak platform dari teks ...", flush=True)
    classes, matrix, accuracy = platform_guess(rows)
    report["platform_guess"] = {"classes": classes, "confusion": matrix, "accuracy": round(accuracy, 3)}

    (silver.CORPUS / "platform-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (silver.CORPUS / "platform-report.md").write_text(render(report, labels), encoding="utf-8")
    print("wrote platform-report.md and platform-report.json")
    if args.export:
        export(rows)


def fmt(cell):
    if cell is None or cell == "n kecil":
        return "n kecil"
    return f"P{cell['P']:.2f}/R{cell['R']:.2f} AP{cell['AP']:.2f}"


def render(report, labels):
    lines = ["# Data gabungan vs terpisah per platform", "",
             f"{report['rows']} baris berlabel. Grup: " + ", ".join(f"{g} {n}" for g, n in report["groups"].items()) + ".",
             "Semua kondisi memakai lipatan (fold) yang sama. Angka: precision/recall pada ambang 0,5 dan average precision (AP).",
             "'n kecil' = kurang dari 100 contoh positif untuk dilatih atau kurang dari 30 di grup uji.", "",
             "## Sebaran label per grup", "", "| label | " + " | ".join(report["groups"]) + " |", "|---|" + "---|" * len(report["groups"])]
    for label in sorted({l for d in report["distribution"].values() for l in d}):
        lines.append(f"| {label} | " + " | ".join(str(report["distribution"][g].get(label, 0)) for g in report["groups"]) + " |")
    lines += ["", "## Gabungan, terpisah, silang (diuji pada grup di kolom kiri)", ""]
    for label in labels:
        lines += [f"### {label}", "", "| uji di | gabungan | terpisah | silang |", "|---|---|---|---|"]
        for g in report["groups"]:
            cell = report["models"][f"{g}/{label}"]
            if "note" in cell:
                lines.append(f"| {g} | {cell['note']} ({cell['positives_in_test_group']}) | | |")
            else:
                lines.append(f"| {g} | {fmt(cell['gabungan'])} | {fmt(cell['terpisah'])} | {fmt(cell['silang'])} |")
        lines.append("")
    lines += ["## Kata penciri per label per grup (model terpisah)", ""]
    for key, words in report["top_words"].items():
        lines.append(f"- **{key}**: " + ", ".join(words))
    lines += ["", "## Tumpang tindih 100 kata teratas antar-grup", ""]
    lines += [f"- {k}: {v}" for k, v in report["top100_overlap"].items()]
    guess = report["platform_guess"]
    lines += ["", f"## Seberapa beda teksnya: tebak platform dari teks (akurasi {guess['accuracy']:.0%}, 5 kelas, sampel seimbang)", "",
              "| benar \\ tebakan | " + " | ".join(guess["classes"]) + " |", "|---|" + "---|" * len(guess["classes"])]
    for name, row in zip(guess["classes"], guess["confusion"]):
        lines.append(f"| {name} | " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
