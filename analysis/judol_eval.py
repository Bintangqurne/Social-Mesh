"""Data loading and evaluation shared by judol_experiments.py, judol_transformer.py and judol_compare.py.

Every model is judged the same way:
  * the threshold of each label is chosen on val (precision >= MIN_PRECISION with the highest recall; else best F1, flagged),
  * test is touched once with that threshold: precision, recall, F1 (+ 95% bootstrap interval), average precision,
  * the same on the human-checked part of test and on the hand-written contrast set (judol_contrast.csv).
Scores are saved per model (scores/<name>.npz) so judol_compare.py can ensemble and analyse errors without retraining.
"""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

import judol_text as jt
import train_silver as silver

ROOT = silver.PROJECT_ROOT
DATA = ROOT / "data/export/judol-train"
RESULTS = ROOT / "data/export/results/judol-v2"
CONTRAST = Path(__file__).with_name("judol_contrast.csv")
TARGETS = ["judol_promo", "judol_diskusi", "judol_partisipasi"]
MIN_PRECISION = 0.80
BOOTSTRAP = 1000


def read_csv(path):
    csv.field_size_limit(10 ** 9)
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load(silver_rows=False, synthetic_copies=0):
    rows = read_csv(DATA / "judged.csv")
    parts = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    if silver_rows:
        parts["train"] = parts["train"] + read_csv(DATA / "silver.csv")
    if synthetic_copies:  # judol_synthetic.py: only its "train" templates, never synth_test
        synthetic = [r for r in read_csv(DATA / "synthetic.csv") if r["split"] == "train"]
        parts["train"] = parts["train"] + synthetic * synthetic_copies
    parts["contrast"] = read_csv(CONTRAST)
    for name, part in parts.items():
        for r in part:
            r["y"] = [int(r[t]) for t in TARGETS]
            r.setdefault("platform", "contrast")
            r.setdefault("label_source", "contrast")
    return parts


def texts(part, level="basic"):
    return [jt.normalise(r["text"], level) for r in part]


def labels(part):
    return np.array([r["y"] for r in part], dtype=np.int8)


def prf(y, predicted):
    hit = int((predicted & (y == 1)).sum())
    n_pred, n_true = int(predicted.sum()), int((y == 1).sum())
    p = hit / n_pred if n_pred else 0.0
    r = hit / n_true if n_true else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def choose_threshold(y, score):
    best_floor, best_f1 = None, (0.5, -1.0)
    for t in np.unique(np.round(score, 3)):
        p, r, f1 = prf(y, score >= t)
        if f1 > best_f1[1]:
            best_f1 = (float(t), f1)
        if p >= MIN_PRECISION and (best_floor is None or r > best_floor[1] or (r == best_floor[1] and t < best_floor[0])):
            best_floor = (float(t), r)
    return (best_floor[0], True) if best_floor else (best_f1[0], False)


def bootstrap_f1(y, predicted, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    values = []
    for _ in range(BOOTSTRAP):
        index = rng.integers(0, n, n)
        values.append(prf(y[index], predicted[index])[2])
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def safe_ap(y, score):
    return float(average_precision_score(y, score)) if y.sum() else float("nan")


def evaluate(name, scores, parts, extra=None):
    """scores: {"val": (n, 3), "test": (n, 3), "contrast": (n, 3)}. Returns a result dict (also printed)."""
    y_val, y_test, y_con = labels(parts["val"]), labels(parts["test"]), labels(parts["contrast"])
    human = np.array([r["label_source"] == "human" for r in parts["test"]])
    platforms = np.array([r["platform"] for r in parts["test"]])
    result = {"name": name, "labels": {}, **(extra or {})}
    for i, target in enumerate(TARGETS):
        threshold, meets = choose_threshold(y_val[:, i], scores["val"][:, i])
        predicted = scores["test"][:, i] >= threshold
        p, r, f1 = prf(y_test[:, i], predicted)
        low, high = bootstrap_f1(y_test[:, i], predicted, seed=i)
        hp, hr, hf = prf(y_test[human, i], predicted[human])
        cp, cr, cf = prf(y_con[:, i], scores["contrast"][:, i] >= threshold)
        per_platform = {}
        for platform in sorted(set(platforms)):
            mask = platforms == platform
            if y_test[mask, i].sum() or predicted[mask].sum():
                pp, pr, pf = prf(y_test[mask, i], predicted[mask])
                per_platform[platform] = {"p": round(pp, 3), "r": round(pr, 3), "f1": round(pf, 3), "n_true": int(y_test[mask, i].sum())}
        result["labels"][target] = {
            "threshold": round(threshold, 3), "meets_precision": meets, "p": round(p, 3), "r": round(r, 3), "f1": round(f1, 3),
            "f1_ci": [round(low, 3), round(high, 3)], "ap": round(safe_ap(y_test[:, i], scores["test"][:, i]), 3),
            "val_ap": round(safe_ap(y_val[:, i], scores["val"][:, i]), 3),
            "human_test": {"p": round(hp, 3), "r": round(hr, 3), "f1": round(hf, 3), "n_true": int(y_test[human, i].sum())},
            "contrast": {"p": round(cp, 3), "r": round(cr, 3), "f1": round(cf, 3)}, "per_platform": per_platform,
            "n_true": int(y_test[:, i].sum()), "n_pred": int(predicted.sum())}
    lab = result["labels"].values()
    result["macro_f1"] = round(float(np.mean([v["f1"] for v in lab])), 3)
    result["macro_ap"] = round(float(np.mean([v["ap"] for v in lab])), 3)
    result["val_macro_ap"] = round(float(np.mean([v["val_ap"] for v in lab])), 3)
    con_pred = np.stack([scores["contrast"][:, i] >= result["labels"][t]["threshold"] for i, t in enumerate(TARGETS)], axis=1)
    result["contrast_exact"] = round(float((con_pred == y_con.astype(bool)).all(axis=1).mean()), 3)
    print(f"{name:45s} macroF1 {result['macro_f1']:.3f} macroAP {result['macro_ap']:.3f} | "
          + " ".join(f"{t.split('_')[1][:5]} F1 {v['f1']:.2f}" for t, v in result["labels"].items())
          + f" | kontras {result['contrast_exact']:.2f}", flush=True)
    return result


def save_scores(name, scores):
    folder = RESULTS / "scores"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{name}.npz", **scores)


def load_scores(name):
    with np.load(RESULTS / "scores" / f"{name}.npz") as data:
        return {k: data[k] for k in data.files}


def append_result(result, file="results.jsonl"):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / file, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False) + "\n")
