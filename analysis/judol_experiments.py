#!/usr/bin/env python3
"""Classical text-mining experiments for judol detection, run in stages. Each stage keeps the winner *by val macro AP*
(never by test), so the test numbers stay an honest estimate.

  python judol_experiments.py

  stage 0  rule baseline      hand-made lexicon and regex, no learning
  stage 1  normalisation      raw / basic (NFKC, URL, mention) / deobf (undo spaced letters, leetspeak, stretched letters)
  stage 2  features           word 1-gram, word 1-2, char_wb 2-5, char 1-5, word+char, + handcrafted style features,
                              + chi-square feature selection
  stage 3  classifier         logistic regression (C sweep), linear SVM, SGD (modified Huber), complement naive Bayes,
                              gradient boosting on SVD + style features
  stage 4  class imbalance    class_weight balanced versus none
  stage 5  extra data         + silver.csv (model positives that were re-read)

Writes data/export/results/judol-v2/results-classical.jsonl, scores/<name>.npz, classical/best.joblib
"""

import json
import re
import time

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

import judol_eval as ev
import judol_text as jt

RESULTS_FILE = "results-classical.jsonl"
SPLITS = ("train", "val", "test", "contrast")


# ---------- stage 0: rules ----------
def rule_scores(texts):
    out = np.zeros((len(texts), 3), dtype=np.float32)
    for n, text in enumerate(texts):
        promo = jt.lexicon_hits(text, jt.LEXICON["promo"])
        brand = len(jt.BRAND.findall(text.lower()))
        gamble = jt.lexicon_hits(text, jt.LEXICON["gamble_topic"])
        reject = jt.lexicon_hits(text, jt.LEXICON["reject"])
        lottery = jt.lexicon_hits(text, jt.LEXICON["lottery"])
        out[n, 0] = min(1.0, 0.25 * promo + 0.5 * brand) * (0.3 if reject else 1.0)
        out[n, 1] = min(1.0, 0.4 * gamble + 0.3 * reject * (gamble > 0))
        out[n, 2] = min(1.0, 0.3 * lottery + 0.1 * promo) * (0.3 if reject else 1.0)
    return out


# ---------- features ----------
FEATURE_SETS = {
    "word1": [("word", (1, 1))],
    "word12": [("word", (1, 2))],
    "charwb25": [("char_wb", (2, 5))],
    "char15": [("char", (1, 5))],
    "word12+charwb25": [("word", (1, 2)), ("char_wb", (2, 5))],
    "word12+charwb25+style": [("word", (1, 2)), ("char_wb", (2, 5)), ("style", None)],
}


def vectorizer(kind, ngrams):
    if kind == "word":
        return TfidfVectorizer(ngram_range=ngrams, min_df=2, sublinear_tf=True, max_features=300_000,
                               token_pattern=r"(?u)<url>|@user|\b\w+\b", lowercase=True)
    return TfidfVectorizer(analyzer=kind, ngram_range=ngrams, min_df=3, sublinear_tf=True, max_features=400_000, lowercase=True)


class Features:
    """Fits on train, transforms every split; style features are scaled to [-1, 1] by MaxAbsScaler fitted on train."""

    def __init__(self, spec, level):
        self.spec, self.level, self.parts = spec, level, []

    def fit_transform(self, raw, normalised):
        blocks = {s: [] for s in SPLITS}
        for kind, ngrams in self.spec:
            if kind == "style":
                scaler = MaxAbsScaler()
                matrices = {s: jt.handcrafted(raw[s])[0] for s in SPLITS}
                scaler.fit(matrices["train"])
                self.parts.append(("style", scaler))
                for s in SPLITS:
                    blocks[s].append(csr_matrix(np.clip(scaler.transform(matrices[s]), -1, 1)))
            else:
                vec = vectorizer(kind, ngrams)
                blocks["train"].append(vec.fit_transform(normalised["train"]))
                for s in SPLITS[1:]:
                    blocks[s].append(vec.transform(normalised[s]))
                self.parts.append((kind, vec))
        return {s: hstack(b).tocsr() for s, b in blocks.items()}

    def transform(self, texts_raw):
        normalised = [jt.normalise(t, self.level) for t in texts_raw]
        blocks = []
        for kind, model in self.parts:
            if kind == "style":
                blocks.append(csr_matrix(np.clip(model.transform(jt.handcrafted(texts_raw)[0]), -1, 1)))
            else:
                blocks.append(model.transform(normalised))
        return hstack(blocks).tocsr()


# ---------- classifiers ----------
def make_classifier(kind, balanced=True, **kw):
    weight = "balanced" if balanced else None
    if kind == "logreg":
        return LogisticRegression(C=kw.get("C", 8.0), class_weight=weight, max_iter=3000, solver="liblinear")
    if kind == "svm":
        return LinearSVC(C=kw.get("C", 0.3), class_weight=weight)
    if kind == "sgd":
        return SGDClassifier(loss="modified_huber", alpha=kw.get("alpha", 2e-5), class_weight=weight, max_iter=50, random_state=0)
    if kind == "cnb":
        return ComplementNB(alpha=kw.get("alpha", 0.3))
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight=weight, random_state=0)
    raise ValueError(kind)


def score_of(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return 1 / (1 + np.exp(-model.decision_function(x)))  # monotone squash: thresholds and AP are unaffected


def fit_predict(kind, matrices, y_train, balanced=True, **kw):
    scores = {s: np.zeros((matrices[s].shape[0], 3), dtype=np.float32) for s in SPLITS[1:]}
    models = []
    for i in range(3):
        model = make_classifier(kind, balanced, **kw)
        x = matrices["train"]
        if kind == "cnb":
            x = abs(x)  # style block can be negative; naive Bayes needs counts-like input
        model.fit(x, y_train[:, i])
        models.append(model)
        for s in SPLITS[1:]:
            xs = abs(matrices[s]) if kind == "cnb" else matrices[s]
            scores[s][:, i] = score_of(model, xs)
    return scores, models


def run(name, scores, parts, results, extra=None):
    result = ev.evaluate(name, scores, parts, extra)
    ev.save_scores(name, scores)
    ev.append_result(result, RESULTS_FILE)
    results.append(result)
    return result


def best_by_val(results, names):
    pool = [r for r in results if r["name"] in names]
    return max(pool, key=lambda r: r["val_macro_ap"])


def main():
    (ev.RESULTS / RESULTS_FILE).unlink(missing_ok=True)
    started = time.time()
    parts = ev.load()
    raw = {s: [r["text"] for r in parts[s]] for s in SPLITS}
    y_train = ev.labels(parts["train"])
    results, cache = [], {}

    def matrices_for(feature_name, level, data_parts=None, data_raw=None):
        key = (feature_name, level, id(data_parts))
        if key not in cache:
            data_parts, data_raw = data_parts or parts, data_raw or raw
            normalised = {s: ev.texts(data_parts[s], level) for s in SPLITS}
            features = Features(FEATURE_SETS[feature_name], level)
            cache[key] = (features.fit_transform(data_raw, normalised), features)
            print(f"   [fitur {feature_name} / {level}: {cache[key][0]['train'].shape[1]:,} kolom, {time.time() - started:.0f}s]", flush=True)
        return cache[key]

    print("\n== tahap 0: aturan ==")
    rules = {s: rule_scores(ev.texts(parts[s], "deobf")) for s in SPLITS[1:]}
    run("c0-aturan-leksikon", rules, parts, results, {"stage": 0})

    print("\n== tahap 1: normalisasi ==")
    stage = []
    for level in ("raw", "basic", "deobf"):
        m, _ = matrices_for("word12+charwb25", level)
        scores, _ = fit_predict("logreg", m, y_train)
        stage.append(run(f"c1-norm-{level}", scores, parts, results, {"stage": 1, "level": level})["name"])
    level = best_by_val(results, stage)["level"]
    print(f"-> normalisasi terpilih (val): {level}")

    print("\n== tahap 2: fitur ==")
    stage = [f"c1-norm-{level}"]
    for feature_name in FEATURE_SETS:
        if feature_name == "word12+charwb25":
            continue
        m, _ = matrices_for(feature_name, level)
        scores, _ = fit_predict("logreg", m, y_train)
        stage.append(run(f"c2-feat-{feature_name}", scores, parts, results, {"stage": 2, "features": feature_name})["name"])
    for k in (20_000, 60_000):
        m, _ = matrices_for("word12+charwb25+style", level)
        scores = {s: np.zeros((m[s].shape[0], 3), dtype=np.float32) for s in SPLITS[1:]}
        for i in range(3):
            selector = SelectKBest(chi2, k=min(k, m["train"].shape[1])).fit(abs(m["train"]), y_train[:, i])
            model = make_classifier("logreg").fit(selector.transform(m["train"]), y_train[:, i])
            for s in SPLITS[1:]:
                scores[s][:, i] = model.predict_proba(selector.transform(m[s]))[:, 1]
        stage.append(run(f"c2-feat-chi2-{k // 1000}k", scores, parts, results, {"stage": 2, "features": f"chi2 {k}"})["name"])
    winner = best_by_val(results, stage)
    feature_name = winner.get("features", "word12+charwb25")
    if feature_name.startswith("chi2"):
        feature_name = "word12+charwb25+style"  # selection did not beat the full set by enough to keep the extra step
    print(f"-> fitur terpilih (val): {winner['name']} (dipakai: {feature_name})")

    print("\n== tahap 3: classifier ==")
    m, features = matrices_for(feature_name, level)
    stage = []
    for kind, kw, label in (("logreg", {"C": 1.0}, "logreg-C1"), ("logreg", {"C": 4.0}, "logreg-C4"), ("logreg", {"C": 16.0}, "logreg-C16"),
                            ("svm", {"C": 0.1}, "svm-C0.1"), ("svm", {"C": 0.5}, "svm-C0.5"), ("sgd", {}, "sgd-huber"),
                            ("cnb", {"alpha": 0.3}, "complement-nb")):
        scores, _ = fit_predict(kind, m, y_train, **kw)
        stage.append(run(f"c3-{label}", scores, parts, results, {"stage": 3, "classifier": label, "kind": kind, "kw": kw})["name"])
    # non-linear: gradient boosting on a dense summary (SVD of the TF-IDF block + style features)
    svd = TruncatedSVD(n_components=200, random_state=0).fit(m["train"])
    dense = {s: np.hstack([svd.transform(m[s]), jt.handcrafted(raw[s])[0]]) for s in SPLITS}
    scores = {s: np.zeros((len(dense[s]), 3), dtype=np.float32) for s in SPLITS[1:]}
    for i in range(3):
        model = make_classifier("hgb").fit(dense["train"], y_train[:, i])
        for s in SPLITS[1:]:
            scores[s][:, i] = model.predict_proba(dense[s])[:, 1]
    stage.append(run("c3-gboost-svd200+style", scores, parts, results, {"stage": 3, "classifier": "gboost", "kind": "hgb", "kw": {}})["name"])
    winner = best_by_val(results, stage)
    kind, kw = winner["kind"], winner["kw"]
    print(f"-> classifier terpilih (val): {winner['name']}")

    print("\n== tahap 4: ketidakseimbangan kelas ==")
    if kind in ("logreg", "svm", "sgd"):
        scores, _ = fit_predict(kind, m, y_train, balanced=False, **kw)
        run(f"c4-{winner['classifier']}-tanpa-bobot", scores, parts, results, {"stage": 4, "balanced": False})

    print("\n== tahap 5: + silver ==")
    silver_parts = ev.load(silver_rows=True)
    silver_raw = {s: [r["text"] for r in silver_parts[s]] for s in SPLITS}
    ms, _ = matrices_for(feature_name, level, silver_parts, silver_raw)
    scores, _ = fit_predict(kind, ms, ev.labels(silver_parts["train"]), **kw)
    run(f"c5-{winner['classifier']}+silver", scores, parts, results, {"stage": 5, "silver": True})

    # final classical pipeline = stage-3 winner (or its silver/unbalanced variant if val says so)
    final = best_by_val(results, [r["name"] for r in results if r.get("stage", 0) >= 3])
    use_silver = final.get("silver", False)
    balanced = final.get("balanced", True)
    data_parts, data_raw = (silver_parts, silver_raw) if use_silver else (parts, raw)
    mf, features = matrices_for(feature_name, level, data_parts, data_raw)
    _, models = fit_predict(kind, mf, ev.labels(data_parts["train"]), balanced=balanced, **kw)
    thresholds = {t: final["labels"][t]["threshold"] for t in ev.TARGETS}
    out = ev.RESULTS / "classical"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"features": features, "models": models, "kind": kind, "targets": ev.TARGETS, "thresholds": thresholds,
                 "level": level, "name": final["name"]}, out / "best.joblib", compress=3)
    (out / "best.json").write_text(json.dumps({"name": final["name"], "level": level, "features": feature_name, "kind": kind, "kw": kw,
                                               "silver": use_silver, "balanced": balanced, "thresholds": thresholds}, indent=2), encoding="utf-8")
    print(f"\nklasik terbaik (val): {final['name']} -> {out / 'best.joblib'} | total {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
