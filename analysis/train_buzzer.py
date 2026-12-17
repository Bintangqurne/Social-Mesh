#!/usr/bin/env python3
"""First account-level buzzer model: how well do the account features separate the judged accounts?

  python train_buzzer.py [--positive buzzer] [--negative normal] [--folds 5]

Reads  data/corpus/audit/buzzer-labels.csv (merge_buzzer_labels.py) when it exists, otherwise data/labels/buzzer.sqlite directly
       (an account counts only when every annotator who judged it gave the same verdict);
       data/export/buzzer-eda/accounts.csv and account-extra.csv (buzzer_features.py), and suspects.jsonl as a rule baseline
Writes data/export/buzzer-eda/
  buzzer-model-report.md / .json   cross-validated scores per model and feature set, and which features carry the model
  buzzer-scores.csv                accounts with >= 3 messages, on platforms with >= 20 judged accounts, scored by the model that did
                                   best in cross-validation (a ranking, not labels)
  next-round-candidates.csv        unjudged accounts worth judging next: high scores, uncertain scores, network communities

Cross-validation folds are grouped by network community (buzzer_features.py), so accounts that act together never sit on both
sides of a split. Scores are leads for people to check. The annotators saw some of these numbers while judging, so part of
what the model learns is how they judged; the "base" vs "base+extra" comparison shows what the new features add on top.
"""

import argparse
import csv
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EDA = PROJECT_ROOT / "data/export/buzzer-eda"
MERGED = PROJECT_ROOT / "data/corpus/audit/buzzer-labels.csv"
DATABASE = PROJECT_ROOT / "data/labels/buzzer.sqlite"
SUSPECTS = PROJECT_ROOT / "data/corpus/suspects.jsonl"
SEED = 20261213
MIN_MESSAGES_TO_SCORE = 3
MIN_LABELS_PER_PLATFORM = 20  # a platform with fewer judged accounts is not scored: the model has not seen what normal looks like there

BASE = ["messages", "threads", "active_span_days", "max_burst_5min", "median_gap_seconds", "gap_variation", "hour_entropy",
        "duplicate_ratio", "reply_ratio", "url_ratio", "gambling_lexicon_ratio", "off_thread_ratio", "min_account_age_days", "coord_share",
        "judol_share", "toxic_share", "sara_share"]
EXTRA = ["followers", "following", "follow_ratio", "posts_count", "posts_per_day", "account_age_days", "is_verified", "has_default_avatar",
         "has_bio", "bio_length", "bio_has_url", "handle_digit_ratio", "handle_trailing_digits", "brand_like_name", "top_thread_share",
         "timed_replies", "median_reply_seconds", "fast_reply_share", "longest_silence_days", "burst_after_silence", "co_thread_partners",
         "co_thread_max_shared", "co_text_partners", "co_text_max_shared", "co_tag_partners", "co_tag_max_shared", "co_url_partners",
         "co_url_max_shared", "community_size", "community_same_week_share",
         "community_default_avatar_share", "community_median_followers"]
LOG_SCALE = {"messages", "threads", "followers", "following", "posts_count", "posts_per_day", "median_gap_seconds", "median_reply_seconds",
             "follow_ratio", "community_median_followers", "account_age_days", "min_account_age_days", "active_span_days",
             "co_thread_partners", "co_text_partners", "co_tag_partners", "co_url_partners", "co_thread_max_shared", "co_text_max_shared",
             "co_tag_max_shared", "co_url_max_shared", "community_size", "timed_replies", "longest_silence_days", "burst_after_silence",
             "bio_length"}


def load_labels():
    """authorKey -> verdict, only where the annotators agree."""
    if MERGED.exists():
        table = pd.read_csv(MERGED, dtype=str).fillna("")
        return dict(zip(table["authorKey"], table["buzzer_label"])), f"{MERGED.relative_to(PROJECT_ROOT)}"
    with sqlite3.connect(f"file:{DATABASE.as_posix()}?mode=ro", uri=True) as db:
        rows = db.execute("SELECT author_key, verdict FROM buzzer_labels").fetchall()
    verdicts = {}
    for key, verdict in rows:
        verdicts.setdefault(key, set()).add(verdict)
    return {key: next(iter(v)) for key, v in verdicts.items() if len(v) == 1}, f"{DATABASE.relative_to(PROJECT_ROOT)} (not merged yet)"


def load_features():
    accounts = pd.read_csv(EDA / "accounts.csv", dtype={"authorKey": str, "platform": str, "candidate_segment": str})
    for label in ("judol_promo", "toxic", "sara"):
        accounts[f"{label.split('_')[0]}_share"] = accounts[f"n_{label}"] / accounts["messages"].clip(lower=1)
    extra_path = EDA / "account-extra.csv"
    if not extra_path.exists():
        raise SystemExit(f"{extra_path} missing: run buzzer_features.py first")
    extra = pd.read_csv(extra_path, dtype={"authorKey": str, "community_id": str}).drop(columns=["platform"])
    table = accounts.merge(extra, on="authorKey", how="left")
    for column in ("community_size", "co_thread_partners", "co_text_partners", "co_thread_max_shared", "co_text_max_shared",
                   "co_tag_partners", "co_tag_max_shared", "co_url_partners", "co_url_max_shared"):
        table[column] = table[column].fillna(0)  # no link is a real zero, not a missing value
    table["community_id"] = table["community_id"].fillna("")
    suspects = set()
    if SUSPECTS.exists():
        suspects = {json.loads(line)["authorKey"] for line in SUSPECTS.read_text(encoding="utf-8").splitlines() if line.strip()}
    table["rule_suspect"] = table["authorKey"].isin(suspects).astype(int)
    for platform in sorted(table["platform"].dropna().unique()):
        table[f"platform_{platform}"] = (table["platform"] == platform).astype(int)
    return table


def matrix(table, columns):
    values = table[columns].astype(float).copy()
    for column in columns:
        if column in LOG_SCALE:
            values[column] = np.log1p(values[column].clip(lower=0))
    return values.to_numpy()


def models():
    return {
        "logistic": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                          LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000)),
        "boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=10,
                                                           class_weight="balanced", random_state=SEED),
    }


def best_f1(y, score):
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    i = int(np.argmax(f1[:-1])) if len(thresholds) else 0
    return {"f1": round(float(f1[i]), 3), "precision": round(float(precision[i]), 3), "recall": round(float(recall[i]), 3),
            "threshold": round(float(thresholds[i]), 3) if len(thresholds) else None}


def evaluate(y, score):
    top = max(1, int(round(0.2 * len(y))))
    order = np.argsort(-score, kind="stable")
    return {"pr_auc": round(float(average_precision_score(y, score)), 3), "roc_auc": round(float(roc_auc_score(y, score)), 3),
            "precision_top20pct": round(float(y[order[:top]].mean()), 3), **{f"best_{k}": v for k, v in best_f1(y, score).items()}}


def cross_validate(table, y, groups, columns, build, folds):
    x = matrix(table, columns)
    oof = np.zeros(len(y))
    importance = np.zeros(len(columns))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
    for train, test in splitter.split(x, y, groups):
        model = build().fit(x[train], y[train])
        oof[test] = model.predict_proba(x[test])[:, 1]
        result = permutation_importance(model, x[test], y[test], scoring="average_precision", n_repeats=5, random_state=SEED)
        importance += result.importances_mean / folds
    return oof, dict(zip(columns, importance))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--positive", default="buzzer")
    parser.add_argument("--negative", default="normal", help="comma-separated verdicts used as the negative class")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    negatives = set(args.negative.split(","))

    labels, source = load_labels()
    table = load_features()
    table["verdict"] = table["authorKey"].map(labels)
    judged = table[table["verdict"].isin({args.positive} | negatives)].reset_index(drop=True)
    y = (judged["verdict"] == args.positive).astype(int).to_numpy()
    if y.sum() < args.folds or (1 - y).sum() < args.folds:
        raise SystemExit(f"too few labels: {int(y.sum())} {args.positive} vs {int((1 - y).sum())} {args.negative}")
    groups = np.where(judged["community_id"] != "", judged["community_id"], judged["authorKey"])
    platforms = [c for c in table.columns if c.startswith("platform_")]
    feature_sets = {"base": BASE + platforms, "base+extra": BASE + EXTRA + platforms}

    report = {"labels_from": source, "positive": args.positive, "negative": sorted(negatives), "accounts": int(len(y)),
              "positives": int(y.sum()), "platforms": judged["platform"].value_counts().to_dict(),
              "accounts_in_a_community": int((judged["community_id"] != "").sum()), "folds": args.folds, "results": {}}
    report["results"]["rule: coord_share"] = evaluate(y, judged["coord_share"].fillna(0).to_numpy())
    report["results"]["rule: suspects.jsonl"] = evaluate(y, judged["rule_suspect"].to_numpy().astype(float))
    importances, combos = {}, {}
    for set_name, columns in feature_sets.items():
        for model_name, build in models().items():
            oof, importance = cross_validate(judged, y, groups, columns, build, args.folds)
            name = f"{model_name} / {set_name}"
            report["results"][name] = evaluate(y, oof)
            importances[name] = importance
            combos[name] = (model_name, set_name)
    final_name = max(combos, key=lambda name: report["results"][name]["pr_auc"])
    report["final_model"] = final_name
    top_features = sorted(importances[final_name].items(), key=lambda item: -item[1])[:15]
    report["top_features"] = [{"feature": f, "pr_auc_drop": round(float(v), 4)} for f, v in top_features]
    report["extra_features_ranked"] = [{"feature": f, "pr_auc_drop": round(float(v), 4)}
                                       for f, v in sorted(importances["boosting / base+extra"].items(), key=lambda item: -item[1])
                                       if f in EXTRA][:10]

    # the best cross-validated model, refitted on every judged account, scores the platforms it has seen enough of
    model_name, set_name = combos[final_name]
    columns = feature_sets[set_name]
    final = models()[model_name]().fit(matrix(judged, columns), y)
    seen = judged["platform"].value_counts()
    platforms_scored = sorted(seen[seen >= MIN_LABELS_PER_PLATFORM].index)
    report["platforms_scored"] = platforms_scored
    scored = table[(table["messages"] >= MIN_MESSAGES_TO_SCORE) & table["platform"].isin(platforms_scored)].copy()
    scored["buzzer_score"] = final.predict_proba(matrix(scored, columns))[:, 1]
    scored = scored.sort_values("buzzer_score", ascending=False)
    scored[["authorKey", "platform", "messages", "buzzer_score", "community_id", "candidate_segment", "verdict"]].round(4).to_csv(
        EDA / "buzzer-scores.csv", index=False)

    # accounts already in a sample (any round) are someone's work in progress, judged or not
    in_samples = set()
    for path in EDA.glob("annotation-sample*.csv"):
        in_samples |= set(pd.read_csv(path, usecols=["authorKey"], dtype=str)["authorKey"])
    open_ = scored[scored["verdict"].isna() & ~scored["authorKey"].isin(in_samples)]
    # communities come from every platform: a copy-paste crowd on YouTube needs judging even though YouTube is not scored yet
    members = table[(table["community_id"] != "") & table["verdict"].isna() & ~table["authorKey"].isin(in_samples)
                    & (table["messages"] >= MIN_MESSAGES_TO_SCORE)].sort_values(["community_id", "messages"], ascending=[True, False])
    members = members.assign(buzzer_score=np.nan).set_index("authorKey")
    members.loc[members.index.intersection(scored["authorKey"]), "buzzer_score"] = scored.set_index("authorKey")["buzzer_score"]
    members = members.reset_index()
    picks = [open_.head(100).assign(reason="skor tinggi"),
             open_.iloc[(open_["buzzer_score"] - 0.5).abs().argsort()[:100]].assign(reason="skor ragu (dekat 0,5)"),
             members.drop_duplicates("community_id").head(150).assign(reason="anggota komunitas")]
    candidates = pd.concat(picks).drop_duplicates("authorKey")
    candidates[["authorKey", "platform", "messages", "buzzer_score", "community_id", "reason"]].round(4).to_csv(
        EDA / "next-round-candidates.csv", index=False)
    report["scored_accounts"] = int(len(scored))
    report["next_round_candidates"] = candidates["reason"].value_counts().to_dict()

    (EDA / "buzzer-model-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (EDA / "buzzer-model-report.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))


def markdown(report):
    lines = [
        "# Model buzzer: hasil validasi silang", "",
        f"- Label dari: `{report['labels_from']}`",
        f"- {report['accounts']} akun: {report['positives']} `{report['positive']}` lawan "
        f"{report['accounts'] - report['positives']} `{'|'.join(report['negative'])}`; platform {report['platforms']}",
        f"- Akun berlabel yang masuk komunitas jaringan: {report['accounts_in_a_community']}",
        f"- {report['folds']}-fold, dikelompokkan per komunitas (akun satu komunitas tidak terpisah antara train dan test)", "",
        "| Model / fitur | PR-AUC | ROC-AUC | Presisi 20% teratas | F1 terbaik | Presisi | Recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in report["results"].items():
        lines.append(f"| {name} | {r['pr_auc']} | {r['roc_auc']} | {r['precision_top20pct']} | {r['best_f1']} | {r['best_precision']} | {r['best_recall']} |")
    lines += ["", f"Baseline acak untuk PR-AUC = porsi positif = {report['positives'] / report['accounts']:.3f}.", "",
              f"Model akhir (PR-AUC tertinggi): **{report['final_model']}**. Dipakai untuk `buzzer-scores.csv`, hanya untuk platform "
              f"{', '.join(report['platforms_scored'])} (platform dengan >= {MIN_LABELS_PER_PLATFORM} akun berlabel).", "",
              f"## Fitur yang paling dipakai ({report['final_model']})", "",
              "Turunnya PR-AUC bila fitur diacak di data test, rata-rata antar-fold. Nilai negatif atau nol berarti tidak membantu.", "",
              "| Fitur | Turun PR-AUC |", "|---|---|"]
    lines += [f"| {item['feature']} | {item['pr_auc_drop']} |" for item in report["top_features"]]
    lines += ["", "## Fitur baru (buzzer_features.py) yang paling dipakai boosting / base+extra", "",
              "| Fitur | Turun PR-AUC |", "|---|---|"]
    lines += [f"| {item['feature']} | {item['pr_auc_drop']} |" for item in report["extra_features_ranked"]]
    lines += ["", "## Catatan", "",
              "- Penilai melihat sebagian angka ini (teks berulang, teks ramai-ramai, burst, umur akun) saat menilai. Model ikut belajar cara "
              "mereka menilai, jadi skor tinggi di `base` sebagian bersifat melingkar. Selisih `base` ke `base+extra` menunjukkan sumbangan fitur baru.",
              "- Sampel anotasi diambil sebelum fitur jaringan ada, jadi hanya sedikit akun berlabel yang masuk komunitas. "
              "Nilai akun dari `next-round-candidates.csv` (alasan `anggota komunitas`) supaya fitur jaringan bisa diuji dengan adil.",
              f"- `buzzer-scores.csv` berisi {report.get('scored_accounts', 0):,} akun berskor. Skor adalah urutan untuk dicek, bukan label.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
