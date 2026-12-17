"""Hold out a test set from the labelled buzzer accounts and score the model on it once.

Reads  the same labels and features as train_buzzer.py
Writes data/export/buzzer-eda/buzzer-test-set.csv      the held-out accounts: authorKey, verdict, label source, score, prediction
       data/export/buzzer-eda/buzzer-holdout-report.md

About 20% of the accounts are held out, grouped by network community (a community is wholly in train or wholly in test) and
stratified by class. Model and feature set are chosen by cross-validation on the training part only; the decision threshold is
the best-F1 threshold of the training out-of-fold scores. The test part is used once, at the end.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_buzzer as tb  # noqa: E402

TEST_SET = tb.EDA / "buzzer-test-set.csv"
REPORT = tb.EDA / "buzzer-holdout-report.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--test-share", type=int, default=5, help="1/N of the accounts go to test (default 5: 20%%)")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    labels, source = tb.load_labels()
    origin = {}
    if tb.MERGED.exists():
        merged = pd.read_csv(tb.MERGED, dtype=str).fillna("")
        origin = dict(zip(merged["authorKey"], merged["annotators"]))
    table = tb.load_features()
    table["verdict"] = table["authorKey"].map(labels)
    judged = table[table["verdict"].isin({"buzzer", "normal"})].reset_index(drop=True)
    y = (judged["verdict"] == "buzzer").astype(int).to_numpy()
    groups = np.where(judged["community_id"] != "", judged["community_id"], judged["authorKey"])
    platforms = [c for c in table.columns if c.startswith("platform_")]
    feature_sets = {"base": tb.BASE + platforms, "base+extra": tb.BASE + tb.EXTRA + platforms}

    splitter = StratifiedGroupKFold(n_splits=args.test_share, shuffle=True, random_state=tb.SEED)
    train_idx, test_idx = next(splitter.split(judged, y, groups))
    train, test = judged.iloc[train_idx].reset_index(drop=True), judged.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y[train_idx], y[test_idx]

    # Choose model and features on the training part only.
    cv = {}
    for set_name, columns in feature_sets.items():
        for model_name, build in tb.models().items():
            oof, _ = tb.cross_validate(train, y_train, groups[train_idx], columns, build, args.folds)
            cv[(model_name, set_name)] = (tb.evaluate(y_train, oof), oof)
    model_name, set_name = max(cv, key=lambda k: cv[k][0]["pr_auc"])
    threshold = cv[(model_name, set_name)][0]["best_threshold"]

    # Every combination on test, for comparison; the chosen one is the result.
    rows = []
    for (m, s), (cv_result, _) in cv.items():
        columns = feature_sets[s]
        model = tb.models()[m]().fit(tb.matrix(train, columns), y_train)
        score = model.predict_proba(tb.matrix(test, columns))[:, 1]
        rows.append((f"{m} / {s}", cv_result["pr_auc"], tb.evaluate(y_test, score)))
        if (m, s) == (model_name, set_name):
            chosen_score = score
    rule = tb.evaluate(y_test, test["coord_share"].fillna(0).to_numpy())
    predicted = (chosen_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()

    out = pd.DataFrame({"authorKey": test["authorKey"], "platform": test["platform"], "verdict": test["verdict"],
                        "label_source": test["authorKey"].map(origin).fillna(""), "score": chosen_score.round(4),
                        "predicted": np.where(predicted == 1, "buzzer", "normal")})
    out.sort_values("score", ascending=False).to_csv(TEST_SET, index=False)

    by_source = []
    for name, part in out.groupby("label_source"):
        if name:
            by_source.append((name, len(part), float((part["predicted"] == part["verdict"]).mean())))

    lines = ["# Model buzzer: uji pada data test terpisah", "",
             f"- Label dari: `{source}`",
             f"- Train {len(train)} akun ({int(y_train.sum())} buzzer), test {len(test)} akun ({int(y_test.sum())} buzzer)",
             "- Dibagi per komunitas jaringan (satu komunitas utuh di train atau di test), proporsi kelas dijaga",
             f"- Model dipilih dengan validasi silang {args.folds}-fold di train saja: **{model_name} / {set_name}**,"
             f" ambang {threshold} (F1 terbaik di train)", "- Data test hanya dipakai sekali, di akhir", "",
             "## Hasil di data test", "",
             "| Model / fitur | PR-AUC train (CV) | PR-AUC test | ROC-AUC test | Presisi 20% teratas |", "|---|---|---|---|---|"]
    for name, cv_pr, r in rows:
        mark = " **(dipilih)**" if name == f"{model_name} / {set_name}" else ""
        lines.append(f"| {name}{mark} | {cv_pr} | {r['pr_auc']} | {r['roc_auc']} | {r['precision_top20pct']} |")
    lines.append(f"| rule: coord_share | | {rule['pr_auc']} | {rule['roc_auc']} | {rule['precision_top20pct']} |")
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    lines += ["", f"Baseline acak PR-AUC = porsi buzzer di test = {y_test.mean():.3f}.", "",
              f"## Dengan ambang {threshold}", "",
              "| | Diprediksi buzzer | Diprediksi normal |", "|---|---|---|",
              f"| Sebenarnya buzzer | {tp} | {fn} |", f"| Sebenarnya normal | {fp} | {tn} |", "",
              f"Akurasi {(tp + tn) / len(y_test):.3f}, presisi {precision:.3f}, recall {recall:.3f},"
              f" F1 {2 * precision * recall / max(precision + recall, 1e-9):.3f}.", ""]
    if by_source:
        lines += ["## Akurasi per asal label", "", "| Asal label | Akun test | Akurasi |", "|---|---|---|"]
        lines += [f"| {name} | {n} | {acc:.3f} |" for name, n, acc in by_source]
        lines.append("")
    lines.append(f"Daftar akun test dengan skor dan prediksinya: `{TEST_SET.relative_to(tb.PROJECT_ROOT).as_posix()}`.")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
