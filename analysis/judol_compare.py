#!/usr/bin/env python3
"""Compare every judol experiment, try ensembles, analyse errors, write the final report.

  python judol_compare.py [--deploy]    --deploy copies the chosen transformer to data/export/results/judol-model-v2/

Reads  data/export/results/judol-v2/results-classical.jsonl, results-transformer.jsonl, scores/*.npz, eda/eda.json
Writes data/export/results/judol-v2/
  REPORT.md                 the full story: data, EDA highlights, every experiment, ensembles, final model, errors, contrast set
  figures/*.png             experiment chart, PR curves, training curves
  errors/<label>-fp.csv     false positives of the final model on test (local only: contains comments)
  errors/<label>-fn.csv     false negatives
  results-ensemble.jsonl

The final model is chosen by *val* macro AP among the single transformers (the web service runs one transformer);
the ensemble is reported next to it so the gain of running two models is visible.
"""

import argparse
import csv
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

import judol_eval as ev

SHORT = {"judol_promo": "PROMO", "judol_diskusi": "DISKUSI", "judol_partisipasi": "PARTISIPASI"}
STAGES = {0: "aturan", 1: "normalisasi", 2: "fitur", 3: "classifier", 4: "bobot kelas", 5: "data tambahan", "transformer": "transformer",
          "ensemble": "ensemble"}


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def rank(scores):
    out = np.zeros_like(scores)
    for i in range(scores.shape[1]):
        out[:, i] = scores[:, i].argsort().argsort() / max(1, len(scores) - 1)
    return out


def ensemble(names, parts, how="mean"):
    loaded = [ev.load_scores(n) for n in names]
    result = {}
    for split in ("val", "test", "contrast"):
        stack = [s[split] for s in loaded]
        if how == "rank":
            # ranks are only comparable inside one split, so val/test/contrast are ranked separately
            stack = [rank(s) for s in stack]
        result[split] = np.mean(stack, axis=0)
    return result


def old_model_on_contrast(parts):
    """The model that was in service before (data/export/results/judol-model), on the hand-written contrast set."""
    try:
        from judol_server import Detector

        detector = Detector(ev.ROOT / "data/export/results/judol-model")
        predictions = detector.predict([r["text"] for r in parts["contrast"]])
        return np.array([[p["scores"][t] for t in ev.TARGETS] for p in predictions]), detector.thresholds
    except Exception as error:
        print("model lama tidak bisa dimuat:", error)
        return None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", action="store_true")
    args = parser.parse_args()
    out = ev.RESULTS
    figures, errors = out / "figures", out / "errors"
    figures.mkdir(parents=True, exist_ok=True)
    errors.mkdir(parents=True, exist_ok=True)
    parts = ev.load()

    classical = read_jsonl(out / "results-classical.jsonl")
    transformers = [r for r in read_jsonl(out / "results-transformer.jsonl") if not r.get("smoke")]
    if not transformers:
        raise SystemExit("belum ada hasil transformer")

    # ---- ensembles ----
    (out / "results-ensemble.jsonl").unlink(missing_ok=True)
    best_classical = max([r for r in classical if r.get("stage", 0) >= 1], key=lambda r: r["val_macro_ap"])
    ranked_t = sorted(transformers, key=lambda r: -r["val_macro_ap"])
    ensembles = []
    candidates = [([ranked_t[0]["name"], best_classical["name"]], "mean", "transformer terbaik + klasik terbaik"),
                  ([ranked_t[0]["name"], best_classical["name"]], "rank", "transformer terbaik + klasik terbaik (rata-rata peringkat)")]
    if len(ranked_t) >= 2:
        candidates.append(([ranked_t[0]["name"], ranked_t[1]["name"]], "mean", "dua transformer terbaik"))
        candidates.append(([r["name"] for r in ranked_t[:3]] + [best_classical["name"]], "mean", "tiga transformer + klasik"))
    for names, how, label in candidates:
        name = "e-" + "+".join(n.split("-")[0] for n in names) + ("-rank" if how == "rank" else "")
        scores = ensemble(names, parts, how)
        ev.save_scores(name, scores)
        result = ev.evaluate(name, scores, parts, {"stage": "ensemble", "members": names, "how": how, "description": label})
        ev.append_result(result, "results-ensemble.jsonl")
        ensembles.append(result)

    every = classical + transformers + ensembles
    final = ranked_t[0]
    final_scores = ev.load_scores(final["name"])

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(11, max(5, 0.32 * len(every))))
    ordered = sorted(every, key=lambda r: r["macro_f1"])
    colors = {"transformer": "#2e86ab", "ensemble": "#6a4c93"}
    ax.barh([r["name"] for r in ordered], [r["macro_f1"] for r in ordered],
            color=[colors.get(r.get("stage"), "#8d99ae") for r in ordered])
    ax.barh([r["name"] for r in ordered], [r["macro_ap"] for r in ordered], height=0.25, color="#edae49", label="macro AP")
    ax.set_xlabel("macro F1 di test (batang lebar), macro AP (batang tipis)")
    ax.set_title("Semua eksperimen (abu = klasik, biru = transformer, ungu = ensemble)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(figures / "experiments.png", dpi=120)
    plt.close(fig)

    y_test = ev.labels(parts["test"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for i, (target, ax) in enumerate(zip(ev.TARGETS, axes)):
        for name, style in ((final["name"], "-"), (best_classical["name"], "--"), (ensembles[0]["name"], ":")):
            s = ev.load_scores(name)["test"][:, i]
            precision, recall, _ = precision_recall_curve(y_test[:, i], s)
            ax.plot(recall, precision, style, label=name)
        ax.axhline(ev.MIN_PRECISION, color="grey", lw=0.6)
        ax.set_title(f"{SHORT[target]} (test, {int(y_test[:, i].sum())} positif)")
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.set_ylim(0, 1.02)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(figures / "pr-curves.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for r in transformers:
        ax.plot([h["epoch"] for h in r["history"]], [h["val_macro_ap"] for h in r["history"]], marker="o", label=r["name"])
    ax.set_xlabel("epoch")
    ax.set_ylabel("val macro AP")
    ax.set_title("Kurva belajar transformer")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "training-curves.png", dpi=120)
    plt.close(fig)

    # ---- error analysis ----
    error_counts = {}
    for i, target in enumerate(ev.TARGETS):
        threshold = final["labels"][target]["threshold"]
        s = final_scores["test"][:, i]
        fp = [(s[n], r) for n, r in enumerate(parts["test"]) if s[n] >= threshold and r["y"][i] == 0]
        fn = [(s[n], r) for n, r in enumerate(parts["test"]) if s[n] < threshold and r["y"][i] == 1]
        error_counts[target] = {"fp": len(fp), "fn": len(fn)}
        for kind, rows, reverse in (("fp", fp, True), ("fn", fn, False)):
            with open(errors / f"{SHORT[target].lower()}-{kind}.csv", "w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["skor", "ambang", "platform", "label_source", "label_promo", "label_diskusi", "label_partisipasi", "text"])
                for score, r in sorted(rows, key=lambda x: x[0], reverse=reverse):
                    writer.writerow([round(float(score), 3), threshold, r["platform"], r["label_source"], *r["y"], r["text"]])

    # ---- contrast set, sentence by sentence ----
    old_scores, old_thresholds = old_model_on_contrast(parts)
    contrast_rows = []
    for n, r in enumerate(parts["contrast"]):
        expected = "+".join(SHORT[t] for i, t in enumerate(ev.TARGETS) if r["y"][i]) or "bukan"
        new = "+".join(SHORT[t] for i, t in enumerate(ev.TARGETS) if final_scores["contrast"][n, i] >= final["labels"][t]["threshold"]) or "bukan"
        old = "-"
        if old_scores is not None:
            old = "+".join(SHORT[t] for i, t in enumerate(ev.TARGETS) if old_scores[n, i] >= old_thresholds[t]) or "bukan"
        contrast_rows.append([r["group"], r["text"].replace("|", "/"), expected, old, new, "✅" if new == expected else "❌"])
    old_exact = (sum(1 for row in contrast_rows if row[3] == row[2]) / len(contrast_rows)) if old_scores is not None else None

    # ---- report ----
    eda = json.loads((out / "eda" / "eda.json").read_text(encoding="utf-8")) if (out / "eda" / "eda.json").exists() else {}

    def row_of(r):
        lab = r["labels"]
        return [r["name"], STAGES.get(r.get("stage"), r.get("stage")), r["val_macro_ap"], r["macro_ap"], r["macro_f1"],
                *[f"{lab[t]['f1']:.2f} [{lab[t]['f1_ci'][0]:.2f}-{lab[t]['f1_ci'][1]:.2f}]" for t in ev.TARGETS], r["contrast_exact"]]

    header = ["eksperimen", "tahap", "val macro AP", "test macro AP", "test macro F1", "F1 PROMO [95%]", "F1 DISKUSI [95%]",
              "F1 PARTISIPASI [95%]", "kalimat uji benar"]
    lab = final["labels"]
    lines = ["# Training ulang deteksi judol (v2)", "",
             f"Model terpilih: **{final['name']}** ({final['model']}, normalisasi `{final['level']}`, loss `{final['loss']}`, "
             f"silver {'ya' if final['silver'] else 'tidak'}). Dipilih dari **val** macro AP, bukan dari test.", "",
             table(["label", "ambang", "precision", "recall", "F1 [95%]", "AP", "layak otomatis (P val >= 0,80)", "F1 di baris dicek manusia"],
                   [[SHORT[t], v["threshold"], v["p"], v["r"], f"{v['f1']:.2f} [{v['f1_ci'][0]:.2f}-{v['f1_ci'][1]:.2f}]", v["ap"],
                     "ya" if v["meets_precision"] else "tidak", f"{v['human_test']['f1']:.2f} ({v['human_test']['n_true']} positif)"]
                    for t, v in lab.items()]), "",
             f"Kalimat uji buatan (kontras): {final['contrast_exact']:.0%} benar persis"
             + (f"; model lama {old_exact:.0%}." if old_exact is not None else "."), "",
             "## 1. Data", "",
             "- 41.941 pesan dinilai satu per satu (AI dibantu manusia); label dari web app menimpa label AI.",
             "- Split train/val/test 80/10/10 mengikuti *kerangka* teks (tanpa angka, URL, tanda baca), jadi satu kampanye iklan "
             "tidak ada di train dan test sekaligus. Ini lebih ketat dari split lama, sehingga angka v2 tidak bisa dibandingkan "
             "langsung dengan angka model lama di `config.json` lama.",
             "- Label manusia sebagian besar menerima saran AI (tombol A di form), jadi bukan penilai kedua yang independen. "
             "Untuk uji independen dipakai 46 kalimat kontras buatan sendiri (`analysis/judol_contrast.csv`).", "",
             "## 2. Temuan EDA (lengkap: [eda/eda.md](eda/eda.md))", ""]
    if eda:
        kw = eda["keywords"]
        lines += [f"- Pesan yang menyebut kata judi: {kw['menyebut kata judi']['BUKAN JUDOL']} bukan judol, "
                  f"{kw['menyebut kata judi']['DISKUSI']} DISKUSI, hanya {kw['menyebut kata judi']['PROMO']} PROMO. Kata kunci saja tidak cukup.",
                  f"- Kata judi + kata penolakan (haram, stop, bangkrut, ...): {kw['kata judi + kata penolakan']['DISKUSI']} DISKUSI.",
                  f"- PROMO: {eda['style']['judol_promo']['fancy_chars']:.0%} memakai huruf hias Unicode, "
                  f"{eda['style']['judol_promo']['brands']:.0%} memuat pola merek huruf+angka, "
                  f"{eda['style']['judol_promo']['emoji']:.0%} memakai emoji (bukan judol: {eda['style']['bukan']['fancy_chars']:.0%}, "
                  f"{eda['style']['bukan']['brands']:.1%}, {eda['style']['bukan']['emoji']:.0%}).",
                  f"- PROMO sangat berulang: {eda['duplicates']['judol_promo']['rows']} baris hanya {eda['duplicates']['judol_promo']['unique_skeleton']} "
                  "kerangka unik; median ukuran klaster 8.",
                  "- PARTISIPASI paling sedikit dan paling beragam (live chat togel, taruhan bola, depo/wd); ini label tersulit.",
                  f"- {eda['conflicts']['skeletons_with_conflicting_labels']} kerangka teks berlabel saling bertentangan "
                  "(`eda/review/conflicts.csv`).", ""]
    lines += ["## 3. Semua eksperimen", "",
              "Ambang tiap label dipilih di val (precision >= 0,80 dengan recall tertinggi; kalau tidak tercapai: F1 terbaik), lalu "
              "dipakai sekali di test. Kurung = interval bootstrap 95% (1.000 sampel ulang). Label dengan sedikit positif di test "
              "(PARTISIPASI 25) punya interval lebar: selisih kecil belum tentu nyata.", "",
              table(header, [row_of(r) for r in every]), "", "![eksperimen](figures/experiments.png)", "",
              "### Yang dipelajari dari tiap tahap", ""]
    by = {r["name"]: r for r in every}

    def get(name, key="macro_f1"):
        return by[name][key] if name in by else float("nan")

    lines += [f"- **Aturan vs belajar:** leksikon + regex hanya macro F1 {get('c0-aturan-leksikon'):.2f}; model paling sederhana "
              f"(TF-IDF + logistic regression) {get('c1-norm-basic'):.2f}.",
              f"- **Normalisasi:** raw {get('c1-norm-raw'):.3f}, basic {get('c1-norm-basic'):.3f}, deobf {get('c1-norm-deobf'):.3f} (macro F1). "
              "Membuka penyamaran tidak menaikkan skor test pada model klasik karena potongan huruf (char n-gram) sudah menangkap "
              "pola tersamar, tetapi menaikkan ketepatan di kalimat uji "
              f"({get('c1-norm-basic', 'contrast_exact'):.2f} -> {get('c1-norm-deobf', 'contrast_exact'):.2f}).",
              f"- **Fitur:** kata saja {get('c2-feat-word1'):.2f}, kata 1-2 {get('c2-feat-word12'):.2f}, potongan huruf "
              f"{get('c2-feat-charwb25'):.2f}, gabungan {get('c1-norm-basic'):.2f}. Potongan huruf adalah fitur klasik terkuat.",
              f"- **Classifier:** logistic regression unggul; naive Bayes {get('c3-complement-nb'):.2f} dan gradient boosting di atas SVD "
              f"{get('c3-gboost-svd200+style'):.2f} kalah jauh.",
              "- **Transformer:** " + "; ".join(f"{r['name']} {r['macro_f1']:.2f} (kontras {r['contrast_exact']:.2f}, {r['minutes']:.0f} menit)"
                                               for r in transformers) + ".",
              "- **Ensemble:** " + "; ".join(f"{r['description']} {r['macro_f1']:.2f}" for r in ensembles) + ".", "",
              "![PR](figures/pr-curves.png)", "", "![kurva](figures/training-curves.png)", "",
              "## 4. Model terpilih per platform (test)", "",
              table(["label", "platform", "precision", "recall", "F1", "positif"],
                    [[SHORT[t], p, v["p"], v["r"], v["f1"], v["n_true"]] for t in ev.TARGETS for p, v in lab[t]["per_platform"].items()]), "",
              "## 5. Kesalahan model terpilih", "",
              table(["label", "salah tandai (FP)", "terlewat (FN)", "berkas"],
                    [[SHORT[t], v["fp"], v["fn"], f"`errors/{SHORT[t].lower()}-fp.csv`, `errors/{SHORT[t].lower()}-fn.csv`"]
                     for t, v in error_counts.items()]), "",
              "Berkas kesalahan berisi komentar asli: hanya untuk dibaca lokal. Banyak FN/FP biasanya label yang perlu dicek ulang.", "",
              "## 6. Kalimat uji (kontras), satu per satu", "",
              table(["kelompok", "kalimat", "seharusnya", "model lama", "model v2", ""], contrast_rows), "",
              "## 7. Cara pakai", "",
              "```", "cd analysis",
              ".venv-gpu/Scripts/python.exe judol_server.py --model ../data/export/results/judol-model-v2", "```", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("laporan:", out / "REPORT.md")

    if args.deploy:
        source = out / "models" / final["name"]
        target = ev.ROOT / "data/export/results/judol-model-v2"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
        print("model terpasang di", target)


if __name__ == "__main__":
    main()
