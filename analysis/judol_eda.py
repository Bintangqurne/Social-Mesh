#!/usr/bin/env python3
"""EDA and text mining for the judol data (data/export/judol-train/judged.csv).

  python judol_eda.py [--out data/export/results/judol-v2/eda]

Writes
  eda.md              report in Indonesian: tables, findings, links to the figures
  eda.json            every number in the report
  figures/*.png
  review/conflicts.csv     texts with the same skeleton but different labels (label noise to check by hand)
  review/keyword-none.csv  messages that name gambling and carry no judol label (were they missed?)

Sections: 1 class balance, 2 duplicates and campaigns, 3 length, 4 writing style and obfuscation, 5 distinctive words
(log-odds with an informative Dirichlet prior), 6 distinctive character n-grams (chi-square), 7 brand names, 8 gambling words
versus labels (the "JUDOL HARAM" case), 9 topics (NMF), 10 vocabulary under each normaliser, 11 label noise.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import chi2

import judol_text as jt
from export_judol_train import skeleton
import train_silver as silver

ROOT = silver.PROJECT_ROOT
DATA = ROOT / "data/export/judol-train"
TARGETS = ["judol_promo", "judol_diskusi", "judol_partisipasi"]
NAMES = {"judol_promo": "PROMO", "judol_diskusi": "DISKUSI", "judol_partisipasi": "PARTISIPASI", "bukan": "BUKAN JUDOL"}
COLORS = {"judol_promo": "#d1495b", "judol_diskusi": "#2e86ab", "judol_partisipasi": "#edae49", "bukan": "#8d99ae"}
GROUPS = ["judol_promo", "judol_diskusi", "judol_partisipasi", "bukan"]


def load():
    frame = pd.read_csv(DATA / "judged.csv", dtype={"id": str}, keep_default_na=False)
    for t in TARGETS:
        frame[t] = frame[t].astype(int)
    frame["any"] = frame[TARGETS].max(axis=1)
    frame["basic"] = frame["text"].map(jt.basic)
    frame["deobf"] = frame["text"].map(jt.deobfuscate)
    frame["skeleton"] = frame["text"].map(skeleton)
    frame["cluster_size"] = pd.to_numeric(frame["cluster_size"], errors="coerce").fillna(1).astype(int)
    return frame


def group_masks(frame):
    masks = {t: frame[t] == 1 for t in TARGETS}
    masks["bukan"] = frame["any"] == 0
    return masks


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


# ---------- 1. class balance ----------
def class_balance(frame, figures):
    result = {"rows": len(frame), "per_split": {}, "per_platform": {}, "per_source": {}, "cooccurrence": {}}
    for split in ("train", "val", "test"):
        part = frame[frame.split == split]
        result["per_split"][split] = {"rows": len(part), **{t: int(part[t].sum()) for t in TARGETS},
                                      "human": int((part.label_source == "human").sum())}
    for platform, part in frame.groupby("platform"):
        result["per_platform"][platform] = {"rows": len(part), **{t: int(part[t].sum()) for t in TARGETS}}
    for source, part in frame.groupby("source_type"):
        result["per_source"][source or "-"] = {"rows": len(part), **{t: int(part[t].sum()) for t in TARGETS}}
    combos = Counter(tuple(NAMES[t] for t in TARGETS if row[t]) for row in frame[TARGETS].to_dict("records"))
    result["cooccurrence"] = {" + ".join(k) or "BUKAN JUDOL": v for k, v in combos.most_common()}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    counts = [int(frame[t].sum()) for t in TARGETS] + [int((frame["any"] == 0).sum())]
    axes[0].bar([NAMES[g] for g in GROUPS], counts, color=[COLORS[g] for g in GROUPS])
    axes[0].set_yscale("log")
    axes[0].set_title("Jumlah baris per label (skala log)")
    for i, c in enumerate(counts):
        axes[0].text(i, c, f"{c:,}", ha="center", va="bottom", fontsize=9)
    platforms = sorted(result["per_platform"])
    bottom = np.zeros(len(platforms))
    for t in TARGETS:
        values = np.array([result["per_platform"][p][t] for p in platforms])
        axes[1].bar(platforms, values, bottom=bottom, label=NAMES[t], color=COLORS[t])
        bottom += values
    axes[1].set_title("Label judol per platform")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "01-class-balance.png", dpi=120)
    plt.close(fig)
    return result


# ---------- 2. duplicates and campaigns ----------
def duplicates(frame, figures):
    result = {}
    masks = group_masks(frame)
    for g, mask in masks.items():
        part = frame[mask]
        exact = part["basic"].str.lower().nunique()
        skel = part["skeleton"].nunique()
        top = part["skeleton"].value_counts()
        result[g] = {"rows": int(mask.sum()), "unique_exact": int(exact), "unique_skeleton": int(skel),
                     "top10_skeleton_share": round(float(top.head(10).sum() / max(1, len(part))), 3),
                     "median_cluster_size": float(part["cluster_size"].median()) if len(part) else 0.0}
    fig, ax = plt.subplots(figsize=(7, 4))
    for g, mask in masks.items():
        counts = frame[mask]["skeleton"].value_counts().values
        if len(counts):
            cumulative = np.cumsum(counts) / counts.sum()
            ax.plot(np.arange(1, len(counts) + 1), cumulative, label=NAMES[g], color=COLORS[g])
    ax.set_xscale("log")
    ax.set_xlabel("jumlah kerangka teks unik (urut dari yang paling sering)")
    ax.set_ylabel("porsi baris")
    ax.set_title("Seberapa terpusat tiap label pada teks yang berulang")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "02-duplicates.png", dpi=120)
    plt.close(fig)
    return result


# ---------- 3. length ----------
def lengths(frame, figures, tokenizer_name):
    result = {}
    masks = group_masks(frame)
    words = frame["basic"].str.split().map(len)
    token_lengths = None
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        token_lengths = np.array([len(ids) for ids in tokenizer(frame["basic"].tolist(), add_special_tokens=True)["input_ids"]])
    except Exception as error:  # offline or transformers missing: report words only
        result["tokenizer_error"] = str(error)[:200]
    for g, mask in masks.items():
        w = words[mask]
        entry = {"words_median": round(float(w.median())), "words_p90": round(float(w.quantile(0.9))),
                 "words_p99": round(float(w.quantile(0.99)))}
        if token_lengths is not None:
            tl = token_lengths[mask.values]
            entry.update({"tokens_p50": round(float(np.percentile(tl, 50))), "tokens_p95": round(float(np.percentile(tl, 95))),
                          "tokens_p99": round(float(np.percentile(tl, 99))), "over_128": round(float((tl > 128).mean()), 4)})
        result[g] = entry
    fig, ax = plt.subplots(figsize=(8, 4))
    data = [np.log1p(words[m]) for m in masks.values()]
    ax.boxplot(data, tick_labels=[NAMES[g] for g in masks], showfliers=False)
    ax.set_yticks(np.log1p([1, 3, 10, 30, 100, 300]))
    ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
    ax.set_ylabel("jumlah kata")
    ax.set_title("Panjang pesan per label")
    fig.tight_layout()
    fig.savefig(figures / "03-length.png", dpi=120)
    plt.close(fig)
    return result


# ---------- 4. writing style ----------
def style(frame, figures):
    matrix, names = jt.handcrafted(frame["text"].tolist())
    binary = {"fancy_chars", "spaced_runs", "dotted_runs", "leet_words", "stretched", "emoji", "urls", "phones", "brands", "money"}
    masks = group_masks(frame)
    result = {}
    for g, mask in masks.items():
        part = matrix[mask.values]
        result[g] = {n: round(float((part[:, i] > 0).mean() if n in binary else part[:, i].mean()), 3) for i, n in enumerate(names)}
    # heatmap of standardised means
    means = np.array([[result[g][n] for n in names] for g in masks])
    z = (means - means.mean(axis=0)) / (means.std(axis=0) + 1e-9)
    fig, ax = plt.subplots(figsize=(13, 3.6))
    image = ax.imshow(z, cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=50, ha="right")
    ax.set_yticks(range(len(masks)))
    ax.set_yticklabels([NAMES[g] for g in masks])
    for i in range(len(masks)):
        for j in range(len(names)):
            ax.text(j, i, f"{means[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Gaya tulisan per label (angka = rata-rata atau porsi pesan yang punya ciri itu; warna = dibanding label lain)")
    fig.colorbar(image, ax=ax, fraction=0.02)
    fig.tight_layout()
    fig.savefig(figures / "04-style.png", dpi=120)
    plt.close(fig)
    return result, matrix, names


# ---------- 5. distinctive words (log-odds, informative Dirichlet prior; Monroe et al. 2008) ----------
def log_odds(frame, figures, top=20):
    vectorizer = CountVectorizer(ngram_range=(1, 2), min_df=5, token_pattern=r"(?u)\b[a-z][a-z0-9]+\b")
    counts = vectorizer.fit_transform(frame["deobf"])
    vocab = np.array(vectorizer.get_feature_names_out())
    prior = np.asarray(counts.sum(axis=0)).ravel() + 0.01
    a0 = prior.sum()
    result = {}
    masks = group_masks(frame)
    fig, axes = plt.subplots(1, len(masks), figsize=(4.2 * len(masks), 6))
    for ax, (g, mask) in zip(axes, masks.items()):
        yi = np.asarray(counts[mask.values].sum(axis=0)).ravel()
        yj = np.asarray(counts[~mask.values].sum(axis=0)).ravel()
        ni, nj = yi.sum(), yj.sum()
        delta = (np.log((yi + prior) / (ni + a0 - yi - prior)) - np.log((yj + prior) / (nj + a0 - yj - prior)))
        variance = 1 / (yi + prior) + 1 / (yj + prior)
        zscore = delta / np.sqrt(variance)
        order = np.argsort(-zscore)[:top]
        result[g] = [{"term": vocab[i], "z": round(float(zscore[i]), 1), "count": int(yi[i])} for i in order]
        ax.barh(vocab[order][::-1], zscore[order][::-1], color=COLORS[g])
        ax.set_title(f"Kata khas {NAMES[g]}")
        ax.set_xlabel("z log-odds")
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(figures / "05-distinctive-words.png", dpi=120)
    plt.close(fig)
    return result


# ---------- 6. distinctive character n-grams ----------
def char_ngrams(frame, top=15):
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=10, max_features=150_000, sublinear_tf=True)
    matrix = vectorizer.fit_transform(frame["basic"].str.lower())
    vocab = np.array(vectorizer.get_feature_names_out())
    result = {}
    for g, mask in group_masks(frame).items():
        scores, _ = chi2(matrix, mask.values.astype(int))
        scores = np.nan_to_num(scores)
        positive = np.asarray(matrix[mask.values].mean(axis=0)).ravel() > np.asarray(matrix[~mask.values].mean(axis=0)).ravel()
        scores[~positive] = 0
        order = np.argsort(-scores)[:top]
        result[g] = [{"ngram": vocab[i], "chi2": round(float(scores[i]), 1)} for i in order]
    return result


# ---------- 7. brands ----------
def brands(frame, figures):
    rows = []
    for text, split, promo in zip(frame["deobf"], frame["split"], frame["judol_promo"]):
        for brand in set(jt.BRAND.findall(text)):
            rows.append((brand, split, promo))
    brand_frame = pd.DataFrame(rows, columns=["brand", "split", "promo"])
    promo = brand_frame[brand_frame.promo == 1]
    top = promo["brand"].value_counts().head(25)
    train_brands = set(promo[promo.split == "train"]["brand"])
    test_promo = frame[(frame.split == "test") & (frame.judol_promo == 1)]
    with_brand, unseen = 0, 0
    for text in test_promo["deobf"]:
        found = set(jt.BRAND.findall(text))
        if found:
            with_brand += 1
            unseen += int(not (found & train_brands))
    result = {"distinct_brands_in_promo": int(promo["brand"].nunique()),
              "promo_rows_with_brand": round(float((frame[frame.judol_promo == 1]["deobf"].map(lambda t: bool(jt.BRAND.search(t)))).mean()), 3),
              "test_promo_with_brand": with_brand, "test_promo_brand_unseen_in_train": unseen,
              "top": [{"brand": b, "rows": int(n)} for b, n in top.items()]}
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.index[::-1], top.values[::-1], color=COLORS["judol_promo"])
    ax.set_title("Pola nama merek (huruf+angka) terbanyak di PROMO")
    ax.set_xlabel("baris")
    fig.tight_layout()
    fig.savefig(figures / "07-brands.png", dpi=120)
    plt.close(fig)
    return result


# ---------- 8. gambling words versus labels ----------
def keyword_vs_label(frame, review):
    def has(words):
        return frame["deobf"].map(lambda t: jt.lexicon_hits(t, words) > 0)

    gamble, reject, promo_words = has(jt.LEXICON["gamble_topic"]), has(jt.LEXICON["reject"]), has(jt.LEXICON["promo"])

    def distribution(mask):
        part = frame[mask]
        n = len(part)
        return {"rows": n, **{NAMES[t]: pct(int(part[t].sum()), n) for t in TARGETS}, "BUKAN JUDOL": pct(int((part["any"] == 0).sum()), n)}

    result = {"menyebut kata judi": distribution(gamble), "kata judi + kata penolakan": distribution(gamble & reject),
              "kata judi tanpa kata penolakan": distribution(gamble & ~reject),
              "kata promo (gacor, depo, wd, ...)": distribution(promo_words),
              "tidak menyebut kata judi atau promo": distribution(~gamble & ~promo_words)}
    sample = frame[gamble & (frame["any"] == 0)].sample(n=min(300, int((gamble & (frame["any"] == 0)).sum())), random_state=7)
    sample[["id", "platform", "label_source", "split", "text"]].to_csv(review / "keyword-none.csv", index=False, encoding="utf-8")
    return result


# ---------- 9. topics ----------
def topics(frame, k_by_group=None):
    k_by_group = k_by_group or {"judol_promo": 5, "judol_diskusi": 6, "judol_partisipasi": 4}
    result = {}
    for g, k in k_by_group.items():
        texts = frame[frame[g] == 1]["deobf"]
        if len(texts) < 50:
            continue
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.5, token_pattern=r"(?u)\b[a-z][a-z0-9]+\b",
                                     stop_words=list(STOPWORDS))
        matrix = vectorizer.fit_transform(texts)
        model = NMF(n_components=k, random_state=0, init="nndsvda", max_iter=500).fit(matrix)
        vocab = vectorizer.get_feature_names_out()
        weights = model.transform(matrix).argmax(axis=1)
        result[g] = [{"topic": i + 1, "share": round(float((weights == i).mean()), 3),
                      "words": [vocab[j] for j in model.components_[i].argsort()[::-1][:10]]} for i in range(k)]
    return result


STOPWORDS = set("""yang dan di ke dari ini itu dengan untuk pada adalah ada tidak bisa juga aja saja sudah udah lagi akan atau
karena kalau kalo jadi dia mereka kita kami aku saya gue gw lu lo kamu anda nya ya yg dgn utk tp tapi sih deh dong kok kan pun
oleh para semua apa mau buat sama masih banyak orang bang bro min kak user url the to is of and in""".split())


# ---------- 10. vocabulary under each normaliser ----------
def vocabulary(frame):
    result = {}
    train = frame[frame.split == "train"]
    test = frame[frame.split == "test"]
    for level, column in (("raw", "text"), ("basic", "basic"), ("deobf", "deobf")):
        tokenise = (lambda t: re.findall(r"\w+", t.lower()))
        train_vocab = Counter(w for t in train[column] for w in tokenise(t))
        test_tokens = [w for t in test[column] for w in tokenise(t)]
        promo_tokens = [w for t in test[test.judol_promo == 1][column] for w in tokenise(t)]
        result[level] = {"vocab_train": len(train_vocab),
                         "oov_test": round(sum(w not in train_vocab for w in test_tokens) / max(1, len(test_tokens)), 4),
                         "oov_test_promo": round(sum(w not in train_vocab for w in promo_tokens) / max(1, len(promo_tokens)), 4)}
    return result


# ---------- 11. label noise ----------
def conflicts(frame, review):
    grouped = defaultdict(set)
    for key, *flags in frame[["skeleton", *TARGETS]].itertuples(index=False):
        if key:
            grouped[key].add(tuple(flags))
    bad = {k for k, v in grouped.items() if len(v) > 1}
    part = frame[frame["skeleton"].isin(bad)].sort_values("skeleton")
    part[["skeleton", "id", "label_source", "split", *TARGETS, "text"]].to_csv(review / "conflicts.csv", index=False, encoding="utf-8")
    return {"skeletons_with_conflicting_labels": len(bad), "rows_involved": int(len(part)),
            "share_of_judol_rows": round(float(part["any"].sum() / max(1, frame["any"].sum())), 3)}


def write_report(out, r):
    s = r["class_balance"]
    lines = ["# EDA dan text mining: data judol", "",
             f"Sumber: `data/export/judol-train/judged.csv` ({s['rows']:,} baris). Semua angka juga ada di `eda.json`.", "",
             "## 1. Keseimbangan kelas", "",
             table(["split", "baris", "dicek manusia", "PROMO", "DISKUSI", "PARTISIPASI"],
                   [[k, f"{v['rows']:,}", f"{v['human']:,}", v["judol_promo"], v["judol_diskusi"], v["judol_partisipasi"]]
                    for k, v in s["per_split"].items()]), "",
             table(["platform", "baris", "PROMO", "DISKUSI", "PARTISIPASI"],
                   [[k, f"{v['rows']:,}", v["judol_promo"], v["judol_diskusi"], v["judol_partisipasi"]] for k, v in s["per_platform"].items()]),
             "", "Kombinasi label: " + ", ".join(f"{k} {v:,}" for k, v in s["cooccurrence"].items()), "",
             "![kelas](figures/01-class-balance.png)", "",
             "## 2. Duplikat dan kampanye iklan", "",
             table(["label", "baris", "teks unik", "kerangka unik", "porsi 10 kerangka teratas", "median ukuran klaster"],
                   [[NAMES[g], v["rows"], v["unique_exact"], v["unique_skeleton"], pct(v["top10_skeleton_share"], 1), v["median_cluster_size"]]
                    for g, v in r["duplicates"].items()]), "",
             "![duplikat](figures/02-duplicates.png)", "",
             "## 3. Panjang pesan", "",
             table(["label", "median kata", "p90 kata", "p95 token", "p99 token", "> 128 token"],
                   [[NAMES[g], v["words_median"], v["words_p90"], v.get("tokens_p95", "-"), v.get("tokens_p99", "-"),
                     pct(v["over_128"], 1) if "over_128" in v else "-"] for g, v in r["lengths"].items() if g in NAMES]), "",
             "![panjang](figures/03-length.png)", "",
             "## 4. Gaya tulisan dan penyamaran ejaan", "",
             "Porsi pesan yang punya ciri itu (huruf hias, huruf berspasi, leetspeak, dst.), atau rata-rata untuk rasio dan jumlah kata.", "",
             table(["ciri", *[NAMES[g] for g in GROUPS]], [[n, *[r["style"][g][n] for g in GROUPS]] for n in jt.HANDCRAFTED]), "",
             "![gaya](figures/04-style.png)", "",
             "## 5. Kata khas tiap label", "",
             "Log-odds dengan prior Dirichlet (Monroe dkk., 2008): kata yang jauh lebih sering di label ini daripada di label lain, "
             "dengan koreksi untuk kata yang jarang. Dihitung pada teks yang penyamarannya sudah dibuka.", "",
             table(["label", "20 kata atau frasa paling khas"], [[NAMES[g], ", ".join(x["term"] for x in v)] for g, v in r["log_odds"].items()]),
             "", "![kata](figures/05-distinctive-words.png)", "",
             "## 6. Potongan huruf khas (chi-square, n-gram 3-5 huruf)", "",
             table(["label", "15 potongan huruf paling khas"],
                   [[NAMES[g], ", ".join(f"`{x['ngram']}`" for x in v)] for g, v in r["char_ngrams"].items()]), "",
             "## 7. Nama merek", "",
             f"Pola huruf+angka (mis. *nama138*): {r['brands']['distinct_brands_in_promo']} pola berbeda di PROMO; "
             f"{pct(r['brands']['promo_rows_with_brand'], 1)} baris PROMO memuatnya. Di test, {r['brands']['test_promo_with_brand']} baris PROMO "
             f"memuat pola merek dan {r['brands']['test_promo_brand_unseen_in_train']} di antaranya mereknya tidak pernah muncul di train.", "",
             "![merek](figures/07-brands.png)", "",
             "## 8. Kata judi tidak sama dengan promo judi", "",
             table(["kelompok pesan", "baris", "PROMO", "DISKUSI", "PARTISIPASI", "BUKAN JUDOL"],
                   [[k, f"{v['rows']:,}", v["PROMO"], v["DISKUSI"], v["PARTISIPASI"], v["BUKAN JUDOL"]] for k, v in r["keywords"].items()]), "",
             "Contoh acak pesan yang menyebut kata judi tapi tidak berlabel judol: `review/keyword-none.csv`.", "",
             "## 9. Topik (NMF)", ""]
    for g, items in r["topics"].items():
        lines += [f"**{NAMES[g]}**", "", table(["topik", "porsi", "kata utama"],
                                               [[x["topic"], pct(x["share"], 1), ", ".join(x["words"])] for x in items]), ""]
    lines += ["## 10. Kosakata di tiap tingkat normalisasi", "",
              table(["normalisasi", "kosakata train", "kata test tak dikenal", "kata test PROMO tak dikenal"],
                    [[k, f"{v['vocab_train']:,}", pct(v["oov_test"], 1), pct(v["oov_test_promo"], 1)] for k, v in r["vocabulary"].items()]),
              "", "## 11. Label yang saling bertentangan", "",
              f"{r['conflicts']['skeletons_with_conflicting_labels']:,} kerangka teks punya label judol yang berbeda-beda "
              f"({r['conflicts']['rows_involved']:,} baris). Daftar untuk dicek: `review/conflicts.csv`.", ""]
    (out / "eda.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "data/export/results/judol-v2/eda"))
    parser.add_argument("--tokenizer", default="indolem/indobertweet-base-uncased")
    args = parser.parse_args()
    out = Path(args.out)
    figures, review = out / "figures", out / "review"
    figures.mkdir(parents=True, exist_ok=True)
    review.mkdir(parents=True, exist_ok=True)

    frame = load()
    print(f"{len(frame):,} rows")
    report = {"class_balance": class_balance(frame, figures)}
    print("1 class balance"); report["duplicates"] = duplicates(frame, figures)
    print("2 duplicates"); report["lengths"] = lengths(frame, figures, args.tokenizer)
    print("3 lengths"); report["style"], _, _ = style(frame, figures)
    print("4 style"); report["log_odds"] = log_odds(frame, figures)
    print("5 log-odds"); report["char_ngrams"] = char_ngrams(frame)
    print("6 char n-grams"); report["brands"] = brands(frame, figures)
    print("7 brands"); report["keywords"] = keyword_vs_label(frame, review)
    print("8 keywords"); report["topics"] = topics(frame)
    print("9 topics"); report["vocabulary"] = vocabulary(frame)
    print("10 vocabulary"); report["conflicts"] = conflicts(frame, review)
    print("11 conflicts")
    (out / "eda.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(out, report)
    print("->", out)


if __name__ == "__main__":
    main()
