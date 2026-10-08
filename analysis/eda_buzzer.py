#!/usr/bin/env python3
"""Exploratory analysis for labelling buzzers: what do accounts and coordinated clusters look like in the corpus?

  python eda_buzzer.py

Writes data/corpus/eda-buzzer/:
  report.md              tables the labelling decisions can be read from
  account-features.csv   one row per account with >= 3 messages (pseudonymous authorKey, no text)
  review-<segment>.csv   account samples per candidate segment, with a few of their texts, for manual judging

A buzzer is an account behaviour, not one message, so everything here is per account (authorKey) or per cluster.
Segments below are exploration rules, not labels: the review files exist to find out which of them are real.
"""

from collections import Counter, defaultdict
import csv
import json
import random
import statistics

import train_silver as silver

CORPUS = silver.CORPUS
OUT = CORPUS / "eda-buzzer"
MIN_MESSAGES = 3
SEED = 20261014
SEGMENTS = {
    "judol-spammer": "has JUDOL_PROMO messages (model-v3, score >= 0.9)",
    "copypaste-campaign": ">= 50% of its messages sit in a cluster of >= 10 different accounts (and >= 3 messages)",
    "burst": ">= 10 messages inside 5 minutes",
    "heavy-organic": ">= 20 messages, duplicates < 10%, no coordinated-cluster messages (control group)",
}


def quantiles(values, points=(0.5, 0.9, 0.99)):
    if not values:
        return "-"
    values = sorted(values)
    return " / ".join(f"{values[min(len(values) - 1, int(p * len(values)))]:.2f}".rstrip("0").rstrip(".") for p in points)


def pct(part, whole):
    return f"{100 * part / whole:.1f}%" if whole else "-"


def load_labels():
    promo, toxic, sara, templat = set(), set(), set(), set()
    with (CORPUS / "labels-v3.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if '"NONE"' in line[:120] and "JUDOL" not in line:
                continue
            record = json.loads(line)
            labels = record["labels"]
            if "JUDOL_PROMO" in labels:
                promo.add(record["message_id"])
            if "TOXIC" in labels:
                toxic.add(record["message_id"])
            if "SARA" in labels:
                sara.add(record["message_id"])
    return promo, toxic, sara


def main():
    OUT.mkdir(exist_ok=True)
    promo, toxic, sara = load_labels()

    features = {}
    with (CORPUS / "accounts.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            features[row["authorKey"]] = row

    acc = defaultdict(lambda: Counter())
    platform_of = {}
    texts = defaultdict(list)
    wanted = {k for k, f in features.items() if f["messages"] >= MIN_MESSAGES}
    random.seed(SEED)
    with (CORPUS / "messages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            message = json.loads(line)
            key = message.get("author_key")
            if not key:
                continue
            counts = acc[key]
            counts["n"] += 1
            platform_of[key] = message["platform"]
            if (message.get("cluster_size") or 1) >= 2:
                counts["in_cluster"] += 1
            if (message.get("cluster_authors") or 1) >= 10:
                counts["coord"] += 1
            if message["id"] in promo:
                counts["promo"] += 1
            if message["id"] in toxic:
                counts["toxic"] += 1
            if message["id"] in sara:
                counts["sara"] += 1
            if key in wanted and len(texts[key]) < 40:
                texts[key].append(message["text"] or "")

    rows = []
    for key in wanted:
        f, c = features[key], acc[key]
        n = c["n"] or f["messages"]
        rows.append({
            "authorKey": key, "platform": platform_of.get(key, (f["platforms"] or ["?"])[0]), "messages": n, "threads": f["threads"],
            "max_burst_5min": f["max_burst_5min"], "hour_entropy": f["hour_entropy"], "duplicate_ratio": f["duplicate_ratio"],
            "url_ratio": f["url_ratio"], "reply_ratio": f["reply_ratio"], "gambling_ratio": f["gambling_lexicon_ratio"],
            "cluster_share": round(c["in_cluster"] / n, 3), "coord_share": round(c["coord"] / n, 3),
            "promo": c["promo"], "toxic_share": round(c["toxic"] / n, 3), "sara": c["sara"],
        })

    def segment(r):
        out = []
        if r["promo"] >= 1:
            out.append("judol-spammer")
        if r["coord_share"] >= 0.5:
            out.append("copypaste-campaign")
        if (r["max_burst_5min"] or 0) >= 10:
            out.append("burst")
        if r["messages"] >= 20 and r["duplicate_ratio"] < 0.1 and r["coord_share"] == 0:
            out.append("heavy-organic")
        return out

    for r in rows:
        r["segments"] = "|".join(segment(r))
    with (OUT / "account-features.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# EDA buzzer", ""]
    total_accounts = len(features)
    all_n = Counter()
    for k, f in features.items():
        all_n[min(f["messages"], 21)] += 1
    lines += ["## 1. Seberapa banyak akun yang bisa dinilai?", "",
              f"Akun unik: **{total_accounts:,}**. Akun dengan >= {MIN_MESSAGES} pesan (cukup untuk melihat perilaku): **{len(rows):,}** "
              f"({pct(len(rows), total_accounts)}).", "",
              "| Pesan per akun | Akun | Porsi |", "|---|---|---|"]
    for lo, hi, name in ((1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 10 ** 9, ">= 20")):
        count = sum(v for k, v in all_n.items() if lo <= k <= hi) if hi < 21 else sum(1 for f in features.values() if f["messages"] >= lo)
        lines.append(f"| {name} | {count:,} | {pct(count, total_accounts)} |")

    lines += ["", "## 2. Per platform (akun >= 3 pesan)", "",
              "| Platform | Akun | median pesan | burst 5 menit (p50/p90/p99) | entropi jam (p50/p10) | duplikat (p50/p90) | cluster share >= 0,5 | coord share >= 0,5 |",
              "|---|---|---|---|---|---|---|---|"]
    by_platform = defaultdict(list)
    for r in rows:
        by_platform[r["platform"]].append(r)
    for platform, group in sorted(by_platform.items(), key=lambda x: -len(x[1])):
        bursts = [r["max_burst_5min"] for r in group if r["max_burst_5min"] is not None]
        ent = [r["hour_entropy"] for r in group if r["hour_entropy"] is not None]
        lines.append(f"| {platform} | {len(group):,} | {statistics.median(r['messages'] for r in group):.0f} | {quantiles(bursts)} | "
                     f"{quantiles(ent, (0.5, 0.1))} | {quantiles([r['duplicate_ratio'] for r in group], (0.5, 0.9))} | "
                     f"{pct(sum(1 for r in group if r['cluster_share'] >= 0.5), len(group))} | "
                     f"{pct(sum(1 for r in group if r['coord_share'] >= 0.5), len(group))} |")

    lines += ["", "Catatan: `burst` dan `entropi jam` hanya ada untuk akun dengan stempel waktu yang cukup presisi "
              f"(terisi untuk {sum(1 for r in rows if r['max_burst_5min'] is not None):,} dari {len(rows):,} akun). "
              "YouTube komentar umumnya hanya bertanggal kasar, jadi sinyal waktu lemah di sana.", ""]

    lines += ["## 3. Segmen kandidat (aturan eksplorasi, bukan label)", "", "| Segmen | Aturan | Akun | per platform |", "|---|---|---|---|"]
    members = defaultdict(list)
    for r in rows:
        for s in r["segments"].split("|"):
            if s:
                members[s].append(r)
    for name, rule in SEGMENTS.items():
        group = members[name]
        per = Counter(r["platform"] for r in group)
        lines.append(f"| {name} | {rule} | {len(group):,} | {dict(per.most_common())} |")
    lines += ["", "Tumpang tindih antar segmen (jumlah akun yang masuk keduanya):", "", "| | " + " | ".join(SEGMENTS) + " |", "|---|" + "---|" * len(SEGMENTS)]
    for a in SEGMENTS:
        sets_a = {r["authorKey"] for r in members[a]}
        lines.append(f"| {a} | " + " | ".join(str(len(sets_a & {r['authorKey'] for r in members[b]})) for b in SEGMENTS) + " |")

    lines += ["", "## 4. Perbandingan fitur antar segmen (median)", "",
              "| Segmen | pesan | threads | duplikat | url | gambling | toksik | SARA>0 |", "|---|---|---|---|---|---|---|---|"]
    for name in SEGMENTS:
        g = members[name]
        if not g:
            continue
        med = lambda k: statistics.median(r[k] for r in g)
        lines.append(f"| {name} | {med('messages'):.0f} | {med('threads'):.0f} | {med('duplicate_ratio'):.2f} | {med('url_ratio'):.2f} | "
                     f"{med('gambling_ratio'):.2f} | {med('toxic_share'):.2f} | {pct(sum(1 for r in g if r['sara']), len(g))} |")

    clusters = [json.loads(line) for line in (CORPUS / "clusters.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    lines += ["", "## 5. Klaster teks (narasi yang diposting banyak kali)", "",
              f"Total klaster: **{len(clusters):,}**. Klaster dengan >= 10 akun berbeda: **{sum(1 for c in clusters if c['authors'] >= 10):,}**; "
              f">= 100 akun: **{sum(1 for c in clusters if c['authors'] >= 100):,}**.", "",
              "| Platform | Klaster >= 10 akun | median akun | median rentang (menit) |", "|---|---|---|---|"]
    big = defaultdict(list)
    for c in clusters:
        if c["authors"] >= 10:
            big[",".join(c["platforms"])].append(c)
    for platform, group in sorted(big.items(), key=lambda x: -len(x[1]))[:8]:
        lines.append(f"| {platform} | {len(group):,} | {statistics.median(c['authors'] for c in group):.0f} | {statistics.median(c['span_minutes'] for c in group):.0f} |")
    lines += ["", "20 klaster terbesar menurut jumlah akun (untuk memilih contoh narasi yang perlu dinilai):", "",
              "| Akun | Pesan | Platform | Rentang (menit) | akun muda | Teks contoh |", "|---|---|---|---|---|---|"]
    for c in sorted(clusters, key=lambda c: -c["authors"])[:20]:
        sample = (c["sample_text"] or "").replace("|", "/").replace("\n", " ")[:90]
        young = "-" if c.get("young_author_share") is None else f"{c['young_author_share']:.0%}"
        lines.append(f"| {c['authors']} | {c['size']} | {','.join(c['platforms'])} | {c['span_minutes']:.0f} | {young} | {sample} |")

    for name in SEGMENTS:
        group = members[name]
        random.shuffle(group)
        with (OUT / f"review-{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["authorKey", "platform", "messages", "coord_share", "duplicate_ratio", "max_burst_5min", "sample_texts", "buzzer?"])
            for r in group[:60]:
                sample = " || ".join(t.replace("\n", " ")[:90] for t in texts[r["authorKey"]][:4])
                writer.writerow([r["authorKey"], r["platform"], r["messages"], r["coord_share"], r["duplicate_ratio"], r["max_burst_5min"], sample, ""])

    lines += ["", "## 6. Langkah berikutnya", "",
              "1. Nilai `review-*.csv` (60 akun per segmen, kolom `buzzer?`): inilah ground truth akun pertama.",
              "2. Dari penilaian itu, lihat aturan mana yang memisahkan buzzer dari akun organik; buang atau ubah ambang yang tidak.",
              "3. Setelah aturan terbukti, baru dibuat label akun (mis. BUZZER_KOMERSIAL, BUZZER_POLITIK, SPAM, ORGANIK).", ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"report -> {OUT / 'report.md'}")


if __name__ == "__main__":
    main()
