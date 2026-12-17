#!/usr/bin/env python3
"""Build the two final datasets from the corpus and the model labels.

  python build_final_datasets.py [--labels labels-v3-full.jsonl]

  data/export/dataset-all/     EVERYTHING: every message with full text, all model labels, judged labels, account and cluster columns
      messages.csv.gz  accounts.csv  clusters.csv  README.md            (local / trusted team use: contains other people's comments)
  data/export/buzzer-eda/      ONLY what buzzer EDA needs: no text, pseudonymous ids, coarse times, four labels
      messages.csv.gz  accounts.csv  clusters.csv  annotation-sample.csv  platform-summary.json  README.md

Standard library only. Needs data/corpus/{messages,accounts,clusters}.jsonl, the labels file, labels-ai.jsonl + audit sets.
Rows with no model label (labels file does not cover them) get an empty model_labels and are counted in the README.
"""

import argparse
import csv
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import train_silver as silver

CORPUS = silver.CORPUS
EXPORT = silver.PROJECT_ROOT / "data/export"
MENTION = re.compile(r"@[\w.]+")
EDA_LABELS = ("JUDOL_PROMO", "TEMPLAT", "TOXIC", "SARA")
ACCOUNT_COLUMNS = ["messages", "threads", "active_span_days", "max_burst_5min", "median_gap_seconds", "gap_variation", "hour_entropy",
                   "duplicate_ratio", "reply_ratio", "url_ratio", "gambling_lexicon_ratio", "off_thread_ratio"]
SEGMENTS = ("judol_spammer", "copypaste_campaign", "burst", "heavy_organic")
SAMPLE_PER_SEGMENT = 150
SEED = 20261016


def short(value):
    return "" if value is None else value


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()[:12]


def mask(text, limit=140):
    return MENTION.sub("@user", " ".join((text or "").split()))[:limit]


def load_labels(path):
    labels = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            scores = record.get("scores")
            labels[record["message_id"]] = (sys.intern("|".join(record["labels"])), json.dumps(scores) if scores else "")
    return labels


def load_judged():
    judged = {}
    for path in (CORPUS / "labels-ai.jsonl", *sorted((CORPUS / "audit").glob("*-labels.jsonl"))):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                judged[record["message_id"]] = record["labels"]
    return judged


def load_verdicts():
    path = CORPUS / "audit" / "buzzer-labels.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        return {r["authorKey"]: (r.get("buzzer_label", ""), r.get("buzzer_type", "")) for r in csv.DictReader(stream)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="labels-v3-full.jsonl")
    parser.add_argument("--readme-only", action="store_true", help="rewrite the two README.md files from platform-summary.json; data files untouched")
    args = parser.parse_args()
    if args.readme_only:
        summary = json.loads((EXPORT / "buzzer-eda" / "platform-summary.json").read_text(encoding="utf-8"))
        write_readmes(summary, EXPORT / "dataset-all", EXPORT / "buzzer-eda")
        print("README.md rewritten in dataset-all and buzzer-eda")
        return
    labels_path = CORPUS / args.labels
    if not labels_path.exists():
        print(f"{args.labels} not found: using labels-v3.jsonl (new rows stay unlabelled)")
        labels_path = CORPUS / "labels-v3.jsonl"
    model, judged, verdicts = load_labels(labels_path), load_judged(), load_verdicts()

    accounts = {}
    with (CORPUS / "accounts.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            # a tuple per account (platform, then ACCOUNT_COLUMNS): 1.8 million dicts would not fit comfortably in memory
            accounts[row["authorKey"]] = ((row["platforms"] or [""])[0], *[row.get(c) for c in ACCOUNT_COLUMNS])
    clusters = {}
    for line in (CORPUS / "clusters.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            clusters[c["cluster_id"]] = c

    all_dir, eda_dir = EXPORT / "dataset-all", EXPORT / "buzzer-eda"
    all_dir.mkdir(parents=True, exist_ok=True)
    eda_dir.mkdir(parents=True, exist_ok=True)

    all_columns = ["message_id", "platform", "source_type", "thread_id", "parent_id", "authorKey", "created_at", "time_precision", "text", "lang",
                   "like_count", "reply_count", "account_age_days_at_post", "off_thread", "cluster_id", "cluster_size", "cluster_authors", "split",
                   "model_labels", "model_scores", "judged_labels"]
    eda_columns = ["msg", "platform", "source_type", "authorKey", "thread", "time", "time_precision", "account_age_days_at_post", "is_reply",
                   "cluster_id", "cluster_size", "cluster_authors", "labels"]

    col = {name: index + 1 for index, name in enumerate(ACCOUNT_COLUMNS)}
    no_account = ("",) + (None,) * len(ACCOUNT_COLUMNS)
    stats = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0, 0, None])  # n, in_cluster, coord, promo, templat, toxic, sara, hm, min_age
    first_texts = defaultdict(list)
    unlabelled, per_platform, eda_messages = Counter(), Counter(), 0
    with gzip.open(all_dir / "messages.csv.gz", "wt", encoding="utf-8", newline="") as all_file, \
            gzip.open(eda_dir / "messages.csv.gz", "wt", encoding="utf-8", newline="") as eda_file:
        all_writer, eda_writer = csv.writer(all_file), csv.writer(eda_file)
        all_writer.writerow(all_columns)
        eda_writer.writerow(eda_columns)
        with (CORPUS / "messages.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                m = json.loads(line)
                key = m.get("author_key")
                label_text, scores = model.get(m["id"], (None, ""))
                labels = label_text.split("|") if label_text else None
                if labels is None:
                    unlabelled[m["platform"]] += 1
                per_platform[m["platform"]] += 1
                text = " ".join((m.get("text") or "").split())
                all_writer.writerow([m["id"], m["platform"], m["source_type"], m.get("thread_id") or "", m.get("parent_id") or "", key or "",
                                     m.get("created_at") or "", m.get("time_precision") or "", text, m.get("lang") or "", short(m.get("like_count")),
                                     short(m.get("reply_count")), short(m.get("account_age_days_at_post")), int(bool(m.get("off_thread"))),
                                     m.get("cluster_id") or "", m.get("cluster_size") or 1, m.get("cluster_authors") or 1, m.get("split") or "",
                                     label_text or "", scores, "|".join(judged.get(m["id"], []))])
                if not key:
                    continue
                s = stats[key]
                s[0] += 1
                s[1] += (m.get("cluster_size") or 1) >= 2
                s[2] += (m.get("cluster_authors") or 1) >= 10
                if labels:
                    s[3] += "JUDOL_PROMO" in labels
                    s[4] += "TEMPLAT" in labels
                    s[5] += "TOXIC" in labels
                    s[6] += "SARA" in labels
                    s[7] += "HUKUMAN_MATI" in labels
                age = m.get("account_age_days_at_post")
                if age is not None and (s[8] is None or age < s[8]):
                    s[8] = age
                total = accounts.get(key, no_account)[col["messages"]] or 0
                if total >= 3 and len(first_texts[key]) < 4:
                    first_texts[key].append(mask(m.get("text")))
                if total >= 2:
                    precise = (m.get("time_precision") or "") != "coarse"
                    created = m.get("created_at") or ""
                    eda_writer.writerow([digest(m["id"]), m["platform"], m["source_type"], key, digest(m.get("thread_id") or ""),
                                         created[:16] if precise else created[:10], m.get("time_precision") or "", short(m.get("account_age_days_at_post")),
                                         int(bool(m.get("parent_id"))), m.get("cluster_id") or "", m.get("cluster_size") or 1, m.get("cluster_authors") or 1,
                                         "|".join(l for l in (labels or []) if l in EDA_LABELS)])
                    eda_messages += 1

    def segment(a, s):
        n = s[0]
        tags = []
        if s[3] >= 1:
            tags.append("judol_spammer")
        if n >= 3 and s[2] / n >= 0.5:
            tags.append("copypaste_campaign")
        if (a[col["max_burst_5min"]] or 0) >= 10:
            tags.append("burst")
        if n >= 20 and (a[col["duplicate_ratio"]] or 0) < 0.1 and s[2] == 0:
            tags.append("heavy_organic")
        return "|".join(tags)

    base = ["authorKey", "platform", *ACCOUNT_COLUMNS, "min_account_age_days", "cluster_share", "coord_share",
            "n_judol_promo", "n_templat", "n_toxic", "n_sara", "n_hukuman_mati", "candidate_segment", "buzzer_label", "buzzer_type"]
    eda_rows, sample_pool = 0, defaultdict(list)
    with (all_dir / "accounts.csv").open("w", encoding="utf-8", newline="") as all_file, \
            (eda_dir / "accounts.csv").open("w", encoding="utf-8", newline="") as eda_file:
        all_writer, eda_writer = csv.writer(all_file), csv.writer(eda_file)
        all_writer.writerow(base)
        eda_writer.writerow(base)
        for key, s in stats.items():
            a = accounts.get(key)
            if not a:
                continue
            n = s[0]
            row = [key, a[0], *[short(v) for v in a[1:]], short(s[8]), round(s[1] / n, 3), round(s[2] / n, 3),
                   s[3], s[4], s[5], s[6], s[7], segment(a, s), *verdicts.get(key, ("", ""))]
            all_writer.writerow(row)
            if n >= 2:
                eda_writer.writerow(row)
                eda_rows += 1
            if n >= 3:
                for tag in (row[-3].split("|") if row[-3] else ["none"]):
                    sample_pool[tag].append(row)

    cluster_columns = ["cluster_id", "messages", "accounts", "threads", "platforms", "first_seen", "span_minutes", "young_account_share", "sample_text"]
    with (all_dir / "clusters.csv").open("w", encoding="utf-8", newline="") as all_file, \
            (eda_dir / "clusters.csv").open("w", encoding="utf-8", newline="") as eda_file:
        all_writer, eda_writer = csv.writer(all_file), csv.writer(eda_file)
        all_writer.writerow(cluster_columns)
        eda_writer.writerow(cluster_columns)
        for c in clusters.values():
            base_row = [c["cluster_id"], c["size"], c["authors"], c["threads"], "|".join(c["platforms"]), c["first_seen"], c["span_minutes"],
                        short(c.get("young_author_share"))]
            all_writer.writerow([*base_row, " ".join((c["sample_text"] or "").split())])
            eda_writer.writerow([*base_row, mask(c["sample_text"])])  # every cluster: each cluster_id in messages must resolve here

    random.seed(SEED)
    sample, seen = [], set()
    for tag in (*SEGMENTS, "none"):
        group = sample_pool[tag]
        random.shuffle(group)
        taken = 0
        for row in group:
            if row[0] in seen:
                continue
            seen.add(row[0])
            sample.append((tag, row))
            taken += 1
            if taken >= SAMPLE_PER_SEGMENT:
                break
    random.shuffle(sample)
    sample_path = eda_dir / "annotation-sample.csv"
    if sample_path.exists():
        # People are judging this file (web app, /buzzer): a rebuild must never swap the accounts under them.
        # Redraw it on purpose with: python pick_buzzer_sample.py --force
        print(f"{sample_path.name} kept as it is")
        with sample_path.open(encoding="utf-8", newline="") as stream:
            sample = [(row["sampled_from"], row) for row in csv.DictReader(stream)]
    else:
        with sample_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["authorKey", "platform", "sampled_from", "messages", "coord_share", "duplicate_ratio", "max_burst_5min",
                             "min_account_age_days", "text_1", "text_2", "text_3", "text_4", "buzzer_label", "buzzer_type", "notes"])
            for tag, row in sample:
                texts = first_texts[row[0]] + [""] * (4 - len(first_texts[row[0]]))
                writer.writerow([row[0], row[1], tag, row[2], row[base.index("coord_share")], row[base.index("duplicate_ratio")],
                                 row[base.index("max_burst_5min")], row[base.index("min_account_age_days")], *texts, "", "", ""])

    singletons = Counter()
    for key, a in accounts.items():
        if a[col["messages"]] == 1:
            singletons[a[0] or "?"] += 1
    summary = {"messages_per_platform": dict(per_platform), "messages_without_model_label": dict(unlabelled), "accounts_total": len(accounts),
               "accounts_with_1_message_not_in_accounts_csv": dict(singletons), "accounts_in_buzzer_eda": eda_rows,
               "messages_in_buzzer_eda": eda_messages, "clusters_total": len(clusters),
               "clusters_in_buzzer_eda": len(clusters), "accounts_in_annotation_sample": len(sample)}
    (eda_dir / "platform-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_readmes(summary, all_dir, eda_dir)
    print(json.dumps(summary, indent=2))


def write_readmes(summary, all_dir, eda_dir):
    """The READMEs are written from platform-summary.json, so --readme-only can refresh them without rebuilding the data."""
    per_platform = summary["messages_per_platform"]
    numbers = {
        "messages": f"{sum(per_platform.values()):,}".replace(",", "."),
        "per_platform": ", ".join(f"{name} {count:,}".replace(",", ".") for name, count in per_platform.items()),
        "accounts_total": f"{summary['accounts_total']:,}".replace(",", "."),
        "eda_accounts": f"{summary['accounts_in_buzzer_eda']:,}".replace(",", "."),
        "eda_messages": f"{summary.get('messages_in_buzzer_eda', 0):,}".replace(",", "."),
        "singles": f"{sum(summary['accounts_with_1_message_not_in_accounts_csv'].values()):,}".replace(",", "."),
        "clusters_total": f"{summary.get('clusters_total', 0):,}".replace(",", "."),
        "eda_clusters": f"{summary.get('clusters_in_buzzer_eda', 0):,}".replace(",", "."),
        "sample": summary.get("accounts_in_annotation_sample", 750),
        "unlabelled": summary["messages_without_model_label"] or "tidak ada",
    }
    (all_dir / "README.md").write_text(README_ALL.format(**numbers), encoding="utf-8")
    (eda_dir / "README.md").write_text(README_EDA.format(**numbers), encoding="utf-8")


README_ALL = """# dataset-all: semua pesan, lengkap

Seluruh data yang terkumpul: {messages} pesan ({per_platform}) dari komentar YouTube, live chat YouTube, X, Threads, dan TikTok live,
dengan teks penuh dan semua label. Dipakai untuk pekerjaan apa pun di luar buzzer (judol, toksik, SARA, pelatihan model).

**Berisi komentar orang lain. Bagikan hanya ke orang yang ikut mengerjakan.** Tidak ada nama pengguna: `authorKey` adalah hash dengan salt rahasia
dan tidak bisa dibalik.

## Isi folder

| Berkas | Satu baris = | Jumlah baris |
|---|---|---|
| `messages.csv.gz` | satu pesan | {messages} |
| `accounts.csv` | satu akun | {accounts_total} |
| `clusters.csv` | satu teks yang diposting lebih dari sekali | {clusters_total} |

## Penjelasan tiap berkas

### `messages.csv.gz`: semua pesan

Tabel utama. Tiap baris adalah satu komentar, balasan, post, atau pesan live chat.

| Kolom | Arti |
|---|---|
| `message_id` | ID pesan, diawali nama platform (`youtube:`, `youtube-live:`, `x:`, `threads:`, `tiktok:`) |
| `platform`, `source_type` | platform dan jenis pesan (comment, reply, post, live_chat) |
| `thread_id`, `parent_id` | video atau post tempat pesan berada, dan pesan yang dibalas (kosong jika bukan balasan) |
| `authorKey` | akun penulis (hash); kunci ke `accounts.csv` |
| `created_at`, `time_precision` | waktu posting; `coarse` berarti hanya tanggal kasar (umumnya komentar YouTube) |
| `text`, `lang` | teks pesan apa adanya dan bahasanya bila terdeteksi |
| `like_count`, `reply_count` | interaksi saat data diambil |
| `account_age_days_at_post` | umur akun saat memposting (kosong jika platform tidak memberi) |
| `off_thread` | 1 jika balasan (X) ternyata milik percakapan lain, bukan post yang sedang dikumpulkan |
| `cluster_id`, `cluster_size`, `cluster_authors` | klaster teks berulang: teks ini diposting berapa kali dan oleh berapa akun; kunci ke `clusters.csv` |
| `split` | train, validation, atau test (pembagian tetap dari korpus) |
| `model_labels` | label tebakan model, dipisah `|` |
| `model_scores` | skor model untuk label yang lolos (JSON) |
| `judged_labels` | label hasil penilaian per baris; hanya ada di sebagian kecil pesan |

Tentang label:
- `model_labels` berisi JUDOL_PROMO, TOXIC, SARA, HUKUMAN_MATI, TEMPLAT, atau NONE. Ini tebakan model, bukan label manusia.
- `NONE` tidak berarti bersih. Model belum menulis KEKERASAN, TUDUHAN, SCAM, PORNO_SPAM, JUDOL_DISKUSI, dan JUDOL_PARTISIPASI,
  dan recall JUDOL_PROMO sekitar 55%.
- TEMPLAT bukan tebakan: artinya teks yang sama diposting >= 2 kali (`cluster_size` >= 2).
- `judged_labels` lebih bisa dipercaya tetapi sedikit. Jangan dicampur dengan `model_labels` dalam satu kolom.
- Pesan tanpa label model: {unlabelled}.

### `accounts.csv`: semua akun

Satu baris per akun, termasuk akun yang hanya punya 1 pesan. Kolomnya sama dengan `accounts.csv` di folder `buzzer-eda` (lihat README di sana
untuk arti tiap kolom): fitur perilaku, jumlah pesan per label, `candidate_segment`, dan `buzzer_label` yang masih kosong.

### `clusters.csv`: semua klaster teks

Satu baris per teks yang diposting lebih dari sekali, termasuk yang hanya diulang oleh satu akun. Teks yang sangat pendek
(kurang dari 3 kata dan kurang dari 15 karakter) tidak dihitung sebagai klaster. Kolom: `cluster_id`, `messages` (berapa kali diposting),
`accounts` (berapa akun berbeda), `threads`, `platforms`, `first_seen`, `span_minutes` (rentang waktu dari posting pertama sampai terakhir,
dihitung dari pesan yang waktunya presisi), `young_account_share` (porsi akun berumur < 30 hari, kosong jika umur akun tidak tersedia),
`sample_text` (teks contoh, apa adanya).

## Hubungan antar berkas

- `messages.authorKey` = `accounts.authorKey`
- `messages.cluster_id` = `clusters.cluster_id`
- Satu akun bisa ikut banyak klaster dan satu klaster berisi banyak akun. Hubungan itu dibaca lewat `messages.csv.gz`.
"""

README_EDA = """# buzzer-eda: data untuk EDA buzzer

Hanya yang dibutuhkan untuk mempelajari perilaku buzzer: akun, pola posting, dan teks yang diposting ramai-ramai. Sumbernya sama dengan `dataset-all`
({messages} pesan dari YouTube, live chat YouTube, X, Threads, dan TikTok live), tetapi dipangkas:

- tanpa teks pesan (teks hanya ada sebagai contoh di `clusters.csv` dan `annotation-sample.csv`, @mention diganti `@user`, dipotong 140 karakter);
- tanpa nama pengguna: `authorKey` adalah hash dengan salt rahasia, ID pesan dan thread di-hash lagi;
- waktu dipotong ke menit (jika presisi) atau ke hari (jika kasar);
- hanya akun dengan >= 2 pesan. {singles} akun dengan 1 pesan tidak dimasukkan karena perilakunya belum bisa dinilai.

**Belum ada label buzzer.** Kolom `buzzer_label` kosong sampai `annotation-sample.csv` dinilai.

## Isi folder

| Berkas | Satu baris = | Jumlah baris | Dipakai untuk |
|---|---|---|---|
| `accounts.csv` | satu akun | {eda_accounts} | tabel utama: analisis dan model per akun |
| `messages.csv.gz` | satu pesan | {eda_messages} | pola waktu, thread, dan siapa memposting klaster mana |
| `clusters.csv` | satu teks yang diposting lebih dari sekali | {eda_clusters} | mencari narasi atau kampanye terkoordinasi |
| `annotation-sample.csv` | satu akun pilihan | {sample} | dinilai manusia (judol / buzzer / normal): inilah ground truth akun |
| `platform-summary.json` | ringkasan | - | jumlah per platform dan akun yang tidak dimasukkan |
| `account-extra.csv` | satu akun | sama dengan `accounts.csv` | fitur akun, perilaku, dan jaringan tambahan (`analysis/buzzer_features.py`) |
| `annotation-extra.csv` | satu akun sampel | sama dengan sampel | kolom yang sama, hanya akun di `annotation-sample.csv` (dibaca aplikasi web) |
| `communities.csv` | satu komunitas akun | - | kelompok akun yang berulang kali aktif bersama |
| `buzzer-scores.csv`, `next-round-candidates.csv`, `buzzer-model-report.md` | - | - | keluaran `analysis/train_buzzer.py` |

## Penjelasan tiap berkas

### `accounts.csv`: siapa akunnya dan bagaimana perilakunya

Tabel utama. Buzzer adalah perilaku akun, bukan isi satu pesan, jadi sebagian besar EDA dimulai dari sini.

| Kolom | Arti |
|---|---|
| `authorKey` | ID akun (hash). Kunci ke `messages.csv.gz` dan `annotation-sample.csv` |
| `platform` | youtube, youtube-live, x, threads, atau tiktok |
| `messages`, `threads` | jumlah pesan, dan jumlah video atau post berbeda tempat akun berkomentar |
| `active_span_days` | jarak hari dari pesan pertama sampai terakhir |
| `max_burst_5min` | pesan terbanyak dalam 5 menit |
| `median_gap_seconds`, `gap_variation` | jeda antar pesan dan variasinya; jeda yang terlalu teratur mengarah ke otomasi |
| `hour_entropy` | sebaran jam aktif; rendah berarti aktif di jam yang sempit |
| `duplicate_ratio` | porsi pesan akun yang teksnya muncul lebih dari sekali di korpus (oleh siapa pun); nilainya sama dengan `cluster_share` |
| `reply_ratio`, `url_ratio` | porsi pesan berupa balasan, dan porsi pesan berisi tautan |
| `gambling_lexicon_ratio` | porsi pesan berisi kata judi |
| `off_thread_ratio` | porsi balasan akun (X) yang ternyata milik percakapan lain |
| `min_account_age_days` | umur akun termuda saat memposting |
| `cluster_share` | porsi pesan akun yang teksnya diposting >= 2 kali di korpus |
| `coord_share` | porsi pesan akun yang teksnya diposting oleh >= 10 akun berbeda |
| `n_judol_promo`, `n_templat`, `n_toxic`, `n_sara`, `n_hukuman_mati` | jumlah pesan akun per label model |
| `candidate_segment` | segmen kandidat dari aturan sederhana, dipisah `|`. Bukan label |
| `buzzer_label`, `buzzer_type` | kosong; terisi setelah penilaian |

Kolom waktu (`active_span_days`, `max_burst_5min`, `median_gap_seconds`, `gap_variation`, `hour_entropy`) kosong untuk akun yang waktunya kasar,
umumnya komentar YouTube. `min_account_age_days` kosong jika platform tidak memberi umur akun.

Aturan `candidate_segment`:
- `judol_spammer`: punya >= 1 pesan JUDOL_PROMO
- `copypaste_campaign`: >= 3 pesan dan >= 50% di antaranya masuk klaster >= 10 akun
- `burst`: >= 10 pesan dalam 5 menit
- `heavy_organic`: >= 20 pesan, duplikat < 10%, tanpa pesan di klaster >= 10 akun (kelompok pembanding)

### `messages.csv.gz`: pesan tanpa teks

Pesan dari akun di `accounts.csv`. Dipakai untuk hal yang tidak bisa dilihat dari ringkasan akun: kapan pesan diposting, di thread mana,
dan akun mana saja yang memposting teks yang sama.

| Kolom | Arti |
|---|---|
| `msg` | ID pesan (hash) |
| `platform`, `source_type` | platform dan jenis pesan (comment, reply, post, live_chat) |
| `authorKey` | akun penulis |
| `thread` | video atau post tempat pesan berada (hash) |
| `time`, `time_precision` | waktu posting, sampai menit atau sampai hari; `coarse` berarti hanya tanggal kasar |
| `account_age_days_at_post` | umur akun saat memposting |
| `is_reply` | 1 jika membalas pesan lain |
| `cluster_id`, `cluster_size`, `cluster_authors` | klaster teks berulang: diposting berapa kali dan oleh berapa akun |
| `labels` | label model untuk pesan ini: JUDOL_PROMO, TEMPLAT, TOXIC, SARA (kosong jika tidak ada) |

### `clusters.csv`: teks yang diposting beramai-ramai

Satu baris per teks yang sama (setelah dinormalkan: huruf kecil, spasi, dan sejenisnya) dan diposting lebih dari sekali, termasuk yang hanya diulang oleh satu akun
(kolom `accounts` menunjukkan berapa akun). Setiap `cluster_id` di `messages.csv.gz` ada di sini. Ini satu-satunya tempat narasi kampanye bisa dibaca.
Teks yang sangat pendek (kurang dari 3 kata dan kurang dari 15 karakter, misalnya "mantap") tidak dihitung sebagai klaster.

| Kolom | Arti |
|---|---|
| `cluster_id` | kunci ke `messages.csv.gz` |
| `messages`, `accounts`, `threads` | diposting berapa kali, oleh berapa akun, di berapa thread |
| `platforms` | platform tempat klaster muncul, dipisah `|` |
| `first_seen`, `span_minutes` | posting pertama dan rentang waktu sampai posting terakhir (dari pesan yang waktunya presisi); rentang pendek dengan banyak akun mengarah ke koordinasi |
| `young_account_share` | porsi akun berumur < 30 hari di klaster (kosong jika umur akun tidak tersedia) |
| `sample_text` | teks contoh, @mention diganti, dipotong 140 karakter |

### `annotation-sample.csv`: akun untuk dinilai

{sample} akun yang diambil dari `accounts.csv`: 150 per segmen kandidat ditambah 150 akun tanpa segmen sebagai pembanding. Hanya akun dengan >= 3 pesan.
Akun yang teksnya jelas bukan bahasa Indonesia atau jelas promosi crypto dibuang sebelum sampel diambil (`analysis/pick_buzzer_sample.py`).
Kolom `sampled_from` menunjukkan dari segmen mana akun diambil; saat menilai, kolom ini tidak ditampilkan supaya tidak mengarahkan penilai.

Tiap baris memuat beberapa fitur akun dan sampai 4 teks pertamanya (`text_1` sampai `text_4`). Penilaian dilakukan di aplikasi web (`web/`, halaman
`/buzzer`), bukan dengan mengisi berkas ini. Dua penilai masing-masing mendapat 325 akun sendiri dan 100 akun yang sama, untuk mengukur kesepakatan.
Pilihannya: `judol`, `buzzer`, `normal`, `buang` (bahasa asing atau crypto), dan `ragu`. Yang dinilai adalah akun, bukan satu pesan.

Berkas ini tidak ditimpa saat dataset dibangun ulang, supaya akun yang sedang dinilai tidak berganti.

### `platform-summary.json`

Jumlah pesan per platform, jumlah akun total, akun 1-pesan per platform yang tidak dimasukkan, dan jumlah baris tiap berkas.

### `account-extra.csv` dan `communities.csv`: akun dan jaringan

Dibuat oleh `analysis/buzzer_features.py` (`npm run corpus:buzzer-features`), bukan oleh pembangun dataset ini, jadi tidak ikut berubah
saat dataset dibangun ulang. Jalankan lagi setelah korpus berubah. Kunci: `authorKey`.

| Kolom | Arti |
|---|---|
| `followers`, `following`, `follow_ratio` | pengikut (subscriber di YouTube), yang diikuti, dan following / (followers + 1) |
| `posts_count`, `posts_per_day`, `account_age_days` | jumlah post seluruhnya, dibagi umur akun, dan umur akun saat data diambil |
| `is_verified`, `has_default_avatar`, `has_bio`, `bio_length`, `bio_has_url` | ciri profil (1/0) |
| `handle_digit_ratio`, `handle_trailing_digits`, `brand_like_name` | bentuk nama pengguna; `brand_like_name` adalah sinyal lemah |
| `top_thread_share` | porsi pesan akun di satu post atau video yang sama |
| `timed_replies`, `median_reply_seconds`, `fast_reply_share` | balasan yang waktu pesan induknya diketahui, median jedanya, dan porsi yang <= 2 menit |
| `longest_silence_days`, `burst_after_silence` | jeda terpanjang antar pesan, dan jumlah pesan dalam 7 hari setelah jeda >= 90 hari |
| `co_thread_partners`, `co_thread_max_shared` | akun lain yang membalas post yang sama dalam 5 menit di >= 3 post berbeda, dan jumlah post terbanyak dengan satu akun |
| `co_text_partners`, `co_text_max_shared` | akun lain yang memposting teks yang sama dalam 1 jam untuk >= 2 teks berbeda, dan jumlah teks terbanyak dengan satu akun |
| `community_id`, `community_size` | kelompok akun yang terhubung lewat dua hubungan di atas (kosong bila tidak terhubung) |
| `community_same_week_share`, `community_default_avatar_share`, `community_median_followers` | keseragaman komunitas: porsi akun dibuat di minggu yang sama, porsi avatar bawaan, median follower |

Kosong berarti platformnya tidak memberi data itu, bukan nol. Data profil hampir hanya ada untuk X (dan sebagian TikTok). Fitur waktu tidak memakai
live chat (penontonnya memang serentak) dan waktu kasar YouTube. `communities.csv` merangkum tiap komunitas: ukuran, platform, jumlah hubungan
per jenis, keseragaman, dan sampai 20 `authorKey` anggotanya.

## Hubungan antar berkas

- `accounts.authorKey` = `messages.authorKey` = `annotation-sample.authorKey`
- `messages.cluster_id` = `clusters.cluster_id`
- Satu akun bisa ikut banyak klaster dan satu klaster berisi banyak akun. Karena itu klaster tidak bisa dijadikan kolom akun begitu saja:
  hubungannya dibaca lewat `messages.csv.gz`.

## Urutan kerja yang disarankan

1. Nilai akun di `annotation-sample.csv` lewat aplikasi web, lalu gabungkan hasil dua penilai dengan `analysis/merge_buzzer_labels.py`.
2. Cocokkan hasil itu dengan fitur di `accounts.csv`: fitur mana yang memisahkan buzzer dari akun biasa.
3. Pakai `clusters.csv` dan `messages.csv.gz` untuk menjelaskan sumbernya (kampanye mana) dan menemukan akun yang terlewat.

## Keterbatasan

- Label pesan berasal dari model, bukan manusia. JUDOL_PROMO dan TOXIC cukup andal; SARA lemah.
- YouTube mendominasi jumlah akun, tetapi fitur waktunya paling miskin.
- `candidate_segment` adalah aturan eksplorasi. Belum diuji terhadap penilaian manusia.
- Sampel anotasi tidak diseimbangkan per platform, jadi sebagian besar berasal dari YouTube dan TikTok.
"""


if __name__ == "__main__":
    main()
