#!/usr/bin/env python3
"""Package the judol training data (data/export/judol-train/) for kaggle/train_judol.py and the judol_* analysis scripts.

  python export_judol_train.py

Reads  data/export/dataset-all/messages.csv.gz           rows with judged_labels (AI-assisted, judged one by one)
       data/labels/human.sqlite                           labels set in the web app (/labeling); they override judged_labels
       data/export/judol-promo/judol-promo-model.jsonl    model positives that were re-read; optional extra, train only
Writes data/export/judol-train/
  judged.csv   id, platform, source_type, text, judol_promo, judol_diskusi, judol_partisipasi, label_source, cluster_size, split
  silver.csv   same columns, split is always "train", label_source "silver"
  README.md

Split (80/10/10) follows a *skeleton* of the text: lower case, digits, URLs, mentions and punctuation removed, repeated letters
collapsed. "GAJAH138 gacor bosku" and "gajah77 gacor bos" share a skeleton far more often than an exact key, so one advert
campaign does not sit in train and test at once. Standard library only.
"""

import csv
from collections import Counter
import gzip
import hashlib
import json
import re
import sqlite3
import unicodedata
import zlib

import train_silver as silver

ROOT = silver.PROJECT_ROOT
EXPORT = ROOT / "data/export"
OUT = EXPORT / "judol-train"
HUMAN = ROOT / "data/labels/human.sqlite"
TARGETS = ("JUDOL_PROMO", "JUDOL_DISKUSI", "JUDOL_PARTISIPASI")
MENTION = re.compile(r"@[\w.]+")
URL = re.compile(r"https?://\S+|www\.\S+")
TRAILING_COMMA = re.compile(r",\s*}\s*$")
COLUMNS = ["id", "platform", "source_type", "text", "judol_promo", "judol_diskusi", "judol_partisipasi", "label_source",
           "cluster_size", "split"]


def skeleton(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = URL.sub(" ", MENTION.sub(" ", text))
    text = re.sub(r"[^a-z]+", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)  # "gacoorrr" and "gacor" alike
    return " ".join(text.split())[:80]


def split_of(key):
    bucket = zlib.crc32(key.encode("utf-8")) % 10
    return "test" if bucket == 0 else "val" if bucket == 1 else "train"


def human_labels():
    if not HUMAN.exists():
        return {}
    connection = sqlite3.connect(f"file:{HUMAN.as_posix()}?mode=ro", uri=True)
    rows = connection.execute("SELECT message_id, labels FROM human_labels").fetchall()
    connection.close()
    return {message_id: set(labels.split("|")) for message_id, labels in rows}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(10 ** 9)
    human = human_labels()
    counts, held_out, seen, changes = Counter(), set(), set(), Counter()
    with gzip.open(EXPORT / "dataset-all" / "messages.csv.gz", "rt", encoding="utf-8", newline="") as source, \
            (OUT / "judged.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(COLUMNS)
        for row in csv.DictReader(source):
            message_id = row["message_id"]
            if message_id in human:
                labels, origin = human[message_id], "human"
                before = set(row["judged_labels"].split("|")) & set(TARGETS) if row["judged_labels"] else None
                changes["human_new" if before is None else "human_same" if before == labels & set(TARGETS) else "human_changed"] += 1
            elif row["judged_labels"]:
                labels, origin = set(row["judged_labels"].split("|")), "ai"
            else:
                continue
            text = MENTION.sub("@user", row["text"]).strip()
            if "UNCERTAIN" in labels or not text:
                counts["dropped_uncertain_or_empty"] += 1
                continue
            key = skeleton(text) or text
            split = split_of(key)
            if split != "train":
                held_out.add(key)
            seen.add(key)
            flags = [int(name in labels) for name in TARGETS]
            writer.writerow([hashlib.sha256(message_id.encode()).hexdigest()[:12], row["platform"], row["source_type"], text, *flags,
                             origin, row["cluster_size"] or 1, split])
            counts[(split, "rows")] += 1
            counts[(split, origin)] += 1
            for name, flag in zip(TARGETS, flags):
                counts[(split, name)] += flag

    silver_rows, dropped = 0, 0
    with (EXPORT / "judol-promo" / "judol-promo-model.jsonl").open(encoding="utf-8") as source, \
            (OUT / "silver.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(COLUMNS)
        for line in source:
            record = json.loads(TRAILING_COMMA.sub("}", line))  # tolerate a hand-edited file that ends its records with ", }"
            text = MENTION.sub("@user", record["text"]).strip()
            key = skeleton(text) or text
            if not text or key in held_out or split_of(key) != "train" or key in seen:
                dropped += 1  # already judged, or its text belongs to val/test
                continue
            seen.add(key)
            writer.writerow([record["id"], record["platform"], "", text, 1, 0, 0, "silver", 1, "train"])
            silver_rows += 1

    lines = ["# judol-train: data latih deteksi judol", "",
             "Dipakai oleh `kaggle/train_judol.py` dan skrip `analysis/judol_*.py`. Target multi-label: `judol_promo`, `judol_diskusi`, "
             "`judol_partisipasi`.", "",
             "| Berkas | Isi |", "|---|---|",
             "| `judged.csv` | semua pesan yang dinilai satu per satu; baris tanpa label judol adalah contoh negatif |",
             f"| `silver.csv` | {silver_rows:,} teks promo judol dari tebakan model yang sudah dibaca ulang; hanya untuk train |",
             "", "| Split | Baris | dicek manusia | PROMO | DISKUSI | PARTISIPASI |", "|---|---|---|---|---|---|"]
    for split in ("train", "val", "test"):
        lines.append(f"| {split} | {counts[(split, 'rows')]:,} | {counts[(split, 'human')]:,} | "
                     + " | ".join(f"{counts[(split, name)]:,}" for name in TARGETS) + " |")
    lines += ["", f"Label manusia (web app): {sum(changes.values()):,} baris; sama dengan label AI {changes['human_same']:,}, "
              f"diubah {changes['human_changed']:,}, baru {changes['human_new']:,}.", "",
              "- Split mengikuti *kerangka* teks (huruf kecil, tanpa angka, URL, mention, tanda baca): satu kampanye iklan tidak "
              "ada di train dan test sekaligus.",
              "- `label_source`: `human` = dicek di web app (menimpa label AI), `ai` = dinilai dengan bantuan AI, `silver` = tebakan model.",
              "- Label manusia sebagian besar menerima saran AI di form (tombol A), jadi bukan penilaian yang independen.",
              "- @mention diganti `@user`; `id` adalah hash, bukan ID platform.", ""]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print({f"{s}:{k}" if isinstance(s, str) and k else s: v for (s, k), v in sorted((k if isinstance(k, tuple) else (k, ""), v)
                                                                                  for k, v in counts.items())})
    print("human:", dict(changes))
    print(f"silver: {silver_rows:,} kept, {dropped:,} dropped -> {OUT}")


if __name__ == "__main__":
    main()
