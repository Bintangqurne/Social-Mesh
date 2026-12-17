#!/usr/bin/env python3
"""Draw the second-round account sample from train_buzzer.py's candidates (judged in the web app as "Ronde 2").

  python pick_buzzer_round2.py [--per-reason 100] [--force]

Reads  data/export/buzzer-eda/next-round-candidates.csv   reasons: skor tinggi, skor ragu, anggota komunitas
       data/export/buzzer-eda/accounts.csv                 the numbers shown next to the texts
       data/export/dataset-all/messages.csv.gz             the first four texts of each candidate
       data/export/buzzer-eda/annotation-sample*.csv, data/labels/buzzer.sqlite   accounts to leave out
Writes data/export/buzzer-eda/annotation-sample-round2.csv  same columns as round 1; sampled_from holds the reason

Round 1 was drawn before the network features existed, so it holds almost no accounts from a network community. This round
fills that gap (one account per community) and adds the accounts the first model ranks highest and is least sure about.
Accounts already in round 1, or judged by anyone, are left out. The same language and crypto filters as round 1 apply
(pick_buzzer_sample.out_of_scope). Like round 1, the file must not change once people start judging it.
"""

import argparse
import csv
from collections import Counter, defaultdict
import gzip
import random
import sqlite3

import buzzer_features
import pick_buzzer_sample as round1
import train_silver as silver

EDA = silver.PROJECT_ROOT / "data/export/buzzer-eda"
CANDIDATES = EDA / "next-round-candidates.csv"
SAMPLE = EDA / "annotation-sample-round2.csv"
DATABASE = silver.PROJECT_ROOT / "data/labels/buzzer.sqlite"
REASONS = {"anggota komunitas": "komunitas", "skor tinggi": "skor_tinggi", "skor ragu (dekat 0,5)": "skor_ragu"}
SEED = 20261214


def excluded_keys():
    keys = set()
    for path in EDA.glob("annotation-sample*.csv"):
        if path.name == SAMPLE.name:
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            keys |= {row["authorKey"] for row in csv.DictReader(stream)}
    if DATABASE.exists():
        with sqlite3.connect(f"file:{DATABASE.as_posix()}?mode=ro", uri=True) as db:
            keys |= {key for (key,) in db.execute("SELECT DISTINCT author_key FROM buzzer_labels")}
    return keys


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--per-reason", type=int, default=100)
    parser.add_argument("--force", action="store_true", help="overwrite an existing round-2 sample")
    args = parser.parse_args()
    if SAMPLE.exists() and not args.force:
        raise SystemExit(f"{SAMPLE} already exists. The sample must stay fixed while it is being judged; pass --force to redraw it.")
    if not CANDIDATES.exists():
        raise SystemExit(f"{CANDIDATES} missing: run train_buzzer.py first")

    skip = excluded_keys()
    candidates, order, left_out = {}, [], 0
    with CANDIDATES.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["authorKey"] in skip:
                left_out += 1
                continue
            if row["authorKey"] not in candidates:
                candidates[row["authorKey"]] = REASONS.get(row["reason"], row["reason"])
                order.append(row["authorKey"])

    numbers = {}
    with (EDA / "accounts.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["authorKey"] in candidates:
                numbers[row["authorKey"]] = row

    texts = defaultdict(list)
    csv.field_size_limit(10 ** 9)
    with gzip.open(silver.PROJECT_ROOT / "data/export/dataset-all/messages.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        key_at, text_at = header.index("authorKey"), header.index("text")
        for row in reader:
            key = row[key_at]
            if key in candidates and len(texts[key]) < 4:
                text = round1.MENTION.sub("@user", " ".join(row[text_at].split()))[:140]
                if text:
                    texts[key].append(text)

    kept, dropped, per_reason = [], Counter(), Counter()
    for key in order:
        reason = candidates[key]
        if per_reason[reason] >= args.per_reason or key not in numbers:
            continue
        why = round1.out_of_scope(texts[key]) if texts[key] else "tanpa teks"
        if why:
            dropped[(reason, why)] += 1
            continue
        per_reason[reason] += 1
        kept.append((reason, numbers[key]))
    random.seed(SEED)
    random.shuffle(kept)

    with SAMPLE.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["authorKey", "platform", "sampled_from", "messages", "coord_share", "duplicate_ratio", "max_burst_5min", "min_account_age_days",
                         "text_1", "text_2", "text_3", "text_4", "buzzer_label", "buzzer_type", "notes"])
        for reason, row in kept:
            shown = texts[row["authorKey"]] + [""] * (4 - len(texts[row["authorKey"]]))
            writer.writerow([row["authorKey"], row["platform"], reason, row["messages"], row["coord_share"], row["duplicate_ratio"],
                             row["max_burst_5min"], row["min_account_age_days"], *shown, "", "", ""])
    print(f"{len(kept)} accounts -> {SAMPLE}")
    print("per reason:", dict(per_reason))
    print("per platform:", dict(Counter(row["platform"] for _, row in kept).most_common()))
    print(f"left out because already sampled or judged: {left_out}")
    print("dropped by the language/crypto filter:", {f"{reason}/{why}": n for (reason, why), n in sorted(dropped.items())})
    if (EDA / "account-extra.csv").exists():
        buzzer_features.cut_annotation_extra(EDA)
        print("annotation-extra.csv refreshed for every round")
    else:
        print("account-extra.csv missing: run buzzer_features.py so the web app can show the account and network numbers")


if __name__ == "__main__":
    main()
