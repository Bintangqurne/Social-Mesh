#!/usr/bin/env python3
"""Draw an independent gold test set: accounts no annotator has seen, to be judged blind by two people.

  python pick_buzzer_testset.py [--per-stratum 50] [--force]

Reads  data/export/buzzer-eda/buzzer-scores.csv            model scores (train_buzzer.py), X only
       data/export/buzzer-eda/annotation-sample*.csv       accounts already judged: excluded
       data/export/buzzer-eda/account-extra.csv            profile numbers
       data/export/dataset-all/messages.csv.gz             texts
Writes data/export/buzzer-eda/gold-test/gold-test-A.csv    for annotator A: profile numbers, up to 10 texts, empty label columns
       data/export/buzzer-eda/gold-test/gold-test-B.csv    the same accounts, same order, for annotator B
       data/export/buzzer-eda/gold-test/gold-test-key.csv  score and stratum per account: do not show the annotators

The accounts are drawn evenly from three score strata (high >= 0.7, middle 0.3-0.7, low < 0.3), at most two per network
community, and shuffled so the order says nothing about the score. The annotator files leave out the score and the coordination
numbers the model leans on (repeated text, shared text, bursts), so the labels do not echo the model's own inputs.
"""

import argparse
import csv
import gzip
import random

import buzzer_features
import pick_buzzer_sample as round1
import train_silver as silver

EDA = silver.PROJECT_ROOT / "data/export/buzzer-eda"
OUT = EDA / "gold-test"
SEED = 20261214
STRATA = (("tinggi", 0.7, 1.01), ("menengah", 0.3, 0.7), ("rendah", 0.0, 0.3))
PROFILE = ["followers", "following", "posts_count", "account_age_days", "is_verified", "has_default_avatar", "has_bio"]
PER_ACCOUNT = 10
LIMIT = 200
MIN_MESSAGES = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--per-stratum", type=int, default=50)
    parser.add_argument("--force", action="store_true", help="overwrite an existing gold test set (only before anyone judged it)")
    args = parser.parse_args()
    if (OUT / "gold-test-key.csv").exists() and not args.force:
        raise SystemExit(f"{OUT} already exists; people may be judging it. Pass --force only if nobody has started.")

    seen = set()
    for path in buzzer_features.sample_files(EDA):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            seen |= {row["authorKey"] for row in csv.DictReader(stream)}

    with (EDA / "buzzer-scores.csv").open(encoding="utf-8", newline="") as stream:
        pool = [row for row in csv.DictReader(stream)
                if row["authorKey"] not in seen and not row["verdict"] and int(row["messages"]) >= MIN_MESSAGES]

    rng = random.Random(SEED)
    rng.shuffle(pool)
    picked, per_community = [], {}
    for name, low, high in STRATA:
        count = 0
        for row in pool:
            if count == args.per_stratum:
                break
            if not low <= float(row["buzzer_score"]) < high:
                continue
            community = row["community_id"]
            if community and per_community.get(community, 0) >= 2:
                continue
            per_community[community] = per_community.get(community, 0) + 1
            picked.append({**row, "stratum": name})
            count += 1
        if count < args.per_stratum:
            print(f"only {count} accounts in stratum {name}")
    rng.shuffle(picked)
    wanted = {row["authorKey"] for row in picked}

    profile = {}
    with (EDA / "account-extra.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["authorKey"] in wanted:
                profile[row["authorKey"]] = row

    texts = {key: [] for key in wanted}
    csv.field_size_limit(10 ** 9)
    with gzip.open(silver.PROJECT_ROOT / "data/export/dataset-all/messages.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        at = {name: header.index(name) for name in ("authorKey", "text", "created_at", "time_precision")}
        for row in reader:
            key = row[at["authorKey"]]
            if key in wanted and len(texts[key]) < PER_ACCOUNT:
                text = round1.MENTION.sub("@user", " ".join(row[at["text"]].split()))[:LIMIT]
                if text:
                    created = row[at["created_at"]]
                    shown = created[:10] if row[at["time_precision"]] == "coarse" else created[:16].replace("T", " ")
                    texts[key].append(f"{shown} | {text}")

    OUT.mkdir(parents=True, exist_ok=True)
    header = ["no", "authorKey", "messages", *PROFILE, *[f"text_{i}" for i in range(1, PER_ACCOUNT + 1)],
              "buzzer_label", "buzzer_type", "notes"]
    for part in ("A", "B"):
        with (OUT / f"gold-test-{part}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for number, row in enumerate(picked, 1):
                key = row["authorKey"]
                shown = texts[key] + [""] * (PER_ACCOUNT - len(texts[key]))
                writer.writerow([number, key, row["messages"], *[profile.get(key, {}).get(c, "") for c in PROFILE], *shown, "", "", ""])
    with (OUT / "gold-test-key.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["no", "authorKey", "stratum", "buzzer_score", "community_id"])
        for number, row in enumerate(picked, 1):
            writer.writerow([number, row["authorKey"], row["stratum"], row["buzzer_score"], row["community_id"]])
    counts = {name: sum(row["stratum"] == name for row in picked) for name, _, _ in STRATA}
    print(f"{len(picked)} accounts {counts}, {sum(len(t) for t in texts.values())} texts -> {OUT}")


if __name__ == "__main__":
    main()
