#!/usr/bin/env python3
"""Up to ten texts per sampled account, for the web app (more context than the four in the sample files).

  python export_annotation_texts.py [--per-account 10]

Reads  data/export/buzzer-eda/annotation-sample.csv and annotation-sample-round*.csv   which accounts
       data/export/dataset-all/messages.csv.gz                                         their texts, in the same order the
                                                                                       samples took their first four from
Writes data/export/buzzer-eda/annotation-texts.csv   authorKey, position, created_at, platform, text   (@mentions masked)

The sample files themselves are not touched: people are judging them. The web app still shows round-1 shared accounts with
their original four texts, so both annotators judge those on the same evidence.
"""

import argparse
import csv
from collections import defaultdict
import gzip

import buzzer_features
import pick_buzzer_sample as round1
import train_silver as silver

EDA = silver.PROJECT_ROOT / "data/export/buzzer-eda"
OUT = EDA / "annotation-texts.csv"
LIMIT = 200


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--per-account", type=int, default=10)
    args = parser.parse_args()

    wanted = set()
    for path in buzzer_features.sample_files(EDA):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            wanted |= {row["authorKey"] for row in csv.DictReader(stream)}

    texts = defaultdict(list)
    csv.field_size_limit(10 ** 9)
    with gzip.open(silver.PROJECT_ROOT / "data/export/dataset-all/messages.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        at = {name: header.index(name) for name in ("authorKey", "text", "created_at", "time_precision", "platform")}
        for row in reader:
            key = row[at["authorKey"]]
            if key in wanted and len(texts[key]) < args.per_account:
                text = round1.MENTION.sub("@user", " ".join(row[at["text"]].split()))[:LIMIT]
                if text:
                    created = row[at["created_at"]]
                    shown = created[:10] if row[at["time_precision"]] == "coarse" else created[:16].replace("T", " ")
                    texts[key].append((shown, row[at["platform"]], text))

    with OUT.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["authorKey", "position", "created_at", "platform", "text"])
        for key in sorted(texts):
            for position, (created, platform, text) in enumerate(texts[key], 1):
                writer.writerow([key, position, created, platform, text])
    shown = [len(texts[key]) for key in wanted]
    print(f"{len(wanted)} accounts, {sum(shown)} texts (average {sum(shown) / max(len(shown), 1):.1f}) -> {OUT}")


if __name__ == "__main__":
    main()
