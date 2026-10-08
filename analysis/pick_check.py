#!/usr/bin/env python3
"""Draw a fresh check sample from a finished labelling (labels-v3.jsonl) for blind judging with audit_encoder.py.

  python pick_check.py [--labels labels-v3.jsonl] [--per-cell 12] [--none 50] [--name check3]

For each written label and each platform it takes --per-cell rows that carry the label; it also takes --none rows
per platform labelled NONE only, to see what the labelling misses. Rows already used for training or auditing are
skipped, so the sample is new to the model and to the earlier judgements. Judge with AUDIT_SET=<name>.
"""

import argparse
import csv
import json
import random

import audit_encoder as audit
import train_silver as silver

CORPUS = silver.CORPUS
LABELS = ("TOXIC", "SARA", "HUKUMAN_MATI", "JUDOL_PROMO", "TEMPLAT")
SEED = 20261012


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="labels-v3.jsonl")
    parser.add_argument("--per-cell", type=int, default=12)
    parser.add_argument("--none", type=int, default=50)
    parser.add_argument("--name", default="check3")
    args = parser.parse_args()

    used = set(audit.trained_ids())
    for path in audit.AUDIT.glob("*-sample.csv"):
        with path.open(encoding="utf-8", newline="") as stream:
            used |= {row["message_id"] for row in csv.DictReader(stream)}

    pools = {(p, s): [] for p in audit.PLATFORMS for s in (*LABELS, "NONE")}
    given = {}
    with (CORPUS / args.labels).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            message_id = record["message_id"]
            platform = audit.prefix(message_id)
            if platform not in audit.PLATFORMS or message_id in used:
                continue
            labels = record["labels"]
            for label in LABELS:
                if label in labels:
                    pools[(platform, label)].append(message_id)
            if labels == ["NONE"]:
                pools[(platform, "NONE")].append(message_id)
            given[message_id] = record

    random.seed(SEED)
    chosen = {}
    for (platform, stratum), pool in pools.items():
        want = args.none if stratum == "NONE" else args.per_cell
        # oversample: duplicate texts are trimmed below
        for message_id in random.sample(pool, min(len(pool), int(want * 1.7))):
            chosen.setdefault(message_id, (platform, stratum, want))
    print({f"{p}/{s}": len(v) for (p, s), v in pools.items() if len(v) < 5000})

    rows = {}
    with (CORPUS / "messages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if audit.message_id_of(line) in chosen:
                message = json.loads(line)
                rows[message["id"]] = message
    parents = {m["parent_id"] for m in rows.values() if m.get("parent_id")}
    parent_text = {}
    with (CORPUS / "messages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if audit.message_id_of(line) in parents:
                message = json.loads(line)
                parent_text[message["id"]] = message["text"]

    out, counts, copies = [], {}, {}
    for message_id, (platform, stratum, want) in chosen.items():
        message = rows.get(message_id)
        if not message or counts.get((platform, stratum), 0) >= want:
            continue
        key = (platform, " ".join((message["text"] or "").split())[:80].lower())
        if copies.get(key, 0) >= 1 and stratum != "TEMPLAT":
            continue  # one row per text, except the repeated-text label where copies are the point
        copies[key] = copies.get(key, 0) + 1
        counts[(platform, stratum)] = counts.get((platform, stratum), 0) + 1
        record = given[message_id]
        out.append({"message_id": message_id, "platform": platform, "source_type": message["source_type"], "stratum": stratum,
                    "text": message["text"] or "", "parent_text": parent_text.get(message.get("parent_id"), ""),
                    "cluster_size": message.get("cluster_size") or 1, "cluster_authors": message.get("cluster_authors") or 1,
                    "age": message.get("account_age_days_at_post") or "", "model_labels": "|".join(record["labels"]),
                    "model_scores": json.dumps(record.get("scores", {}))})
    random.shuffle(out)
    out.sort(key=lambda r: audit.PLATFORMS.index(r["platform"]))
    target = audit.AUDIT / f"{args.name}-sample.csv"
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=audit.COLUMNS)
        writer.writeheader()
        for index, row in enumerate(out):
            writer.writerow({"idx": index, **row})
    print(f"{len(out)} rows -> {target}")
    for platform in audit.PLATFORMS:
        print(" ", platform, {s: counts.get((platform, s), 0) for s in (*LABELS, "NONE")})


if __name__ == "__main__":
    main()
