#!/usr/bin/env python3
"""Draw a labelling round aimed at the labels the audit showed the models cannot yet tell apart.

  python pick_round.py [--labels KEKERASAN,TUDUHAN,SARA] [--per-cell 50] [--min-score 0.5] [--name round2]

For each label and platform it samples rows whose TF-IDF score for that label is at least --min-score: a mix of real
cases and the look-alikes the models confuse them with, which is what a new training row should teach. Rows already
labelled or audited are skipped. The sample is written for audit_encoder.py (AUDIT_SET=<name>) so the same blind
show/record flow applies. These rows are for training; their sampling odds are not tracked, so they are not used
to measure anything.
"""

import argparse
import csv
import json
import random

import audit_encoder as audit
import train_silver as silver

CORPUS = silver.CORPUS
SCORES = CORPUS / "scores-v2-tfidf.jsonl"
SCORE_LABELS = CORPUS / "scores-v2-labels.json"
SEED = 20261010


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="KEKERASAN,TUDUHAN,SARA")
    parser.add_argument("--per-cell", type=int, default=50)
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--name", default="round2")
    args = parser.parse_args()
    wanted = args.labels.split(",")
    names = json.loads(SCORE_LABELS.read_text(encoding="utf-8"))
    column = {label: names.index(label) for label in wanted}

    used = set(audit.trained_ids())
    for path in audit.AUDIT.glob("*-sample.csv"):
        with path.open(encoding="utf-8", newline="") as stream:
            used |= {row["message_id"] for row in csv.DictReader(stream)}

    pools = {(p, label): [] for p in audit.PLATFORMS for label in wanted}
    with SCORES.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            platform = audit.prefix(record["id"])
            if platform not in audit.PLATFORMS or record["id"] in used:
                continue
            for label, i in column.items():
                if record["s"][i] >= args.min_score:
                    pools[(platform, label)].append((record["id"], record["s"][i]))

    random.seed(SEED)
    chosen = {}
    for (platform, label), pool in pools.items():
        picked = random.sample(pool, min(len(pool), int(args.per_cell * 1.6)))  # oversample: duplicate texts are trimmed below
        print(f"  {platform:8s} {label:10s} pool {len(pool):>9,}")
        for message_id, score in picked:
            chosen.setdefault(message_id, (platform, label, score))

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
    for message_id, (platform, label, score) in chosen.items():
        message = rows.get(message_id)
        if not message or counts.get((platform, label), 0) >= args.per_cell:
            continue
        key = (platform, " ".join((message["text"] or "").split())[:80].lower())
        if copies.get(key, 0) >= 2:
            continue
        copies[key] = copies.get(key, 0) + 1
        counts[(platform, label)] = counts.get((platform, label), 0) + 1
        out.append({"message_id": message_id, "platform": platform, "source_type": message["source_type"], "stratum": label,
                    "text": message["text"] or "", "parent_text": parent_text.get(message.get("parent_id"), ""),
                    "cluster_size": message.get("cluster_size") or 1, "cluster_authors": message.get("cluster_authors") or 1,
                    "age": message.get("account_age_days_at_post") or "", "model_labels": "", "model_scores": json.dumps({label: round(score, 3)})})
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
        print(" ", platform, {label: counts.get((platform, label), 0) for label in wanted})


if __name__ == "__main__":
    main()
