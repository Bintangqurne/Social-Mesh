#!/usr/bin/env python3
"""Draw a judol-focused sample of YouTube live chat for judging with audit_encoder.py (AUDIT_SET=live1).

  python pick_live.py [--top 450] [--random 250] [--name live1]

Rows already judged (labels-ai.jsonl, earlier audit sets) are skipped. The sample holds the live-chat rows with the
highest TF-IDF judol scores, rows with gambling words, and a random slice that shows what the other two miss.
"""

import argparse
import csv
import json
import random
import re

import audit_encoder as audit
import train_silver as silver

CORPUS = silver.CORPUS
JUDOL_COLUMNS = (2, 3, 4)  # JUDOL_DISKUSI, JUDOL_PARTISIPASI, JUDOL_PROMO in the v3 label order
WORDS = re.compile(r"slot|gacor|maxwin|\bjp\b|\bwd\b|depo|scatter|zeus|rtp|togel|judol|judi\b|rungkad|bandar|paito|macau|\bhk\b|sdy|situs", re.I)
SEED = 20261013


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=450)
    parser.add_argument("--random", type=int, default=250)
    parser.add_argument("--name", default="live1")
    args = parser.parse_args()

    used = {json.loads(line)["message_id"] for line in (CORPUS / "labels-ai.jsonl").open(encoding="utf-8")}
    for path in audit.AUDIT.glob("*-sample.csv"):
        with path.open(encoding="utf-8", newline="") as stream:
            used |= {row["message_id"] for row in csv.DictReader(stream)}

    score = {}
    with (CORPUS / "scores-v3-tfidf.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if '"youtube-live' in line[:60]:
                row = json.loads(line)
                score[row["id"]] = max(row["s"][i] for i in JUDOL_COLUMNS)

    rows = {}
    with (CORPUS / "messages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if '"platform": "youtube-live"' in line[:300]:
                message = json.loads(line)
                if message["id"] not in used:
                    rows[message["id"]] = message

    ranked = sorted(rows, key=lambda i: -score.get(i, 0))
    chosen = {}
    for message_id in ranked[:args.top]:
        chosen[message_id] = "SCORE"
    for message_id in ranked:
        if message_id not in chosen and WORDS.search(rows[message_id]["text"] or ""):
            chosen[message_id] = "WORDS"
    random.seed(SEED)
    rest = [i for i in rows if i not in chosen]
    for message_id in random.sample(rest, min(args.random, len(rest))):
        chosen[message_id] = "RANDOM"

    order = list(chosen)
    random.shuffle(order)
    target = audit.AUDIT / f"{args.name}-sample.csv"
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=audit.COLUMNS)
        writer.writeheader()
        for index, message_id in enumerate(order):
            message = rows[message_id]
            writer.writerow({"idx": index, "message_id": message_id, "platform": "youtube-live", "source_type": message["source_type"],
                             "stratum": chosen[message_id], "text": message["text"] or "", "parent_text": "",
                             "cluster_size": message.get("cluster_size") or 1, "cluster_authors": message.get("cluster_authors") or 1,
                             "age": "", "model_labels": "", "model_scores": json.dumps({"judol": round(score.get(message_id, 0), 3)})})
    counts = {s: sum(1 for v in chosen.values() if v == s) for s in ("SCORE", "WORDS", "RANDOM")}
    print(f"{len(order)} rows -> {target}  {counts}")


if __name__ == "__main__":
    main()
