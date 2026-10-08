#!/usr/bin/env python3
"""Blind audit of the encoder's labels: draw a sample per platform, judge it without seeing the model, compare.

  python audit_encoder.py make [--per-platform 1000]     sample -> data/corpus/audit/audit-sample.csv
  python audit_encoder.py show --platform x --start 0 --count 100
                                                         print rows WITHOUT the model's labels
  python audit_encoder.py record < lines                 tab-separated: row_index, labels[, note] -> audit-labels.jsonl
  python audit_encoder.py report                         agreement, precision per label, estimated recall

Sample per platform: ~58% random rows (to see what the model misses) and ~7% each from the rows the model tagged
TOXIC, TEMPLAT, KEKERASAN, JUDOL_PROMO and from the rows with a SARA or TUDUHAN score of at least 0.6 (labels that
are scored but not written yet). Rows already used for training are excluded, so the audit stays held out.
The judgements go to audit-labels.jsonl, never to labels-ai.jsonl.
"""

import argparse
import csv
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import sys

csv.field_size_limit(2**30)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # comments hold emoji; the Windows console defaults to cp1252

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS = PROJECT_ROOT / "data/corpus"
AUDIT = CORPUS / "audit"
SET = os.environ.get("AUDIT_SET", "audit")  # another set (e.g. round2) keeps its own sample and judgements
SAMPLE = AUDIT / f"{SET}-sample.csv"
JUDGED = AUDIT / f"{SET}-labels.jsonl"
ENCODER_FILES = [CORPUS / "labels-encoder.jsonl", CORPUS / "labels-encoder-youtube.jsonl"]
PLATFORMS = ["youtube", "x", "threads", "tiktok"]
STRATA = [("TOXIC", "written"), ("TEMPLAT", "written"), ("KEKERASAN", "written"), ("JUDOL_PROMO", "written"),
          ("SARA", "candidate"), ("TUDUHAN", "candidate")]
CANDIDATE_MIN = 0.6
SEED = 20261008
COLUMNS = ["idx", "message_id", "platform", "source_type", "stratum", "text", "parent_text", "cluster_size", "cluster_authors",
           "age", "model_labels", "model_scores"]
ALLOWED = {"JUDOL_PROMO", "JUDOL_DISKUSI", "JUDOL_PARTISIPASI", "SARA", "TOXIC", "KEKERASAN", "HUKUMAN_MATI", "SCAM", "PORNO_SPAM", "TUDUHAN",
           "TEMPLAT", "IKLAN", "NONE", "UNCERTAIN"}


def message_id_of(line):
    return line[8:line.index('"', 8)]  # lines start with {"id": "...": cheap to read without parsing the whole record


def prefix(message_id):
    return message_id.split(":")[0]


def trained_ids():
    ids = set()
    for line in (CORPUS / "labels-ai.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.add(json.loads(line)["message_id"])
    return ids


def make(args):
    random.seed(SEED)
    used = trained_ids()
    pools = {p: {"random": [], **{label: [] for label, _ in STRATA}} for p in PLATFORMS}
    info = {}
    for path in ENCODER_FILES:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                message_id = record["message_id"]
                platform = prefix(message_id)
                if platform not in pools or message_id in used:
                    continue
                pools[platform]["random"].append(message_id)
                for label, kind in STRATA:
                    hit = label in record["labels"] if kind == "written" else record.get("other_scores", {}).get(label, 0) >= CANDIDATE_MIN
                    if hit:
                        pools[platform][label].append(message_id)
                info[message_id] = (record["labels"], {**record.get("scores", {}), **{f"~{k}": v for k, v in record.get("other_scores", {}).items()}})
    quota_each = max(1, round(args.per_platform * 0.07))
    chosen = {}  # message_id -> (platform, stratum)
    for platform in PLATFORMS:
        want = {label: quota_each for label, _ in STRATA}
        want["random"] = args.per_platform - quota_each * len(STRATA)
        for stratum in [label for label, _ in STRATA] + ["random"]:
            pool = pools[platform][stratum]
            # oversample 1.6x: identical texts get trimmed below
            for message_id in random.sample(pool, min(len(pool), int(want[stratum] * 1.6))):
                chosen.setdefault(message_id, (platform, stratum, want[stratum]))
    rows = {}
    with (CORPUS / "messages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if message_id_of(line) in chosen:
                message = json.loads(line)
                rows[message["id"]] = message
    parents = {m["parent_id"] for m in rows.values() if m.get("parent_id")}
    parent_text = {}
    with (CORPUS / "messages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if message_id_of(line) in parents:
                message = json.loads(line)
                parent_text[message["id"]] = message["text"]
    out, counts, copies = [], Counter(), Counter()
    for message_id, (platform, stratum, quota) in chosen.items():
        message = rows.get(message_id)
        if not message or counts[(platform, stratum)] >= quota:
            continue
        key = (platform, " ".join((message["text"] or "").split())[:80].lower())
        if copies[key] >= 2:
            continue  # at most two copies of the same text per platform
        copies[key] += 1
        counts[(platform, stratum)] += 1
        labels, scores = info[message_id]
        out.append({"message_id": message_id, "platform": platform, "source_type": message["source_type"], "stratum": stratum,
                    "text": message["text"] or "", "parent_text": parent_text.get(message.get("parent_id"), ""),
                    "cluster_size": message.get("cluster_size") or 1, "cluster_authors": message.get("cluster_authors") or 1,
                    "age": message.get("account_age_days_at_post") or "", "model_labels": "|".join(labels),
                    "model_scores": json.dumps(scores)})
    random.shuffle(out)
    out.sort(key=lambda r: PLATFORMS.index(r["platform"]))  # grouped by platform, shuffled within it
    AUDIT.mkdir(parents=True, exist_ok=True)
    with SAMPLE.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for index, row in enumerate(out):
            writer.writerow({"idx": index, **row})
    print(f"{len(out)} rows -> {SAMPLE}")
    for platform in PLATFORMS:
        print(" ", platform, {s: counts[(platform, s)] for s in ["random"] + [l for l, _ in STRATA]})


def read_sample():
    with SAMPLE.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def judged():
    done = {}
    if JUDGED.exists():
        for line in JUDGED.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                done[item["message_id"]] = item
    return done


def clip(text, limit):
    return " ".join((text or "").split())[:limit]


def show(args):
    done = judged()
    shown = 0
    for row in read_sample():
        if row["platform"] != args.platform or row["message_id"] in done or int(row["idx"]) < args.start:
            continue
        crowd = f"x{row['cluster_size']}/{row['cluster_authors']}a" if int(row["cluster_size"]) > 1 else ""
        parent = f" || P: {clip(row['parent_text'], max(90, args.clip // 2))}" if row["parent_text"] else ""
        print(f"{row['idx']} | {row['source_type']} age={row['age'] or '-'} {crowd} | {clip(row['text'], args.clip)}{parent}")
        shown += 1
        if shown >= args.count:
            break
    print(f"-- {shown} shown", file=sys.stderr)


def record(_args):
    by_index = {int(r["idx"]): r for r in read_sample()}
    written = 0
    with JUDGED.open("a", encoding="utf-8") as stream:
        for line in sys.stdin.read().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            row = by_index[int(parts[0])]
            labels = sorted(set(parts[1].split("|")) - {""})
            if not labels or not set(labels) <= ALLOWED:
                sys.exit(f"bad labels on row {parts[0]}: {parts[1]}")
            item = {"message_id": row["message_id"], "labels": labels, "label_source": "audit-ai", "platform": row["platform"],
                    "stratum": row["stratum"]}
            if len(parts) > 2 and parts[2]:
                item["note"] = parts[2]
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            written += 1
    print(f"{written} judgement(s) recorded")


def report(_args):
    done = judged()
    rows = [r for r in read_sample() if r["message_id"] in done]
    print(f"{len(rows)} of {len(read_sample())} sample rows judged\n")
    for platform in PLATFORMS:
        mine = [r for r in rows if r["platform"] == platform]
        if not mine:
            continue
        print(f"== {platform}  ({len(mine)} judged)")
        random_rows = [r for r in mine if r["stratum"] == "random"]
        exact = sum(1 for r in random_rows if set(r["model_labels"].split("|")) == set(done[r["message_id"]]["labels"]))
        none_mine = sum(1 for r in random_rows if done[r["message_id"]]["labels"] == ["NONE"])
        none_both = sum(1 for r in random_rows if done[r["message_id"]]["labels"] == ["NONE"] and r["model_labels"] == "NONE")
        print(f"   random rows {len(random_rows)}: identical label set {exact / max(1, len(random_rows)):.0%}; "
              f"I say NONE {none_mine}, model also NONE {none_both}")
        print("   label         precision of model-tagged rows (stratum)      recall estimate (random rows)")
        for label, kind in STRATA:
            stratum = [r for r in mine if r["stratum"] == label]
            right = sum(1 for r in stratum if label in done[r["message_id"]]["labels"])
            precision = f"{right}/{len(stratum)} = {right / len(stratum):.0%}" if stratum else "-"
            truth = [r for r in random_rows if label in done[r["message_id"]]["labels"]]
            found = sum(1 for r in truth if label in r["model_labels"].split("|"))
            recall = f"{found}/{len(truth)}" + (f" = {found / len(truth):.0%}" if truth else "") if kind == "written" else "(not written)"
            print(f"   {label:13s} {precision:34s} {recall}")
        print()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("make").add_argument("--per-platform", type=int, default=1000)
    s = sub.add_parser("show")
    s.add_argument("--platform", required=True, choices=PLATFORMS + ["youtube-live"])
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--count", type=int, default=100)
    s.add_argument("--clip", type=int, default=600)
    sub.add_parser("record")
    sub.add_parser("report")
    args = parser.parse_args()
    {"make": make, "show": show, "record": record, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
