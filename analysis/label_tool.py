#!/usr/bin/env python3
"""Show unlabeled sample rows and record labels (see labeling-guide.md).

  show   [--count 60] [--split train] [--stratum NAME]   print the next unlabeled rows, mixed across strata
  apply  < lines                                         tab-separated: row_index, labels, confidence[, note]
  stats                                                  label counts so far
  check  [--count 100]                                   rows for a human to verify, drawn from every label

Labels go to data/corpus/labels-ai.jsonl (label_source "ai"). They are never merged into human labels.
"""

import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

from build_corpus import cluster_key

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS = PROJECT_ROOT / "data/corpus"
SAMPLE = CORPUS / "annotation-sample.csv"
LABELS = CORPUS / "labels-ai.jsonl"
ALLOWED = {"JUDOL_PROMO", "JUDOL_DISKUSI", "JUDOL_PARTISIPASI", "SARA", "TOXIC", "KEKERASAN", "HUKUMAN_MATI", "SCAM", "PORNO_SPAM", "TUDUHAN",
           "TEMPLAT", "IKLAN", "NONE", "UNCERTAIN"}
CONFIDENCE = {"high", "medium", "low"}
# Rarer strata first, so each batch includes the hard-to-find cases.
STRATUM_ORDER = ["target_kekerasan", "target_sara", "target_tuduhan", "target_toxic",
                 "contact_redirect", "gambling_lexicon", "off_thread", "repeated_by_many_accounts", "young_account"]


def rows():
    with SAMPLE.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def labeled():
    if not LABELS.exists():
        return {}
    done = {}
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            done[item["message_id"]] = item
    return done


def primary_stratum(row):
    names = row["strata"].split("|")
    for name in STRATUM_ORDER:
        if name in names:
            return name
    return "random"


def clip(text, limit):
    return " ".join((text or "").split())[:limit]


def row_key(row):
    """Rows sharing a key carry the same text, so one label serves them all."""
    key = cluster_key(row["text"])
    return (row["platform"], key) if key else None


def propagate():
    """Copy a label to every unlabeled row whose text is identical to an already labeled one."""
    data, done = rows(), labeled()
    known = {}
    for row in data:
        item = done.get(row["message_id"])
        key = row_key(row)
        if item and key and "UNCERTAIN" not in item["labels"] and key not in known:
            known[key] = (row["message_id"], item)
    written = 0
    with LABELS.open("a", encoding="utf-8") as stream:
        for row in data:
            key = row_key(row)
            if row["message_id"] in done or key not in known:
                continue
            source_id, item = known[key]
            record = {"message_id": row["message_id"], "labels": item["labels"], "confidence": item["confidence"],
                      "label_source": "ai", "propagated": True, "split": row["split"], "strata": row["strata"],
                      "note": f"teks identik dengan {source_id}"}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    return written


def show(args):
    propagated = propagate()
    if propagated:
        print(f"-- {propagated} identical-text row(s) labeled automatically", file=sys.stderr)
    done = labeled()
    buckets = defaultdict(list)
    copies = Counter()
    seen = set()
    for index, row in enumerate(rows()):
        item = done.get(row["message_id"])
        finished = item is not None and (not args.relabeled or item.get("view") == "full")
        if finished or (args.split and row["split"] != args.split):
            continue
        key = row_key(row)
        if key:
            copies[key] += 1
            if key in seen:
                continue  # one representative per identical text
            seen.add(key)
        stratum = primary_stratum(row)
        if args.stratum and stratum != args.stratum:
            continue
        buckets[stratum].append((index, row))
    order = [name for name in STRATUM_ORDER + ["random"] if buckets[name]]
    picked = []
    while len(picked) < args.count and any(buckets[name] for name in order):
        for name in order:
            if buckets[name] and len(picked) < args.count:
                picked.append(buckets[name].pop(0))
    for index, row in picked:
        age = row["account_age_days_at_post"] or "-"
        crowd = f"x{row['cluster_size']}/{row['cluster_authors']}a" if int(row["cluster_size"] or 1) > 1 else ""
        parent = f" || P: {clip(row["parent_text"], max(90, args.clip // 2))}" if row["parent_text"] else ""
        note = f" || M: {clip(row['label_notes'], 300)}" if row.get("label_notes") else ""
        extra = copies[row_key(row)] - 1 if row_key(row) else 0
        same = f" +{extra}same" if extra > 0 else ""
        print(f"{index} | {row['platform']} {row['source_type']} age={age} {crowd}{same} | {clip(row["text"], args.clip)}{parent}{note}")
    print(f"-- {len(picked)} shown, {sum(len(v) for v in buckets.values())} unlabeled left", file=sys.stderr)


def apply(args):
    data = rows()
    done = labeled()
    written = rejected = 0
    with LABELS.open("a", encoding="utf-8") as stream:
        for line in sys.stdin:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            try:
                index, labels, confidence = int(parts[0]), parts[1].strip().upper().split("|"), parts[2].strip().lower()
                if not set(labels) <= ALLOWED or confidence not in CONFIDENCE:
                    raise ValueError("unknown label or confidence")
                if "NONE" in labels and len(labels) > 1:
                    raise ValueError("NONE cannot be combined")
                if "UNCERTAIN" in labels and len(parts) < 4:
                    raise ValueError("UNCERTAIN needs a note")
                row = data[index]
            except (ValueError, IndexError) as error:
                print(f"rejected {line.strip()[:60]!r}: {error}", file=sys.stderr)
                rejected += 1
                continue
            if row["message_id"] in done and not getattr(args, "relabel", False):
                continue
            record = {"message_id": row["message_id"], "labels": labels, "confidence": confidence,
                      "label_source": "ai", "split": row["split"], "strata": row["strata"], "view": "full"}
            if row["message_id"] in done:
                record["supersedes"] = done[row["message_id"]]["labels"]
            if len(parts) > 3 and parts[3].strip():
                record["note"] = parts[3].strip()[:200]
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            done[row["message_id"]] = record  # a row repeated later in the same input must not be written again
            written += 1
    print(f"wrote {written}, rejected {rejected}, propagated to copies {propagate()}, total labeled {len(labeled())} of {len(data)}")


def stats(_args):
    done = labeled()
    counts, confidence, by_stratum = Counter(), Counter(), defaultdict(Counter)
    for item in done.values():
        confidence[item["confidence"]] += 1
        for label in item["labels"]:
            counts[label] += 1
            for stratum in item["strata"].split("|"):
                by_stratum[stratum][label] += 1
    print(f"labeled {len(done)} of {len(rows())}")
    print("labels:", dict(counts.most_common()))
    print("confidence:", dict(confidence))
    for stratum, labels in sorted(by_stratum.items()):
        total = sum(1 for item in done.values() if stratum in item["strata"].split("|"))
        flagged = total - labels.get("NONE", 0)
        print(f"  {stratum:28s} n={total:4d}  not-NONE={flagged / max(total, 1):.0%}  top={dict(labels.most_common(3))}")


def check(args):
    """A balanced pick across labels, so a person can measure how far the AI labels can be trusted."""
    done, data = labeled(), {row["message_id"]: row for row in rows()}
    by_label = defaultdict(list)
    for item in done.values():
        by_label[item["labels"][0]].append(item)
    rng = random.Random(7)
    per = max(1, args.count // max(1, len(by_label)))
    for label, items in sorted(by_label.items()):
        for item in rng.sample(items, min(per, len(items))):
            row = data[item["message_id"]]
            print(f"{label}/{item['confidence']} | {row['platform']} | {clip(row['text'], 200)}")


def main():
    global SAMPLE
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", help="Sample CSV to label instead of data/corpus/annotation-sample.csv (before the command)")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("show"); s.add_argument("--count", type=int, default=60); s.add_argument("--split"); s.add_argument("--stratum")
    s.add_argument("--clip", type=int, default=600, help="Characters of text shown per row")
    s.add_argument("--relabeled", action="store_true", help="Show rows that already have a label (to relabel them)")
    a = sub.add_parser("apply"); a.add_argument("--relabel", action="store_true", help="Write a new record over an existing label")
    sub.add_parser("stats")
    c = sub.add_parser("check"); c.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    if args.sample:
        SAMPLE = Path(args.sample).resolve()
    {"show": show, "apply": apply, "stats": stats, "check": check}[args.command](args)


if __name__ == "__main__":
    main()
