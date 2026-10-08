#!/usr/bin/env python3
"""Turn downloaded public datasets into CSVs the TypeScript importer can read.

Reads  data/input/imported/{indotoxic2024_hf.jsonl, gambling_id.csv}
Writes data/input/imported/{indotoxic2024_aggregated.csv, gambling_id_labeled.csv}

Original category names are kept (no forced mapping onto this project's labels), because
the definitions differ: IndoToxic2024's identity_attack also covers LGBTQ+ and disability,
which the SARA label in analysis/labeling-guide.md does not. Map them explicitly later.
Run: npm run corpus:public
"""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMPORTED = PROJECT_ROOT / "data/input/imported"
INDOTOXIC_FIELDS = (
    "toxicity", "profanity_obscenity", "threat_incitement_to_violence", "insults",
    "identity_attack", "sexually_explicit", "is_noise_or_spam_text",
)


def aggregate_indotoxic(source, target):
    """One row per text; a category counts when at least half of its annotators marked it."""
    groups = defaultdict(list)
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                groups[row["text_id"]].append(row)
    written = 0
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["text_id", "text", "topic", "label", "annotators", "related_to_election_2024"])
        writer.writeheader()
        for text_id, rows in groups.items():
            text = (rows[0].get("text") or "").strip()
            if not text:
                continue
            positive = [name for name in INDOTOXIC_FIELDS
                        if sum(int(row.get(name) or 0) for row in rows) / len(rows) >= 0.5]
            writer.writerow({
                "text_id": text_id, "text": text, "topic": rows[0].get("topic", ""),
                "label": "|".join(positive) or "none", "annotators": len(rows),
                "related_to_election_2024": int(sum(int(row.get("related_to_election_2024") or 0) for row in rows) / len(rows) >= 0.5),
            })
            written += 1
    return written


def relabel_gambling(source, target):
    """The original label is 0.0 or 1.0; spell it out so the importer keeps something readable."""
    written = 0
    with source.open(encoding="utf-8", newline="") as incoming, target.open("w", encoding="utf-8", newline="") as outgoing:
        reader = csv.DictReader(incoming)
        writer = csv.DictWriter(outgoing, fieldnames=["id", "text", "platform", "label"])
        writer.writeheader()
        for row in reader:
            text = (row.get("text_caption") or "").strip()
            if not text:
                continue
            writer.writerow({"id": row.get("id"), "text": text, "platform": row.get("platform"),
                             "label": "gambling" if float(row.get("label") or 0) >= 0.5 else "not_gambling"})
            written += 1
    return written


def main():
    parser = argparse.ArgumentParser(description="Prepare downloaded public datasets for import")
    parser.add_argument("--dir", default=str(IMPORTED))
    args = parser.parse_args()
    directory = Path(args.dir)
    print("indotoxic2024:", aggregate_indotoxic(directory / "indotoxic2024_hf.jsonl", directory / "indotoxic2024_aggregated.csv"), "texts")
    print("gambling:", relabel_gambling(directory / "gambling_id.csv", directory / "gambling_id_labeled.csv"), "texts")


if __name__ == "__main__":
    main()
