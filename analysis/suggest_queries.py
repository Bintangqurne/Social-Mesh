#!/usr/bin/env python3
"""Grow data/input/x-queries.txt from what has already been collected.

Sources
  hashtags      most frequent hashtags in collected X posts (topics people actually use)
  brands        gambling-like brand tokens and re-joined split words from patterns.json
  mentions      none: handles are never stored

Queries already in the file are skipped. New ones are appended under a dated comment,
so the file stays easy to review and prune. Run: npm run corpus:queries
"""

import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUERIES = PROJECT_ROOT / "data/input/x-queries.txt"
RAW_X = PROJECT_ROOT / "data/raw/x"
PATTERNS = PROJECT_ROOT / "data/corpus/patterns.json"
NOISE = re.compile(r"^(?:rt|fyp|viral|follow|trending|news|breaking)$", re.I)


def existing_queries(path):
    if not path.exists():
        return set()
    return {line.strip().lower().lstrip("#") for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not (line.startswith("# ") or line.strip() == "#")}


def hashtag_counts(raw):
    seen, counts = set(), Counter()
    for directory in sorted(raw.glob("search-*")):
        try:
            records = json.loads((directory / "records.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        for record in records:
            if record.get("id") in seen:
                continue
            seen.add(record.get("id"))
            for tag in record.get("hashtags") or []:
                counts[tag.lower()] += 1
    return counts


def brand_terms(patterns_path):
    try:
        patterns = json.loads(patterns_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return []
    terms = [item["token"] for item in patterns.get("brand_like_tokens", []) if item.get("accounts", 0) >= 3]
    # Re-joined split words ("garudahoki") are brands only when long and strongly over-represented.
    terms += [item["term"] for item in patterns.get("split_word_terms", [])
              if item.get("z", 0) >= 20 and item.get("foreground", 0) >= 50 and 8 <= len(item["term"]) <= 14]
    return list(dict.fromkeys(terms))


def suggest(raw, patterns_path, queries_path, hashtags, brands):
    known = existing_queries(queries_path)
    picked = []
    for tag, count in hashtag_counts(raw).most_common():
        if len(picked) >= hashtags:
            break
        if count < 3 or len(tag) < 4 or NOISE.match(tag) or tag in known:
            continue
        picked.append(f"#{tag}")
    for term in brand_terms(patterns_path)[:brands]:
        if term not in known:
            picked.append(term)
    return picked


def main():
    parser = argparse.ArgumentParser(description="Append new search queries derived from collected data")
    parser.add_argument("--hashtags", type=int, default=150)
    parser.add_argument("--brands", type=int, default=40)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    picked = suggest(RAW_X, PATTERNS, QUERIES, args.hashtags, args.brands)
    print(f"{len(picked)} new query(ies): {', '.join(picked[:30])}{' ...' if len(picked) > 30 else ''}")
    if picked and not args.dry_run:
        with QUERIES.open("a", encoding="utf-8") as stream:
            stream.write(f"\n# generated {date.today().isoformat()} from collected hashtags and brand patterns\n")
            stream.write("".join(f"{query}\n" for query in picked))
        print(f"appended to {QUERIES}")


if __name__ == "__main__":
    main()
