#!/usr/bin/env python3
"""Pick a sample aimed at the labels the classifier cannot learn yet (TOXIC, TUDUHAN, SARA, KEKERASAN).

  python pick_targeted.py [--per-label 450] [--seed 21]

Reads   data/corpus/corpus.sqlite (built by export_sqlite.py) and labels-ai.jsonl
Writes  data/corpus/annotation-targeted.csv, same columns as annotation-sample.csv, so
        label_tool.py --sample data/corpus/annotation-targeted.csv can label it.

Lexicon hits are only a way to find candidates: many hits will turn out to be ordinary comments, and
that is wanted, because the classifier needs hard negatives as much as positives.
"""

import argparse
import csv
import json
from pathlib import Path
import random
import sqlite3
import sys

from build_corpus import SAMPLE_COLUMNS, cluster_key

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS = PROJECT_ROOT / "data/corpus"
POOL = 8000  # candidates pulled per label before de-duplication
# Share of each label's rows per platform, so YouTube (94% of the corpus) does not drown out the rest.
PLATFORM_SHARE = {"youtube": 0.45, "x": 0.25, "threads": 0.15, "tiktok": 0.08, "youtube-live": 0.07}

LEXICONS = {
    "target_toxic": [
        "bajingan", "bangsat", "anjing", "anjir", "goblok", "tolol", "dungu", "bego", "idiot", "sampah", "babi",
        "kontol", "brengsek", "sialan", "kampret", "kadrun", "termul", "cebong", "sinting", "monyet", "kunyuk",
        "penjilat", "pecundang", "biadab", "laknat", "iblis", "setan", "asu", "jancok", "tai", "dongo", "bodoh",
    ],
    "target_tuduhan": [
        "korupsi", "koruptor", "maling", "nyolong", "pembohong", "ngibul", "penipu", "kkn", "nepotisme", "sogok",
        "disogok", "suap", "gratifikasi", "antek", "makar", "pengkhianat", "dalang", "mafia", "setoran",
        "pencucian", "fufufafa", "ijazah", "palsu", "bandar", "dikorupsi", "digelapkan", "rampok",
    ],
    "target_sara": [
        "cina", "aseng", "tionghoa", "pribumi", "nonpri", "kafir", "yahudi", "zionis", "rohingya", "imigran",
        "pendatang", "kristen", "nasrani", "syiah", "ahmadiyah", "lgbt", "transpuan", "papua", "madura", "batak",
        "arab", "habib", "islam", "pki", "komunis", "etnis", "suku", "agama", "wni", "warga asing",
    ],
    "target_kekerasan": [
        "bunuh", "dibunuh", "pancung", "tembak", "bakar", "habisi", "hajar", "bantai", "gorok", "penggal",
        "gantung", "ancam", "pukul", "lempar", "bom", "darah", "mampus", "mati", "libas", "sikat", "kudeta",
        "tonjok", "gebuk", "geruduk",
    ],
    "target_scam": [
        "wa.me", "whatsapp", "wa ", "dm ", "hubungi", "investasi", "modal", "profit", "withdraw", "wd", "deposit",
        "bocoran", "admin", "link", "testimoni", "pinjaman", "pinjol", "trading", "kripto", "crypto", "cuan",
        "transfer", "rekening", "hadiah", "undian", "bantu saya", "terpercaya", "garansi",
    ],
    "target_judol": [
        "slot", "gacor", "maxwin", "judol", "judi online", "togel", "scatter", "zeus", "situs", "bandar", "taruhan",
        "rtp", "jackpot", "jp ", "bet ", "casino", "kasino", "poker", "sabung", "bola online", "parlay",
    ],
}


def fts_query(words):
    return " OR ".join(f'"{word}"' if " " in word else f'"{word}"*' for word in words)


def labelled_ids():
    path = CORPUS / "labels-ai.jsonl"
    if not path.exists():
        return set()
    return {json.loads(line)["message_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def candidates(db, stratum, words, seen_ids, seen_keys):
    """Messages that hit the lexicon, one per distinct text, not labelled yet, grouped by platform."""
    rows = db.execute(
        """SELECT m.id, m.platform, m.thread_id, m.split, m.source_type, m.created_at, m.account_age_days,
                  m.cluster_size, m.cluster_authors, m.text, p.text AS parent_text
             FROM messages m LEFT JOIN messages p ON p.id = m.parent_id
            WHERE m.rowid IN (SELECT rowid FROM messages_fts WHERE messages_fts MATCH ?)
              AND length(m.text) BETWEEN 15 AND 420
            ORDER BY m.shuffle LIMIT ?""",
        (fts_query(words), POOL),
    ).fetchall()
    by_platform = {}
    for row in rows:
        if row[0] in seen_ids:
            continue
        key = cluster_key(row[9]) or row[9]
        if key in seen_keys:
            continue
        seen_keys.add(key)
        by_platform.setdefault(row[1], []).append(row)
    return by_platform


def take(by_platform, total, rng):
    chosen, leftovers = [], []
    for platform, share in PLATFORM_SHARE.items():
        rows = by_platform.get(platform, [])
        want = round(total * share)
        chosen.extend(rows[:want])
        leftovers.extend(rows[want:])
    rng.shuffle(leftovers)
    chosen.extend(leftovers[: max(0, total - len(chosen))])
    return chosen[:total]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-label", type=int, default=450)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--only", default="", help="comma list of strata to pick, e.g. scam,judol")
    parser.add_argument("--out", default=str(CORPUS / "annotation-targeted.csv"))
    args = parser.parse_args()

    db = sqlite3.connect(CORPUS / "corpus.sqlite")
    rng = random.Random(args.seed)
    seen_ids = labelled_ids()
    seen_keys = set()
    picked = []
    only = {f"target_{name.strip()}" for name in args.only.split(",") if name.strip()}
    for stratum, words in LEXICONS.items():
        if only and stratum not in only:
            continue
        pool = candidates(db, stratum, words, seen_ids, seen_keys)
        rows = take(pool, args.per_label, rng)
        print(f"{stratum}: {len(rows)} rows ({', '.join(f'{k} {len(v)}' for k, v in sorted(pool.items()))} available)",
              file=sys.stderr)
        picked.extend((stratum, row) for row in rows)
    rng.shuffle(picked)

    with open(args.out, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SAMPLE_COLUMNS)
        writer.writeheader()
        for stratum, row in picked:
            writer.writerow({
                "message_id": row[0], "platform": row[1], "thread_id": row[2], "split": row[3], "strata": stratum,
                "source_type": row[4], "created_at": row[5], "account_age_days_at_post": row[6] if row[6] is not None else "",
                "cluster_size": row[7], "cluster_authors": row[8], "text": row[9], "parent_text": row[10] or "",
                "segments": "", "label_notes": "",
            })
    print(f"wrote {len(picked)} rows to {args.out}")


if __name__ == "__main__":
    main()
