#!/usr/bin/env python3
"""Index the corpus into one SQLite file so the labeling web app can filter, search and page 2.6M messages.

  python export_sqlite.py [--corpus data/corpus] [--out data/corpus/corpus.sqlite]

Reads   messages.jsonl, annotation-sample.csv, labels-ai.jsonl, labels-silver.jsonl
Writes  corpus.sqlite (rebuilt each time, written to a temp file then renamed)

Human labels are NOT stored here: this file is overwritten on every rebuild. The web app keeps them in
data/labels/human.sqlite.
"""

import argparse
import csv
import json
from pathlib import Path
import os
import sqlite3
import sys
import time
import zlib

csv.field_size_limit(2**30)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH = 50_000

SCHEMA = """
CREATE TABLE messages (
  id TEXT PRIMARY KEY,
  platform TEXT NOT NULL,
  source_type TEXT,
  thread_id TEXT,
  parent_id TEXT,
  author_key TEXT,
  created_at TEXT,
  text TEXT NOT NULL,
  like_count INTEGER,
  account_age_days INTEGER,
  cluster_id TEXT,
  cluster_size INTEGER NOT NULL DEFAULT 1,
  cluster_authors INTEGER NOT NULL DEFAULT 1,
  flags TEXT,
  split TEXT,
  in_sample INTEGER NOT NULL DEFAULT 0,
  strata TEXT,
  shuffle INTEGER NOT NULL
);
CREATE TABLE labels_ai (
  message_id TEXT PRIMARY KEY,
  labels TEXT NOT NULL,
  confidence TEXT,
  note TEXT
);
CREATE TABLE labels_ai_label (
  message_id TEXT NOT NULL,
  label TEXT NOT NULL,
  shuffle INTEGER NOT NULL,
  PRIMARY KEY (label, shuffle, message_id)
) WITHOUT ROWID;
CREATE TABLE labels_silver (
  message_id TEXT NOT NULL,
  label TEXT NOT NULL,
  score REAL,
  shuffle INTEGER NOT NULL,
  PRIMARY KEY (label, shuffle, message_id)
) WITHOUT ROWID;
CREATE TABLE stats (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
"""

INDEXES = """
CREATE INDEX messages_platform ON messages (platform, shuffle);
CREATE INDEX messages_sample ON messages (in_sample, shuffle);
CREATE INDEX messages_thread ON messages (thread_id, created_at);
CREATE INDEX messages_cluster ON messages (cluster_id);
CREATE INDEX messages_shuffle ON messages (shuffle);
CREATE INDEX labels_ai_message ON labels_ai_label (message_id);
CREATE INDEX labels_silver_message ON labels_silver (message_id);
"""


def shuffle_key(message_id):
    """A fixed pseudo-random number per message, so queues are not ordered by video or time."""
    return zlib.crc32(message_id.encode("utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_sample(path):
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["message_id"]: row["strata"] for row in csv.DictReader(stream)}


def flush(connection, sql, rows):
    if rows:
        connection.executemany(sql, rows)
        rows.clear()


def load_messages(connection, path, sample):
    sql = "INSERT OR IGNORE INTO messages VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
    rows, count = [], 0
    for item in read_jsonl(path):
        message_id = item["id"]
        flags = item.get("flags") or []
        rows.append((
            message_id, item["platform"], item.get("source_type"), item.get("thread_id"), item.get("parent_id"),
            item.get("author_key"), item.get("created_at"), item.get("text") or "", item.get("like_count"),
            item.get("account_age_days_at_post"), item.get("cluster_id"), item.get("cluster_size") or 1,
            item.get("cluster_authors") or 1, "|".join(flags), item.get("split"),
            1 if message_id in sample else 0, sample.get(message_id), shuffle_key(message_id)))
        count += 1
        if len(rows) >= BATCH:
            flush(connection, sql, rows)
            print(f"  messages {count:,}", file=sys.stderr)
    flush(connection, sql, rows)
    return count


def load_ai_labels(connection, path):
    if not path.exists():
        return 0
    rows, tags, count = [], [], 0
    for item in read_jsonl(path):
        labels = item.get("labels") or []
        rows.append((item["message_id"], "|".join(labels), item.get("confidence"), item.get("note")))
        tags.extend((item["message_id"], label, shuffle_key(item["message_id"])) for label in labels)
        count += 1
    connection.executemany("INSERT OR REPLACE INTO labels_ai VALUES (?,?,?,?)", rows)
    connection.executemany("INSERT OR IGNORE INTO labels_ai_label VALUES (?,?,?)", tags)
    return count


def load_silver_labels(connection, path):
    """Only real labels: rows silver tagged NONE carry no information the app needs."""
    if not path.exists():
        return 0
    rows, count = [], 0
    sql = "INSERT OR IGNORE INTO labels_silver VALUES (?,?,?,?)"
    for item in read_jsonl(path):
        scores = item.get("scores") or {}
        for label in item.get("labels") or []:
            if label != "NONE":
                rows.append((item["message_id"], label, scores.get(label), shuffle_key(item["message_id"])))
                count += 1
        if len(rows) >= BATCH:
            flush(connection, sql, rows)
    flush(connection, sql, rows)
    return count


def write_stats(connection):
    def put(key, value):
        connection.execute("INSERT OR REPLACE INTO stats VALUES (?, ?)", (key, json.dumps(value, ensure_ascii=False)))

    put("total", connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0])
    put("sample", connection.execute("SELECT COUNT(*) FROM messages WHERE in_sample = 1").fetchone()[0])
    put("byPlatform", dict(connection.execute("SELECT platform, COUNT(*) FROM messages GROUP BY platform")))
    put("bySourceType", dict(connection.execute("SELECT source_type, COUNT(*) FROM messages GROUP BY source_type")))
    put("aiLabels", dict(connection.execute("SELECT label, COUNT(*) FROM labels_ai_label GROUP BY label")))
    put("silverLabels", dict(connection.execute("SELECT label, COUNT(*) FROM labels_silver GROUP BY label")))
    put("aiLabeled", connection.execute("SELECT COUNT(*) FROM labels_ai").fetchone()[0])
    put("builtAt", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def build(corpus, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    for stale in (temporary, Path(str(temporary) + "-journal")):
        if stale.exists():
            stale.unlink()
    connection = sqlite3.connect(temporary)
    connection.execute("PRAGMA journal_mode = OFF")
    connection.execute("PRAGMA synchronous = OFF")
    connection.executescript(SCHEMA)
    sample = load_sample(corpus / "annotation-sample.csv")
    messages = load_messages(connection, corpus / "messages.jsonl", sample)
    ai = load_ai_labels(connection, corpus / "labels-ai.jsonl")
    silver = load_silver_labels(connection, corpus / "labels-silver.jsonl")
    connection.commit()
    print("  indexes", file=sys.stderr)
    connection.executescript(INDEXES)
    print("  full-text index", file=sys.stderr)
    connection.executescript("""
        CREATE VIRTUAL TABLE messages_fts USING fts5(text, content='messages', content_rowid='rowid',
                                                    tokenize='unicode61 remove_diacritics 2');
        INSERT INTO messages_fts(messages_fts) VALUES ('rebuild');
    """)
    write_stats(connection)
    connection.commit()
    connection.close()
    os.replace(temporary, out)
    return {"messages": messages, "aiLabeled": ai, "silverLabels": silver}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(PROJECT_ROOT / "data/corpus"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    corpus = Path(args.corpus)
    out = Path(args.out) if args.out else corpus / "corpus.sqlite"
    started = time.time()
    report = build(corpus, out)
    print(json.dumps({**report, "file": str(out), "seconds": round(time.time() - started)}, indent=2))


if __name__ == "__main__":
    main()
