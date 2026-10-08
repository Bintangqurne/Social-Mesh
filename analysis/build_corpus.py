#!/usr/bin/env python3
"""Merge every raw collector output into one analysis-ready corpus.

Reads  data/raw/{youtube,x,threads,tiktok}  (read-only; safe while collectors run)
Writes data/corpus/
  messages.jsonl         one row per message, one schema for all platforms
  accounts.jsonl         one row per authorKey: account snapshot + behaviour features
  clusters.jsonl         repeated-text groups (the coordination signal)
  annotation-sample.csv  stratified sample for manual labelling, with parent context
  corpus-report.json     counts and data-quality numbers

Repeated texts are grouped, never dropped: the same text from many accounts is the
signal buzzer and spam detection need. Only exact (platform, id) duplicates and
non-messages (empty text, X promo cards) are removed.

Standard library only. Run: npm run corpus:build
"""

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import unicodedata

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = (("train", 80), ("validation", 90), ("test", 100))
MIN_CLUSTER_TOKENS = 3
MIN_CLUSTER_CHARS = 15
BURST_WINDOW_SECONDS = 300

URL = re.compile(r"https?://\S+|www\.\S+|\b(?:wa|t)\.me\S*|\b\S+\.(?:com|id|net|org|co|xyz|top|vip|site|link|club|online)\b\S*", re.I)
MENTION = re.compile(r"@\w+")
GAMBLING = re.compile(
    r"\b(?:slot|gacor|maxwin|max win|jackpot|jp|scatter|togel|toto|lotto|live draw|bandar|judol|judi|depo|wd|deposit|withdraw|bonus new member|rtp)\b"
)
CONTACT = re.compile(r"\b(?:wa\.me|t\.me|whatsapp|telegram|line\.me)\b|\b08\d{8,12}\b|\+?62\d{8,12}")


# ----------------------------------------------------------------------------- text helpers

def cluster_text(text):
    """Aggressive normalisation so template variants of one message share a key."""
    value = unicodedata.normalize("NFKC", text or "").lower()
    value = URL.sub(" ", value)
    value = MENTION.sub(" ", value)
    value = re.sub(r"\d+", " ", value)
    value = strip_symbols(value)
    value = re.sub(r"(.)\1{2,}", r"\1\1", value)
    return " ".join(value.split())


INVISIBLE = frozenset("​‌‍⁠﻿")


def strip_symbols(value):
    """Replace punctuation and emoji with spaces but keep combining marks.

    A plain \\w pattern treats the vowel signs of Indic, Thai, and Arabic scripts as
    punctuation and splits every word into fragments.
    """
    if value.isascii():
        return re.sub(r"[^a-z0-9\s]|_", " ", value)
    return "".join(
        "" if char in INVISIBLE
        else char if char.isalnum() or char.isspace() or unicodedata.category(char).startswith("M")
        else " "
        for char in value
    )


def cluster_key(text):
    normal = cluster_text(text)
    if len(normal.split()) < MIN_CLUSTER_TOKENS and len(normal) < MIN_CLUSTER_CHARS:
        return None  # too short to be evidence of copying ("wa", "mantap")
    return hashlib.sha1(normal.encode("utf-8")).hexdigest()[:12]


def text_flags(text):
    lowered = (text or "").lower()
    flags = []
    if GAMBLING.search(lowered):
        flags.append("gambling_lexicon")
    if URL.search(lowered):
        flags.append("url")
    if CONTACT.search(lowered):
        flags.append("contact")
    return flags


def parse_time(value):
    """Return epoch seconds, or None. Accepts ISO 8601 and X's 'Mon Jun 01 00:00:00 +0000 2026'."""
    if not value:
        return None
    try:
        if re.match(r"^[A-Z][a-z]{2} [A-Z][a-z]{2} ", value):
            return datetime.strptime(value, "%a %b %d %H:%M:%S %z %Y").timestamp()
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()
    except ValueError:
        return None


def iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z") if epoch is not None else None


def split_of(thread_id):
    """Whole threads go to one split so replies never leak across train and test."""
    bucket = int(hashlib.sha1(thread_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    return next(name for name, upper in SPLITS if bucket < upper)


def dumps_line(value):
    """One JSON object that is safe on a single line for any reader.

    ensure_ascii=False keeps text readable, but U+2028 and U+2029 are valid inside a
    JSON string yet count as line breaks to many tools (Node readline), which would
    split the record in two.
    """
    return json.dumps(value, ensure_ascii=False).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def directories(path):
    return sorted(entry for entry in path.iterdir() if entry.is_dir()) if path.exists() else []


# ----------------------------------------------------------------------------- readers
# Each reader yields (message, account_snapshot_or_None). Messages use one schema:
# id, platform, source_type, thread_id, parent_id, author_key, created_at, text, lang,
# like_count, reply_count, repost_count, account_age_days_at_post, time_precision, off_thread

def message(platform, original_id, source_type, thread, text, created, author, **extra):
    return {
        "id": f"{platform}:{original_id}",
        "platform": platform,
        "source_type": source_type,
        "thread_id": f"{platform}:{thread}",
        "parent_id": None,
        "author_key": author or None,
        "created_at": created,
        "text": text,
        "lang": None,
        "like_count": None,
        "reply_count": None,
        "repost_count": None,
        "account_age_days_at_post": None,
        "time_precision": "second",
        "off_thread": False,
        **extra,
    }


def read_youtube_comments(raw):
    for directory in directories(raw / "youtube/videos"):
        comments = read_json(directory / "comments.json", [])
        meta = read_json(directory / "metadata.json", {})
        coarse = bool(meta.get("collectionMethod"))  # no-API times are relative ("2 days ago")
        snapshots = {a["authorKey"]: a for a in read_json(directory / "accounts.json", []) if a.get("authorKey")}
        for comment in comments:
            info = comment.get("metadata", {})
            parent = info.get("parentCommentId")
            row = message(
                "youtube", comment["id"], "reply" if parent else "comment", comment.get("videoId") or directory.name,
                comment.get("text", ""), comment.get("publishedAt"), info.get("authorKey"),
                like_count=info.get("likeCount"), reply_count=info.get("replyCount"),
                account_age_days_at_post=info.get("accountAgeDaysAtPost"),
                time_precision="coarse" if coarse else "second",
            )
            row["parent_id"] = f"youtube:{parent}" if parent else None
            yield row, snapshots.get(info.get("authorKey"))


def read_youtube_live(raw):
    for directory in directories(raw / "youtube/live-chat"):
        for item in read_json(directory / "messages.json", []):
            if item.get("messageType") != "textMessageEvent" or not (item.get("text") or "").strip():
                continue
            yield message(
                "youtube-live", item["messageId"], "live_chat", item.get("videoId") or directory.name,
                item["text"], item.get("publishedAt"), item.get("authorKey"),
            ), None


def read_x(raw):
    for directory in directories(raw / "x"):
        records = read_json(directory / "records.json", [])
        snapshots = {a["authorKey"]: a for a in read_json(directory / "accounts.json", []) if a.get("authorKey")}
        by_id = {record["id"]: record for record in records}
        for record in records:
            if not str(record["id"]).isdigit():
                continue  # promo cards ("card://...") are not tweets
            source = by_id.get(record.get("sourcePostId") or "")
            conversation = record.get("conversationId") or record.get("sourcePostId") or record["id"]
            is_reply = record.get("recordType") == "comment"
            row = message(
                "x", record["id"], "reply" if is_reply else "post", conversation, record.get("text", ""),
                iso(parse_time(record.get("createdAt"))), record.get("authorKey"),
                lang=record.get("lang"), like_count=record.get("likeCount"), reply_count=record.get("replyCount"),
                repost_count=record.get("repostCount"), account_age_days_at_post=record.get("accountAgeDaysAtPost"),
            )
            parent = record.get("parentPostId") or (record.get("sourcePostId") if is_reply else None)
            row["parent_id"] = f"x:{parent}" if parent and parent != record["id"] else None
            if is_reply and source and source.get("conversationId") and record.get("conversationId"):
                row["off_thread"] = record["conversationId"] != source["conversationId"]
            yield row, snapshots.get(record.get("authorKey"))


def read_threads(raw):
    for directory in directories(raw / "threads"):
        records = read_json(directory / "records.json", [])
        snapshots = {a["authorKey"]: a for a in read_json(directory / "accounts.json", []) if a.get("authorKey")}
        root = next((record["id"] for record in records if record.get("recordType") == "post"), None)
        for record in records:
            is_reply = record.get("recordType") == "reply"
            row = message(
                "threads", record["id"], "reply" if is_reply else "post", directory.name, record.get("text", ""),
                record.get("publishedAt"), record.get("authorKey"), like_count=record.get("likeCount"),
                reply_count=record.get("replyCount"), repost_count=record.get("repostCount"),
            )
            # The page does not expose reply nesting, so replies point at the thread's root post.
            row["parent_id"] = f"threads:{root}" if is_reply and root and root != record["id"] else None
            yield row, snapshots.get(record.get("authorKey"))


def read_tiktok(raw):
    for path in sorted((raw / "tiktok").glob("*.jsonl")) if (raw / "tiktok").exists() else []:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line still being written
                row = message(
                    "tiktok", record["id"].removeprefix("tiktok:"), "live_chat", record.get("roomId", path.stem),
                    record.get("text", ""), record.get("publishedAt"), record.get("authorKey"),
                    account_age_days_at_post=record.get("accountAgeDaysAtPost"),
                )
                keep = ("authorKey", "authorFollowerCount", "authorFollowingCount", "authorIsVerified", "hasBio",
                        "handleLength", "handleDigitRatio", "handleTrailingDigits", "handleHasBrandPattern",
                        "displayNameHasBrandPattern", "authorCreatedAt")
                snapshot = {name: record[name] for name in keep if name in record and record[name] is not None}
                if snapshot.get("authorKey"):
                    snapshot.update(platform="tiktok", followersCount=record.get("authorFollowerCount"),
                                    followingCount=record.get("authorFollowingCount"), isVerified=record.get("authorIsVerified"))
                yield row, snapshot if snapshot.get("authorKey") else None


READERS = (read_youtube_comments, read_youtube_live, read_x, read_threads, read_tiktok)


# ----------------------------------------------------------------------------- build

def build(raw, out, sample_size, seed):
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "messages.pass1.jsonl"
    report = {"builtAt": iso(datetime.now(timezone.utc).timestamp()), "dropped": Counter(), "byPlatform": Counter()}
    snapshots = {}
    seen = set()
    key_counts = Counter()

    # Pass 1: read every source once, drop non-messages, count repeated texts.
    with tmp.open("w", encoding="utf-8") as stream:
        for reader in READERS:
            for row, snapshot in reader(raw):
                if row["id"] in seen:
                    report["dropped"]["duplicate_id"] += 1
                    continue
                seen.add(row["id"])
                if not (row["text"] or "").strip():
                    report["dropped"]["empty_text"] += 1
                    continue
                key = cluster_key(row["text"])
                row["cluster_key"] = key
                if key:
                    key_counts[key] += 1
                if snapshot:
                    snapshots[snapshot["authorKey"]] = {**snapshots.get(snapshot["authorKey"], {}), **snapshot}
                stream.write(dumps_line(row) + "\n")
                report["byPlatform"][row["platform"]] += 1
    seen.clear()

    # Pass 2: statistics for texts that occur more than once.
    groups = {key: {"authors": set(), "threads": set(), "platforms": set(), "times": [], "young": 0, "aged": 0, "sample": None}
              for key, count in key_counts.items() if count > 1}
    with tmp.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            group = groups.get(row["cluster_key"])
            if not group:
                continue
            if row["author_key"]:
                group["authors"].add(row["author_key"])
            group["threads"].add(row["thread_id"])
            group["platforms"].add(row["platform"])
            epoch = parse_time(row["created_at"])
            if epoch is not None and row["time_precision"] == "second":
                group["times"].append(epoch)
            if row["account_age_days_at_post"] is not None:
                group["aged"] += 1
                group["young"] += row["account_age_days_at_post"] < 30
            group["sample"] = group["sample"] or row["text"][:300]

    # Pass 3: final messages with cluster stats and splits, collecting per-author behaviour.
    behaviour = defaultdict(lambda: {"times": [], "n": 0, "threads": set(), "platforms": set(), "dup": 0, "replies": 0,
                                     "flagged": 0, "urls": 0, "off_thread": 0})
    sample_pool = defaultdict(list)
    split_counts, thread_split = Counter(), {}
    final = out / "messages.jsonl"
    rng = random.Random(seed)
    with tmp.open(encoding="utf-8") as source, final.open("w", encoding="utf-8") as target:
        for line in source:
            row = json.loads(line)
            key = row.pop("cluster_key")
            group = groups.get(key)
            row["cluster_id"] = key if group else None
            row["cluster_size"] = key_counts[key] if group else 1
            row["cluster_authors"] = len(group["authors"]) if group else 1
            row["flags"] = text_flags(row["text"])
            row["split"] = thread_split.setdefault(row["thread_id"], split_of(row["thread_id"]))
            split_counts[row["split"]] += 1
            target.write(dumps_line(row) + "\n")

            author = row["author_key"]
            if author:
                stats = behaviour[author]
                stats["n"] += 1
                stats["threads"].add(row["thread_id"])
                stats["platforms"].add(row["platform"])
                stats["dup"] += bool(group)
                stats["replies"] += row["source_type"] == "reply"
                stats["urls"] += "url" in row["flags"]
                stats["flagged"] += "gambling_lexicon" in row["flags"]
                stats["off_thread"] += row["off_thread"]
                epoch = parse_time(row["created_at"])
                if epoch is not None and row["time_precision"] == "second":
                    stats["times"].append(epoch)
            for stratum in strata(row, group):
                sample_pool[stratum].append(row["id"])
    tmp.unlink()

    write_clusters(out / "clusters.jsonl", groups, key_counts)
    accounts = write_accounts(out / "accounts.jsonl", snapshots, behaviour)
    write_sample(out / "annotation-sample.csv", final, sample_pool, sample_size, rng)

    report.update({
        "messages": sum(report["byPlatform"].values()),
        "accounts": accounts,
        "clusters": len(groups),
        "messagesInRepeatedClusters": sum(key_counts[key] for key in groups),
        "offThreadMessages": None,
        "splits": dict(split_counts),
        "threads": len(thread_split),
        "dropped": dict(report["dropped"]),
        "byPlatform": dict(report["byPlatform"]),
    })
    report["offThreadMessages"] = sum(1 for _ in off_thread_ids(final))
    (out / "corpus-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def off_thread_ids(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if '"off_thread": true' in line:
                yield json.loads(line)["id"]


def strata(row, group):
    """Sampling strata; one message can belong to several."""
    found = [f"random_{row['platform']}"]  # one random stratum per platform keeps small platforms represented
    if group and row["cluster_size"] >= 5 and row["cluster_authors"] >= 3:
        found.append("repeated_by_many_accounts")
    age = row["account_age_days_at_post"]
    if age is not None and age < 30 and len(row["text"]) >= 20:
        found.append("young_account")
    if "gambling_lexicon" in row["flags"]:
        found.append("gambling_lexicon")
    if "contact" in row["flags"]:
        found.append("contact_redirect")
    if row["off_thread"]:
        found.append("off_thread")
    return found


# ----------------------------------------------------------------------------- outputs

def write_clusters(path, groups, key_counts):
    with path.open("w", encoding="utf-8") as stream:
        for key, group in sorted(groups.items(), key=lambda item: -key_counts[item[0]]):
            if key_counts[key] < 2:
                continue
            times = sorted(group["times"])
            stream.write(dumps_line({
                "cluster_id": key,
                "size": key_counts[key],
                "authors": len(group["authors"]),
                "threads": len(group["threads"]),
                "platforms": sorted(group["platforms"]),
                "first_seen": iso(times[0]) if times else None,
                "span_minutes": round((times[-1] - times[0]) / 60, 1) if times else None,
                "young_author_share": round(group["young"] / group["aged"], 3) if group["aged"] else None,
                "sample_text": group["sample"],
            }) + "\n")


def entropy(hours):
    total = sum(hours.values())
    return round(-sum(count / total * math.log2(count / total) for count in hours.values()), 3) if total else None


def burst(times, window):
    """Largest number of messages inside any `window` seconds."""
    best, start = 0, 0
    for end, moment in enumerate(times):
        while moment - times[start] > window:
            start += 1
        best = max(best, end - start + 1)
    return best


def write_accounts(path, snapshots, behaviour):
    written = 0
    with path.open("w", encoding="utf-8") as stream:
        for key in sorted(set(snapshots) | set(behaviour)):
            stats = behaviour.get(key)
            row = dict(snapshots.get(key, {"authorKey": key}))
            if stats:
                times = sorted(stats["times"])
                gaps = [b - a for a, b in zip(times, times[1:])]
                hours = Counter(datetime.fromtimestamp(t, timezone.utc).hour for t in times)
                row.update({
                    "messages": stats["n"],
                    "threads": len(stats["threads"]),
                    "platforms": sorted(stats["platforms"]),
                    "first_seen": iso(times[0]) if times else None,
                    "active_span_days": round((times[-1] - times[0]) / 86400, 2) if times else None,
                    "max_burst_5min": burst(times, BURST_WINDOW_SECONDS) if times else None,
                    "median_gap_seconds": round(statistics.median(gaps), 1) if gaps else None,
                    "gap_variation": round(statistics.pstdev(gaps) / statistics.mean(gaps), 2) if len(gaps) > 2 and statistics.mean(gaps) else None,
                    "hour_entropy": entropy(hours),
                    "duplicate_ratio": round(stats["dup"] / stats["n"], 3),
                    "reply_ratio": round(stats["replies"] / stats["n"], 3),
                    "url_ratio": round(stats["urls"] / stats["n"], 3),
                    "gambling_lexicon_ratio": round(stats["flagged"] / stats["n"], 3),
                    "off_thread_ratio": round(stats["off_thread"] / stats["n"], 3),
                })
            stream.write(dumps_line(row) + "\n")
            written += 1
    return written


SAMPLE_COLUMNS = ["message_id", "platform", "thread_id", "split", "strata", "source_type", "created_at",
                  "account_age_days_at_post", "cluster_size", "cluster_authors", "text", "parent_text",
                  "segments", "label_notes"]


def write_sample(path, messages_path, pool, size, rng):
    """Equal share per stratum, chosen at random; labels are filled in by hand."""
    chosen, membership = {}, defaultdict(list)
    names = sorted(pool)
    per_stratum = max(1, size // max(1, len(names)))
    for name in names:
        ids = pool[name]
        for message_id in rng.sample(ids, min(per_stratum, len(ids))):
            chosen[message_id] = True
            membership[message_id].append(name)
    rows, parents = {}, set()
    with messages_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in chosen:
                rows[row["id"]] = row
                if row["parent_id"]:
                    parents.add(row["parent_id"])
    parent_text = {}
    with messages_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in parents:
                parent_text[row["id"]] = row["text"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SAMPLE_COLUMNS)
        writer.writeheader()
        for message_id in sorted(rows):
            row = rows[message_id]
            writer.writerow({
                "message_id": message_id, "platform": row["platform"], "thread_id": row["thread_id"], "split": row["split"],
                "strata": "|".join(membership[message_id]), "source_type": row["source_type"], "created_at": row["created_at"],
                "account_age_days_at_post": row["account_age_days_at_post"], "cluster_size": row["cluster_size"],
                "cluster_authors": row["cluster_authors"], "text": row["text"],
                "parent_text": parent_text.get(row["parent_id"], ""), "segments": "", "label_notes": "",
            })


def main():
    parser = argparse.ArgumentParser(description="Build the unified analysis corpus from raw collector output")
    parser.add_argument("--raw", default=str(PROJECT_ROOT / "data/raw"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data/corpus"))
    parser.add_argument("--sample-size", type=int, default=3000, help="Rows in annotation-sample.csv")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    report = build(Path(args.raw), Path(args.out), args.sample_size, args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
