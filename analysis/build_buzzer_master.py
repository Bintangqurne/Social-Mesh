#!/usr/bin/env python3
"""Build ONE table for buzzer EDA: every message with its account features, cluster and labels joined in.

  python build_buzzer_master.py [--out data/corpus/buzzer-master] [--min-account-messages 1] [--platforms x,threads,...]

Reads data/corpus/{messages,accounts,clusters}.jsonl, labels-v3.jsonl (model labels) and labels-ai.jsonl + audit sets (judged
labels), plus data/corpus/audit/buzzer-labels.csv if it exists (account verdicts: authorKey, buzzer_label, buzzer_type).

Writes (standard library only, so any venv works)
  <out>/buzzer-master.csv.gz   one row per message
  <out>/accounts-master.csv    one row per account (same account columns, plus label counts) for account-level EDA
  <out>/columns.md             what every column means and where it comes from

Local use: keeps full text and timestamps. For sharing, run with --shareable: no text, timestamps cut to the day, message ids hashed.
"""

import argparse
import csv
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re

import train_silver as silver

CORPUS = silver.CORPUS
MENTION = re.compile(r"@[\w.]+")
MODEL_LABELS = ("JUDOL_PROMO", "TEMPLAT", "TOXIC", "SARA", "HUKUMAN_MATI")
ACCOUNT_COLUMNS = ["messages", "threads", "active_span_days", "max_burst_5min", "median_gap_seconds", "gap_variation", "hour_entropy",
                   "duplicate_ratio", "reply_ratio", "url_ratio", "gambling_lexicon_ratio", "off_thread_ratio"]
SEGMENTS = ("judol_spammer", "copypaste_campaign", "burst", "heavy_organic")


def short(value):
    return "" if value is None else value


def load_model_labels():
    labels = {}
    with (CORPUS / "labels-v3.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if '"labels": ["NONE"]' in line:
                continue
            record = json.loads(line)
            hit = [name for name in MODEL_LABELS if name in record["labels"]]
            if hit:
                labels[record["message_id"]] = (hit, record.get("scores", {}).get("JUDOL_PROMO"))
    return labels


def load_judged():
    judged = {}
    paths = [CORPUS / "labels-ai.jsonl", *sorted((CORPUS / "audit").glob("*-labels.jsonl"))]
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                judged[record["message_id"]] = record["labels"]
    return judged


def load_verdicts():
    path = CORPUS / "audit" / "buzzer-labels.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["authorKey"]: (row.get("buzzer_label", ""), row.get("buzzer_type", "")) for row in csv.DictReader(stream)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(CORPUS / "buzzer-master"))
    parser.add_argument("--min-account-messages", type=int, default=1)
    parser.add_argument("--platforms", default="")
    parser.add_argument("--shareable", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wanted_platforms = set(filter(None, args.platforms.split(",")))

    accounts = {}
    with (CORPUS / "accounts.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["messages"] >= args.min_account_messages:
                accounts[row["authorKey"]] = row
    clusters = {}
    for line in (CORPUS / "clusters.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            clusters[c["cluster_id"]] = c
    model, judged, verdicts = load_model_labels(), load_judged(), load_verdicts()

    per_account = defaultdict(Counter)
    ages = {}
    message_columns = (["message_id", "platform", "source_type", "authorKey", "created_at", "time_precision", "account_age_days_at_post", "text",
                        "is_reply", "off_thread", "like_count", "reply_count", "cluster_id", "cluster_size", "cluster_authors", "cluster_span_minutes",
                        "cluster_young_author_share", "model_labels", "judol_promo_score", "judged_labels", "split"]
                       + [f"acct_{c}" for c in ACCOUNT_COLUMNS] + ["acct_buzzer_label", "acct_buzzer_type"])
    if args.shareable:
        message_columns = [c for c in message_columns if c != "text"]

    rows_written = 0
    with gzip.open(out / "buzzer-master.csv.gz", "wt", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(message_columns)
        with (CORPUS / "messages.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                m = json.loads(line)
                key = m.get("author_key")
                if key not in accounts or (wanted_platforms and m["platform"] not in wanted_platforms):
                    continue
                a, cluster = accounts[key], clusters.get(m.get("cluster_id")) or {}
                labels, score = model.get(m["id"], ([], None))
                verdict = verdicts.get(key, ("", ""))
                created = m.get("created_at") or ""
                message_id = hashlib.sha256(m["id"].encode()).hexdigest()[:14] if args.shareable else m["id"]
                row = [message_id, m["platform"], m["source_type"], key, created[:10] if args.shareable else created, m.get("time_precision") or "",
                       short(m.get("account_age_days_at_post"))]
                if not args.shareable:
                    row.append(" ".join((m.get("text") or "").split()))
                row += [int(bool(m.get("parent_id"))), int(bool(m.get("off_thread"))), short(m.get("like_count")), short(m.get("reply_count")),
                        m.get("cluster_id") or "", m.get("cluster_size") or 1, m.get("cluster_authors") or 1, short(cluster.get("span_minutes")),
                        short(cluster.get("young_author_share")), "|".join(labels), short(score), "|".join(judged.get(m["id"], [])), m.get("split") or ""]
                row += [short(a.get(c)) for c in ACCOUNT_COLUMNS] + list(verdict)
                writer.writerow(row)
                rows_written += 1
                c = per_account[key]
                c["n"] += 1
                c["in_cluster"] += (m.get("cluster_size") or 1) >= 2
                c["coord"] += (m.get("cluster_authors") or 1) >= 10
                for name in labels:
                    c[name] += 1
                if m.get("account_age_days_at_post") is not None:
                    ages[key] = min(ages.get(key, 10 ** 9), m["account_age_days_at_post"])

    account_columns = ["authorKey", "platforms", *ACCOUNT_COLUMNS, "min_account_age_days", "cluster_share", "coord_share",
                       *[f"n_{n.lower()}" for n in MODEL_LABELS], "candidate_segment", "buzzer_label", "buzzer_type"]
    with (out / "accounts-master.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(account_columns)
        for key, a in accounts.items():
            c = per_account.get(key)
            if not c:
                continue
            n = c["n"]
            burst = a.get("max_burst_5min")
            tags = []
            if c["JUDOL_PROMO"]:
                tags.append("judol_spammer")
            if c["coord"] / n >= 0.5 and n >= 3:
                tags.append("copypaste_campaign")
            if burst is not None and burst >= 10:
                tags.append("burst")
            if n >= 20 and (a.get("duplicate_ratio") or 0) < 0.1 and not c["coord"]:
                tags.append("heavy_organic")
            verdict = verdicts.get(key, ("", ""))
            writer.writerow([key, "|".join(a["platforms"]), *[short(a.get(col)) for col in ACCOUNT_COLUMNS], short(ages.get(key)),
                             round(c["in_cluster"] / n, 3), round(c["coord"] / n, 3), *[c[name] for name in MODEL_LABELS], "|".join(tags), *verdict])

    (out / "columns.md").write_text(COLUMNS_DOC, encoding="utf-8")
    print(f"{rows_written:,} messages, {len(per_account):,} accounts -> {out}")


COLUMNS_DOC = """# Kolom buzzer-master

## buzzer-master.csv.gz (satu baris per pesan)
| Kolom | Arti |
|---|---|
| message_id | ID pesan (di --shareable: hash) |
| platform, source_type | youtube, youtube-live, x, threads, tiktok; comment/reply/post/live_chat |
| authorKey | ID akun ber-hash dengan salt rahasia |
| created_at, time_precision | waktu posting dan presisinya (coarse = hanya tanggal kasar) |
| account_age_days_at_post | umur akun saat memposting (kosong jika tidak ada) |
| text | teks pesan (tidak ada di --shareable) |
| is_reply, off_thread | membalas pesan lain; pesan di luar thread asal |
| like_count, reply_count | interaksi |
| cluster_id, cluster_size, cluster_authors | teks yang sama diposting berapa kali, oleh berapa akun |
| cluster_span_minutes, cluster_young_author_share | rentang waktu klaster dan porsi akun muda |
| model_labels | label dari model (JUDOL_PROMO, TEMPLAT, TOXIC, SARA, HUKUMAN_MATI); tebakan, bukan manusia |
| judol_promo_score | skor model JUDOL_PROMO bila terlabel |
| judged_labels | label hasil penilaian per baris (hanya sebagian kecil pesan); jangan dicampur dengan model_labels |
| split | train/validation/test dari korpus |
| acct_* | fitur akun yang sama untuk semua pesan akun itu (lihat accounts-master.csv) |
| acct_buzzer_label, acct_buzzer_type | verdict akun dari penilai (kosong sampai ada audit/buzzer-labels.csv) |

## accounts-master.csv (satu baris per akun)
Fitur perilaku (messages, threads, active_span_days, max_burst_5min, median_gap_seconds, gap_variation, hour_entropy, duplicate_ratio,
reply_ratio, url_ratio, gambling_lexicon_ratio, off_thread_ratio), min_account_age_days, cluster_share, coord_share, jumlah pesan per label model
(n_*), candidate_segment (aturan eksplorasi, bukan label), buzzer_label dan buzzer_type (dari penilai).
"""

if __name__ == "__main__":
    main()
