#!/usr/bin/env python3
"""Package the buzzer dataset for sharing (data/export/buzzer-dataset/).

  python export_buzzer_dataset.py

Files
  accounts.csv              one row per account with >= 3 messages: behaviour features + label counts + a rule-based
                            candidate segment (heuristic, NOT a label) + an empty buzzer_label column
  clusters.csv              texts posted many times: size, number of accounts, time span, young-account share, sample text
  annotation-sample.csv     ~600 accounts (150 per candidate segment, plus controls) with up to 4 texts each, to be judged
  README.md                 columns and caveats

Accounts are the salted pseudonymous authorKey; no usernames, no salt, no timestamps of single messages. Texts only appear in
annotation-sample.csv and clusters.csv (@mentions masked).
"""

from collections import Counter, defaultdict
import csv
import json
import random
import re

import train_silver as silver

CORPUS = silver.CORPUS
OUT = silver.PROJECT_ROOT / "data/export/buzzer-dataset"
MIN_MESSAGES = 3
PER_SEGMENT = 150
MENTION = re.compile(r"@[\w.]+")
SEED = 20261015
SEGMENTS = ("judol_spammer", "copypaste_campaign", "burst", "heavy_organic")


def mask(text):
    return MENTION.sub("@user", " ".join((text or "").split()))[:140]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    promo, toxic, sara = set(), set(), set()
    with (CORPUS / "labels-v3.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if '"labels": ["NONE"]' in line or '"labels": ["TEMPLAT"]' in line:
                continue
            record = json.loads(line)
            for label, bucket in (("JUDOL_PROMO", promo), ("TOXIC", toxic), ("SARA", sara)):
                if label in record["labels"]:
                    bucket.add(record["message_id"])

    features = {}
    with (CORPUS / "accounts.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["messages"] >= MIN_MESSAGES:
                features[row["authorKey"]] = row

    counts = defaultdict(Counter)
    platform_of, age_of = {}, {}
    texts = defaultdict(list)
    with (CORPUS / "messages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            message = json.loads(line)
            key = message.get("author_key")
            if key not in features:
                continue
            c = counts[key]
            c["n"] += 1
            platform_of[key] = message["platform"]
            age = message.get("account_age_days_at_post")
            if age is not None and (key not in age_of or age < age_of[key]):
                age_of[key] = age
            if (message.get("cluster_size") or 1) >= 2:
                c["in_cluster"] += 1
            if (message.get("cluster_authors") or 1) >= 10:
                c["coord"] += 1
            c["promo"] += message["id"] in promo
            c["toxic"] += message["id"] in toxic
            c["sara"] += message["id"] in sara
            if len(texts[key]) < 30:
                texts[key].append(message["text"] or "")

    rows = []
    for key, f in features.items():
        c = counts[key]
        n = c["n"] or f["messages"]
        row = {
            "authorKey": key, "platform": platform_of.get(key, (f["platforms"] or ["?"])[0]), "messages": n, "threads": f["threads"],
            "min_account_age_days": age_of.get(key, ""), "active_span_days": f["active_span_days"] if f["active_span_days"] is not None else "",
            "max_burst_5min": f["max_burst_5min"] if f["max_burst_5min"] is not None else "",
            "hour_entropy": f["hour_entropy"] if f["hour_entropy"] is not None else "",
            "duplicate_ratio": f["duplicate_ratio"], "reply_ratio": f["reply_ratio"], "url_ratio": f["url_ratio"],
            "gambling_lexicon_ratio": f["gambling_lexicon_ratio"], "cluster_share": round(c["in_cluster"] / n, 3),
            "coord_share": round(c["coord"] / n, 3), "judol_promo_messages": c["promo"], "toxic_share": round(c["toxic"] / n, 3),
            "sara_messages": c["sara"],
        }
        tags = []
        if c["promo"] >= 1:
            tags.append("judol_spammer")
        if row["coord_share"] >= 0.5:
            tags.append("copypaste_campaign")
        if row["max_burst_5min"] != "" and row["max_burst_5min"] >= 10:
            tags.append("burst")
        if n >= 20 and row["duplicate_ratio"] < 0.1 and c["coord"] == 0:
            tags.append("heavy_organic")
        row["candidate_segment"] = "|".join(tags)
        row["buzzer_label"] = ""
        rows.append(row)
    rows.sort(key=lambda r: (-r["messages"], r["authorKey"]))
    with (OUT / "accounts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (OUT / "clusters.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cluster_id", "messages", "accounts", "threads", "platforms", "first_seen", "span_minutes", "young_account_share", "sample_text"])
        for line in (CORPUS / "clusters.jsonl").read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            if c["authors"] >= 3:
                writer.writerow([c["cluster_id"], c["size"], c["authors"], c["threads"], "|".join(c["platforms"]), c["first_seen"],
                                 c["span_minutes"], "" if c.get("young_author_share") is None else c["young_author_share"], mask(c["sample_text"])])

    random.seed(SEED)
    pool = defaultdict(list)
    for r in rows:
        tags = r["candidate_segment"].split("|") if r["candidate_segment"] else ["none"]
        for t in tags:
            pool[t].append(r)
    sample, seen = [], set()
    for tag in (*SEGMENTS, "none"):
        group = pool[tag]
        random.shuffle(group)
        taken = 0
        for r in group:
            if r["authorKey"] in seen:
                continue
            seen.add(r["authorKey"])
            sample.append((tag, r))
            taken += 1
            if taken >= PER_SEGMENT:
                break
    random.shuffle(sample)
    with (OUT / "annotation-sample.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["authorKey", "platform", "sampled_from", "messages", "coord_share", "duplicate_ratio", "max_burst_5min", "min_account_age_days",
                         "text_1", "text_2", "text_3", "text_4", "buzzer_label", "buzzer_type", "notes"])
        for tag, r in sample:
            picked = [mask(t) for t in texts[r["authorKey"]][:4]]
            picked += [""] * (4 - len(picked))
            writer.writerow([r["authorKey"], r["platform"], tag, r["messages"], r["coord_share"], r["duplicate_ratio"], r["max_burst_5min"],
                             r["min_account_age_days"], *picked, "", "", ""])
    by_segment = Counter(r["candidate_segment"] or "none" for r in rows)
    print(f"accounts.csv: {len(rows):,}  annotation-sample.csv: {len(sample)}  segments: {dict(by_segment.most_common(8))}")


if __name__ == "__main__":
    main()
