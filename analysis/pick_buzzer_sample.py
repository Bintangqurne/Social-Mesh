#!/usr/bin/env python3
"""Draw the account sample that two people judge in the web app (judol / buzzer / normal).

  python pick_buzzer_sample.py [--per-segment 150] [--platforms x,threads] [--require-age] [--force]

Reads  data/export/buzzer-eda/accounts.csv         candidate segments
       data/export/dataset-all/messages.csv.gz     the first four texts of each candidate account
Writes data/export/buzzer-eda/annotation-sample.csv

Out of scope for the labelling, so dropped before the sample is cut (and counted in the printout):
  - accounts whose shown texts are clearly not Indonesian (the spec is one language)
  - accounts whose shown texts are clearly crypto promotion
Both filters are deliberately cautious: anything doubtful stays in, and the app has a "Buang" button for what slips through.

The sample must not change once people start judging, so the script refuses to overwrite an existing sample without --force.
"""

import argparse
import csv
from collections import Counter, defaultdict
import gzip
import random
import re

import train_silver as silver

EXPORT = silver.PROJECT_ROOT / "data/export"
SAMPLE = EXPORT / "buzzer-eda" / "annotation-sample.csv"
SEGMENTS = ("judol_spammer", "copypaste_campaign", "burst", "heavy_organic", "none")
SEED = 20261017
OVERSAMPLE = 3  # candidates drawn per kept account, so the filters can drop some
MENTION = re.compile(r"@[\w.]+")
WORD = re.compile(r"[a-zA-Z']+")
INDONESIAN = set("""yang dan di ke dari ini itu untuk dengan tidak ada akan saya aku kamu kita kami mereka dia nya juga sudah udah belum
bisa harus atau karena kalau kalo jadi lagi saja aja pak bu bang mas mbak kak gak ga nggak ngga tak bukan apa siapa kenapa bagaimana gimana
banget sekali sangat lebih semua orang rakyat negara presiden semoga terima kasih mantap bagus keren sama seperti tapi tetapi masih pun lah
dong sih nih tuh ya iya yg dgn utk tdk jgn klo sdh blm bgt gue gua lu lo kok deh main menang hari malam bro bos""".split())
ENGLISH = set("""the and is are was were this that with for you your have has not but they their from what when where which would should
could will just about there been being into than then them these those because very really people think know want need good great love
thanks thank please all can get got one out like more time only also how why who i'm it's don't""".split())
CRYPTO = re.compile(
    r"\b(crypto|kripto|cryptocurrency|bitcoin|btc|ethereum|\beth\b|solana|altcoin|memecoin|meme coin|airdrop|presale|pre-sale|tokenomics|"
    r"staking|web3|defi|nft|blockchain|binance|bybit|okx|wallet address|whitelist|hodl|to the moon|diamond hand|bullish|bull run|pump)\b|\$[A-Z]{2,6}\b",
    re.I)


def language_votes(text):
    words = [w.lower() for w in WORD.findall(text)]
    return sum(w in INDONESIAN for w in words), sum(w in ENGLISH for w in words), len(words)


def out_of_scope(texts):
    """Reason to drop the account, or None. Cautious: only clear cases are dropped."""
    joined = " ".join(texts)
    letters = [c for c in joined if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.5:
        return "bukan huruf latin"
    indonesian, english, words = language_votes(joined)
    if words >= 8 and indonesian == 0 and english >= 3:
        return "bahasa inggris"
    if words >= 8 and english >= 4 and english >= 4 * max(1, indonesian):
        return "bahasa inggris"
    crypto_texts = sum(bool(CRYPTO.search(t)) for t in texts)
    if crypto_texts >= 2 and crypto_texts >= len(texts) / 2:
        return "crypto"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-segment", type=int, default=150)
    parser.add_argument("--platforms", default="", help="comma list, e.g. x,threads; empty = every platform")
    parser.add_argument("--require-age", action="store_true", help="only accounts whose account age is known (min_account_age_days)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing sample (verdicts already saved for dropped accounts become orphans)")
    args = parser.parse_args()
    if SAMPLE.exists() and not args.force:
        raise SystemExit(f"{SAMPLE} already exists. The sample must stay fixed while it is being judged; pass --force to redraw it.")

    platforms = {p.strip() for p in args.platforms.split(",") if p.strip()}
    pools = defaultdict(list)
    with (EXPORT / "buzzer-eda" / "accounts.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["messages"]) < 3:
                continue
            if platforms and row["platform"] not in platforms:
                continue
            if args.require_age and row["min_account_age_days"] in ("", "None", "nan"):
                continue
            for tag in (row["candidate_segment"].split("|") if row["candidate_segment"] else ["none"]):
                pools[tag].append(row)

    random.seed(SEED)
    candidates, order = {}, []
    for tag in SEGMENTS:
        group = sorted(pools[tag], key=lambda r: r["authorKey"])
        random.shuffle(group)
        taken = 0
        for row in group:
            if row["authorKey"] in candidates:
                continue
            candidates[row["authorKey"]] = (tag, row)
            order.append(row["authorKey"])
            taken += 1
            if taken >= args.per_segment * OVERSAMPLE:
                break

    texts = defaultdict(list)
    csv.field_size_limit(10 ** 9)
    with gzip.open(EXPORT / "dataset-all" / "messages.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        key_at, text_at = header.index("authorKey"), header.index("text")
        for row in reader:
            key = row[key_at]
            if key in candidates and len(texts[key]) < 4:
                text = MENTION.sub("@user", " ".join(row[text_at].split()))[:140]
                if text:
                    texts[key].append(text)

    kept, dropped, per_segment = [], Counter(), Counter()
    for key in order:
        tag, row = candidates[key]
        if per_segment[tag] >= args.per_segment:
            continue
        reason = out_of_scope(texts[key]) if texts[key] else "tanpa teks"
        if reason:
            dropped[(tag, reason)] += 1
            continue
        per_segment[tag] += 1
        kept.append((tag, row))
    random.shuffle(kept)

    with SAMPLE.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["authorKey", "platform", "sampled_from", "messages", "coord_share", "duplicate_ratio", "max_burst_5min", "min_account_age_days",
                         "text_1", "text_2", "text_3", "text_4", "buzzer_label", "buzzer_type", "notes"])
        for tag, row in kept:
            shown = texts[row["authorKey"]] + [""] * (4 - len(texts[row["authorKey"]]))
            writer.writerow([row["authorKey"], row["platform"], tag, row["messages"], row["coord_share"], row["duplicate_ratio"], row["max_burst_5min"],
                             row["min_account_age_days"], *shown, "", "", ""])
    print(f"{len(kept)} accounts -> {SAMPLE}")
    print("per segment:", dict(per_segment))
    print("per platform:", dict(Counter(row["platform"] for _, row in kept).most_common()))
    print("dropped before the cut:", {f"{tag}/{reason}": count for (tag, reason), count in sorted(dropped.items())})


if __name__ == "__main__":
    main()
