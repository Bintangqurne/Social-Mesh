#!/usr/bin/env python3
"""Readable review of the network communities found by buzzer_features.py, for judging by hand which are campaigns.

  python review_communities.py [--top 25] [--uniform 15]

Reads  data/export/buzzer-eda/{communities.csv, account-extra.csv}
       data/export/dataset-all/{messages.csv.gz, clusters.csv}    texts, threads, times, model labels
       data/labels/buzzer.sqlite                                  verdicts already given to members
Writes data/export/buzzer-eda/community-review.md     one section per community: numbers, when it was active, which posts it
                                                       crowded, the texts it repeated, example messages, a first guess
       data/export/buzzer-eda/community-review.csv    one row per community with the guess and an empty `kesimpulan` column

Picks the largest communities plus the most uniform ones (accounts created the same week). The guess is a rule of thumb from
the numbers, written so a person can disagree with it quickly: it is not a label. The review holds other people's comments
(@mentions masked): keep it with the rest of data/, do not publish it.
"""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import re
import sqlite3

import train_silver as silver

ROOT = silver.PROJECT_ROOT
EDA = ROOT / "data/export/buzzer-eda"
ALL = ROOT / "data/export/dataset-all"
DATABASE = ROOT / "data/labels/buzzer.sqlite"
MENTION = re.compile(r"@[\w.]+")
TEXTS_PER_COMMUNITY = 6
LABELS = ("JUDOL_PROMO", "TOXIC", "SARA", "TEMPLAT")


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def link(thread_id):
    platform, _, code = thread_id.partition(":")
    if platform == "x":
        return f"https://x.com/i/status/{code}"
    if platform in ("youtube", "youtube-live"):
        return f"https://youtu.be/{code}"
    if platform == "threads":
        return f"https://www.threads.net/@_/post/{code}"
    return thread_id


def guess(row, labels, messages):
    """A first reading of what kind of group this is, from the numbers only."""
    kinds = []
    if messages and labels["JUDOL_PROMO"] / messages >= 0.2:
        kinds.append("spam judol")
    elif int(row["co_text_links"]) > int(row["co_thread_links"]):
        kinds.append("salin-tempel teks yang sama")
    else:
        kinds.append("membalas post yang sama bersamaan")
    same_week, avatar, followers = number(row["same_week_share"]), number(row["default_avatar_share"]), number(row["median_followers"])
    if same_week is not None and same_week >= 0.8:
        kinds.append("akun dibuat di minggu yang sama")
    if avatar is not None and avatar >= 0.5:
        kinds.append("banyak avatar bawaan")
    if followers is not None and followers < 20:
        kinds.append("follower sangat sedikit")
    return "; ".join(kinds)


def pick(communities, top, uniform):
    by_size = sorted(communities, key=lambda r: -int(r["size"]))
    chosen = by_size[:top]
    seen = {r["community_id"] for r in chosen}
    alike = [r for r in by_size if r["community_id"] not in seen and int(r["size"]) >= 4 and (number(r["same_week_share"]) or 0) >= 0.8]
    return chosen + alike[:uniform]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--top", type=int, default=25, help="largest communities to include")
    parser.add_argument("--uniform", type=int, default=15, help="extra communities whose accounts were created the same week")
    args = parser.parse_args()

    with (EDA / "communities.csv").open(encoding="utf-8", newline="") as stream:
        chosen = pick(list(csv.DictReader(stream)), args.top, args.uniform)
    wanted = {row["community_id"] for row in chosen}
    member_of = {}
    with (EDA / "account-extra.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["community_id"] in wanted:
                member_of[row["authorKey"]] = row["community_id"]

    verdicts = defaultdict(Counter)
    if DATABASE.exists():
        with sqlite3.connect(f"file:{DATABASE.as_posix()}?mode=ro", uri=True) as db:
            for key, verdict in db.execute("SELECT author_key, verdict FROM buzzer_labels"):
                if key in member_of:
                    verdicts[member_of[key]][verdict] += 1

    messages, labels = Counter(), defaultdict(Counter)
    first, last, days = {}, {}, defaultdict(Counter)
    threads, clusters = defaultdict(lambda: defaultdict(set)), defaultdict(lambda: defaultdict(set))
    texts = defaultdict(dict)  # community -> member -> first text
    csv.field_size_limit(10 ** 9)
    with gzip.open(ALL / "messages.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        at = {name: header.index(name) for name in ("authorKey", "thread_id", "created_at", "time_precision", "text", "cluster_id", "model_labels")}
        for row in reader:
            community = member_of.get(row[at["authorKey"]])
            if not community:
                continue
            member = row[at["authorKey"]]
            messages[community] += 1
            for label in row[at["model_labels"]].split("|"):
                if label in LABELS:
                    labels[community][label] += 1
            created = row[at["created_at"]]
            if created and row[at["time_precision"]] != "coarse":
                first[community] = min(first.get(community, created), created)
                last[community] = max(last.get(community, created), created)
                days[community][created[:10]] += 1
            threads[community][row[at["thread_id"]]].add(member)
            if row[at["cluster_id"]]:
                clusters[community][row[at["cluster_id"]]].add(member)
            text = MENTION.sub("@user", " ".join(row[at["text"]].split()))[:200]
            if text and member not in texts[community]:
                texts[community][member] = text

    needed = {cid for c in clusters.values() for cid, who in c.items() if len(who) >= 2}
    cluster_text = {}
    with (ALL / "clusters.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["cluster_id"] in needed:
                cluster_text[row["cluster_id"]] = (MENTION.sub("@user", " ".join(row["sample_text"].split()))[:200], row["accounts"])

    lines = ["# Tinjauan komunitas jaringan", "",
             "Dibuat oleh `analysis/review_communities.py`. Komunitas adalah kelompok akun yang berulang kali membalas post yang sama dalam 5 menit "
             "atau memposting teks yang sama dalam 1 jam (`analysis/buzzer_features.py`). **Dugaan** di tiap bagian hanya aturan kasar dari angka, "
             "bukan label: fans atau aktivis organik juga bisa berkumpul seperti ini. Isi kolom `kesimpulan` di `community-review.csv` setelah membaca.", "",
             "Berisi komentar orang lain (mention diganti @user). Jangan dipublikasikan.", ""]
    table = []
    for rank, row in enumerate(chosen, 1):
        cid, total = row["community_id"], messages[row["community_id"]]
        reading = guess(row, labels[cid], total)
        judged = verdicts[cid]
        busiest = days[cid].most_common(1)
        top_threads = sorted(threads[cid].items(), key=lambda item: -len(item[1]))[:3]
        shared_texts = sorted(((cid_, who) for cid_, who in clusters[cid].items() if len(who) >= 2), key=lambda item: -len(item[1]))[:3]
        label_share = ", ".join(f"{name} {labels[cid][name] / total:.0%}" for name in LABELS if total and labels[cid][name]) or "tidak ada"
        lines += [f"## {rank}. `{cid}`: {row['size']} akun, {row['platforms']}", "",
                  f"**Dugaan:** {reading}", "",
                  "| Angka | Nilai |", "|---|---|",
                  f"| Hubungan | {row['links']} ({row['co_thread_links']} membalas post sama, {row['co_text_links']} teks sama) |",
                  f"| Dibuat minggu yang sama | {fmt_share(row['same_week_share'])} (dari {row['with_creation_date']} akun yang umurnya diketahui) |",
                  f"| Avatar bawaan | {fmt_share(row['default_avatar_share'])} |",
                  f"| Median follower | {fmt_count(row['median_followers'])} |",
                  f"| Akun < 30 hari | {fmt_share(row['young_share'])} |",
                  f"| Pesan anggota di data | {fmt_count(total)} |",
                  f"| Aktif | {first.get(cid, '?')[:10]} sampai {last.get(cid, '?')[:10]}"
                  + (f"; tersibuk {busiest[0][0]} ({busiest[0][1]} pesan)" if busiest else "") + " |",
                  f"| Label model pada pesannya | {label_share} |",
                  f"| Sudah dinilai | {', '.join(f'{v} {n}' for v, n in judged.most_common()) or 'belum ada'} |", ""]
        if top_threads:
            lines += ["Post yang paling banyak dikunjungi bersama:", ""]
            lines += [f"- {link(thread)}: {len(who)} anggota" for thread, who in top_threads]
            lines.append("")
        if shared_texts:
            lines += ["Teks yang diposting beberapa anggota:", ""]
            for cluster_id, who in shared_texts:
                text, everyone = cluster_text.get(cluster_id, ("?", "?"))
                lines.append(f"- {len(who)} anggota (seluruh korpus: {everyone} akun): \"{text}\"")
            lines.append("")
        lines += ["Contoh pesan (satu per anggota):", ""]
        lines += [f"> {text}  " for text in list(texts[cid].values())[:TEXTS_PER_COMMUNITY]]
        lines.append("")
        table.append([cid, row["size"], row["platforms"], total, reading, fmt_share(row["same_week_share"]), row["median_followers"],
                      label_share, "|".join(f"{v}:{n}" for v, n in judged.most_common()), "|".join(link(t) for t, _ in top_threads), ""])

    (EDA / "community-review.md").write_text("\n".join(lines), encoding="utf-8")
    with (EDA / "community-review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["community_id", "size", "platforms", "messages", "dugaan", "same_week_share", "median_followers", "model_labels",
                         "sudah_dinilai", "top_posts", "kesimpulan"])
        writer.writerows(table)
    print(f"{len(chosen)} communities ({len(member_of)} accounts) -> {EDA / 'community-review.md'}")
    print("guesses:", dict(Counter(row[4].split(";")[0] for row in table)))


def fmt_count(value):
    value = number(value)
    return "tidak ada" if value is None else f"{value:,.0f}".replace(",", ".")


def fmt_share(value):
    value = number(value)
    return "tidak ada" if value is None else f"{value:.0%}"


if __name__ == "__main__":
    main()
