#!/usr/bin/env python3
"""Find candidate patterns in the corpus built by build_corpus.py.

Reads  data/corpus/{messages,accounts,clusters}.jsonl
Writes data/corpus/
  patterns.json     distinctive terms, brand-like tokens, shared domains, account groups, creation-date spikes
  suspects.jsonl    accounts backed by evidence from two or more independent families

Everything here is a CANDIDATE for manual review, not a label. A buzzer or spam
verdict needs a person to look; opinions that merely repeat a popular slogan are
common and legitimate. Standard library only. Run: npm run corpus:patterns
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlparse

import build_corpus as corpus

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LIVE_PLATFORMS = {"youtube-live", "tiktok"}
BRAND_TOKEN = re.compile(r"^[a-z]{3,}\d{2,4}$")
DOMAIN = re.compile(r"(?:https?://)?((?:[a-z0-9-]+\.)+[a-z]{2,})(?:/\S*)?", re.I)
MIN_TERM_COUNT = 5
# Hosts everyone links to; sharing them says nothing. t.co is X wrapping every link.
COMMON_HOSTS = frozenset({"t.co", "youtu.be", "youtube.com", "x.com", "twitter.com", "instagram.com", "tiktok.com",
                          "facebook.com", "google.com", "threads.net", "threads.com", "wikipedia.org"})


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def tokens_of(text):
    words = corpus.cluster_text(text).split()
    return set(words) | {f"{a} {b}" for a, b in zip(words, words[1:])}


def joined_fragments(text):
    """Re-join words split to dodge filters: 'Garu da Ho ki' -> 'garudahoki'.

    Only windows with at least two very short pieces count, so ordinary adjacent
    words are not glued together.
    """
    words = corpus.cluster_text(text).split()
    joined = set()
    for start in range(len(words)):
        for size in (3, 4, 5, 6):
            window = words[start:start + size]
            if len(window) < size:
                break
            if sum(len(word) <= 3 for word in window) >= 2 and 6 <= len("".join(window)) <= 16:
                joined.add("".join(window))
    return joined


def z_scores(foreground, background, fg_total, bg_total):
    """Terms over-represented in the foreground, scored by a smoothed log-odds z value."""
    scored = []
    for term, a in foreground.items():
        if a < MIN_TERM_COUNT:
            continue
        b = background.get(term, 0)
        odds = math.log((a + 0.5) / (fg_total - a + 0.5)) - math.log((b + 0.5) / (bg_total - b + 0.5))
        error = math.sqrt(1 / (a + 0.5) + 1 / (fg_total - a + 0.5) + 1 / (b + 0.5) + 1 / (bg_total - b + 0.5))
        scored.append((odds / error, term, a, b))
    return [{"term": term, "z": round(z, 1), "foreground": a, "background": b}
            for z, term, a, b in sorted(scored, reverse=True)]


def components(edges):
    """Connected groups of accounts that repeatedly post the same texts."""
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left, right in edges:
        parent[find(left)] = find(right)
    groups = defaultdict(set)
    for node in list(parent):
        groups[find(node)].add(node)
    return [group for group in groups.values() if len(group) >= 2]


def scan_messages(path, background_every):
    fg, bg, fg_split, bg_split = Counter(), Counter(), Counter(), Counter()
    fg_total = bg_total = 0
    cluster_authors = defaultdict(set)
    brands, domains = defaultdict(set), defaultdict(set)
    for index, row in enumerate(read_jsonl(path)):
        author = row["author_key"]
        coordinated = row["cluster_authors"] >= 5
        if coordinated:
            fg.update(tokens_of(row["text"]))
            fg_split.update(joined_fragments(row["text"]))
            fg_total += 1
        elif row["cluster_size"] == 1 and index % background_every == 0:
            bg.update(tokens_of(row["text"]))
            bg_split.update(joined_fragments(row["text"]))
            bg_total += 1
        if author and row["cluster_id"] and 2 <= row["cluster_authors"] <= 50:
            cluster_authors[row["cluster_id"]].add(author)
        if "gambling_lexicon" in row["flags"] or "contact" in row["flags"]:
            folded = unicodedata.normalize("NFKC", row["text"]).lower()
            for token in re.findall(r"[a-z]+\d{2,4}", folded):
                if BRAND_TOKEN.match(token):
                    brands[token].add(author or row["id"])
            for match in DOMAIN.finditer(folded):
                host = match.group(1).removeprefix("www.")
                if "." in host and host.rsplit(".", 1)[-1].isalpha() and host not in COMMON_HOSTS:
                    domains[host].add(author or row["id"])
    return fg, bg, fg_total, bg_total, cluster_authors, brands, domains, fg_split, bg_split


def author_groups(cluster_authors, texts, min_shared):
    """Accounts that appear together in at least `min_shared` repeated-text clusters."""
    pairs = Counter()
    for authors in cluster_authors.values():
        ordered = sorted(authors)
        for i, left in enumerate(ordered):
            for right in ordered[i + 1:]:
                pairs[(left, right)] += 1
    edges = [pair for pair, shared in pairs.items() if shared >= min_shared]
    groups = []
    for group in components(edges):
        shared = [cid for cid, authors in cluster_authors.items() if len(authors & group) >= 2]
        groups.append({"accounts": len(group), "shared_clusters": len(shared),
                       "sample_texts": [texts.get(cid, "")[:100] for cid in shared[:3]], "members": sorted(group)})
    return sorted(groups, key=lambda item: -item["accounts"])


def share(accounts, test):
    """Share of accounts passing `test`, counting only accounts where the field is known."""
    known = [account for account in accounts if test(account) is not None]
    return round(sum(bool(test(account)) for account in known) / len(known), 2) if known else None


def audience(account):
    value = account.get("followersCount")
    return value if value is not None else account.get("subscriberCount")


def date_spikes(created_by_day, minimum=30):
    """Days on which unusually many accounts of one platform were created.

    `created_by_day` maps (platform, day) to account rows. Platforms are compared only
    with themselves: YouTube opens a channel the first time someone comments, so new
    channels are common there in a way they are not on X.

    A spike alone proves nothing. `mean_duplicate_ratio` says whether those accounts
    actually repeat other accounts' texts; organic crowds stay near zero.
    """
    by_platform = defaultdict(dict)
    for (platform, day), accounts in created_by_day.items():
        by_platform[platform][day] = accounts
    spikes = []
    for platform, days in by_platform.items():
        counts = [len(accounts) for accounts in days.values()]
        if len(counts) < 10:
            continue
        mean = sum(counts) / len(counts)
        deviation = math.sqrt(sum((c - mean) ** 2 for c in counts) / len(counts)) or 1
        for day, accounts in days.items():
            z = (len(accounts) - mean) / deviation
            if len(accounts) < minimum or z < 4:
                continue
            repeats = [a["duplicate_ratio"] for a in accounts if a.get("duplicate_ratio") is not None]
            spikes.append({
                "platform": platform, "day": day, "accounts": len(accounts), "z": round(z, 1),
                "mean_duplicate_ratio": round(sum(repeats) / len(repeats), 3) if repeats else None,
                "default_avatar_share": share(accounts, lambda a: a.get("hasDefaultAvatar")),
                "brand_handle_share": share(accounts, lambda a: a.get("handleHasBrandPattern")),
                "low_audience_share": share(accounts, lambda a: None if audience(a) is None else audience(a) < 20),
            })
    return sorted(spikes, key=lambda item: -(item["mean_duplicate_ratio"] or 0))


def families(account, in_group):
    """Independent kinds of evidence for one account."""
    found = {}
    if account.get("messages", 0) >= 5 and (account.get("duplicate_ratio") or 0) >= 0.5:
        found["text"] = f"{round(account['duplicate_ratio'] * 100)}% of {account['messages']} messages repeat other accounts' texts"
    created, first = corpus.parse_time(account.get("accountCreatedAt")), corpus.parse_time(account.get("first_seen"))
    followers, following = account.get("followersCount"), account.get("followingCount")
    reasons = []
    if created is not None and first is not None and 0 <= (first - created) / 86400 < 30:
        reasons.append(f"account was {round((first - created) / 86400)} days old at first message")
    if account.get("handleHasBrandPattern") or account.get("displayNameHasBrandPattern"):
        reasons.append("gambling-brand-like name")
    if followers is not None and following is not None and followers < 50 and following >= max(100, 20 * max(followers, 1)):
        reasons.append(f"follows {following} but has {followers} followers")
    if reasons:
        found["account"] = "; ".join(reasons)
    if not LIVE_PLATFORMS & set(account.get("platforms", [])) and (account.get("max_burst_5min") or 0) >= 10:
        found["timing"] = f"{account['max_burst_5min']} messages within 5 minutes"
    if in_group:
        found["network"] = f"posts the same texts as {in_group - 1} other account(s) across several clusters"
    return found


def discover(corpus_dir, background_every, min_shared, top):
    fg, bg, fg_total, bg_total, cluster_authors, brands, domains, fg_split, bg_split = scan_messages(corpus_dir / "messages.jsonl", background_every)
    texts = {cluster["cluster_id"]: cluster["sample_text"] for cluster in read_jsonl(corpus_dir / "clusters.jsonl")}
    groups = author_groups(cluster_authors, texts, min_shared)
    group_size = {member: group["accounts"] for group in groups for member in group["members"]}

    created_by_day, suspects = defaultdict(list), []
    for account in read_jsonl(corpus_dir / "accounts.jsonl"):
        created = corpus.parse_time(account.get("accountCreatedAt"))
        if created is not None:
            created_by_day[(account.get("platform") or "unknown", datetime.fromtimestamp(created, timezone.utc).strftime("%Y-%m-%d"))].append(account)
        evidence = families(account, group_size.get(account["authorKey"], 0))
        if len(evidence) >= 2:
            suspects.append({"authorKey": account["authorKey"], "families": sorted(evidence), "evidence": evidence,
                             "platforms": account.get("platforms"), "messages": account.get("messages")})
    suspects.sort(key=lambda item: (-len(item["families"]), -(item["messages"] or 0)))

    for group in groups:
        group["members"] = group["members"][:20]  # keys only; enough to look the group up
    patterns = {
        "foreground_messages": fg_total, "background_messages": bg_total,
        "distinctive_terms_in_coordinated_clusters": z_scores(fg, bg, fg_total, bg_total)[:top],
        "split_word_terms": z_scores(fg_split, bg_split, fg_total, bg_total)[:top],
        "brand_like_tokens": sorted(({"token": token, "accounts": len(who)} for token, who in brands.items() if len(who) >= 3),
                                    key=lambda item: -item["accounts"])[:top],
        "domains_shared_by_accounts": sorted(({"domain": host, "accounts": len(who)} for host, who in domains.items() if len(who) >= 3),
                                             key=lambda item: -item["accounts"])[:top],
        "account_groups": groups[:top],
        "creation_date_spikes": date_spikes(created_by_day)[:top],
        "suspects": {"total": len(suspects), "by_families": dict(Counter(len(item["families"]) for item in suspects))},
    }
    (corpus_dir / "patterns.json").write_text(json.dumps(patterns, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (corpus_dir / "suspects.jsonl").open("w", encoding="utf-8") as stream:
        for item in suspects:
            stream.write(corpus.dumps_line(item) + "\n")
    return patterns


def main():
    parser = argparse.ArgumentParser(description="Discover candidate patterns in the corpus")
    parser.add_argument("--corpus", default=str(PROJECT_ROOT / "data/corpus"))
    parser.add_argument("--background-every", type=int, default=4, help="Use every Nth singleton message as the baseline")
    parser.add_argument("--min-shared-clusters", type=int, default=3)
    parser.add_argument("--top", type=int, default=40)
    args = parser.parse_args()
    patterns = discover(Path(args.corpus), args.background_every, args.min_shared_clusters, args.top)
    print(json.dumps({key: (value if not isinstance(value, list) else f"{len(value)} item(s)") for key, value in patterns.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
