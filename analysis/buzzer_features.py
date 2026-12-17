#!/usr/bin/env python3
"""Account and network features for buzzer labelling and modelling (layers L2-L4 of docs/negative-segments.md).

  python buzzer_features.py [--corpus data/corpus] [--out data/export/buzzer-eda]

Reads  data/corpus/messages.jsonl, data/corpus/accounts.jsonl
       <out>/annotation-sample.csv (optional: only to cut annotation-extra.csv)
Writes <out>/account-extra.csv       one row per account with >= 2 messages (pseudonymous authorKey, no text, no dates)
       <out>/annotation-extra.csv    the same columns for the accounts in annotation-sample.csv and annotation-sample-round*.csv
                                     (read by the web app; pick_buzzer_round2.py refreshes it without recomputing everything)
       <out>/communities.csv         one row per network community of >= 2 accounts

What is new compared with accounts.jsonl (which already has bursts, gaps, hour entropy and duplicate ratios):
  L2  account snapshot turned into numbers: followers, following, follow ratio, posts per day, default avatar, bio, handle shape
  L3  top_thread_share (how much of the activity sits on one post), reply latency to the parent message,
      longest silence and a burst right after it (bought or reactivated accounts)
  L4  co-thread: two accounts replying to the same post within WINDOW_THREAD seconds, on several different posts;
      co-text: two accounts posting the same text (same cluster) within WINDOW_TEXT seconds, for several different texts;
      co-hashtag: the same hashtag within WINDOW_TEXT seconds on at least MIN_CO_TAGS different days (a window with more than
      CAP_TAG accounts is a trend, not a signal); co-link: the same link (t.co and platform hosts left out) within WINDOW_TEXT
      seconds for at least MIN_CO_URLS links. X stores links as t.co, so co-link mostly comes from other platforms;
      communities = connected groups over those links, with how uniform they are (created the same week, default avatars)

Every link needs repetition across *different* posts or texts: meeting once under a viral post is normal.
Live chat (TikTok, YouTube live) is left out of the timing links because a live audience is synchronous by nature,
and coarse YouTube timestamps ("2 days ago") are left out of everything that needs time.
All of this is evidence for a person to weigh, not a label. Needs numpy (analysis/.venv has it).
"""

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import statistics
import time

import numpy as np

import build_corpus as corpus

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LIVE_PLATFORMS = {"youtube-live", "tiktok"}
MIN_MESSAGES = 2
WINDOW_THREAD = 300  # seconds: replies to the same post this close together count as co-activity
WINDOW_TEXT = 3600  # seconds: the same text from two accounts this close together counts as co-posting
CAP_THREAD = 20  # a window with more accounts than this is a crowd under a viral post, not a signal
CAP_TEXT = 200
MIN_CO_THREADS = 3  # a link needs co-activity on at least this many different posts
MIN_CO_TEXTS = 2  # or the same timing on at least this many different texts
MIN_CO_TAGS = 3  # or the same hashtag within WINDOW_TEXT on at least this many different days (one tweet carries several
                 # hashtags and one trend is normal, so hashtags are counted per day, not per tag)
CAP_TAG = 50
MIN_CO_URLS = 2  # or the same link within WINDOW_TEXT, for at least this many different links
HASHTAG = re.compile(r"#(\w{2,})")
URL = re.compile(r"https?://[^\s]+", re.I)
COMMON_HOSTS = frozenset({"t.co", "youtu.be", "youtube.com", "m.youtube.com", "x.com", "twitter.com", "instagram.com", "tiktok.com",
                          "vt.tiktok.com", "facebook.com", "google.com", "threads.net", "threads.com", "wikipedia.org"})
FAST_REPLY_SECONDS = 120
SILENCE_DAYS = 90
PARENT = re.compile(r'"parent_id": "([^"]+)"')

COLUMNS = ["authorKey", "platform", "followers", "following", "follow_ratio", "posts_count", "posts_per_day", "account_age_days",
           "is_verified", "has_default_avatar", "has_bio", "bio_length", "bio_has_url", "handle_digit_ratio", "handle_trailing_digits",
           "brand_like_name", "top_thread_share", "timed_replies", "median_reply_seconds", "fast_reply_share", "longest_silence_days",
           "burst_after_silence", "co_thread_partners", "co_thread_max_shared", "co_text_partners", "co_text_max_shared",
           "co_tag_partners", "co_tag_max_shared", "co_url_partners", "co_url_max_shared", "community_id", "community_size", "community_same_week_share", "community_default_avatar_share", "community_median_followers"]
COMMUNITY_COLUMNS = ["community_id", "size", "platforms", "links", "co_thread_links", "co_text_links", "co_tag_links", "co_url_links",
                     "with_creation_date",
                     "same_week_share", "default_avatar_share", "median_followers", "young_share", "members_sample"]


def short(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return round(value, 3)
    return value


def first(*values):
    return next((value for value in values if value is not None), None)


# ---------- L2: the account snapshot ----------

def snapshot_features(account):
    """Numbers from one accounts.jsonl row. Missing fields stay None: the platform did not give them."""
    followers = first(account.get("followersCount"), account.get("subscriberCount"))
    following = account.get("followingCount")
    posts = first(account.get("postsCount"), account.get("videoCount"))
    created, observed = corpus.parse_time(account.get("accountCreatedAt")), corpus.parse_time(account.get("observedAt"))
    age = (observed - created) / 86400 if created is not None and observed is not None and observed >= created else None
    brand = None
    if account.get("handleHasBrandPattern") is not None or account.get("displayNameHasBrandPattern") is not None:
        brand = bool(account.get("handleHasBrandPattern") or account.get("displayNameHasBrandPattern"))
    return {
        "followers": followers,
        "following": following,
        "follow_ratio": following / (followers + 1) if followers is not None and following is not None else None,
        "posts_count": posts,
        "posts_per_day": posts / max(age, 1) if posts is not None and age is not None else None,
        "account_age_days": age,
        "is_verified": account.get("isVerified"),
        "has_default_avatar": account.get("hasDefaultAvatar"),
        "has_bio": account.get("hasBio"),
        "bio_length": account.get("bioLength"),
        "bio_has_url": account.get("bioHasUrl"),
        "handle_digit_ratio": account.get("handleDigitRatio"),
        "handle_trailing_digits": account.get("handleTrailingDigits"),
        "brand_like_name": brand,
    }


def creation_week(account):
    created = corpus.parse_time(account.get("accountCreatedAt"))
    return None if created is None else int(created // (7 * 86400))


# ---------- reading the corpus ----------

def load_accounts(path, min_messages):
    keys, index, snapshots = [], {}, []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            account = json.loads(line)
            if (account.get("messages") or 0) < min_messages:
                continue
            index[account["authorKey"]] = len(keys)
            keys.append(account["authorKey"])
            snapshots.append(account)
    return keys, index, snapshots


def parent_ids(path):
    """First pass: which message ids are ever replied to (regex only, no JSON parsing)."""
    found = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            match = PARENT.search(line)
            if match and match.group(1) not in found:
                found[match.group(1)] = len(found)
    return found


def tags_and_links(text):
    """Hashtags (lowercased) and links (host lowercased, trailing punctuation cut, wrapper and platform hosts left out)."""
    tags = {tag.lower() for tag in HASHTAG.findall(text or "")}
    links = set()
    for raw in URL.findall(text or ""):
        url = raw.rstrip(".,;:!?)]}\"'")
        scheme, _, rest = url.partition("://")
        host, _, path = rest.partition("/")
        host = host.lower().removeprefix("www.")
        if host and host not in COMMON_HOSTS:
            links.add(f"{host}/{path}".rstrip("/"))
    return tags, links


def scan_messages(path, author_index, parents):
    """Second pass: one compact row per message of a kept account, plus the time of every message that is a parent."""
    threads, clusters, tags, links = {}, {}, {}, {}
    tag_events, link_events = ([], [], []), ([], [], [])  # (author, tag or link, time) of timed, non-live messages
    columns = {name: [] for name in ("author", "thread", "stamp", "cluster", "live", "parent", "post")}
    parent_time = np.full(len(parents), -1, dtype=np.int64)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            message = json.loads(line)
            precise = (message.get("time_precision") or "") != "coarse"
            when = corpus.parse_time(message.get("created_at")) if precise else None
            slot = parents.get(message["id"])
            if slot is not None and when is not None:
                parent_time[slot] = int(when)
            a = author_index.get(message.get("author_key"))
            if a is None:
                continue
            columns["author"].append(a)
            columns["thread"].append(threads.setdefault(message.get("thread_id") or "", len(threads)))
            columns["stamp"].append(-1 if when is None else int(when))
            cluster_id = message.get("cluster_id")
            columns["cluster"].append(-1 if not cluster_id else clusters.setdefault(cluster_id, len(clusters)))
            columns["live"].append(message["platform"] in LIVE_PLATFORMS)
            columns["post"].append(message.get("source_type") == "post")
            columns["parent"].append(parents.get(message.get("parent_id"), -1) if message.get("parent_id") else -1)
            if when is not None and message["platform"] not in LIVE_PLATFORMS:
                found_tags, found_links = tags_and_links(message.get("text"))
                for events, table, values in ((tag_events, tags, found_tags), (link_events, links, found_links)):
                    for value in values:
                        events[0].append(a)
                        events[1].append(table.setdefault(value, len(table)))
                        events[2].append(int(when))
    author = np.asarray(columns["author"], dtype=np.int32)
    thread = np.asarray(columns["thread"], dtype=np.int32)
    stamp = np.asarray(columns["stamp"], dtype=np.int64)
    cluster = np.asarray(columns["cluster"], dtype=np.int32)
    live = np.asarray(columns["live"], dtype=bool)
    parent = np.asarray(columns["parent"], dtype=np.int32)
    post = np.asarray(columns["post"], dtype=bool)
    return {"author": author, "thread": thread, "stamp": stamp, "cluster": cluster, "live": live, "parent": parent, "post": post,
            "parent_time": parent_time, "threads": len(threads), "clusters": len(clusters),
            "tag_events": tuple(np.asarray(v, dtype=t) for v, t in zip(tag_events, (np.int32, np.int32, np.int64))), "tags": len(tags),
            "link_events": tuple(np.asarray(v, dtype=t) for v, t in zip(link_events, (np.int32, np.int32, np.int64))), "links": len(links)}


# ---------- L3: behaviour ----------

def top_thread_share(author, thread, n_authors, n_threads):
    pairs, counts = np.unique(author.astype(np.int64) * max(n_threads, 1) + thread, return_counts=True)
    owner = (pairs // max(n_threads, 1)).astype(np.int64)
    top = np.zeros(n_authors, dtype=np.int64)
    np.maximum.at(top, owner, counts)
    total = np.bincount(author, minlength=n_authors)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, top / np.maximum(total, 1), np.nan)


def reply_latency(author, stamp, parent, parent_time, n_authors):
    """Per account: replies whose parent time is known, their median latency and the share answered within FAST_REPLY_SECONDS."""
    has = (parent >= 0) & (stamp >= 0)
    has[has] = parent_time[parent[has]] >= 0
    lag = stamp[has] - parent_time[parent[has]]
    who = author[has]
    keep = lag >= 0
    lag, who = lag[keep], who[keep]
    timed = np.bincount(who, minlength=n_authors)
    fast = np.bincount(who, weights=(lag <= FAST_REPLY_SECONDS).astype(float), minlength=n_authors)
    median = np.full(n_authors, np.nan)
    order = np.lexsort((lag, who))
    who, lag = who[order], lag[order]
    starts = np.flatnonzero(np.r_[True, who[1:] != who[:-1]]) if len(who) else np.empty(0, int)
    ends = np.r_[starts[1:], len(who)]
    for start, end in zip(starts, ends):
        median[who[start]] = float(np.median(lag[start:end]))
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(timed > 0, fast / np.maximum(timed, 1), np.nan)
    return timed, median, share


def silences(author, stamp, live, n_authors):
    """Longest gap between two timed messages, and how many messages followed within 7 days of a gap >= SILENCE_DAYS."""
    keep = (stamp >= 0) & ~live
    who, when = author[keep], stamp[keep]
    order = np.lexsort((when, who))
    who, when = who[order], when[order]
    longest = np.full(n_authors, np.nan)
    after = np.zeros(n_authors, dtype=np.int64)
    if len(who) < 2:
        return longest, after
    same = who[1:] == who[:-1]
    gaps = np.where(same, (when[1:] - when[:-1]) / 86400, -1.0)
    # gap i sits between message i and i+1 of the same account
    gap_owner = who[1:]
    valid = gaps >= 0
    np.fmax.at(longest, gap_owner[valid], gaps[valid])
    long_gap = np.flatnonzero(valid & (gaps >= SILENCE_DAYS))
    for i in long_gap:
        account, resumed = who[i + 1], when[i + 1]
        j = i + 1
        while j < len(who) and who[j] == account and when[j] - resumed <= 7 * 86400:
            j += 1
        after[account] = max(after[account], j - (i + 1))
    return longest, after


# ---------- L4: links between accounts ----------

_TRIU = {}


def triu(k):
    if k not in _TRIU:
        _TRIU[k] = np.triu_indices(k, 1)
    return _TRIU[k]


def co_activity(author, group, stamp, mask, window, cap, n_authors, n_groups, per_day=False):
    """Pairs of accounts active in the same group (post or text) within `window` seconds.

    Returns (pair keys a*n+b with a<b, number of different groups the pair met in). Two bucket grids, offset by half a
    window, catch pairs that straddle a bucket edge; a pair counts once per group however often it meets there.
    With per_day the count is of different days instead of different groups (used for hashtags).
    """
    a, g, t = author[mask].astype(np.int64), group[mask].astype(np.int64), stamp[mask]
    if len(a) < 2:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    keys, groups = [], []
    for offset in (0, window // 2):
        bucket = g * (int(t.max() // window) + 2 if len(t) else 1) + (t + offset) // window
        order = np.lexsort((a, bucket))
        b_sorted, a_sorted, g_sorted, t_sorted = bucket[order], a[order], g[order], t[order]
        distinct = np.r_[True, (b_sorted[1:] != b_sorted[:-1]) | (a_sorted[1:] != a_sorted[:-1])]
        b_sorted, a_sorted, g_sorted, t_sorted = b_sorted[distinct], a_sorted[distinct], g_sorted[distinct], t_sorted[distinct]
        starts = np.flatnonzero(np.r_[True, b_sorted[1:] != b_sorted[:-1]])
        sizes = np.diff(np.r_[starts, len(b_sorted)])
        for start, size in zip(starts[(sizes >= 2) & (sizes <= cap)], sizes[(sizes >= 2) & (sizes <= cap)]):
            members = a_sorted[start:start + size]
            left, right = triu(size)
            keys.append(members[left] * n_authors + members[right])
            label = t_sorted[start] // 86400 if per_day else g_sorted[start]
            groups.append(np.full(len(left), label, dtype=np.int64))
    if not keys:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    labels = np.concatenate(groups)
    span = int(labels.max()) + 1
    pair_group = np.unique(np.concatenate(keys) * span + labels)
    return np.unique(pair_group // span, return_counts=True)


def link_stats(pairs, weights, minimum, n_authors):
    """Per account: partners linked at least `minimum` times, and the strongest link."""
    strong = weights >= minimum
    left, right = pairs[strong] // n_authors, pairs[strong] % n_authors
    partners = np.bincount(np.r_[left, right], minlength=n_authors)
    best = np.zeros(n_authors, dtype=np.int64)
    np.maximum.at(best, np.r_[pairs // n_authors, pairs % n_authors], np.r_[weights, weights])
    return partners, best, np.c_[left, right]


def components(n, edges):
    parent = list(range(n))

    def find(node):
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    for left, right in edges:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(n)]) if n else np.empty(0, int)


def community_name(member_keys):
    return "c" + hashlib.sha1(min(member_keys).encode()).hexdigest()[:10]


# ---------- putting it together ----------

def build(corpus_dir, out_dir, min_messages=MIN_MESSAGES, log=print):
    started = time.time()
    keys, index, snapshots = load_accounts(corpus_dir / "accounts.jsonl", min_messages)
    n = len(keys)
    log(f"{n:,} accounts with >= {min_messages} messages ({time.time() - started:.0f}s)")
    parents = parent_ids(corpus_dir / "messages.jsonl")
    log(f"{len(parents):,} replied-to message ids ({time.time() - started:.0f}s)")
    m = scan_messages(corpus_dir / "messages.jsonl", index, parents)
    log(f"{len(m['author']):,} messages of those accounts ({time.time() - started:.0f}s)")

    top_share = top_thread_share(m["author"], m["thread"], n, m["threads"])
    timed, median_reply, fast_share = reply_latency(m["author"], m["stamp"], m["parent"], m["parent_time"], n)
    longest, after = silences(m["author"], m["stamp"], m["live"], n)

    timed_ok = (m["stamp"] >= 0) & ~m["live"]
    # the post itself is not co-activity with its repliers: answering a post fast is measured by the reply latency
    thread_pairs, thread_weights = co_activity(m["author"], m["thread"], m["stamp"], timed_ok & ~m["post"], WINDOW_THREAD, CAP_THREAD, n, m["threads"])
    text_pairs, text_weights = co_activity(m["author"], m["cluster"], m["stamp"], timed_ok & (m["cluster"] >= 0), WINDOW_TEXT, CAP_TEXT,
                                           n, m["clusters"])
    thread_partners, thread_best, thread_edges = link_stats(thread_pairs, thread_weights, MIN_CO_THREADS, n)
    text_partners, text_best, text_edges = link_stats(text_pairs, text_weights, MIN_CO_TEXTS, n)
    ta, tg, tt = m["tag_events"]
    tag_pairs, tag_weights = co_activity(ta, tg, tt, np.ones(len(ta), bool), WINDOW_TEXT, CAP_TAG, n, m["tags"], per_day=True)
    tag_partners, tag_best, tag_edges = link_stats(tag_pairs, tag_weights, MIN_CO_TAGS, n)
    ua, ug, ut = m["link_events"]
    url_pairs, url_weights = co_activity(ua, ug, ut, np.ones(len(ua), bool), WINDOW_TEXT, CAP_TEXT, n, m["links"])
    url_partners, url_best, url_edges = link_stats(url_pairs, url_weights, MIN_CO_URLS, n)
    log(f"links: {len(thread_edges):,} co-thread, {len(text_edges):,} co-text, {len(tag_edges):,} co-hashtag, {len(url_edges):,} co-link "
        f"({time.time() - started:.0f}s)")

    kinds = {"thread": thread_edges, "text": text_edges, "tag": tag_edges, "url": url_edges}
    present = [e for e in kinds.values() if len(e)]
    edges = np.concatenate(present) if present else np.empty((0, 2), int)
    linked = np.unique(edges.ravel()) if len(edges) else np.empty(0, int)
    local = {int(node): i for i, node in enumerate(linked)}
    roots = components(len(linked), [(local[int(a)], local[int(b)]) for a, b in edges])
    members = defaultdict(list)
    for i, root in enumerate(roots):
        members[int(root)].append(int(linked[i]))

    snapshot = [snapshot_features(account) for account in snapshots]
    community_of, community_rows = {}, []
    edge_kind = Counter()
    for kind, kind_edges in kinds.items():
        for a, b in kind_edges:
            edge_kind[(kind, int(roots[local[int(a)]]))] += 1
    for root, group in members.items():
        name = community_name([keys[i] for i in group])
        weeks = [w for w in (creation_week(snapshots[i]) for i in group) if w is not None]
        avatars = [snapshot[i]["has_default_avatar"] for i in group if snapshot[i]["has_default_avatar"] is not None]
        followers = [snapshot[i]["followers"] for i in group if snapshot[i]["followers"] is not None]
        ages = [snapshot[i]["account_age_days"] for i in group if snapshot[i]["account_age_days"] is not None]
        stats = {
            "size": len(group),
            "same_week_share": max(Counter(weeks).values()) / len(weeks) if len(weeks) >= 3 else None,
            "default_avatar_share": sum(avatars) / len(avatars) if len(avatars) >= 3 else None,
            "median_followers": statistics.median(followers) if len(followers) >= 3 else None,
        }
        for i in group:
            community_of[i] = (name, stats)
        community_rows.append([name, len(group), "|".join(sorted({(snapshots[i].get("platforms") or ["?"])[0] for i in group})),
                               sum(edge_kind[(kind, root)] for kind in kinds), *[edge_kind[(kind, root)] for kind in kinds],
                               len(weeks), short(stats["same_week_share"]), short(stats["default_avatar_share"]),
                               short(stats["median_followers"]), short(sum(a < 30 for a in ages) / len(ages) if len(ages) >= 3 else None),
                               "|".join(sorted(keys[i] for i in group)[:20])])
    community_rows.sort(key=lambda row: -row[1])

    def number(value):
        return "" if value is None or (isinstance(value, float) and np.isnan(value)) else short(float(value))

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for i, key in enumerate(keys):
        name, stats = community_of.get(i, ("", {}))
        s = snapshot[i]
        rows[key] = [key, (snapshots[i].get("platforms") or [""])[0], *[short(s[c]) for c in COLUMNS[2:16]],
                     number(top_share[i]), int(timed[i]), number(median_reply[i]), number(fast_share[i]), number(longest[i]),
                     int(after[i]), int(thread_partners[i]), int(thread_best[i]), int(text_partners[i]), int(text_best[i]),
                     int(tag_partners[i]), int(tag_best[i]), int(url_partners[i]), int(url_best[i]), name, stats.get("size", ""), short(stats.get("same_week_share")), short(stats.get("default_avatar_share")),
                     short(stats.get("median_followers"))]
    write_csv(out_dir / "account-extra.csv", COLUMNS, rows.values())
    write_csv(out_dir / "communities.csv", COMMUNITY_COLUMNS, community_rows)
    cut_annotation_extra(out_dir, rows)

    sizes = Counter(row[1] for row in community_rows)
    summary = {
        "accounts": n, "messages": int(len(m["author"])),
        "accounts_with_snapshot": sum(1 for s in snapshot if s["followers"] is not None or s["has_default_avatar"] is not None),
        "accounts_with_timed_replies": int((timed > 0).sum()),
        "co_thread_links": int(len(thread_edges)), "co_text_links": int(len(text_edges)),
        "co_hashtag_links": int(len(tag_edges)), "co_link_links": int(len(url_edges)),
        "linked_accounts": int(len(linked)), "communities": len(community_rows),
        "largest_communities": [row[1] for row in community_rows[:10]],
        "community_size_histogram": {str(k): v for k, v in sorted(sizes.items())[:15]},
        "seconds": round(time.time() - started),
    }
    (out_dir / "account-extra-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def sample_files(out_dir):
    """The samples the web app serves: round 1 and any later round."""
    return [path for path in (out_dir / "annotation-sample.csv", *sorted(out_dir.glob("annotation-sample-round*.csv"))) if path.exists()]


def cut_annotation_extra(out_dir, rows=None):
    """Write annotation-extra.csv: the account-extra.csv rows of every sampled account, in sample order."""
    if rows is None:
        with (out_dir / "account-extra.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            next(reader)
            rows = {row[0]: row for row in reader}
    wanted = []
    for path in sample_files(out_dir):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            wanted += [row["authorKey"] for row in csv.DictReader(stream)]
    if wanted:
        write_csv(out_dir / "annotation-extra.csv", COLUMNS, [rows[key] for key in dict.fromkeys(wanted) if key in rows])
    return len(wanted)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--corpus", default=str(PROJECT_ROOT / "data/corpus"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data/export/buzzer-eda"))
    parser.add_argument("--min-messages", type=int, default=MIN_MESSAGES)
    args = parser.parse_args()
    summary = build(Path(args.corpus), Path(args.out), args.min_messages)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
