#!/usr/bin/env python3
"""Collect public X search results and the replies of the most-discussed ones.

Reuses the collector's extraction, so records carry pseudonymous authorKey values and
accounts.json holds account features; handles and names are never stored.
"""
import argparse, asyncio, json, re
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from playwright.async_api import async_playwright

import collector

BACKOFF_SECONDS = 15 * 60
JOBS_PATH = collector.OUTPUT_ROOT / "search-progress.json"


def load_jobs():
    try: return set(json.loads(JOBS_PATH.read_text(encoding="utf-8")))
    except FileNotFoundError: return set()


def load_metadata(directory):
    try: return json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError): return {}


def slug(query):
    return re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")[:40] or "query"


async def run_query(page, query, tab, args):
    directory = collector.OUTPUT_ROOT / f"search-{slug(query)}"
    records, accounts = collector.load_records(directory), collector.load_accounts(directory)
    progress = collector.load_progress(directory, {"query": query, "completedReplyPostIds": []})
    metadata = {"query": query, "collectionMethod": "authenticated-x-web-chrome-python-no-official-x-api", "authorIdentityStored": "pseudonymous", "includes": ["search results", "replies of the most-replied results"]}
    url = f"https://x.com/search?q={quote(query)}&src=typed_query" + ("&f=live" if tab == "live" else "")
    found = await collector.collect_route(page, url, None, None, "search_result", args.scrolls, accounts)
    records.update(found); collector.save(directory, records, accounts, progress, metadata)
    done = set(progress["completedReplyPostIds"])
    ranked = sorted((r for r in found.values() if r["id"] not in done), key=lambda r: -(r.get("replyCount") or 0))
    for row in ranked[: args.reply_posts]:
        if not row.get("replyCount") or collector.STATS["rateLimited"]: break
        records.update(await collector.collect_route(page, f"https://x.com/i/status/{row['id']}", None, row["id"], "source_detail", args.reply_scrolls, accounts, root_kind="search_result"))
        # A post whose replies were cut short by the rate limit stays pending so a later run finishes it.
        if collector.STATS["rateLimited"]: collector.save(directory, records, accounts, progress, metadata); break
        done.add(row["id"]); progress["completedReplyPostIds"] = sorted(done); progress["lastUpdated"] = collector.now()
        collector.save(directory, records, accounts, progress, metadata)
    print(f"{query!r} [{tab}]: +{len(found)} results, {len(records)} records and {len(accounts)} accounts in {directory.name}", flush=True)
    return len(found)


def deepen_candidates(limit):
    """Posts whose collected replies are far below the reply count X reports, biggest gap first."""
    gaps, seen = [], set()
    for directory in sorted(collector.OUTPUT_ROOT.glob("search-*")):
        records = collector.load_records(directory)
        deepened = set(collector.load_progress(directory, {}).get("deepenedPostIds", []))
        got = Counter(record.get("sourcePostId") for record in records.values() if record.get("recordType") == "comment")
        for record in records.values():
            reported = record.get("replyCount") or 0
            if record.get("recordType") != "search_result" or record["id"] in seen or record["id"] in deepened: continue
            if reported >= 50 and got[record["id"]] < 0.3 * reported:
                seen.add(record["id"]); gaps.append((reported - got[record["id"]], directory, record["id"]))
    return sorted(gaps, key=lambda item: -item[0])[:limit]


async def deepen(page, args):
    """Reopen the most under-collected posts and scroll patiently until no new replies appear."""
    candidates = deepen_candidates(args.deepen)
    print(f"deepening {len(candidates)} post(s)", flush=True)
    for index, (gap, directory, post_id) in enumerate(candidates, 1):
        collector.STATS["rateLimited"] = 0
        records, accounts = collector.load_records(directory), collector.load_accounts(directory)
        progress = collector.load_progress(directory, {"completedReplyPostIds": []})
        before = len(records)
        records.update(await collector.collect_route(page, f"https://x.com/i/status/{post_id}", None, post_id, "source_detail", args.deepen_scrolls, accounts, root_kind="search_result", pause=1_200, patience=5))
        if collector.STATS["rateLimited"]:
            collector.save(directory, records, accounts, progress, load_metadata(directory))
            print(f"[{index}/{len(candidates)}] rate limited; waiting {BACKOFF_SECONDS // 60} minutes", flush=True)
            await asyncio.sleep(BACKOFF_SECONDS); continue
        progress["deepenedPostIds"] = sorted(set(progress.get("deepenedPostIds", [])) | {post_id}); progress["lastUpdated"] = collector.now()
        collector.save(directory, records, accounts, progress, load_metadata(directory))
        print(f"[{index}/{len(candidates)}] post {post_id}: +{len(records) - before} replies (gap was {gap})", flush=True)
        await asyncio.sleep(args.pause)


async def run(args):
    queries = list(args.query or [])
    if args.queries_file:
        queries += [line.strip() for line in Path(args.queries_file).read_text(encoding="utf-8").splitlines() if line.strip() and not (line.startswith("# ") or line.strip() == "#")]
    if not queries and not args.deepen: raise SystemExit("Provide --query, --queries-file or --deepen")
    finished = load_jobs()
    jobs = [(query, tab) for query in dict.fromkeys(queries) for tab in args.tab.split(",") if args.force or f"{query}|{tab}" not in finished]
    print(f"{len(jobs)} search job(s) pending, {len(finished)} already finished", flush=True)
    cookies = json.loads(collector.COOKIE_PATH.read_text(encoding="utf-8"))
    async with async_playwright() as p:
        context = await collector.browser_context(p, cookies)
        page = await context.new_page()
        try:
            for index, (query, tab) in enumerate(jobs, 1):
                for attempt in range(2):
                    collector.STATS["rateLimited"] = 0
                    try: found = await run_query(page, query, tab, args)
                    except Exception as error: found = 0; print(f"{query!r} [{tab}] failed: {type(error).__name__}: {error}", flush=True)
                    # X answers 429 when the session is over its request budget; wait out the window once.
                    if found and not collector.STATS["rateLimited"]: finished.add(f"{query}|{tab}"); collector.write_json(JOBS_PATH, sorted(finished))
                    if not collector.STATS["rateLimited"] and (found or attempt): break
                    print(f"Rate limited or empty ({index}/{len(jobs)}); waiting {BACKOFF_SECONDS // 60} minutes", flush=True)
                    await asyncio.sleep(BACKOFF_SECONDS)
                if index < len(jobs): await asyncio.sleep(args.pause)
            if args.deepen: await deepen(page, args)
        finally:
            await context.close()


def main():
    parser = argparse.ArgumentParser(description="Read-only public X search collector through local Chrome")
    parser.add_argument("--query", action="append", help="Search query; repeatable")
    parser.add_argument("--queries-file", help="Text file with one query per line")
    parser.add_argument("--tab", default="top", help="Comma-separated search tabs: top, live")
    parser.add_argument("--scrolls", type=int, default=15)
    parser.add_argument("--reply-posts", type=int, default=5, help="How many of the most-replied results get their replies collected")
    parser.add_argument("--reply-scrolls", type=int, default=12)
    parser.add_argument("--pause", type=float, default=45, help="Seconds to wait between queries")
    parser.add_argument("--force", action="store_true", help="Repeat query/tab jobs that already finished")
    parser.add_argument("--deepen", type=int, default=0, help="After the queries, reopen this many under-collected posts and scroll patiently for more replies")
    parser.add_argument("--deepen-scrolls", type=int, default=80, help="Maximum scrolls per deepened post")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
