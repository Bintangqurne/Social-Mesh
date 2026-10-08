#!/usr/bin/env python3
"""Find public Threads post URLs for search queries and append them to the input list.

With --collect, the posts found for each query are collected right away, so a long
query list produces data continuously and can be resumed after an interruption.
"""

import argparse
import asyncio
import json
from pathlib import Path
import re
from urllib.parse import quote

from playwright.async_api import async_playwright

import collector

POST_LINK = re.compile(r"^/@[^/]+/post/[A-Za-z0-9_-]+$")
PROGRESS_PATH = collector.OUTPUT_ROOT / "find-progress.json"
EMPTY_PATH = collector.OUTPUT_ROOT / "find-empty.json"
MAX_EMPTY_TRIES = 2


async def find(query, scrolls):
    urls = {}
    async with async_playwright() as playwright:
        context = await playwright.chromium.launch_persistent_context(**collector.launch_options(True))
        page = context.pages[0] if context.pages else await context.new_page()
        try:
            # "@handle" opens that public account's own posts; anything else is a keyword search.
            owner = query[1:].lower() if query.startswith("@") else None
            target = f"https://www.threads.com/@{quote(owner)}" if owner else f"https://www.threads.com/search?q={quote(query)}&serp_type=default"
            await page.goto(target, wait_until="domcontentloaded", timeout=45_000)
            await page.wait_for_timeout(4_000)
            if "/login" in page.url:
                raise RuntimeError("Threads login session is required or expired")
            for _ in range(scrolls):
                for href in await page.eval_on_selector_all("a[href*='/post/']", "els => els.map(e => e.getAttribute('href'))"):
                    path = (href or "").split("?")[0].rstrip("/")
                    if POST_LINK.match(path) and (owner is None or path.lower().startswith(f"/@{owner}/")):
                        urls[path] = f"https://www.threads.com{path}"
                await page.mouse.wheel(0, 1_800)
                await page.wait_for_timeout(900)
        finally:
            await context.close()
    return list(urls.values())


def append_urls(found):
    target = collector.DEFAULT_INPUT
    existing = set(target.read_text(encoding="utf-8").split()) if target.exists() else set()
    fresh = [url for url in found if url not in existing]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        stream.write("".join(f"{url}\n" for url in fresh))
    return len(fresh)


async def run(args):
    queries = list(args.query or [])
    if args.queries_file:
        lines = Path(args.queries_file).read_text(encoding="utf-8").splitlines()
        queries += [line.strip() for line in lines if line.strip() and not (line.startswith("# ") or line.strip() == "#")]
    if not queries:
        raise SystemExit("Provide --query or --queries-file")
    finished = set(collector.read_json(PROGRESS_PATH, []))
    empty = collector.read_json(EMPTY_PATH, {})
    # Threads returns nothing for many sensitive terms; after two empty tries a query is not repeated.
    pending = [query for query in dict.fromkeys(queries)
               if args.force or (query not in finished and empty.get(query, 0) < MAX_EMPTY_TRIES)]
    print(f"{len(pending)} query(ies) pending, {len(finished)} finished, "
          f"{sum(1 for count in empty.values() if count >= MAX_EMPTY_TRIES)} given up as empty", flush=True)
    for index, query in enumerate(pending, 1):
        try:
            found = (await asyncio.wait_for(find(query, args.scrolls), timeout=300))[: args.limit]
        except Exception as error:
            print(f"{query!r} failed: {type(error).__name__}: {error}", flush=True)
            continue
        for url in found if not (args.append or args.collect) else []:
            print(url)
        fresh = append_urls(found) if args.append or args.collect else 0
        print(f"[{index}/{len(pending)}] {query!r}: {len(found)} post URL(s), {fresh} new", flush=True)
        if args.collect:
            options = argparse.Namespace(url=None, input=str(collector.DEFAULT_INPUT), max_actions=args.max_actions, headed=False, force=False)
            await collector.collect(options)
        if found:
            finished.add(query)
            collector.atomic_json(PROGRESS_PATH, sorted(finished))
        else:
            empty[query] = empty.get(query, 0) + 1
            collector.atomic_json(EMPTY_PATH, empty)
        if index < len(pending):
            await asyncio.sleep(args.pause)


def main():
    parser = argparse.ArgumentParser(description="Find Threads post URLs for search queries")
    parser.add_argument("--query", action="append", help="Search query; repeatable")
    parser.add_argument("--queries-file", help="Text file with one query per line")
    parser.add_argument("--scrolls", type=int, default=15)
    parser.add_argument("--limit", type=int, default=15, help="Posts kept per query")
    parser.add_argument("--append", action="store_true", help="Append new URLs to data/input/threads-posts.txt")
    parser.add_argument("--collect", action="store_true", help="Collect pending posts after each query (implies --append)")
    parser.add_argument("--max-actions", type=int, default=60)
    parser.add_argument("--pause", type=float, default=20, help="Seconds to wait between queries")
    parser.add_argument("--force", action="store_true", help="Repeat queries that already finished")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
