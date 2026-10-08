"""List TikTok accounts that are LIVE right now, read from the public TikTok LIVE page.

Prints one "username viewers title" line per stream and writes the usernames to
data/input/tiktok-live.txt for the LIVE chat collector.
"""

import argparse
import asyncio
import json
from pathlib import Path
import re
import sys

from playwright.async_api import async_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "data/input/tiktok-live.txt"
sys.path.insert(0, str(PROJECT_ROOT / "references/shared"))
from chrome_path import chrome_path  # noqa: E402

LIVE_LINK = re.compile(r"/@([A-Za-z0-9_.]+)/live")


def rooms(value, found):
    """Walk a webcast feed payload for room owners and viewer counts."""
    if isinstance(value, dict):
        owner = value.get("owner")
        if isinstance(owner, dict) and owner.get("display_id"):
            found[owner["display_id"]] = (value.get("user_count") or 0, str(value.get("title") or ""))
        for child in value.values():
            rooms(child, found)
    elif isinstance(value, list):
        for child in value:
            rooms(child, found)


async def find(pages, scrolls, headed):
    found = {}
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(executable_path=str(chrome_path()), headless=not headed)
        context = await browser.new_context(locale="id-ID", viewport={"width": 1366, "height": 900})
        page = await context.new_page()
        tasks = []

        async def inspect(response):
            if "webcast" not in response.url and "/live" not in response.url:
                return
            try:
                rooms(json.loads(await response.text()), found)
            except Exception:
                return

        page.on("response", lambda response: tasks.append(asyncio.create_task(inspect(response))))
        try:
            for url in pages:
                await page.goto(url, wait_until="domcontentloaded", timeout=45_000)
                await page.wait_for_timeout(5_000)
                for _ in range(scrolls):
                    for href in await page.eval_on_selector_all("a[href*='/live']", "els => els.map(e => e.getAttribute('href'))"):
                        match = LIVE_LINK.search(href or "")
                        if match:
                            found.setdefault(match.group(1), (0, ""))
                    await page.mouse.wheel(0, 1_600)
                    await page.wait_for_timeout(1_000)
            if tasks:
                try:
                    await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=15)
                except asyncio.TimeoutError:
                    pass
        finally:
            await browser.close()
    return sorted(found.items(), key=lambda item: -item[1][0])


def main():
    parser = argparse.ArgumentParser(description="Find TikTok accounts that are LIVE now")
    parser.add_argument("--scrolls", type=int, default=12)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--headed", action="store_true", help="Show the browser window (use when TikTok blocks headless Chrome)")
    parser.add_argument("--url", action="append", help="LIVE listing page; repeatable")
    args = parser.parse_args()
    pages = args.url or ["https://www.tiktok.com/live"]
    streams = asyncio.run(find(pages, args.scrolls, args.headed))[: args.limit]
    for username, (viewers, title) in streams:
        print(f"{username}\t{viewers}\t{' '.join(title.split())[:80]}")
    print(f"{len(streams)} LIVE account(s)")
    if streams:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text("".join(f"{username}\n" for username, _ in streams), encoding="utf-8")


if __name__ == "__main__":
    main()
