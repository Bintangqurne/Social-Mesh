#!/usr/bin/env python3
"""Authenticated, read-only Threads post/reply collector."""

import argparse
import asyncio
import csv
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlparse, urlunparse

from playwright.async_api import async_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from chrome_path import chrome_path  # noqa: E402
from threads_parser import anonymous_url, extract_threads_records


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "data/raw/threads"
PROFILE_PATH = PROJECT_ROOT / "data/private/threads-browser-profile"
DEFAULT_INPUT = PROJECT_ROOT / "data/input/threads-posts.txt"
PROGRESS_PATH = OUTPUT_ROOT / "progress.json"
CHROME_PATH = chrome_path()
THREADS_HOSTS = {"threads.net", "www.threads.net", "threads.com", "www.threads.com"}
EXPAND_TEXT = re.compile(r"repl(?:y|ies)|balasan", re.I)
# A post that yields no records twice is almost never transient (for example a reply opened as a root).
MAX_ATTEMPTS = 2


def utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def atomic_json(file_path, value):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = file_path.with_name(f"{file_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, file_path)


def atomic_csv(file_path, headers, rows):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = file_path.with_name(f"{file_path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, file_path)


def read_json(file_path, fallback=None):
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if fallback is not None:
            return fallback
        raise


def normalize_post_url(raw):
    parsed = urlparse(raw.strip())
    if parsed.hostname not in THREADS_HOSTS or not re.search(r"/post/[^/]+", parsed.path):
        raise ValueError(f"Not a Threads post URL: {raw}")
    return urlunparse(("https", "www.threads.com", parsed.path.rstrip("/"), "", "", ""))


def normalize_threads_url(raw):
    parsed = urlparse(raw.strip())
    if parsed.hostname not in THREADS_HOSTS:
        raise ValueError(f"Not a Threads URL: {raw}")
    if re.search(r"/post/[^/]+", parsed.path):
        return normalize_post_url(raw)
    if re.fullmatch(r"/share/[^/]+/?", parsed.path):
        return urlunparse(("https", "www.threads.com", parsed.path.rstrip("/"), "", "", ""))
    raise ValueError(f"Not a Threads post or share URL: {raw}")


def root_media_code(payload):
    """Read only the root media code from a Threads detail response, never identity data."""
    data = payload.get("data") if isinstance(payload, dict) else None
    media = data.get("media") if isinstance(data, dict) else None
    if not isinstance(media, dict):
        return None
    info = media.get("text_post_app_info") or media.get("textPostAppInfo") or {}
    code = media.get("code")
    if not isinstance(code, str) or not code or (isinstance(info, dict) and info.get("is_reply") is True):
        return None
    return code


async def resolve_post_target(page, source_url):
    """Resolve a direct post or share link without using a platform API."""
    if "/post/" in urlparse(source_url).path:
        normalized = normalize_post_url(source_url)
        return normalized, post_code(normalized)

    tasks = []
    root_codes = []

    async def process_response(response):
        payload = await response_payload(response)
        if payload is not None:
            code = root_media_code(payload)
            if code:
                root_codes.append(code)

    def on_response(response):
        tasks.append(asyncio.create_task(process_response(response)))

    page.on("response", on_response)
    try:
        await page.goto(source_url, wait_until="domcontentloaded", timeout=45_000)
        await page.wait_for_timeout(3_000)
        buttons = page.locator('button, [role="button"]').filter(has_text=EXPAND_TEXT)
        for index in range(min(await buttons.count(), 5)):
            button = buttons.nth(index)
            try:
                if await button.is_visible():
                    await button.click(timeout=2_000)
                    await page.wait_for_timeout(2_000)
            except Exception:
                pass
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        page.remove_listener("response", on_response)
    if not root_codes:
        raise RuntimeError("The share link did not expose a root post response")
    return source_url, root_codes[0]


def post_code(url):
    match = re.search(r"/post/([^/]+)", urlparse(url).path)
    if not match:
        raise ValueError(f"Unable to read post code from {url}")
    return re.sub(r"[^A-Za-z0-9_-]", "_", match.group(1))


def read_input(file_path):
    return [
        line.strip()
        for line in file_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


async def response_payload(response):
    parsed = urlparse(response.url)
    if parsed.hostname not in THREADS_HOSTS or not re.search(r"graphql|api", response.url, re.I):
        return None
    try:
        text = await response.text()
        return json.loads(re.sub(r"^for\s*\(;;\);\s*", "", text))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None


def should_skip(item, force):
    """Skip finished posts, and posts that already failed MAX_ATTEMPTS times."""
    if force or not item:
        return False
    if item.get("status") == "COMPLETED":
        return True
    return item.get("status") == "FAILED" and item.get("attempts", 1) >= MAX_ATTEMPTS


def merge_records(target, incoming):
    for record in incoming:
        target.setdefault(record["id"], record)


async def embedded_json(page, source_url, records, target_code=None, accounts=None):
    scripts = await page.locator('script[type="application/json"]').all_text_contents()
    for script in scripts:
        try:
            merge_records(records, extract_threads_records(json.loads(script), source_url, target_code, accounts))
        except json.JSONDecodeError:
            pass


async def expand_replies(page, source_url, records, max_actions, target_code=None, accounts=None):
    idle_rounds = 0
    for _ in range(max_actions):
        if idle_rounds >= 4:
            break
        before = len(records)
        buttons = page.locator('button, [role="button"]').filter(has_text=EXPAND_TEXT)
        clicked = False
        for index in range(min(await buttons.count(), 12)):
            button = buttons.nth(index)
            try:
                if await button.is_visible():
                    await button.click(timeout=2_000)
                    clicked = True
                    await page.wait_for_timeout(2_000)
                    await embedded_json(page, source_url, records, target_code, accounts)
            except Exception:
                pass
        if not clicked:
            await page.mouse.wheel(0, 1_600)
            await page.wait_for_timeout(700)
        await embedded_json(page, source_url, records, target_code, accounts)
        idle_rounds = idle_rounds + 1 if len(records) == before else 0


async def collect_post(page, source_url, max_actions, target_code=None):
    records = {}
    accounts = {}
    tasks = []
    stats = {"responses": 0, "jsonPayloads": 0, "extractedRecords": 0}

    async def process_response(response):
        stats["responses"] += 1
        payload = await response_payload(response)
        if payload is not None:
            stats["jsonPayloads"] += 1
            incoming = extract_threads_records(payload, source_url, target_code, accounts)
            stats["extractedRecords"] += len(incoming)
            merge_records(records, incoming)

    def on_response(response):
        task = asyncio.create_task(process_response(response))
        tasks.append(task)

    page.on("response", on_response)
    try:
        await page.goto(source_url, wait_until="domcontentloaded", timeout=45_000)
        await page.wait_for_timeout(3_000)
        if re.search(r"/login(?:/|$)", page.url):
            raise RuntimeError("Threads login session is required or expired")
        await embedded_json(page, source_url, records, target_code, accounts)
        await expand_replies(page, source_url, records, max_actions, target_code, accounts)
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            errors = [result for result in results if isinstance(result, Exception)]
            if errors and not records:
                raise errors[0]
    finally:
        page.remove_listener("response", on_response)
    if not records:
        raise RuntimeError(
            "No post/reply records found; "
            f"observed {stats['responses']} responses, {stats['jsonPayloads']} Threads JSON payloads, "
            f"and {stats['extractedRecords']} extracted records"
        )
    authors = {record.get("authorKey") for record in records.values()}
    return list(records.values()), [account for key, account in sorted(accounts.items()) if key in authors]


def save_records(source_url, records, target_code=None, accounts=()):
    directory = OUTPUT_ROOT / (target_code or post_code(source_url))
    replies = sum(record["recordType"] == "reply" for record in records)
    atomic_json(directory / "records.json", records)
    atomic_json(directory / "accounts.json", [account | {"observedAt": utc_now()} for account in accounts])
    atomic_csv(
        directory / "records.csv",
        [
            "id", "text", "source", "sourceUrl", "recordType", "code", "parentId", "replyLevel", "publishedAt",
            "authorKey", "likeCount", "replyCount", "repostCount", "quoteCount",
        ],
        records,
    )
    atomic_json(directory / "metadata.json", {
        "sourceUrl": anonymous_url(source_url),
        "collectedAt": utc_now(),
        "records": len(records),
        "replies": replies,
        "collectionMethod": "authenticated-threads-web-python",
        "accounts": len(accounts),
        "authorIdentityStored": "pseudonymous",
    })
    return replies


def launch_options(headless):
    if not CHROME_PATH.exists():
        raise RuntimeError(f"Google Chrome was not found at {CHROME_PATH}")
    return {
        "user_data_dir": str(PROFILE_PATH),
        "executable_path": str(CHROME_PATH),
        "headless": headless,
        "viewport": {"width": 1280, "height": 900},
    }


async def check_browser():
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(executable_path=str(CHROME_PATH), headless=True)
        await browser.close()
    print("System Google Chrome is available for the Python Threads collector.")


async def login():
    async with async_playwright() as playwright:
        context = await playwright.chromium.launch_persistent_context(**launch_options(False))
        page = context.pages[0] if context.pages else await context.new_page()
        await page.goto("https://www.threads.com/login", wait_until="domcontentloaded")
        print("Login manually, complete any 2FA/CAPTCHA, then press Enter here.")
        await asyncio.to_thread(input)
        await context.close()
    print(f"Threads browser session saved locally in {PROFILE_PATH}")


async def collect(args):
    raw_urls = [args.url] if args.url else read_input(Path(args.input).resolve())
    input_urls = list(dict.fromkeys(normalize_threads_url(url) for url in raw_urls))
    if not input_urls:
        raise RuntimeError("No Threads post URLs found")
    progress = read_json(PROGRESS_PATH, {"items": [], "lastUpdated": utc_now()})
    by_url = {}
    for item in progress["items"]:
        try:
            canonical_url = normalize_post_url(item["url"])
        except (KeyError, ValueError):
            canonical_url = item.get("url")
        normalized_item = {**item, "url": canonical_url}
        previous = by_url.get(canonical_url)
        if previous is None or normalized_item.get("lastUpdated", "") >= previous.get("lastUpdated", ""):
            by_url[canonical_url] = normalized_item
    progress["items"] = list(by_url.values())
    progress["lastUpdated"] = utc_now()
    atomic_json(PROGRESS_PATH, progress)

    async with async_playwright() as playwright:
        context = await playwright.chromium.launch_persistent_context(**launch_options(not args.headed))
        page = context.pages[0] if context.pages else await context.new_page()
        try:
            completed_this_run = set()
            skipped = 0
            for index, input_url in enumerate(input_urls, 1):
                try:
                    source_url, target_code = await resolve_post_target(page, input_url)
                except Exception as error:
                    by_url[input_url] = {
                        "url": input_url,
                        "status": "FAILED",
                        "records": 0,
                        "replies": 0,
                        "lastUpdated": utc_now(),
                        "error": f"{type(error).__name__}: {error}",
                    }
                    print(f"Failed to resolve: {type(error).__name__}: {error}", file=sys.stderr)
                    progress["items"] = list(by_url.values())
                    progress["lastUpdated"] = utc_now()
                    atomic_json(PROGRESS_PATH, progress)
                    continue
                if target_code in completed_this_run:
                    print(f"[{index}/{len(input_urls)}] Skip duplicate: {source_url}")
                    continue
                completed_this_run.add(target_code)
                progress_key = input_url if "/share/" in urlparse(input_url).path else source_url
                earlier = by_url.get(progress_key)
                if should_skip(earlier, args.force):
                    skipped += 1
                    continue
                print(f"[{index}/{len(input_urls)}] {source_url}")
                try:
                    records, accounts = await collect_post(page, source_url, args.max_actions, target_code)
                    replies = save_records(source_url, records, target_code, accounts)
                    by_url[progress_key] = {
                        "url": progress_key,
                        "status": "COMPLETED",
                        "records": len(records),
                        "replies": replies,
                        "lastUpdated": utc_now(),
                    }
                    print(f"Saved {len(records)} records ({replies} replies).")
                except Exception as error:
                    by_url[progress_key] = {
                        "url": progress_key,
                        "status": "FAILED",
                        "records": 0,
                        "replies": 0,
                        "attempts": (earlier.get("attempts", 1) if earlier and earlier.get("status") == "FAILED" else 0) + 1,
                        "lastUpdated": utc_now(),
                        "error": f"{type(error).__name__}: {error}",
                    }
                    print(f"Failed: {type(error).__name__}: {error}", file=sys.stderr)
                progress["items"] = list(by_url.values())
                progress["lastUpdated"] = utc_now()
                atomic_json(PROGRESS_PATH, progress)
                await page.wait_for_timeout(1_500)
            if skipped:
                print(f"Skipped {skipped} post(s) already finished or failed {MAX_ATTEMPTS} times.")
        finally:
            await context.close()


def parse_arguments():
    parser = argparse.ArgumentParser(description="Read-only Threads post/reply collector")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check")
    subparsers.add_parser("login")
    collect_parser = subparsers.add_parser("collect")
    collect_parser.add_argument("--url")
    collect_parser.add_argument("--input", default=str(DEFAULT_INPUT))
    collect_parser.add_argument("--max-actions", type=int, default=120)
    collect_parser.add_argument("--headed", action="store_true")
    collect_parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if getattr(args, "max_actions", 1) <= 0:
        parser.error("--max-actions must be positive")
    return args


async def main():
    args = parse_arguments()
    if args.command == "check":
        await check_browser()
    elif args.command == "login":
        await login()
    else:
        await collect(args)


if __name__ == "__main__":
    asyncio.run(main())
