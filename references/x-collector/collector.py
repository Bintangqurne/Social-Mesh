#!/usr/bin/env python3
"""Read-only public X collector through an already authenticated local Chrome."""
import argparse, asyncio, csv, json, os, re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from playwright.async_api import async_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "data/raw/x"
DEFAULT_URL = "https://x.com/menuembegejelek/status/2100878369357533305"
COOKIE_PATH = PROJECT_ROOT / "data/private/x-cookies.json"
RUNNER_PROFILE_PATH = PROJECT_ROOT / "data/private/x-runner-browser-profile"
CHROME_PATH = Path("/usr/bin/google-chrome")
CSV_FIELDS = ["id", "url", "text", "createdAt", "lang", "recordType", "sourcePostId", "parentPostId", "quotePostId", "repostPostId", "replyCount", "likeCount", "repostCount", "quoteCount", "viewCount", "bookmarkCount", "hashtags", "urls", "media"]

def now(): return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True); temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"); os.replace(temp, path)
def parse_target(url):
    parsed = urlparse(url.strip()); parts = [x for x in parsed.path.split("/") if x]
    if parsed.hostname not in {"x.com", "www.x.com", "twitter.com", "www.twitter.com"} or len(parts) < 3 or parts[1] != "status" or not parts[2].isdigit(): raise ValueError("Expected an X post URL such as https://x.com/account/status/123")
    return parts[0].lstrip("@"), parts[2]
def normalize_account(value):
    account = value.strip().lstrip("@")
    if not re.fullmatch(r"[A-Za-z0-9_]{1,15}", account): raise ValueError("Expected an X account handle, for example menuembegejelek")
    return account
def unwrap(value):
    while isinstance(value, dict) and isinstance(value.get("result"), dict): value = value["result"]
    return value
def screen_name(tweet):
    try:
        user = tweet["core"]["user_results"]["result"]
        return (user.get("legacy", {}).get("screen_name") or user.get("core", {}).get("screen_name")).lower()
    except (KeyError, TypeError): return None
def tweet_dicts(value, found=None):
    if found is None: found = {}
    if isinstance(value, dict):
        candidate = unwrap(value)
        if isinstance(candidate, dict) and isinstance(candidate.get("rest_id"), str) and isinstance(candidate.get("legacy"), dict): found[candidate["rest_id"]] = candidate
        for child in value.values(): tweet_dicts(child, found)
    elif isinstance(value, list):
        for child in value: tweet_dicts(child, found)
    return found
def media(items):
    return [{"type": x.get("type"), "url": x.get("expanded_url") or x.get("url"), "width": (x.get("original_info") or {}).get("width"), "height": (x.get("original_info") or {}).get("height")} for x in items or [] if isinstance(x, dict)]
def record(tweet, kind, source_id):
    legacy = tweet["legacy"]; note = ((tweet.get("note_tweet") or {}).get("note_tweet_results") or {}).get("result") or {}; entities = note.get("entity_set") or legacy.get("entities") or {}; quote, repost = unwrap(tweet.get("quoted_status_result") or {}), unwrap(legacy.get("retweeted_status_result") or {})
    return {"id": tweet["rest_id"], "url": f"https://x.com/i/status/{tweet['rest_id']}", "text": note.get("text") or legacy.get("full_text") or "", "createdAt": legacy.get("created_at"), "lang": legacy.get("lang"), "recordType": kind, "sourcePostId": source_id, "parentPostId": legacy.get("in_reply_to_status_id_str"), "quotePostId": quote.get("rest_id") if isinstance(quote, dict) else None, "repostPostId": repost.get("rest_id") if isinstance(repost, dict) else None, "replyCount": legacy.get("reply_count"), "likeCount": legacy.get("favorite_count"), "repostCount": legacy.get("retweet_count"), "quoteCount": legacy.get("quote_count"), "viewCount": (tweet.get("views") or {}).get("count"), "bookmarkCount": legacy.get("bookmark_count"), "hashtags": [x.get("text") for x in entities.get("hashtags", []) if x.get("text")], "urls": [x.get("expanded_url") or x.get("url") for x in entities.get("urls", []) if x.get("expanded_url") or x.get("url")], "media": media(entities.get("media"))}
def save(directory, records, progress, metadata):
    rows = sorted(records.values(), key=lambda x: (x["createdAt"] or "", x["id"])); csv_rows = []
    for row in rows:
        output = row.copy()
        for key in ("hashtags", "urls", "media"): output[key] = json.dumps(output[key], ensure_ascii=False)
        csv_rows.append(output)
    write_json(directory / "records.json", rows); write_json(directory / "progress.json", progress); write_json(directory / "metadata.json", metadata | {"records": len(rows), "collectedAt": now()})
    temp = (directory / "records.csv").with_name(f"records.csv.{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore"); writer.writeheader(); writer.writerows(csv_rows)
    os.replace(temp, directory / "records.csv")
def load_records(directory):
    try:
        rows = json.loads((directory / "records.json").read_text(encoding="utf-8"))
        return {row["id"]: row for row in rows if isinstance(row, dict) and row.get("id")}
    except FileNotFoundError: return {}
def load_progress(directory, fallback):
    try: return json.loads((directory / "progress.json").read_text(encoding="utf-8"))
    except FileNotFoundError: return fallback
async def collect_route(page, url, account, source_id, kind, scrolls, root_kind="source_post"):
    records, tasks = {}, []
    async def inspect(response):
        if "graphql" not in response.url.lower(): return
        try: payload = await response.json()
        except Exception: return
        for tweet_id, tweet in tweet_dicts(payload).items():
            if kind != "source_detail" and screen_name(tweet) != account.lower(): continue
            record_type = root_kind if tweet_id == source_id else ("comment" if kind == "source_detail" else kind)
            records[tweet_id] = record(tweet, record_type, source_id or tweet_id)
    def seen(response): tasks.append(asyncio.create_task(inspect(response)))
    page.on("response", seen)
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=45_000); await page.wait_for_timeout(2_000)
        for _ in range(scrolls): await page.mouse.wheel(0, 2200); await page.wait_for_timeout(300)
        if tasks: await asyncio.gather(*tasks, return_exceptions=True)
    finally: page.remove_listener("response", seen)
    return records
async def browser_context(playwright, cookies):
    context = await playwright.chromium.launch_persistent_context(user_data_dir=str(RUNNER_PROFILE_PATH), executable_path=str(CHROME_PATH), headless=True, viewport={"width": 1280, "height": 900})
    await context.add_cookies([
        {"name": "auth_token", "value": cookies["auth_token"], "domain": ".x.com", "path": "/", "secure": True, "httpOnly": True, "sameSite": "Lax"},
        {"name": "ct0", "value": cookies["ct0"], "domain": ".x.com", "path": "/", "secure": True, "httpOnly": False, "sameSite": "Lax"},
    ])
    return context
async def collect_post(args, account, source_id, directory, records, progress, metadata, page):
    records.update(await collect_route(page, args.url, account, source_id, "source_detail", args.detail_scrolls)); save(directory, records, progress, metadata)
    for route, kind in ((f"https://x.com/{account}", "timeline_post"), (f"https://x.com/{account}/with_replies", "account_reply")):
        records.update(await collect_route(page, route, account, source_id, kind, args.timeline_scrolls)); progress["lastUpdated"] = now(); save(directory, records, progress, metadata)
async def collect_account(args, account, directory, records, progress, metadata, page):
    records.update(await collect_route(page, f"https://x.com/{account}", account, None, "timeline_post", args.timeline_scrolls)); save(directory, records, progress, metadata)
    completed = set(progress.get("completedCommentPostIds", []))
    post_ids = [row["id"] for row in records.values() if row.get("recordType") == "timeline_post" and row["id"] not in completed]
    batch = post_ids if args.post_limit == 0 else post_ids[:args.post_limit]
    for post_id in batch:
        records.update(await collect_route(page, f"https://x.com/i/status/{post_id}", account, post_id, "source_detail", args.comment_scrolls, root_kind="timeline_post"))
        completed.add(post_id); progress["completedCommentPostIds"] = sorted(completed); progress["lastUpdated"] = now(); save(directory, records, progress, metadata)
    progress["pendingCommentPosts"] = max(0, len(post_ids) - len(batch)); save(directory, records, progress, metadata)
async def collect(args):
    account, source_id = (normalize_account(args.account), None) if args.account else parse_target(args.url); directory = OUTPUT_ROOT / account
    source_url = f"https://x.com/{account}" if args.account else args.url
    progress = load_progress(directory, {"sourceUrl": source_url, "completedCommentPostIds": []})
    progress.update({"sourceUrl": source_url, "detailScrolls": args.detail_scrolls, "timelineScrolls": args.timeline_scrolls, "commentScrolls": args.comment_scrolls, "lastUpdated": now()})
    metadata = {"sourceUrl": source_url, "sourceAccount": account, "sourcePostId": source_id, "collectionMethod": "authenticated-x-web-chrome-python-no-official-x-api", "authorIdentityStored": False, "includes": ["root post", "comments loaded from each collected post", "source account posts", "source account replies"]}
    records = load_records(directory)
    try: cookies = json.loads(COOKIE_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError: raise RuntimeError("Run npm run x:sync after logging in to the dedicated Chrome collector window")
    if not {"auth_token", "ct0"} <= cookies.keys(): raise RuntimeError("The saved X session is incomplete; run npm run x:sync again")
    async with async_playwright() as p:
        context = await browser_context(p, cookies)
        page = await context.new_page()
        try:
            if args.account: await collect_account(args, account, directory, records, progress, metadata, page)
            else: await collect_post(args, account, source_id, directory, records, progress, metadata, page)
        finally: await context.close()
    save(directory, records, progress, metadata); print(f"Saved {len(records)} public X records to {directory}")
def args():
    parser = argparse.ArgumentParser(description="Read-only public X collector through local Chrome"); group = parser.add_mutually_exclusive_group(); group.add_argument("--url", default=DEFAULT_URL); group.add_argument("--account", help="X account handle; collects comments for its discovered posts"); parser.add_argument("--detail-scrolls", type=int, default=25); parser.add_argument("--timeline-scrolls", type=int, default=100); parser.add_argument("--comment-scrolls", type=int, default=10); parser.add_argument("--post-limit", type=int, default=0, help="Posts whose comments are collected this run; 0 means all discovered posts"); value = parser.parse_args()
    if value.detail_scrolls < 0 or value.timeline_scrolls < 0 or value.comment_scrolls < 0 or value.post_limit < 0: parser.error("scroll limits and post limit cannot be negative")
    return value
if __name__ == "__main__": asyncio.run(collect(args()))
