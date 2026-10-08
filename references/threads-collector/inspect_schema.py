#!/usr/bin/env python3
"""Print non-identifying Threads post schema keys for reverse-engineering maintenance."""

import asyncio
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlparse

from playwright.async_api import async_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from chrome_path import chrome_path  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_PATH = PROJECT_ROOT / "data/private/threads-browser-profile"
CHROME_PATH = str(chrome_path())


def walk(value, path="root"):
    if isinstance(value, dict):
        caption = value.get("caption")
        if (value.get("code") or value.get("pk")) and isinstance(caption, dict) and caption.get("text"):
            info = value.get("text_post_app_info") or value.get("textPostAppInfo") or {}
            safe_info = {
                key: item
                for key, item in info.items()
                if not any(word in key.lower() for word in ("user", "author", "profile", "avatar"))
                and isinstance(item, (str, int, float, bool, type(None)))
            }
            print(json.dumps({
                "path": path,
                "keys": sorted(value.keys()),
                "code": value.get("code"),
                "textPrefix": str(caption.get("text"))[:80],
                "infoKeys": sorted(info.keys()) if isinstance(info, dict) else [],
                "safeInfo": safe_info,
            }, ensure_ascii=False))
        for key, item in value.items():
            walk(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            walk(item, f"{path}[{index}]")


async def main(url):
    async with async_playwright() as playwright:
        context = await playwright.chromium.launch_persistent_context(
            user_data_dir=str(PROFILE_PATH), executable_path=CHROME_PATH, headless=True
        )
        page = context.pages[0] if context.pages else await context.new_page()
        tasks = set()

        async def inspect(response):
            if urlparse(response.url).hostname not in {"threads.net", "www.threads.net", "threads.com", "www.threads.com"}:
                return
            if not re.search(r"graphql|api", response.url, re.I):
                return
            try:
                payload = json.loads(re.sub(r"^for\s*\(;;\);\s*", "", await response.text()))
                walk(payload)
            except Exception:
                pass

        def on_response(response):
            task = asyncio.create_task(inspect(response))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        page.on("response", on_response)
        await page.goto(url, wait_until="domcontentloaded", timeout=45_000)
        await page.wait_for_timeout(3_000)
        buttons = page.locator('button, [role="button"]').filter(has_text=re.compile(r"repl|balasan", re.I))
        for index in range(min(await buttons.count(), 5)):
            try:
                if await buttons.nth(index).is_visible():
                    await buttons.nth(index).click(timeout=2_000)
                    await page.wait_for_timeout(2_000)
            except Exception:
                pass
        if tasks:
            await asyncio.gather(*list(tasks), return_exceptions=True)
        await context.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
