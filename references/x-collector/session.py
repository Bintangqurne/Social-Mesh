#!/usr/bin/env python3
"""Manual X browser login and minimal cookie export for the local Twikit collector."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

from playwright.async_api import async_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from chrome_path import chrome_path  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_PATH = PROJECT_ROOT / "data/private/x-chrome-browser-profile"
COOKIE_PATH = PROJECT_ROOT / "data/private/x-cookies.json"
CHROME_PATH = chrome_path()
REQUIRED_COOKIE_NAMES = {"auth_token", "ct0"}
# On the Linux host a retired headless Brave collector still occupies the IPv4 loopback port,
# so the dedicated Chrome profile binds its DevTools endpoint on IPv6 loopback there.
CDP_ENDPOINT = os.environ.get("X_CDP_ENDPOINT") or ("http://127.0.0.1:9223" if sys.platform == "win32" else "http://[::1]:9223")


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def required_cookies(cookies):
    return {
        cookie["name"]: cookie["value"]
        for cookie in cookies
        if cookie.get("name") in REQUIRED_COOKIE_NAMES and cookie.get("value")
    }


def launch_options(headless):
    if not CHROME_PATH.exists():
        raise RuntimeError(f"Google Chrome was not found at {CHROME_PATH}")
    return {
        "user_data_dir": str(PROFILE_PATH),
        "executable_path": str(CHROME_PATH),
        "headless": headless,
        "viewport": {"width": 1280, "height": 900},
    }


async def check():
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(executable_path=str(CHROME_PATH), headless=True)
        await browser.close()
    print("Google Chrome is available for the X collector.")


def login():
    """Launch normal Chrome so third-party sign-in is not treated as browser automation."""
    PROFILE_PATH.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(
        [
            str(CHROME_PATH),
            f"--user-data-dir={PROFILE_PATH}",
            "--no-first-run",
            "--remote-debugging-address=127.0.0.1",
            "--remote-debugging-port=9223",
            "https://x.com/i/flow/login",
        ],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print("Chrome opened with the dedicated collector profile. Login normally, keep that Chrome window open, then run: npm run x:sync")


async def sync():
    """Export the two authenticated cookies from the already open local Chrome session."""
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.connect_over_cdp(CDP_ENDPOINT)
            contexts = browser.contexts
            cookies = required_cookies(await contexts[0].cookies("https://x.com")) if contexts else {}
        except Exception as error:
            raise RuntimeError("Keep the dedicated Chrome collector window open, then run x:sync") from error
    if REQUIRED_COOKIE_NAMES - cookies.keys():
        raise RuntimeError("X login was not detected in the dedicated Chrome collector window; log in there, keep it open, then try again")
    atomic_json(COOKIE_PATH, cookies)
    print(f"X session saved locally in {COOKIE_PATH}")


def status():
    try:
        cookies = json.loads(COOKIE_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        cookies = {}
    print(f"X authenticated session: {REQUIRED_COOKIE_NAMES <= cookies.keys()}")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Manual X login for the local Twikit collector")
    parser.add_argument("command", choices=("check", "login", "sync", "status"))
    return parser.parse_args()


async def main():
    arguments = parse_arguments()
    if arguments.command == "check":
        await check()
    elif arguments.command == "login":
        login()
    elif arguments.command == "sync":
        await sync()
    else:
        status()


if __name__ == "__main__":
    asyncio.run(main())
