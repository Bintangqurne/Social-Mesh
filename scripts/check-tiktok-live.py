"""Check which TikTok accounts from a candidate list are LIVE, and optionally collect them.

Reads data/input/tiktok-candidates.txt (one username per line) and writes the ones
that are live to data/input/tiktok-live.txt. With --watch it repeats the check and
starts the LIVE chat collector for every account that goes live.
"""

import argparse
import asyncio
from pathlib import Path
import subprocess
import sys

from TikTokLive import TikTokLiveClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = PROJECT_ROOT / "data/input/tiktok-candidates.txt"
OUTPUT = PROJECT_ROOT / "data/input/tiktok-live.txt"
COLLECTOR = PROJECT_ROOT / "scripts/test-tiktok-live.py"
LOG_DIRECTORY = PROJECT_ROOT / "logs/tiktok"


def read_candidates(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return list(dict.fromkeys(line.strip().lstrip("@") for line in lines if line.strip() and not line.startswith("#")))


async def check(usernames, delay):
    """Check accounts one at a time; TikTok blocks bursts of profile requests."""
    live, errors = [], []
    for username in usernames:
        try:
            if await asyncio.wait_for(TikTokLiveClient(unique_id=username).is_live(), timeout=25):
                live.append(username)
        except Exception as error:
            errors.append(f"{username} ({type(error).__name__})")
        await asyncio.sleep(delay)
    return live, errors


def start_collector(username):
    LOG_DIRECTORY.mkdir(parents=True, exist_ok=True)
    log = (LOG_DIRECTORY / f"{username}.log").open("a", encoding="utf-8")
    return subprocess.Popen(
        [sys.executable, str(COLLECTOR), "--username", username, "--until-end"],
        cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
    )


async def main():
    parser = argparse.ArgumentParser(description="Check which candidate TikTok accounts are LIVE now")
    parser.add_argument("--input", default=str(CANDIDATES))
    parser.add_argument("--delay", type=float, default=4, help="Seconds between account checks")
    parser.add_argument("--watch", type=float, help="Repeat every N minutes and collect accounts that are LIVE")
    parser.add_argument("--skip", action="append", default=[], help="Username already being collected elsewhere; repeatable")
    args = parser.parse_args()
    collectors = {}
    while True:
        live, errors = await check(read_candidates(args.input), args.delay)
        print(f"LIVE now ({len(live)}): {' '.join(live)}", flush=True)
        if errors:
            print(f"Could not check ({len(errors)}): {' '.join(errors)}", flush=True)
        OUTPUT.write_text("".join(f"{username}\n" for username in live), encoding="utf-8")
        if args.watch is None:
            return
        for username in live:
            running = collectors.get(username)
            if username in args.skip or (running and running.poll() is None):
                continue
            collectors[username] = start_collector(username)
            print(f"Started collector for {username}", flush=True)
        await asyncio.sleep(args.watch * 60)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
