#!/usr/bin/env python3
"""Flag judol chat on a YouTube livestream as it happens (or replay a saved chat to test).

  python predict_live.py VIDEO_ID_OR_URL [--seconds 600] [--show-all]
  python predict_live.py --replay data/corpus/messages.jsonl --video-prefix youtube-live:0RZqC9SqRBk

Model: analysis/models/live-judol/model.joblib (train_live.py train). Per message it prints JUDOL / PARTISIPASI /
PROMO when the score passes the threshold from the cross-validation, and a running summary every 30 messages.
Nothing identifying the chatter is read or stored: output is text + scores in data/corpus/live-predictions/.
"""

import argparse
from collections import Counter, deque
import json
from pathlib import Path
import re
import sys
import time

import joblib
import numpy as np
from scipy.sparse import hstack

import train_live as live

ROOT = live.silver.PROJECT_ROOT
THRESHOLDS = {"JUDOL": 0.35, "JUDOL_PARTISIPASI": 0.65, "JUDOL_PROMO": 0.15}  # chosen in train_live.py evaluate (live-only)
REPEAT_WINDOW, REPEAT_MIN = 300, 3  # the same text 3+ times in the last 300 messages is spam-like
OUT = ROOT / "data/corpus/live-predictions"


class Detector:
    def __init__(self):
        bundle = joblib.load(live.OUT / "model.joblib")
        self.vectors, self.models = bundle["vectors"], bundle["models"]
        self.recent = deque(maxlen=REPEAT_WINDOW)

    def score(self, texts):
        cleaned = [live.clean(t) for t in texts]
        matrix = hstack([self.vectors[0].transform(cleaned), self.vectors[1].transform(cleaned)]).tocsr()
        return {name: model.predict_proba(matrix)[:, 1] for name, model in self.models.items()}, cleaned

    def judge(self, texts):
        scores, cleaned = self.score(texts)
        results = []
        for n, text in enumerate(cleaned):
            key = live.group_key(text)
            self.recent.append(key)
            copies = sum(1 for k in self.recent if k == key) if key else 0
            flags = [name for name, limit in THRESHOLDS.items() if scores[name][n] >= limit]
            if copies >= REPEAT_MIN and scores["JUDOL"][n] >= 0.2 and "JUDOL_PROMO" not in flags:
                flags.append("JUDOL_PROMO")  # a gambling-looking line pasted again and again is an advert
            results.append({"flags": flags, "scores": {k: round(float(v[n]), 3) for k, v in scores.items()}, "copies": copies})
        return results


def live_messages(video, seconds):
    sys.path.insert(0, str(ROOT / "references/chat-downloader"))
    from chat_downloader import ChatDownloader

    url = video if video.startswith("http") else f"https://www.youtube.com/watch?v={video}"
    downloader = ChatDownloader()
    chat = downloader.get_chat(url=url, message_types=["text_message"], max_attempts=3, retry_timeout=1)
    started = time.monotonic()
    for raw in chat:
        if time.monotonic() - started >= seconds:
            break
        text = str(raw.get("message") or "").strip()
        if text:
            yield str(raw.get("message_id") or ""), text
    downloader.close()


def replay_messages(path, prefix):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if prefix in line:
                row = json.loads(line)
                if row["platform"] == "youtube-live" and row["thread_id"].startswith(prefix):
                    yield row["id"], row["text"] or ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?")
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--show-all", action="store_true")
    parser.add_argument("--replay")
    parser.add_argument("--video-prefix", default="youtube-live:")
    args = parser.parse_args()
    if not args.video and not args.replay:
        parser.error("give a video id/url, or --replay")
    sys.stdout.reconfigure(encoding="utf-8")

    detector = Detector()
    source = replay_messages(args.replay, args.video_prefix) if args.replay else live_messages(args.video, args.seconds)
    name = re.sub(r"[^\w-]+", "_", args.video or args.video_prefix)
    OUT.mkdir(parents=True, exist_ok=True)
    totals, seen = Counter(), 0
    with (OUT / f"{name}.jsonl").open("a", encoding="utf-8") as out:
        batch = []

        def flush():
            nonlocal seen
            if not batch:
                return
            for (message_id, text), result in zip(batch, detector.judge([t for _, t in batch])):
                seen += 1
                totals.update(result["flags"])
                out.write(json.dumps({"message_id": message_id, "text": text, **result}, ensure_ascii=False) + "\n")
                if result["flags"] or args.show_all:
                    print(f"[{'+'.join(f.replace('JUDOL_', '') for f in result['flags']) or '-':16s}] {text[:140]}", flush=True)
            batch.clear()
            print(f"-- {seen} messages, flagged: {dict(totals)}", flush=True)

        for item in source:
            batch.append(item)
            if len(batch) >= 30:
                flush()
        flush()


if __name__ == "__main__":
    main()
