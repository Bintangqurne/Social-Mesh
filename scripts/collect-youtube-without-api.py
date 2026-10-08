#!/usr/bin/env python3
"""Resume news-video comments and chats through the two vendored reference tools."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
INPUT_JSON = DATA_ROOT / "input/news-channel-video-links.json"
INPUT_IDS = DATA_ROOT / "input/news-channel-video-ids.txt"
YOUTUBE_ROOT = DATA_ROOT / "raw/youtube"
NO_API_PROGRESS = YOUTUBE_ROOT / "no-api-progress.json"
VIDEO_ID_PATTERN = __import__("re").compile(r"^[A-Za-z0-9_-]{6,20}$")

sys.path.insert(0, str(PROJECT_ROOT / "references/youtube-comment-downloader"))
sys.path.insert(0, str(PROJECT_ROOT / "references/chat-downloader"))
sys.path.insert(0, str(PROJECT_ROOT / "references/shared"))

from youtube_comment_downloader import SORT_BY_RECENT, YoutubeCommentDownloader  # noqa: E402
from author_key import author_key, has_brand_pattern  # noqa: E402
from chat_downloader import ChatDownloader  # noqa: E402
from chat_downloader.errors import (  # noqa: E402
    ChatDisabled,
    NoChatReplay,
    ParsingError,
    VideoUnavailable,
)


STOP_REQUESTED = False


def request_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print("\nStop requested; finishing the current video and saving checkpoints...", flush=True)


def utc_now():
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


def load_json(file_path, fallback=None):
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if fallback is not None:
            return fallback
        raise


def official_progress_path():
    matches = sorted(YOUTUBE_ROOT.glob("progress-news-channel-video-ids-*.json"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one news-channel progress file, found {len(matches)}")
    return matches[0]


def empty_no_api_progress():
    return {
        "commentsCompleted": [],
        "chatCompleted": [],
        "chatUnavailable": [],
        "commentsFailed": [],
        "chatFailed": [],
        "lastUpdated": utc_now(),
    }


def save_no_api_progress(progress):
    progress["lastUpdated"] = utc_now()
    atomic_json(NO_API_PROGRESS, progress)


def set_failure(progress, key, video_id, reason):
    progress[key] = [item for item in progress[key] if item["videoId"] != video_id]
    progress[key].append({"videoId": video_id, "reason": reason[:500]})


def remove_failure(progress, key, video_id):
    progress[key] = [item for item in progress[key] if item["videoId"] != video_id]


def parse_like_count(value):
    text = str(value or "0").strip().replace(",", ".").upper()
    multiplier = 1
    if text.endswith("K"):
        multiplier, text = 1_000, text[:-1]
    elif text.endswith("M"):
        multiplier, text = 1_000_000, text[:-1]
    try:
        return int(float(text) * multiplier)
    except ValueError:
        return 0


def iso_from_seconds(value):
    try:
        return datetime.fromtimestamp(float(value), timezone.utc).isoformat().replace("+00:00", "Z")
    except (TypeError, ValueError, OSError):
        return ""


def iso_from_microseconds(value):
    try:
        return iso_from_seconds(float(value) / 1_000_000)
    except (TypeError, ValueError):
        return ""


def collect_comments(video_id):
    downloader = YoutubeCommentDownloader()
    records = []
    seen = set()
    for raw in downloader.get_comments(video_id, sort_by=SORT_BY_RECENT):
        comment_id = str(raw.get("cid") or "")
        text = str(raw.get("text") or "").strip()
        if not comment_id or not text or comment_id in seen:
            continue
        seen.add(comment_id)
        is_reply = bool(raw.get("reply"))
        parent_id = comment_id.split(".", 1)[0] if is_reply and "." in comment_id else None
        metadata = {
            "youtubeCommentId": comment_id,
            "likeCount": parse_like_count(raw.get("votes")),
            "collectionMethod": "youtube-comment-downloader",
        }
        if parent_id:
            metadata["parentCommentId"] = parent_id
        key = author_key("youtube", raw.get("channel"))
        if key:
            metadata["authorKey"] = key
            metadata["displayNameHasBrandPattern"] = has_brand_pattern(raw.get("author"))
        if raw.get("heart"):
            metadata["creatorHearted"] = True
        if not is_reply:
            metadata["replyCount"] = parse_like_count(raw.get("replies"))
        published_at = iso_from_seconds(raw.get("time_parsed"))
        record = {
            "id": comment_id,
            "text": text,
            "normalizedText": "",
            "source": "youtube",
            "videoId": video_id,
            "metadata": metadata,
        }
        if published_at:
            record["publishedAt"] = published_at
        records.append(record)
    return records


def save_comments(video, records):
    video_id = video["videoId"]
    directory = YOUTUBE_ROOT / "videos" / video_id
    metadata = {
        "videoId": video_id,
        "title": video.get("title", ""),
        "channelTitle": video.get("channelName", ""),
        "publishedAt": video.get("publishedAt", ""),
        "viewCount": 0,
        "commentCount": len(records),
        "collectionMethod": "youtube-comment-downloader",
    }
    rows = [{
        "id": item["id"],
        "text": item["text"],
        "videoId": video_id,
        "publishedAt": item.get("publishedAt", ""),
        "likeCount": item["metadata"]["likeCount"],
        "authorKey": item["metadata"].get("authorKey", ""),
    } for item in records]
    atomic_json(directory / "metadata.json", metadata)
    atomic_json(directory / "comments.json", records)
    atomic_csv(directory / "comments.csv", ["id", "text", "videoId", "publishedAt", "likeCount", "authorKey"], rows)


def mark_official_comment_complete(progress_path, video_id):
    progress = load_json(progress_path)
    if video_id not in progress["completedVideos"]:
        progress["completedVideos"].append(video_id)
    progress["failedVideos"] = [item for item in progress["failedVideos"] if item["videoId"] != video_id]
    progress["lastUpdated"] = utc_now()
    atomic_json(progress_path, progress)


def collect_chat(video_id, live_seconds):
    downloader = ChatDownloader()
    try:
        chat = downloader.get_chat(
            url=f"https://www.youtube.com/watch?v={video_id}",
            message_types=["text_message"],
            max_attempts=3,
            retry_timeout=1,
        )
        started = time.monotonic()
        is_live = chat.status == "live"
        records = []
        seen = set()
        for raw in chat:
            if is_live and time.monotonic() - started >= live_seconds:
                break
            message_id = str(raw.get("message_id") or "")
            text = str(raw.get("message") or "").strip()
            if not text:
                continue
            if not message_id:
                payload = f"{video_id}\0{raw.get('timestamp')}\0{text}".encode("utf-8")
                message_id = hashlib.sha256(payload).hexdigest()
            if message_id in seen:
                continue
            seen.add(message_id)
            author = raw.get("author") or {}
            badges = {str(badge.get("title", "")).lower() for badge in author.get("badges") or [] if isinstance(badge, dict)}
            key = author_key("youtube", author.get("id"))
            records.append({
                **({
                    "authorKey": key,
                    "authorIsVerified": "verified" in badges,
                    "authorIsChatOwner": "owner" in badges,
                    "authorIsChatModerator": "moderator" in badges,
                    "authorIsChatSponsor": any("member" in badge for badge in badges),
                } if key else {}),
                "messageId": message_id,
                "videoId": video_id,
                "liveChatId": f"innertube:{video_id}",
                "text": text,
                "publishedAt": iso_from_microseconds(raw.get("timestamp")),
                "messageType": "textMessageEvent",
                "collectedAt": utc_now(),
            })
        return records, chat.status or "unknown"
    finally:
        downloader.close()


def update_live_global_progress(video_id, status):
    progress_path = YOUTUBE_ROOT / "live-chat/progress.json"
    progress = load_json(progress_path, {
        "completed": [], "ended": [], "failed": [], "inProgress": [], "lastUpdated": utc_now()
    })
    for key in ("completed", "ended", "failed", "inProgress"):
        progress[key] = [item for item in progress[key] if item != video_id]
    progress[status].append(video_id)
    progress["lastUpdated"] = utc_now()
    atomic_json(progress_path, progress)


def save_chat(video, records, status):
    video_id = video["videoId"]
    directory = YOUTUBE_ROOT / "live-chat" / video_id
    rows = list(records)
    now = utc_now()
    metadata = {
        "videoId": video_id,
        "liveChatId": f"innertube:{video_id}",
        "title": video.get("title", ""),
        "channelTitle": video.get("channelName", ""),
        "concurrentViewersAtDiscovery": 0,
        "collectionMode": "replay" if status == "past" else "monitor",
        "collectionStartedAt": now,
        "collectionFinishedAt": now,
        "messagesCollected": len(records),
        "collectionMethod": "chat-downloader",
    }
    checkpoint = {
        "videoId": video_id,
        "liveChatId": f"innertube:{video_id}",
        "messagesCollected": len(records),
        "lastCollectedAt": now,
        "status": "COMPLETED",
        "messageTypeCounts": {"textMessageEvent": len(records)},
    }
    atomic_json(directory / "messages.json", records)
    atomic_csv(directory / "messages.csv", [
        "messageId", "videoId", "liveChatId", "text", "publishedAt", "messageType", "collectedAt",
        "authorKey", "authorIsVerified", "authorIsChatOwner", "authorIsChatModerator", "authorIsChatSponsor",
    ], rows)
    atomic_json(directory / "metadata.json", metadata)
    atomic_json(directory / "checkpoint.json", checkpoint)
    update_live_global_progress(video_id, "completed")


def main():
    parser = argparse.ArgumentParser(description="Collect pending YouTube comments and chats without the official API")
    parser.add_argument("--limit", type=int, help="Process at most this many pending videos")
    parser.add_argument("--video-id", help="Collect one additional YouTube video ID without changing the news input list")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay before each video request in seconds")
    parser.add_argument("--workers", type=int, default=4, help="Videos whose comments are fetched in parallel")
    parser.add_argument("--live-seconds", type=float, default=120.0, help="Maximum collection time for a currently live video")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.delay < 0 or args.live_seconds <= 0 or args.workers < 1:
        parser.error("--delay must be non-negative, --live-seconds positive, and --workers at least 1")

    if args.video_id is not None and not VIDEO_ID_PATTERN.fullmatch(args.video_id):
        parser.error("--video-id must be a valid YouTube video ID")

    source = load_json(INPUT_JSON)
    videos_by_id = {item["videoId"]: item for item in source["videos"] if VIDEO_ID_PATTERN.fullmatch(item["videoId"])}
    ordered_ids = [item.strip() for item in INPUT_IDS.read_text(encoding="utf-8").splitlines() if item.strip()]
    official_path = official_progress_path()
    progress = load_json(NO_API_PROGRESS, empty_no_api_progress())
    comments_done = set(progress["commentsCompleted"])
    chat_done = set(progress["chatCompleted"]) | set(progress["chatUnavailable"])
    official = load_json(official_path)
    completed = set(official["completedVideos"])
    official_failures = {item["videoId"]: item["reason"] for item in official["failedVideos"]}
    if args.video_id:
        targets = [videos_by_id.get(args.video_id, {"videoId": args.video_id})]
    else:
        targets = [
            videos_by_id[item]
            for item in ordered_ids
            if item in videos_by_id
            and (item not in completed or (item in comments_done and item not in chat_done))
        ]
    counts = load_json(DATA_ROOT / "input/video-stats-cache.json", {})
    if counts and not args.video_id:
        # Known comment counts: skip videos with none, and take the busiest first.
        targets = [video for video in targets if counts.get(video["videoId"], 1) > 0]
        targets.sort(key=lambda video: -counts.get(video["videoId"], 0))
    if args.limit is not None:
        targets = targets[:args.limit]
    print(f"Pending videos selected: {len(targets)}", flush=True)

    def fetch_comments(video_id):
        """Runs in a worker thread; only returns data, so all file writes stay on the main thread."""
        if args.delay > 0:
            time.sleep(args.delay)
        try:
            return collect_comments(video_id), None
        except Exception as error:  # Upstream libraries expose several request/parser exceptions.
            return None, error

    def already_collected(video_id):
        return (YOUTUBE_ROOT / "videos" / video_id / "comments.json").exists()

    window = deque()
    feed = iter(enumerate(targets, 1))

    def refill(pool):
        while len(window) < args.workers * 2 and not STOP_REQUESTED:
            item = next(feed, None)
            if item is None:
                return
            index, video = item
            video_id = video["videoId"]
            needs_comments = video_id not in comments_done and not already_collected(video_id)
            window.append((index, video, pool.submit(fetch_comments, video_id) if needs_comments else None))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        refill(pool)
        while window:
            index, video, future = window.popleft()
            refill(pool)
            video_id = video["videoId"]
            if STOP_REQUESTED:
                break

            if future is not None:
                print(f"[{index}/{len(targets)}] {video_id}", flush=True)
                comments, error = future.result()
                if error is None:
                    save_comments(video, comments)
                    comments_done.add(video_id)
                    progress["commentsCompleted"] = sorted(comments_done)
                    remove_failure(progress, "commentsFailed", video_id)
                    if video_id in videos_by_id:
                        mark_official_comment_complete(official_path, video_id)
                    print(f"  comments: {len(comments)}", flush=True)
                elif official_failures.get(video_id) == "commentsDisabled":
                    save_comments(video, [])
                    comments_done.add(video_id)
                    progress["commentsCompleted"] = sorted(comments_done)
                    remove_failure(progress, "commentsFailed", video_id)
                    if video_id in videos_by_id:
                        mark_official_comment_complete(official_path, video_id)
                    print("  comments: disabled (saved as empty)", flush=True)
                else:
                    set_failure(progress, "commentsFailed", video_id, f"{type(error).__name__}: {error}")
                    print(f"  comments failed: {type(error).__name__}: {error}", flush=True)
                save_no_api_progress(progress)

            if video_id in chat_done:
                continue
            if not (video.get("actualStartTime") or video.get("activeLiveChatId")):
                # Only streams have a chat replay; asking for one on an ordinary upload always fails.
                chat_done.add(video_id)
                progress["chatUnavailable"] = sorted(set(progress["chatUnavailable"]) | {video_id})
                save_no_api_progress(progress)
                continue
            try:
                messages, status = collect_chat(video_id, args.live_seconds)
                save_chat(video, messages, status)
                chat_done.add(video_id)
                progress["chatCompleted"] = sorted(set(progress["chatCompleted"]) | {video_id})
                remove_failure(progress, "chatFailed", video_id)
                print(f"  chat: {len(messages)} ({status})", flush=True)
            except (ChatDisabled, NoChatReplay, ParsingError, VideoUnavailable) as error:
                chat_done.add(video_id)
                progress["chatUnavailable"] = sorted(set(progress["chatUnavailable"]) | {video_id})
                update_live_global_progress(video_id, "ended")
                print(f"  chat unavailable: {type(error).__name__}", flush=True)
            except Exception as error:  # Continue other videos if upstream parsing changes.
                set_failure(progress, "chatFailed", video_id, f"{type(error).__name__}: {error}")
                update_live_global_progress(video_id, "failed")
                print(f"  chat failed: {type(error).__name__}: {error}", flush=True)
            save_no_api_progress(progress)

    official = load_json(official_path)
    print(
        f"Done. Official-compatible completed videos: {len(official['completedVideos'])}/{len(ordered_ids)}. "
        f"No-API progress: {NO_API_PROGRESS}",
        flush=True,
    )


if __name__ == "__main__":
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    main()
