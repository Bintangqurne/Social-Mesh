"""Time-bounded TikTok LIVE collector that writes public chat with pseudonymous authors."""

import argparse
import asyncio
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from TikTokLive import TikTokLiveClient
from TikTokLive.events import CommentEvent, ConnectEvent, GiftEvent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "references/shared"))
from author_key import author_key, handle_features, has_brand_pattern  # noqa: E402

DEFAULT_SECONDS = 60
MAX_SECONDS = 3_600
OUTPUT_DIRECTORY = Path("data/raw/tiktok")
# Gifts live in their own folder: build_corpus reads every file in data/raw/tiktok as chat.
GIFT_DIRECTORY = Path("data/raw/tiktok-gifts")
# Identities of accounts whose handle or nickname looks like a gambling brand. Kept apart from the dataset
# (data/** is git-ignored) so a person can review them and block in the TikTok app; never exported.
CANDIDATES_PATH = Path("data/private/moderation-candidates.jsonl")
CSV_FIELDS = [
    "id",
    "text",
    "source",
    "sourceDataset",
    "publishedAt",
    "receivedAt",
    "roomId",
    "messageId",
    "liveUrl",
    "authorKey",
    "accountAgeDaysAtPost",
    "authorCreatedAt",
    "authorFollowerCount",
    "authorFollowingCount",
    "authorIsVerified",
    "authorIsModerator",
    "authorIsSubscriber",
    "authorIsFollowerOfHost",
    "hasBio",
    "handleLength",
    "handleDigitRatio",
    "handleTrailingDigits",
    "handleHasBrandPattern",
    "displayNameHasBrandPattern",
]


def author_fields(event: Any, published_at_ms: int) -> dict:
    """Pseudonymous author snapshot; handle, nickname, and bio are reduced to shape features."""
    user = getattr(event, "user", None)
    key = author_key("tiktok", getattr(user, "id", None) or None)
    if not key:
        return {}
    follow, identity = getattr(user, "follow_info", None), getattr(event, "user_identity", None)
    fields = {
        "authorKey": key,
        "authorFollowerCount": getattr(follow, "follower_count", None),
        "authorFollowingCount": getattr(follow, "following_count", None),
        "authorIsVerified": bool(getattr(user, "verified", False)),
        "authorIsModerator": bool(getattr(identity, "is_moderator_of_anchor", False)),
        "authorIsSubscriber": bool(getattr(identity, "is_subscriber_of_anchor", False)),
        "authorIsFollowerOfHost": bool(getattr(identity, "is_follower_of_anchor", False)),
        "hasBio": bool(str(getattr(user, "bio_description", "") or "").strip()),
        **handle_features(getattr(user, "display_id", None)),
        "displayNameHasBrandPattern": has_brand_pattern(getattr(user, "nickname", None)),
    }
    created = getattr(user, "create_time", 0) or 0
    if created > 0:
        created_ms = created if created > 10_000_000_000 else created * 1_000
        fields["authorCreatedAt"] = datetime.fromtimestamp(created_ms / 1_000, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        fields["accountAgeDaysAtPost"] = int((published_at_ms - created_ms) // 86_400_000)
    return fields


class ModerationCandidates:
    """One line per account whose handle or nickname matches a gambling brand pattern, once per run."""

    def __init__(self, room_id: str) -> None:
        self.room_id = room_id
        self.seen: set = set()

    def note(self, event: Any, fields: dict) -> None:
        user = getattr(event, "user", None)
        key = fields.get("authorKey")
        if not key or key in self.seen or not (fields.get("handleHasBrandPattern") or fields.get("displayNameHasBrandPattern")):
            return
        self.seen.add(key)
        CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = {"authorKey": key, "platform": "tiktok", "handle": getattr(user, "display_id", None),
                  "nickname": getattr(user, "nickname", None), "roomId": self.room_id,
                  "seenAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                  "reason": "brand pattern in handle" if fields.get("handleHasBrandPattern") else "brand pattern in nickname"}
        with CANDIDATES_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


class GiftOutput:
    """Gifts as JSON Lines: who (pseudonym and handle shape), which gift, how many."""

    def __init__(self, room_id: str) -> None:
        GIFT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        self.path = GIFT_DIRECTORY / f"{room_id}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.jsonl"
        self.room_id = room_id
        self.file = self.path.open("a", encoding="utf-8")

    def append(self, message_id: str, gift_name: str, count: int, diamonds: Any, published_at_ms: int, author: dict) -> None:
        record = {
            "id": f"tiktok-gift:{self.room_id}:{message_id}", "source": "tiktok", "sourceDataset": "tiktok-live-gift",
            "publishedAt": datetime.fromtimestamp(published_at_ms / 1_000, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
            "roomId": self.room_id, "giftName": gift_name, "giftCount": count, "giftDiamonds": diamonds, **author,
        }
        self.file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        ChatOutput._flush(self.file)

    def close(self) -> None:
        self.file.close()


class ChatOutput:
    """Append each collected message to durable CSV and JSON Lines files."""

    def __init__(self, room_id: str, unique_id: str) -> None:
        started_at = datetime.now(timezone.utc)
        run_id = f"{room_id}-{started_at.strftime('%Y%m%dT%H%M%SZ')}"
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        self.csv_path = OUTPUT_DIRECTORY / f"{run_id}.csv"
        self.jsonl_path = OUTPUT_DIRECTORY / f"{run_id}.jsonl"
        self.csv_file = self.csv_path.open("w", encoding="utf-8", newline="")
        self.jsonl_file = self.jsonl_path.open("w", encoding="utf-8")
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=CSV_FIELDS)
        self.csv_writer.writeheader()
        self._flush(self.csv_file)
        self.room_id = room_id
        self.live_url = f"https://www.tiktok.com/@{unique_id}/live"

    @staticmethod
    def _flush(file: Any) -> None:
        file.flush()
        os.fsync(file.fileno())

    def append(self, message_id: str, text: str, published_at_ms: int, author: Optional[dict] = None) -> None:
        published_at = datetime.fromtimestamp(published_at_ms / 1_000, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        record = {
            "id": f"tiktok:{self.room_id}:{message_id}",
            "text": text,
            "source": "tiktok",
            "sourceDataset": "tiktok-live",
            "publishedAt": published_at,
            "receivedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "roomId": self.room_id,
            "messageId": message_id,
            "liveUrl": self.live_url,
            **(author or {}),
        }
        self.jsonl_file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._flush(self.jsonl_file)
        self.csv_writer.writerow(record)
        self._flush(self.csv_file)

    def close(self) -> None:
        self.csv_file.close()
        self.jsonl_file.close()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect new TikTok LIVE chat into CSV and JSON Lines files."
    )
    parser.add_argument("--username", required=True, help="TikTok username or LIVE URL")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument(
        "--seconds",
        type=int,
        help=f"Read duration in seconds (1-{MAX_SECONDS}; default: {DEFAULT_SECONDS})",
    )
    duration.add_argument("--until-end", action="store_true", help="Keep collecting until the TikTok LIVE ends")
    arguments = parser.parse_args()
    if arguments.seconds is None:
        arguments.seconds = DEFAULT_SECONDS
    if arguments.until_end:
        arguments.seconds = None
    if arguments.seconds is not None and not 1 <= arguments.seconds <= MAX_SECONDS:
        parser.error(f"--seconds must be an integer from 1 to {MAX_SECONDS}.")
    return arguments


async def main() -> None:
    arguments = parse_arguments()
    client = TikTokLiveClient(unique_id=arguments.username)
    connected = asyncio.Event()
    comments = 0
    connected_at_ms = 0
    output: Optional[ChatOutput] = None
    gifts: Optional[GiftOutput] = None
    candidates: Optional[ModerationCandidates] = None
    gift_count = 0

    @client.on(ConnectEvent)
    async def on_connect(event: ConnectEvent) -> None:
        nonlocal connected_at_ms, output, gifts, candidates
        connected_at_ms = int(datetime.now().timestamp() * 1_000)
        output = ChatOutput(str(client.room_id), event.unique_id)
        gifts = GiftOutput(str(client.room_id))
        candidates = ModerationCandidates(str(client.room_id))
        connected.set()
        duration_text = "until the TikTok LIVE ends" if arguments.until_end else f"for {arguments.seconds} seconds"
        print(f"Connected to room {client.room_id}. Reading new chat {duration_text}...")
        print(f"Writing each chat immediately to {output.csv_path} and {output.jsonl_path}.")

    @client.on(CommentEvent)
    async def on_comment(event: CommentEvent) -> None:
        nonlocal comments
        if output is None or event.common is None or event.common.create_time < connected_at_ms:
            return
        comments += 1
        text = str(event.comment or "")
        fields = author_fields(event, event.common.create_time)
        output.append(str(event.common.msg_id), text, event.common.create_time, fields)
        if candidates is not None:
            candidates.note(event, fields)
        print(f"[chat {comments}] {' '.join(text.split())[:280]}")

    @client.on(GiftEvent)
    async def on_gift(event: GiftEvent) -> None:
        nonlocal gift_count
        if gifts is None or event.common is None or event.common.create_time < connected_at_ms:
            return
        gift = getattr(event, "gift", None)
        if getattr(gift, "streakable", False) and getattr(event, "streaking", False):
            return  # a streak repeats the event; record it once, when it ends
        fields = author_fields(event, event.common.create_time)
        if not fields:
            return
        gift_count += 1
        gifts.append(str(event.common.msg_id), str(getattr(gift, "name", "") or ""), int(getattr(event, "repeat_count", 1) or 1),
                     getattr(gift, "diamond_count", None), event.common.create_time, fields)
        if candidates is not None:
            candidates.note(event, fields)

    connection_task = await client.start(process_connect_events=False)
    try:
        try:
            await asyncio.wait_for(connected.wait(), timeout=30)
        except asyncio.TimeoutError as error:
            raise RuntimeError("Timed out while waiting for the TikTok LIVE connection.") from error

        completed, _ = await asyncio.wait({connection_task}, timeout=arguments.seconds)
        if connection_task in completed:
            connection_task.result()
        else:
            await client.disconnect()
    finally:
        if not connection_task.done():
            await client.disconnect()
        await asyncio.gather(connection_task, return_exceptions=True)
        if gifts is not None:
            gifts.close()
        if output is not None:
            output.close()
            print(f"Stopped. New chat messages saved: {comments}.")
        else:
            print("Stopped. No chat file was created because the connection was not established.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Stopped (SIGINT). Chats received before interruption were already saved.")
    except (OSError, RuntimeError) as error:
        print(f"Connection failed: {error}")
        raise SystemExit(1) from error
