"""Time-bounded TikTok LIVE collector that writes public chat without author data."""

import argparse
import asyncio
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from TikTokLive import TikTokLiveClient
from TikTokLive.events import CommentEvent, ConnectEvent

DEFAULT_SECONDS = 60
MAX_SECONDS = 3_600
OUTPUT_DIRECTORY = Path("data/raw/tiktok")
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
]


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

    def append(self, message_id: str, text: str, published_at_ms: int) -> None:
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

    @client.on(ConnectEvent)
    async def on_connect(event: ConnectEvent) -> None:
        nonlocal connected_at_ms, output
        connected_at_ms = int(datetime.now().timestamp() * 1_000)
        output = ChatOutput(str(client.room_id), event.unique_id)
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
        output.append(str(event.common.msg_id), text, event.common.create_time)
        print(f"[chat {comments}] {' '.join(text.split())[:280]}")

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
