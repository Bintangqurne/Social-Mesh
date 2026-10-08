"""Privacy-preserving extraction of Threads post entities from web JSON."""

from datetime import datetime, timezone
from pathlib import Path
import re
import sys
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from author_key import author_key, handle_features  # noqa: E402

COUNT_FIELDS = (("likeCount", "like_count"), ("replyCount", "direct_reply_count"), ("repostCount", "repost_count"), ("quoteCount", "quote_count"))


def _string(value):
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return None


def _object(value):
    return value if isinstance(value, dict) else {}


def _timestamp(value):
    if isinstance(value, str) and not value.replace(".", "", 1).isdigit():
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        except ValueError:
            return None
    try:
        numeric = float(value)
        if numeric <= 0:
            return None
        if numeric > 10_000_000_000_000:
            numeric /= 1_000_000
        elif numeric > 10_000_000_000:
            numeric /= 1_000
        return datetime.fromtimestamp(numeric, timezone.utc).isoformat().replace("+00:00", "Z")
    except (TypeError, ValueError, OSError):
        return None


def anonymous_url(url):
    """Drop the author handle from a Threads post URL; the post code still identifies the post."""
    return re.sub(r"/@[^/]+/", "/@_/", url) if isinstance(url, str) else url


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _account(user):
    """Pseudonymous account snapshot; the username is reduced to shape features."""
    key = author_key("threads", _string(user.get("pk")) or _string(user.get("id")))
    if not key:
        return None
    return {
        "authorKey": key,
        "platform": "threads",
        "isVerified": user.get("is_verified") is True,
        "isPrivate": user.get("text_post_app_is_private") is True,
        **handle_features(user.get("username")),
    }


def _record(value, source_url, accounts=None):
    caption = _object(value.get("caption"))
    info = _object(value.get("text_post_app_info") or value.get("textPostAppInfo"))
    code = _string(value.get("code")) or _string(value.get("shortcode"))
    record_id = _string(value.get("pk")) or _string(value.get("id")) or _string(value.get("post_id"))
    text = _string(caption.get("text"))
    if not text and (info or code or caption):
        text = _string(value.get("text"))
    if not text:
        text = _string(_object(value.get("content")).get("text"))
    if not record_id or not text or not (caption or info or code):
        return None

    parent_id = (
        _string(info.get("reply_to_id"))
        or _string(info.get("replyToId"))
        or _string(value.get("reply_to_id"))
    )
    is_reply = info.get("is_reply") is True or info.get("isReply") is True
    reply_level = info.get("reply_level", info.get("replyLevel"))
    published_at = (
        _timestamp(value.get("taken_at"))
        or _timestamp(value.get("takenAt"))
        or _timestamp(value.get("created_at"))
        or _timestamp(value.get("createdAt"))
    )
    result = {
        "id": record_id,
        "text": text,
        "source": "threads",
        "sourceUrl": anonymous_url(source_url),
        "recordType": "reply" if is_reply or parent_id else "post",
    }
    if code:
        result["code"] = code
    if parent_id:
        result["parentId"] = parent_id
    if isinstance(reply_level, int) and not isinstance(reply_level, bool) and reply_level >= 0:
        result["replyLevel"] = reply_level
    if published_at:
        result["publishedAt"] = published_at
    for name, key in COUNT_FIELDS:
        count = _count(value.get(key))
        if count is None:
            count = _count(info.get(key))
        if count is not None:
            result[name] = count
    account = _account(_object(value.get("user")))
    if account:
        result["authorKey"] = account["authorKey"]
        if accounts is not None:
            accounts[account["authorKey"]] = account
    return result


def _post_code(source_url):
    match = re.search(r"/post/([^/]+)", urlparse(source_url).path)
    return match.group(1) if match else None


def _walk_dicts(value, skip_feed_data=True):
    if isinstance(value, dict):
        yield value
        for key, child in value.items():
            if skip_feed_data and key == "feedData":
                continue
            yield from _walk_dicts(child, skip_feed_data)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_dicts(child, skip_feed_data)


def _reply_records(value, source_url, accounts=None):
    for candidate in _walk_dicts(value, skip_feed_data=False):
        record = _record(candidate, source_url, accounts)
        info = _object(candidate.get("text_post_app_info") or candidate.get("textPostAppInfo"))
        if record and (info.get("is_reply") is True or info.get("isReply") is True):
            yield record


def extract_threads_records(payload, source_url, target_code=None, accounts=None):
    """Extract only the requested root post and its direct/nested reply tree.

    When accounts is a dict it is filled with one pseudonymous snapshot per author.
    """
    target_code = target_code or _post_code(source_url)
    if not target_code:
        return []

    records = {}
    for candidate in _walk_dicts(payload):
        if _string(candidate.get("code")) == target_code:
            root = _record(candidate, source_url, accounts)
            if root and root["recordType"] == "post":
                records.setdefault(root["id"], root)

        media = candidate.get("media")
        if not isinstance(media, dict):
            continue
        info = _object(media.get("text_post_app_info") or media.get("textPostAppInfo"))
        direct_replies = info.get("direct_replies", info.get("directReplies"))
        for reply in _reply_records(direct_replies, source_url, accounts):
            records.setdefault(reply["id"], reply)
    return list(records.values())
