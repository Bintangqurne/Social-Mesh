"""Pseudonymous author keys and non-identifying account features shared by the collectors.

Raw handles, display names, bios, and avatars are only ever read here to derive
features; callers must store the returned values, never the inputs.
"""

import hashlib
import hmac
import os
from pathlib import Path
import re
import secrets
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SALT_PATH = PROJECT_ROOT / "data/private/author-salt.txt"
KEY_LENGTH = 20

# Gambling words are common inside ordinary names ("edwin", "elisabet", "toto"),
# so the short ones only count when glued to a number, as in real brand handles.
# Brand stems from the corpus (garuda, pulau, banteng, ...) count only with trailing digits, or as a whole brand word.
# Still a weak signal: "elisabet99" matches just like "rajabet88".
BRAND_PATTERN = re.compile(
    r"slot|gacor|togel|judi|casino|maxwin|jackpot|scatter"
    r"|(?:bet|win|toto|jp)\d{2,}|\d{2,}(?:bet|win|toto)"
    r"|(?:garuda|pulau|banteng|berkah|petarung|mantul|weton|gajah|harta|receh|supermoney|probet|lesti|puas|foya|viabola|dewadora)[a-z]{0,6}\d{2,4}"
    r"|hoki|freebet|pstoto|vikingtoto|agustoto|pulauwin"
)

_salt = None


def load_salt():
    """Return the project salt, creating it once. Copy the file to share keys across machines."""
    global _salt
    if _salt is None:
        value = os.environ.get("AUTHOR_HASH_SALT", "").strip()
        if not value:
            try:
                value = SALT_PATH.read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                value = ""
        if not value:
            value = secrets.token_hex(32)
            SALT_PATH.parent.mkdir(parents=True, exist_ok=True)
            SALT_PATH.write_text(value + "\n", encoding="utf-8")
        _salt = value
    return _salt


def author_key(platform, user_id, salt=None):
    """Stable pseudonym for one platform account; None when the ID is missing."""
    if user_id is None or not str(user_id).strip():
        return None
    message = f"{platform}:{str(user_id).strip()}".encode("utf-8")
    return hmac.new((salt or load_salt()).encode("utf-8"), message, hashlib.sha256).hexdigest()[:KEY_LENGTH]


def has_brand_pattern(value):
    return bool(BRAND_PATTERN.search(re.sub(r"[^a-z0-9]", "", str(value or "").lower())))


def handle_features(handle):
    """Shape of a handle without the handle itself."""
    text = str(handle or "").strip().lstrip("@").lower()
    if not text:
        return {}
    digits = sum(character.isdigit() for character in text)
    return {
        "handleLength": len(text),
        "handleDigitRatio": round(digits / len(text), 2),
        "handleTrailingDigits": len(text) - len(text.rstrip("0123456789")),
        "handleHasBrandPattern": has_brand_pattern(text),
    }


def bio_features(bio, urls=()):
    """Presence and shape of a profile bio; the bio text is not kept."""
    text = str(bio or "").strip()
    hosts = [urlparse(url).hostname for url in urls if isinstance(url, str)]
    hosts = [host.removeprefix("www.") for host in hosts if host]
    features = {
        "hasBio": bool(text),
        "bioLength": len(text),
        "bioHasUrl": bool(hosts) or bool(re.search(r"https?://|www\.|\b(?:t\.me|wa\.me|bit\.ly)/", text, re.I)),
        "bioHasBrandPattern": has_brand_pattern(text),
    }
    if hosts:
        features["bioUrlDomain"] = hosts[0]
    return features
