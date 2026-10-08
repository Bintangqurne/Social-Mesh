"""Locate the system Google Chrome used by the browser-session collectors."""

import os
from pathlib import Path
import sys


def _candidates():
    if sys.platform == "win32":
        roots = [os.environ.get(name) for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
        return [Path(root) / "Google/Chrome/Application/chrome.exe" for root in roots if root]
    if sys.platform == "darwin":
        return [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")]
    return [Path("/usr/bin/google-chrome"), Path("/usr/bin/google-chrome-stable")]


def chrome_path():
    """Return CHROME_PATH from the environment, else the first installed default location."""
    override = os.environ.get("CHROME_PATH")
    if override:
        return Path(override)
    candidates = _candidates()
    return next((path for path in candidates if path.exists()), candidates[0])
