"""Cross-platform helpers for locating and running adb.

Works on Linux, macOS and Windows. On Windows every subprocess is started
with CREATE_NO_WINDOW so a GUI launched with pythonw.exe never flashes
console windows for each screenshot / touch event.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

_ADB: str | None = None


def _candidates() -> list[str]:
    out: list[str] = []
    env = os.environ.get("ADB")
    if env:
        out.append(env)
    found = shutil.which("adb")
    if found:
        out.append(found)
    home = os.path.expanduser("~")
    if sys.platform.startswith("win"):
        local = os.environ.get("LOCALAPPDATA", "")
        out += [
            os.path.join(local, "Android", "Sdk", "platform-tools", "adb.exe"),
            r"C:\platform-tools\adb.exe",
            r"C:\Android\platform-tools\adb.exe",
            r"C:\Program Files\Android\platform-tools\adb.exe",
        ]
    elif sys.platform == "darwin":
        out += [
            os.path.join(home, "Library/Android/sdk/platform-tools/adb"),
            "/opt/homebrew/bin/adb",
            "/usr/local/bin/adb",
        ]
    else:
        out += [
            os.path.join(home, "Android/Sdk/platform-tools/adb"),
            "/usr/bin/adb",
            "/usr/local/bin/adb",
            "/snap/bin/adb",
        ]
    # keep order, drop duplicates / empties
    seen: set[str] = set()
    return [c for c in out if c and not (c in seen or seen.add(c))]


def find_adb(refresh: bool = False) -> str:
    """Return the path to the adb executable, or raise RuntimeError."""
    global _ADB
    if _ADB and not refresh and os.path.exists(_ADB):
        return _ADB
    for c in _candidates():
        if os.path.isfile(c) and (sys.platform.startswith("win") or os.access(c, os.X_OK)):
            _ADB = c
            return c
    raise RuntimeError(
        "adb not found. Install Android platform-tools and make sure 'adb' is "
        "on PATH (or set the ADB environment variable to the full path)."
    )


def _no_window() -> dict:
    if sys.platform.startswith("win"):
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def adb_args(serial: str | None = None) -> list[str]:
    return [find_adb()] + (["-s", serial] if serial else [])


def run_adb(args: list[str], serial: str | None = None, timeout: float = 5.0
            ) -> subprocess.CompletedProcess:
    """Run adb with bytes output (works for binary screencap too)."""
    cmd = adb_args(serial) + list(args)
    return subprocess.run(cmd, capture_output=True, timeout=timeout,
                          **_no_window())


def list_devices() -> list[tuple[str, str]]:
    """Return [(serial, state), ...] from `adb devices` (state: device, offline...)."""
    r = run_adb(["devices"], timeout=8)
    text = (r.stdout or b"").decode("utf-8", "replace")
    devs: list[tuple[str, str]] = []
    for line in text.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and not line.startswith("*"):
            devs.append((parts[0], parts[1]))
    return devs
