"""Persistent settings shared by the CLI and the GUI (harness/config.json)."""

from __future__ import annotations

import copy
import json
import os

HARNESS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(HARNESS_DIR, "config.json")

DEFAULTS: dict = {
    # --- model / provider ---
    "provider": "openai",
    "base_url": "http://127.0.0.1:9932/v1",
    "model": "qwen35-9b",
    "api_key": "",
    "remember_key": False,
    "timeout": 60.0,
    "max_tokens": 48,
    "temperature": 0.15,
    "disable_thinking": True,
    "extra_body": {},
    # --- device / loop ---
    "serial": "",
    "touch_backend": "auto",
    "tap_x": 1200,
    "tap_y": 540,
    "frame_width": 640,
    "jpeg_quality": 82,
    "tick_delay": 0.0,
    "max_ticks": 0,
    "dry_run": False,
    "ocr": False,
    "save_frames": False,
    "stop_on_complete": True,
    "outdir": "",
}


def load_config(path: str | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    p = path or DEFAULT_CONFIG_PATH
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            cfg.update(data)
    except (OSError, ValueError):
        pass
    # keep types sane even if the file was hand-edited
    for k, v in DEFAULTS.items():
        if isinstance(v, bool) and k in cfg:
            cfg[k] = bool(cfg[k])
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and k in cfg:
            try:
                cfg[k] = type(v)(cfg[k])
            except (TypeError, ValueError):
                cfg[k] = v
    return cfg


def save_config(cfg: dict, path: str | None = None) -> None:
    p = path or DEFAULT_CONFIG_PATH
    data = dict(cfg)
    if not data.get("remember_key"):
        data["api_key"] = ""  # never persist the key unless the user opted in
    try:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
    except OSError:
        pass
