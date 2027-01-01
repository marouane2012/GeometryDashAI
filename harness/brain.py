"""LLM brain: provider-agnostic decision maker.

The model sees one downscaled screenshot per tick and must answer with a tiny
JSON object. Everything here is defensive: JSON extraction, one retry, and a
fail-safe that keeps the touch neutral on errors, so a confused model or a
flaky network can never leave the touch stuck down silently.
"""

from __future__ import annotations

import io
import json
import re
import threading
import time

import requests

import providers
from providers import Cancelled, ProviderError

JSON_RE = re.compile(r"\{[^{}]*\}", re.S)
VALID_STATES = ("playing", "dead", "complete", "menu")


def _transient(err: ProviderError) -> bool:
    """Connection errors, timeouts, 408/409/425/429 and 5xx deserve one retry."""
    s = err.status
    return s is None or s in (408, 409, 425, 429) or s >= 500


class Brain:
    def __init__(self, provider: str = "openai",
                 base_url: str = "http://127.0.0.1:9932",
                 model: str = "qwen35-9b",
                 api_key: str = "",
                 timeout: float = 60.0,
                 max_tokens: int = 48,
                 temperature: float = 0.15,
                 disable_thinking: bool = True,
                 extra_body: dict | None = None):
        self.provider = provider if provider in providers.PROVIDERS else "openai"
        self.base_url = providers.normalize_base_url(self.provider, base_url)
        self.model = model
        self.api_key = api_key
        self.timeout = float(timeout)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.disable_thinking = bool(disable_thinking)
        self.extra_body = extra_body or {}

        self.session = requests.Session()
        self._cancel = threading.Event()

        self.total_in_tokens = 0
        self.total_out_tokens = 0
        self.calls = 0
        self.retries = 0
        self.errors = 0

    # -- lifecycle ---------------------------------------------------------
    def cancel(self) -> None:
        """Abort the in-flight request (called from another thread by Stop)."""
        self._cancel.set()

    def close(self) -> None:
        try:
            self.session.close()
        except Exception:
            pass

    def _call(self, system: str, text: str, jpeg: bytes) -> dict:
        return providers.chat(
            provider=self.provider, base_url=self.base_url, model=self.model,
            api_key=self.api_key, system=system, text=text, jpeg_bytes=jpeg,
            max_tokens=self.max_tokens, temperature=self.temperature,
            timeout=self.timeout, disable_thinking=self.disable_thinking,
            extra_body=self.extra_body, cancel_event=self._cancel,
            session=self.session)

    # -- JSON parsing ------------------------------------------------------
    @staticmethod
    def _extract(text: str) -> dict | None:
        for m in JSON_RE.finditer(text or ""):
            candidate = m.group(0)
            for attempt in (candidate,
                            re.sub(r",\s*}", "}", candidate.replace("'", '"'))):
                try:
                    obj = json.loads(attempt)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
        return None

    @staticmethod
    def _normalize(obj: dict) -> dict | None:
        action = str(obj.get("action", "")).strip().lower()
        # tolerate a few natural spellings
        if action in ("jump", "press", "down", "tap"):
            action = "hold"
        elif action in ("fall", "up", "none", "let_go"):
            action = "release"
        if action not in ("hold", "release"):
            return None
        state = str(obj.get("state", "unknown")).strip().lower()
        if state not in VALID_STATES:
            state = "unknown"
        mode = str(obj.get("mode", "?")).strip().lower()[:12] or "?"
        why = str(obj.get("why", ""))[:80]
        try:
            plan_for = max(1, min(8, int(obj.get("for", 1))))
        except (TypeError, ValueError):
            plan_for = 1
        return {"action": action, "state": state, "mode": mode, "why": why,
                "plan_for": plan_for}

    # -- main entry --------------------------------------------------------
    def decide(self, system_prompt: str, jpeg_bytes: bytes, context: str,
               last_action: str = "release") -> dict:
        """One perception->decision round trip. Never raises on API errors."""
        t0 = time.time()
        tin = tout = 0
        last_err = ""
        parsed = None
        err_obj: ProviderError | None = None

        for json_attempt in range(2):
            text = context
            if json_attempt == 1:
                text = context + " (reply with ONLY the JSON object)"
            out = None
            for http_attempt in range(2):
                try:
                    out = self._call(system_prompt, text, jpeg_bytes)
                    break
                except Cancelled:
                    raise
                except ProviderError as e:
                    self.errors += 1
                    last_err = str(e)
                    err_obj = e
                    if http_attempt == 0 and _transient(e):
                        time.sleep(0.8)
                        continue
                    break
            if out is None:
                break
            err_obj = None
            self.calls += 1
            tin += out["in_tokens"]
            tout += out["out_tokens"]
            self.total_in_tokens += out["in_tokens"]
            self.total_out_tokens += out["out_tokens"]
            raw = out.get("content") or ""
            obj = self._extract(raw)
            if obj is not None:
                norm = self._normalize(obj)
                if norm is not None:
                    parsed = norm
                    break
            self.retries += 1
        latency = (time.time() - t0) * 1000

        if parsed is not None:
            return {"action": parsed["action"], "state": parsed["state"],
                    "mode": parsed["mode"], "why": parsed["why"],
                    "plan_for": parsed["plan_for"],
                    "latency_ms": latency, "in_tokens": tin,
                    "out_tokens": tout, "parsed": True}

        if err_obj is not None:
            # API failure: stay neutral (release) and let the engine decide
            # whether to keep retrying or stop after repeated errors.
            return {"action": "release", "state": "unknown", "mode": "?",
                    "why": f"api-error: {last_err}"[:80], "plan_for": 1,
                    "latency_ms": latency, "in_tokens": tin,
                    "out_tokens": tout, "parsed": False,
                    "error": last_err}

        # The model answered but not with usable JSON -> repeat last action.
        return {"action": release_or(last_action), "state": "unknown", "mode": "?",
                "why": "parse-fail (repeating last action)", "plan_for": 1,
                "latency_ms": latency, "in_tokens": tin,
                "out_tokens": tout, "parsed": False,
                "error": "parse-fail"}

    # -- connectivity test -------------------------------------------------
    def test(self) -> dict:
        """Send a tiny synthetic image and check the model answers 'OK'."""
        t0 = time.time()
        try:
            from PIL import Image, ImageDraw
            img = Image.new("RGB", (160, 80), "white")
            d = ImageDraw.Draw(img)
            d.rectangle((20, 20, 140, 60), outline="black", width=3)
            d.text((60, 32), "OK", fill="black")
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
            out = self._call(
                "You are a connection test. Reply with exactly: OK",
                "Reply with exactly: OK.", buf.getvalue())
            content = (out.get("content") or "").strip()
            ok = "OK" in content.upper()[:40]
            return {"ok": ok, "latency_ms": (time.time() - t0) * 1000,
                    "message": content[:80] if ok else f"unexpected reply: {content[:80]!r}",
                    "in_tokens": out.get("in_tokens", 0),
                    "out_tokens": out.get("out_tokens", 0)}
        except Cancelled:
            return {"ok": False, "latency_ms": 0, "message": "cancelled"}
        except ProviderError as e:
            return {"ok": False, "latency_ms": (time.time() - t0) * 1000,
                    "message": str(e)}
        except Exception as e:  # never crash the GUI thread
            return {"ok": False, "latency_ms": (time.time() - t0) * 1000,
                    "message": f"{type(e).__name__}: {e}"}


def release_or(last_action: str) -> str:
    return last_action if last_action in ("hold", "release") else "release"
