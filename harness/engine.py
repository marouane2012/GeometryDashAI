"""Shared run loop for the CLI and the GUI.

Per tick:  screencap -> downscale -> model decides hold/release ->
           adb injects touch -> CSV row + callback event.

The engine is callback driven:
    engine = HarnessEngine(cfg, on_event)
    engine.run()                      # blocking; call from a thread
    engine.request_stop()             # from any thread (GUI Stop button)
Events: ("log", str), ("tick", {"row": dict, "preview": PIL.Image}),
        ("finish", summary dict).
"""

from __future__ import annotations

import csv
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime

import prompts
import providers
from brain import Brain
from hands import NullTouch, TouchController
from perceive import AttemptTracker, FrameSource, read_progress
from providers import Cancelled

HARNESS_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_FIELDS = ["tick", "t_offset_s", "action", "state", "mode", "attempts",
              "pct", "why", "latency_ms", "capture_ms", "in_tokens",
              "out_tokens", "parsed", "touch_latency_ms", "flash", "planned",
              "error"]

MAX_CONSECUTIVE_API_ERRORS = 3


@dataclass
class RunConfig:
    # model
    provider: str = "openai"
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    timeout: float = 60.0
    max_tokens: int = 48
    temperature: float = 0.15
    disable_thinking: bool = True
    extra_body: dict = field(default_factory=dict)
    # game / loop
    serial: str | None = None
    touch_backend: str = "auto"
    tap_x: int = 1200
    tap_y: int = 540
    frame_width: int = 640
    jpeg_quality: int = 82
    tick_delay: float = 0.0
    max_ticks: int = 0
    dry_run: bool = False
    ocr: bool = False
    save_frames: bool = False
    stop_on_complete: bool = True
    outdir: str = ""


def make_run_config(cfg: dict) -> RunConfig:
    """Build a RunConfig from the settings dict (config.json / CLI / GUI)."""
    provider = cfg.get("provider") or "openai"
    if provider not in providers.PROVIDERS:
        provider = "openai"
    base_url = providers.normalize_base_url(
        provider, cfg.get("base_url") or providers.PROVIDERS[provider]["base_url"])
    api_key = providers.resolve_api_key(provider, base_url, cfg.get("api_key") or "")
    extra = cfg.get("extra_body") or {}
    if isinstance(extra, str):
        import json
        try:
            extra = json.loads(extra) if extra.strip() else {}
        except ValueError:
            extra = {}
    if not isinstance(extra, dict):
        extra = {}
    outdir = cfg.get("outdir") or os.path.join(HARNESS_DIR, "runs")
    return RunConfig(
        provider=provider,
        base_url=base_url,
        model=str(cfg.get("model") or "").strip(),
        api_key=api_key,
        timeout=float(cfg.get("timeout", 60.0)),
        max_tokens=int(cfg.get("max_tokens", 48)),
        temperature=float(cfg.get("temperature", 0.15)),
        disable_thinking=bool(cfg.get("disable_thinking", True)),
        extra_body=extra,
        serial=(cfg.get("serial") or None),
        touch_backend=str(cfg.get("touch_backend") or "auto"),
        tap_x=int(cfg.get("tap_x", 1200)),
        tap_y=int(cfg.get("tap_y", 540)),
        frame_width=int(cfg.get("frame_width", 640)),
        jpeg_quality=int(cfg.get("jpeg_quality", 82)),
        tick_delay=float(cfg.get("tick_delay", 0.0)),
        max_ticks=int(cfg.get("max_ticks", 0)),
        dry_run=bool(cfg.get("dry_run", False)),
        ocr=bool(cfg.get("ocr", False)),
        save_frames=bool(cfg.get("save_frames", False)),
        stop_on_complete=bool(cfg.get("stop_on_complete", True)),
        outdir=outdir,
    )


class HarnessEngine:
    def __init__(self, cfg: RunConfig, on_event=None):
        self.cfg = cfg
        self.on_event = on_event or (lambda kind, data: None)
        self.stop_event = threading.Event()
        self.brain: Brain | None = None
        self.touch = None
        self._preview_ok = True

    # -- control -----------------------------------------------------------
    def _emit(self, kind: str, data) -> None:
        try:
            self.on_event(kind, data)
        except Exception:
            pass

    def request_stop(self) -> None:
        """Idempotent, thread-safe: release the touch NOW, then unwind."""
        self.stop_event.set()
        t = self.touch
        if t is not None:
            try:
                t.safety_release()
            except Exception:
                pass
        b = self.brain
        if b is not None:
            try:
                b.cancel()
            except Exception:
                pass

    # -- main loop ---------------------------------------------------------
    def run(self) -> dict:
        cfg = self.cfg
        emit = self._emit
        os.makedirs(cfg.outdir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(cfg.outdir, f"run_{stamp}.csv")
        frames_dir = os.path.join(cfg.outdir, f"frames_{stamp}")
        t_start = time.time()
        tick = 0
        log = None
        summary: dict = {
            "reason": "finished", "ticks": 0, "csv": csv_path,
            "frames_dir": None, "provider": cfg.provider, "model": cfg.model,
            "error": "", "elapsed_s": 0.0,
        }
        try:
            if not cfg.model:
                raise RuntimeError("No model configured.")
            if cfg.save_frames:
                os.makedirs(frames_dir, exist_ok=True)
                summary["frames_dir"] = frames_dir

            src = FrameSource(cfg.serial, width=cfg.frame_width,
                              quality=cfg.jpeg_quality)
            self.brain = Brain(
                provider=cfg.provider, base_url=cfg.base_url, model=cfg.model,
                api_key=cfg.api_key, timeout=cfg.timeout,
                max_tokens=cfg.max_tokens, temperature=cfg.temperature,
                disable_thinking=cfg.disable_thinking, extra_body=cfg.extra_body)
            self.touch = (NullTouch() if cfg.dry_run else
                          TouchController(cfg.serial, cfg.tap_x, cfg.tap_y,
                                          backend=cfg.touch_backend))
            tracker = AttemptTracker()

            emit("log", f"csv: {csv_path}")
            emit("log", f"model: {cfg.provider} | {cfg.model} | {cfg.base_url}")
            emit("log", f"touch: {self.touch.backend} tap=({cfg.tap_x},{cfg.tap_y}) "
                        f"dry={cfg.dry_run} thinking={'off' if cfg.disable_thinking else 'on'}")

            log = open(csv_path, "w", newline="")
            writer = csv.DictWriter(log, fieldnames=CSV_FIELDS)
            writer.writeheader()

            last_action = "release"
            plan_left = 0
            consec_errors = 0
            last_progress_pct: int | None = None

            while not self.stop_event.is_set():
                t0 = time.time()
                frame = src.grab()
                flash = src.flash
                planned = False

                if plan_left > 0:
                    # Trust the model's own plan: skip the LLM, keep the action.
                    decision = {"action": last_action, "state": "playing",
                                "mode": "planned", "why": "planned tick",
                                "plan_for": 0, "latency_ms": 0.0,
                                "in_tokens": 0, "out_tokens": 0,
                                "parsed": True}
                    plan_left -= 1
                    planned = True
                else:
                    decision = self.brain.decide(
                        prompts.SYSTEM_PROMPT, frame.jpeg,
                        prompts.USER_TEMPLATE.format(
                            tick=tick, t=t0 - t_start, last=last_action,
                            attempts=tracker.attempts) + "\n",
                        last_action=last_action)
                    if not decision.get("error"):
                        plan_left = max(0, decision["plan_for"] - 1)

                err = decision.get("error", "")
                attempts = tracker.update(decision["state"], flash)
                pct = read_progress(frame.full) if cfg.ocr else None
                if pct is not None:
                    last_progress_pct = pct

                # --- hands -------------------------------------------------
                if not cfg.dry_run:
                    if err or decision["state"] == "dead":
                        self.touch.release()          # neutral on death / API error
                    elif decision["action"] == "hold":
                        self.touch.hold()
                    else:
                        self.touch.release()

                if cfg.save_frames and not planned:
                    try:
                        with open(os.path.join(frames_dir, f"t{tick:05d}.jpg"), "wb") as f:
                            f.write(frame.jpeg)
                    except OSError:
                        pass

                row = {
                    "tick": tick,
                    "t_offset_s": round(t0 - t_start, 2),
                    "action": decision["action"],
                    "state": decision["state"],
                    "mode": decision["mode"],
                    "attempts": attempts,
                    "pct": pct if pct is not None else "",
                    "why": decision["why"],
                    "latency_ms": round(decision["latency_ms"], 1),
                    "capture_ms": round(frame.seconds * 1000, 1),
                    "in_tokens": decision["in_tokens"],
                    "out_tokens": decision["out_tokens"],
                    "parsed": decision["parsed"],
                    "touch_latency_ms": round(self.touch.last_latency, 1),
                    "flash": int(flash),
                    "planned": planned,
                    "error": err[:200],
                }
                writer.writerow(row)
                log.flush()

                emit("tick", {"row": row, "preview": frame.small, "tick": tick})
                tick += 1

                if err:
                    consec_errors += 1
                    if consec_errors >= MAX_CONSECUTIVE_API_ERRORS:
                        summary["reason"] = ("parse-error" if err == "parse-fail"
                                             else "api-error")
                        summary["error"] = err
                        break
                else:
                    consec_errors = 0

                last_action = "release" if err else decision["action"]

                if cfg.stop_on_complete and decision["state"] == "complete":
                    summary["reason"] = "complete"
                    break
                if cfg.max_ticks and tick >= cfg.max_ticks:
                    summary["reason"] = "max-ticks"
                    break

                elapsed = time.time() - t0
                if cfg.tick_delay > elapsed:
                    self.stop_event.wait(cfg.tick_delay - elapsed)

            if summary["reason"] == "finished" and self.stop_event.is_set():
                summary["reason"] = "stopped"
        except Cancelled:
            summary["reason"] = "stopped"
        except Exception as e:  # never let a run die silently
            summary["reason"] = "error"
            summary["error"] = f"{type(e).__name__}: {e}"
            emit("log", f"ERROR: {summary['error']}")
        finally:
            if self.touch is not None:
                try:
                    self.touch.safety_release()
                except Exception:
                    pass
            if log is not None:
                try:
                    log.close()
                except Exception:
                    pass
            b = self.brain
            summary["ticks"] = tick
            summary["elapsed_s"] = round(time.time() - t_start, 1)
            summary["calls"] = b.calls if b else 0
            summary["retries"] = b.retries if b else 0
            summary["errors"] = b.errors if b else 0
            summary["in_tokens"] = b.total_in_tokens if b else 0
            summary["out_tokens"] = b.total_out_tokens if b else 0
            if b is not None:
                b.close()
            emit("finish", summary)
        return summary
