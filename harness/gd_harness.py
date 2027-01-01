#!/usr/bin/env python3
"""GD harness CLI: any model (local or cloud) piloting Geometry Dash via adb.

Loop:  screencap -> downscale -> VLM decides hold/release -> adb touch -> CSV.

Settings come from harness/config.json (shared with the GUI) and can be
overridden per run with the flags below.

Usage:
  python3 gd_harness.py                          # use config.json as-is
  python3 gd_harness.py --dry --max-ticks 10     # perceive+log, no touch
  python3 gd_harness.py --provider openai --base-url https://openrouter.ai/api/v1 \
      --model qwen/qwen3-vl-30b-a3b-instruct --save-frames
  python3 gd_harness.py --provider anthropic --model claude-sonnet-4-5
  python3 gd_harness.py --provider gemini --model gemini-2.5-flash

API keys: --api-key, or env var GD_HARNESS_API_KEY, or the provider's usual
env var (OPENAI_API_KEY, OPENROUTER_API_KEY, ANTHROPIC_API_KEY,
GEMINI_API_KEY, ...).

The harness never navigates menus and never leaves Geometry Dash: start the
level yourself (practice mode recommended), then run this. On exit it always
releases the touch.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import settings
from engine import HarnessEngine, make_run_config
from providers import PROVIDERS


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None,
                    help="config.json path (default: harness/config.json)")
    # --- model / provider (default None = take from config.json) ---
    ap.add_argument("--provider", choices=list(PROVIDERS), default=None)
    ap.add_argument("--base-url", "--url", dest="base_url", default=None,
                    help="API base URL (alias --url kept for old scripts)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--thinking", choices=["on", "off"], default=None,
                    help="'off' sends chat_template_kwargs.enable_thinking=false"
                         " (local Qwen) / thinkingBudget=0 (Gemini)")
    # --- device / loop ---
    ap.add_argument("--serial", default=None)
    ap.add_argument("--touch-backend", choices=["auto", "motionevent", "swipe"],
                    default=None)
    ap.add_argument("--tick", type=float, default=None, dest="tick_delay",
                    help="min seconds between decisions (0 = as fast as model)")
    ap.add_argument("--max-ticks", type=int, default=None)
    ap.add_argument("--width", type=int, default=None, dest="frame_width",
                    help="frame width fed to the model")
    ap.add_argument("--quality", type=int, default=None, dest="jpeg_quality")
    ap.add_argument("--tap-x", type=int, default=None)
    ap.add_argument("--tap-y", type=int, default=None)
    ap.add_argument("--dry", action="store_true", default=None,
                    help="perceive and log, but do not inject touch")
    ap.add_argument("--ocr", action="store_true", default=None,
                    help="also OCR the progress bar for the log (slower)")
    ap.add_argument("--save-frames", action="store_true", default=None,
                    help="keep every decision frame as JPEG (video material)")
    ap.add_argument("--no-stop-on-complete", action="store_true", default=None)
    ap.add_argument("--outdir", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = settings.load_config(args.config)

    overrides = {
        "provider": args.provider, "base_url": args.base_url,
        "model": args.model, "api_key": args.api_key, "timeout": args.timeout,
        "max_tokens": args.max_tokens, "temperature": args.temperature,
        "serial": args.serial, "touch_backend": args.touch_backend,
        "tick_delay": args.tick_delay, "max_ticks": args.max_ticks,
        "frame_width": args.frame_width, "jpeg_quality": args.jpeg_quality,
        "tap_x": args.tap_x, "tap_y": args.tap_y, "outdir": args.outdir,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    if args.thinking is not None:
        cfg["disable_thinking"] = args.thinking == "off"
    for flag in ("dry", "ocr", "save_frames"):
        if getattr(args, flag):
            cfg["dry_run" if flag == "dry" else flag] = True
    if args.no_stop_on_complete:
        cfg["stop_on_complete"] = False

    # CLI overrides live only in memory; config.json is left untouched.
    rcfg = make_run_config(cfg)

    def on_event(kind: str, data) -> None:
        if kind == "log":
            print(f"[harness] {data}", flush=True)
        elif kind == "tick":
            r = data["row"]
            plan = " (planned)" if r["planned"] else ""
            print(f"[{r['tick']:04d}] {r['action']:>7} state={r['state']:<8} "
                  f"mode={r['mode']:<7} pct={r['pct']!s:<4} att={r['attempts']} "
                  f"{r['latency_ms']:.0f}ms  {r['why']}{plan}", flush=True)
        elif kind == "finish":
            s = data
            print(f"[harness] {s['reason']} — ticks={s['ticks']} "
                  f"calls={s['calls']} retries={s['retries']} "
                  f"api_errors={s['errors']} tokens in/out="
                  f"{s['in_tokens']}/{s['out_tokens']} "
                  f"elapsed={s['elapsed_s']}s", flush=True)
            if s.get("error"):
                print(f"[harness] error: {s['error']}", flush=True)
            print(f"[harness] log: {s['csv']}", flush=True)
            if s.get("frames_dir"):
                print(f"[harness] frames: {s['frames_dir']}", flush=True)

    print(f"[harness] provider={rcfg.provider} model={rcfg.model} "
          f"base={rcfg.base_url}", flush=True)
    print("[harness] start the level in Geometry Dash now; Ctrl-C to stop.",
          flush=True)
    engine = HarnessEngine(rcfg, on_event)
    try:
        engine.run()
    except KeyboardInterrupt:
        engine.request_stop()
        print("\n[harness] interrupted.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
