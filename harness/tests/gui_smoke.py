#!/usr/bin/env python3
"""Live GUI smoke test (dev tool).

Launches the real GUI pointed at the in-process mock provider and performs a
DRY run (capture only, never injects touch) against the connected device.
Closes itself after ~14 s.  Usage:  python3 tests/gui_smoke.py [serial]
"""

import json
import os
import sys
import tempfile
import tkinter as tk

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.dirname(HERE)
sys.path.insert(0, HARNESS)
sys.path.insert(0, HERE)

import mock_provider  # noqa: E402
import settings  # noqa: E402
from gui import App  # noqa: E402


def main() -> None:
    srv, base = mock_provider.start(0)
    tmp = tempfile.mkdtemp(prefix="gdgui_")
    cfg = dict(settings.DEFAULTS)
    cfg.update({
        "provider": "openai", "base_url": base + "/v1", "model": "mock-plan",
        "api_key": "testkey", "dry_run": True, "max_ticks": 9, "tick_delay": 0.5,
        "outdir": os.path.join(tmp, "runs"), "frame_width": 640,
        "serial": sys.argv[1] if len(sys.argv) > 1 else "",
    })
    cfg_path = os.path.join(tmp, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f)

    root = tk.Tk()
    app = App(root, cfg_path)
    root.after(400, app._on_test)     # exercise "Test connection"
    root.after(1800, app._on_start)   # then a dry run
    root.after(14000, app._on_close)
    root.mainloop()
    srv.shutdown()
    print("SMOKE_DONE outdir:", os.path.join(tmp, "runs"))
    print("SMOKE_DONE status:", app.status_var.get())
    print("SMOKE_DONE ticks:", app.tick_count_var.get(),
          "tokens:", app.tokens_var.get(), "action:", app.action_var.get())


if __name__ == "__main__":
    main()
