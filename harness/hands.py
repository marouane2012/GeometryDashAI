"""Touch input injection for the harness.

Geometry Dash on Android reacts to a single touch: press = hold, release =
fall. Android 11+ supports stateful `input motionevent`, which gives us true
press/release with ~30-80 ms latency and no device calibration.

If that is unavailable we fall back to `input touchscreen swipe x y x y <ms>`,
which synthesizes a press of a given duration (one-shot, no continuity).
"""

from __future__ import annotations

import threading
import time

import adb


class TouchController:
    def __init__(self, serial: str | None = None, x: int = 1200, y: int = 540,
                 backend: str = "auto"):
        self.serial = serial or None
        self.x = int(x)
        self.y = int(y)
        self.backend = backend or "auto"
        self.down = False
        self.last_latency = 0.0
        self.commands = 0
        self._lock = threading.Lock()
        if self.backend == "auto":
            self.backend = self._detect_backend()

    def _detect_backend(self) -> str:
        """No-touch probe: ask `input` for its help and look for motionevent."""
        try:
            r = adb.run_adb(["shell", "input", "motionevent", "HELP"],
                            serial=self.serial, timeout=5)
            out = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", "replace")
            if "motionevent" in out.lower() and "unknown command" not in out.lower():
                return "motionevent"
        except Exception:
            pass
        return "swipe"

    def _run(self, args: list[str]) -> None:
        t0 = time.time()
        adb.run_adb(args, serial=self.serial, timeout=5)
        self.last_latency = (time.time() - t0) * 1000
        self.commands += 1

    def hold(self) -> None:
        """Press and keep pressed (idempotent while already down)."""
        with self._lock:
            if self.down:
                return
            if self.backend == "motionevent":
                self._run(["shell", "input", "motionevent", "DOWN",
                           str(self.x), str(self.y)])
            elif self.backend == "swipe":
                self._run(["shell", "input", "touchscreen", "swipe",
                           str(self.x), str(self.y), str(self.x), str(self.y),
                           "120"])
            self.down = True

    def release(self) -> None:
        with self._lock:
            if not self.down:
                return
            if self.backend == "motionevent":
                self._run(["shell", "input", "motionevent", "UP",
                           str(self.x), str(self.y)])
            self.down = False

    def tap(self, ms: int = 60) -> None:
        self.hold()
        time.sleep(ms / 1000)
        self.release()

    def safety_release(self) -> None:
        try:
            self.release()
        except Exception:
            pass


class NullTouch:
    """Used in --dry mode: never talks to the device."""

    backend = "disabled"
    down = False
    last_latency = 0.0
    commands = 0

    def hold(self) -> None:
        pass

    def release(self) -> None:
        pass

    def safety_release(self) -> None:
        pass
