"""Screen capture + cheap UI-state heuristics.

Capture is plain `adb exec-out screencap` (the device returns frames already
in landscape, ~2400x1080). The harness downscales to a small JPEG because the
LLM prefill cost dominates latency and GD does not need 2400px to play.

The heuristics here are deliberately NOT gameplay AI: they only watch global
screen statistics (a death flash is a whole-screen luminance spike) so the
harness can count attempts and stop at 100% without spending model tokens.
"""

from __future__ import annotations

import io
import time
from collections import namedtuple

from PIL import Image, ImageStat

import adb

# Region of the 2400x1080 landscape frame that holds the top progress bar.
PROGRESS_BOX = (900, 0, 1500, 90)

Frame = namedtuple("Frame", "jpeg full small seconds")


def screencap(serial: str | None = None, timeout: float = 5.0) -> Image.Image:
    """Grab one frame from the device as an RGB PIL image (landscape)."""
    r = adb.run_adb(["exec-out", "screencap", "-p"], serial=serial or None,
                    timeout=timeout)
    out = r.stdout or b""
    if not out:
        err = (r.stderr or b"").decode("utf-8", "replace").strip()
        raise RuntimeError(f"screencap returned empty output{': ' + err if err else ''}")
    return Image.open(io.BytesIO(out)).convert("RGB")


class FrameSource:
    """Captures frames, downscales them, and encodes JPEGs for the model."""

    def __init__(self, serial: str | None = None, width: int = 640,
                 quality: int = 82, crop: tuple | None = None):
        self.serial = serial or None
        self.width = int(width)
        self.quality = int(quality)
        self.crop = crop  # optional (l, t, r, b) in frame pixels
        self.last_lum: float | None = None
        self.flash = False

    def grab(self) -> Frame:
        """Returns Frame(jpeg_bytes, full_res_image, small_image, seconds)."""
        t0 = time.time()
        img = screencap(self.serial)
        if self.crop:
            l, t, r, b = self.crop
            img = img.crop((l, t, r, b))
        small = img.resize((self.width, max(1, round(img.height * self.width / img.width))),
                           Image.LANCZOS)
        buf = io.BytesIO()
        small.save(buf, format="JPEG", quality=self.quality)
        lum = float(ImageStat.Stat(small.convert("L")).mean[0])
        # Death flash: whole-screen brightness jumps hard between ticks.
        self.flash = self.last_lum is not None and (lum - self.last_lum) > 60
        self.last_lum = lum
        return Frame(buf.getvalue(), img, small, time.time() - t0)


class AttemptTracker:
    """Counts attempts from screen-state transitions + death flashes."""

    def __init__(self):
        self.attempts = 0
        self._was_playing = False
        self.last_state = "unknown"

    def update(self, model_state: str | None, flash: bool) -> int:
        """Feed the model's self-reported state + luminance flash signal."""
        state = model_state or ("dead" if flash else None)
        if state:
            self.last_state = state
        if state == "dead" or (flash and self._was_playing):
            self._was_playing = False
            if self.attempts > 0 or state == "dead":
                pass  # attempt already counted on next playing frame
        if state == "playing" and not self._was_playing:
            if self._was_playing is False and self.last_state in ("dead",):
                self.attempts += 1
            self._was_playing = True
        elif state in ("dead", "complete", "menu"):
            self._was_playing = False
        return self.attempts


def read_progress(img: Image.Image) -> int | None:
    """Best-effort OCR of the top-center progress percentage.

    Purely for the HUD/log; never used for decisions. Returns None if
    tesseract is unavailable or the digits cannot be read.
    """
    try:
        import pytesseract
        from PIL import ImageOps
        crop = img.crop(PROGRESS_BOX)
        crop = ImageOps.autocontrast(crop.convert("L"))
        txt = pytesseract.image_to_string(
            crop, config="--psm 7 -c tessedit_char_whitelist=0123456789%")
        digits = "".join(c for c in txt if c.isdigit())
        if digits:
            return max(0, min(100, int(digits)))
    except Exception:
        pass
    return None
