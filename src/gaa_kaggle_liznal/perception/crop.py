"""Game-area detection.

Many browser games render a fixed-size canvas centred on a flat-coloured page.
Cropping to the canvas gives the VLM more useful pixels per token and makes
grid cells map onto the actual play-field.

Within one game the crop only ever *grows* (union of detections), so loading
screens / small menus never lock in a too-small box, and the worst case is the
full frame.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..config import PerceptionConfig


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    def union(self, o: "Box") -> "Box":
        return Box(min(self.x0, o.x0), min(self.y0, o.y0), max(self.x1, o.x1), max(self.y1, o.y1))

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x1, self.y1

    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2


def full_box(w: int, h: int) -> Box:
    return Box(0, 0, w, h)


def detect_game_box(
    arr: np.ndarray,
    *,
    bg_tol: int = 18,
    border_uniform_frac: float = 0.85,
    min_area_frac: float = 0.12,
    pad: int = 4,
) -> Box | None:
    """Return the content box, the full frame (no flat border), or None (no signal)."""
    h, w = arr.shape[:2]
    full = full_box(w, h)
    step = max(1, max(h, w) // 320)
    small = arr[::step, ::step, :3].astype(np.int16)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    if (np.abs(border - bg).max(axis=1) <= bg_tol).mean() < border_uniform_frac:
        return full  # border is not a flat page colour -> game fills the frame
    mask = np.abs(small - bg).max(axis=2) > bg_tol
    rows = np.flatnonzero(mask.mean(axis=1) > 0.01)
    cols = np.flatnonzero(mask.mean(axis=0) > 0.01)
    if rows.size == 0 or cols.size == 0:
        return None  # blank / loading screen
    box = Box(
        max(0, int(cols[0]) * step - pad),
        max(0, int(rows[0]) * step - pad),
        min(w, (int(cols[-1]) + 1) * step + pad),
        min(h, (int(rows[-1]) + 1) * step + pad),
    )
    if box.area < min_area_frac * full.area:
        return None  # too small to trust yet (logo, menu); keep looking
    return box


class CropTracker:
    """Per-game crop state; thread-safe; grows monotonically."""

    def __init__(self, cfg: PerceptionConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with getattr(self, "_lock", threading.Lock()):
            self._box: Box | None = None
            self._frame_size: tuple[int, int] | None = None
            self._last_detect = -1e9

    def update(self, arr: np.ndarray, now: float) -> Box:
        h, w = arr.shape[:2]
        with self._lock:
            if self._frame_size != (w, h):  # resolution change -> restart
                self._box, self._frame_size, self._last_detect = None, (w, h), -1e9
            if not self.cfg.crop_enabled:
                return full_box(w, h)
            if now - self._last_detect >= self.cfg.crop_detect_every_s:
                self._last_detect = now
                det = detect_game_box(
                    arr,
                    bg_tol=self.cfg.crop_bg_tol,
                    border_uniform_frac=self.cfg.crop_border_uniform_frac,
                    min_area_frac=self.cfg.crop_min_area_frac,
                    pad=self.cfg.crop_pad_px,
                )
                if det is not None:
                    self._box = det if self._box is None else self._box.union(det)
            return self._box or full_box(w, h)

    def update_pil(self, frame: "Image.Image", now: float) -> Box:
        """Fast path from PIL.Image: skips numpy copy when detection is not due."""
        w, h = frame.size
        with self._lock:
            if self._frame_size != (w, h):
                self._box, self._frame_size, self._last_detect = None, (w, h), -1e9
            if not self.cfg.crop_enabled:
                return full_box(w, h)
            if now - self._last_detect >= self.cfg.crop_detect_every_s:
                self._last_detect = now
                step = max(1, max(h, w) // 320)
                if step > 1:
                    sw, sh = max(1, w // step), max(1, h // step)
                    small_arr = np.asarray(frame.resize((sw, sh), Image.NEAREST))
                    det_s = detect_game_box(
                        small_arr,
                        bg_tol=self.cfg.crop_bg_tol,
                        border_uniform_frac=self.cfg.crop_border_uniform_frac,
                        min_area_frac=self.cfg.crop_min_area_frac,
                        pad=max(1, self.cfg.crop_pad_px // step),
                    )
                    if det_s is not None:
                        if det_s == full_box(sw, sh):
                            det = full_box(w, h)
                        else:
                            det = Box(
                                max(0, int(round(det_s.x0 * w / sw))),
                                max(0, int(round(det_s.y0 * h / sh))),
                                min(w, int(round(det_s.x1 * w / sw))),
                                min(h, int(round(det_s.y1 * h / sh))),
                            )
                        self._box = det if self._box is None else self._box.union(det)
                else:
                    det = detect_game_box(
                        np.asarray(frame),
                        bg_tol=self.cfg.crop_bg_tol,
                        border_uniform_frac=self.cfg.crop_border_uniform_frac,
                        min_area_frac=self.cfg.crop_min_area_frac,
                        pad=self.cfg.crop_pad_px,
                    )
                    if det is not None:
                        self._box = det if self._box is None else self._box.union(det)
            return self._box or full_box(w, h)

    @property
    def box(self) -> Box | None:
        with self._lock:
            return self._box
