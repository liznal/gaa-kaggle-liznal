"""Threading helpers, frame snapshots and JSONL tracing."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from PIL import Image

from .perception.crop import Box

T = TypeVar("T")


@dataclass(frozen=True)
class FrameSnapshot:
    episode: int
    ts: float  # time.monotonic() when received
    frame: Image.Image
    crop: Box
    viewport_scale: tuple[float, float]


class LatestSlot(Generic[T]):
    """Single-slot mailbox: `put` overwrites, `get` waits for an item newer than the last read."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._item: T | None = None
        self._version = 0
        self._read = 0

    def put(self, item: T) -> None:
        with self._cond:
            self._item = item
            self._version += 1
            self._cond.notify_all()

    def get(self, timeout: float | None = None) -> T | None:
        with self._cond:
            if not self._cond.wait_for(lambda: self._version != self._read, timeout=timeout):
                return None
            self._read = self._version
            return self._item

    def peek(self) -> T | None:
        with self._cond:
            return self._item


class Tracer:
    """Append-only JSONL event log for offline replay/debugging. No-op without a path."""

    def __init__(self, path: str | None):
        self._f = open(path, "a", encoding="utf-8") if path else None
        self._lock = threading.Lock()
        self._t0 = time.monotonic()

    def log(self, event: str, **kw: Any) -> None:
        if self._f is None:
            return
        rec = {"t": round(time.monotonic() - self._t0, 3), "ev": event, **kw}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()

    def close(self) -> None:
        if self._f:
            self._f.close()
            self._f = None
