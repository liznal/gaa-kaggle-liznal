"""Runtime telemetry + simple supervisory rules.

Discussions converge on control-loop stability (latency spikes, actor/coach
fights, stalls, false restarts) being the bottleneck past ~0.37, so all such
signals are collected here. Extend the rules, not per-game hacks.
"""

from __future__ import annotations

import threading

import numpy as np

from ..config import ControlConfig
from ..perception.image import motion
from .program import Program


class Supervisor:
    def __init__(self, cfg: ControlConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self.reset(0.0)

    def reset(self, now: float) -> None:
        with self._lock:
            self.episode_start = now
            self.last_actor_program = now
            self.last_motion = now
            self._prev_gray: np.ndarray | None = None
            self.actor_latency_ema: float | None = None
            self.actor_errors = 0
            self.actor_replies = 0
            self.nudges = 0

    # -- signals -----------------------------------------------------------
    def on_frame(self, gray: np.ndarray, now: float) -> None:
        m = motion(self._prev_gray, gray)
        self._prev_gray = gray
        if m > self.cfg.stall_motion_eps:
            self.last_motion = now

    def on_actor_reply(self, latency_s: float, ok: bool) -> None:
        with self._lock:
            self.actor_replies += 1
            if not ok:
                self.actor_errors += 1
                return
            a = 0.3
            ema = self.actor_latency_ema
            self.actor_latency_ema = latency_s if ema is None else (1 - a) * ema + a * latency_s

    def on_program_started(self, prog: Program, now: float) -> None:
        if prog.source == "actor":
            self.last_actor_program = now

    def mark_nudged(self, now: float) -> None:
        self.nudges += 1
        self.last_motion = now

    # -- rules ---------------------------------------------------------------
    def need_fallback(self, now: float) -> bool:
        return now - self.last_actor_program > self.cfg.fallback_after_s

    def stalled(self, now: float) -> bool:
        return now - self.last_motion > self.cfg.stall_s

    def telemetry(self) -> dict:
        with self._lock:
            return {
                "actor_latency_ema": self.actor_latency_ema,
                "actor_replies": self.actor_replies,
                "actor_errors": self.actor_errors,
                "nudges": self.nudges,
            }
