"""Slow brain: periodic, stateful analysis of recent keyframes -> strategy for the actor."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from typing import Callable

from ..config import CoachConfig, PerceptionConfig
from ..control.supervisor import Supervisor
from ..perception.image import resize_max_side
from ..runtime import FrameSnapshot, Tracer
from .memory import CrossGameMemory, GameMemory
from .parsing import extract_json, parse_advice
from .prompts import build_coach_messages
from .vlm import VLMClient

log = logging.getLogger("gaa.coach")


class ThinkingCoach:
    def __init__(
        self,
        vlm: VLMClient,
        cfg: CoachConfig,
        pcfg: PerceptionConfig,
        memory: Callable[[], GameMemory | None],
        cross: CrossGameMemory,
        supervisor: Supervisor,
        tracer: Tracer,
    ):
        self.vlm, self.cfg, self.pcfg = vlm, cfg, pcfg
        self._memory = memory
        self._cross = cross
        self._sup = supervisor
        self._trace = tracer
        self._lock = threading.Lock()
        self._frames: deque[FrameSnapshot] = deque(maxlen=max(2, cfg.n_keyframes * 2))
        self._episode = -1
        self._episode_start = 0.0
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="gaa-coach", daemon=True)
        self._stats = {
            "calls": 0, "ok": 0, "parse_ok": 0, "lat_sum": 0.0,
            "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
            "last_err": None, "last_strategy": "",
        }

    def start(self) -> None:
        if self.cfg.enabled:
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def telemetry(self) -> dict:
        with self._lock:
            s = dict(self._stats)
        n = max(1, s["calls"])
        pt = max(1, s["prompt_tokens"])
        return {
            "calls": s["calls"],
            "ok": s["ok"],
            "parse_ok": s["parse_ok"],
            "avg_lat_s": round(s["lat_sum"] / n, 3),
            "avg_prompt_tok": round(s["prompt_tokens"] / n, 1),
            "avg_comp_tok": round(s["completion_tokens"] / n, 1),
            "cache_hit_ratio": round(s["cached_tokens"] / pt, 3),
            "last_err": s["last_err"],
            "last_strategy": s["last_strategy"],
        }

    def submit(self, snap: FrameSnapshot) -> None:
        with self._lock:
            if snap.episode != self._episode:
                self._episode, self._episode_start = snap.episode, snap.ts
                self._frames.clear()
                self._wake.set()
            if not self._frames or snap.ts - self._frames[-1].ts >= self.cfg.keyframe_every_s:
                self._frames.append(snap)

    def poke(self) -> None:
        """Request an early analysis (e.g. supervisor saw a stall)."""
        self._wake.set()

    # ------------------------------------------------------------------
    def _loop(self) -> None:
        next_due = time.monotonic() + self.cfg.first_delay_s
        while not self._stop.is_set():
            self._wake.wait(timeout=max(0.0, next_due - time.monotonic()))
            if self._stop.is_set():
                return
            if self._wake.is_set():
                self._wake.clear()
                with self._lock:
                    start = self._episode_start
                now = time.monotonic()
                if now - start < self.cfg.first_delay_s:  # new episode -> short first delay
                    next_due = start + self.cfg.first_delay_s
                    continue
                next_due = now  # explicit poke -> analyse immediately
            if time.monotonic() < next_due:
                continue
            try:
                self._analyse()
            except Exception:  # noqa: BLE001
                log.exception("coach analysis failed")
            next_due = time.monotonic() + self.cfg.period_s

    def _analyse(self) -> None:
        with self._lock:
            frames = list(self._frames)[-self.cfg.n_keyframes :]
        mem = self._memory()
        if not frames or mem is None or mem.episode != frames[-1].episode:
            return
        start_gray = None
        if frames:
            from ..perception.image import motion, small_gray
            start_gray = small_gray(frames[-1].frame)
        images = []
        for i, f in enumerate(frames):
            img = f.frame.crop(f.crop.as_tuple()) if self.pcfg.crop_enabled else f.frame
            img = resize_max_side(img, self.cfg.image_max_side)
            if self.pcfg.grid_enabled and self.pcfg.grid_mode == "axis" and i == len(frames) - 1:
                from ..perception.grid import draw_axis_grid
                img = draw_axis_grid(img)
            images.append(img)
        state = mem.snapshot()
        tel = json.dumps(self._sup.telemetry())
        msgs, turn_text = build_coach_messages(state, images, self.cfg.jpeg_quality, tel)
        reply = self.vlm.chat(msgs, max_tokens=self.cfg.max_tokens, temperature=self.cfg.temperature, tag="coach")
        self._trace.log(
            "coach_reply", ep=mem.episode, ok=reply.ok, lat=round(reply.latency_s, 3),
            pt=reply.prompt_tokens, ct=reply.completion_tokens, cached=reply.cached_tokens,
            text=reply.text[:600], err=reply.error,
        )
        with self._lock:
            self._stats["calls"] += 1
            self._stats["lat_sum"] += reply.latency_s
            self._stats["prompt_tokens"] += reply.prompt_tokens
            self._stats["completion_tokens"] += reply.completion_tokens
            self._stats["cached_tokens"] += reply.cached_tokens
            if reply.ok:
                self._stats["ok"] += 1
            else:
                self._stats["last_err"] = reply.error
            newest = self._frames[-1] if self._frames else None
        if not reply.ok or mem is not self._memory():
            return
        # Discard stale advice if a major scene transition (e.g. title menu -> gameplay) happened mid-call
        if start_gray is not None and newest is not None and newest.episode == mem.episode:
            scene_delta = motion(start_gray, small_gray(newest.frame))
            if scene_delta > 15.0:
                self._trace.log("coach_dropped_stale", ep=mem.episode, delta=round(scene_delta, 1))
                return
        obj = extract_json(reply.text)
        if obj is None:
            return
        adv = parse_advice(obj)
        with self._lock:
            self._stats["parse_ok"] += 1
            self._stats["last_strategy"] = adv.strategy[:160]
        mem.set_advice(adv)
        mem.add_coach_turn(turn_text, json.dumps(obj, ensure_ascii=False), self.cfg.max_history_turns)
        if adv.lesson:
            self._cross.add(adv.genre, adv.lesson)
