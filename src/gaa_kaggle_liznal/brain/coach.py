"""Slow brain: periodic, stateful analysis of recent keyframes -> strategy for the actor."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import deque
from typing import Callable

from ..config import CoachConfig, ControlConfig, PerceptionConfig
from ..control.program import Program
from ..control.supervisor import Supervisor
from ..perception.grid import draw_axis_grid
from ..perception.image import make_diff_image, motion, resize_max_side, small_gray, upscale_small
from ..perception.view import build_model_view
from ..runtime import FrameSnapshot, Tracer
from .memory import CrossGameMemory, GameMemory
from .parsing import extract_json, has_mouse_step, parse_advice, parse_program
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
        ccfg: ControlConfig | None = None,
    ):
        self.vlm, self.cfg, self.pcfg = vlm, cfg, pcfg
        self.ccfg = ccfg or ControlConfig()
        self._memory = memory
        self._cross = cross
        self._sup = supervisor
        self._trace = tracer
        self._lock = threading.Lock()
        self._frames: deque[FrameSnapshot] = deque(maxlen=max(2, cfg.n_keyframes * 2))
        self._before_snap: tuple[float, FrameSnapshot] | None = None
        self._turn_note: str = ""
        self._turn_out: queue.Queue[tuple[int, bool, Program | None]] = queue.Queue()
        self._episode = -1
        self._episode_start = 0.0
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="gaa-coach", daemon=True)
        self._stats = {
            "calls": 0, "ok": 0, "parse_ok": 0, "lat_sum": 0.0,
            "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
            "turn_acts": 0, "last_err": None, "last_strategy": "",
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
            "turn_acts": s["turn_acts"],
            "last_err": s["last_err"],
            "last_strategy": s["last_strategy"],
        }

    def submit(self, snap: FrameSnapshot) -> None:
        with self._lock:
            if snap.episode != self._episode:
                self._episode, self._episode_start = snap.episode, snap.ts
                self._frames.clear()
                self._before_snap = None
                self._turn_note = ""
                self._wake.set()
            if not self._frames or snap.ts - self._frames[-1].ts >= self.cfg.keyframe_every_s:
                self._frames.append(snap)

    def record_big_change(self, elapsed_s: float, prev_snap: FrameSnapshot) -> None:
        with self._lock:
            if prev_snap.episode == self._episode:
                self._before_snap = (elapsed_s, prev_snap)

    def set_turn_note(self, note: str) -> None:
        with self._lock:
            self._turn_note = note

    def drain_turns(self, episode: int) -> list[tuple[bool, Program | None]]:
        out: list[tuple[bool, Program | None]] = []
        while True:
            try:
                ep, enter_turns, prog = self._turn_out.get_nowait()
            except queue.Empty:
                return out
            if ep == episode:
                out.append((enter_turns, prog))

    def poke(self) -> None:
        """Request an early analysis (e.g. supervisor saw a stall, scene jump, or turn settled)."""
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
            applied = False
            try:
                applied = self._analyse()
            except Exception:  # noqa: BLE001
                log.exception("coach analysis failed")
            delay = self.cfg.period_s if applied else self.cfg.retry_delay_s
            next_due = time.monotonic() + delay

    def _prep_frame(self, f: FrameSnapshot) -> object:
        img = f.frame.crop(f.crop.as_tuple()) if self.pcfg.crop_enabled else f.frame
        img = upscale_small(img)
        return resize_max_side(img, self.cfg.image_max_side)

    def _analyse(self) -> bool:
        with self._lock:
            frames = list(self._frames)[-self.cfg.n_keyframes :]
            before_snap = self._before_snap
            self._before_snap = None
            turn_note = self._turn_note
            self._turn_note = ""
        mem = self._memory()
        if not frames or mem is None or mem.episode != frames[-1].episode:
            return True  # no frames yet; normal cadence
        start_gray = small_gray(frames[-1].frame)
        raw_imgs = [self._prep_frame(f) for f in frames]
        diff_img = (
            make_diff_image(raw_imgs[-2], raw_imgs[-1])
            if (self.cfg.diff_image_enabled and len(raw_imgs) >= 2)
            else None
        )
        before_frame = None
        if before_snap is not None and before_snap[1].episode == mem.episode:
            before_frame = (before_snap[0], self._prep_frame(before_snap[1]))

        images = list(raw_imgs)
        if self.pcfg.grid_enabled and self.pcfg.grid_mode == "axis":
            images[-1] = draw_axis_grid(images[-1])

        state = mem.snapshot()
        tel = json.dumps(self._sup.telemetry())
        msgs, turn_text = build_coach_messages(
            state, images, self.cfg.jpeg_quality, tel,
            before_frame=before_frame, diff_image=diff_img, turn_note=turn_note,
        )
        reply = self.vlm.chat(msgs, max_tokens=self.cfg.max_tokens, temperature=self.cfg.temperature, tag="coach")
        self._trace.log(
            "coach_reply", ep=mem.episode, ok=reply.ok, lat=round(reply.latency_s, 3),
            pt=reply.prompt_tokens, ct=reply.completion_tokens, cached=reply.cached_tokens,
            has_diff=diff_img is not None, has_before=before_frame is not None,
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
            return False
        # Discard stale advice if a major scene transition (e.g. title menu -> gameplay) happened mid-call
        if newest is not None and newest.episode == mem.episode:
            scene_delta = motion(start_gray, small_gray(newest.frame))
            if scene_delta > 15.0:
                self._trace.log("coach_dropped_stale", ep=mem.episode, delta=round(scene_delta, 1))
                return False  # fast retry on the new scene
        obj = extract_json(reply.text)
        if obj is None:
            return False
        adv = parse_advice(obj)
        with self._lock:
            self._stats["parse_ok"] += 1
            self._stats["last_strategy"] = adv.strategy[:160]
        mem.set_advice(adv)
        # Keep compact history without bulky 'act' payloads
        hist_obj = {k: v for k, v in obj.items() if k != "act"}
        mem.add_coach_turn(turn_text, json.dumps(hist_obj, ensure_ascii=False), self.cfg.max_history_turns)
        if adv.lesson:
            self._cross.add(adv.genre, adv.lesson)

        # Mouse-gated Turn Mode: only enter turns when coach explicitly requests turns AND supplies a mouse op
        if self.cfg.turn_mode_enabled:
            if adv.mode == "turns" and obj.get("act"):
                last_f = frames[-1]
                grid = self.pcfg.grid_long_side_cells if self.pcfg.grid_enabled else None
                mv = build_model_view(
                    last_f.frame, last_f.crop, self.cfg.image_max_side, grid,
                    last_f.viewport_scale, grid_mode=self.pcfg.grid_mode,
                )
                steps = parse_program({"act": obj.get("act")}, mv)
                if steps and has_mouse_step(steps):
                    prog = Program(
                        steps,
                        source="coach_turn",
                        frame_ts=last_f.ts,
                        episode=mem.episode,
                        urgent=True,
                        note=adv.strategy[:80],
                    ).finalized(self.ccfg.max_program_steps, self.ccfg.max_program_s)
                    with self._lock:
                        self._stats["turn_acts"] += 1
                    self._turn_out.put((mem.episode, True, prog))
                    return True
            self._turn_out.put((mem.episode, False, None))
        return True
