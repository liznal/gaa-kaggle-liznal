"""Slow brain: periodic, stateful analysis of recent keyframes -> strategy for the actor."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import deque
from typing import Any, Callable

from ..config import CoachConfig, ControlConfig, PerceptionConfig
from ..control.micro_ctl import (
    MicroController,
    ctl_view,
    describe_palette,
    extract_code,
    trial_controller,
)
from ..control.program import Program
from ..control.supervisor import Supervisor
from ..perception.grid import draw_axis_grid
from ..perception.image import make_diff_image, motion, resize_max_side, small_gray, upscale_small
from ..perception.view import build_model_view
from ..runtime import FrameSnapshot, Tracer
from .memory import CrossGameMemory, GameMemory
from .parsing import extract_json, has_mouse_step, parse_advice, parse_program
from .prompts import COACH_SYSTEM, build_coach_user_turn, game_header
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
        self._ctl_status_note: str = ""
        self._ctl_active_flag: bool = False
        self._turn_out: queue.Queue[tuple[int, bool, Program | None]] = queue.Queue()
        self._ctl_out: queue.Queue[tuple[int, str, MicroController | None]] = queue.Queue()
        self._convo: list[dict] = []
        self._convo_episode: int = -1
        self._convo_tokens: int = 0
        self._episode = -1
        self._episode_start = 0.0
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="gaa-coach", daemon=True)
        self._stats = {
            "calls": 0, "ok": 0, "parse_ok": 0, "lat_sum": 0.0,
            "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
            "turn_acts": 0, "ctl_compiled": 0, "ctl_rejected": 0,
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
            "turn_acts": s["turn_acts"],
            "ctl_compiled": s["ctl_compiled"],
            "ctl_rejected": s["ctl_rejected"],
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
                self._ctl_status_note = ""
                self._ctl_active_flag = False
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

    def set_ctl_status(self, status: str, active: bool) -> None:
        with self._lock:
            self._ctl_status_note = status
            self._ctl_active_flag = active

    def drain_turns(self, episode: int) -> list[tuple[bool, Program | None]]:
        out: list[tuple[bool, Program | None]] = []
        while True:
            try:
                ep, enter_turns, prog = self._turn_out.get_nowait()
            except queue.Empty:
                return out
            if ep == episode:
                out.append((enter_turns, prog))

    def drain_ctl(self, episode: int) -> list[tuple[str, MicroController | None]]:
        out: list[tuple[str, MicroController | None]] = []
        while True:
            try:
                ep, action, ctl = self._ctl_out.get_nowait()
            except queue.Empty:
                return out
            if ep == episode:
                out.append((action, ctl))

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
            with self._lock:
                ctl_on = self._ctl_active_flag
            base_period = self.cfg.micro_ctl_period_s if ctl_on else self.cfg.period_s
            delay = base_period if applied else self.cfg.retry_delay_s
            next_due = time.monotonic() + delay

    def _prep_frame(self, f: FrameSnapshot) -> object:
        img = f.frame.crop(f.crop.as_tuple()) if self.pcfg.crop_enabled else f.frame
        img = upscale_small(img)
        return resize_max_side(img, self.cfg.image_max_side)

    def _ensure_convo(self, state: Any) -> None:
        """Maintain an append-only per-episode conversation for high SGLang KV/Mamba cache hit."""
        if self._convo_episode != state.episode or not self._convo:
            self._convo_episode = state.episode
            self._convo_tokens = 0
            self._convo = [
                {"role": "system", "content": COACH_SYSTEM},
                {"role": "user", "content": game_header(state)},
                {"role": "assistant", "content": "Understood. Send frames."},
            ]
            return
        max_msgs = 3 + 2 * max(2, self.cfg.convo_max_exchanges)
        if len(self._convo) >= max_msgs or self._convo_tokens >= self.cfg.convo_trim_tokens:
            # Batch-trim back to header + last 2 text-only turns so subsequent turns cache again
            trimmed: list[dict] = [
                {"role": "system", "content": COACH_SYSTEM},
                {"role": "user", "content": game_header(state)},
                {"role": "assistant", "content": "Understood. Send frames."},
            ]
            for ut, rep in state.coach_history[-2:]:
                trimmed.append({"role": "user", "content": ut})
                trimmed.append({"role": "assistant", "content": rep})
            self._convo = trimmed
            self._convo_tokens = 0

    def _analyse(self) -> bool:
        with self._lock:
            frames = list(self._frames)[-self.cfg.n_keyframes :]
            all_recent = list(self._frames)[-4:]
            before_snap = self._before_snap
            self._before_snap = None
            turn_note = self._turn_note
            self._turn_note = ""
            ctl_status = self._ctl_status_note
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

        # Palette & trial views for optional sandboxed Micro-Controller
        palette_text = ""
        trial_samples: list[tuple[float, object]] = []
        if self.cfg.micro_ctl_enabled:
            for f in all_recent:
                crop = f.crop if self.pcfg.crop_enabled else None
                trial_samples.append((f.ts, ctl_view(f.frame, crop)))
            if trial_samples:
                cur_v = trial_samples[-1][1]
                prev_v = trial_samples[-2][1] if len(trial_samples) >= 2 else None
                palette_text = describe_palette(cur_v, prev_v)

        images = list(raw_imgs)
        if self.pcfg.grid_enabled and self.pcfg.grid_mode == "axis":
            images[-1] = draw_axis_grid(images[-1])

        state = mem.snapshot()
        self._ensure_convo(state)
        tel = json.dumps(self._sup.telemetry())
        user_msg, turn_text = build_coach_user_turn(
            state, images, self.cfg.jpeg_quality, tel,
            before_frame=before_frame, diff_image=diff_img, turn_note=turn_note,
            palette_text=palette_text, ctl_status=ctl_status,
        )
        msgs = self._convo + [user_msg]
        max_tok = max(self.cfg.max_tokens, 560) if self.cfg.micro_ctl_enabled else self.cfg.max_tokens
        reply = self.vlm.chat(msgs, max_tokens=max_tok, temperature=self.cfg.temperature, tag="coach")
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
        # Keep compact text history for post-trim summaries
        hist_obj = {k: v for k, v in obj.items() if k not in ("act", "code")}
        mem.add_coach_turn(turn_text, json.dumps(hist_obj, ensure_ascii=False), self.cfg.max_history_turns)
        # Append verbatim user+assistant turn to live append-only convo for maximum prefix cache hit
        self._convo.append(user_msg)
        self._convo.append({"role": "assistant", "content": reply.text})
        self._convo_tokens = reply.prompt_tokens + reply.completion_tokens
        if adv.lesson:
            self._cross.add(adv.genre, adv.lesson)

        # Optional sandboxed Micro-Controller dispatch
        ctl_activated = False
        if self.cfg.micro_ctl_enabled:
            raw_code = obj.get("code")
            if isinstance(raw_code, str):
                cmd = raw_code.strip().lower()
                if cmd in ("", "none", "null", "false"):
                    self._ctl_out.put((mem.episode, "stop", None))
                elif cmd == "keep":
                    ctl_activated = self._ctl_active_flag
                else:
                    src = extract_code(raw_code)
                    if src is not None:
                        el = state.elapsed_s if state.elapsed_s is not None else 0.0
                        ctl, err = trial_controller(src, trial_samples, mem.episode, el)
                        if ctl is not None:
                            with self._lock:
                                self._stats["ctl_compiled"] += 1
                            self._ctl_out.put((mem.episode, "set", ctl))
                            self._trace.log("ctl_compiled", ep=mem.episode, lines=len(src.splitlines()))
                            ctl_activated = True
                        else:
                            with self._lock:
                                self._stats["ctl_rejected"] += 1
                                self._ctl_status_note = f"PREVIOUS CONTROLLER REJECTED ({err}). Fix the code or set code='none'."
                            self._trace.log("ctl_rejected", ep=mem.episode, err=err)

        # Mouse-gated Turn Mode (only when no micro-controller is active)
        if self.cfg.turn_mode_enabled and not ctl_activated:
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
