"""Dual-brain agent: non-blocking step() orchestrating actor, coach, commit window and fallbacks."""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any

import numpy as np

from . import protocol
from .brain.actor import FastActor
from .brain.coach import ThinkingCoach
from .brain.memory import CrossGameMemory, GameMemory
from .brain.parsing import parse_program
from .brain.vlm import MockVLM, OpenAICompatClient, VLMClient
from .config import AgentConfig
from .control.commit import CommitWindow
from .control.emitter import ActionEmitter
from .control.fallback import FallbackPolicy
from .control.micro_ctl import MicroController, ctl_view
from .control.program import Program
from .control.supervisor import Supervisor
from .perception.crop import CropTracker, full_box
from .perception.image import motion, small_gray, to_pil
from .perception.view import ModelView
from .runtime import FrameSnapshot, Tracer

log = logging.getLogger("gaa.agent")


class Agent:
    """One instance plays all games sequentially. `step()` must stay fast (< ~20ms)."""

    def __init__(self, config: AgentConfig | None = None, vlm: VLMClient | None = None):
        self.cfg = cfg = config or AgentConfig.from_env()
        self.vlm = vlm or (MockVLM(seed=cfg.seed) if cfg.mock_vlm else OpenAICompatClient(cfg.vlm))
        self.tracer = Tracer(cfg.trace_path)
        self.crop = CropTracker(cfg.perception)
        self.supervisor = Supervisor(cfg.control)
        self.commit = CommitWindow(cfg.control.commit_window_s, cfg.control.min_commit_s, cfg.actor.max_staleness_s)
        self.emitter = ActionEmitter(cfg.control.use_sequence)
        self.fallback = FallbackPolicy(cfg.seed)
        self.cross = CrossGameMemory()
        self.memory: GameMemory | None = None
        self.episode = 0
        self._restarts = 0
        self._prev_view: protocol.ObsView | None = None
        self._need_startup = False
        self._scale = (1.0, 1.0)
        self._cur_gray: np.ndarray | None = None
        self._prev_snap: FrameSnapshot | None = None
        self._last_big_change_ts: float = 0.0
        self._prog_start_gray: np.ndarray | None = None
        self._last_prog_sig: str = ""
        self._last_good_prog: Program | None = None
        self._current_prog: Program | None = None
        self._repeat_used: int = 0
        self._noop_repeat_count: int = 0
        # Sandboxed high-speed Micro-Controller state
        self._ctl: MicroController | None = None
        self._ctl_prev_view: np.ndarray | None = None
        self._ctl_ticks: int = 0
        # Turn Mode state (active only when Coach explicitly sends a mouse-gated turn move)
        self._turn_hold: bool = False
        self._turn_awaiting_settle: bool = False
        self._turn_poked: bool = False
        self._turn_started_ts: float = 0.0
        self._turn_settle_after: float = 0.0
        self._turn_settle_deadline: float = 0.0
        self._turn_moves: int = 0
        self._turn_idle_motion_max: float = 0.0
        self._turn_live_hits: int = 0
        self.step_latency_ms: deque[float] = deque(maxlen=2000)

        get_mem = lambda: self.memory  # noqa: E731
        self.actor = FastActor(self.vlm, cfg.actor, cfg.perception, cfg.control, get_mem, self.supervisor, self.tracer)
        self.coach = ThinkingCoach(
            self.vlm, cfg.coach, cfg.perception, get_mem, self.cross, self.supervisor, self.tracer, cfg.control
        )
        self.actor.start()
        self.coach.start()

    # ------------------------------------------------------------------ API
    def step(self, obs: Any, tools: Any = None) -> Any:
        t0 = time.perf_counter()
        now = time.monotonic()
        available = protocol.tool_names(tools)
        try:
            action = self._step(obs, now, available)
        except Exception:  # noqa: BLE001 - a crash must never stall the game
            log.exception("step failed")
            action = protocol.noop_action(available)
        self.step_latency_ms.append((time.perf_counter() - t0) * 1000)
        return action

    def close(self) -> None:
        self.actor.stop()
        self.coach.stop()
        self.tracer.close()

    # ------------------------------------------------------------- internals
    def _reset_turn_mode(self) -> None:
        self._turn_hold = False
        self._turn_awaiting_settle = False
        self._turn_poked = False
        self._turn_started_ts = 0.0
        self._turn_settle_after = 0.0
        self._turn_settle_deadline = 0.0
        self._turn_idle_motion_max = 0.0
        self._turn_live_hits = 0

    def _stop_ctl(self, reason: str, elapsed_s: float = 0.0) -> None:
        if self._ctl is not None:
            if self._ctl.active:
                self._ctl.stop(reason)
            self.coach.set_ctl_status(self._ctl.status(elapsed_s), active=False)
            self.tracer.log("ctl_stopped", ep=self.episode, ticks=self._ctl.n, reason=reason)
            self._ctl = None
            self._ctl_prev_view = None

    def _start_game(self, v: protocol.ObsView, now: float) -> None:
        self.episode += 1
        self._restarts = 0
        self._cur_gray = None
        self._prev_snap = None
        self._last_big_change_ts = now
        self._prog_start_gray = None
        self._last_prog_sig = ""
        self._last_good_prog = None
        self._current_prog = None
        self._repeat_used = 0
        self._noop_repeat_count = 0
        self._ctl = None
        self._ctl_prev_view = None
        self._turn_moves = 0
        self._reset_turn_mode()
        self.crop.reset()
        self.commit.reset()
        self.emitter.reset()
        self.supervisor.reset(now)
        self.fallback.reset(v.controls, v.description)
        # Keep each game's prompt clean (do not leak game-specific lessons from unrelated earlier games).
        self.memory = GameMemory(self.episode, v.game_key, v.description, v.controls, "")
        self._need_startup = True
        self.tracer.log("game_start", ep=self.episode, key=v.game_key, desc=v.description[:200],
                        controls=v.controls[:200], keys=self.fallback.keys)
        log.info("game %d started (%s)", self.episode, v.game_key)

    def _annotate_prev_effect(self) -> None:
        if self.memory is None or self._prog_start_gray is None or self._cur_gray is None:
            return
        d = motion(self._prog_start_gray, self._cur_gray)
        moved = d >= self.cfg.control.stall_motion_eps
        label = f"moved (Δ={d:.1f})" if moved else f"NO CHANGE (Δ={d:.1f})"
        self.memory.annotate_last_program(label)
        if moved:
            self._noop_repeat_count = 0
            if self._current_prog is not None and self._current_prog.source == "actor":
                self._last_good_prog = self._current_prog
                self._repeat_used = 0
        elif self._last_prog_sig:
            self._noop_repeat_count += 1
        self._prog_start_gray = None

    def _step(self, obs: Any, now: float, available: set[str]) -> Any:
        v = protocol.view(obs)
        if protocol.is_new_game(self._prev_view, v):
            self._start_game(v, now)
        elif v.restarted and self._restarts < 2:
            # Harness reloaded/relaunched the page from its start; re-run startup opener.
            self._restarts += 1
            self._reset_turn_mode()
            self._stop_ctl("harness restart", v.elapsed_s or 0.0)
            self._last_good_prog = None
            self.commit.reset()
            self.emitter.reset()
            self._need_startup = True
            self.tracer.log("game_restart", ep=self.episode, count=self._restarts)
        self._prev_view = v
        mem = self.memory
        assert mem is not None
        mem.set_clock(v.elapsed_s, v.remaining_s)
        fb = protocol.describe_feedback(v.last_action)
        if self._noop_repeat_count >= 3 and self._last_prog_sig:
            warn = f"STUCK: '{self._last_prog_sig}' had NO CHANGE {self._noop_repeat_count}x—try a DIFFERENT action/coord!"
            fb = f"{fb}; {warn}" if fb else warn
        mem.set_feedback(fb)

        crop = None
        vp = v.viewport
        frame_delta = 0.0
        frame = None
        if v.image is not None:
            frame = to_pil(v.image)
            crop = self.crop.update_pil(frame, now)
            if vp is None:
                vp = (frame.width, frame.height)
            self._scale = (vp[0] / frame.width, vp[1] / frame.height)
            g = small_gray(frame)
            if self._cur_gray is not None:
                frame_delta = motion(self._cur_gray, g)
                if frame_delta > 15.0 and self._prev_snap is not None and (now - self._last_big_change_ts) > 2.0:
                    self._last_big_change_ts = now
                    self._last_good_prog = None
                    self._stop_ctl(f"scene change Δ={frame_delta:.1f}", v.elapsed_s or 0.0)
                    self.commit.break_commit()
                    self.coach.record_big_change(v.elapsed_s or 0.0, self._prev_snap)
                    self.coach.poke()
                    self.tracer.log("big_scene_change", ep=self.episode, delta=round(frame_delta, 1))
            self._cur_gray = g
            self.supervisor.on_frame(g, now)
            if not self.commit.running(now):
                self._annotate_prev_effect()
            snap = FrameSnapshot(self.episode, now, frame, crop, self._scale)
            self._prev_snap = snap
            if not self._turn_hold and not (self._ctl is not None and self._ctl.active):
                self.actor.submit(snap)
            self.coach.submit(snap)
        if crop is None:
            vp = vp or (1280, 720)
            crop = full_box(int(vp[0] / self._scale[0]), int(vp[1] / self._scale[1]))

        # Handle Micro-Controller updates from Coach
        for ctl_cmd, new_ctl in self.coach.drain_ctl(self.episode):
            if ctl_cmd == "set" and new_ctl is not None:
                self._reset_turn_mode()
                self._ctl = new_ctl
                self._ctl_prev_view = None
                self.commit.break_commit()
                self.coach.set_ctl_status(new_ctl.status(v.elapsed_s or 0.0), active=True)
                self.tracer.log("ctl_activated", ep=self.episode)
            elif ctl_cmd == "stop":
                self._stop_ctl("coach requested stop", v.elapsed_s or 0.0)

        # Handle Turn Mode updates from Coach
        for enter_turns, tprog in self.coach.drain_turns(self.episode):
            if enter_turns and tprog is not None and not (self._ctl is not None and self._ctl.active):
                self._turn_hold = True
                self._turn_awaiting_settle = True
                self._turn_poked = False
                self._turn_started_ts = now
                self._turn_idle_motion_max = 0.0
                self._turn_live_hits = 0
                self._turn_moves += 1
                self.commit.offer(tprog)
                self.tracer.log("turn_mode_act", ep=self.episode, moves=self._turn_moves, steps=tprog.summary(200))
            else:
                if self._turn_hold:
                    self.tracer.log("turn_mode_exit", ep=self.episode, reason="coach_live")
                self._reset_turn_mode()

        if self._need_startup:
            self._need_startup = False
            sp = self.fallback.startup(crop, self._scale, self.episode)
            if sp is not None:
                self.commit.offer(sp)

        if self._ctl is not None and self._ctl.active and frame is not None:
            # High-speed sandboxed Micro-Controller path (5-20Hz reflexes)
            self.actor.drain(self.episode)
            if self._noop_repeat_count >= 6:
                self._stop_ctl("screen frozen 6x", v.elapsed_s or 0.0)
                self.coach.poke()
            elif not self.commit.running(now) and not self.commit.has_pending:
                cview = ctl_view(frame, crop if self.cfg.perception.crop_enabled else None)
                norm, err = self._ctl.step(cview, self._ctl_prev_view, v.elapsed_s or 0.0)
                self._ctl_prev_view = cview
                if err:
                    self._stop_ctl(err, v.elapsed_s or 0.0)
                    self.coach.poke()
                elif norm is not None:
                    # Lightweight ModelView (zero image crop/resize cost; norm_to_viewport uses crop + scale)
                    mv = ModelView(image=frame, crop=crop, grid=None, viewport_scale=self._scale)
                    steps = parse_program(norm, mv, max_hold_ms=600)
                    if steps:
                        prog = Program(
                            steps, source="ctl", frame_ts=now, episode=self.episode, urgent=True, note="micro_ctl"
                        ).finalized(max_steps=64, max_s=0.8)
                        self._ctl_ticks += 1
                        self.commit.offer(prog)
                        self.coach.set_ctl_status(self._ctl.status(v.elapsed_s or 0.0), active=True)
        elif self._turn_hold:
            # Discard any stale actor programs queued before entering Turn Mode
            self.actor.drain(self.episode)
            if not self.commit.running(now) and not self.commit.has_pending:
                if self._turn_awaiting_settle:
                    self._turn_awaiting_settle = False
                    self._turn_settle_after = now + self.cfg.coach.turn_settle_s
                    self._turn_settle_deadline = now + self.cfg.coach.turn_settle_max_s
                else:
                    if now >= self._turn_settle_after + 1.5 and frame_delta >= self.cfg.coach.turn_live_eps:
                        self._turn_idle_motion_max = max(self._turn_idle_motion_max, frame_delta)
                        self._turn_live_hits += 1
                    if not self._turn_poked and (
                        now >= self._turn_settle_deadline
                        or (now >= self._turn_settle_after and frame_delta < 0.8)
                    ):
                        self._turn_poked = True
                        self._turn_started_ts = now
                        note = f"MODE turns: only your act ran ({self._turn_moves} move(s) so far); screen settled."
                        if self._turn_idle_motion_max >= self.cfg.coach.turn_live_eps:
                            note += f" WARNING: screen moved on its own while idle (Δ={self._turn_idle_motion_max:.1f}) -> switch to mode='live' if real-time."
                        self.coach.set_turn_note(note)
                        self.coach.poke()
                    if self._turn_live_hits >= 3 or (
                        self._turn_poked and (now - self._turn_started_ts) > self.cfg.coach.turn_timeout_s
                    ):
                        reason = "live_motion" if self._turn_live_hits >= 3 else "timeout"
                        self.tracer.log("turn_mode_exit", ep=self.episode, reason=reason, delta=round(self._turn_idle_motion_max, 1))
                        self._reset_turn_mode()
        else:
            for prog in self.actor.drain(self.episode):
                sig = prog.summary(120)
                if self._noop_repeat_count >= 3 and sig == self._last_prog_sig:
                    # Break identical no-op loops instead of repeating the same dead click/key endlessly
                    self.tracer.log("noop_repeat_blocked", ep=self.episode, sig=sig, count=self._noop_repeat_count)
                    self.commit.offer(self.fallback.explore(crop, self._scale, self.episode, urgent=True))
                    self.coach.poke()
                    self._noop_repeat_count = 0
                    continue
                self.commit.offer(prog)

            if self.supervisor.stalled(now) and not self.commit.has_pending:
                self.commit.offer(self.fallback.explore(crop, self._scale, self.episode, urgent=True))
                self.supervisor.mark_nudged(now)
                self.coach.poke()
            elif (
                not self.commit.running(now)
                and not self.commit.has_pending
                and self.supervisor.need_fallback(now)
            ):
                if self._last_good_prog is not None and self._repeat_used < 2:
                    self._repeat_used += 1
                    rep = Program(
                        list(self._last_good_prog.steps),
                        source="repeat",
                        episode=self.episode,
                        note=f"repeat: {self._last_good_prog.note[:60]}",
                        commit_s=self._last_good_prog.commit_s,
                    )
                    self.commit.offer(rep)
                else:
                    self.commit.offer(self.fallback.explore(crop, self._scale, self.episode))

        started = self.commit.tick(now)
        if started is not None:
            self._on_started(started, now)
        return self.emitter.emit(started, now, available, viewport=vp)

    def _on_started(self, prog: Program, now: float) -> None:
        self._annotate_prev_effect()
        self._current_prog = prog
        sig = prog.summary(120)
        if sig != self._last_prog_sig:
            self._last_prog_sig = sig
            self._noop_repeat_count = 0
        self._prog_start_gray = self._cur_gray
        self.supervisor.on_program_started(prog, now)
        if self.memory is not None:
            self.memory.add_program(prog.summary())
        self.tracer.log("program", ep=self.episode, src=prog.source, urgent=prog.urgent,
                        dur=round(prog.duration_s, 3), note=prog.note, steps=prog.summary(300))

    # ------------------------------------------------------------ diagnostics
    def stats(self) -> dict:
        lat = np.array(self.step_latency_ms) if self.step_latency_ms else np.zeros(1)
        return {
            "episode": self.episode,
            "step_ms_mean": float(lat.mean()),
            "step_ms_p99": float(np.percentile(lat, 99)),
            "step_ms_max": float(lat.max()),
            "commit": dict(self.commit.stats),
            "supervisor": self.supervisor.telemetry(),
            "actor": self.actor.telemetry(),
            "coach": self.coach.telemetry(),
            "ctl_ticks": self._ctl_ticks,
        }
