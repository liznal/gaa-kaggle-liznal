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
from .brain.vlm import MockVLM, OpenAICompatClient, VLMClient
from .config import AgentConfig
from .control.commit import CommitWindow
from .control.emitter import ActionEmitter
from .control.fallback import FallbackPolicy
from .control.program import Program
from .control.supervisor import Supervisor
from .perception.crop import CropTracker, full_box
from .perception.image import small_gray, to_pil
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
        self._prev_view: protocol.ObsView | None = None
        self._need_startup = False
        self._scale = (1.0, 1.0)
        self.step_latency_ms: deque[float] = deque(maxlen=2000)

        get_mem = lambda: self.memory  # noqa: E731
        self.actor = FastActor(self.vlm, cfg.actor, cfg.perception, cfg.control, get_mem, self.supervisor, self.tracer)
        self.coach = ThinkingCoach(self.vlm, cfg.coach, cfg.perception, get_mem, self.cross, self.supervisor, self.tracer)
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
    def _start_game(self, v: protocol.ObsView, now: float) -> None:
        self.episode += 1
        self.crop.reset()
        self.commit.reset()
        self.emitter.reset()
        self.supervisor.reset(now)
        self.fallback.reset(v.controls, v.description)
        self.memory = GameMemory(self.episode, v.game_key, v.description, v.controls, self.cross.render())
        self._need_startup = True
        self.tracer.log("game_start", ep=self.episode, key=v.game_key, desc=v.description[:200],
                        controls=v.controls[:200], keys=self.fallback.keys)
        log.info("game %d started (%s)", self.episode, v.game_key)

    def _step(self, obs: Any, now: float, available: set[str]) -> Any:
        v = protocol.view(obs)
        if protocol.is_new_game(self._prev_view, v):
            self._start_game(v, now)
        self._prev_view = v
        mem = self.memory
        assert mem is not None
        mem.set_clock(v.elapsed_s, v.remaining_s)
        mem.set_feedback(protocol.describe_feedback(v.last_action))

        crop = None
        if v.image is not None:
            frame = to_pil(v.image)
            crop = self.crop.update(np.asarray(frame), now)
            vp = v.viewport
            self._scale = (vp[0] / frame.width, vp[1] / frame.height) if vp else (1.0, 1.0)
            self.supervisor.on_frame(small_gray(frame), now)
            snap = FrameSnapshot(self.episode, now, frame, crop, self._scale)
            self.actor.submit(snap)
            self.coach.submit(snap)
        if crop is None:
            vp = v.viewport or (1280, 720)
            crop = full_box(int(vp[0] / self._scale[0]), int(vp[1] / self._scale[1]))

        if self._need_startup:
            self._need_startup = False
            self.commit.offer(self.fallback.startup(crop, self._scale, self.episode))

        for prog in self.actor.drain(self.episode):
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
            self.commit.offer(self.fallback.explore(crop, self._scale, self.episode))

        started = self.commit.tick(now)
        if started is not None:
            self._on_started(started, now)
        return self.emitter.emit(started, now, available)

    def _on_started(self, prog: Program, now: float) -> None:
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
        }
