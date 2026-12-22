"""Fast brain: newest frame -> short VLM reply -> timed action program."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

from ..config import ActorConfig, ControlConfig, PerceptionConfig
from ..control.program import Program
from ..control.supervisor import Supervisor
from ..perception.view import build_model_view
from ..runtime import FrameSnapshot, LatestSlot, Tracer
from .memory import GameMemory
from .parsing import extract_json, parse_program
from .prompts import build_actor_messages
from .vlm import VLMClient

log = logging.getLogger("gaa.actor")


class FastActor:
    def __init__(
        self,
        vlm: VLMClient,
        cfg: ActorConfig,
        pcfg: PerceptionConfig,
        ccfg: ControlConfig,
        memory: Callable[[], GameMemory | None],
        supervisor: Supervisor,
        tracer: Tracer,
    ):
        self.vlm, self.cfg, self.pcfg, self.ccfg = vlm, cfg, pcfg, ccfg
        self._memory = memory
        self._sup = supervisor
        self._trace = tracer
        self._in: LatestSlot[FrameSnapshot] = LatestSlot()
        self._out: queue.Queue[Program] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="gaa-actor", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def submit(self, snap: FrameSnapshot) -> None:
        self._in.put(snap)

    def drain(self, episode: int) -> list[Program]:
        out = []
        while True:
            try:
                p = self._out.get_nowait()
            except queue.Empty:
                return out
            if p.episode == episode:
                out.append(p)

    # ------------------------------------------------------------------
    def _loop(self) -> None:
        last = 0.0
        while not self._stop.is_set():
            snap = self._in.get(timeout=0.5)
            if snap is None:
                continue
            mem = self._memory()
            if mem is None or mem.episode != snap.episode:
                continue
            gap = self.cfg.min_interval_s - (time.monotonic() - last)
            if gap > 0:
                time.sleep(gap)
                snap = self._in.peek() or snap  # use the freshest frame after throttling
            last = time.monotonic()
            try:
                self._plan(snap, mem)
            except Exception:  # noqa: BLE001 - never let the worker die
                log.exception("actor planning failed")

    def _plan(self, snap: FrameSnapshot, mem: GameMemory) -> None:
        grid = self.pcfg.grid_long_side_cells if self.pcfg.grid_enabled else None
        mv = build_model_view(snap.frame, snap.crop, self.cfg.image_max_side, grid, snap.viewport_scale)
        state = mem.snapshot()
        msgs = build_actor_messages(
            state, mv.image, self.cfg.jpeg_quality, self._sup.telemetry()["actor_latency_ema"]
        )
        reply = self.vlm.chat(msgs, max_tokens=self.cfg.max_tokens, temperature=self.cfg.temperature, tag="actor")
        self._sup.on_actor_reply(reply.latency_s, reply.ok)
        self._trace.log("actor_reply", ep=snap.episode, ok=reply.ok, lat=round(reply.latency_s, 3),
                        text=reply.text[:300], err=reply.error)
        if not reply.ok:
            return
        obj = extract_json(reply.text)
        if obj is None:
            return
        steps = parse_program(obj, mv)
        if not steps:
            return
        prog = Program(
            steps,
            source="actor",
            frame_ts=snap.ts,
            episode=snap.episode,
            urgent=bool(obj.get("urgent", False)),
            note=str(obj.get("why", ""))[:80],
        ).finalized(self.ccfg.max_program_steps, self.ccfg.max_program_s)
        self._out.put(prog)
