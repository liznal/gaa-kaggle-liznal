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
        self._stats_lock = threading.Lock()
        self._stats = {
            "calls": 0, "ok": 0, "parse_ok": 0, "empty_steps": 0,
            "lat_sum": 0.0, "lat_max": 0.0,
            "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
            "last_err": None, "sample_texts": [],
        }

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

    def telemetry(self) -> dict:
        with self._stats_lock:
            s = dict(self._stats)
            s["sample_texts"] = list(self._stats["sample_texts"])
        n = max(1, s["calls"])
        pt = max(1, s["prompt_tokens"])
        return {
            "calls": s["calls"],
            "ok": s["ok"],
            "parse_ok": s["parse_ok"],
            "empty_steps": s["empty_steps"],
            "avg_lat_s": round(s["lat_sum"] / n, 3),
            "max_lat_s": round(s["lat_max"], 3),
            "avg_prompt_tok": round(s["prompt_tokens"] / n, 1),
            "avg_comp_tok": round(s["completion_tokens"] / n, 1),
            "cache_hit_ratio": round(s["cached_tokens"] / pt, 3),
            "last_err": s["last_err"],
            "sample_texts": s["sample_texts"],
        }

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
        mv = build_model_view(
            snap.frame, snap.crop, self.cfg.image_max_side, grid, snap.viewport_scale, grid_mode=self.pcfg.grid_mode
        )
        state = mem.snapshot()
        msgs = build_actor_messages(
            state, mv.image, self.cfg.jpeg_quality, self._sup.telemetry()["actor_latency_ema"]
        )
        reply = self.vlm.chat(msgs, max_tokens=self.cfg.max_tokens, temperature=self.cfg.temperature, tag="actor")
        self._sup.on_actor_reply(reply.latency_s, reply.ok)
        self._trace.log(
            "actor_reply", ep=snap.episode, ok=reply.ok, lat=round(reply.latency_s, 3),
            pt=reply.prompt_tokens, ct=reply.completion_tokens, cached=reply.cached_tokens,
            text=reply.text[:300], err=reply.error,
        )
        with self._stats_lock:
            self._stats["calls"] += 1
            self._stats["lat_sum"] += reply.latency_s
            self._stats["lat_max"] = max(self._stats["lat_max"], reply.latency_s)
            self._stats["prompt_tokens"] += reply.prompt_tokens
            self._stats["completion_tokens"] += reply.completion_tokens
            self._stats["cached_tokens"] += reply.cached_tokens
            if reply.ok:
                self._stats["ok"] += 1
                if len(self._stats["sample_texts"]) < 6:
                    self._stats["sample_texts"].append(reply.text[:220])
            else:
                self._stats["last_err"] = reply.error
        if not reply.ok:
            return
        obj = extract_json(reply.text)
        if obj is None:
            return
        steps = parse_program(obj, mv)
        if not steps:
            with self._stats_lock:
                self._stats["empty_steps"] += 1
            return
        with self._stats_lock:
            self._stats["parse_ok"] += 1
        prog = (
            Program(
                steps,
                source="actor",
                frame_ts=snap.ts,
                episode=snap.episode,
                urgent=bool(obj.get("urgent", False)),
                note=str(obj.get("why", ""))[:80],
            )
            .finalized(self.ccfg.max_program_steps, self.ccfg.max_program_s)
            .with_trailing_hold(self.ccfg.trailing_hold_ms, self.ccfg.max_program_s)
        )
        self._out.put(prog)
