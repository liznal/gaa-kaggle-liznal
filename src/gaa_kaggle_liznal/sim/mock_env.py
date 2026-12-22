"""Tiny synthetic real-time game + harness loop for local end-to-end testing.

Not a substitute for real games: it checks plumbing (timing, sequences,
preemption, crop/grid mapping, game switches), not intelligence.
"""

from __future__ import annotations

import io
import math
import random
import time
from collections import deque
from types import SimpleNamespace
from typing import Any

from PIL import Image, ImageDraw

from ..protocol import ALL_TOOLS, field_of

_SPEED = 220.0  # px/s
_COST = {"press_key": 0.05, "click": 0.05}
_DIRS = {"ArrowLeft": (-1, 0), "ArrowRight": (1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1)}


class MockGame:
    """Canvas centred on a flat page; steer the white square onto the green target."""

    def __init__(self, game_id: str = "mock-0", viewport=(960, 600), canvas=(640, 480), seed: int = 0):
        self.rng = random.Random(seed)
        self.vw, self.vh = viewport
        self.cw, self.ch = canvas
        self.ox, self.oy = (self.vw - self.cw) // 2, (self.vh - self.ch) // 2
        self.player = [self.cw / 2, self.ch / 2]
        self.target = self._new_target()
        self.score = 0
        self.held: set[str] = set()
        self._timeline: deque[tuple[float, dict]] = deque()
        self.feedback: dict[str, Any] = {}
        self.info = {
            "game_id": game_id,
            "description": "Steer the white square onto the green circle. Each hit scores a point.",
            "controls": "Arrow keys move. Click the circle for a bonus.",
            "width": self.vw,
            "height": self.vh,
            "fps": 20,
            "grid_frames": 4,
            "watchdog_frames": 200,
            "max_keys": 8,
            "max_steps": 200,
        }
        self.actions: dict[str, int] = {}

    def _new_target(self) -> list[float]:
        return [self.rng.uniform(30, self.cw - 30), self.rng.uniform(30, self.ch - 30)]

    # -- harness side ----------------------------------------------------
    def apply_action(self, action: Any, now: float) -> None:
        tool = field_of(action, "tool")
        params = field_of(action, "params", {}) or {}
        self.actions[tool] = self.actions.get(tool, 0) + 1
        if tool == "sequence":
            self._timeline.clear()
            t = now
            for step in params.get("steps", []):
                self._timeline.append((t, step))
                dur_ms = step.get("duration_ms")
                if dur_ms is None:
                    dur_ms = step.get("duration_frames", 0) * 50
                t += max(0, dur_ms) / 1000.0
            self.feedback = {"tool": "sequence", "ok": True}
        elif tool == "skip" or tool is None:
            self.feedback = {"tool": "skip", "ok": True}
        else:
            self._exec(tool, params)
            self.feedback = {"tool": tool, "ok": True}

    def _exec_state(self, step: dict) -> None:
        self.held = set(step.get("keys", []))
        if "left" in step.get("buttons", []) and "x" in step and "y" in step:
            cx, cy = step["x"] - self.ox, step["y"] - self.oy
            if math.dist((cx, cy), self.target) < 30:
                self.score += 2
                self.target = self._new_target()

    def _exec(self, tool: str, p: dict) -> None:
        if tool == "key_down":
            self.held.add(p["key"])
        elif tool == "key_up":
            self.held.discard(p["key"])
        elif tool == "hold_keys":
            self.held = set(p.get("keys", []))
        elif tool == "press_key" and p["key"] in _DIRS:
            dx, dy = _DIRS[p["key"]]
            self._move(dx * 10, dy * 10)
        elif tool == "click":
            cx, cy = p["x"] - self.ox, p["y"] - self.oy
            if math.dist((cx, cy), self.target) < 30:
                self.score += 2
                self.target = self._new_target()

    def _move(self, dx: float, dy: float) -> None:
        self.player[0] = min(max(self.player[0] + dx, 10), self.cw - 10)
        self.player[1] = min(max(self.player[1] + dy, 10), self.ch - 10)

    def advance(self, dt: float, now: float) -> None:
        while self._timeline and self._timeline[0][0] <= now:
            _, step = self._timeline.popleft()
            self._exec_state(step)
        dx = sum(_DIRS[k][0] for k in self.held if k in _DIRS)
        dy = sum(_DIRS[k][1] for k in self.held if k in _DIRS)
        self._move(dx * _SPEED * dt, dy * _SPEED * dt)
        if math.dist(self.player, self.target) < 25:
            self.score += 1
            self.target = self._new_target()

    def render_jpeg(self) -> bytes:
        img = Image.new("RGB", (self.vw, self.vh), (24, 24, 28))
        d = ImageDraw.Draw(img)
        d.rectangle([self.ox, self.oy, self.ox + self.cw - 1, self.oy + self.ch - 1], fill=(20, 60, 120))
        tx, ty = self.target[0] + self.ox, self.target[1] + self.oy
        d.ellipse([tx - 15, ty - 15, tx + 15, ty + 15], fill=(40, 200, 80))
        px, py = self.player[0] + self.ox, self.player[1] + self.oy
        d.rectangle([px - 10, py - 10, px + 10, py + 10], fill=(250, 250, 250))
        d.text((self.ox + 8, self.oy + 6), f"SCORE {self.score}", fill=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return buf.getvalue()

    def observation(self, elapsed: float, remaining: float) -> SimpleNamespace:
        return SimpleNamespace(
            image=self.render_jpeg(),
            frames=[],
            history=[],
            info=dict(self.info, remaining_s=remaining),
            elapsed_s=elapsed,
            held={"keys": sorted(self.held), "buttons": [], "pointer": None},
            program_left_s=0.0,
            last_action=dict(self.feedback),
        )


def run_mock(
    agent: Any,
    n_games: int = 2,
    seconds_per_game: float = 5.0,
    fps: int = 20,
    decision_every: int = 4,
    seed: int = 0,
) -> dict:
    """Real-time loop mimicking the harness: 20 FPS, a decision every 4 frames."""
    tools = list(ALL_TOOLS)
    games = []
    for g in range(n_games):
        game = MockGame(f"mock-{g}", seed=seed + g)
        start = time.monotonic()
        frame_i = 0
        dt = 1.0 / fps
        while True:
            now = time.monotonic()
            elapsed = now - start
            if elapsed >= seconds_per_game:
                break
            game.advance(dt, now)
            frame_i += 1
            if frame_i % decision_every == 0:
                obs = game.observation(elapsed, seconds_per_game - elapsed)
                game.apply_action(agent.step(obs, tools), time.monotonic())
            time.sleep(max(0.0, start + frame_i * dt - time.monotonic()))
        games.append({"game": game.info["game_id"], "score": game.score, "actions": dict(game.actions)})
    return {"games": games, **agent.stats()}
