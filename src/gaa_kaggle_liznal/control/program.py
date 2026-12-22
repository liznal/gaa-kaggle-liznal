"""Timed action programs built from harness-agnostic primitives."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

PRIMITIVES = {"press_key", "key_down", "key_up", "click", "move", "drag", "scroll", "wait"}

# Rough wall-clock cost of non-wait primitives (used for timeline estimates).
_COST_S = {"press_key": 0.05, "click": 0.05, "move": 0.02, "drag": 0.3, "scroll": 0.05}


@dataclass(frozen=True)
class Step:
    tool: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        if self.tool == "wait":
            return max(0.0, float(self.params.get("ms", 0)) / 1000.0)
        return _COST_S.get(self.tool, 0.0)

    def describe(self) -> str:
        p = self.params
        if self.tool == "wait":
            return f"wait {p['ms']}ms"
        if self.tool in ("press_key", "key_down", "key_up"):
            return f"{self.tool.replace('_key', '')} {p['key']}"
        if self.tool in ("click", "move"):
            return f"{self.tool} ({p['x']},{p['y']})"
        if self.tool == "drag":
            return f"drag ({p['x0']},{p['y0']})->({p['x1']},{p['y1']})"
        return f"{self.tool} {p}"


# ---- builders -------------------------------------------------------------


def press(key: str) -> Step:
    return Step("press_key", {"key": key})


def key_down(key: str) -> Step:
    return Step("key_down", {"key": key})


def key_up(key: str) -> Step:
    return Step("key_up", {"key": key})


def wait(ms: float) -> Step:
    return Step("wait", {"ms": int(max(0, ms))})


def click(x: int, y: int, button: str = "left") -> Step:
    return Step("click", {"x": int(x), "y": int(y), "button": button})


def move(x: int, y: int) -> Step:
    return Step("move", {"x": int(x), "y": int(y)})


def drag(x0: int, y0: int, x1: int, y1: int) -> Step:
    return Step("drag", {"x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1)})


def scroll(x: int, y: int, dy: int) -> Step:
    return Step("scroll", {"x": int(x), "y": int(y), "dy": int(dy)})


def hold(keys: Iterable[str], ms: float) -> list[Step]:
    keys = [k for k in dict.fromkeys(keys) if k]
    if not keys:
        return []
    return [key_down(k) for k in keys] + [wait(ms)] + [key_up(k) for k in reversed(keys)]


# ---- program --------------------------------------------------------------


@dataclass
class Program:
    steps: list[Step]
    source: str = "actor"  # actor | fallback | supervisor
    created_at: float = field(default_factory=time.monotonic)
    frame_ts: float | None = None  # timestamp of the frame it was planned on
    episode: int = 0
    urgent: bool = False
    note: str = ""

    @property
    def duration_s(self) -> float:
        return sum(s.duration_s for s in self.steps)

    def finalized(self, max_steps: int = 200, max_s: float = 3.0) -> "Program":
        """Clip to harness limits and release every key that was pressed down."""
        out: list[Step] = []
        down: list[str] = []
        t = 0.0
        for st in self.steps:
            if len(out) + len(down) + 2 > max_steps:
                break
            d = st.duration_s
            if t + d > max_s:
                if st.tool == "wait" and (max_s - t) >= 0.02:
                    out.append(wait((max_s - t) * 1000))
                break
            out.append(st)
            t += d
            if st.tool == "key_down" and st.params["key"] not in down:
                down.append(st.params["key"])
            elif st.tool == "key_up" and st.params["key"] in down:
                down.remove(st.params["key"])
        out += [key_up(k) for k in reversed(down)]
        return replace(self, steps=out)

    def keys_down_at(self, t: float) -> list[str]:
        """Keys this program holds `t` seconds after it started."""
        down: list[str] = []
        clock = 0.0
        for st in self.steps:
            if clock > t:
                break
            if st.tool == "key_down" and st.params["key"] not in down:
                down.append(st.params["key"])
            elif st.tool == "key_up" and st.params["key"] in down:
                down.remove(st.params["key"])
            clock += st.duration_s
        return down

    def leading_key_downs(self) -> set[str]:
        keys: set[str] = set()
        for st in self.steps:
            if st.tool == "key_down":
                keys.add(st.params["key"])
            elif st.tool != "key_up":
                break
        return keys

    def summary(self, max_len: int = 160) -> str:
        s = "; ".join(st.describe() for st in self.steps)
        return s if len(s) <= max_len else s[: max_len - 3] + "..."
