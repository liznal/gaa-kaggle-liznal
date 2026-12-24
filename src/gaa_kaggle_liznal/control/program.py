"""Timed action programs built from harness-agnostic primitives."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

PRIMITIVES = {
    "press_key", "key_down", "key_up",
    "mouse_down", "mouse_up",
    "click", "move", "drag", "scroll", "wait",
}

# Rough wall-clock cost of non-wait primitives (matches GGA API 1.3 100ms hold + 50ms release gap).
_COST_S = {"press_key": 0.15, "click": 0.15, "move": 0.05, "drag": 0.35, "scroll": 0.05}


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
        if self.tool == "mouse_down":
            xy = f" ({p['x']},{p['y']})" if "x" in p and "y" in p else ""
            return f"mouse_down {p.get('button', 'left')}{xy}"
        if self.tool == "mouse_up":
            return f"mouse_up {p.get('button', 'left')}"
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


def mouse_down(x: int | None = None, y: int | None = None, button: str = "left") -> Step:
    params: dict[str, Any] = {"button": button}
    if x is not None and y is not None:
        params["x"], params["y"] = int(x), int(y)
    return Step("mouse_down", params)


def mouse_up(button: str = "left") -> Step:
    return Step("mouse_up", {"button": button})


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


def hold(
    keys: Iterable[str],
    ms: float,
    *,
    button: str | None = None,
    pos: tuple[int, int] | None = None,
) -> list[Step]:
    key_list = [k for k in dict.fromkeys(keys) if k]
    if not key_list and not button:
        return []
    steps: list[Step] = []
    if button:
        steps.append(mouse_down(pos[0], pos[1], button) if pos else mouse_down(button=button))
    elif pos:
        steps.append(move(pos[0], pos[1]))
    steps += [key_down(k) for k in key_list]
    steps.append(wait(ms))
    steps += [key_up(k) for k in reversed(key_list)]
    if button:
        steps.append(mouse_up(button))
    return steps


# ---- program --------------------------------------------------------------


@dataclass
class Program:
    steps: list[Step]
    source: str = "actor"  # actor | fallback | supervisor | coach_turn
    created_at: float = field(default_factory=time.monotonic)
    frame_ts: float | None = None  # timestamp of the frame it was planned on
    episode: int = 0
    urgent: bool = False
    note: str = ""
    commit_s: float | None = None  # protected duration (may be shorter than trailing-hold duration)

    @property
    def duration_s(self) -> float:
        return sum(s.duration_s for s in self.steps)

    @property
    def commit_duration_s(self) -> float:
        return self.duration_s if self.commit_s is None else min(self.commit_s, self.duration_s)

    def with_trailing_hold(self, extra_ms: int = 900, max_s: float = 4.0) -> "Program":
        """If the program ends with a held key/button wait, extend that hold on the wire
        while keeping commit_s at the original planned duration so the next reply preempts
        seamlessly with zero input drop."""
        if extra_ms <= 0 or not self.steps:
            return self
        i = len(self.steps) - 1
        has_release = False
        while i >= 0 and self.steps[i].tool in ("key_up", "mouse_up"):
            has_release = True
            i -= 1
        if not has_release or i < 0 or self.steps[i].tool != "wait":
            return self
        orig_dur = self.duration_s
        add_ms = min(int(extra_ms), max(0, int((max_s - orig_dur) * 1000)))
        if add_ms < 50:
            return self
        new_steps = list(self.steps)
        old_ms = int(new_steps[i].params.get("ms", 0))
        new_steps[i] = wait(old_ms + add_ms)
        return replace(self, steps=new_steps, commit_s=orig_dur)

    def finalized(self, max_steps: int = 200, max_s: float = 3.0) -> "Program":
        """Clip to harness limits and release every key/button that was pressed down."""
        out: list[Step] = []
        down: list[str] = []
        btns: list[str] = []
        t = 0.0
        for st in self.steps:
            if len(out) + len(down) + len(btns) + 2 > max_steps:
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
            elif st.tool == "mouse_down" and st.params.get("button", "left") not in btns:
                btns.append(st.params.get("button", "left"))
            elif st.tool == "mouse_up" and st.params.get("button", "left") in btns:
                btns.remove(st.params.get("button", "left"))
        out += [key_up(k) for k in reversed(down)]
        out += [mouse_up(b) for b in reversed(btns)]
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
