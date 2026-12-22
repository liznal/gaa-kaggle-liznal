"""Compatibility layer around the official harness (``gga.protocol``).

Every assumption about the competition API is isolated in this module.
Items marked ``VERIFY`` were reconstructed from public notebooks/discussions
and must be checked against the real ``gga/protocol.py`` shipped with the
competition dataset before the first real submission.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

try:  # pragma: no cover - only importable inside the Kaggle environment
    from gga import protocol as _gga  # type: ignore

    HAS_GGA = True
except Exception:  # noqa: BLE001
    _gga = None
    HAS_GGA = False


# --------------------------------------------------------------------------- actions


@dataclass
class LocalAction:
    """Stand-in for ``gga.protocol.Action`` when running outside Kaggle."""

    tool: str
    params: dict[str, Any] = field(default_factory=dict)


def make_action(tool: str, **params: Any) -> Any:
    if HAS_GGA and hasattr(_gga, "Action"):
        return _gga.Action(tool=tool, params=params)  # VERIFY constructor signature
    return LocalAction(tool=tool, params=params)


# Harness tool names (VERIFY against the `tools` list passed to step()).
ALL_TOOLS = (
    "click", "move", "drag", "scroll",
    "press_key", "hold_keys", "key_down", "key_up",
    "wait", "sequence", "skip",
)


def tool_names(tools: Iterable[Any] | None) -> set[str]:
    names: set[str] = set()
    for t in tools or []:
        n = t if isinstance(t, str) else field_of(t, "name")
        if n:
            names.add(str(n))
    return names


def primitive_to_tool(tool: str, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Map an internal primitive step to a harness tool call. VERIFY param names."""
    p = params
    if tool in ("press_key", "key_down", "key_up"):
        return tool, {"key": p["key"]}
    if tool in ("click", "move"):
        out = {"x": int(p["x"]), "y": int(p["y"])}
        if tool == "click" and p.get("button", "left") != "left":
            out["button"] = p["button"]
        return tool, out
    if tool == "drag":
        return "drag", {k: int(p[k]) for k in ("x0", "y0", "x1", "y1")}
    if tool == "scroll":
        return "scroll", {"x": int(p["x"]), "y": int(p["y"]), "dy": int(p["dy"])}
    if tool == "wait":
        return "wait", {"ms": int(p["ms"])}
    raise ValueError(f"unknown primitive {tool!r}")


def sequence_action(steps: Iterable[Any]) -> Any:
    """Build a timed `sequence` action from internal Steps. VERIFY payload format."""
    payload = []
    for st in steps:
        tool, params = primitive_to_tool(st.tool, st.params)
        payload.append({"tool": tool, "params": params})
    return make_action("sequence", steps=payload)


def noop_action(available: set[str]) -> Any:
    """An action that leaves currently running inputs untouched."""
    if not available or "skip" in available:
        return make_action("skip")
    return make_action("wait", ms=0)


# --------------------------------------------------------------------------- keys

_KEY_ALIASES = {
    "left": "ArrowLeft", "arrowleft": "ArrowLeft", "leftarrow": "ArrowLeft", "←": "ArrowLeft",
    "right": "ArrowRight", "arrowright": "ArrowRight", "rightarrow": "ArrowRight", "→": "ArrowRight",
    "up": "ArrowUp", "arrowup": "ArrowUp", "uparrow": "ArrowUp", "↑": "ArrowUp",
    "down": "ArrowDown", "arrowdown": "ArrowDown", "downarrow": "ArrowDown", "↓": "ArrowDown",
    "space": "Space", "spacebar": "Space",
    "enter": "Enter", "return": "Enter",
    "esc": "Escape", "escape": "Escape",
    "shift": "Shift", "ctrl": "Control", "control": "Control", "alt": "Alt",
    "tab": "Tab", "backspace": "Backspace",
}


def normalize_key(key: Any) -> str | None:
    """Canonicalise model-written key names (Playwright-style). VERIFY naming."""
    if key is None:
        return None
    if key == " ":
        return "Space"
    s = str(key).strip()
    if not s:
        return None
    low = re.sub(r"[\s_\-]", "", s.lower())
    if low in _KEY_ALIASES:
        return _KEY_ALIASES[low]
    if len(low) == 4 and low.startswith("key"):
        return low[3]
    if len(low) == 6 and low.startswith("digit"):
        return low[5]
    if len(s) == 1:
        return s.lower()
    if re.fullmatch(r"f\d{1,2}", low):
        return low.upper()
    return s


# --------------------------------------------------------------------------- observations


def field_of(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass
class ObsView:
    """Normalised, read-only view of a harness observation."""

    raw: Any
    image: Any
    frames: list
    info: dict
    last_action: Any
    elapsed_s: float | None

    @property
    def game_id(self) -> str | None:
        gid = self.info.get("game_id")
        return str(gid) if gid not in (None, "") else None

    @property
    def description(self) -> str:
        return str(self.info.get("description") or self.info.get("brief") or "")

    @property
    def controls(self) -> str:
        c = self.info.get("controls", "")
        if isinstance(c, dict):
            return "\n".join(f"{k}: {v}" for k, v in c.items())
        if isinstance(c, (list, tuple)):
            return "\n".join(map(str, c))
        return str(c or "")

    @property
    def remaining_s(self) -> float | None:
        v = self.info.get("remaining_s", self.info.get("time_remaining"))
        return float(v) if v is not None else None

    @property
    def viewport(self) -> tuple[int, int] | None:
        vp = self.info.get("viewport")
        if isinstance(vp, dict) and "width" in vp:
            return int(vp["width"]), int(vp["height"])
        if isinstance(vp, (list, tuple)) and len(vp) == 2:
            return int(vp[0]), int(vp[1])
        if "width" in self.info and "height" in self.info:
            return int(self.info["width"]), int(self.info["height"])
        return None

    @property
    def game_key(self) -> str:
        if self.game_id:  # only exposed for sample games
            return self.game_id
        h = hashlib.sha1((self.description + "\x00" + self.controls).encode()).hexdigest()
        return h[:12]


def view(obs: Any) -> ObsView:
    info = field_of(obs, "info", {}) or {}
    if not isinstance(info, dict):
        info = dict(getattr(info, "__dict__", {}))
    elapsed = field_of(obs, "elapsed_s")
    if elapsed is None:
        elapsed = info.get("elapsed_s")
    return ObsView(
        raw=obs,
        image=field_of(obs, "image"),
        frames=list(field_of(obs, "frames", []) or []),
        info=info,
        last_action=field_of(obs, "last_action"),
        elapsed_s=float(elapsed) if elapsed is not None else None,
    )


def is_new_game(prev: ObsView | None, cur: ObsView) -> bool:
    """One Agent instance plays all games sequentially. VERIFY available signals."""
    if prev is None:
        return True
    if cur.game_key != prev.game_key:
        return True
    if prev.elapsed_s is not None and cur.elapsed_s is not None:
        return cur.elapsed_s + 1.0 < prev.elapsed_s
    return False


def describe_feedback(last_action: Any) -> str:
    if last_action is None:
        return ""
    return str(last_action)[:240]
