"""Compatibility layer around the official harness (``gga.protocol`` API 1.3).

Every contract detail of the competition API is isolated in this module and
aligned against the official ``gga/protocol.py`` and ``gga/inputs.py`` shipped
in the ``generalist-gaming-agent`` competition dataset.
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


API_VERSION = "1.3"
MAX_HOLD_MS = 10_000
MAX_STEPS = 200
MAX_KEYS = 8
BUTTONS = ("left", "middle", "right")
DEFAULT_PRESS_MS = 100
RELEASE_GAP_MS = 50  # 1 frame at 20 FPS so back-to-back presses release cleanly
RESTART_CODES = frozenset(("reload", "relaunch"))


# --------------------------------------------------------------------------- actions


@dataclass
class LocalAction:
    """Stand-in for ``gga.protocol.Action`` when running outside Kaggle."""

    tool: str
    params: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


def make_action(tool: str, meta: dict[str, Any] | None = None, **params: Any) -> Any:
    if HAS_GGA and hasattr(_gga, "Action"):
        return _gga.Action(tool=tool, params=params, meta=meta or {})
    return LocalAction(tool=tool, params=params, meta=meta or {})


# Official universal action space (11 tools from gga.protocol.tools()).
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


def _clamp_xy(x: Any, y: Any, viewport: tuple[int, int] | None) -> tuple[int, int]:
    ix, iy = int(round(float(x))), int(round(float(y)))
    if viewport is not None:
        w, h = viewport
        ix = min(max(ix, 0), max(0, int(w) - 1))
        iy = min(max(iy, 0), max(0, int(h) - 1))
    else:
        ix = max(0, ix)
        iy = max(0, iy)
    return ix, iy


def _valid_button(btn: Any) -> str:
    s = str(btn or "left").lower()
    return s if s in BUTTONS else "left"


def _clamp_ms(ms: Any, lo: int = 0, hi: int = MAX_HOLD_MS) -> int:
    try:
        v = int(round(float(ms)))
    except (TypeError, ValueError):
        v = lo
    return min(max(v, lo), hi)


# --------------------------------------------------------------------------- keys

NAMED_KEYS = frozenset(
    """
    Alt AltGraph AltLeft AltRight ArrowDown ArrowLeft ArrowRight ArrowUp
    AudioVolumeDown AudioVolumeMute AudioVolumeUp Backquote Backslash
    Backspace BracketLeft BracketRight CapsLock Comma ContextMenu Control
    ControlLeft ControlRight Delete Digit0 Digit1 Digit2 Digit3 Digit4
    Digit5 Digit6 Digit7 Digit8 Digit9 End Enter Equal Escape F1 F10 F11 F12
    F2 F3 F4 F5 F6 F7 F8 F9 Home Insert KeyA KeyB KeyC KeyD KeyE KeyF KeyG
    KeyH KeyI KeyJ KeyK KeyL KeyM KeyN KeyO KeyP KeyQ KeyR KeyS KeyT KeyU KeyV
    KeyW KeyX KeyY KeyZ MediaPlayPause MediaTrackNext MediaTrackPrevious Meta
    MetaLeft MetaRight Minus NumLock Numpad0 Numpad1 Numpad2 Numpad3 Numpad4
    Numpad5 Numpad6 Numpad7 Numpad8 Numpad9 NumpadAdd NumpadDecimal
    NumpadDivide NumpadEnter NumpadMultiply NumpadSubtract PageDown PageUp
    Pause Period PrintScreen Quote ScrollLock Semicolon Shift ShiftLeft
    ShiftRight Slash Space Tab
    """.split()
)

_CANONICAL_KEYS = {
    k.lower(): k
    for k in NAMED_KEYS
    if not (len(k) == 4 and k.startswith("Key")) and not (len(k) == 6 and k.startswith("Digit"))
}
_KEY_ALIASES = {
    "left": "ArrowLeft", "arrowleft": "ArrowLeft", "leftarrow": "ArrowLeft", "←": "ArrowLeft",
    "right": "ArrowRight", "arrowright": "ArrowRight", "rightarrow": "ArrowRight", "→": "ArrowRight",
    "up": "ArrowUp", "arrowup": "ArrowUp", "uparrow": "ArrowUp", "↑": "ArrowUp",
    "down": "ArrowDown", "arrowdown": "ArrowDown", "downarrow": "ArrowDown", "↓": "ArrowDown",
    "space": "Space", "spacebar": "Space",
    "enter": "Enter", "return": "Enter",
    "esc": "Escape", "escape": "Escape",
    "shift": "Shift", "ctrl": "Control", "control": "Control", "alt": "Alt",
    "tab": "Tab", "backspace": "Backspace", "del": "Delete", "delete": "Delete",
}
_TYPED_KEYS = {" ": "Space", "\xa0": "Space", "\t": "Tab", "\n": "Enter", "\r": "Enter", "\r\n": "Enter"}


def valid_key(key: Any) -> bool:
    """Whether ``key`` is accepted by ``gga.protocol.valid_key``."""
    if not isinstance(key, str) or not key:
        return False
    if HAS_GGA and hasattr(_gga, "valid_key"):
        return bool(_gga.valid_key(key))
    return (len(key) == 1 and " " <= key <= "~") or key in NAMED_KEYS


def normalize_key(key: Any) -> str | None:
    """Canonicalise model-written key names to valid GGA/Playwright key names."""
    if key is None:
        return None
    raw = str(key)
    if raw in _TYPED_KEYS:
        return _TYPED_KEYS[raw]
    s = raw.strip()
    if not s:
        return None
    if len(s) == 1:
        norm = s.lower() if "A" <= s <= "Z" else s
        return norm if valid_key(norm) else None
    low = re.sub(r"[\s_\-]", "", s.lower())
    if low in _KEY_ALIASES:
        return _KEY_ALIASES[low]
    if len(low) == 4 and low.startswith("key") and low[3].isalpha():
        return low[3]
    if len(low) == 6 and low.startswith("digit") and "0" <= low[5] <= "9":
        return low[5]
    if low[0] == "f" and low[1:].isascii() and low[1:].isdigit() and 1 <= int(low[1:]) <= 12:
        return "F" + low[1:]
    cand = _CANONICAL_KEYS.get(low, s)
    if HAS_GGA and hasattr(_gga, "normalize_key"):
        cand = _gga.normalize_key(cand)
    return cand if valid_key(cand) else None


# --------------------------------------------------------------------------- tool compilation


def primitive_to_tool(
    tool: str,
    params: dict[str, Any],
    viewport: tuple[int, int] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Map an internal primitive step to an official GGA API 1.3 tool call."""
    p = params
    if tool in ("press_key", "key_down", "key_up"):
        key = normalize_key(p.get("key"))
        if not key:
            raise ValueError(f"invalid key {p.get('key')!r}")
        out: dict[str, Any] = {"key": key}
        if tool == "press_key" and "hold_ms" in p:
            out["hold_ms"] = _clamp_ms(p["hold_ms"], lo=1)
        return tool, out
    if tool in ("click", "move"):
        x, y = _clamp_xy(p["x"], p["y"], viewport)
        out = {"x": x, "y": y}
        if tool == "click":
            btn = _valid_button(p.get("button", "left"))
            if btn != "left":
                out["button"] = btn
        return tool, out
    if tool == "drag":
        x, y = _clamp_xy(p.get("x", p.get("x0", 0)), p.get("y", p.get("y0", 0)), viewport)
        x2, y2 = _clamp_xy(p.get("x2", p.get("x1", x)), p.get("y2", p.get("y1", y)), viewport)
        out = {"x": x, "y": y, "x2": x2, "y2": y2}
        if "hold_ms" in p:
            out["hold_ms"] = _clamp_ms(p["hold_ms"], lo=1)
        btn = _valid_button(p.get("button", "left"))
        if btn != "left":
            out["button"] = btn
        return "drag", out
    if tool == "scroll":
        x, y = _clamp_xy(p["x"], p["y"], viewport)
        dy = min(max(int(round(float(p.get("dy", 100)))), -3000), 3000)
        dx = min(max(int(round(float(p.get("dx", 0)))), -3000), 3000)
        if dx == 0 and dy == 0:
            dy = 100
        out = {"x": x, "y": y, "dy": dy}
        if dx != 0:
            out["dx"] = dx
        return "scroll", out
    if tool == "wait":
        ms = _clamp_ms(p.get("duration_ms", p.get("ms", 100)), lo=1)
        return "wait", {"duration_ms": ms}
    raise ValueError(f"unknown primitive {tool!r}")


def compile_sequence_steps(
    steps: Iterable[Any],
    viewport: tuple[int, int] | None = None,
    max_steps: int = MAX_STEPS,
) -> list[dict[str, Any]]:
    """Compile internal primitive Steps into official GGA API 1.3 ``sequence`` steps.

    In GGA API 1.3, each step in ``sequence.params["steps"]`` is a desired input
    state: ``{"keys": [...], "buttons": [...], "x"?: int, "y"?: int, "duration_ms": int}``.
    Because the harness keeps the last step's state held until a later reply (up to
    10 s watchdog), a release step ``{"keys": [], "buttons": [], "duration_ms": 0}``
    is appended whenever the compiled program ends with nothing held.
    """
    seq: list[dict[str, Any]] = []
    held_keys: list[str] = []
    held_buttons: list[str] = []
    pending_xy: tuple[int, int] | None = None

    def emit_state(
        duration_ms: int,
        keys: list[str] | None = None,
        buttons: list[str] | None = None,
        xy: tuple[int, int] | None = None,
    ) -> None:
        nonlocal pending_xy
        if len(seq) >= max_steps - 1:
            return
        use_xy = xy if xy is not None else pending_xy
        pending_xy = None
        entry: dict[str, Any] = {
            "keys": list(held_keys if keys is None else keys)[:MAX_KEYS],
            "buttons": list(held_buttons if buttons is None else buttons),
            "duration_ms": _clamp_ms(duration_ms, lo=0),
        }
        if use_xy is not None:
            entry["x"], entry["y"] = use_xy
        seq.append(entry)

    for st in steps:
        if len(seq) >= max_steps - 1:
            break
        tool, p = st.tool, st.params
        if tool == "key_down":
            k = normalize_key(p.get("key"))
            if k and k not in held_keys and len(held_keys) < MAX_KEYS:
                held_keys.append(k)
        elif tool == "key_up":
            k = normalize_key(p.get("key"))
            if k and k in held_keys:
                held_keys.remove(k)
        elif tool == "mouse_down":
            btn = _valid_button(p.get("button", "left"))
            if btn not in held_buttons:
                held_buttons.append(btn)
            if "x" in p and "y" in p:
                pending_xy = _clamp_xy(p["x"], p["y"], viewport)
        elif tool == "mouse_up":
            btn = _valid_button(p.get("button", "left"))
            if btn in held_buttons:
                held_buttons.remove(btn)
        elif tool == "wait":
            ms = _clamp_ms(p.get("duration_ms", p.get("ms", 0)), lo=0)
            if ms > 0 or not seq:
                emit_state(ms)
        elif tool == "press_key":
            k = normalize_key(p.get("key"))
            if not k:
                continue
            hold_ms = _clamp_ms(p.get("hold_ms", DEFAULT_PRESS_MS), lo=1)
            if k in held_keys:
                rest = [hk for hk in held_keys if hk != k]
                emit_state(RELEASE_GAP_MS, keys=rest)
                emit_state(hold_ms, keys=held_keys)
                emit_state(RELEASE_GAP_MS, keys=rest)
            else:
                down_keys = (held_keys + [k])[:MAX_KEYS]
                emit_state(hold_ms, keys=down_keys)
                emit_state(RELEASE_GAP_MS, keys=held_keys)
        elif tool == "move":
            xy = _clamp_xy(p["x"], p["y"], viewport)
            emit_state(RELEASE_GAP_MS, xy=xy)
        elif tool == "click":
            xy = _clamp_xy(p["x"], p["y"], viewport)
            btn = _valid_button(p.get("button", "left"))
            down_btns = held_buttons if btn in held_buttons else held_buttons + [btn]
            emit_state(DEFAULT_PRESS_MS, buttons=down_btns, xy=xy)
            emit_state(RELEASE_GAP_MS, buttons=held_buttons)
        elif tool == "drag":
            x0, y0 = _clamp_xy(p.get("x", p.get("x0", 0)), p.get("y", p.get("y0", 0)), viewport)
            x1, y1 = _clamp_xy(p.get("x2", p.get("x1", x0)), p.get("y2", p.get("y1", y0)), viewport)
            btn = _valid_button(p.get("button", "left"))
            down_btns = held_buttons if btn in held_buttons else held_buttons + [btn]
            emit_state(RELEASE_GAP_MS, buttons=held_buttons, xy=(x0, y0))
            emit_state(DEFAULT_PRESS_MS, buttons=down_btns, xy=(x0, y0))
            if (x0, y0) != (x1, y1):
                n = 4
                for i in range(1, n + 1):
                    mx = round(x0 + (x1 - x0) * i / n)
                    my = round(y0 + (y1 - y0) * i / n)
                    emit_state(RELEASE_GAP_MS, buttons=down_btns, xy=(mx, my))
            emit_state(RELEASE_GAP_MS, buttons=held_buttons)
        # Note: `scroll` has no wheel field in GGA `sequence` schema; handled in sequence_action().

    if not seq:
        if held_keys or held_buttons:
            seq.append({"keys": list(held_keys), "buttons": list(held_buttons), "duration_ms": 0})
        return seq

    # Ensure trailing release state when nothing should remain held after the program ends.
    if not held_keys and not held_buttons:
        last = seq[-1]
        if last["keys"] or last["buttons"] or last["duration_ms"] > 0:
            if len(seq) < max_steps:
                seq.append({"keys": [], "buttons": [], "duration_ms": 0})
            else:
                seq[-1] = {"keys": [], "buttons": [], "duration_ms": 0}
    return seq[:max_steps]


def sequence_action(
    steps: Iterable[Any],
    viewport: tuple[int, int] | None = None,
    available: set[str] | None = None,
) -> Any:
    """Build an official GGA API 1.3 action from internal Steps."""
    step_list = list(steps)
    avail = available or set()

    # Single scroll or drag maps directly to the dedicated harness tool (wheel
    # is not representable inside `sequence`, and native `drag` interpolates per frame).
    if len(step_list) == 1 and step_list[0].tool in ("scroll", "drag"):
        tname = step_list[0].tool
        if not avail or tname in avail:
            tool, params = primitive_to_tool(tname, step_list[0].params, viewport=viewport)
            return make_action(tool, **params)

    # If a multi-step program contains a scroll and nothing else compiles, emit the first scroll.
    compiled = compile_sequence_steps(step_list, viewport=viewport)
    if compiled:
        return make_action("sequence", steps=compiled)

    for st in step_list:
        if st.tool == "scroll" and (not avail or "scroll" in avail):
            tool, params = primitive_to_tool("scroll", st.params, viewport=viewport)
            return make_action(tool, **params)

    return noop_action(avail)


def noop_action(available: set[str] | None = None) -> Any:
    """An action that leaves currently running inputs untouched."""
    avail = available or set()
    if not avail or "skip" in avail:
        return make_action("skip")
    return make_action("wait", duration_ms=100)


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
    history: list
    info: dict
    last_action: Any
    elapsed_s: float | None
    held: dict = field(default_factory=dict)
    program_left_s: float = 0.0
    frame: int | None = None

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
        if "width" in self.info and "height" in self.info:
            return int(self.info["width"]), int(self.info["height"])
        vp = self.info.get("viewport")
        if isinstance(vp, dict) and "width" in vp:
            return int(vp["width"]), int(vp["height"])
        if isinstance(vp, (list, tuple)) and len(vp) == 2:
            return int(vp[0]), int(vp[1])
        return None

    @property
    def game_key(self) -> str:
        if self.game_id:  # only exposed for the 4 published sample games
            return self.game_id
        h = hashlib.sha1((self.description + "\x00" + self.controls).encode()).hexdigest()
        return h[:12]

    @property
    def restarted(self) -> bool:
        """True if the harness reloaded/relaunched the current game from its start."""
        if not isinstance(self.last_action, dict):
            return False
        return any(
            isinstance(d, dict) and d.get("code") in RESTART_CODES
            for d in (self.last_action.get("dropped") or ())
        )

    @property
    def notice(self) -> str:
        if isinstance(self.last_action, dict) and self.last_action.get("notice"):
            return str(self.last_action["notice"])
        return ""


def view(obs: Any) -> ObsView:
    info = field_of(obs, "info", {}) or {}
    if not isinstance(info, dict):
        info = dict(getattr(info, "__dict__", {}))
    elapsed = field_of(obs, "elapsed_s")
    if elapsed is None:
        elapsed = info.get("elapsed_s")
    held = field_of(obs, "held", {}) or {}
    if not isinstance(held, dict):
        held = {}
    prog_left = field_of(obs, "program_left_s", 0.0)
    frame = field_of(obs, "frame")
    return ObsView(
        raw=obs,
        image=field_of(obs, "image"),
        frames=list(field_of(obs, "frames", []) or []),
        history=list(field_of(obs, "history", []) or []),
        info=info,
        last_action=field_of(obs, "last_action"),
        elapsed_s=float(elapsed) if elapsed is not None else None,
        held=held,
        program_left_s=float(prog_left) if prog_left is not None else 0.0,
        frame=int(frame) if frame is not None else None,
    )


def is_new_game(prev: ObsView | None, cur: ObsView) -> bool:
    """Official GGA API 1.3 new-game detection across sequential episodes."""
    if prev is None:
        return True
    if cur.game_key != prev.game_key:
        return True
    if prev.elapsed_s is not None and cur.elapsed_s is not None:
        if cur.elapsed_s < prev.elapsed_s:
            return True
        if cur.elapsed_s == prev.elapsed_s and not cur.last_action:
            return True
    return False


def describe_feedback(last_action: Any) -> str:
    if not last_action:
        return ""
    if isinstance(last_action, dict):
        parts: list[str] = []
        tool = last_action.get("tool")
        ok = last_action.get("ok")
        if ok is False:
            parts.append(f"REFUSED {tool}: {last_action.get('error', 'unknown')}")
        elif tool:
            parts.append(f"{tool} ok")
        if last_action.get("dropped"):
            codes = [d.get("code", "?") for d in last_action["dropped"] if isinstance(d, dict)]
            parts.append(f"dropped={codes}")
        if last_action.get("notice"):
            parts.append(f"notice={last_action['notice']}")
        if parts:
            return "; ".join(parts)[:240]
    return str(last_action)[:240]
