"""Tolerant parsing of model replies into programs / advice."""

from __future__ import annotations

import json
import re
from typing import Any

from ..control import program as P
from ..perception.view import ModelView
from ..protocol import normalize_key
from .memory import CoachAdvice

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _balanced_slice(text: str, start: int, open_ch: str, close_ch: str) -> str | None:
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def extract_json(text: str) -> dict | None:
    """First balanced {...} object (or bare [...] op array wrapped as {'program': ...})."""
    if not text:
        return None
    text = _THINK_RE.sub("", text)
    # Check bare JSON list of ops before falling back to inner object slices (e.g. '[{"op":"click",...}]')
    first_brace = text.find("{")
    first_brack = text.find("[")
    if first_brack != -1 and (first_brace == -1 or first_brack < first_brace):
        chunk = _balanced_slice(text, first_brack, "[", "]")
        if chunk:
            for cand in (chunk, _TRAILING_COMMA_RE.sub(r"\1", chunk)):
                try:
                    arr = json.loads(cand)
                    if isinstance(arr, list) and arr and all(isinstance(x, dict) for x in arr):
                        return {"program": arr}
                except json.JSONDecodeError:
                    pass
    start = first_brace
    while start != -1:
        chunk = _balanced_slice(text, start, "{", "}")
        if chunk:
            for cand in (chunk, _TRAILING_COMMA_RE.sub(r"\1", chunk)):
                try:
                    obj = json.loads(cand)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
        start = text.find("{", start + 1)
    return None


def _point(val: Any, mv: ModelView) -> tuple[int, int] | None:
    try:
        if isinstance(val, str):
            return mv.cell_to_viewport(val)
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            return mv.norm_to_viewport(float(val[0]), float(val[1]))
        if isinstance(val, dict):
            if "cell" in val:
                return mv.cell_to_viewport(str(val["cell"]))
            if "x" in val and "y" in val:
                return mv.norm_to_viewport(float(val["x"]), float(val["y"]))
    except (ValueError, TypeError):
        return None
    return None


def _op_point(op: dict, mv: ModelView) -> tuple[int, int] | None:
    for k in ("cell", "pos", "at", "point", "target"):
        if k in op:
            return _point(op[k], mv)
    if "x" in op and "y" in op:
        return _point({"x": op["x"], "y": op["y"]}, mv)
    return None


def _ms(op: dict, default: float, lo: float, hi: float) -> float:
    try:
        v = float(op.get("ms", op.get("duration_ms", default)))
    except (TypeError, ValueError):
        v = default
    return min(max(v, lo), hi)


def _repeat_count(op: dict, default: int = 1, hi: int = 12) -> int:
    try:
        v = int(op.get("n", op.get("count", op.get("times", default))))
    except (TypeError, ValueError):
        v = default
    return min(max(v, 1), hi)


def _keys(op: dict) -> list[str]:
    raw = op.get("keys", op.get("key"))
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raw = [raw]
    return [k for k in (normalize_key(x) for x in raw) if k]


_CLICK_BUTTON_BY_OP = {
    "click": None,
    "left_click": "left",
    "click_left": "left",
    "lmb": "left",
    "right_click": "right",
    "click_right": "right",
    "rmb": "right",
    "middle_click": "middle",
    "double_click": "left",
    "dblclick": "left",
}


def parse_program(obj: dict, mv: ModelView, *, max_hold_ms: float = 1500) -> list[P.Step]:
    ops = obj.get("program") or obj.get("actions") or obj.get("act") or []
    if isinstance(ops, dict):
        ops = [ops]
    steps: list[P.Step] = []
    for op in ops[:64]:
        if not isinstance(op, dict):
            continue
        name = str(op.get("op") or op.get("type") or op.get("action") or "").lower().strip()
        if name in ("press", "tap", "press_key", "key"):
            ks = _keys(op)
            if not ks:
                continue
            n = _repeat_count(op, 1)
            gap = min(max(float(op.get("gap_ms", 180)), 40.0), 1000.0) if n > 1 else 0.0
            for i in range(n):
                steps += [P.press(k) for k in ks]
                if i + 1 < n and gap > 0:
                    steps.append(P.wait(gap))
        elif name in ("hold", "hold_keys", "hold_mouse"):
            btn = str(op["button"]).lower() if op.get("button") else ("left" if name == "hold_mouse" else None)
            pt = _op_point(op, mv)
            steps += P.hold(_keys(op), _ms(op, 400, 50, max_hold_ms), button=btn, pos=pt)
        elif name in ("down", "key_down", "keydown"):
            steps += [P.key_down(k) for k in _keys(op)]
        elif name in ("up", "key_up", "keyup", "release"):
            steps += [P.key_up(k) for k in _keys(op)]
        elif name in _CLICK_BUTTON_BY_OP:
            pt = _op_point(op, mv)
            if pt:
                btn = _CLICK_BUTTON_BY_OP[name] or str(op.get("button", "left")).lower()
                default_n = 2 if name in ("double_click", "dblclick") else 1
                n = _repeat_count(op, default_n)
                gap = min(max(float(op.get("gap_ms", 80)), 30.0), 1000.0) if n > 1 else 0.0
                for i in range(n):
                    steps.append(P.click(*pt, button=btn))
                    if i + 1 < n and gap > 0:
                        steps.append(P.wait(gap))
        elif name in ("move", "mouse_move", "hover"):
            pt = _op_point(op, mv)
            if pt:
                steps.append(P.move(*pt))
        elif name == "drag":
            a = _point(op.get("from"), mv) or (
                _point({"x": op["x"], "y": op["y"]}, mv) if "x" in op and "y" in op else None
            )
            b = _point(op.get("to"), mv) or (
                _point({"x": op["x2"], "y": op["y2"]}, mv) if "x2" in op and "y2" in op else None
            )
            if a and b:
                steps.append(P.drag(*a, *b))
        elif name == "scroll":
            pt = _op_point(op, mv) or mv.img_to_viewport(mv.image.width / 2, mv.image.height / 2)
            try:
                dy = int(op.get("dy", op.get("amount", 100)))
            except (TypeError, ValueError):
                dy = 100
            steps.append(P.scroll(*pt, dy))
        elif name in ("wait", "sleep", "noop"):
            steps.append(P.wait(_ms(op, 200, 0, 2000)))
    return steps


def has_mouse_step(steps: list[P.Step]) -> bool:
    return any(s.tool in ("click", "drag", "mouse_down") for s in steps)


def parse_advice(obj: dict) -> CoachAdvice:
    def g(k: str) -> str:
        v = obj.get(k, "")
        if isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False)
        return str(v)[:400]

    raw_mode = g("mode").strip().lower()
    mode = "turns" if raw_mode.startswith("turn") else "live"
    score = g("score").strip()[:32]
    if score in ("?", "unknown", "none", "n/a"):
        score = ""
    return CoachAdvice(
        genre=g("genre"), goal=g("goal"), controls=g("controls"), progress=g("progress") or "unknown",
        strategy=g("strategy"), avoid=g("avoid"), lesson=g("lesson"), score=score, mode=mode,
    )
