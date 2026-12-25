"""Sandboxed pure-Python pixel Micro-Controller synthesized at runtime by ThinkingCoach.

For fast real-time games (dodgers, shooters, racers, paddle/ball, 2048-merge, runners),
even a 500ms VLM Actor is ~10x slower than human reflexes. ThinkingCoach can optionally
emit a small `def act(state): ...` function operating on generic normalized (0-1000) color
and motion blobs; it is AST-validated, trialed on recent frames before activation, budget-
limited per tick, and auto-stopped on any error, scene jump, or freeze.
"""

from __future__ import annotations

import ast
import math
import re
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from PIL import Image

from ..perception.crop import Box

try:  # Fast C-backed connected components when SciPy is present (Kaggle has SciPy)
    from scipy.ndimage import label as _scipy_label  # type: ignore
except Exception:  # noqa: BLE001
    _scipy_label = None

CTL_MAX_SIDE = 160
CTL_MAX_LINES = 3500
CTL_MAX_MS = 25.0

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len,
    "list": list, "max": max, "min": min, "range": range, "round": round,
    "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "True": True, "False": False, "None": None,
}


@dataclass(frozen=True)
class Blob:
    x: float
    y: float
    w: float
    h: float
    n: int
    x0: float
    y0: float
    x1: float
    y1: float
    r: int = 0
    g: int = 0
    b: int = 0

    @property
    def rgb(self) -> tuple[int, int, int]:
        return (self.r, self.g, self.b)

    def __getitem__(self, k: str) -> Any:
        return getattr(self, k)


def ctl_view(frame: Image.Image, crop: Box | None = None, max_side: int = CTL_MAX_SIDE) -> np.ndarray:
    """Cropped RGB uint8 view (<= max_side px) preserving crisp pixel colors via NEAREST."""
    img = frame.crop(crop.as_tuple()) if crop is not None else frame
    w, h = img.size
    long_side = max(w, h)
    if long_side > max_side:
        s = max_side / long_side
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.NEAREST)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    if _scipy_label is not None:
        labeled, n = _scipy_label(mask)
        return labeled, int(n)
    # Pure-Python 4-connected BFS fallback for environments without SciPy (fast on <=160x120)
    H, W = mask.shape
    labeled = np.zeros((H, W), dtype=np.int32)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return labeled, 0
    cid = 0
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if labeled[sy, sx] != 0:
            continue
        cid += 1
        q = deque([(sy, sx)])
        labeled[sy, sx] = cid
        while q:
            y, x = q.popleft()
            if y > 0 and mask[y - 1, x] and labeled[y - 1, x] == 0:
                labeled[y - 1, x] = cid
                q.append((y - 1, x))
            if y + 1 < H and mask[y + 1, x] and labeled[y + 1, x] == 0:
                labeled[y + 1, x] = cid
                q.append((y + 1, x))
            if x > 0 and mask[y, x - 1] and labeled[y, x - 1] == 0:
                labeled[y, x - 1] = cid
                q.append((y, x - 1))
            if x + 1 < W and mask[y, x + 1] and labeled[y, x + 1] == 0:
                labeled[y, x + 1] = cid
                q.append((y, x + 1))
    return labeled, cid


def find_blobs(
    mask: np.ndarray, img: np.ndarray | None = None, *, limit: int = 32, min_n: int = 2
) -> list[Blob]:
    """Extract connected components of a boolean mask as 0-1000 normalized Blobs."""
    if mask.ndim != 2 or not mask.any():
        return []
    H, W = mask.shape
    labeled, n_comp = _label_components(mask)
    if n_comp == 0:
        return []
    counts = np.bincount(labeled.ravel())
    valid_ids = np.nonzero(counts[1:] >= min_n)[0] + 1
    if len(valid_ids) == 0:
        return []
    # Sort largest first, keep up to `limit`
    order = valid_ids[np.argsort(-counts[valid_ids])[:limit]]
    sx = 1000.0 / max(1, W)
    sy = 1000.0 / max(1, H)
    out: list[Blob] = []
    for cid in order.tolist():
        ys, xs = np.nonzero(labeled == cid)
        cnt = int(len(xs))
        x0, x1 = float(xs.min()) * sx, float(xs.max() + 1) * sx
        y0, y1 = float(ys.min()) * sy, float(ys.max() + 1) * sy
        cx, cy = float(xs.mean() + 0.5) * sx, float(ys.mean() + 0.5) * sy
        r = g = b = 0
        if img is not None:
            rgb = img[ys, xs].mean(axis=0)
            r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
        out.append(
            Blob(
                x=round(cx, 1), y=round(cy, 1), w=round(x1 - x0, 1), h=round(y1 - y0, 1),
                n=cnt, x0=round(x0, 1), y0=round(y0, 1), x1=round(x1, 1), y1=round(y1, 1),
                r=r, g=g, b=b,
            )
        )
    return out


def describe_palette(cur: np.ndarray, prev: np.ndarray | None = None, k: int = 7) -> str:
    """Compact RGB palette & motion-blob summary in 0-1000 coords so Coach doesn't guess RGBs."""
    H, W, _ = cur.shape
    # Coarse 24-step color quantization
    q = (cur // 24).astype(np.int32)
    keys = q[..., 0] * 144 + q[..., 1] * 12 + q[..., 2]
    vals, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)
    total = max(1, H * W)
    bg_key = int(vals[order[0]])
    bg_mask = keys == bg_key
    bg_rgb = tuple(int(v) for v in cur[bg_mask].mean(axis=0))

    sx, sy = 1000.0 / max(1, W), 1000.0 / max(1, H)
    items: list[str] = []
    for idx in order[1:]:
        cnt = int(counts[idx])
        if cnt < 3 or cnt > 0.65 * total:
            continue
        m = keys == vals[idx]
        ys, xs = np.nonzero(m)
        rgb = cur[ys, xs].mean(axis=0)
        cx, cy = int(round((xs.mean() + 0.5) * sx)), int(round((ys.mean() + 0.5) * sy))
        items.append(f"rgb({int(rgb[0])},{int(rgb[1])},{int(rgb[2])})@({cx},{cy}) n={cnt}")
        if len(items) >= k:
            break

    lines = [f"PALETTE (0-1000 coords, bg~rgb{bg_rgb}): " + ("; ".join(items) if items else "(uniform)")]
    if prev is not None and prev.shape == cur.shape:
        mm = np.abs(cur.astype(np.int16) - prev.astype(np.int16)).max(axis=2) > 28
        if 0.0005 <= float(mm.mean()) <= 0.45:
            mblobs = find_blobs(mm, cur, limit=5, min_n=2)
            if mblobs:
                ms = "; ".join(f"rgb({b.r},{b.g},{b.b})@({int(b.x)},{int(b.y)})" for b in mblobs)
                lines.append(f"MOVING BLOBS: {ms}")
    return "\n".join(lines)


class CtlState:
    """Generic pixel-level state passed to `act(state)` on every controller tick."""

    def __init__(
        self,
        cur: np.ndarray,
        prev: np.ndarray | None,
        mem: dict[str, Any],
        t: float,
        n: int,
        last: Any = None,
    ):
        self.cur = cur
        self.prev = prev
        self.mem = mem
        self.t = float(t)
        self.n = int(n)
        self.last = last
        self._cache: dict[tuple, list[Blob]] = {}

    def find(self, rgb: tuple[int, int, int] | list[int], tol: int = 42, min_n: int = 2, limit: int = 32) -> list[Blob]:
        r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
        key = ("find", r, g, b, int(tol), int(min_n), int(limit))
        if key not in self._cache:
            c = self.cur.astype(np.int16)
            mask = (np.abs(c[..., 0] - r) <= tol) & (np.abs(c[..., 1] - g) <= tol) & (np.abs(c[..., 2] - b) <= tol)
            self._cache[key] = find_blobs(mask, self.cur, limit=limit, min_n=min_n)
        return self._cache[key]

    def moving(self, tol: int = 28, min_n: int = 2, limit: int = 24) -> list[Blob]:
        if self.prev is None or self.prev.shape != self.cur.shape:
            return []
        key = ("moving", int(tol), int(min_n), int(limit))
        if key not in self._cache:
            mask = np.abs(self.cur.astype(np.int16) - self.prev.astype(np.int16)).max(axis=2) > tol
            self._cache[key] = find_blobs(mask, self.cur, limit=limit, min_n=min_n)
        return self._cache[key]

    def pixel(self, x: float, y: float) -> tuple[int, int, int]:
        H, W, _ = self.cur.shape
        ix = min(max(int(round(float(x) / 1000.0 * (W - 1))), 0), W - 1)
        iy = min(max(int(round(float(y) / 1000.0 * (H - 1))), 0), H - 1)
        p = self.cur[iy, ix]
        return (int(p[0]), int(p[1]), int(p[2]))

    @staticmethod
    def _xy(a: Any) -> tuple[float, float]:
        if isinstance(a, Blob):
            return a.x, a.y
        if isinstance(a, (tuple, list)) and len(a) >= 2:
            return float(a[0]), float(a[1])
        return float(a["x"]), float(a["y"])

    def dist(self, a: Any, b: Any) -> float:
        ax, ay = self._xy(a)
        bx, by = self._xy(b)
        return math.hypot(ax - bx, ay - by)

    def nearest(self, blobs: list[Blob], x: Any, y: float | None = None) -> Blob | None:
        if not blobs:
            return None
        tx, ty = self._xy(x) if y is None else (float(x), float(y))
        return min(blobs, key=lambda b: (b.x - tx) ** 2 + (b.y - ty) ** 2)

    @staticmethod
    def in_rect(blobs: list[Blob], x0: float, y0: float, x1: float, y1: float) -> list[Blob]:
        return [b for b in blobs if x0 <= b.x <= x1 and y0 <= b.y <= y1]


class _LineBudgetExceeded(RuntimeError):
    pass


def _run_limited(fn: Callable[[CtlState], Any], state: CtlState, max_lines: int = CTL_MAX_LINES) -> Any:
    count = 0
    t0 = time.monotonic()

    def tracer(frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code.co_filename != "<micro_ctl>":
            return None
        nonlocal count
        if event == "line":
            count += 1
            if count > max_lines:
                raise _LineBudgetExceeded(f"controller exceeded {max_lines} executed lines")
            if count % 128 == 0 and (time.monotonic() - t0) * 1000.0 > CTL_MAX_MS:
                raise _LineBudgetExceeded(f"controller exceeded {CTL_MAX_MS:.0f}ms budget")
        return tracer

    old_trace = sys.gettrace()
    sys.settrace(tracer)
    try:
        return fn(state)
    finally:
        sys.settrace(old_trace)


def extract_code(raw: str) -> str | None:
    """Extract Python source from a markdown code fence or raw 'def act(...)' string."""
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if s.lower() in ("", "none", "keep", "null", "false"):
        return None
    m = _CODE_BLOCK_RE.search(s)
    if m:
        s = m.group(1).strip()
    if "def act(" not in s:
        return None
    return s


def _validate_ast(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await)):
            raise ValueError(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"disallowed private/dunder attribute: {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"disallowed dunder name: {node.id}")


def compile_controller(src: str) -> Callable[[CtlState], Any]:
    """AST-validate and compile `def act(state): ...` in a restricted namespace."""
    tree = ast.parse(src, mode="exec")
    _validate_ast(tree)
    ns: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS, "math": math}
    code = compile(tree, "<micro_ctl>", "exec")
    exec(code, ns)  # noqa: S102 - AST-validated restricted sandbox
    fn = ns.get("act")
    if not callable(fn):
        raise ValueError("controller source must define callable `act(state)`")
    return fn


def normalize_controller_output(out: Any) -> dict[str, Any] | None:
    """Convert `act(state)` return value into a dict accepted by `parse_program`."""
    if out is None:
        return None
    if isinstance(out, dict):
        if "program" in out or "actions" in out or "act" in out:
            return out
        if "op" in out or "type" in out or "action" in out:
            return {"program": [out]}
        return None
    if isinstance(out, (list, tuple)) and out and all(isinstance(x, dict) for x in out):
        return {"program": list(out)}
    return None


class MicroController:
    """Managed runtime wrapper around a compiled `act(state)` controller."""

    def __init__(self, fn: Callable[[CtlState], Any], src: str, episode: int, started_at: float):
        self.fn = fn
        self.src = src
        self.episode = episode
        self.started_at = started_at
        self.mem: dict[str, Any] = {}
        self.n = 0
        self.last: Any = None
        self.empty_streak = 0
        self.frozen_streak = 0
        self.active = True
        self.stop_reason = ""

    def step(self, cur: np.ndarray, prev: np.ndarray | None, elapsed_s: float) -> tuple[dict[str, Any] | None, str | None]:
        """Run one tick. Returns (parsed_program_dict_or_None, error_str_or_None)."""
        if not self.active:
            return None, self.stop_reason or "inactive"
        state = CtlState(cur=cur, prev=prev, mem=self.mem, t=elapsed_s, n=self.n, last=self.last)
        try:
            raw = _run_limited(self.fn, state)
        except Exception as e:  # noqa: BLE001
            self.stop(f"runtime error: {type(e).__name__}: {str(e)[:120]}")
            return None, self.stop_reason
        self.n += 1
        norm = normalize_controller_output(raw)
        if norm is None:
            self.empty_streak += 1
            if self.empty_streak >= 4:
                self.stop("returned empty/invalid output 4x in a row")
                return None, self.stop_reason
            return None, None
        self.empty_streak = 0
        self.last = raw
        return norm, None

    def stop(self, reason: str) -> None:
        self.active = False
        self.stop_reason = reason

    def status(self, elapsed_s: float) -> str:
        age = max(0.0, elapsed_s - self.started_at)
        if self.active:
            return f"CONTROLLER ACTIVE ({self.n} ticks over {age:.1f}s). Reply code='keep' to keep running, code='none' to stop, or supply improved code."
        return f"CONTROLLER STOPPED after {self.n} ticks ({self.stop_reason})."


def trial_controller(
    src: str, samples: list[tuple[float, np.ndarray]], episode: int, started_at: float
) -> tuple[MicroController | None, str | None]:
    """Compile and dry-run controller on recent sample views before live activation."""
    try:
        fn = compile_controller(src)
    except Exception as e:  # noqa: BLE001
        return None, f"compile error: {type(e).__name__}: {str(e)[:120]}"

    if not samples:
        return MicroController(fn, src, episode, started_at), None

    test_mem: dict[str, Any] = {}
    valid_hits = 0
    prev: np.ndarray | None = None
    for i, (el, view) in enumerate(samples[-4:]):
        st = CtlState(cur=view, prev=prev, mem=test_mem, t=el, n=i, last=None)
        try:
            raw = _run_limited(fn, st)
        except Exception as e:  # noqa: BLE001
            return None, f"trial error on frame {i}: {type(e).__name__}: {str(e)[:120]}"
        if normalize_controller_output(raw) is not None:
            valid_hits += 1
        prev = view
    if valid_hits == 0:
        return None, "trial produced no valid op list/dict on recent frames"
    return MicroController(fn, src, episode, started_at), None
