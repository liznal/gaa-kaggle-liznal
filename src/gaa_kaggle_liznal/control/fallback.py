"""Game-agnostic fallback programs (used before the actor replies or when it fails).

0 points == "doing nothing", so any sensible input beats idling.
"""

from __future__ import annotations

import random
import re

from ..perception.crop import Box
from .program import Program, Step, click, hold, press, wait

_KEY_PATTERNS: list[tuple[str, list[str]]] = [
    (r"arrow|←|→|↑|↓|direction|cursor key", ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]),
    (r"\bwasd\b|\bw\s*/\s*a\s*/\s*s\s*/\s*d\b", ["w", "a", "s", "d"]),
    (r"\bspace", ["Space"]),
    (r"\benter\b|\breturn\b", ["Enter"]),
    (r"\bshift\b", ["Shift"]),
]
_MOUSE_RE = re.compile(r"mouse|click|tap|drag|touch|aim|cursor", re.I)


def extract_keys(text: str) -> list[str]:
    t = text.lower()
    keys: list[str] = []
    for pat, ks in _KEY_PATTERNS:
        if re.search(pat, t):
            keys += ks
    # single letter/digit keys: "press Z", "key x", "Z to shoot"
    for m in re.finditer(r"(?:press|key|hit)\s+['\"]?([a-z0-9])['\"]?\b", t):
        keys.append(m.group(1))
    for m in re.finditer(r"\b([a-z0-9])\s*(?:=|:|to\s)", t):
        keys.append(m.group(1))
    return list(dict.fromkeys(keys))


def mentions_mouse(text: str) -> bool:
    return bool(_MOUSE_RE.search(text))


_MOVE = {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "w", "a", "s", "d"}


class FallbackPolicy:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.keys: list[str] = []
        self.mouse = True

    def reset(self, controls: str, description: str) -> None:
        text = f"{controls}\n{description}"
        self.keys = extract_keys(text)
        self.mouse = mentions_mouse(text) or not self.keys

    @staticmethod
    def _vp(x: float, y: float, scale: tuple[float, float]) -> tuple[int, int]:
        return round(x * scale[0]), round(y * scale[1])

    def startup(self, crop: Box, scale: tuple[float, float], episode: int) -> Program:
        """Dismiss title screens: click centre, then Enter / Space."""
        cx, cy = self._vp(*crop.center(), scale)
        steps: list[Step] = [click(cx, cy), wait(250), press("Enter"), wait(250)]
        if "Space" in self.keys or not self.keys:
            steps += [press("Space"), wait(250)]
        return Program(steps, source="fallback", episode=episode, note="startup")

    def explore(
        self, crop: Box, scale: tuple[float, float], episode: int, urgent: bool = False
    ) -> Program:
        rng = self.rng
        steps: list[Step] = []
        moves = [k for k in self.keys if k in _MOVE]
        actions = [k for k in self.keys if k not in _MOVE]
        if moves:
            steps += hold([rng.choice(moves)], rng.randint(250, 700))
        if actions and rng.random() < 0.6:
            steps += [press(rng.choice(actions)), wait(100)]
        if self.mouse and (not steps or rng.random() < 0.5):
            x = rng.uniform(crop.x0 + 0.1 * crop.w, crop.x1 - 0.1 * crop.w)
            y = rng.uniform(crop.y0 + 0.1 * crop.h, crop.y1 - 0.1 * crop.h)
            steps += [click(*self._vp(x, y, scale)), wait(200)]
        if not steps:
            steps = [press("Space"), wait(200)]
        return Program(steps, source="fallback", episode=episode, urgent=urgent, note="explore")
