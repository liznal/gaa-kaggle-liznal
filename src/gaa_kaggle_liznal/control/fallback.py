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


_DANGEROUS_KEY_CTX = re.compile(
    r"\b(?:restart|reset|quit|exit|mute|unmute|pause|menu|reload|retry|prestige|"
    r"play\s+again|try\s+again|start\s+over|new\s+game)\b",
    re.I,
)


def extract_keys(text: str) -> list[str]:
    t = text.lower()
    keys: list[str] = []
    for pat, ks in _KEY_PATTERNS:
        if re.search(pat, t):
            keys += ks
    # single letter/digit keys: "press Z", "key x", "Z to shoot" (skip restart/quit/pause/mute keys)
    for pat in (r"(?:press|key|hit)\s+['\"]?([a-z0-9])['\"]?\b", r"\b([a-z0-9])\s*(?:=|:|to\s)"):
        for m in re.finditer(pat, t):
            ctx = t[max(0, m.start() - 36) : min(len(t), m.end() + 36)]
            if _DANGEROUS_KEY_CTX.search(ctx):
                continue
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
        self._click_start = bool(re.search(r"click\s+(?:the\s+)?(?:play|start|begin|ok|continue)", controls, re.I))
        self._key_start = bool(re.search(r"press\s+(?:any\s+key|space|enter|return|a\s+key)", controls, re.I))

    @staticmethod
    def _vp(x: float, y: float, scale: tuple[float, float]) -> tuple[int, int]:
        return round(x * scale[0]), round(y * scale[1])

    def startup(self, crop: Box, scale: tuple[float, float], episode: int) -> Program | None:
        """Dismiss keyboard title screens immediately; defer click-button menus to the VLM."""
        if self._click_start and not self._key_start:
            return None  # Let the VLM locate & click the exact PLAY/START button on turn 1
        steps: list[Step] = []
        if "Space" in self.keys or self._key_start:
            steps += [press("Space"), wait(200)]
        if "Enter" in self.keys or not steps:
            steps += [press("Enter"), wait(200)]
        if not self._key_start and self.mouse:
            cx, cy = self._vp(*crop.center(), scale)
            steps = [click(cx, cy), wait(200)] + steps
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
