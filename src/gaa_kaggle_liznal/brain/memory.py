"""Per-game and cross-game memory shared by actor and coach threads."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field


@dataclass
class CoachAdvice:
    genre: str = ""
    goal: str = ""
    controls: str = ""
    progress: str = "unknown"
    strategy: str = ""
    avoid: str = ""
    lesson: str = ""
    score: str = ""
    mode: str = "live"

    def as_prompt(self) -> str:
        parts = [
            ("Genre", self.genre), ("Goal", self.goal), ("Score", self.score),
            ("Controls learned", self.controls), ("Progress", self.progress),
            ("Strategy", self.strategy), ("Avoid", self.avoid),
        ]
        return "\n".join(f"{k}: {v}" for k, v in parts if v and v != "unknown")


@dataclass(frozen=True)
class GameSnapshot:
    episode: int
    game_key: str
    description: str
    controls: str
    advice: CoachAdvice | None
    recent_programs: tuple[str, ...]
    last_feedback: str
    elapsed_s: float | None
    remaining_s: float | None
    cross_lessons: str
    coach_history: tuple[tuple[str, str], ...] = field(default=())
    score_history: tuple[tuple[float, str], ...] = field(default=())


class GameMemory:
    def __init__(self, episode: int, game_key: str, description: str, controls: str, cross_lessons: str):
        self.episode = episode
        self.game_key = game_key
        self.description = description
        self.controls = controls
        self.cross_lessons = cross_lessons
        self._lock = threading.Lock()
        self._advice: CoachAdvice | None = None
        self._recent: deque[str] = deque(maxlen=6)
        self._feedback = ""
        self._elapsed: float | None = None
        self._remaining: float | None = None
        self._coach_history: deque[tuple[str, str]] = deque(maxlen=12)
        self._score_history: deque[tuple[float, str]] = deque(maxlen=12)

    def set_advice(self, adv: CoachAdvice) -> None:
        with self._lock:
            self._advice = adv
            if adv.score:
                t = self._elapsed if self._elapsed is not None else 0.0
                if not self._score_history or self._score_history[-1][1] != adv.score:
                    self._score_history.append((t, adv.score))

    def add_program(self, summary: str) -> None:
        with self._lock:
            self._recent.append(summary)

    def annotate_last_program(self, effect: str) -> None:
        with self._lock:
            if self._recent and " => " not in self._recent[-1]:
                self._recent[-1] = f"{self._recent[-1]} => {effect}"

    def set_feedback(self, fb: str) -> None:
        with self._lock:
            self._feedback = fb

    def set_clock(self, elapsed: float | None, remaining: float | None) -> None:
        with self._lock:
            self._elapsed, self._remaining = elapsed, remaining

    def add_coach_turn(self, user_text: str, reply: str, max_turns: int) -> None:
        with self._lock:
            self._coach_history.append((user_text, reply))
            if len(self._coach_history) > max_turns:
                keep = max(2, min(4, max_turns // 2))
                kept = list(self._coach_history)[-keep:]
                self._coach_history.clear()
                self._coach_history.extend(kept)

    def snapshot(self) -> GameSnapshot:
        with self._lock:
            return GameSnapshot(
                episode=self.episode,
                game_key=self.game_key,
                description=self.description,
                controls=self.controls,
                advice=self._advice,
                recent_programs=tuple(self._recent),
                last_feedback=self._feedback,
                elapsed_s=self._elapsed,
                remaining_s=self._remaining,
                cross_lessons=self.cross_lessons,
                coach_history=tuple(self._coach_history),
                score_history=tuple(self._score_history),
            )


class CrossGameMemory:
    """Reusable lessons carried across the 32 sequential games."""

    def __init__(self, max_items: int = 24):
        self._lock = threading.Lock()
        self._lessons: deque[tuple[str, str]] = deque(maxlen=max_items)

    def add(self, genre: str, lesson: str) -> None:
        lesson = lesson.strip()
        if not lesson:
            return
        with self._lock:
            if all(lesson != l for _, l in self._lessons):
                self._lessons.append((genre.strip() or "?", lesson[:200]))

    def render(self, max_items: int = 6) -> str:
        with self._lock:
            items = list(self._lessons)[-max_items:]
        return "\n".join(f"- [{g}] {l}" for g, l in items)
