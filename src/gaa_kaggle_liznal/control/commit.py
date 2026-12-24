"""Program commit window.

The actor replies every ~0.4s. Replacing the running program on every reply
means compound actions ("run, then jump") never finish and the agent jitters.
A running program is therefore protected for ``min(commit_window_s, duration)``;
newer plans wait in a single "latest wins" slot. Urgent plans may preempt after
``min_commit_s``. On preemption, keys still held by the old program are
released first so nothing gets stuck.
"""

from __future__ import annotations

from dataclasses import replace

from .program import Program, key_up


class CommitWindow:
    def __init__(
        self, commit_window_s: float = 1.5, min_commit_s: float = 0.3, max_staleness_s: float = 1.2
    ):
        self.commit_window_s = commit_window_s
        self.min_commit_s = min_commit_s
        self.max_staleness_s = max_staleness_s
        self.reset()

    def reset(self) -> None:
        self.current: Program | None = None
        self.started_at = 0.0
        self.pending: Program | None = None
        self._lock_broken = False
        self.stats = {"started": 0, "preempted": 0, "superseded": 0, "stale": 0}

    def break_commit(self) -> None:
        """Allow the next fresh program to start immediately (e.g. after death/level transition)."""
        self._lock_broken = True

    # -- queries ---------------------------------------------------------
    def running(self, now: float) -> bool:
        return self.current is not None and (now - self.started_at) < self.current.duration_s

    @property
    def has_pending(self) -> bool:
        return self.pending is not None

    # -- updates ---------------------------------------------------------
    def offer(self, prog: Program) -> None:
        if self.pending is not None:
            if prog.created_at < self.pending.created_at:
                return
            self.stats["superseded"] += 1
        self.pending = prog

    def tick(self, now: float) -> Program | None:
        """Return a program to start *now*, or None to let the current one run."""
        p = self.pending
        if p is None:
            return None
        if p.frame_ts is not None and now - p.frame_ts > self.max_staleness_s:
            self.pending = None
            self.stats["stale"] += 1
            return None
        if not self.running(now) or self._lock_broken:
            return self._start(p, now)
        lock = min(self.commit_window_s, self.current.commit_duration_s)  # type: ignore[union-attr]
        if p.urgent:
            lock = min(lock, self.min_commit_s)
        if now - self.started_at >= lock:
            return self._start(p, now)
        return None

    def _start(self, p: Program, now: float) -> Program:
        if self.running(now):
            held = self.current.keys_down_at(now - self.started_at)  # type: ignore[union-attr]
            keep = p.leading_key_downs()
            releases = [key_up(k) for k in held if k not in keep]
            if releases:
                p = replace(p, steps=releases + p.steps)
            self.stats["preempted"] += 1
        self.current, self.started_at, self.pending = p, now, None
        self._lock_broken = False
        self.stats["started"] += 1
        return p
