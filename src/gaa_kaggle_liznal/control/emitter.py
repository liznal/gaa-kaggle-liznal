"""Turn started programs into harness actions."""

from __future__ import annotations

from collections import deque
from typing import Any

from .. import protocol
from .program import Program, Step


class ActionEmitter:
    """Primary path: one `sequence` action per started program, `skip` otherwise.

    Degraded path (no `sequence` tool): replay the program one primitive per
    decision tick using wall-clock due times. Coarse, but keeps us alive.
    """

    def __init__(self, use_sequence: bool = True):
        self.use_sequence = use_sequence
        self.reset()

    def reset(self) -> None:
        self._queue: deque[tuple[float, Step]] = deque()

    def emit(
        self,
        started: Program | None,
        now: float,
        available: set[str],
        viewport: tuple[int, int] | None = None,
    ) -> Any:
        seq_ok = self.use_sequence and (not available or "sequence" in available)
        if started is not None:
            if seq_ok:
                self._queue.clear()
                return protocol.sequence_action(started.steps, viewport=viewport, available=available)
            self._queue.clear()
            t = now
            for st in started.steps:
                if st.tool != "wait":
                    self._queue.append((t, st))
                t += st.duration_s
        if self._queue and self._queue[0][0] <= now:
            _, st = self._queue.popleft()
            tool, params = protocol.primitive_to_tool(st.tool, st.params, viewport=viewport)
            return protocol.make_action(tool, **params)
        return protocol.noop_action(available)
