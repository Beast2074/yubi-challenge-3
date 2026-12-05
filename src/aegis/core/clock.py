"""Deterministic and wall-clock abstractions.

Invariants:
    - Simulation and strategy code must read time exclusively through `Clock.now_ns()`.
    - `SimClock` is strictly monotonic (never moves backward).
    - `WallClock` is reserved for live-mode observability metadata outside sim logic.
"""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    """Abstract nanosecond clock interface."""

    def now_ns(self) -> int:
        """Return the current timestamp in integer nanoseconds."""


class SimClock:
    """Deterministic simulated clock driven solely by discrete-event progression."""

    def __init__(self, start_ns: int = 0) -> None:
        if start_ns < 0:
            raise ValueError(f"start_ns must be >= 0, got {start_ns}")
        self._now_ns: int = start_ns

    def now_ns(self) -> int:
        """Return the current simulated timestamp in nanoseconds."""
        return self._now_ns

    def advance_to(self, ts_ns: int) -> int:
        """Advance the clock to `ts_ns`; raises if `ts_ns` goes backward."""
        if ts_ns < self._now_ns:
            raise ValueError(f"SimClock cannot move backward: {ts_ns} < {self._now_ns}")
        self._now_ns = ts_ns
        return self._now_ns

    def advance_by(self, delta_ns: int) -> int:
        """Advance the clock forward by `delta_ns >= 0` nanoseconds."""
        if delta_ns < 0:
            raise ValueError(f"delta_ns must be >= 0, got {delta_ns}")
        self._now_ns += delta_ns
        return self._now_ns


class WallClock:
    """System wall-clock provider for live-mode logging outside simulation logic."""

    def now_ns(self) -> int:
        """Return current UTC epoch time in nanoseconds."""
        return time.time_ns()
