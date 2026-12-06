"""Monotonic wall-clock budget tracker reserving finalize headroom (§6.2)."""

from __future__ import annotations

import time
from collections.abc import Callable


class BudgetExhaustedError(RuntimeError):
    """Raised when remaining wall-clock budget falls below finalize_s."""


class Budget:
    """Monotonic wall-clock budget(t0, limit_s) with finalize_s reserve."""

    def __init__(
        self,
        limit_s: float,
        *,
        finalize_s: float = 30.0,
        t0: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit_s = float(limit_s)
        self.finalize_s = max(0.0, float(finalize_s))
        self._clock = clock
        self.t0 = float(t0) if t0 is not None else float(clock())

    def elapsed_s(self) -> float:
        return max(0.0, float(self._clock()) - self.t0)

    def remaining_s(self) -> float:
        if self.limit_s <= 0.0:
            return float("inf")
        return max(0.0, self.limit_s - self.elapsed_s())

    def allows_start(self) -> bool:
        """Return True iff remaining time strictly exceeds finalize_s."""
        if self.limit_s <= 0.0:
            return True
        return (self.limit_s - self.elapsed_s()) > self.finalize_s

    def is_expired(self) -> bool:
        if self.limit_s <= 0.0:
            return False
        return self.elapsed_s() >= self.limit_s

    def require_budget(self, stage_id: str) -> None:
        if not self.allows_start():
            raise BudgetExhaustedError(
                f"Wall-clock budget exhausted before '{stage_id}' "
                f"(elapsed={self.elapsed_s():.1f}s, limit={self.limit_s:.1f}s, "
                f"finalize_reserve={self.finalize_s:.1f}s)"
            )
