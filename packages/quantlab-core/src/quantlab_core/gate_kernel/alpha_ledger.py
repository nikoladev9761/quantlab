"""Weighted Bonferroni Alpha Ledger enforcing familywise Type I error <= 1 - confidence."""

from __future__ import annotations

import math


class WeightedAlphaLedger:
    """Tracks frozen per-candidate Bonferroni alpha allocations across a codec track."""

    def __init__(
        self,
        alpha_schedule: tuple[float, ...] | list[float],
        *,
        familywise_confidence: float = 0.95,
    ) -> None:
        if not (0.95 <= familywise_confidence <= 0.99):
            raise ValueError(
                f"familywise_confidence must be in [0.95, 0.99], got {familywise_confidence}"
            )
        schedule = tuple(float(a) for a in alpha_schedule)
        if not schedule:
            raise ValueError("alpha_schedule must be non-empty")
        if any(a <= 0.0 for a in schedule):
            raise ValueError("All alpha_schedule values must be > 0")
        budget = round(1.0 - familywise_confidence, 12)
        total = math.fsum(schedule)
        if total > budget + 1e-12:
            raise ValueError(
                f"Alpha budget exceeded: sum={total:.6f} > 1 - confidence={budget:.6f}"
            )
        self._schedule = schedule
        self._budget = budget
        self._index = 0
        self._spent = 0.0

    @property
    def schedule(self) -> tuple[float, ...]:
        return self._schedule

    @property
    def budget(self) -> float:
        return self._budget

    @property
    def spent(self) -> float:
        return self._spent

    @property
    def remaining_draws(self) -> int:
        return len(self._schedule) - self._index

    def next_alpha(self) -> float:
        """Consume and return the next pre-allocated alpha_j."""
        if self._index >= len(self._schedule):
            raise RuntimeError(
                f"Alpha ledger exhausted after {len(self._schedule)} gated candidates"
            )
        val = self._schedule[self._index]
        self._index += 1
        self._spent = math.fsum(self._schedule[: self._index])
        return val
