"""Division-free Empirical-Bernstein stratified futility pruning (§5.3)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from quantlab_core.gate_kernel.constants import GATE_CONSTANTS


def empirical_bernstein_upper_bound(
    values: np.ndarray | Sequence[float],
    *,
    value_range: float,
    delta: float | None = None,
) -> float:
    """Compute Maurer & Pontil (2009) empirical-Bernstein one-sided upper confidence bound.

    P(E[Z] <= mean(Z) + sqrt(2 * S_n^2 * ln(2/delta) / n) + 7 * R * ln(2/delta) / (3 * (n - 1))) >= 1 - delta
    """
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        return float("inf")
    eb_delta = float(GATE_CONSTANTS["futility_eb_delta"]) if delta is None else delta
    mean = float(np.mean(arr))
    sample_var = float(np.var(arr, ddof=1))
    log_term = math.log(2.0 / eb_delta)
    rad_var = math.sqrt(max(0.0, 2.0 * sample_var * log_term / n))
    rad_range = (7.0 * value_range * log_term) / (3.0 * (n - 1))
    return mean + rad_var + rad_range


def check_block_futility(
    baseline_correct: Sequence[int] | np.ndarray,
    candidate_correct: Sequence[int] | np.ndarray,
    floor: float,
    *,
    delta: float | None = None,
    min_items: int = 30,
) -> tuple[bool, float]:
    """Evaluate z_i = c_i - F * b_i in [-F, 1]; abort iff UB_delta(z) < 0.0."""
    b = np.asarray(baseline_correct, dtype=np.float64)
    c = np.asarray(candidate_correct, dtype=np.float64)
    if b.size != c.size:
        raise ValueError(f"Mismatched item counts for futility: {b.size} vs {c.size}")
    if b.size < min_items:
        return False, float("inf")
    z = c - float(floor) * b
    ub = empirical_bernstein_upper_bound(z, value_range=1.0 + float(floor), delta=delta)
    return bool(ub < 0.0), float(ub)
