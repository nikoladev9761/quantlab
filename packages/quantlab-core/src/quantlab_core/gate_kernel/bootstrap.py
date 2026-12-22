"""Vectorized paired stratified bootstrap confidence bounds for GateKernel (§0, §5.3)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from quantlab_core.gate_kernel.constants import GATE_CONSTANTS


def _stratified_bootstrap_ratios(
    baseline_by_stratum: list[np.ndarray],
    candidate_by_stratum: list[np.ndarray],
    rng: np.random.Generator,
    n_resamples: int,
) -> tuple[np.ndarray, float, float, float]:
    """Return (boot_ratios[n_resamples], point_ratio, b_mean, c_mean)."""
    total_n = sum(arr.size for arr in baseline_by_stratum)
    if total_n == 0:
        return np.zeros(n_resamples, dtype=np.float64), 0.0, 0.0, 0.0

    b_sum_boot = np.zeros(n_resamples, dtype=np.float64)
    c_sum_boot = np.zeros(n_resamples, dtype=np.float64)
    b_tot = 0.0
    c_tot = 0.0

    for b_arr, c_arr in zip(baseline_by_stratum, candidate_by_stratum):
        m = int(b_arr.size)
        if m == 0:
            continue
        b_tot += float(np.sum(b_arr))
        c_tot += float(np.sum(c_arr))
        # Stratified paired resampling within each stratum (chunked to cap peak RAM <= ~200 MB)
        chunk_rows = max(1, min(n_resamples, 1000))
        for start in range(0, n_resamples, chunk_rows):
            end = min(start + chunk_rows, n_resamples)
            idx = rng.integers(0, m, size=(end - start, m), dtype=np.int32)
            b_sum_boot[start:end] += np.sum(b_arr[idx], axis=1)
            c_sum_boot[start:end] += np.sum(c_arr[idx], axis=1)

    b_mean = b_tot / total_n
    c_mean = c_tot / total_n
    point_ratio = c_mean / max(b_mean, 1e-12)
    boot_ratios = c_sum_boot / np.maximum(b_sum_boot, 1e-12)
    return boot_ratios, float(point_ratio), float(b_mean), float(c_mean)


def paired_stratified_bootstrap(
    task_strata: dict[str, tuple[list[np.ndarray], list[np.ndarray]]],
    informative_tasks: Sequence[str],
    *,
    alpha: float,
    resamples: int | None = None,
    seed: int | None = None,
) -> tuple[dict[str, tuple[float, float, float, float]], float, float]:
    """Compute one-sided (1 - alpha) lower bounds for each task and macro-average R.

    Returns:
        per_task: task_id -> (baseline_acc, candidate_acc, point_ratio, lb_ratio)
        ratio_avg: macro-average of informative suite task ratios
        lb_avg: one-sided (1 - alpha) lower bound on macro-average ratio R
    """
    n_resamples = int(GATE_CONSTANTS["bootstrap_resamples"]) if resamples is None else resamples
    boot_seed = int(GATE_CONSTANTS["bootstrap_seed"]) if seed is None else seed

    per_task: dict[str, tuple[float, float, float, float]] = {}
    inf_boot_samples: list[np.ndarray] = []
    inf_point_ratios: list[float] = []
    inf_set = set(informative_tasks)

    for task_id in sorted(task_strata.keys()):
        b_strata, c_strata = task_strata[task_id]
        # Independent per-task seed so adding user topics never perturbs core task bootstrap CIs.
        task_seed = int.from_bytes(
            hashlib.sha256(f"{boot_seed}:{task_id}".encode()).digest()[:8],
            "little",
        )
        task_rng = np.random.default_rng(task_seed)
        boot_ratios, pt_ratio, b_mean, c_mean = _stratified_bootstrap_ratios(
            b_strata, c_strata, task_rng, n_resamples
        )
        lb = float(np.quantile(boot_ratios, alpha))
        per_task[task_id] = (b_mean, c_mean, pt_ratio, lb)
        if task_id in inf_set:
            inf_boot_samples.append(boot_ratios)
            inf_point_ratios.append(pt_ratio)

    if not inf_boot_samples:
        return per_task, 0.0, 0.0

    macro_boot = np.mean(np.stack(inf_boot_samples, axis=0), axis=0)
    ratio_avg = float(sum(inf_point_ratios) / len(inf_point_ratios))
    lb_avg = float(np.quantile(macro_boot, alpha))
    return per_task, ratio_avg, lb_avg
