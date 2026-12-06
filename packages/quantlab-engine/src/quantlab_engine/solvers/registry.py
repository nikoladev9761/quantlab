"""Solver discovery registry (supports entry-point pluggability for private solvers)."""

from __future__ import annotations

from importlib import metadata

from quantlab_core.ports import OptimizationSolver

from quantlab_engine.solvers.cloud_brain_proxy import CloudBrainSolverProxy
from quantlab_engine.solvers.weighted_ladder import WeightedLadderSolver


def get_solver(name: str = "weighted_ladder", **kwargs: object) -> OptimizationSolver:
    """Resolve an OptimizationSolver by name via built-ins or quantlab.solvers entry points."""
    if name == "weighted_ladder":
        return WeightedLadderSolver(**kwargs)  # type: ignore[arg-type]
    if name == "cloud_brain":
        return CloudBrainSolverProxy(**kwargs)  # type: ignore[arg-type]

    eps = metadata.entry_points(group="quantlab.solvers")
    for ep in eps:
        if ep.name == name:
            cls = ep.load()
            return cls(**kwargs)
    raise KeyError(f"Unknown OptimizationSolver '{name}'")
