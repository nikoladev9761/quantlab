"""Persistent evaluation daemon and unified DRY topic exam runner."""

from __future__ import annotations

from typing import Any

from quantlab_engine.eval_daemon.offload_planner import (
    EvalOffloadPlan,
    MultiGpuPlacementPlan,
    plan_eval_offload,
    plan_multi_gpu_placement,
)

__all__ = [
    "EvalOffloadPlan",
    "ExamRunner",
    "MultiGpuPlacementPlan",
    "PersistentEvalDaemon",
    "PrefixHFLM",
    "SingleTaskShmStage",
    "assert_clean_module_hooks",
    "distill_lm_eval_samples",
    "enforce_no_tf32",
    "plan_eval_offload",
    "plan_multi_gpu_placement",
    "total_shm_quantlab_bytes",
]


def __getattr__(name: str) -> Any:
    if name in ("PersistentEvalDaemon", "assert_clean_module_hooks"):
        from quantlab_engine.eval_daemon.daemon import (
            PersistentEvalDaemon,
            assert_clean_module_hooks,
        )

        return (
            PersistentEvalDaemon
            if name == "PersistentEvalDaemon"
            else assert_clean_module_hooks
        )
    if name == "ExamRunner":
        from quantlab_engine.eval_daemon.exam_runner import ExamRunner

        return ExamRunner
    if name == "distill_lm_eval_samples":
        from quantlab_engine.eval_daemon.item_distiller import distill_lm_eval_samples

        return distill_lm_eval_samples
    if name in ("PrefixHFLM", "enforce_no_tf32"):
        from quantlab_engine.eval_daemon.prefix_hflm import PrefixHFLM, enforce_no_tf32

        return PrefixHFLM if name == "PrefixHFLM" else enforce_no_tf32
    if name in ("SingleTaskShmStage", "total_shm_quantlab_bytes"):
        from quantlab_engine.eval_daemon.shm_dataset import (
            SingleTaskShmStage,
            total_shm_quantlab_bytes,
        )

        return SingleTaskShmStage if name == "SingleTaskShmStage" else total_shm_quantlab_bytes
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
