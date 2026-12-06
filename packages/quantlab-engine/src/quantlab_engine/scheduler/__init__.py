"""5D DAG Runner, Budget, Cancel, Ledger, Staging, and Stdio Job Server."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from quantlab_engine.scheduler.budget import Budget, BudgetExhaustedError
from quantlab_engine.scheduler.cancel import CancelToken, JobCancelledError
from quantlab_engine.scheduler.export_store import (
    LocalExportStore,
    atomic_write_text_with_retry,
    generate_ulid,
    load_distilled_items_gz,
    purge_unsealed_staging,
    verify_sealed_artifact_dir,
    write_distilled_items_gz,
)
from quantlab_engine.scheduler.ledger import (
    JobLedger,
    load_job_ledger,
    reconcile_on_resume,
    save_job_ledger,
)
from quantlab_engine.scheduler.serve_job import StdioJobServer, serve_stdio
from quantlab_engine.scheduler.stage_proc import (
    E_BUDGET_EXHAUSTED,
    E_CANCELLED,
    E_DISK_LOW,
    E_GPU_OOM,
    E_HOST_OOM,
    E_TOOL_FAILED,
    StageExecutionError,
    classify_stage_exception,
    run_isolated_subprocess,
    run_with_gpu_oom_retry,
)

if TYPE_CHECKING:
    from quantlab_engine.scheduler.dag_runner import (
        CODEC_REGISTRY,
        JobRunResult,
        PipelineRunner,
        detect_hardware_profile,
        run_server_track,
    )

_LAZY_DAG_EXPORTS = frozenset(
    {
        "CODEC_REGISTRY",
        "JobRunResult",
        "PipelineRunner",
        "detect_hardware_profile",
        "run_server_track",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_DAG_EXPORTS:
        from quantlab_engine.scheduler import dag_runner

        return getattr(dag_runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CODEC_REGISTRY",
    "E_BUDGET_EXHAUSTED",
    "E_CANCELLED",
    "E_DISK_LOW",
    "E_GPU_OOM",
    "E_HOST_OOM",
    "E_TOOL_FAILED",
    "Budget",
    "BudgetExhaustedError",
    "CancelToken",
    "JobCancelledError",
    "JobLedger",
    "JobRunResult",
    "LocalExportStore",
    "PipelineRunner",
    "StageExecutionError",
    "StdioJobServer",
    "atomic_write_text_with_retry",
    "classify_stage_exception",
    "detect_hardware_profile",
    "generate_ulid",
    "load_distilled_items_gz",
    "load_job_ledger",
    "purge_unsealed_staging",
    "reconcile_on_resume",
    "run_isolated_subprocess",
    "run_server_track",
    "run_with_gpu_oom_retry",
    "save_job_ledger",
    "serve_stdio",
    "verify_sealed_artifact_dir",
    "write_distilled_items_gz",
]
