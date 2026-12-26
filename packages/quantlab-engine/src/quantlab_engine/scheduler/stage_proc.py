"""Isolated stage subprocess execution, OOM containment, and error classification (§6.2, §6.3)."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from quantlab_engine.scheduler.budget import BudgetExhaustedError
from quantlab_engine.scheduler.cancel import CancelToken, JobCancelledError, _terminate_proc_group

E_HOST_OOM = "E_HOST_OOM"
E_GPU_OOM = "E_GPU_OOM"
E_TOOL_FAILED = "E_TOOL_FAILED"
E_CANCELLED = "E_CANCELLED"
E_BUDGET_EXHAUSTED = "E_BUDGET_EXHAUSTED"
E_DISK_LOW = "E_DISK_LOW"


class StageExecutionError(RuntimeError):
    """Typed stage failure isolating track crashes to their own DAG branch."""

    def __init__(self, error_code: str, detail: str, *, returncode: int | None = None) -> None:
        self.error_code = error_code
        self.detail = detail
        self.returncode = returncode
        super().__init__(f"{error_code}: {detail}")


@dataclass(frozen=True)
class SubprocessOutcome:
    """Result of an isolated stage subprocess invocation."""

    returncode: int
    stdout: str
    stderr: str
    elapsed_s: float


def classify_stage_exception(exc: BaseException) -> str:
    """Map an arbitrary exception to canonical §6.2 stage error codes."""
    if isinstance(exc, StageExecutionError):
        return exc.error_code
    if isinstance(exc, JobCancelledError):
        return E_CANCELLED
    if isinstance(exc, BudgetExhaustedError):
        return E_BUDGET_EXHAUSTED
    if isinstance(exc, MemoryError):
        return E_HOST_OOM
    msg = str(exc).lower()
    if "out of memory" in msg and ("cuda" in msg or "gpu" in msg or "cublas" in msg):
        return E_GPU_OOM
    if "out of memory" in msg or "cannot allocate memory" in msg:
        return E_HOST_OOM
    if "no space left" in msg or "disk low" in msg:
        return E_DISK_LOW
    return E_TOOL_FAILED


def classify_process_exit(returncode: int, stderr: str) -> str:
    """Classify subprocess exit codes (POSIX SIGKILL=137/-9 -> E_HOST_OOM, CUDA OOM -> E_GPU_OOM)."""
    low = stderr.lower()
    if (
        "outofmemoryerror" in low
        or "cublas_status_alloc_failed" in low
        or "cudamalloc failed" in low
        or ("out of memory" in low and any(k in low for k in ("cuda", "gpu", "cublas", "hip")))
    ):
        return E_GPU_OOM
    if returncode in (-9, 137) or "std::bad_alloc" in low or "cannot allocate memory" in low:
        return E_HOST_OOM
    return E_TOOL_FAILED


def _set_child_oom_score_adj(pid: int, score: int = 1000) -> None:
    """Set /proc/<pid>/oom_score_adj from parent without fork-unsafe preexec_fn."""
    try:
        Path(f"/proc/{pid}/oom_score_adj").write_text(str(score), encoding="utf-8")
    except OSError:
        pass


def run_isolated_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    cancel_token: CancelToken | None = None,
    timeout_s: float | None = None,
) -> SubprocessOutcome:
    """Execute a stage binary in its own session with oom_score_adj=1000 and cancel support."""
    if cancel_token is not None:
        cancel_token.check()

    t0 = time.monotonic()
    popen_kwargs: dict[str, object] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "cwd": str(cwd) if cwd is not None else None,
        "env": dict(env) if env is not None else None,
    }
    if os.name == "posix":
        # Use fork-safe C start_new_session instead of Python preexec_fn (avoids multithread fork deadlock)
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(list(cmd), **popen_kwargs)  # type: ignore[arg-type]
    if os.name == "posix":
        _set_child_oom_score_adj(proc.pid, 1000)
    if cancel_token is not None:
        cancel_token.register_process(proc)

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []

    def _drain_stream(pipe: object, acc: list[str]) -> None:
        if pipe is None:
            return
        try:
            with suppress(OSError, ValueError):
                while True:
                    chunk = pipe.read(65536)  # type: ignore[attr-defined]
                    if not chunk:
                        break
                    acc.append(chunk)
        finally:
            with suppress(OSError, ValueError):
                pipe.close()  # type: ignore[attr-defined]

    t_out = threading.Thread(target=_drain_stream, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain_stream, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    joined = False
    try:
        while proc.poll() is None:
            if cancel_token is not None and cancel_token.is_cancelled:
                _terminate_proc_group(proc)
                cancel_token.check()
            if timeout_s is not None and (time.monotonic() - t0) > timeout_s:
                _terminate_proc_group(proc)
                raise StageExecutionError(
                    E_TOOL_FAILED,
                    f"Command timed out after {timeout_s:.1f}s: {cmd[0]}",
                )
            time.sleep(0.05)

        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        joined = True
        if cancel_token is not None and cancel_token.is_cancelled:
            cancel_token.check()
        stdout = "".join(stdout_chunks)
        stderr = "".join(stderr_chunks)

        elapsed = round(time.monotonic() - t0, 3)
        if proc.returncode != 0:
            combined_out = f"{stderr}\n{stdout}".strip()
            code = classify_process_exit(proc.returncode, combined_out)
            raise StageExecutionError(
                code,
                (stderr or stdout or f"Exited with code {proc.returncode}").strip(),
                returncode=proc.returncode,
            )
        return SubprocessOutcome(
            returncode=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            elapsed_s=elapsed,
        )
    finally:
        if proc.poll() is None:
            with suppress(OSError, subprocess.SubprocessError):
                _terminate_proc_group(proc)
        if not joined:
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
        if cancel_token is not None:
            cancel_token.unregister_process(proc)


def run_with_gpu_oom_retry[T](
    fn: Callable[[bool], T],
    *,
    max_retries: int = 1,
    cancel_token: CancelToken | None = None,
) -> T:
    """Execute fn(widen_offload: bool) with at most one offload-widening retry on E_GPU_OOM (§6.2)."""
    widen_offload = False
    for attempt in range(max_retries + 1):
        if cancel_token is not None:
            cancel_token.check()
        try:
            return fn(widen_offload)
        except BaseException as exc:
            if classify_stage_exception(exc) != E_GPU_OOM or attempt >= max_retries:
                raise
            with suppress(ImportError, RuntimeError):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            widen_offload = True
    raise AssertionError("unreachable")
