"""JSONL v2 stdio worker loop (`quantlab serve-job`) supporting exam, optimize, cancel & host_status (§8)."""

from __future__ import annotations

import os
import queue
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from quantlab_core.inspect import inspect_model_dir
from quantlab_core.ir import ArtifactExamTarget, GatePolicy, JobSpec, PersistenceProfile
from quantlab_core.protocol import (
    CancelJobRequest,
    ErrorEvent,
    ExamFinishedEvent,
    ExamStartedEvent,
    HelloAckEvent,
    HelloRequest,
    HostStatusEvent,
    HostStatusUpdate,
    JobFinishedEvent,
    ProtocolError,
    RunExamRequest,
    ShutdownRequest,
    StartJobRequest,
    decode_client_message,
    encode_message,
    parse_exam_target_and_spec,
)

from quantlab_engine import __version__
from quantlab_engine.scheduler.cancel import CancelToken
from quantlab_engine.scheduler.stage_proc import E_DISK_LOW, E_TOOL_FAILED, classify_stage_exception

if TYPE_CHECKING:
    from quantlab_engine.eval_daemon import ExamRunner
    from quantlab_engine.scheduler.dag_runner import PipelineRunner

MIN_SAFE_DISK_FREE_BYTES = 5 * 1024**3
_SENSITIVE_EXTRA_KEYS_LOWER = frozenset(
    {
        "cloud_brain_api_key",
        "cloud_brain_api_url",
        "cloud_brain_enabled",
        "quantlab_api_key",
        "api_key",
        "authorization",
        "bearer_token",
    }
)
_KEY_TOKEN_RE = re.compile(r"ql_live_[A-Za-z0-9_.-]+")


def _redact_secret(text: str, secret: str | None = None) -> str:
    out = text
    if secret:
        out = out.replace(secret, "[REDACTED]")
    return _KEY_TOKEN_RE.sub("[REDACTED]", out)


def _sanitize_extra(obj: Any) -> Any:
    """Recursively strip sensitive credential keys (case-insensitive) from extra payloads."""
    if isinstance(obj, Mapping):
        clean: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).strip().lower()
            if kl in _SENSITIVE_EXTRA_KEYS_LOWER or kl.endswith(("_api_key", "_secret")):
                continue
            clean[str(k)] = _sanitize_extra(v)
        return clean
    if isinstance(obj, list):
        return [_sanitize_extra(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_extra(x) for x in obj)
    return obj


def _redact_event(event: Any, secret: str | None) -> Any:
    """Return event with sensitive key material scrubbed from error/detail string fields."""
    updates: dict[str, Any] = {}
    for fname in ("message", "error_detail"):
        val = getattr(event, fname, None)
        if isinstance(val, str) and val:
            red = _redact_secret(val, secret)
            if red != val:
                updates[fname] = red
    if not updates:
        return event
    if hasattr(event, "model_copy"):
        return event.model_copy(update=updates)
    if is_dataclass(event):
        return replace(event, **updates)
    return event


class StdioJobServer:
    """Line-delimited JSONL v2 worker server over stdin/stdout."""

    def __init__(
        self,
        *,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        export_root: Path = Path("/export"),
        scratch_root: Path = Path("/data"),
        host_status_interval_s: float = 30.0,
        runner_factory: Callable[[], PipelineRunner] | None = None,
        exam_runner_factory: Callable[[PipelineRunner], ExamRunner] | None = None,
        api_base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._stdin = stdin if stdin is not None else sys.stdin
        self._proto_out = stdout if stdout is not None else sys.stdout
        self._redirect_stdout = stdout is None
        self.export_root = export_root
        self.scratch_root = scratch_root
        self.host_status_interval_s = max(0.05, float(host_status_interval_s))
        self._api_base_url = (api_base_url or "").strip() or None
        self._api_key = (api_key or "").strip() or None
        self._client_version: str = __version__
        self._runner_factory = runner_factory or self._default_runner_factory
        self._exam_runner_factory = exam_runner_factory or self._default_exam_runner_factory

        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._runner_lock = threading.Lock()
        self._work_queue: queue.Queue[StartJobRequest | RunExamRequest | None] = queue.Queue()
        self._shutdown = threading.Event()
        self._active_job_id: str | None = None
        self._active_cancel: CancelToken | None = None
        self._job_cancels: dict[str, CancelToken] = {}
        self._early_cancels: dict[str, str] = {}
        self._runner: PipelineRunner | None = None
        self._last_host_export_free: int | None = None
        self._last_host_scratch_free: int | None = None
        self._last_host_ram_available: int | None = None

    def _live_host_status_snapshot(self) -> dict[str, int] | None:
        with self._state_lock:
            if (
                self._last_host_ram_available is None
                and self._last_host_export_free is None
                and self._last_host_scratch_free is None
            ):
                return None
            out: dict[str, int] = {}
            if self._last_host_ram_available is not None:
                out["ram_available_bytes"] = self._last_host_ram_available
            if self._last_host_export_free is not None:
                out["export_disk_free_bytes"] = self._last_host_export_free
            if self._last_host_scratch_free is not None:
                out["scratch_disk_free_bytes"] = self._last_host_scratch_free
            return out

    def _resolve_solver(self, extra: dict[str, Any] | None = None) -> Any:
        from quantlab_engine.solvers import CloudBrainSolverProxy, WeightedLadderSolver

        ex = extra or {}
        fallback = WeightedLadderSolver()
        if ex.get("cloud_brain_enabled") is False:
            return fallback
        api_url = str(
            ex.get("cloud_brain_api_url")
            or self._api_base_url
            or os.environ.get("QUANTLAB_API_URL", "")
        ).strip()
        api_key = str(
            ex.get("cloud_brain_api_key")
            or self._api_key
            or os.environ.get("QUANTLAB_API_KEY", "")
        ).strip()
        with self._state_lock:
            eff_client_ver = str(ex.get("client_version") or self._client_version or __version__).strip()
        if api_url and api_key:
            return CloudBrainSolverProxy(
                api_base_url=api_url,
                api_key=api_key,
                fallback_solver=fallback,
                client_version=eff_client_ver or __version__,
            )
        return fallback

    def _default_runner_factory(self) -> PipelineRunner:
        from quantlab_engine.scheduler.dag_runner import PipelineRunner

        return PipelineRunner(
            export_root=self.export_root,
            scratch_root=self.scratch_root,
            solver=self._resolve_solver(),
            live_host_status=self._live_host_status_snapshot,
        )

    @staticmethod
    def _default_exam_runner_factory(runner: PipelineRunner) -> ExamRunner:
        from quantlab_engine.eval_daemon import ExamRunner

        return ExamRunner(runner.daemon, baseline_cache=runner.baseline_cache)

    def _emit(self, event: Any) -> None:
        line = encode_message(event)
        with self._write_lock:
            self._proto_out.write(line)
            self._proto_out.flush()

    def _get_runner(self) -> PipelineRunner:
        with self._runner_lock:
            if self._runner is None:
                self._runner = self._runner_factory()
            return self._runner

    def _probe_disk_and_ram(self) -> tuple[int, int, int]:
        exp_path = self.export_root if self.export_root.exists() else Path.cwd()
        scr_path = self.scratch_root if self.scratch_root.exists() else Path.cwd()
        exp_free = int(shutil.disk_usage(exp_path).free)
        scr_free = int(shutil.disk_usage(scr_path).free)
        with self._state_lock:
            host_exp = self._last_host_export_free
            host_scr = self._last_host_scratch_free
        if host_exp is not None:
            exp_free = host_exp
        if host_scr is not None:
            scr_free = host_scr
        try:
            import psutil

            ram_avail = int(psutil.virtual_memory().available)
        except ImportError:
            ram_avail = 0
        return exp_free, scr_free, ram_avail

    def _emit_host_status(self) -> None:
        exp_free, scr_free, ram_avail = self._probe_disk_and_ram()
        vram_used = 0
        shm_used = 0
        try:
            from quantlab_engine.eval_daemon.shm_dataset import total_shm_quantlab_bytes

            shm_used = int(total_shm_quantlab_bytes())
        except (ImportError, OSError):
            shm_used = 0
        try:
            import torch

            if torch.cuda.is_available():
                vram_used = int(torch.cuda.memory_allocated(0))
        except (ImportError, RuntimeError):
            vram_used = 0
        self._emit(
            HostStatusEvent(
                export_disk_free_bytes=exp_free,
                scratch_disk_free_bytes=scr_free,
                ram_available_bytes=ram_avail,
                shm_used_bytes=shm_used,
                vram_used_bytes=vram_used,
                timestamp_s=round(time.time(), 3),
            )
        )

    def _host_status_loop(self) -> None:
        while not self._shutdown.wait(self.host_status_interval_s):
            try:
                self._emit_host_status()
            except (OSError, RuntimeError, ValueError):
                break

    def _reader_loop(self) -> None:
        try:
            for raw_line in self._stdin:
                if self._shutdown.is_set():
                    break
                if not raw_line.strip():
                    continue
                try:
                    msg = decode_client_message(raw_line)
                except ProtocolError as exc:
                    env_secret = self._api_key or os.environ.get("QUANTLAB_API_KEY", "").strip() or None
                    self._emit(
                        ErrorEvent(
                            code="E_PROTOCOL",
                            message=_redact_secret(str(exc), env_secret),
                            fatal=False,
                        )
                    )
                    continue

                if isinstance(msg, HelloRequest):
                    if msg.client_version and msg.client_version.strip():
                        with self._state_lock:
                            self._client_version = msg.client_version.strip()
                    runner = self._get_runner()
                    exp_free, scr_free, ram_avail = self._probe_disk_and_ram()
                    self._emit(
                        HelloAckEvent(
                            engine_version=__version__,
                            export_disk_free_bytes=exp_free,
                            scratch_disk_free_bytes=scr_free,
                            ram_available_bytes=ram_avail,
                            gpu_name=runner.hardware.gpu_name,
                            numerics_key=runner.hardware.numerics_key,
                        )
                    )
                elif isinstance(msg, HostStatusUpdate):
                    with self._state_lock:
                        self._last_host_export_free = msg.export_disk_free_bytes
                        self._last_host_scratch_free = msg.scratch_disk_free_bytes
                        self._last_host_ram_available = msg.ram_available_bytes
                    if (
                        msg.export_disk_free_bytes < MIN_SAFE_DISK_FREE_BYTES
                        or msg.scratch_disk_free_bytes < MIN_SAFE_DISK_FREE_BYTES
                    ):
                        with self._state_lock:
                            active_id = self._active_job_id
                            tok = self._active_cancel
                        if tok is not None:
                            self._emit(
                                ErrorEvent(
                                    code=E_DISK_LOW,
                                    message="Host disk free space dropped below 5 GiB safety floor; cancelling job.",
                                    job_id=active_id,
                                    fatal=False,
                                )
                            )
                            tok.cancel("disk_low")
                elif isinstance(msg, CancelJobRequest):
                    with self._state_lock:
                        tok = self._job_cancels.get(msg.job_id)
                        if tok is None and self._active_job_id == msg.job_id:
                            tok = self._active_cancel
                        if tok is None:
                            self._early_cancels[msg.job_id] = msg.reason
                    if tok is not None:
                        tok.cancel(msg.reason)
                elif isinstance(msg, ShutdownRequest):
                    with self._state_lock:
                        tokens = list(self._job_cancels.values())
                        if self._active_cancel is not None and self._active_cancel not in tokens:
                            tokens.append(self._active_cancel)
                    for tok in tokens:
                        tok.cancel("shutdown")
                    self._shutdown.set()
                    self._work_queue.put(None)
                    break
                elif isinstance(msg, StartJobRequest):
                    with self._state_lock:
                        tok = CancelToken()
                        early_reason = self._early_cancels.pop(msg.job_id, None)
                        self._job_cancels[msg.job_id] = tok
                    if early_reason is not None:
                        tok.cancel(early_reason)
                    self._work_queue.put(msg)
                elif isinstance(msg, RunExamRequest):
                    self._work_queue.put(msg)
        finally:
            self._shutdown.set()
            self._work_queue.put(None)

    def _handle_start_job(self, req: StartJobRequest) -> None:
        t0 = time.monotonic()
        runner = self._get_runner()
        raw_extra = dict(req.extra or {})
        active_api_key = str(
            raw_extra.get("cloud_brain_api_key")
            or self._api_key
            or os.environ.get("QUANTLAB_API_KEY", "")
        ).strip() or None
        runner.solver = self._resolve_solver(raw_extra)
        sanitized_extra = _sanitize_extra(raw_extra)
        with self._state_lock:
            cancel_tok = self._job_cancels.get(req.job_id)
            if cancel_tok is None:
                cancel_tok = CancelToken()
                early_reason = self._early_cancels.pop(req.job_id, None)
                if early_reason is not None:
                    cancel_tok.cancel(early_reason)
                self._job_cancels[req.job_id] = cancel_tok
            self._active_job_id = req.job_id
            self._active_cancel = cancel_tok
        try:
            persistence = PersistenceProfile(req.persistence)
            job = JobSpec(
                job_id=req.job_id,
                model_source=req.model_source,
                codecs=tuple(req.codecs),
                persistence=persistence,
                suite=req.suite,
                pre_exam_id=req.pre_exam_id,
                test_mode=req.test_mode,
                publish=req.publish,
                out_dir=req.out_dir,
                extra=sanitized_extra,
            )
            policy = GatePolicy(
                threshold_avg=req.threshold_avg,
                floor_task=req.floor_task,
                familywise_confidence=req.familywise_confidence,
                user_topics=tuple(req.user_topics),
                test_mode=req.test_mode,
                publish=req.publish,
            )

            def _redacting_emit(ev: Any) -> None:
                self._emit(_redact_event(ev, active_api_key))

            res = runner.run_job(
                job,
                policy,
                limit_per_task=req.limit_per_task,
                resume=req.resume,
                cancel_token=cancel_tok,
                event_callback=_redacting_emit,
                run_probe=req.run_probe,
            )
            redacted_errors = {
                k: _redact_secret(str(v), active_api_key)
                for k, v in res.track_errors.items()
            }
            self._emit(
                JobFinishedEvent(
                    job_id=req.job_id,
                    status=res.status,  # type: ignore[arg-type]
                    sealed_artifacts=[asdict(a) for a in res.sealed_artifacts],
                    track_errors=redacted_errors,
                    elapsed_seconds=round(time.monotonic() - t0, 3),
                )
            )
        except Exception as exc:  # noqa: BLE001 - worker stdio RPC isolation boundary
            err_code = classify_stage_exception(exc)
            safe_msg = _redact_secret(str(exc), active_api_key)
            self._emit(
                ErrorEvent(
                    code=err_code,
                    message=safe_msg,
                    job_id=req.job_id,
                    fatal=False,
                )
            )
            self._emit(
                JobFinishedEvent(
                    job_id=req.job_id,
                    status="CANCELLED" if cancel_tok.is_cancelled else "FAILED",
                    sealed_artifacts=[],
                    track_errors={"job": f"{err_code}: {safe_msg}"},
                    elapsed_seconds=round(time.monotonic() - t0, 3),
                )
            )
        finally:
            with self._state_lock:
                self._active_job_id = None
                self._active_cancel = None
                self._job_cancels.pop(req.job_id, None)

    def _handle_run_exam(self, req: RunExamRequest) -> None:
        try:
            target, spec = parse_exam_target_and_spec(req.target, req.spec)
            self._emit(
                ExamStartedEvent(
                    request_id=req.request_id,
                    target_kind=target.kind,
                    selected_topics=list(spec.selected_topics),
                    suite_mode=spec.suite_mode,
                )
            )
            from quantlab_engine.codecs.base_helpers import resolve_model_source_dir

            runner = self._get_runner()
            exam_runner = self._exam_runner_factory(runner)
            resolved_model_dir = resolve_model_source_dir(req.model_source, self.scratch_root)
            topo = inspect_model_dir(resolved_model_dir)
            codec = None
            if isinstance(target, ArtifactExamTarget):
                codec = runner.codecs.get(target.codec_id)
                if codec is None:
                    from quantlab_engine.scheduler.dag_runner import CODEC_REGISTRY

                    codec = CODEC_REGISTRY.get(target.codec_id)
            card = exam_runner.run_exam(
                target=target,
                spec=spec,
                model_source=str(resolved_model_dir),
                topo=topo,
                codec=codec,
                dev_limit=req.dev_limit or 50,
            )
            self._emit(
                ExamFinishedEvent(
                    request_id=req.request_id,
                    report_card=asdict(card),
                )
            )
        except Exception as exc:  # noqa: BLE001 - worker stdio RPC isolation boundary
            env_secret = self._api_key or os.environ.get("QUANTLAB_API_KEY", "").strip() or None
            self._emit(
                ErrorEvent(
                    code=E_TOOL_FAILED,
                    message=f"Exam failed: {_redact_secret(str(exc), env_secret)}",
                    job_id=req.request_id,
                    fatal=False,
                )
            )

    def serve(self) -> int:
        """Run the blocking JSONL v2 stdio worker loop until EOF or ShutdownRequest."""
        orig_stdout = sys.stdout
        if self._redirect_stdout:
            sys.stdout = sys.stderr

        reader = threading.Thread(target=self._reader_loop, daemon=True, name="ql-stdio-reader")
        hb = threading.Thread(target=self._host_status_loop, daemon=True, name="ql-host-status")
        reader.start()
        hb.start()
        try:
            while True:
                item = self._work_queue.get()
                if item is None:
                    break
                if isinstance(item, StartJobRequest):
                    self._handle_start_job(item)
                elif isinstance(item, RunExamRequest):
                    self._handle_run_exam(item)
        finally:
            self._shutdown.set()
            reader.join(timeout=1.0)
            hb.join(timeout=1.0)
            if self._redirect_stdout:
                sys.stdout = orig_stdout
        return 0


def serve_stdio(
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    export_root: Path = Path("/export"),
    scratch_root: Path = Path("/data"),
    host_status_interval_s: float = 30.0,
    api_base_url: str | None = None,
    api_key: str | None = None,
) -> int:
    """Convenience entrypoint for `quantlab serve-job`."""
    return StdioJobServer(
        stdin=stdin,
        stdout=stdout,
        export_root=export_root,
        scratch_root=scratch_root,
        host_status_interval_s=host_status_interval_s,
        api_base_url=api_base_url,
        api_key=api_key,
    ).serve()
