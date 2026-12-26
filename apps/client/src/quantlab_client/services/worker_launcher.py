"""Non-blocking Qt worker process launcher & background model inspector (§8)."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil
from PySide6.QtCore import QObject, Signal
from quantlab_core.inspect import inspect_model_dir, is_hf_repo_id
from quantlab_core.ir import ModelTopology, PersistenceProfile, PreflightVerdict
from quantlab_core.protocol import (
    ArtifactSealedEvent,
    CancelJobRequest,
    CandidateResultEvent,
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
    StageFinishedEvent,
    StageProgressEvent,
    StageStartedEvent,
    StartJobRequest,
    decode_worker_event,
    encode_message,
)
from quantlab_core.requirements import VerdictPlanner

from quantlab_client.services.hf_inspect import inspect_hf_repo_headers
from quantlab_client.services.host_probe import (
    HostProbeReport,
    detect_wsl_vm_working_set_bytes,
    probe_host_hardware,
)


@dataclass(frozen=True)
class ModelInspectionOutcome:
    """Result emitted asynchronously from background header inspection + 5D VerdictPlanner."""

    model_dir: Path
    topology: ModelTopology
    host_report: HostProbeReport
    verdict: PreflightVerdict
    hf_repo_id: str | None = None


class AsyncModelInspector(QObject):
    """Runs header-only safetensors inspection (local folder or HF Hub repo) + 5D VerdictPlanner off GUI thread."""

    finished = Signal(object)  # ModelInspectionOutcome
    failed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._seq_lock = threading.Lock()
        self._seq = 0

    def inspect_async(
        self,
        model_source: Path | str,
        export_dir: Path,
        codecs: tuple[str, ...],
        *,
        suite: str = "core-v2",
        user_topics: tuple[str, ...] = (),
    ) -> None:
        with self._seq_lock:
            self._seq += 1
            my_seq = self._seq

        def _is_latest() -> bool:
            with self._seq_lock:
                return self._seq == my_seq

        def _run() -> None:
            try:
                raw_str = str(model_source).strip()
                hf_repo: str | None = None
                if is_hf_repo_id(raw_str):
                    hf_repo = raw_str
                    topo = inspect_hf_repo_headers(hf_repo)
                    model_dir_ref = Path(hf_repo)
                    scratch_ref = export_dir
                else:
                    model_dir_ref = Path(raw_str)
                    topo = inspect_model_dir(model_dir_ref)
                    scratch_ref = model_dir_ref

                host_rep = probe_host_hardware(scratch_path=scratch_ref, export_path=export_dir)
                verdict = VerdictPlanner().plan(
                    topo,
                    host_rep.hardware,
                    codecs,
                    persistence=PersistenceProfile.SSD_ENDURANCE,
                    suite=suite,
                    user_topics=user_topics,
                )
                if not _is_latest():
                    return
                self.finished.emit(
                    ModelInspectionOutcome(
                        model_dir=model_dir_ref,
                        topology=topo,
                        host_report=host_rep,
                        verdict=verdict,
                        hf_repo_id=hf_repo,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - UI isolation boundary reports unexpected inspect error
                if _is_latest():
                    self.failed.emit(f"{type(exc).__name__}: {exc}")

        threading.Thread(target=_run, daemon=True, name="ql-inspect-bg").start()


class WorkerLauncher(QObject):
    """Manages a `quantlab serve-job` subprocess asynchronously over JSONL v2 stdio."""

    hello_ack_received = Signal(object)
    host_status_received = Signal(object)
    stage_started = Signal(object)
    stage_progress = Signal(object)
    stage_finished = Signal(object)
    candidate_result = Signal(object)
    artifact_sealed = Signal(object)
    exam_started = Signal(object)
    exam_finished = Signal(object)
    job_finished = Signal(object)
    error_received = Signal(object)
    protocol_line_received = Signal(object)
    stderr_line_received = Signal(str)
    process_exited = Signal(int)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._proc: subprocess.Popen[str] | None = None
        self._launching = False
        self._launch_gen = 0
        self._shutdown_gen = 0
        self._pending_lines: list[str] = []
        self._write_lock = threading.Lock()
        self._stop_hb = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._hb_thread: threading.Thread | None = None
        self._export_dir: Path = Path.home()
        self._source_dir: Path | None = None
        self._scratch_dir: Path = Path.home()
        self._host_status_interval_s: float = 30.0
        self._env_fingerprint: str = ""

    @staticmethod
    def _hash_env(env: Mapping[str, str] | None) -> str:
        if not env:
            return ""
        h = hashlib.sha256()
        for k, v in sorted((str(k), str(v)) for k, v in env.items()):
            h.update(k.encode("utf-8"))
            h.update(b"=")
            h.update(v.encode("utf-8"))
            h.update(b"\0")
        return h.hexdigest()

    def env_matches(self, env: Mapping[str, str] | None) -> bool:
        """Return True iff the running worker's injected env matches `env` (without retaining raw secrets)."""
        target = self._hash_env(env)
        lock = getattr(self, "_write_lock", None)
        if lock is not None:
            with lock:
                cur = self._env_fingerprint
        else:
            cur = self._env_fingerprint
        return cur == target

    @staticmethod
    def _norm_path(p: Path | None) -> str:
        if p is None:
            return ""
        return os.path.normcase(os.path.abspath(str(p)))

    def paths_match(self, source_dir: Path | None, export_dir: Path) -> bool:
        """Return True iff the running worker's bind mounts match normalized (source_dir, export_dir) (F-07)."""
        lock = getattr(self, "_write_lock", None)
        if lock is not None:
            with lock:
                cur_source = self._source_dir
                cur_export = self._export_dir
        else:
            cur_source = self._source_dir
            cur_export = self._export_dir
        return (
            self._norm_path(cur_source) == self._norm_path(source_dir)
            and self._norm_path(cur_export) == self._norm_path(export_dir)
        )

    @property
    def is_running(self) -> bool:
        with self._write_lock:
            return self._launching or (self._proc is not None and self._proc.poll() is None)

    def start(
        self,
        cmd: Sequence[str],
        *,
        export_dir: Path,
        source_dir: Path | None = None,
        scratch_dir: Path | None = None,
        host_status_interval_s: float = 30.0,
        env: Mapping[str, str] | None = None,
    ) -> None:
        with self._write_lock:
            if self._launching or (self._proc is not None and self._proc.poll() is None):
                raise RuntimeError("Worker process is already running")
            self._launching = True
            self._launch_gen += 1
            my_gen = self._launch_gen
            self._pending_lines.clear()
            stop_hb = threading.Event()
            self._stop_hb = stop_hb
            self._export_dir = export_dir
            self._source_dir = source_dir
            self._scratch_dir = scratch_dir or export_dir
            self._host_status_interval_s = max(0.2, float(host_status_interval_s))
            self._env_fingerprint = self._hash_env(env)
        cmd_list = list(cmd)
        child_env: dict[str, str] | None = None
        if env:
            child_env = dict(os.environ)
            child_env.update({str(k): str(v) for k, v in env.items()})

        def _launch_and_read() -> None:
            proc: subprocess.Popen[str] | None = None
            try:
                proc = subprocess.Popen(
                    cmd_list,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    bufsize=1,
                    env=child_env,
                    creationflags=(getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0),
                )
            except (OSError, subprocess.SubprocessError) as exc:
                with self._write_lock:
                    if my_gen == self._launch_gen:
                        self._launching = False
                        self._pending_lines.clear()
                self.error_received.emit(
                    ErrorEvent(code="E_WORKER_LAUNCH", message=str(exc), fatal=True)
                )
                self.process_exited.emit(-1)
                return

            aborted_during_launch = False
            with self._write_lock:
                if my_gen <= self._shutdown_gen or my_gen != self._launch_gen:
                    if my_gen == self._launch_gen:
                        self._launching = False
                        self._pending_lines.clear()
                    aborted_during_launch = True
                else:
                    self._proc = proc
                    self._launching = False
                    if proc.stdin is not None and self._pending_lines:
                        try:
                            for pending in self._pending_lines:
                                proc.stdin.write(pending)
                            proc.stdin.flush()
                        except (OSError, ValueError):
                            pass
                        self._pending_lines.clear()

            if aborted_during_launch:
                stop_hb.set()
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.SubprocessError):
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except (OSError, subprocess.SubprocessError):
                        pass
                finally:
                    for pipe in (proc.stdin, proc.stdout, proc.stderr):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except OSError:
                                pass
                return

            self._stderr_thread = threading.Thread(
                target=self._read_stderr_loop, args=(proc,), daemon=True, name="ql-worker-stderr"
            )
            self._stderr_thread.start()
            self._hb_thread = threading.Thread(
                target=self._host_status_loop, args=(proc, stop_hb), daemon=True, name="ql-worker-hb"
            )
            self._hb_thread.start()
            self._read_stdout_loop(proc, stop_hb)

        self._reader_thread = threading.Thread(
            target=_launch_and_read, daemon=True, name="ql-worker-reader"
        )
        self._reader_thread.start()

    def _send_msg(self, msg: Any) -> None:
        line = encode_message(msg)
        with self._write_lock:
            if self._launching and self._proc is None:
                self._pending_lines.append(line)
                return
            if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
                return
            try:
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
            except (OSError, ValueError):
                return

    def send_hello(self, client_version: str = "0.1.0") -> None:
        self._send_msg(HelloRequest(client_version=client_version))

    def send_start_job(self, req: StartJobRequest) -> None:
        self._send_msg(req)

    def send_run_exam(self, req: RunExamRequest) -> None:
        self._send_msg(req)

    def send_cancel_job(self, job_id: str, reason: str = "user_cancelled") -> None:
        self._send_msg(CancelJobRequest(job_id=job_id, reason=reason))

    def send_host_status_now(self) -> None:
        with self._write_lock:
            exp_dir = self._export_dir
            scr_dir = self._scratch_dir
        exp_path = exp_dir if exp_dir.exists() else Path.home()
        scr_path = scr_dir if scr_dir.exists() else Path.home()
        exp_free = int(shutil.disk_usage(exp_path).free)
        scr_free = int(shutil.disk_usage(scr_path).free)
        ram_avail = int(psutil.virtual_memory().available)
        wsl_ws = detect_wsl_vm_working_set_bytes()
        self._send_msg(
            HostStatusUpdate(
                export_disk_free_bytes=exp_free,
                scratch_disk_free_bytes=scr_free,
                ram_available_bytes=ram_avail,
                wsl_vm_working_set_bytes=wsl_ws,
                timestamp_s=round(time.time(), 3),
            )
        )

    def _host_status_loop(
        self,
        proc: subprocess.Popen[str],
        stop_hb: threading.Event,
    ) -> None:
        while not stop_hb.wait(self._host_status_interval_s):
            if proc.poll() is not None:
                break
            try:
                self.send_host_status_now()
            except (OSError, RuntimeError, ValueError):
                break

    def _dispatch_event(self, ev: Any) -> None:
        self.protocol_line_received.emit(ev)
        if isinstance(ev, HelloAckEvent):
            self.hello_ack_received.emit(ev)
        elif isinstance(ev, HostStatusEvent):
            self.host_status_received.emit(ev)
        elif isinstance(ev, StageStartedEvent):
            self.stage_started.emit(ev)
        elif isinstance(ev, StageProgressEvent):
            self.stage_progress.emit(ev)
        elif isinstance(ev, StageFinishedEvent):
            self.stage_finished.emit(ev)
        elif isinstance(ev, CandidateResultEvent):
            self.candidate_result.emit(ev)
        elif isinstance(ev, ArtifactSealedEvent):
            self.artifact_sealed.emit(ev)
        elif isinstance(ev, ExamStartedEvent):
            self.exam_started.emit(ev)
        elif isinstance(ev, ExamFinishedEvent):
            self.exam_finished.emit(ev)
        elif isinstance(ev, JobFinishedEvent):
            self.job_finished.emit(ev)
        elif isinstance(ev, ErrorEvent):
            self.error_received.emit(ev)

    def _read_stderr_loop(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        try:
            for raw_line in proc.stderr:
                line = raw_line.rstrip("\r\n")
                if line:
                    self.stderr_line_received.emit(line)
        except (OSError, ValueError):
            return
        finally:
            try:
                proc.stderr.close()
            except OSError:
                pass

    def _read_stdout_loop(
        self,
        proc: subprocess.Popen[str],
        stop_hb: threading.Event,
    ) -> None:
        if proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                if not raw_line.strip():
                    continue
                try:
                    ev = decode_worker_event(raw_line)
                    self._dispatch_event(ev)
                except ProtocolError as exc:
                    self.error_received.emit(
                        ErrorEvent(code="E_PROTOCOL_DECODE", message=str(exc), fatal=False)
                    )
        finally:
            stop_hb.set()
            try:
                proc.stdout.close()
            except OSError:
                pass
            rc = proc.wait()
            with self._write_lock:
                is_current = self._proc is proc
                if is_current:
                    self._proc = None
            if is_current:
                self.process_exited.emit(int(rc))

    def shutdown(self, *, timeout_s: float = 5.0) -> int | None:
        with self._write_lock:
            self._shutdown_gen = max(self._shutdown_gen, self._launch_gen)
            self._stop_hb.set()
        deadline = time.monotonic() + max(0.2, float(timeout_s))
        while True:
            with self._write_lock:
                launching = self._launching
                proc = self._proc
            if not launching or time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        if proc is None:
            return None
        try:
            if proc.poll() is None:
                self._send_msg(ShutdownRequest())
                with self._write_lock:
                    if proc.stdin is not None:
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
                try:
                    proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
            return proc.returncode
        finally:
            with self._write_lock:
                if self._proc is proc:
                    self._proc = None
