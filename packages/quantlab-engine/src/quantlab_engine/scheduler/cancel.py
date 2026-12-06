"""Cooperative cancellation token and subprocess-group reaper (§6.2, §8)."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager


class JobCancelledError(RuntimeError):
    """Raised when an optimization job or stage is cancelled."""


class CancelToken:
    """Thread-safe cooperative cancel signal with tracked subprocess termination."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason: str = ""
        self._procs: set[subprocess.Popen[bytes] | subprocess.Popen[str]] = set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def cancel(self, reason: str = "cancelled") -> None:
        with self._lock:
            if not self._reason:
                self._reason = reason
            self._event.set()
            procs = list(self._procs)
        for proc in procs:
            _terminate_proc_group(proc)

    def check(self) -> None:
        if self._event.is_set():
            raise JobCancelledError(self.reason or "Job cancelled")

    def wait(self, timeout_s: float) -> bool:
        return self._event.wait(timeout_s)

    def register_process(self, proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
        with self._lock:
            self._procs.add(proc)
            already = self._event.is_set()
        if already:
            _terminate_proc_group(proc)

    def unregister_process(self, proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
        with self._lock:
            self._procs.discard(proc)

    @contextmanager
    def install_signal_handlers(self) -> Iterator[None]:
        """Convert SIGTERM/SIGINT on main thread into cooperative cancellation."""
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        prev_int = signal.getsignal(signal.SIGINT)
        prev_term = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None

        def _handler(signum: int, _frame: object) -> None:
            self.cancel(f"signal:{signum}")

        signal.signal(signal.SIGINT, _handler)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _handler)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, prev_int)
            if prev_term is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_term)


def _terminate_proc_group(proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except OSError:
                proc.terminate()
        else:
            proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    proc.kill()
            else:
                proc.kill()
    except OSError:
        pass
