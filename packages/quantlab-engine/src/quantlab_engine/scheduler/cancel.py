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
        self._cancelled_flag: bool = False
        self._signal_reason: str = ""
        self._reason: str = ""
        self._procs: set[subprocess.Popen[bytes] | subprocess.Popen[str]] = set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled_flag or self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason or self._signal_reason

    def cancel(self, reason: str = "cancelled") -> None:
        self._cancelled_flag = True
        with self._lock:
            if not self._reason:
                self._reason = reason
            self._event.set()
            procs = list(self._procs)
        for proc in procs:
            _terminate_proc_group(proc)

    def check(self) -> None:
        if self._cancelled_flag or self._event.is_set():
            raise JobCancelledError(self.reason or "Job cancelled")

    def wait(self, timeout_s: float) -> bool:
        if self._cancelled_flag:
            return True
        return self._event.wait(timeout_s)

    def register_process(self, proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
        with self._lock:
            self._procs.add(proc)
            already = self._cancelled_flag or self._event.is_set()
        if already:
            _terminate_proc_group(proc)

    def unregister_process(self, proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
        with self._lock:
            self._procs.discard(proc)

    @contextmanager
    def install_signal_handlers(self) -> Iterator[None]:
        """Convert SIGTERM/SIGINT on main thread into deadlock-free cooperative cancellation."""
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        prev_int = signal.getsignal(signal.SIGINT)
        prev_term = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None

        # Use a self-pipe + dedicated reaper thread so the signal handler NEVER acquires
        # non-reentrant locks (self._lock / Event._cond) or calls blocking proc.wait().
        r_fd, w_fd = os.pipe()
        if hasattr(os, "set_blocking"):
            try:
                os.set_blocking(w_fd, False)
            except OSError:
                pass

        def _reaper_loop() -> None:
            try:
                while True:
                    try:
                        data = os.read(r_fd, 64)
                    except OSError:
                        break
                    if not data:
                        break
                    if b"c" in data:
                        self.cancel(self._signal_reason or "signal")
                    if b"q" in data:
                        break
            finally:
                try:
                    os.close(r_fd)
                except OSError:
                    pass

        reaper = threading.Thread(target=_reaper_loop, daemon=True, name="ql-cancel-sig-reaper")
        reaper_started = False

        def _handler(signum: int, _frame: object) -> None:
            if not self._signal_reason:
                self._signal_reason = f"signal:{signum}"
            self._cancelled_flag = True
            try:
                os.write(w_fd, b"c")
            except OSError:
                pass

        try:
            reaper.start()
            reaper_started = True
            signal.signal(signal.SIGINT, _handler)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, _handler)
            yield
        finally:
            signal.signal(signal.SIGINT, prev_int)
            if prev_term is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_term)
            try:
                os.write(w_fd, b"q")
            except OSError:
                pass
            try:
                os.close(w_fd)
            except OSError:
                pass
            if reaper_started:
                # Reaper owns r_fd and closes it on exit so r_fd is never closed while read() is active.
                reaper.join(timeout=2.0)
            else:
                try:
                    os.close(r_fd)
                except OSError:
                    pass


def _terminate_proc_group(proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            try:
                pgid = os.getpgid(proc.pid)
                if pgid != os.getpgrp():
                    os.killpg(pgid, signal.SIGTERM)
                else:
                    proc.terminate()
            except OSError:
                proc.terminate()
        else:
            # On Windows, terminate the entire process tree so grandchildren don't hold pipes open
            try:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except (OSError, subprocess.SubprocessError):
                proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    pgid = os.getpgid(proc.pid)
                    if pgid != os.getpgrp():
                        os.killpg(pgid, signal.SIGKILL)
                    else:
                        proc.kill()
                except OSError:
                    proc.kill()
            else:
                proc.kill()
    except OSError:
        pass
