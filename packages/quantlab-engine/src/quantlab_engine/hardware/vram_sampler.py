"""Live peak VRAM, host RSS, and /dev/shm resource sampler for calibration verification."""

from __future__ import annotations

import os
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Self

from quantlab_engine.eval_daemon.shm_dataset import total_shm_quantlab_bytes


@dataclass(frozen=True)
class PeakResourceSnapshot:
    """Measured peak GPU VRAM, process RSS, and /dev/shm footprint across a stage."""

    peak_vram_bytes: int
    peak_rss_bytes: int
    peak_shm_bytes: int
    peak_ram_plus_shm_bytes: int
    elapsed_s: float


class ResourceSampler:
    """Context manager sampling CUDA VRAM, RSS, and /dev/shm/quantlab usage."""

    def __init__(self, *, interval_s: float = 0.1, device: int = 0) -> None:
        self.interval_s = max(0.02, float(interval_s))
        self.device = device
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._peak_vram = 0
        self._peak_rss = 0
        self._peak_shm = 0
        self._peak_ram_plus_shm = 0
        self.snapshot: PeakResourceSnapshot | None = None

    def _sample_once(self) -> None:
        try:
            import psutil

            rss = int(psutil.Process(os.getpid()).memory_info().rss)
        except ImportError:
            rss = 0
        shm = int(total_shm_quantlab_bytes())
        vram = 0
        with suppress(ImportError, RuntimeError):
            import torch

            if torch.cuda.is_available():
                vram = max(
                    int(torch.cuda.max_memory_allocated(self.device)),
                    int(torch.cuda.memory_allocated(self.device)),
                )

        self._peak_vram = max(self._peak_vram, vram)
        self._peak_rss = max(self._peak_rss, rss)
        self._peak_shm = max(self._peak_shm, shm)
        self._peak_ram_plus_shm = max(self._peak_ram_plus_shm, rss + shm)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> Self:
        self._t0 = time.monotonic()
        with suppress(ImportError, RuntimeError):
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.device)
        self._sample_once()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ql-res-sampler")
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        _ = exc_type, exc, tb
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()
        self.snapshot = PeakResourceSnapshot(
            peak_vram_bytes=self._peak_vram,
            peak_rss_bytes=self._peak_rss,
            peak_shm_bytes=self._peak_shm,
            peak_ram_plus_shm_bytes=self._peak_ram_plus_shm,
            elapsed_s=round(time.monotonic() - self._t0, 3),
        )
