"""Single-task /dev/shm dataset staging keeping active eval footprint minimal (§5.2)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from quantlab_engine.codecs.base_helpers import shm_root_dir


def total_shm_quantlab_bytes() -> int:
    """Measure exact bytes currently occupied under /dev/shm/quantlab (or fallback)."""
    root = shm_root_dir()
    if not root.exists():
        return 0
    total = 0
    for fp in root.rglob("*"):
        if fp.is_file():
            try:
                total += fp.stat().st_size
            except OSError:
                pass
    return total


class SingleTaskShmStage:
    """Pins only the SINGLE active task buffer in /dev/shm and directs HF_DATASETS_CACHE there."""

    def __init__(self) -> None:
        self.root = shm_root_dir() / "eval_tasks"
        self.root.mkdir(parents=True, exist_ok=True)
        self._active_task_dir: Path | None = None
        self._saved_hf_datasets_cache: str | None = None
        self._cache_env_overridden: bool = False

    def activate_task(self, task_name: str) -> Path:
        """Evict any previous task stage and pin HF_DATASETS_CACHE to the single active task dir (F-13)."""
        self.evict_current()
        if not self._cache_env_overridden:
            self._saved_hf_datasets_cache = os.environ.get("HF_DATASETS_CACHE")
            self._cache_env_overridden = True
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in task_name)
        tdir = self.root / f"task_{safe}"
        tdir.mkdir(parents=True, exist_ok=True)
        self._active_task_dir = tdir
        os.environ["HF_DATASETS_CACHE"] = str(tdir)
        return tdir

    def evict_current(self) -> None:
        if self._active_task_dir is not None and self._active_task_dir.exists():
            shutil.rmtree(self._active_task_dir, ignore_errors=True)
        self._active_task_dir = None

    def _restore_hf_datasets_cache(self) -> None:
        if not self._cache_env_overridden:
            return
        if self._saved_hf_datasets_cache is None:
            os.environ.pop("HF_DATASETS_CACHE", None)
        else:
            os.environ["HF_DATASETS_CACHE"] = self._saved_hf_datasets_cache
        self._cache_env_overridden = False
        self._saved_hf_datasets_cache = None

    def evict_all(self) -> None:
        self.evict_current()
        self._restore_hf_datasets_cache()
        if self.root.exists():
            for child in self.root.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)

    @property
    def current_shm_bytes(self) -> int:
        return total_shm_quantlab_bytes()
