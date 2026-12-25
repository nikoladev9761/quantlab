"""Single-task /dev/shm dataset staging keeping active eval footprint minimal (§5.2)."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any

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


def _get_datasets_config_if_loaded() -> Any | None:
    """Return datasets.config module if datasets is already imported or importable."""
    mod = sys.modules.get("datasets.config")
    if mod is not None:
        return mod
    if "datasets" in sys.modules:
        try:
            import datasets.config as ds_cfg  # type: ignore[import-not-found]

            return ds_cfg
        except ImportError:
            return None
    return None


class SingleTaskShmStage:
    """Pins only the SINGLE active task buffer in /dev/shm and directs HF_DATASETS_CACHE there."""

    def __init__(self) -> None:
        self.root = shm_root_dir() / "eval_tasks"
        self.root.mkdir(parents=True, exist_ok=True)
        self._active_task_dir: Path | None = None
        self._saved_hf_datasets_cache: str | None = None
        self._saved_ds_config: tuple[Any, Any, Any] | None = None
        self._cache_env_overridden: bool = False

    def _apply_datasets_cache_dir(self, target_dir: Path) -> None:
        os.environ["HF_DATASETS_CACHE"] = str(target_dir)
        ds_cfg = _get_datasets_config_if_loaded()
        if ds_cfg is not None:
            if self._saved_ds_config is None:
                self._saved_ds_config = (
                    getattr(ds_cfg, "HF_DATASETS_CACHE", None),
                    getattr(ds_cfg, "DOWNLOADED_DATASETS_PATH", None),
                    getattr(ds_cfg, "EXTRACTED_DATASETS_PATH", None),
                )
            dl_dir = target_dir / "downloads"
            ext_dir = dl_dir / "extracted"
            ds_cfg.HF_DATASETS_CACHE = target_dir
            if hasattr(ds_cfg, "DOWNLOADED_DATASETS_PATH"):
                ds_cfg.DOWNLOADED_DATASETS_PATH = dl_dir
            if hasattr(ds_cfg, "EXTRACTED_DATASETS_PATH"):
                ds_cfg.EXTRACTED_DATASETS_PATH = ext_dir

    def activate_task(self, task_name: str) -> Path:
        """Evict any previous task stage and pin HF_DATASETS_CACHE (env + live datasets.config)."""
        self.evict_current()
        if not self._cache_env_overridden:
            self._saved_hf_datasets_cache = os.environ.get("HF_DATASETS_CACHE")
            self._cache_env_overridden = True
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in task_name)
        tdir = self.root / f"task_{safe}"
        tdir.mkdir(parents=True, exist_ok=True)
        self._active_task_dir = tdir
        self._apply_datasets_cache_dir(tdir)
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

        ds_cfg = _get_datasets_config_if_loaded()
        if ds_cfg is not None and self._saved_ds_config is not None:
            orig_cache, orig_dl, orig_ext = self._saved_ds_config
            if orig_cache is not None:
                ds_cfg.HF_DATASETS_CACHE = orig_cache
            if orig_dl is not None and hasattr(ds_cfg, "DOWNLOADED_DATASETS_PATH"):
                ds_cfg.DOWNLOADED_DATASETS_PATH = orig_dl
            if orig_ext is not None and hasattr(ds_cfg, "EXTRACTED_DATASETS_PATH"):
                ds_cfg.EXTRACTED_DATASETS_PATH = orig_ext

        self._cache_env_overridden = False
        self._saved_hf_datasets_cache = None
        self._saved_ds_config = None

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
    def stage_bytes(self) -> int:
        """Exact bytes currently occupied under eval_tasks staging directory."""
        if not self.root.exists():
            return 0
        total = 0
        for fp in self.root.rglob("*"):
            if fp.is_file():
                try:
                    total += fp.stat().st_size
                except OSError:
                    pass
        return total

    @property
    def current_shm_bytes(self) -> int:
        return total_shm_quantlab_bytes()
