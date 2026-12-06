"""Disk cache in /data/profiler_cache for UnifiedModelProfiler SharedModelAssets (§3.1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from quantlab_core.ports.codec import SharedModelAssets


class ProfilerCache:
    """Caches diag_hessian, activation quantiles, gamma_l, and kld_tail_ref.zst under /data."""

    def __init__(self, cache_root: Path) -> None:
        self.cache_root = cache_root
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def entry_dir(self, model_fingerprint: str, calib_sha256: str, kld_key: str) -> Path:
        key = f"{model_fingerprint[:16]}_{calib_sha256[:16]}_{kld_key[:16]}"
        return self.cache_root / key

    def load(
        self, model_fingerprint: str, calib_sha256: str, kld_key: str
    ) -> SharedModelAssets | None:
        edir = self.entry_dir(model_fingerprint, calib_sha256, kld_key)
        meta_path = edir / "manifest.json"
        kld_path = edir / "kld_tail_ref.zst"
        hess_path = edir / "diag_hessian.npz"
        abs_path = edir / "act_abs_max.npz"
        q999_path = edir / "act_q999.npz"
        tokens_path = edir / "tokens.json"
        if not (meta_path.exists() and kld_path.exists() and hess_path.exists()):
            return None

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        toks = json.loads(tokens_path.read_text(encoding="utf-8")) if tokens_path.exists() else {}
        diag_h = {k: v for k, v in np.load(hess_path).items()}
        act_max = {k: v for k, v in np.load(abs_path).items()} if abs_path.exists() else {}
        act_q999 = {k: v for k, v in np.load(q999_path).items()} if q999_path.exists() else {}
        sens = {int(k): float(v) for k, v in meta.get("layer_sensitivity", {}).items()}
        slab_path = edir / "activation_slab.npz"

        return SharedModelAssets(
            model_fingerprint=model_fingerprint,
            calib_sha256=calib_sha256,
            kld_key=kld_key,
            calib_token_ids=toks.get("calib_token_ids", []),
            kld_token_ids=toks.get("kld_token_ids", []),
            diag_hessian=diag_h,
            act_abs_max=act_max,
            act_q999=act_q999,
            layer_sensitivity=sens,
            kld_tail_ref_path=kld_path,
            activation_slab_path=slab_path if slab_path.exists() else None,
        )

    def save(self, assets: SharedModelAssets) -> Path:
        edir = self.entry_dir(assets.model_fingerprint, assets.calib_sha256, assets.kld_key)
        edir.mkdir(parents=True, exist_ok=True)
        np.savez(edir / "diag_hessian.npz", **{k: np.asarray(v) for k, v in assets.diag_hessian.items()})
        np.savez(edir / "act_abs_max.npz", **{k: np.asarray(v) for k, v in assets.act_abs_max.items()})
        np.savez(edir / "act_q999.npz", **{k: np.asarray(v) for k, v in assets.act_q999.items()})
        (edir / "tokens.json").write_text(
            json.dumps(
                {
                    "calib_token_ids": assets.calib_token_ids,
                    "kld_token_ids": assets.kld_token_ids,
                }
            ),
            encoding="utf-8",
        )
        (edir / "manifest.json").write_text(
            json.dumps(
                {
                    "model_fingerprint": assets.model_fingerprint,
                    "calib_sha256": assets.calib_sha256,
                    "kld_key": assets.kld_key,
                    "layer_sensitivity": {str(k): v for k, v in assets.layer_sensitivity.items()},
                },
                sort_keys=True,
                indent=2,
            ),
            encoding="utf-8",
        )
        return edir
