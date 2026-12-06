"""Deterministic numerics keys and cache fingerprints."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from quantlab_core.ir.topology import HardwareProfile


def compute_numerics_key(
    hw: HardwareProfile,
    *,
    schedule_id: str = "hf-ref-v2-eager-fp32",
) -> str:
    """Fingerprint (GPU model, compute capability, driver, eval schedule) per §2.2."""
    payload = {
        "gpu_name": hw.gpu_name,
        "cc": list(hw.compute_capability),
        "driver": hw.driver_version,
        "schedule": schedule_id,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]


def compute_calib_sha256(texts: Sequence[str], *, seq_len: int = 2048) -> str:
    """Compute SHA-256 over canonical calibration corpus + seq_len."""
    h = hashlib.sha256()
    h.update(f"seq_len={seq_len}|n={len(texts)}".encode())
    for idx, t in enumerate(texts):
        h.update(f"|{idx}:".encode())
        h.update(t.encode("utf-8"))
    return h.hexdigest()[:16]
