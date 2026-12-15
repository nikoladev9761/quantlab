"""Streaming calibration KLD evaluation helper with V_use-bounded CPU offload (F-16, §6.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from quantlab_core.ir import HardwareProfile, ModelTopology
from quantlab_core.ports import QuantCodec, RawCandidateHandle, SharedModelAssets

from quantlab_engine.eval_daemon.daemon import (
    _hydrate_clean_model,
    _release_host_and_cuda_memory,
    _release_hydrated_model,
)
from quantlab_engine.eval_daemon.offload_planner import plan_eval_offload
from quantlab_engine.profiler.kld_tail_ref import compute_dpi_kld


def _default_kld_hardware() -> HardwareProfile:
    """Build a conservative live HardwareProfile when caller omits explicit hw."""
    import torch

    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        cap = torch.cuda.get_device_capability(0)
        name = torch.cuda.get_device_name(0)
    else:
        free_b, total_b = 0, 0
        cap = (0, 0)
        name = "cpu"
    return HardwareProfile(
        gpu_name=name,
        gpu_uuid="kld-live",
        compute_capability=cap,
        vram_total_bytes=int(total_b),
        vram_free_bytes=int(free_b),
        ram_total_bytes=32 * (1024**3),
        ram_available_bytes=24 * (1024**3),
        shm_bytes=8 * (1024**3),
        scratch_free_bytes=50 * (1024**3),
        export_free_bytes=50 * (1024**3),
        logical_cores=4,
    )


def evaluate_candidate_kld(
    codec: QuantCodec,
    candidate: RawCandidateHandle,
    topo: ModelTopology,
    assets: SharedModelAssets,
    *,
    hw: HardwareProfile | None = None,
    batch_size: int = 2,
) -> float:
    """Evaluate calibration DPI Top-128 + p_tail KLD using V_use-offloaded layer streaming."""
    import torch

    if assets.kld_tail_ref_path is None or not Path(assets.kld_tail_ref_path).is_file():
        raise FileNotFoundError("Missing kld_tail_ref_path on SharedModelAssets")
    if not assets.kld_token_ids:
        raise ValueError("SharedModelAssets.kld_token_ids is empty")

    eff_hw = hw if hw is not None else _default_kld_hardware()
    plan = plan_eval_offload(topo, eff_hw, force_dtype="bfloat16")
    dev = torch.device(plan.device if torch.cuda.is_available() else "cpu")

    model = _hydrate_clean_model(
        Path(topo.source_path),
        topo,
        device=plan.device,
        dtype_str=plan.eval_dtype,
        weight_batches=codec.stream_reference_weights(candidate, topo),
        layer_device_map=plan.layer_device_map,
    )

    logits_batches: list[Any] = []
    try:
        bs = max(1, int(batch_size))
        with torch.inference_mode():
            kld_ids = torch.tensor(assets.kld_token_ids, dtype=torch.long, device=dev)
            for i in range(0, int(kld_ids.shape[0]), bs):
                chunk = kld_ids[i : i + bs]
                logits = model(chunk).logits
                logits_batches.append(logits.cpu())
    finally:
        m_ref = model
        del model
        _release_hydrated_model(m_ref)
        del m_ref
        _release_host_and_cuda_memory()
    return compute_dpi_kld(Path(assets.kld_tail_ref_path), logits_batches)
