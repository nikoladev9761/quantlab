"""CPU/GPU offload planner bounded strictly by V_use and M_use (§6.1, §6.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from quantlab_core.ir.topology import HardwareProfile, ModelTopology


@dataclass(frozen=True)
class EvalOffloadPlan:
    """Execution placement plan for PersistentEvalDaemon."""

    device: str
    eval_dtype: str
    gpu_layers: int
    total_layers: int
    offloaded_bytes: int
    vram_budget_bytes: int
    ram_budget_bytes: int
    layer_device_map: dict[int, str] = field(default_factory=dict)


@dataclass(frozen=True)
class MultiGpuPlacementPlan:
    """70B 2-GPU G4 multi-GPU placement plan bounded by per-GPU V_use (M8)."""

    num_gpus: int
    eval_dtype: str
    per_gpu_vram_budget_bytes: int
    layer_device_map: dict[int, str]
    embed_device: str
    head_device: str
    gpu_layers_per_device: dict[str, int]
    offloaded_cpu_layers: int
    offloaded_bytes: int


def plan_eval_offload(
    topo: ModelTopology,
    hw: HardwareProfile,
    *,
    force_dtype: str | None = None,
    extra_cpu_offload_fraction: float = 0.0,
) -> EvalOffloadPlan:
    """Compute layer placement and safe precision fitting inside hw.v_use_bytes."""
    v_use = hw.v_use_bytes
    m_use = hw.m_use_bytes
    total_layers = max(1, topo.arch.num_hidden_layers)

    # Prefer float32 when 4 bytes/param comfortably fits inside 70% of V_use (exact M0 hf-ref-v2 parity)
    f32_bytes = topo.param_count * 4
    bf16_bytes = topo.param_count * 2
    if force_dtype:
        eval_dtype = force_dtype
        eval_bytes = f32_bytes if force_dtype == "float32" else bf16_bytes
    elif f32_bytes <= int(0.65 * v_use):
        eval_dtype = "float32"
        eval_bytes = f32_bytes
    else:
        eval_dtype = "bfloat16"
        eval_bytes = bf16_bytes

    per_layer = max(1, eval_bytes // total_layers)
    if eval_bytes <= int(0.85 * v_use) and extra_cpu_offload_fraction <= 0.0:
        gpu_layers = total_layers
        offloaded = 0
    else:
        if eval_bytes <= int(0.85 * v_use):
            base_gpu_layers = total_layers
        else:
            vram_weight_frac = 0.80 if topo.arch.num_attention_heads <= 24 else 0.75
            usable_for_weights = max(0, int(vram_weight_frac * v_use) - int(topo.non_layer_bytes))
            base_gpu_layers = max(0, min(total_layers, usable_for_weights // per_layer))
        extra_offload_layers = math.ceil(total_layers * max(0.0, float(extra_cpu_offload_fraction)))
        gpu_layers = max(0, min(total_layers, base_gpu_layers - extra_offload_layers))
        offloaded = max(0, (total_layers - gpu_layers) * per_layer)

    layer_device_map: dict[int, str] = {}
    if gpu_layers < total_layers:
        for i in range(total_layers):
            layer_device_map[i] = "cuda:0" if i < gpu_layers else "cpu"

    return EvalOffloadPlan(
        device="cuda:0",
        eval_dtype=eval_dtype,
        gpu_layers=gpu_layers,
        total_layers=total_layers,
        offloaded_bytes=offloaded,
        vram_budget_bytes=v_use,
        ram_budget_bytes=m_use,
        layer_device_map=layer_device_map,
    )


def plan_multi_gpu_placement(
    topo: ModelTopology,
    hw: HardwareProfile,
    *,
    num_gpus: int = 2,
    per_gpu_vram_bytes: int | None = None,
    force_dtype: str | None = None,
) -> MultiGpuPlacementPlan:
    """Partition large checkpoints (e.g. 70B on 2x G4 96 GB) across multiple GPUs."""
    gpus = max(1, int(num_gpus))
    total_layers = max(1, topo.arch.num_hidden_layers)
    if per_gpu_vram_bytes is not None:
        raw_vram = int(per_gpu_vram_bytes)
        reserve = int(0.8 * (1024**3)) + int(0.05 * raw_vram)
        per_gpu_v_use = max(0, raw_vram - reserve)
    else:
        per_gpu_v_use = hw.v_use_bytes

    f32_bytes = topo.param_count * 4
    bf16_bytes = topo.param_count * 2
    if force_dtype:
        eval_dtype = force_dtype
        eval_bytes = f32_bytes if force_dtype == "float32" else bf16_bytes
    elif f32_bytes <= int(0.75 * per_gpu_v_use * gpus):
        eval_dtype = "float32"
        eval_bytes = f32_bytes
    else:
        eval_dtype = "bfloat16"
        eval_bytes = bf16_bytes

    non_layer = int(topo.non_layer_bytes) * (2 if eval_dtype == "float32" else 1)
    layer_bytes_total = max(1, eval_bytes - non_layer)
    per_layer = max(1, layer_bytes_total // total_layers)

    # Reserve non-layer embed/head footprint on first & last GPU + activation headroom
    usable_per_gpu: list[int] = []
    for g in range(gpus):
        headroom = int(0.88 * per_gpu_v_use)
        if g == 0:
            headroom = max(0, headroom - non_layer // 2)
        if g == gpus - 1:
            headroom = max(0, headroom - non_layer // 2)
        usable_per_gpu.append(headroom)

    cap_layers = [u // per_layer for u in usable_per_gpu]
    layer_device_map: dict[int, str] = {}
    gpu_counts = {f"cuda:{g}": 0 for g in range(gpus)}

    # Balanced contiguous pipeline partitioning across GPUs
    assigned = 0
    for g in range(gpus):
        remaining_gpus = gpus - g
        remaining_layers = total_layers - assigned
        target_for_g = (remaining_layers + remaining_gpus - 1) // remaining_gpus
        take = min(cap_layers[g], target_for_g)
        dev = f"cuda:{g}"
        for _ in range(take):
            layer_device_map[assigned] = dev
            gpu_counts[dev] += 1
            assigned += 1

    # Spill any remaining layers to another GPU that still has slack
    for g in range(gpus):
        dev = f"cuda:{g}"
        while assigned < total_layers and gpu_counts[dev] < cap_layers[g]:
            layer_device_map[assigned] = dev
            gpu_counts[dev] += 1
            assigned += 1

    offloaded_layers = max(0, total_layers - assigned)
    for lid in range(assigned, total_layers):
        layer_device_map[lid] = "cpu"

    return MultiGpuPlacementPlan(
        num_gpus=gpus,
        eval_dtype=eval_dtype,
        per_gpu_vram_budget_bytes=per_gpu_v_use,
        layer_device_map=layer_device_map,
        embed_device="cuda:0",
        head_device=f"cuda:{gpus - 1}",
        gpu_layers_per_device=gpu_counts,
        offloaded_cpu_layers=offloaded_layers,
        offloaded_bytes=offloaded_layers * per_layer,
    )
