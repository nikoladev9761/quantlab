"""15-second live model-geometry microbenchmark probe with disk caching (§6.1b)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from quantlab_core.ir.topology import HardwareProfile, ModelTopology
from quantlab_core.requirements.planner import compute_eval_footprint
from quantlab_core.requirements.time_model import (
    GeometryProbeResult,
    geometry_probe_cache_key,
    lookup_machine_defaults,
)

from quantlab_engine.codecs.base_helpers import enforce_stage_vram_cap, os_replace_with_retry


def _load_cached_probe(cache_file: Path, *, extended: bool) -> GeometryProbeResult | None:
    if not cache_file.exists():
        return None
    try:
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        if extended and not bool(raw.get("extended_probed", False)):
            return None
        return GeometryProbeResult(
            gpu_uuid=str(raw["gpu_uuid"]),
            image_digest=str(raw.get("image_digest", "")),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            vocab_size=int(raw["vocab_size"]),
            offloaded_bytes=int(raw["offloaded_bytes"]),
            f_eff_tflops=float(raw["f_eff_tflops"]),
            b_vram_gbps=float(raw["b_vram_gbps"]),
            b_h2d_gbps=float(raw["b_h2d_gbps"]),
            alpha_ov=float(raw["alpha_ov"]),
            decode_step_s=float(raw["decode_step_s"]) if raw.get("decode_step_s") is not None else None,
            probe_duration_s=float(raw.get("probe_duration_s", 0.0)),
            cached=True,
            extended_probed=bool(raw.get("extended_probed", False)),
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _save_cached_probe(cache_file: Path, res: GeometryProbeResult) -> None:
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        part = cache_file.with_suffix(".json.part")
        payload = asdict(res)
        payload["cached"] = False
        with part.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True))
            fh.flush()
            os.fsync(fh.fileno())
        os_replace_with_retry(part, cache_file)
    except OSError:
        pass


def run_geometry_probe(
    topo: ModelTopology,
    hw: HardwareProfile,
    *,
    offloaded_bytes: int | None = None,
    extended: bool = False,
    cache_dir: Path | None = Path("/data/probe_cache"),
    image_digest: str = "",
    max_wall_s: float = 15.0,
) -> GeometryProbeResult:
    """Measure real (F_eff, B_vram, B_h2d, alpha_ov) at exact (H, I, V, O) in <= 15s (§6.1b)."""
    t_start = time.monotonic()
    h = max(128, int(topo.arch.hidden_size))
    inter = max(256, int(topo.arch.intermediate_size))
    vocab = max(256, int(topo.arch.vocab_size))
    if offloaded_bytes is None:
        fp = compute_eval_footprint(topo, hw, suite="extended-v2" if extended else "core-v2")
        o_bytes = fp.offloaded_bytes
        g_bytes = fp.gpu_resident_bytes
    else:
        o_bytes = max(0, int(offloaded_bytes))
        g_bytes = max(0, topo.param_count * 2 - o_bytes)

    gpu_uuid = hw.gpu_uuid or "cpu"
    key = geometry_probe_cache_key(
        gpu_uuid=gpu_uuid,
        image_digest=image_digest,
        hidden_size=h,
        intermediate_size=inter,
        vocab_size=vocab,
        offloaded_bytes=o_bytes,
    )
    cache_file = (cache_dir / f"{key}.json") if cache_dir is not None else None
    if cache_file is not None:
        cached = _load_cached_probe(cache_file, extended=extended)
        if cached is not None:
            return cached

    defaults = lookup_machine_defaults(hw)
    f_eff = defaults["f_eff_tflops"]
    b_vram = defaults["b_vram_gbps"]
    b_h2d = defaults["b_h2d_gbps"]
    alpha_ov = defaults["alpha_ov"]
    decode_step_s: float | None = None

    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    if torch is not None and torch.cuda.is_available():
        enforce_stage_vram_cap(hw)
        device = torch.device("cuda:0")
        allocs: list[Any] = []
        try:
            # 1. Exact (H, I, V) 20-step BF16 compute probe (4 warmup + up to 16 measured)
            m_tokens = 8 * 128  # 1,024 tokens
            v_probe = min(vocab, 32768)
            x = torch.randn((m_tokens, h), dtype=torch.bfloat16, device=device)
            w_qkv = torch.randn((3 * h, h), dtype=torch.bfloat16, device=device)
            w_gate = torch.randn((inter, h), dtype=torch.bfloat16, device=device)
            w_up = torch.randn((inter, h), dtype=torch.bfloat16, device=device)
            w_down = torch.randn((h, inter), dtype=torch.bfloat16, device=device)
            w_head = torch.randn((v_probe, h), dtype=torch.bfloat16, device=device)
            allocs.extend([x, w_qkv, w_gate, w_up, w_down, w_head])

            flops_per_step = 2.0 * m_tokens * (
                (3 * h * h) + (2 * inter * h) + (h * inter) + (v_probe * h)
            )

            def _step() -> None:
                _ = torch.matmul(x, w_qkv.t())
                g = torch.matmul(x, w_gate.t())
                u = torch.matmul(x, w_up.t())
                y = torch.matmul(torch.nn.functional.silu(g) * u, w_down.t())
                _ = torch.matmul(y, w_head.t())

            with torch.inference_mode():
                for _ in range(4):
                    _step()
                torch.cuda.synchronize(device)

                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                step_times_s: list[float] = []
                for _ in range(16):
                    if time.monotonic() - t_start >= max_wall_s * 0.55:
                        break
                    ev_start.record()
                    _step()
                    ev_end.record()
                    ev_end.synchronize()
                    step_times_s.append(max(1e-6, ev_start.elapsed_time(ev_end) / 1000.0))

                if step_times_s:
                    # Use median step latency to reject transient OS scheduling jitter
                    step_times_s.sort()
                    med_s = step_times_s[len(step_times_s) // 2]
                    measured_tflops = (flops_per_step / med_s) / 1e12
                    if 0.5 <= measured_tflops <= 500.0:
                        f_eff = round(measured_tflops, 2)

            # 2. VRAM bandwidth probe (128 MiB BF16 device copy -> 256 MiB read+write)
            if time.monotonic() - t_start < max_wall_s * 0.72:
                buf_elems = 64 * 1024 * 1024  # 128 MiB BF16
                src_v = torch.empty(buf_elems, dtype=torch.bfloat16, device=device)
                dst_v = torch.empty(buf_elems, dtype=torch.bfloat16, device=device)
                allocs.extend([src_v, dst_v])
                src_v.fill_(1.0)
                for _ in range(2):
                    dst_v.copy_(src_v)
                torch.cuda.synchronize(device)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(6):
                    dst_v.copy_(src_v)
                ev1.record()
                ev1.synchronize()
                copy_s = max(1e-6, ev0.elapsed_time(ev1) / 1000.0)
                bytes_moved = 6.0 * 2.0 * buf_elems * 2.0
                measured_bvram = (bytes_moved / copy_s) / 1e9
                if 20.0 <= measured_bvram <= 5000.0:
                    b_vram = round(measured_bvram, 1)

            # 3. Pageable H2D bandwidth & compute/PCIe overlap alpha_ov probe
            if time.monotonic() - t_start < max_wall_s * 0.88:
                h2d_bytes = min(max(o_bytes // 16 if o_bytes > 0 else 64 * 1024 * 1024, 32 * 1024 * 1024), 128 * 1024 * 1024)
                h2d_elems = h2d_bytes // 2
                host_buf = torch.ones(h2d_elems, dtype=torch.bfloat16, pin_memory=False)
                dev_buf = torch.empty(h2d_elems, dtype=torch.bfloat16, device=device)
                allocs.extend([host_buf, dev_buf])

                # Warmup
                dev_buf.copy_(host_buf, non_blocking=False)
                torch.cuda.synchronize(device)
                t0_h2d = time.perf_counter()
                for _ in range(3):
                    dev_buf.copy_(host_buf, non_blocking=False)
                torch.cuda.synchronize(device)
                t_h2d_avg = max(1e-6, (time.perf_counter() - t0_h2d) / 3.0)
                measured_bh2d = (h2d_bytes / t_h2d_avg) / 1e9
                if 1.0 <= measured_bh2d <= 128.0:
                    b_h2d = round(measured_bh2d, 2)

                # Measure PCIe / compute overlap on separate CUDA stream
                copy_stream = torch.cuda.Stream(device=device)
                with torch.inference_mode():
                    t0_g = time.perf_counter()
                    _step()
                    torch.cuda.synchronize(device)
                    t_g = max(1e-6, time.perf_counter() - t0_g)

                    t0_both = time.perf_counter()
                    with torch.cuda.stream(copy_stream):
                        dev_buf.copy_(host_buf, non_blocking=True)
                    _step()
                    torch.cuda.synchronize(device)
                    t_both = max(1e-6, time.perf_counter() - t0_both)

                unhidden_h2d = max(0.0, t_both - t_g)
                raw_alpha = unhidden_h2d / t_h2d_avg
                alpha_ov = round(max(0.55, min(0.95, raw_alpha)), 3)

            # 4. Optional 10-step decode offload probe when +extended is active
            if extended and time.monotonic() - t_start < max_wall_s * 0.96:
                x_dec = torch.randn((16, h), dtype=torch.bfloat16, device=device)
                allocs.append(x_dec)
                t0_dec = time.perf_counter()
                with torch.inference_mode():
                    for _ in range(10):
                        _ = torch.matmul(x_dec, w_gate.t())
                    torch.cuda.synchronize(device)
                dec_compute_1layer_s = (time.perf_counter() - t0_dec) / 10.0
                est_layers = max(1, topo.arch.num_hidden_layers)
                decode_step_s = round(
                    (g_bytes / (b_vram * 1e9))
                    + (o_bytes / (b_h2d * 1e9))
                    + dec_compute_1layer_s * min(est_layers, 4) * 0.1,
                    6,
                )
        finally:
            allocs.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    res = GeometryProbeResult(
        gpu_uuid=gpu_uuid,
        image_digest=image_digest,
        hidden_size=h,
        intermediate_size=inter,
        vocab_size=vocab,
        offloaded_bytes=o_bytes,
        f_eff_tflops=f_eff,
        b_vram_gbps=b_vram,
        b_h2d_gbps=b_h2d,
        alpha_ov=alpha_ov,
        decode_step_s=decode_step_s,
        probe_duration_s=round(time.monotonic() - t_start, 3),
        cached=False,
        extended_probed=extended,
    )
    if cache_file is not None:
        _save_cached_probe(cache_file, res)
    return res
