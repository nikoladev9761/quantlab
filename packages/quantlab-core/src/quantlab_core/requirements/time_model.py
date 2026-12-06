"""High-precision execution time model, 15s geometry probe schema, and EWMA calibrator (§6.1b)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from quantlab_core.gate_kernel.topic_slices import auto_enables_extended
from quantlab_core.ir.topology import HardwareProfile, ModelTopology
from quantlab_core.requirements._yaml_loader import load_requirements_yaml


@dataclass(frozen=True)
class ScheduleBucket:
    """Single deterministic evaluation batch bucket from §6.1b."""

    name: str
    n_fwd: int
    batch_size: int
    seq_len: int


@dataclass(frozen=True)
class GeometryProbeResult:
    """Measured 15-second hardware/geometry telemetry for (gpu_uuid, H, I, V, O)."""

    gpu_uuid: str
    image_digest: str
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    offloaded_bytes: int
    f_eff_tflops: float
    b_vram_gbps: float
    b_h2d_gbps: float
    alpha_ov: float
    decode_step_s: float | None = None
    probe_duration_s: float = 0.0
    cached: bool = False
    extended_probed: bool = False

    def cache_key(self) -> str:
        """Deterministic cache key quantized to 64 MiB offload buckets."""
        return geometry_probe_cache_key(
            gpu_uuid=self.gpu_uuid,
            image_digest=self.image_digest,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            vocab_size=self.vocab_size,
            offloaded_bytes=self.offloaded_bytes,
        )


def geometry_probe_cache_key(
    *,
    gpu_uuid: str,
    image_digest: str,
    hidden_size: int,
    intermediate_size: int,
    vocab_size: int,
    offloaded_bytes: int,
) -> str:
    """Compute canonical cache key for (gpu_uuid, image_digest, H, I, V, O)."""
    o_bucket_64mib = int(max(0, offloaded_bytes) // (64 * 1024 * 1024))
    raw = (
        f"{gpu_uuid}|{image_digest}|{hidden_size}|{intermediate_size}|"
        f"{vocab_size}|{o_bucket_64mib}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class ConditionalTimeAddons:
    """Separated conditional time deltas (§6.1b mechanism 3)."""

    cached_baseline_delta_s: float
    futility_block1_fail_s: float
    full_borderline_fallback_s: float


@dataclass(frozen=True)
class TimeEstimate:
    """Separated Primary Window (<= 30 min on core-v2 when probed) + conditional add-ons."""

    point_estimate_s: float
    primary_low_s: float
    primary_high_s: float
    primary_window_width_s: float
    eval_pass_s: float
    gsm8k_eval_s: float
    stage_breakdown_s: dict[str, float] = field(default_factory=dict)
    conditional_addons: ConditionalTimeAddons = field(
        default_factory=lambda: ConditionalTimeAddons(0.0, 0.0, 0.0)
    )
    probe_calibrated: bool = False
    decode_offload_warning: str | None = None


class EwmaTimeCalibrator:
    """Online EWMA self-calibrator tightening live ETA after Block 1 (§6.1b mechanism 4)."""

    def __init__(
        self,
        *,
        beta: float = 0.40,
        scale: float = 1.0,
        observations: int = 0,
    ) -> None:
        if not (0.0 < beta <= 1.0):
            raise ValueError(f"EWMA beta must be in (0, 1], got {beta}")
        self.beta = float(beta)
        self.scale = float(scale)
        self.observations = int(observations)
        self.history: list[tuple[str, float, float, float]] = []

    def observe(self, label: str, actual_s: float, predicted_s: float) -> float:
        """Update scale factor from observed (actual_s, predicted_s) timing."""
        if actual_s <= 0.0 or predicted_s <= 0.0:
            return self.scale
        ratio = max(0.25, min(4.0, float(actual_s) / float(predicted_s)))
        if self.observations == 0:
            # First Block 1 observation snaps immediately to hardware ratio
            self.scale = ratio
        else:
            self.scale = self.beta * ratio + (1.0 - self.beta) * self.scale
        self.observations += 1
        self.history.append((label, float(actual_s), float(predicted_s), self.scale))
        return self.scale

    def predict_remaining(self, unscaled_remaining_s: float) -> tuple[float, float, float]:
        """Return (point_s, low_s, high_s) narrowed to +-3-5 min once calibrated."""
        rem = max(0.0, float(unscaled_remaining_s)) * self.scale
        if rem == 0.0:
            return 0.0, 0.0, 0.0
        if self.observations > 0:
            half_band = min(max(15.0, 0.04 * rem), 300.0)
        else:
            half_band = min(max(30.0, 0.12 * rem), 900.0)
        return rem, max(0.0, rem - half_band), rem + half_band

    def to_dict(self) -> dict[str, Any]:
        return {
            "beta": self.beta,
            "scale": self.scale,
            "observations": self.observations,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EwmaTimeCalibrator:
        return cls(
            beta=float(data.get("beta", 0.40)),
            scale=float(data.get("scale", 1.0)),
            observations=int(data.get("observations", 0)),
        )


def lookup_machine_defaults(hw: HardwareProfile) -> dict[str, float]:
    """Resolve effective compute, VRAM bandwidth, H2D bandwidth, and overlap alpha."""
    catalog = load_requirements_yaml("machine_catalog.yaml")
    defaults = dict(catalog.get("defaults", {}))
    machines = dict(catalog.get("machines", {}))
    gpu_lower = hw.gpu_name.lower()

    matched: dict[str, Any] = {}
    for entry in machines.values():
        tokens = [str(t).lower() for t in entry.get("match_tokens", ())]
        if any(tok in gpu_lower for tok in tokens):
            matched = entry
            break

    f_eff = float(matched.get("default_f_eff_tflops", defaults.get("default_f_eff_tflops", 30.0)))
    b_vram = float(matched.get("b_vram_gbps", defaults.get("b_vram_gbps", 500.0)))
    b_h2d_key = "b_h2d_gbps_wsl2" if hw.is_wsl2 else "b_h2d_gbps_linux"
    b_h2d = float(matched.get(b_h2d_key, defaults.get(b_h2d_key, 12.0)))
    alpha_ov = float(matched.get("alpha_ov", defaults.get("alpha_ov", 0.80)))
    return {
        "f_eff_tflops": f_eff,
        "b_vram_gbps": b_vram,
        "b_h2d_gbps": b_h2d,
        "alpha_ov": alpha_ov,
    }


def _active_non_embed_params(topo: ModelTopology) -> int:
    embed_factor = 1 if topo.arch.tie_word_embeddings else 2
    embed_params = topo.arch.vocab_size * topo.arch.hidden_size * embed_factor
    return max(int(0.5 * topo.param_count), topo.param_count - embed_params)


def _resolve_suite_key(suite: str, user_topics: Sequence[str]) -> str:
    if suite == "core-v2" and auto_enables_extended(user_topics):
        return "extended-v2"
    return suite


def estimate_eval_pass_seconds(
    topo: ModelTopology,
    hw: HardwareProfile,
    *,
    suite: str = "core-v2",
    user_topics: Sequence[str] = (),
    gpu_resident_bytes: int,
    offloaded_bytes: int,
    probe: GeometryProbeResult | None = None,
) -> tuple[float, float]:
    """Compute exact §6.1b fixed-schedule bucket summation for one evaluation pass.

    Returns (total_eval_seconds, gsm8k_seconds).
    """
    est = load_requirements_yaml("estimates.yaml")
    suites_cfg = est.get("suites", {})
    eff_suite = _resolve_suite_key(suite, user_topics)
    suite_cfg = suites_cfg.get(eff_suite, suites_cfg.get("core-v2", {}))

    mach = lookup_machine_defaults(hw)
    f_eff = probe.f_eff_tflops if probe is not None else mach["f_eff_tflops"]
    b_vram = probe.b_vram_gbps if probe is not None else mach["b_vram_gbps"]
    b_h2d = probe.b_h2d_gbps if probe is not None else mach["b_h2d_gbps"]
    alpha_ov = probe.alpha_ov if probe is not None else mach["alpha_ov"]

    f_eff_flops = max(1e9, f_eff * 1e12)
    b_vram_bps = max(1e6, b_vram * 1e9)
    b_h2d_bps = max(1e6, b_h2d * 1e9)

    p_act = float(_active_non_embed_params(topo))
    g_bytes = float(max(0, gpu_resident_bytes))
    o_bytes = float(max(0, offloaded_bytes))

    compute_s = 0.0
    n_fwd_total = 0
    for b in suite_cfg.get("buckets", ()):
        n_fwd = int(b["n_fwd"])
        b_k = int(b["batch_size"])
        l_k = int(b["seq_len"])
        t_flops = (2.0 * p_act * b_k * l_k) / f_eff_flops
        t_vram = g_bytes / b_vram_bps
        compute_s += n_fwd * max(t_flops, t_vram)
        n_fwd_total += n_fwd

    offload_s = alpha_ov * (n_fwd_total * o_bytes) / b_h2d_bps
    overhead_s = float(suite_cfg.get("eval_overhead_s", 20.0))
    t_core = compute_s + offload_s + overhead_s

    t_gsm8k = 0.0
    gsm_cfg = suite_cfg.get("gsm8k")
    if isinstance(gsm_cfg, Mapping):
        n_decode = int(gsm_cfg.get("n_decode", 14900))
        if probe is not None and probe.decode_step_s is not None and probe.decode_step_s > 0.0:
            step_s = probe.decode_step_s
        else:
            step_s = (g_bytes / b_vram_bps) + (o_bytes / b_h2d_bps)
        p_n_fwd = int(gsm_cfg.get("prefill_n_fwd", 83))
        p_bs = int(gsm_cfg.get("prefill_batch_size", 16))
        p_len = int(gsm_cfg.get("prefill_seq_len", 346))
        prefill_flops_s = p_n_fwd * max((2.0 * p_act * p_bs * p_len) / f_eff_flops, g_bytes / b_vram_bps)
        prefill_offload_s = alpha_ov * (p_n_fwd * o_bytes) / b_h2d_bps
        t_prefill = prefill_flops_s + prefill_offload_s + float(gsm_cfg.get("overhead_s", 35.0))
        t_gsm8k = n_decode * step_s + t_prefill

    return t_core + t_gsm8k, t_gsm8k


def estimate_codec_quantize_seconds(
    codec_id: str,
    topo: ModelTopology,
) -> float:
    """Estimate quantization stage wall-clock time for a codec."""
    est = load_requirements_yaml("estimates.yaml")
    codecs_cfg = est.get("codecs", {})
    c_cfg = codecs_cfg.get(codec_id, codecs_cfg.get("default", {}))
    param_b = topo.param_count / 1e9
    overhead = float(c_cfg.get("time_overhead_s", 12.0))
    if "quant_time_s_per_b" in c_cfg:
        return overhead + float(c_cfg["quant_time_s_per_b"]) * param_b
    gb_per_s = max(0.05, float(c_cfg.get("quant_time_gb_per_s", 0.25)))
    ckpt_gb = topo.checkpoint_bytes / 1e9
    return overhead + ckpt_gb / gb_per_s


def estimate_job_time(
    topo: ModelTopology,
    hw: HardwareProfile,
    codec_ids: Sequence[str],
    *,
    suite: str = "core-v2",
    user_topics: Sequence[str] = (),
    probe: GeometryProbeResult | None = None,
    gpu_resident_bytes: int | None = None,
    offloaded_bytes: int | None = None,
    cached_baseline: bool = False,
) -> TimeEstimate:
    """Estimate full multi-codec optimization time with separated Primary Window (§6.1b)."""
    est = load_requirements_yaml("estimates.yaml")
    eff_suite = _resolve_suite_key(suite, user_topics)

    if gpu_resident_bytes is None or offloaded_bytes is None:
        from quantlab_core.requirements.planner import compute_eval_footprint

        fp = compute_eval_footprint(topo, hw, suite=eff_suite, user_topics=user_topics)
        g_bytes = fp.gpu_resident_bytes
        o_bytes = fp.offloaded_bytes
    else:
        g_bytes = gpu_resident_bytes
        o_bytes = offloaded_bytes

    eval_pass_s, gsm8k_s = estimate_eval_pass_seconds(
        topo,
        hw,
        suite=eff_suite,
        user_topics=user_topics,
        gpu_resident_bytes=g_bytes,
        offloaded_bytes=o_bytes,
        probe=probe,
    )

    prof_cfg = est.get("profiler", {})
    profiler_s = float(prof_cfg.get("base_seconds", 25.0)) + float(
        prof_cfg.get("seconds_per_billion_params", 34.0)
    ) * (topo.param_count / 1e9)
    if eff_suite == "dev-v2":
        profiler_s = min(profiler_s, 45.0)

    baseline_s = 0.0 if cached_baseline else eval_pass_s
    breakdown: dict[str, float] = {
        "profiler": round(profiler_s, 1),
        "baseline": round(baseline_s, 1),
    }

    quant_times: list[float] = []
    total_s = profiler_s + baseline_s
    for cid in codec_ids:
        q_s = estimate_codec_quantize_seconds(cid, topo)
        quant_times.append(q_s)
        track_s = q_s + eval_pass_s
        breakdown[f"track:{cid}"] = round(track_s, 1)
        total_s += track_s

    probe_calibrated = probe is not None
    if probe_calibrated:
        if gsm8k_s > 0.0:
            half_width = 0.06 * total_s
        else:
            half_width = min(0.07 * total_s, 900.0)
    else:
        half_width = 0.15 * total_s

    low_s = max(0.0, total_s - half_width)
    high_s = total_s + half_width

    avg_q_s = (sum(quant_times) / len(quant_times)) if quant_times else 0.0
    core_only_eval_s = max(0.0, eval_pass_s - gsm8k_s)
    addons = ConditionalTimeAddons(
        cached_baseline_delta_s=0.0 if cached_baseline else -round(eval_pass_s, 1),
        futility_block1_fail_s=round(0.15 * core_only_eval_s + avg_q_s, 1),
        full_borderline_fallback_s=round(eval_pass_s + avg_q_s, 1),
    )

    decode_warning: str | None = None
    if gsm8k_s > 0.0 and o_bytes > 0:
        o_gib = o_bytes / (1024**3)
        decode_warning = (
            f"+extended GSM8K streams O={o_gib:.1f} GiB over PCIe on every decode step "
            f"(~{gsm8k_s / 3600.0:.2f} h per eval). Cloud L4/G4 eliminates decode offload (O=0)."
        )

    return TimeEstimate(
        point_estimate_s=round(total_s, 1),
        primary_low_s=round(low_s, 1),
        primary_high_s=round(high_s, 1),
        primary_window_width_s=round(high_s - low_s, 1),
        eval_pass_s=round(eval_pass_s, 1),
        gsm8k_eval_s=round(gsm8k_s, 1),
        stage_breakdown_s=breakdown,
        conditional_addons=addons,
        probe_calibrated=probe_calibrated,
        decode_offload_warning=decode_warning,
    )
