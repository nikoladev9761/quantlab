"""5D VerdictPlanner & Maximum Safe RAM Allocation Policy (§6.1, §6.2, §6.3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from quantlab_core.gate_kernel.topic_slices import auto_enables_extended
from quantlab_core.ir.recipe import ALLOWED_QUANT_OPTIONS, CodecId, PersistenceProfile, RecipeIR
from quantlab_core.ir.resource_vector import ResourceVector
from quantlab_core.ir.topology import HardwareProfile, ModelTopology
from quantlab_core.ir.verdict import (
    PreflightVerdict,
    StageCostEstimate,
    SupportVerdict,
    VerdictSeverity,
)
from quantlab_core.ports.codec import QuantCodec
from quantlab_core.requirements._yaml_loader import load_requirements_yaml
from quantlab_core.requirements.time_model import (
    GeometryProbeResult,
    estimate_codec_quantize_seconds,
    estimate_eval_pass_seconds,
    estimate_job_time,
)

GIB = 1024**3
MIB = 1024**2


def compute_host_reserve_bytes(ram_total_bytes: int, *, is_wsl2: bool = True) -> int:
    """Adaptive Host_Reserve leaving host OS minimum stable headroom (§6.3)."""
    if is_wsl2:
        return max(5 * GIB, min(8 * GIB, int(0.15 * ram_total_bytes)))
    return max(3 * GIB, int(0.08 * ram_total_bytes))


def compute_recommended_wsl_memory_bytes(ram_total_bytes: int) -> int:
    """WSL_memory = RAM_host - Host_Reserve (§6.3)."""
    reserve = compute_host_reserve_bytes(ram_total_bytes, is_wsl2=True)
    return max(4 * GIB, ram_total_bytes - reserve)


def compute_recommended_wsl_processors(logical_cores: int) -> int:
    """Keep 2 dedicated threads for Windows UI, Cancel signals, and driver (§6.3)."""
    return max(2, int(logical_cores) - 2)


def compute_effective_host_ram_bytes(
    ram_available_bytes: int,
    wsl_vm_working_set_bytes: int = 0,
    wsl_memory_limit_bytes: int | None = None,
) -> int:
    """Account for VmmemWSL held pages so reclaimed/held VM RAM isn't double-penalized."""
    eff = int(ram_available_bytes) + max(0, int(wsl_vm_working_set_bytes))
    if wsl_memory_limit_bytes is not None and wsl_memory_limit_bytes > 0:
        eff = min(eff, int(wsl_memory_limit_bytes))
    return max(0, eff)


def render_recommended_wslconfig(ram_total_bytes: int, logical_cores: int) -> str:
    """Render .wslconfig obeying §6.3 Maximum Safe RAM & Host Stability Policy."""
    mem_gb = max(4, round(compute_recommended_wsl_memory_bytes(ram_total_bytes) / GIB))
    procs = compute_recommended_wsl_processors(logical_cores)
    return (
        "[wsl2]\n"
        f"memory={mem_gb}GB\n"
        f"processors={procs}\n"
        "swap=4GB\n"
        "kernelCommandLine=sysctl.vm.swappiness=1\n"
        "\n"
        "[experimental]\n"
        "autoMemoryReclaim=gradual\n"
        "sparseVhd=true\n"
    )


@dataclass(frozen=True)
class EvalFootprint:
    """5D memory placement & PCIe offload footprint for PersistentEvalDaemon."""

    working_weights_bytes: int
    gpu_resident_bytes: int
    offloaded_bytes: int
    offload_fraction: float
    vram_peak_bytes: int
    ram_plus_shm_peak_bytes: int
    shm_dataset_bytes: int


def compute_eval_footprint(
    topo: ModelTopology,
    hw: HardwareProfile,
    *,
    suite: str = "core-v2",
    user_topics: Sequence[str] = (),
) -> EvalFootprint:
    """Compute exact working weight placement G, offloaded O, and RAM+shm peak (§6.1)."""
    est = load_requirements_yaml("estimates.yaml")
    mem_cfg = est.get("memory", {})
    eff_suite = "extended-v2" if (suite == "core-v2" and auto_enables_extended(user_topics)) else suite

    # BF16 working weights (matches eval_daemon offload_planner.py for >= 8B and general estimation)
    w_bf16 = max(1, int(topo.param_count * 2))
    v_use = max(0, hw.v_use_bytes)
    f32_bytes = int(topo.param_count * 4)
    if f32_bytes <= int(0.65 * v_use):
        working_weights = f32_bytes
    else:
        working_weights = w_bf16

    vram_base = float(mem_cfg.get("vram_eval_base_gib", 1.40)) * GIB
    vram_kv = float(mem_cfg.get("vram_kv_act_base_gib", 0.80)) * GIB
    vram_vocab = float(mem_cfg.get("vram_vocab_logit_factor_gib_per_token", 0.0000185)) * GIB * topo.arch.vocab_size
    vram_overhead = int(vram_base + vram_kv + vram_vocab)

    g_bytes = min(working_weights, max(0, v_use - vram_overhead))
    o_bytes = max(0, working_weights - g_bytes)
    offload_frac = float(o_bytes / max(1, working_weights))
    vram_peak = min(v_use, g_bytes + vram_overhead) if v_use > 0 else (g_bytes + vram_overhead)

    ram_eval_base = int(float(mem_cfg.get("ram_eval_base_gib", 1.50)) * GIB)
    shm_dataset = int(float(mem_cfg.get("shm_dataset_gib", 0.25)) * GIB)
    offload_overhead_factor = float(mem_cfg.get("ram_offload_overhead_factor", 0.12))
    gsm8k_extra = (
        int(float(mem_cfg.get("ram_gsm8k_extra_gib", 0.85)) * GIB)
        if eff_suite == "extended-v2"
        else 0
    )
    ram_peak = (
        ram_eval_base
        + shm_dataset
        + int(o_bytes * (1.0 + offload_overhead_factor))
        + gsm8k_extra
    )

    return EvalFootprint(
        working_weights_bytes=working_weights,
        gpu_resident_bytes=g_bytes,
        offloaded_bytes=o_bytes,
        offload_fraction=offload_frac,
        vram_peak_bytes=vram_peak,
        ram_plus_shm_peak_bytes=ram_peak,
        shm_dataset_bytes=shm_dataset,
    )


def choose_planned_handle_mode(
    s_cand_bytes: int,
    eval_fp: EvalFootprint,
    hw: HardwareProfile,
    persistence: PersistenceProfile,
) -> str:
    """Mirror choose_handle_mode() purely in quantlab-core (§4.2 Mechanism 1)."""
    if persistence == PersistenceProfile.SPOT_RESILIENT:
        return "path"
    est = load_requirements_yaml("estimates.yaml")
    headroom = int(float(est.get("memory", {}).get("ram_handle_headroom_gib", 1.80)) * GIB)
    needed = s_cand_bytes + eval_fp.ram_plus_shm_peak_bytes + headroom
    limit = int(0.85 * hw.m_use_bytes)
    if (
        hw.shm_bytes > s_cand_bytes + eval_fp.shm_dataset_bytes + 128 * MIB
        and needed <= limit
    ):
        return "shm_buffer"
    return "digest_verified_recipe"


def default_recipe_for_codec(codec_id: CodecId) -> RecipeIR:
    """Synthesize a >=4-bit default planning RecipeIR for a codec_id."""
    default_opt_map = {
        "fp8": "FP8_DYNAMIC",
        "gguf": "Q4_K_M",
        "awq": "W4_g128",
        "nvfp4": "NVFP4",
    }
    opt_id = default_opt_map.get(codec_id, "W4_g128")
    opt = ALLOWED_QUANT_OPTIONS.get(opt_id, ALLOWED_QUANT_OPTIONS["W4_g128"])
    return RecipeIR(
        codec_id=codec_id,
        variant_id=opt.option_id,
        global_defaults={"option": opt.option_id},
        tensor_assignments={"*": opt},
        transform=None,
        calibration=None,
        screens=(),
        task_order=None,
        rationale=f"Preflight planning default for {codec_id}",
    )


def effective_recipe_bpw(
    topo: ModelTopology,
    recipe: RecipeIR | None,
    default_bpw: float,
) -> float:
    """Compute parameter-weighted effective bits-per-weight across tensor assignments."""
    if recipe is None or not recipe.tensor_assignments:
        return default_bpw
    wildcard_opt = recipe.tensor_assignments.get("*")
    base_opt = wildcard_opt
    if base_opt is None:
        opt_val = recipe.global_defaults.get("option")
        if isinstance(opt_val, str) and opt_val in ALLOWED_QUANT_OPTIONS:
            base_opt = ALLOWED_QUANT_OPTIONS[opt_val]

    if not topo.tensors:
        total_w = len(recipe.tensor_assignments)
        if total_w <= 0:
            return default_bpw
        return sum(opt.bits_per_weight for opt in recipe.tensor_assignments.values()) / total_w

    total_params = 0
    weighted_bits = 0.0
    for t in topo.tensors:
        n_elem = 1
        for dim in t.shape:
            n_elem *= max(1, int(dim))
        opt = recipe.tensor_assignments.get(t.name) or base_opt
        if opt is not None:
            bpw = opt.bits_per_weight
        else:
            bpw = default_bpw
        weighted_bits += n_elem * bpw
        total_params += n_elem

    if total_params <= 0:
        return default_bpw
    return weighted_bits / float(total_params)


def estimate_codec_stage_costs(
    codec_id: CodecId,
    topo: ModelTopology,
    hw: HardwareProfile,
    persistence: PersistenceProfile,
    *,
    recipe: RecipeIR | None = None,
    suite: str = "core-v2",
    user_topics: Sequence[str] = (),
    probe: GeometryProbeResult | None = None,
) -> list[StageCostEstimate]:
    """Unified 5D StageCostEstimate generator shared by codecs and pure-core VerdictPlanner."""
    eff_recipe = recipe or default_recipe_for_codec(codec_id)
    eff_recipe.validate()

    est = load_requirements_yaml("estimates.yaml")
    codecs_cfg = est.get("codecs", {})
    c_cfg = codecs_cfg.get(codec_id, codecs_cfg.get("default", {}))

    catalog_bpw = float(c_cfg.get("bpw_effective", 4.8))
    if eff_recipe.tensor_assignments:
        bpw = effective_recipe_bpw(topo, eff_recipe, catalog_bpw)
        eff_bpw = max(bpw, catalog_bpw) if bpw <= 4.5 else bpw * 1.04
    else:
        opt_val = eff_recipe.global_defaults.get("option")
        if isinstance(opt_val, str) and opt_val in ALLOWED_QUANT_OPTIONS:
            bpw = ALLOWED_QUANT_OPTIONS[opt_val].bits_per_weight
            eff_bpw = max(bpw, catalog_bpw) if bpw <= 4.5 else bpw * 1.04
        else:
            eff_bpw = catalog_bpw

    s_cand = max(64 * MIB, int(topo.param_count * eff_bpw / 8.0))
    eval_fp = compute_eval_footprint(topo, hw, suite=suite, user_topics=user_topics)
    handle_mode = choose_planned_handle_mode(s_cand, eval_fp, hw, persistence)

    param_b = topo.param_count / 1e9
    max_layer_b = max(topo.max_layer_bytes, int(topo.checkpoint_bytes / max(1, topo.arch.num_hidden_layers)))
    q_base = float(c_cfg.get("quant_ram_base_gib", 2.0)) * GIB
    q_param = float(c_cfg.get("quant_ram_param_gib_per_b", 0.15)) * param_b * GIB
    if "quant_ram_param_cap_gib" in c_cfg:
        q_param = min(q_param, float(c_cfg["quant_ram_param_cap_gib"]) * GIB)
    q_layer = float(c_cfg.get("quant_ram_layer_mult", 3.0)) * max_layer_b
    q_slab = float(c_cfg.get("act_slab_gib", 0.0)) * GIB
    q_awq_params = float(c_cfg.get("awq_params_mb_per_b", 0.0)) * param_b * MIB
    quant_ram = int(q_base + q_param + q_layer + q_slab + q_awq_params)

    quant_vram = min(
        hw.v_use_bytes if hw.v_use_bytes > 0 else int(3.0 * max_layer_b),
        max(int(0.5 * GIB), int(max_layer_b * 3.0 + 0.8 * GIB)),
    )
    eval_ram_with_cand = eval_fp.ram_plus_shm_peak_bytes + (
        s_cand if handle_mode == "shm_buffer" else int(q_awq_params)
    )
    peak_ram = max(quant_ram, eval_ram_with_cand)
    peak_vram = max(quant_vram, eval_fp.vram_peak_bytes)

    scratch_disk = int(float(c_cfg.get("scratch_gib", 0.05)) * GIB)
    export_disk = s_cand if persistence == PersistenceProfile.SSD_ENDURANCE else 0

    quant_s = estimate_codec_quantize_seconds(codec_id, topo)
    eval_s, _ = estimate_eval_pass_seconds(
        topo,
        hw,
        suite=suite,
        user_topics=user_topics,
        gpu_resident_bytes=eval_fp.gpu_resident_bytes,
        offloaded_bytes=eval_fp.offloaded_bytes,
        probe=probe,
    )

    return [
        StageCostEstimate(
            stage_id=f"{codec_id}.quantize_and_eval",
            track_id=codec_id,
            resources=ResourceVector(
                vram_bytes=peak_vram,
                ram_plus_shm_bytes=peak_ram,
                scratch_disk_bytes=scratch_disk,
                export_disk_bytes=export_disk,
                gpu_tokens=1,
            ),
            estimated_seconds=round(quant_s + eval_s, 1),
            gpu_exclusive=True,
        )
    ]


class VerdictPlanner:
    """5D Hardware & Time Preflight Planner checking VRAM, RAM+SHM, Scratch, Export, and GPU (§6.1)."""

    def plan(
        self,
        topo: ModelTopology,
        hw: HardwareProfile,
        codec_ids: Sequence[CodecId],
        *,
        persistence: PersistenceProfile = PersistenceProfile.SSD_ENDURANCE,
        suite: str = "core-v2",
        user_topics: Sequence[str] = (),
        codecs: Mapping[CodecId, QuantCodec] | None = None,
        probe: GeometryProbeResult | None = None,
        cached_baseline: bool = False,
    ) -> PreflightVerdict:
        est = load_requirements_yaml("estimates.yaml")
        mem_cfg = est.get("memory", {})
        eff_suite = "extended-v2" if (suite == "core-v2" and auto_enables_extended(user_topics)) else suite

        eval_fp = compute_eval_footprint(topo, hw, suite=eff_suite, user_topics=user_topics)

        # Profiler 5D stage cost
        max_layer_b = max(
            topo.max_layer_bytes,
            int(topo.checkpoint_bytes / max(1, topo.arch.num_hidden_layers)),
        )
        prof_ram = int(
            float(mem_cfg.get("profiler_ram_base_gib", 1.60)) * GIB
            + float(mem_cfg.get("profiler_ram_layer_mult", 2.50)) * max_layer_b
            + float(mem_cfg.get("profiler_slab_gib", 1.20)) * GIB
        )
        prof_vram = min(
            hw.v_use_bytes if hw.v_use_bytes > 0 else int(max_layer_b * 2.5 + GIB),
            max(int(0.5 * GIB), int(max_layer_b * 2.5 + 0.6 * GIB)),
        )
        prof_scratch = int(float(mem_cfg.get("profiler_kld_scratch_gib", 0.05)) * GIB)
        stage_estimates: list[StageCostEstimate] = [
            StageCostEstimate(
                stage_id="profiler.unified",
                track_id="shared",
                resources=ResourceVector(
                    vram_bytes=prof_vram,
                    ram_plus_shm_bytes=prof_ram,
                    scratch_disk_bytes=prof_scratch,
                    export_disk_bytes=0,
                    gpu_tokens=1,
                ),
                estimated_seconds=round(
                    float(est.get("profiler", {}).get("base_seconds", 25.0))
                    + float(est.get("profiler", {}).get("seconds_per_billion_params", 34.0))
                    * (topo.param_count / 1e9),
                    1,
                ),
                gpu_exclusive=True,
            )
        ]

        if not cached_baseline:
            base_eval_s, _ = estimate_eval_pass_seconds(
                topo,
                hw,
                suite=eff_suite,
                user_topics=user_topics,
                gpu_resident_bytes=eval_fp.gpu_resident_bytes,
                offloaded_bytes=eval_fp.offloaded_bytes,
                probe=probe,
            )
            stage_estimates.append(
                StageCostEstimate(
                    stage_id="baseline.eval",
                    track_id="shared",
                    resources=ResourceVector(
                        vram_bytes=eval_fp.vram_peak_bytes,
                        ram_plus_shm_bytes=eval_fp.ram_plus_shm_peak_bytes,
                        scratch_disk_bytes=0,
                        export_disk_bytes=0,
                        gpu_tokens=1,
                    ),
                    estimated_seconds=round(base_eval_s, 1),
                    gpu_exclusive=True,
                )
            )

        codec_verdicts: dict[str, SupportVerdict] = {}
        supported_codecs: list[CodecId] = []
        warnings: list[str] = []
        reasons: list[str] = []

        for cid in codec_ids:
            recipe = default_recipe_for_codec(cid)
            if codecs is not None and cid in codecs:
                c_impl = codecs[cid]
                sv = c_impl.check_support(topo, hw)
                codec_verdicts[cid] = sv
                warnings.extend(sv.warnings)
                if not sv.supported:
                    reasons.append(f"Codec '{cid}' unsupported: {sv.reason}")
                    continue
                supported_codecs.append(cid)
                stage_estimates.extend(c_impl.plan_resources(topo, recipe, hw, persistence))
            else:
                # Pure-core client mode: check sm_80 FP8 & sm_120 NVFP4 guards without importing engine
                if cid == "fp8" and hw.compute_capability < (8, 0):
                    sv = SupportVerdict(
                        supported=False,
                        reason=f"FP8 requires CUDA >= sm_80 (found sm_{hw.compute_capability[0]}{hw.compute_capability[1]})",
                    )
                    codec_verdicts[cid] = sv
                    reasons.append(f"Codec 'fp8' unsupported: {sv.reason}")
                    continue
                if cid == "nvfp4" and hw.compute_capability < (12, 0):
                    sv = SupportVerdict(
                        supported=False,
                        reason=f"NVFP4 requires Blackwell CUDA >= sm_120 (found sm_{hw.compute_capability[0]}{hw.compute_capability[1]})",
                    )
                    codec_verdicts[cid] = sv
                    reasons.append(f"Codec 'nvfp4' unsupported: {sv.reason}")
                    continue
                if cid == "fp8" and hw.compute_capability in ((12, 0), (8, 0), (8, 6)):
                    w = (
                        f"Compute capability sm_{hw.compute_capability[0]}{hw.compute_capability[1]}: "
                        "FP8_DYNAMIC verified natively in PyTorch; vLLM runtime check warns on non-8.9/9.0 targets."
                    )
                    sv = SupportVerdict(supported=True, warnings=(w,))
                    warnings.append(w)
                else:
                    sv = SupportVerdict(supported=True)
                codec_verdicts[cid] = sv
                supported_codecs.append(cid)
                stage_estimates.extend(
                    estimate_codec_stage_costs(
                        cid,
                        topo,
                        hw,
                        persistence,
                        recipe=recipe,
                        suite=eff_suite,
                        user_topics=user_topics,
                        probe=probe,
                    )
                )

        # Aggregate 5D peak across sequential GPU stages + cumulative export & scratch disk
        peak_vram = max((s.resources.vram_bytes for s in stage_estimates), default=0)
        peak_ram = max((s.resources.ram_plus_shm_bytes for s in stage_estimates), default=0)
        peak_scratch = sum(s.resources.scratch_disk_bytes for s in stage_estimates)
        peak_export = sum(s.resources.export_disk_bytes for s in stage_estimates)
        peak_vec = ResourceVector(
            vram_bytes=peak_vram,
            ram_plus_shm_bytes=peak_ram,
            scratch_disk_bytes=peak_scratch,
            export_disk_bytes=peak_export,
            gpu_tokens=1 if supported_codecs else 0,
        )

        # Check minimum 1-layer VRAM feasibility
        min_layer_vram = max(int(0.5 * GIB), int(max_layer_b * 2.5 + 0.8 * GIB))
        v_use = hw.v_use_bytes
        m_use = hw.m_use_bytes
        d_scratch = hw.d_scratch_use_bytes
        d_export = hw.d_export_use_bytes

        utilization = {
            "vram": round(peak_vram / max(1, v_use), 4) if v_use > 0 else 1.0,
            "ram_plus_shm": round(peak_ram / max(1, m_use), 4) if m_use > 0 else 1.0,
            "scratch_disk": round(peak_scratch / max(1, d_scratch), 4) if d_scratch > 0 else 1.0,
            "export_disk": round(peak_export / max(1, d_export), 4) if d_export > 0 else (0.0 if peak_export == 0 else 1.0),
        }

        severity = VerdictSeverity.GREEN
        if not supported_codecs:
            severity = VerdictSeverity.RED
            reasons.append("No requested quantization codec is supported on this hardware.")
        if min_layer_vram > v_use:
            severity = VerdictSeverity.RED
            reasons.append(
                f"Single decoder layer ({min_layer_vram / GIB:.2f} GiB) exceeds V_use ({v_use / GIB:.2f} GiB)."
            )
        if peak_ram > m_use:
            severity = VerdictSeverity.RED
            reasons.append(
                f"Peak RAM+SHM ({peak_ram / GIB:.2f} GiB) exceeds M_use ({m_use / GIB:.2f} GiB)."
            )
        if peak_scratch > d_scratch:
            severity = VerdictSeverity.RED
            reasons.append(
                f"Scratch disk requirement ({peak_scratch / GIB:.2f} GiB) exceeds D_scratch_use ({d_scratch / GIB:.2f} GiB)."
            )
        if peak_export > d_export:
            severity = VerdictSeverity.RED
            reasons.append(
                f"Export disk requirement ({peak_export / GIB:.2f} GiB) exceeds D_export_use ({d_export / GIB:.2f} GiB)."
            )
        if eval_fp.offload_fraction > 0.75:
            severity = VerdictSeverity.RED
            reasons.append(
                f"CPU offload fraction {eval_fp.offload_fraction:.0%} exceeds 75% local threshold; use Cloud Server."
            )

        if severity != VerdictSeverity.RED:
            if peak_ram > int(0.80 * m_use):
                severity = VerdictSeverity.YELLOW
                reasons.append(
                    f"Tight RAM+SHM headroom ({peak_ram / GIB:.2f} GiB / {m_use / GIB:.2f} GiB M_use)."
                )
            if 0.45 <= eval_fp.offload_fraction <= 0.75:
                severity = VerdictSeverity.YELLOW
                reasons.append(
                    f"Significant PCIe offload ({eval_fp.offload_fraction:.0%}, O={eval_fp.offloaded_bytes / GIB:.1f} GiB)."
                )
            if peak_scratch > int(0.85 * d_scratch) or (peak_export > 0 and peak_export > int(0.85 * d_export)):
                severity = VerdictSeverity.YELLOW
                reasons.append("Disk headroom above 85% of safe usable budget.")

        time_est = estimate_job_time(
            topo,
            hw,
            supported_codecs or list(codec_ids),
            suite=eff_suite,
            user_topics=user_topics,
            probe=probe,
            gpu_resident_bytes=eval_fp.gpu_resident_bytes,
            offloaded_bytes=eval_fp.offloaded_bytes,
            cached_baseline=cached_baseline,
        )
        if time_est.decode_offload_warning:
            warnings.append(time_est.decode_offload_warning)
            if severity == VerdictSeverity.GREEN:
                severity = VerdictSeverity.YELLOW

        # Recommended handle mode for typical 4.8-bpw candidate
        typ_cand = max(64 * MIB, int(topo.param_count * 4.8 / 8.0))
        rec_handle = choose_planned_handle_mode(typ_cand, eval_fp, hw, persistence)

        return PreflightVerdict(
            severity=severity,
            reasons=tuple(reasons),
            estimated_duration_s=time_est.point_estimate_s,
            peak_resources=peak_vec,
            time_estimate=time_est,
            stage_estimates=tuple(stage_estimates),
            codec_verdicts=codec_verdicts,
            offload_fraction=round(eval_fp.offload_fraction, 4),
            offloaded_bytes=eval_fp.offloaded_bytes,
            gpu_resident_bytes=eval_fp.gpu_resident_bytes,
            recommended_handle_mode=rec_handle,
            dimension_utilization=utilization,
            warnings=tuple(warnings),
        )
