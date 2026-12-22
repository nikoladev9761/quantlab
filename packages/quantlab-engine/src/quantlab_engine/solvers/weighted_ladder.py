"""WeightedLadderSolver implementing blind >=4-bit ascending search (§5.3, Invariant 2)."""

from __future__ import annotations

from collections.abc import Mapping

from quantlab_core.ir import (
    ALLOWED_QUANT_OPTIONS,
    CalibrationSpec,
    CandidateResult,
    CandidateView,
    CodecId,
    RecipeIR,
    ScreenSpec,
)
from quantlab_core.ports import (
    OptimizationSolver,
    QuantCodec,
    SharedModelAssets,
    StrategyContext,
    TrackPlan,
)

DEFAULT_LADDER_ALPHA: tuple[float, ...] = (0.026, 0.014, 0.007, 0.003)

CODEC_LADDERS: dict[str, tuple[str, ...]] = {
    "fp8": ("FP8_DYNAMIC",),
    "gguf": ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"),
    "awq": ("W4_g128", "W4_g64", "W4_g32", "W8"),
    "nvfp4": ("NVFP4", "NVFP4+edges_bf16", "NVFP4+attn_bf16", "NVFP4+mlp_core"),
}


def _nvfp4_ignore_patterns(rung_id: str, num_layers: int, *, is_moe: bool = False) -> list[str]:
    """Return blind structural ignore patterns for conservative NVFP4 fallback rungs.

    On MoE checkpoints, vLLM's FusedMoE requires all projections inside a routed-expert layer
    (gate_proj, up_proj, down_proj) to share one quantization scheme; therefore MoE fallback
    rungs protect whole sensitive decoder layers (plus shared_expert.down_proj / self_attn)
    instead of selectively leaving only routed experts' down_proj unquantized.
    """
    if rung_id == "NVFP4":
        return []
    last = f"layers.{max(0, num_layers - 1)}."
    if is_moe:
        if rung_id == "NVFP4+edges_bf16":
            return ["shared_expert.down_proj", "layers.0.", "layers.1.", last]
        if rung_id == "NVFP4+attn_bf16":
            return ["self_attn", "shared_expert.down_proj", "layers.0.", "layers.1.", last]
        if rung_id == "NVFP4+mlp_core":
            edge_layers = [
                f"layers.{i}."
                for i in range(num_layers)
                if i < num_layers // 4 or i >= (3 * num_layers) // 4
            ]
            return ["self_attn", "shared_expert.down_proj", *edge_layers]
        return []
    if rung_id == "NVFP4+edges_bf16":
        return ["down_proj", "layers.0.", "layers.1.", last]
    if rung_id == "NVFP4+attn_bf16":
        return ["self_attn", "down_proj", "layers.0.", "layers.1.", last]
    if rung_id == "NVFP4+mlp_core":
        edge_layers = [
            f"layers.{i}."
            for i in range(num_layers)
            if i < num_layers // 4 or i >= (3 * num_layers) // 4
        ]
        return ["self_attn", "down_proj", *edge_layers]
    return []


class WeightedLadderSolver(OptimizationSolver):
    """Default local blind optimization solver iterating strictly >=4-bit ladders."""

    name = "weighted_ladder"
    version = "2.5.0"

    def __init__(self, *, time_budget_seconds: float = 14_400.0) -> None:
        self._time_budget_s = time_budget_seconds

    def plan_tracks(
        self,
        ctx: StrategyContext,
        codecs: Mapping[CodecId, QuantCodec],
    ) -> list[TrackPlan]:
        ctx.gate.validate()
        plans: list[TrackPlan] = []
        base_schedule = ctx.gate.alpha_schedule or DEFAULT_LADDER_ALPHA

        for codec_id in ctx.job.codecs:
            if codec_id not in codecs:
                continue
            support = codecs[codec_id].check_support(ctx.topology, ctx.profile)
            if not support.supported:
                continue
            ladder = CODEC_LADDERS.get(codec_id, ())
            k = min(len(ladder) if ladder else len(base_schedule), len(base_schedule))
            sched = base_schedule[:k]
            plans.append(
                TrackPlan(
                    codec_id=codec_id,
                    max_candidates=max(1, len(ladder)),
                    k_gate=max(1, k),
                    alpha_schedule=sched,
                )
            )
        return plans

    def time_budget_s(self, ctx: StrategyContext) -> float:
        return self._time_budget_s

    def synthesize_next_candidate(
        self,
        ctx: StrategyContext,
        track: TrackPlan,
        codec: QuantCodec,
        assets: SharedModelAssets,
        history: list[CandidateView],
    ) -> RecipeIR | None:
        # Invariant 2: depends ONLY on StrategyContext + redacted CandidateView list
        ladder = CODEC_LADDERS.get(track.codec_id, ())
        tried_count = len(history)
        if tried_count >= track.max_candidates or tried_count >= len(ladder):
            return None

        rung_id = ladder[tried_count]
        option_id = "NVFP4" if track.codec_id == "nvfp4" else rung_id
        opt = ALLOWED_QUANT_OPTIONS[option_id]
        opt.validate(test_mode=ctx.job.test_mode)

        use_imatrix = track.codec_id == "gguf" and bool(assets.diag_hessian)
        variant_id = f"{rung_id}+imatrix" if use_imatrix else rung_id
        screens = (
            (ScreenSpec(kind="kld_topk_tail", threshold=0.25),)
            if assets.kld_tail_ref_path is not None
            else ()
        )
        if track.codec_id == "fp8":
            ignore = ["lm_head", "model.embed_tokens", "model.norm"]
        elif track.codec_id == "nvfp4":
            ignore = _nvfp4_ignore_patterns(
                rung_id,
                ctx.topology.arch.num_hidden_layers,
                is_moe=ctx.topology.arch.is_moe,
            )
        else:
            ignore = []
        recipe = RecipeIR(
            codec_id=track.codec_id,
            variant_id=variant_id,
            global_defaults={
                "option": option_id,
                "use_imatrix": use_imatrix,
                "ignore": ignore,
            },
            tensor_assignments={"*": opt},
            transform=None,
            calibration=CalibrationSpec(calib_id=assets.calib_sha256, num_samples=len(assets.calib_token_ids), seq_len=128),
            screens=screens,
            task_order=tuple(ctx.baseline_summary.get("informative_tasks", ())),
            rationale=f"WeightedLadder step {tried_count + 1}/{len(ladder)}: {variant_id}",
        )
        recipe.validate(test_mode=ctx.job.test_mode)
        return recipe

    def on_job_finished(
        self,
        ctx: StrategyContext,
        results: list[CandidateResult],
    ) -> None:
        _ = ctx, results
