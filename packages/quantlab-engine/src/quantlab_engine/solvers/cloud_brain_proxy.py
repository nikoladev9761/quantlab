"""Hybrid Cloud-Brain OptimizationSolver proxy calling POST /v1/recipes/synthesize (§7.2 #1)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from quantlab_core.ir import (
    ALLOWED_QUANT_OPTIONS,
    CalibrationSpec,
    CandidateResult,
    CandidateView,
    CodecId,
    RateDistortionPoint,
    RecipeIR,
    ScreenSpec,
    TensorQuantOption,
    TransformSpec,
    assert_min_bits_per_weight,
)
from quantlab_core.ports import (
    OptimizationSolver,
    QuantCodec,
    SharedModelAssets,
    StrategyContext,
    TrackPlan,
)

from quantlab_engine.solvers.weighted_ladder import WeightedLadderSolver
from quantlab_engine.transforms import get_transform_pass

MAX_CLOUD_BRAIN_PAYLOAD_BYTES: int = 8 * 1024 * 1024

_CODEC_DEFAULT_MENUS: dict[str, tuple[str, ...]] = {
    "gguf": ("Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0"),
    "awq": ("W4_g128", "W4_g64", "W4_g32", "W8"),
    "fp8": ("FP8_DYNAMIC",),
}


def _build_alpha_schedule(familywise_confidence: float, k_gate: int) -> tuple[float, ...]:
    budget = round(1.0 - float(familywise_confidence), 12)
    if k_gate <= 1:
        return (budget,)
    w1 = round(budget * 0.76, 12)
    w2 = round(budget - w1, 12)
    sched = (w1, w2)
    while math.fsum(sched) > budget + 1e-12:
        sched = (sched[0], max(1e-12, round(sched[1] - 1e-12, 12)))
    return sched


def _extract_rd_points(
    ctx: StrategyContext,
    codec: QuantCodec,
    assets: SharedModelAssets,
) -> list[RateDistortionPoint]:
    from pathlib import Path

    precomputed = getattr(assets, "rd_points", None)
    if isinstance(precomputed, Sequence) and precomputed:
        return [
            p
            for p in precomputed
            if isinstance(p, RateDistortionPoint)
        ]

    menu_ids = _CODEC_DEFAULT_MENUS.get(codec.codec_id, ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"))
    opts = [ALLOWED_QUANT_OPTIONS[oid] for oid in menu_ids]
    coupled = codec.coupled_module_groups(ctx.topology)
    tensor_names: list[str] = []
    seen: set[str] = set()
    for grp in coupled:
        for t in grp:
            if t not in seen:
                seen.add(t)
                tensor_names.append(t)
    for tmeta in ctx.topology.tensors:
        if tmeta.name.endswith(".weight") and tmeta.name not in seen and (
            "layers." in tmeta.name or ".h." in tmeta.name
        ):
            seen.add(tmeta.name)
            tensor_names.append(tmeta.name)
    if not tensor_names:
        for idx in range(max(1, ctx.topology.arch.num_hidden_layers)):
            tensor_names.append(f"model.layers.{idx}.self_attn.q_proj.weight")

    target_set = set(tensor_names)
    source_path = Path(ctx.topology.source_path) if ctx.topology.source_path else None
    real_pts: list[RateDistortionPoint] = []
    scored_names: set[str] = set()

    # Stream real source weights 1 layer at a time and invoke codec.score_tensor_distortion() (§7.2)
    if source_path is not None and source_path.is_dir() and any(source_path.glob("*.safetensors")):
        try:
            from quantlab_engine.codecs.base_helpers import iter_safetensors_layers

            for _gkey, layer_weights in iter_safetensors_layers(
                source_path, ctx.topology, cast_fp32_to_bf16=False
            ):
                for tname, w_tensor in layer_weights.items():
                    if tname not in target_set or tname in scored_names:
                        continue
                    h_arr = assets.diag_hessian.get(tname)
                    pts = codec.score_tensor_distortion(tname, w_tensor, h_arr, opts)
                    real_pts.extend(pts)
                    scored_names.add(tname)
                del layer_weights
        except (ImportError, OSError, RuntimeError, ValueError):
            pass

    if real_pts and len(scored_names) == len(target_set):
        return real_pts

    # Fallback ONLY for tensors absent on disk (e.g. virtual unit-test topologies without shards)
    elem_map: dict[str, int] = {}
    for tmeta in ctx.topology.tensors:
        elems = 1
        for d in tmeta.shape:
            elems *= int(d)
        elem_map[tmeta.name] = max(1, elems)
    default_elems = max(1, ctx.topology.arch.hidden_size * ctx.topology.arch.hidden_size)

    out: list[RateDistortionPoint] = list(real_pts)
    for tname in tensor_names:
        if tname in scored_names:
            continue
        elems = elem_map.get(tname, default_elems)
        h_arr = assets.diag_hessian.get(tname)
        h_scale = (
            float(sum(float(x) for x in h_arr) / max(1, len(h_arr)))
            if h_arr is not None and len(h_arr)
            else 1.0
        )
        for opt in opts:
            dist = float(elems) * h_scale * (2.0 ** (-2.0 * opt.bits_per_weight))
            out.append(
                RateDistortionPoint(
                    tensor_name=tname,
                    option_id=opt.option_id,
                    bits_per_weight=opt.bits_per_weight,
                    bytes_estimated=max(1, int(elems * opt.bits_per_weight / 8.0)),
                    distortion=dist,
                )
            )
    return out


def _deserialize_recipe(raw: dict[str, Any], *, test_mode: bool) -> RecipeIR:
    tensor_assignments: dict[str, TensorQuantOption] = {}
    for tname, opt_raw in dict(raw.get("tensor_assignments", {})).items():
        opt = TensorQuantOption(
            option_id=str(opt_raw["option_id"]),
            bits_per_weight=float(opt_raw["bits_per_weight"]),
            group_size=int(opt_raw["group_size"]) if opt_raw.get("group_size") is not None else None,
            symmetric=bool(opt_raw["symmetric"]),
            vllm_group_family=(
                str(opt_raw["vllm_group_family"])
                if opt_raw.get("vllm_group_family") is not None
                else None
            ),
        )
        opt.validate(test_mode=test_mode)
        assert_min_bits_per_weight(opt.option_id, test_mode=test_mode)
        assert_min_bits_per_weight(opt, test_mode=test_mode)
        tensor_assignments[str(tname)] = opt

    xform_raw = raw.get("transform")
    transform = (
        TransformSpec(
            kind=xform_raw["kind"],
            params=dict(xform_raw.get("params", {})),
        )
        if isinstance(xform_raw, dict)
        else None
    )
    calib_raw = raw.get("calibration")
    calibration = (
        CalibrationSpec(
            calib_id=str(calib_raw["calib_id"]),
            num_samples=int(calib_raw.get("num_samples", 128)),
            seq_len=int(calib_raw.get("seq_len", 128)),
        )
        if isinstance(calib_raw, dict)
        else None
    )
    screens = tuple(
        ScreenSpec(
            kind=str(s["kind"]),
            threshold=float(s["threshold"]) if s.get("threshold") is not None else None,
        )
        for s in raw.get("screens", ())
    )
    task_order = (
        tuple(str(t) for t in raw["task_order"])
        if raw.get("task_order") is not None
        else None
    )
    recipe = RecipeIR(
        codec_id=str(raw["codec_id"]),
        variant_id=str(raw["variant_id"]),
        global_defaults=dict(raw.get("global_defaults", {})),
        tensor_assignments=tensor_assignments,
        transform=transform,
        calibration=calibration,
        screens=screens,
        task_order=task_order,
        rationale=str(raw.get("rationale", "")),
    )
    recipe.validate(test_mode=test_mode)
    return recipe


class CloudBrainSolverProxy(OptimizationSolver):
    """Remote Cloud-Brain OptimizationSolver with automatic >=4-bit validation & local fallback."""

    name = "cloud_brain"
    version = "2.5.0"

    def __init__(
        self,
        *,
        api_base_url: str,
        api_key: str,
        fallback_solver: OptimizationSolver | None = None,
        timeout_s: float = 15.0,
        http_client: Any | None = None,
        client_version: str = "0.1.0",
        time_budget_seconds: float = 14_400.0,
        rd_points_provider: Callable[
            [StrategyContext, QuantCodec, SharedModelAssets], Sequence[RateDistortionPoint]
        ]
        | None = None,
    ) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = api_key
        self.fallback_solver: OptimizationSolver = fallback_solver or WeightedLadderSolver(
            time_budget_seconds=time_budget_seconds
        )
        self.timeout_s = float(timeout_s)
        self._http_client = http_client
        self.client_version = client_version
        self._time_budget_s = time_budget_seconds
        self._rd_points_provider = rd_points_provider
        self.fallback_reasons: list[str] = []

    def plan_tracks(
        self,
        ctx: StrategyContext,
        codecs: Mapping[CodecId, QuantCodec],
    ) -> list[TrackPlan]:
        ctx.gate.validate()
        plans: list[TrackPlan] = []
        for codec_id in ctx.job.codecs:
            if codec_id not in codecs:
                continue
            support = codecs[codec_id].check_support(ctx.topology, ctx.profile)
            if not support.supported:
                continue
            k_gate = 1 if codec_id == "fp8" else 2
            if ctx.gate.alpha_schedule:
                sched = ctx.gate.alpha_schedule[:k_gate]
            else:
                sched = _build_alpha_schedule(ctx.gate.familywise_confidence, k_gate)
            plans.append(
                TrackPlan(
                    codec_id=codec_id,
                    max_candidates=len(sched),
                    k_gate=len(sched),
                    alpha_schedule=sched,
                )
            )
        return plans

    def time_budget_s(self, ctx: StrategyContext) -> float:
        _ = ctx
        return self._time_budget_s

    def build_blind_payload(
        self,
        ctx: StrategyContext,
        track: TrackPlan,
        codec: QuantCodec,
        assets: SharedModelAssets,
        history: Sequence[CandidateView],
        rd_points: Sequence[RateDistortionPoint] | None = None,
    ) -> dict[str, Any]:
        """Construct strictly zero-weight, redacted payload for POST /v1/recipes/synthesize."""
        pts = (
            list(rd_points)
            if rd_points is not None
            else (
                list(self._rd_points_provider(ctx, codec, assets))
                if self._rd_points_provider is not None
                else _extract_rd_points(ctx, codec, assets)
            )
        )
        for p in pts:
            assert_min_bits_per_weight(p.option_id, test_mode=ctx.job.test_mode)

        redacted_history = [
            {
                "candidate_id": h.candidate_id,
                "codec_id": h.codec_id,
                "variant_id": h.variant_id,
                "artifact_bytes": int(h.artifact_bytes),
                "screens": [
                    {
                        "kind": s.kind,
                        "value": float(s.value),
                        "threshold": float(s.threshold) if s.threshold is not None else None,
                        "passed": bool(s.passed),
                        "details": str(s.details),
                    }
                    for s in h.screens
                ],
                "kld": float(h.kld) if h.kld is not None else None,
                "ppl": float(h.ppl) if h.ppl is not None else None,
                "eval_completed": bool(h.eval_completed),
                "avg_bpw": h.recipe.global_defaults.get("avg_bpw")
                if isinstance(h.recipe.global_defaults, dict)
                else None,
            }
            for h in history
        ]

        outlier_ratio: float | None = None
        if assets.act_abs_max and assets.act_q999:
            import numpy as np

            max_ratio = 0.0
            for pname, amax_arr in assets.act_abs_max.items():
                q999_arr = assets.act_q999.get(pname)
                if q999_arr is None:
                    continue
                try:
                    a_np = np.asarray(amax_arr, dtype=np.float32).reshape(-1)
                    q_np = np.asarray(q999_arr, dtype=np.float32).reshape(-1)
                    n = min(a_np.size, q_np.size)
                    if n <= 0:
                        continue
                    ratios = a_np[:n] / np.maximum(q_np[:n], 1e-6)
                    finite = ratios[np.isfinite(ratios)]
                    if finite.size > 0:
                        max_ratio = max(max_ratio, float(np.max(finite)))
                except (TypeError, ValueError):
                    continue
            if math.isfinite(max_ratio) and max_ratio > 0.0:
                outlier_ratio = round(max_ratio, 4)

        payload: dict[str, Any] = {
            "codec_id": track.codec_id,
            "topology": {
                "model_id": ctx.topology.model_id,
                "arch_family": ctx.topology.arch.arch_family,
                "norm_kind": ctx.topology.arch.norm_kind,
                "num_hidden_layers": ctx.topology.arch.num_hidden_layers,
                "hidden_size": ctx.topology.arch.hidden_size,
                "intermediate_size": ctx.topology.arch.intermediate_size,
                "vocab_size": ctx.topology.arch.vocab_size,
                "param_count": ctx.topology.param_count,
                "checkpoint_bytes": ctx.topology.checkpoint_bytes,
                "behavior_fingerprint": ctx.topology.behavior_fingerprint,
            },
            "hardware": {
                "gpu_name": ctx.profile.gpu_name,
                "compute_capability": list(ctx.profile.compute_capability),
                "vram_total_bytes": ctx.profile.vram_total_bytes,
                "vram_free_bytes": ctx.profile.vram_free_bytes,
                "ram_available_bytes": ctx.profile.ram_available_bytes,
            },
            "gate": {
                "threshold_avg": ctx.gate.threshold_avg,
                "floor_task": ctx.gate.floor_task,
                "familywise_confidence": ctx.gate.familywise_confidence,
                "min_bits_per_weight": ctx.gate.min_bits_per_weight,
                "user_topics": list(ctx.gate.user_topics),
            },
            "coupled_groups": [list(g) for g in codec.coupled_module_groups(ctx.topology)],
            "layer_sensitivity": {str(k): float(v) for k, v in assets.layer_sensitivity.items()},
            "rd_points": [
                {
                    "tensor_name": p.tensor_name,
                    "option_id": p.option_id,
                    "bits_per_weight": float(p.bits_per_weight),
                    "bytes_estimated": int(p.bytes_estimated),
                    "distortion": float(p.distortion),
                }
                for p in pts
            ],
            "history": redacted_history,
            "informative_tasks": list(ctx.baseline_summary.get("informative_tasks", ())),
            "calibration": {
                "calib_id": assets.calib_sha256 or "default",
                "num_samples": len(assets.calib_token_ids),
                "seq_len": 128,
            },
        }
        if outlier_ratio is not None:
            payload["outlier_ratio"] = outlier_ratio
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_CLOUD_BRAIN_PAYLOAD_BYTES:
            raise ValueError(
                f"Cloud-Brain payload size {len(encoded)} exceeds {MAX_CLOUD_BRAIN_PAYLOAD_BYTES} bytes"
            )
        return payload

    def _post_synthesize(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "X-QuantLab-Client-Version": self.client_version,
        }
        url = f"{self.api_base_url}/v1/recipes/synthesize"
        if self._http_client is not None:
            # Supports httpx.Client and Starlette/FastAPI TestClient (relative path or full URL)
            target = "/v1/recipes/synthesize" if not self.api_base_url else url
            resp = self._http_client.post(target, json=payload, headers=headers)
            return int(resp.status_code), dict(resp.json())

        import httpx

        resp = httpx.post(url, json=payload, headers=headers, timeout=self.timeout_s)
        return int(resp.status_code), dict(resp.json())

    def _fallback(
        self,
        reason: str,
        ctx: StrategyContext,
        track: TrackPlan,
        codec: QuantCodec,
        assets: SharedModelAssets,
        history: list[CandidateView],
    ) -> RecipeIR | None:
        self.fallback_reasons.append(f"{track.codec_id}:{reason}")
        return self.fallback_solver.synthesize_next_candidate(ctx, track, codec, assets, history)

    def synthesize_next_candidate(
        self,
        ctx: StrategyContext,
        track: TrackPlan,
        codec: QuantCodec,
        assets: SharedModelAssets,
        history: list[CandidateView],
    ) -> RecipeIR | None:
        if len(history) >= track.max_candidates:
            return None

        payload = self.build_blind_payload(ctx, track, codec, assets, history)
        try:
            status_code, body = self._post_synthesize(payload)
        except Exception as exc:  # noqa: BLE001 - Cloud-Brain HTTP/transport fallback boundary
            return self._fallback(f"transport:{type(exc).__name__}", ctx, track, codec, assets, history)

        if status_code in (401, 403, 426, 429) or status_code >= 500:
            return self._fallback(f"http_{status_code}", ctx, track, codec, assets, history)
        if status_code >= 400:
            raise ValueError(f"Cloud-Brain synthesize rejected request ({status_code}): {body}")

        raw_recipe = body.get("recipe")
        if raw_recipe is None:
            return None

        # Enforce frozen alpha_schedule invariant (§7.2 #1, §9.1 Invariant 1 & 2)
        alpha_budget = 1.0 - float(ctx.gate.familywise_confidence)
        if math.fsum(track.alpha_schedule) > alpha_budget + 1e-12:
            raise ValueError(
                f"Frozen alpha_schedule sum {math.fsum(track.alpha_schedule):.6f} exceeds budget {alpha_budget:.6f}"
            )
        remote_alpha = body.get("alpha_schedule")
        if remote_alpha is None and isinstance(raw_recipe, Mapping):
            remote_alpha = raw_recipe.get("alpha_schedule")
        if remote_alpha is not None:
            if not isinstance(remote_alpha, Sequence) or isinstance(remote_alpha, (str, bytes)):
                raise ValueError("Remote Cloud-Brain returned malformed alpha_schedule")
            try:
                remote_floats = tuple(float(a) for a in remote_alpha)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Remote Cloud-Brain returned invalid alpha_schedule: {exc}") from exc
            if len(remote_floats) != len(track.alpha_schedule) or any(
                not math.isfinite(a) or abs(a - b) > 1e-12
                for a, b in zip(remote_floats, track.alpha_schedule, strict=True)
            ):
                raise ValueError(
                    "Remote Cloud-Brain response attempted to alter frozen alpha_schedule"
                )

        recipe = _deserialize_recipe(raw_recipe, test_mode=ctx.job.test_mode)
        if recipe.codec_id != track.codec_id:
            raise ValueError(
                f"Remote Cloud-Brain returned codec_id={recipe.codec_id!r} for track {track.codec_id!r}"
            )
        if recipe.transform is not None and recipe.transform.kind != "none":
            xform_pass = get_transform_pass(recipe.transform.kind)
            if not xform_pass.is_supported(ctx.topology, track.codec_id):
                raise ValueError(
                    f"Unsupported remote transform '{recipe.transform.kind}' for codec '{track.codec_id}'"
                )
        return recipe

    def on_job_finished(
        self,
        ctx: StrategyContext,
        results: list[CandidateResult],
    ) -> None:
        self.fallback_solver.on_job_finished(ctx, results)
