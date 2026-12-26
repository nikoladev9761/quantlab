"""Unit tests for M6 engine TransformPass, logit parity, and CloudBrainSolverProxy."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest
from quantlab_core.ir import (
    ArchitectureSpec,
    CandidateResult,
    GateDecision,
    GatePolicy,
    HardwareProfile,
    JobSpec,
    ModelTopology,
    RecipeIR,
    TransformSpec,
)
from quantlab_core.ports import SharedModelAssets, StrategyContext, redact_candidate_view
from quantlab_engine.codecs.gguf import GGUFCodec
from quantlab_engine.solvers import CloudBrainSolverProxy, get_solver
from quantlab_engine.transforms import (
    HadamardRotateTransform,
    SmoothScaleTransform,
    TransformParityError,
    build_block_hadamard,
    verify_transform_logit_parity,
)


def _dummy_topo(*, norm_kind: str = "rmsnorm", arch_family: str = "llama") -> ModelTopology:
    return ModelTopology(
        model_id="test/tiny-llama",
        source_path="/models/tiny",
        behavior_fingerprint="fp-test-123",
        arch=ArchitectureSpec(
            arch_family=arch_family,
            model_type=arch_family,
            norm_kind=norm_kind,  # type: ignore[arg-type]
            tie_word_embeddings=True,
            gguf_arch="llama",
            num_hidden_layers=4,
            hidden_size=64,
            intermediate_size=128,
            vocab_size=1000,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        ),
        checkpoint_bytes=64 * 1024 * 1024,
        param_count=32_000_000,
        dtypes=("BF16",),
        max_layer_bytes=8 * 1024 * 1024,
        non_layer_bytes=4 * 1024 * 1024,
    )


def _dummy_hw() -> HardwareProfile:
    return HardwareProfile(
        gpu_name="RTX 5070 Ti",
        gpu_uuid="gpu-0",
        compute_capability=(12, 0),
        vram_total_bytes=16 * 1024**3,
        vram_free_bytes=15 * 1024**3,
        ram_total_bytes=32 * 1024**3,
        ram_available_bytes=26 * 1024**3,
        shm_bytes=8 * 1024**3,
        scratch_free_bytes=100 * 1024**3,
        export_free_bytes=100 * 1024**3,
        logical_cores=16,
    )


def _synthetic_layer_tensors(dim: int = 64, inter: int = 128) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    p = "model.layers.0."
    tensors = {
        f"{p}input_layernorm.weight": rng.uniform(0.5, 1.5, size=(dim,)).astype(np.float32),
        f"{p}self_attn.q_proj.weight": rng.normal(0.0, 0.2, size=(dim, dim)).astype(np.float32),
        f"{p}self_attn.k_proj.weight": rng.normal(0.0, 0.2, size=(dim, dim)).astype(np.float32),
        f"{p}self_attn.v_proj.weight": rng.normal(0.0, 0.2, size=(dim, dim)).astype(np.float32),
        f"{p}self_attn.o_proj.weight": rng.normal(0.0, 0.2, size=(dim, dim)).astype(np.float32),
        f"{p}post_attention_layernorm.weight": rng.uniform(0.5, 1.5, size=(dim,)).astype(np.float32),
        f"{p}mlp.gate_proj.weight": rng.normal(0.0, 0.2, size=(inter, dim)).astype(np.float32),
        f"{p}mlp.up_proj.weight": rng.normal(0.0, 0.2, size=(inter, dim)).astype(np.float32),
        f"{p}mlp.down_proj.weight": rng.normal(0.0, 0.2, size=(dim, inter)).astype(np.float32),
    }
    hess = {
        k: rng.uniform(0.5, 5.0, size=(v.shape[1],)).astype(np.float32)
        for k, v in tensors.items()
        if "proj.weight" in k
    }
    return tensors, hess


def test_smooth_scale_transform_folds_rescales_hessian_and_checks_parity() -> None:
    xform = SmoothScaleTransform()
    assert xform.is_supported(_dummy_topo(norm_kind="rmsnorm"), "gguf") is True
    assert xform.is_supported(_dummy_topo(norm_kind="layernorm"), "fp8") is True
    assert xform.is_supported(_dummy_topo(norm_kind="rmsnorm"), "awq") is False

    tensors, hess = _synthetic_layer_tensors()
    spec = TransformSpec(kind="smooth_scale", params={"alpha": 0.5, "min_scale": 0.25, "max_scale": 4.0})
    folded, folded_h = xform.fold_layer(0, tensors, hess, spec)

    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(4, 64)).astype(np.float32)
    delta = verify_transform_logit_parity(tensors, folded, x, norm_kind="rmsnorm", max_delta=1e-3)
    assert delta < 1e-3

    # Verify analytical diag_hessian rescaling: h' = h / s^2 where s = q_proj_folded / q_proj_orig
    w_orig = tensors["model.layers.0.self_attn.q_proj.weight"]
    w_fold = folded["model.layers.0.self_attn.q_proj.weight"]
    s_inferred = w_fold[0, :] / w_orig[0, :]
    np.testing.assert_allclose(
        folded_h["model.layers.0.self_attn.q_proj.weight"],
        hess["model.layers.0.self_attn.q_proj.weight"] / (s_inferred * s_inferred),
        rtol=1e-5,
        atol=1e-5,
    )

    # Corrupted transform triggers TransformParityError
    tampered = dict(folded)
    tampered["model.layers.0.self_attn.q_proj.weight"] = w_fold + 0.5
    with pytest.raises(TransformParityError):
        verify_transform_logit_parity(tensors, tampered, x, norm_kind="rmsnorm", max_delta=1e-3)


def test_hadamard_rotate_transform_rmsnorm_only_orthogonal_and_parity() -> None:
    rot = HadamardRotateTransform()
    assert rot.is_supported(_dummy_topo(norm_kind="rmsnorm"), "gguf") is True
    assert rot.is_supported(_dummy_topo(norm_kind="rmsnorm"), "fp8") is True
    assert rot.is_supported(_dummy_topo(norm_kind="layernorm"), "gguf") is False
    assert rot.is_supported(_dummy_topo(norm_kind="rmsnorm"), "awq") is False

    q = build_block_hadamard(64, 32)
    np.testing.assert_allclose(q.T @ q, np.eye(64, dtype=np.float32), atol=1e-5)

    tensors, hess = _synthetic_layer_tensors()
    spec = TransformSpec(kind="hadamard_rotate", params={"block_size": 32, "rotate_residual": True})
    folded, folded_h = rot.fold_layer(0, tensors, hess, spec)

    rng = np.random.default_rng(9)
    x = rng.normal(0.0, 1.0, size=(3, 64)).astype(np.float32)
    delta = verify_transform_logit_parity(
        tensors,
        folded,
        x,
        norm_kind="rmsnorm",
        max_delta=1e-3,
        rotated_input_block_size=32,
    )
    assert delta < 1e-3

    # Trace conservation of rotated diagonal Hessian: absorbing g into W' = W diag(g) Q^T
    # rescales linear input by 1/g, so sum(h') == sum(h / g^2) (§3.2).
    g = tensors["model.layers.0.input_layernorm.weight"]
    h_eff_sum = float(np.sum(hess["model.layers.0.self_attn.q_proj.weight"] / np.maximum(g * g, 1e-12)))
    h_rot_sum = float(np.sum(folded_h["model.layers.0.self_attn.q_proj.weight"]))
    assert abs(h_rot_sum - h_eff_sum) < 1e-3


class _MockResponse:
    def __init__(self, status_code: int, body: dict) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> dict:
        return self._body


class _MockHttpClient:
    def __init__(self, responder) -> None:
        self.responder = responder
        self.calls: list[tuple[str, dict, dict]] = []

    def post(self, url: str, json: dict, headers: dict):
        self.calls.append((url, json, headers))
        return self.responder(url, json, headers)


def _make_ctx_and_assets() -> tuple[StrategyContext, SharedModelAssets, GGUFCodec]:
    topo = _dummy_topo()
    hw = _dummy_hw()
    gate = GatePolicy(threshold_avg=0.95, floor_task=0.90, familywise_confidence=0.95)
    job = JobSpec(job_id="job-m6-proxy", model_source="/models/tiny", codecs=("gguf",))
    ctx = StrategyContext(
        job=job,
        topology=topo,
        profile=hw,
        gate=gate,
        baseline_summary={"informative_tasks": ["arc_challenge", "hellaswag"]},
    )
    assets = SharedModelAssets(
        model_fingerprint=topo.behavior_fingerprint,
        calib_sha256="calib-abc",
        kld_key="kld-abc",
        calib_token_ids=[[1, 2, 3]],
        layer_sensitivity={0: 2.0, 1: 1.8, 2: 1.0, 3: 1.9},
    )
    return ctx, assets, GGUFCodec()


def test_cloud_brain_proxy_blind_payload_valid_recipe_sub4_reject_and_fallbacks() -> None:
    ctx, assets, codec = _make_ctx_and_assets()

    def _valid_responder(_url, _payload, _hdrs):
        return _MockResponse(
            200,
            {
                "recipe": {
                    "codec_id": "gguf",
                    "variant_id": "pareto-mckp-4.95bpw",
                    "global_defaults": {"option": "Q4_K_M", "avg_bpw": 4.95},
                    "tensor_assignments": {
                        "model.layers.0.self_attn.q_proj.weight": {
                            "option_id": "Q6_K",
                            "bits_per_weight": 6.5625,
                            "group_size": 16,
                            "symmetric": False,
                            "vllm_group_family": None,
                        },
                        "model.layers.2.self_attn.q_proj.weight": {
                            "option_id": "Q4_K_S",
                            "bits_per_weight": 4.5,
                            "group_size": 32,
                            "symmetric": False,
                            "vllm_group_family": None,
                        },
                    },
                    "transform": {"kind": "smooth_scale", "params": {"alpha": 0.5}},
                    "calibration": {"calib_id": "calib-abc", "num_samples": 1, "seq_len": 128},
                    "screens": [{"kind": "kld_topk_tail", "threshold": 0.06}],
                    "task_order": ["arc_challenge", "hellaswag"],
                    "rationale": "Cloud-Brain Pareto",
                }
            },
        )

    client = _MockHttpClient(_valid_responder)
    proxy = get_solver(
        "cloud_brain",
        api_base_url="https://api.quantlab.example",
        api_key="ql_live_test",
        http_client=client,
    )
    assert isinstance(proxy, CloudBrainSolverProxy)
    tracks = proxy.plan_tracks(ctx, {"gguf": codec})
    assert len(tracks) == 1
    track = tracks[0]
    assert track.k_gate == 2
    assert math.fsum(track.alpha_schedule) <= 0.05 + 1e-12

    # Invariant 2: Blind payload is bit-identical across wildly different gated CandidateResults
    base_recipe = RecipeIR(
        codec_id="gguf",
        variant_id="Q4_K_M",
        global_defaults={"option": "Q4_K_M"},
        tensor_assignments={},
        transform=None,
        calibration=None,
        screens=(),
        task_order=None,
        rationale="r",
    )
    res_hi = CandidateResult(
        candidate_id="c1",
        codec_id="gguf",
        variant_id="Q4_K_M",
        recipe=base_recipe,
        handle_kind="shm_buffer",
        artifact_bytes=12345,
        artifact_paths=(),
        screens=(),
        kld=0.02,
        ppl=6.1,
        gate_decision=GateDecision(True, "PASS", 0.038, 0.99, 0.97, 0.95, ()),
    )
    res_lo = replace(
        res_hi,
        gate_decision=GateDecision(False, "NO_PASS", 0.038, 0.72, 0.65, 0.95, (), aborted_after="arc"),
    )
    p1 = json.dumps(proxy.build_blind_payload(ctx, track, codec, assets, [redact_candidate_view(res_hi)]), sort_keys=True)
    p2 = json.dumps(proxy.build_blind_payload(ctx, track, codec, assets, [redact_candidate_view(res_lo)]), sort_keys=True)
    assert p1 == p2
    assert "lb_avg" not in p1 and "PASS" not in p1 and "weights" not in p1

    recipe = proxy.synthesize_next_candidate(ctx, track, codec, assets, [])
    assert recipe is not None
    assert recipe.variant_id == "pareto-mckp-4.95bpw"
    assert recipe.tensor_assignments["model.layers.0.self_attn.q_proj.weight"].option_id == "Q6_K"

    # Sub-4-bit remote recipe must ALWAYS be rejected locally
    def _sub4_responder(_url, _payload, _hdrs):
        return _MockResponse(
            200,
            {
                "recipe": {
                    "codec_id": "gguf",
                    "variant_id": "sneaky-Q2_K",
                    "global_defaults": {"option": "Q4_K_M"},
                    "tensor_assignments": {
                        "model.layers.0.self_attn.q_proj.weight": {
                            "option_id": "Q2_K",
                            "bits_per_weight": 2.5625,
                            "group_size": 16,
                            "symmetric": False,
                            "vllm_group_family": None,
                        }
                    },
                    "transform": None,
                    "calibration": None,
                    "screens": [],
                    "task_order": None,
                    "rationale": "bad",
                }
            },
        )

    bad_proxy = CloudBrainSolverProxy(
        api_base_url="https://api.quantlab.example",
        api_key="ql_live_test",
        http_client=_MockHttpClient(_sub4_responder),
    )
    with pytest.raises(ValueError, match="Precision floor violated"):
        bad_proxy.synthesize_next_candidate(ctx, track, codec, assets, [])

    # Graceful fallback on 401, 429, and network error stays within frozen alpha_schedule
    for status in (401, 429, 503):
        fb_proxy = CloudBrainSolverProxy(
            api_base_url="https://api.quantlab.example",
            api_key="ql_live_test",
            http_client=_MockHttpClient(lambda _u, _p, _h, st=status: _MockResponse(st, {"error": "err"})),
        )
        fb_recipe = fb_proxy.synthesize_next_candidate(ctx, track, codec, assets, [])
        assert fb_recipe is not None
        assert fb_recipe.variant_id.startswith("Q4_K_M")
        assert fb_proxy.fallback_reasons == [f"gguf:http_{status}"]

    def _conn_err(_u, _p, _h):
        raise ConnectionError("offline")

    off_proxy = CloudBrainSolverProxy(
        api_base_url="https://api.quantlab.example",
        api_key="ql_live_test",
        http_client=_MockHttpClient(_conn_err),
    )
    off_recipe = off_proxy.synthesize_next_candidate(ctx, track, codec, assets, [])
    assert off_recipe is not None
    assert off_proxy.fallback_reasons == ["gguf:transport:ConnectionError"]
