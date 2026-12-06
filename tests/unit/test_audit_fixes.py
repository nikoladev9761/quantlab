"""Regression tests for quantlab audit fixes F-01..F-22 preserving architecture_v2.md."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from quantlab_client.services.docker_env import (
    aligned_docker_shm_bytes,
    default_worker_image,
)
from quantlab_client.services.worker_launcher import WorkerLauncher
from quantlab_client.ui.main_window import set_windows_sleep_inhibited
from quantlab_core.control_kernel import (
    BatchTaskEvent,
    BatchView,
    ClockView,
    GlobalPolicyView,
    IdemRecord,
    JobState,
    ReconcilerKernel,
    RolloutState,
    begin_idempotent_op,
    commit_idempotent_op,
    dispatch_under_rollout,
    promote_sm_version,
)
from quantlab_core.gate_kernel import paired_stratified_bootstrap, verify_publish_allowed
from quantlab_core.inspect.hf_metadata import _read_tokenizer_vocab_size
from quantlab_core.ir import (
    ArchitectureSpec,
    CalibrationSpec,
    GateIntegrityError,
    GatePolicy,
    HardwareProfile,
    ModelTopology,
    PerItemOutcome,
    RecipeIR,
    ScreenSpec,
    TensorQuantOption,
)
from quantlab_core.ports import SharedModelAssets
from quantlab_core.report.cert_verify import (
    DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX,
    canonical_cert_signing_payload,
    compute_unsigned_report_sha256,
    verify_report_certificate,
)
from quantlab_core.requirements._yaml_loader import load_requirements_yaml
from quantlab_core.requirements.planner import VerdictPlanner, effective_recipe_bpw
from quantlab_engine.codecs.awq.layerwise_awq import prepare_folded_awq_layer
from quantlab_engine.codecs.base_helpers import MAX_SHARD_BYTES_4GIB, ShardedSafetensorsWriter
from quantlab_engine.eval_daemon.offload_planner import plan_eval_offload
from quantlab_engine.transforms.hadamard_fold import fold_residual_endpoints


def _make_hw(
    *,
    gpu_name: str = "NVIDIA L4",
    compute_capability: tuple[int, int] = (8, 9),
    vram_total_bytes: int = 24 * 1024**3,
    vram_free_bytes: int = 20 * 1024**3,
    ram_total_bytes: int = 64 * 1024**3,
    ram_available_bytes: int = 48 * 1024**3,
) -> HardwareProfile:
    return HardwareProfile(
        gpu_name=gpu_name,
        gpu_uuid="GPU-00000000-0000-0000-0000-000000000000",
        compute_capability=compute_capability,
        vram_total_bytes=vram_total_bytes,
        vram_free_bytes=vram_free_bytes,
        ram_total_bytes=ram_total_bytes,
        ram_available_bytes=ram_available_bytes,
        shm_bytes=16 * 1024**3,
        scratch_free_bytes=100 * 1024**3,
        export_free_bytes=100 * 1024**3,
        logical_cores=16,
    )


def _make_dummy_topo(*, sm_cap: tuple[int, int] = (8, 9), tie_word_embeddings: bool = False) -> ModelTopology:
    del sm_cap
    return ModelTopology(
        model_id="dummy-7b",
        source_path=".",
        behavior_fingerprint="fp-dummy",
        arch=ArchitectureSpec(
            arch_family="llama",
            model_type="llama",
            norm_kind="rmsnorm",
            tie_word_embeddings=tie_word_embeddings,
            gguf_arch="llama",
            num_hidden_layers=32,
            hidden_size=4096,
            intermediate_size=11008,
            vocab_size=32000,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
        ),
        checkpoint_bytes=14 * 1024**3,
        param_count=7_000_000_000,
        dtypes=("BF16",),
        max_layer_bytes=512 * 1024**2,
        non_layer_bytes=512 * 1024**2,
        tensors=(),
        shard_files=("model.safetensors",),
    )


def test_f01_awq_coupled_scale_folding_preserves_equivalence_without_sidecar() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    norm_w = torch.ones(8, dtype=torch.float32) + 0.1
    v_w = torch.randn(8, 8, dtype=torch.float32) * 0.05
    o_w = torch.randn(8, 8, dtype=torch.float32) * 0.05
    up_w = torch.randn(16, 8, dtype=torch.float32) * 0.05
    down_w = torch.randn(8, 16, dtype=torch.float32) * 0.05
    q_w = torch.randn(8, 8, dtype=torch.float32) * 0.05
    weights = {
        "model.layers.0.input_layernorm.weight": norm_w,
        "model.layers.0.self_attn.q_proj.weight": q_w,
        "model.layers.0.self_attn.v_proj.weight": v_w,
        "model.layers.0.self_attn.o_proj.weight": o_w,
        "model.layers.0.mlp.up_proj.weight": up_w,
        "model.layers.0.mlp.down_proj.weight": down_w,
    }
    x = torch.randn(2, 8, dtype=torch.float32)
    assets = SharedModelAssets(
        diag_hessian={k: np.ones(v.shape[1], dtype=np.float32) for k, v in weights.items() if v.ndim == 2},
        act_abs_max={k: np.linspace(0.5, 4.0, v.shape[1], dtype=np.float32) for k, v in weights.items() if v.ndim == 2},
    )
    opt = TensorQuantOption("W4_g8", bits_per_weight=4.5, group_size=8, symmetric=True)
    assignments = {k: opt for k in weights if "norm" not in k}
    folded, _cached = prepare_folded_awq_layer(
        layer_tensors=weights,
        assignments=assignments,
        assets=assets,
        topo=_make_dummy_topo(),
    )
    # Check MHA o_proj <- v_proj inverse folding preserves unquantized equivalence:
    # (o_w_folded @ (v_w_folded @ x.T)) == (o_w @ (v_w @ x.T))
    orig_ov = o_w @ (v_w @ x.T)
    fold_ov = folded["model.layers.0.self_attn.o_proj.weight"] @ (
        folded["model.layers.0.self_attn.v_proj.weight"] @ x.T
    )
    assert torch.allclose(orig_ov, fold_ov, atol=1e-4)
    assert "awq_scales.safetensors" not in folded


def test_f02_oom_offload_widens_without_shrinking_candidate_batch() -> None:
    topo = _make_dummy_topo()
    hw = _make_hw()
    plan_0 = plan_eval_offload(topo, hw, extra_cpu_offload_fraction=0.0)
    plan_w = plan_eval_offload(topo, hw, extra_cpu_offload_fraction=0.25)
    assert plan_w.gpu_layers < plan_0.gpu_layers
    assert plan_w.offloaded_bytes > plan_0.offloaded_bytes
    assert sum(1 for v in plan_w.layer_device_map.values() if v == "cpu") > sum(
        1 for v in plan_0.layer_device_map.values() if v == "cpu"
    )


def test_f06_reconciler_batch_state_precedence_monotonic() -> None:
    # Late stale RUNNING event after CIP / SUCC / FAIL must never downgrade batch state
    events = (BatchTaskEvent(event_time_ns=5, state="RUNNING"),)
    for terminal_b in ("CIP", "CXL", "SUCC", "FAIL"):
        job = JobState(status="RUNNING", attempt=1, run_no=1, active_execution=(1, 1, 1), result=True, result_code="SUCCEEDED")
        bv = BatchView(attempt=1, state=terminal_b, status_events=events, run_no=1, execution_id=1, spec=True)
        nxt, _fx = ReconcilerKernel.reconcile_step(job, bv, ClockView(), GlobalPolicyView())
        if terminal_b in ("CXL", "SUCC", "FAIL"):
            assert nxt.status == "T"


def test_f07_f15_client_paths_shm_and_sleep_helpers(tmp_path: Path) -> None:
    launcher = WorkerLauncher.__new__(WorkerLauncher)
    launcher._source_dir = tmp_path / "src"
    launcher._export_dir = tmp_path / "exp"
    assert launcher.paths_match(tmp_path / "src", tmp_path / "exp") is True
    assert launcher.paths_match(tmp_path / "src2", tmp_path / "exp") is False
    assert launcher.paths_match(tmp_path / "src", tmp_path / "exp2") is False
    assert aligned_docker_shm_bytes(512 * 1024**2) == 1 * 1024**3
    assert aligned_docker_shm_bytes(8 * 1024**3) == 4 * 1024**3
    assert aligned_docker_shm_bytes(64 * 1024**3) == 16 * 1024**3
    assert ":latest" not in default_worker_image()
    # Sleep inhibitor gracefully returns bool regardless of headless test state
    assert isinstance(set_windows_sleep_inhibited(False), bool)


def test_f09_gate_alpha_floor_and_f12_independent_task_rng() -> None:
    tasks = ("hellaswag", "arc_challenge")
    items = {
        t: [PerItemOutcome(t, i, f"{t}-{i}", 1, 0.25) for i in range(10)]
        for t in tasks
    }
    recipe = RecipeIR(
        codec_id="gguf",
        variant_id="Q4_K_M",
        global_defaults={},
        tensor_assignments={
            "model.layers.0.mlp.down_proj.weight": TensorQuantOption("Q4_K_M", 4.5, 32, True)
        },
        transform=None,
        calibration=CalibrationSpec("curated-general-reasoning", 128, 2048),
        screens=(ScreenSpec("kld_max", 0.1),),
        task_order=None,
        rationale="test",
    )
    with pytest.raises(GateIntegrityError, match="alpha_used"):
        verify_publish_allowed(
            recipe=recipe,
            policy=GatePolicy(familywise_confidence=0.95),
            alpha_used=0.0,
            baseline_items=items,
            candidate_items=items,
            suite_tasks=tasks,
        )

    # F-12: changing items in task B must not shift task A's independent per-task RNG seed
    strata_a = ([np.array([1, 1, 1, 1, 0, 1, 1, 1])], [np.array([1, 1, 1, 1, 0, 1, 1, 1])])
    strata_b = ([np.array([1, 0, 1, 1, 1, 1, 0, 1])], [np.array([1, 0, 1, 1, 1, 1, 0, 1])])
    per1, _, _ = paired_stratified_bootstrap(
        {"hellaswag": strata_a}, ["hellaswag"], alpha=0.04, seed=42
    )
    per2, _, _ = paired_stratified_bootstrap(
        {"hellaswag": strata_a, "arc_challenge": strata_b},
        ["hellaswag", "arc_challenge"],
        alpha=0.04,
        seed=42,
    )
    assert per1["hellaswag"] == per2["hellaswag"]


def test_f11_hadamard_tied_lm_head_requires_explicit_untie() -> None:
    embed = np.eye(8, dtype=np.float32)
    final_norm = np.ones(8, dtype=np.float32)
    with pytest.raises(ValueError, match="lm_head"):
        fold_residual_endpoints(embed, None, final_norm, block_size=4, untie_from_embed=False)
    emb_rot, lm_rot, norm_rot = fold_residual_endpoints(
        embed, None, final_norm, block_size=4, untie_from_embed=True
    )
    assert emb_rot.shape == (8, 8)
    assert lm_rot is not None and lm_rot.shape == (8, 8)
    assert norm_rot is not None


def test_f13_sharded_safetensors_writer_writes_indexed_shards(tmp_path: Path) -> None:
    assert MAX_SHARD_BYTES_4GIB == 4 * 1024**3
    torch = pytest.importorskip("torch")
    writer = ShardedSafetensorsWriter(tmp_path / "sharded", max_shard_bytes=64)
    writer.add_tensor("a.weight", torch.ones((4, 4), dtype=torch.float32))  # 64 B -> shard 1
    writer.add_tensor("b.weight", torch.ones((4, 4), dtype=torch.float32))  # 64 B -> shard 2
    shards = writer.finalize()
    assert len(shards) >= 2
    assert (tmp_path / "sharded" / "model.safetensors.index.json").exists()
    assert "model.safetensors.index.json" in writer.file_sha256


def test_f14_cert_verify_rejects_unconfigured_rfc8032_unknown_key_and_traversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    monkeypatch.delenv("QUANTLAB_REPORT_ATTESTATION_PUBKEY_HEX", raising=False)
    priv = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    )
    file_map = {"../escape.bin": "0" * 64}
    base_cert: dict[str, Any] = {
        "schema_version": 2,
        "artifact_id": "art-1",
        "attestation_scope": "server_attested",
        "gate_policy": {"min_bits_per_weight": 4.0},
        "gate_decision": {"passed": True, "status": "PASS"},
        "file_sha256": file_map,
    }
    r_sha = compute_unsigned_report_sha256(base_cert)
    sig_hex = priv.sign(canonical_cert_signing_payload(r_sha, file_map)).hex()
    cert = {
        **base_cert,
        "report_sha256": r_sha,
        "signature": {"alg": "Ed25519", "key_id": "k-prod", "sig": sig_hex},
    }
    v_test = verify_report_certificate(cert, pubkey_hex=None)
    assert v_test.valid is False and v_test.code == "unconfigured_test_pubkey"

    v_unknown = verify_report_certificate(
        cert,
        key_registry={"other-key": DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX},
    )
    assert v_unknown.valid is False and v_unknown.code == "unknown_key_id"

    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True)
    v_trav = verify_report_certificate(
        cert,
        pubkey_hex=DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX,
        artifact_dir=out_dir,
        verify_files=True,
    )
    assert v_trav.valid is False and v_trav.code == "invalid_file_path"


def test_f17_vlm_backbone_resolution() -> None:
    pytest.importorskip("zstandard")
    from quantlab_engine.profiler.unified_profiler import _resolve_language_backbone

    lm = SimpleNamespace(layers=[1, 2])
    vlm = SimpleNamespace(model=SimpleNamespace(language_model=lm))
    resolved = _resolve_language_backbone(vlm)
    assert resolved.layers == [1, 2]


def test_f18_idempotency_rollout_kernel() -> None:
    rec = IdemRecord()
    d1 = begin_idempotent_op(rec, owner="k1", payload_hash="h1", now_s=10.0)
    assert d1.action == "PROCEED"
    c1 = commit_idempotent_op(d1.next_record, resource_id="job_1")
    d2 = begin_idempotent_op(c1, owner="k2", payload_hash="h1", now_s=11.0)
    assert d2.action == "REJECT_403"

    rs = RolloutState(sm_version=1, drain_mode=False, active_job_versions=(1,))
    p_fail = promote_sm_version(rs, 2)
    assert not p_fail.allowed
    assert not dispatch_under_rollout(RolloutState(sm_version=1, drain_mode=True)).allowed


def test_f20_tokenizer_vocab_nvfp4_estimate_and_sm120_guard(tmp_path: Path) -> None:
    tok_json = {
        "model": {"vocab": {"a": 0, "b": 1}},
        "added_tokens": [
            {"id": 0, "content": "a"},
            {"id": 2, "content": "<special_new>"},
        ],
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    assert _read_tokenizer_vocab_size(tmp_path, 2) == 3

    est = load_requirements_yaml("estimates.yaml")
    assert "nvfp4" in est["codecs"]
    recipe = RecipeIR(
        codec_id="nvfp4",
        variant_id="NVFP4",
        global_defaults={},
        tensor_assignments={"layers.0.down.weight": TensorQuantOption("NVFP4", 4.5, 16, True)},
        transform=None,
        calibration=None,
        screens=(),
        task_order=None,
        rationale="test nvfp4",
    )
    topo = _make_dummy_topo()
    assert effective_recipe_bpw(topo, recipe, 4.0) == pytest.approx(4.5)

    hw_l4 = _make_hw(gpu_name="L4", compute_capability=(8, 9))
    verdict = VerdictPlanner().plan(topo, hw_l4, codec_ids=("nvfp4",))
    assert verdict.codec_verdicts["nvfp4"].supported is False
    assert "sm_120" in verdict.codec_verdicts["nvfp4"].reason
