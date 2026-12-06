"""Unit tests for M1 quantlab-core IR, inspect, GateKernel, TopicExam, and PipelineDAGKernel."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from quantlab_core.gate_kernel import (
    check_block_futility,
    partition_task_outcomes,
    verify_publish_allowed,
)
from quantlab_core.inspect import inspect_model_dir
from quantlab_core.ir import (
    ALLOWED_QUANT_OPTIONS,
    ArtifactExamTarget,
    ExamItemRecord,
    ExamSpec,
    GatePolicy,
    HardwareProfile,
    PerItemOutcome,
    RecipeIR,
    SourceExamTarget,
    build_exam_comparison,
    score_exam_card,
)
from quantlab_core.report import (
    build_reproduce_command,
    render_reproduce_markdown,
)


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
    header: dict[str, object] = {}
    offset = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(b"\x00" * offset)


def test_inspect_model_dir_header_only(tmp_path: Path) -> None:
    model_dir = tmp_path / "tiny-qwen"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 1000,
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    _write_fake_safetensors(
        model_dir / "model.safetensors",
        {
            "model.embed_tokens.weight": ("BF16", [1000, 128], 1000 * 128 * 2),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [128, 128], 128 * 128 * 2),
            "model.layers.1.self_attn.q_proj.weight": ("F32", [128, 128], 128 * 128 * 4),
        },
    )
    topo = inspect_model_dir(model_dir)
    assert topo.arch.arch_family == "qwen2"
    assert topo.arch.norm_kind == "rmsnorm"
    assert topo.arch.tie_word_embeddings is True
    assert topo.has_fp32_weights is True
    assert topo.max_layer_bytes == 128 * 128 * 4
    assert topo.non_layer_bytes == 1000 * 128 * 2
    assert len(topo.behavior_fingerprint) == 64


def test_topic_exam_scoring_and_comparison() -> None:
    spec = ExamSpec(selected_topics=("math_logic", "commonsense_reading"), suite_mode="full")
    pre_target = SourceExamTarget(model_fingerprint="abc123", total_bytes=16_000_000_000)
    post_target = ArtifactExamTarget(
        job_id="job-1",
        artifact_id="art-1",
        codec_id="gguf",
        variant_id="Q4_K_M",
        total_bytes=4_800_000_000,
    )
    pre_items = {
        "math_logic": [ExamItemRecord("gsm8k", i, f"p{i}", 1 if i < 8 else 0, chance=0.0) for i in range(10)],
        "commonsense_reading": [ExamItemRecord("hellaswag", i, f"h{i}", 1 if i < 7 else 0, chance=0.25) for i in range(10)],
    }
    post_items = {
        "math_logic": [ExamItemRecord("gsm8k", i, f"p{i}", 1 if i < 7 else 0, chance=0.0) for i in range(10)],
        "commonsense_reading": [ExamItemRecord("hellaswag", i, f"h{i}", 1 if i < 7 else 0, chance=0.25) for i in range(10)],
    }
    pre_card = score_exam_card(pre_target, spec, pre_items, numerics_key="gpu-A")
    post_card = score_exam_card(post_target, spec, post_items, numerics_key="gpu-B")
    assert pre_card.auto_enable_extended is True
    assert pre_card.topics[0].small_slice_floor_used is True

    cmp_a = build_exam_comparison(pre_card, post_card, source_bytes=16_000_000_000)
    assert cmp_a.column_labels == ("original", "quantlab-optimized")
    assert cmp_a.has_original_exam is True
    assert cmp_a.missing_original_exam_warning is False
    assert cmp_a.hardware_mismatch_warning is True
    assert cmp_a.size_reduction_pct == 70.0

    cmp_b = build_exam_comparison(None, post_card, source_bytes=16_000_000_000)
    assert cmp_b.has_original_exam is False
    assert cmp_b.missing_original_exam_warning is True
    assert cmp_b.rows[0].original_score_10 is None


def test_split_and_futility_and_bootstrap() -> None:
    items_b = [
        PerItemOutcome("mmlu", i, f"doc{i}", 1 if i % 5 != 0 else 0, chance=0.25, stratum=f"sub{i % 3}")
        for i in range(120)
    ]
    part = partition_task_outcomes(items_b, task_id="mmlu")
    assert len(part.qual_indices) == 24
    assert len(part.all_scoring_indices) == 96
    assert set(part.qual_indices).isdisjoint(part.all_scoring_indices)

    # Strong collapse must trigger Empirical-Bernstein futility
    futile, ub = check_block_futility([1] * 80, [0] * 70 + [1] * 10, floor=0.90)
    assert futile is True
    assert ub < 0.0


def test_gate_publish_and_report_rendering() -> None:
    recipe = RecipeIR(
        codec_id="awq",
        variant_id="W4_g128",
        global_defaults={"option": "W4_g128"},
        tensor_assignments={"layers.0": ALLOWED_QUANT_OPTIONS["W4_g128"]},
        transform=None,
        calibration=None,
        screens=(),
        task_order=None,
        rationale="test",
    )
    base = {
        "arc_challenge": [PerItemOutcome("arc_challenge", i, f"a{i}", 1 if i < 90 else 0, chance=0.25) for i in range(100)],
        "hellaswag": [PerItemOutcome("hellaswag", i, f"h{i}", 1 if i < 90 else 0, chance=0.25) for i in range(100)],
    }
    cand = {
        "arc_challenge": [PerItemOutcome("arc_challenge", i, f"a{i}", 1 if i < 89 else 0, chance=0.25) for i in range(100)],
        "hellaswag": [PerItemOutcome("hellaswag", i, f"h{i}", 1 if i < 89 else 0, chance=0.25) for i in range(100)],
    }
    policy = GatePolicy(threshold_avg=0.95, floor_task=0.90, alpha_schedule=(0.026, 0.014, 0.007, 0.003))
    decision = verify_publish_allowed(
        recipe=recipe,
        policy=policy,
        alpha_used=0.026,
        baseline_items=base,
        candidate_items=cand,
        suite_tasks=["arc_challenge", "hellaswag"],
    )
    assert decision.passed is True

    cmd = build_reproduce_command(
        model_source="/source", artifact_dir="/export/job/art", codec_id="awq", suite="core-v2"
    )
    assert "quantlab eval-candidate" in cmd
    md = render_reproduce_markdown(
        job_id="j1",
        artifact_id="a1",
        model_id="tiny",
        model_source="/source",
        artifact_dir="/export/j1/a1",
        codec_id="awq",
        variant_id="W4_g128",
        suite="core-v2",
        reproduce_cmd=cmd,
    )
    assert "REPRODUCING" in md.upper()


def test_hardware_v_use_formula() -> None:
    hw = HardwareProfile(
        gpu_name="RTX 5070 Ti",
        gpu_uuid="GPU-1",
        compute_capability=(12, 0),
        vram_total_bytes=16 * 1024**3,
        vram_free_bytes=15 * 1024**3,
        ram_total_bytes=32 * 1024**3,
        ram_available_bytes=25 * 1024**3,
        shm_bytes=16 * 1024**3,
        scratch_free_bytes=100 * 1024**3,
        export_free_bytes=100 * 1024**3,
        logical_cores=16,
    )
    cap = hw.capacity_vector()
    assert cap.gpu_tokens == 1
    assert cap.vram_bytes == 15 * 1024**3 - int(0.8 * 1024**3) - int(0.05 * 16 * 1024**3)
