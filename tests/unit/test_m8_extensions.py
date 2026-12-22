"""M8 unit tests: drop-in NVFP4 discovery, MoE Qwen3-30B-A3B, 70B 2-GPU G4 offload, Multimodal VLMs."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from quantlab_core.inspect import inspect_model_dir
from quantlab_core.ir import (
    ALLOWED_QUANT_OPTIONS,
    ArchitectureSpec,
    GatePolicy,
    HardwareProfile,
    JobSpec,
    ModelTopology,
)
from quantlab_core.ports import SharedModelAssets, StrategyContext
from quantlab_core.requirements import VerdictPlanner, default_recipe_for_codec
from quantlab_engine.arch_adapters import (
    compute_moe_active_params,
    extract_moe_coupled_groups,
    inspect_multimodal_topology,
    is_moe_router_tensor,
    is_vision_or_projector_tensor,
)
from quantlab_engine.codecs import discover_codecs
from quantlab_engine.codecs.awq import AWQCodec
from quantlab_engine.codecs.awq.layerwise_awq import is_awq_quantizable_tensor
from quantlab_engine.codecs.fp8 import FP8Codec
from quantlab_engine.codecs.fp8.quantizer import is_fp8_quantizable_tensor
from quantlab_engine.codecs.nvfp4 import NVFP4Codec, is_nvfp4_quantizable_tensor
from quantlab_engine.eval_daemon.offload_planner import plan_multi_gpu_placement
from quantlab_engine.solvers import WeightedLadderSolver

GIB = 1024**3


def _hw(*, cc: tuple[int, int] = (12, 0), vram_gb: int = 96, ram_gb: int = 256) -> HardwareProfile:
    return HardwareProfile(
        gpu_name=f"GPU-sm_{cc[0]}{cc[1]}",
        gpu_uuid="gpu-m8",
        compute_capability=cc,
        vram_total_bytes=vram_gb * GIB,
        vram_free_bytes=int(vram_gb * 0.96 * GIB),
        ram_total_bytes=ram_gb * GIB,
        ram_available_bytes=int(ram_gb * 0.90 * GIB),
        shm_bytes=32 * GIB,
        scratch_free_bytes=1000 * GIB,
        export_free_bytes=1000 * GIB,
        logical_cores=48,
        is_wsl2=False,
    )


def _write_safetensors_header_only(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
    hdr: dict[str, dict[str, object]] = {}
    offset = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        # Sparse/truncated header-only test file (parse_safetensors_headers reads header only)


def test_nvfp4_dropin_discovery_support_and_4bit_floor_without_core_edits() -> None:
    discovered = discover_codecs()
    assert {"fp8", "gguf", "awq", "nvfp4"}.issubset(set(discovered.keys()))

    nvfp4 = discovered["nvfp4"]
    assert isinstance(nvfp4, NVFP4Codec)
    assert ALLOWED_QUANT_OPTIONS["NVFP4"].bits_per_weight >= 4.0

    topo = ModelTopology(
        model_id="test/llama-8b",
        source_path="/models/8b",
        behavior_fingerprint="fp-8b",
        arch=ArchitectureSpec("llama", "llama", "rmsnorm", False, "llama", 32, 4096, 14336, 128256, 32, 8, 128),
        checkpoint_bytes=16 * GIB,
        param_count=8_030_000_000,
        dtypes=("BF16",),
        max_layer_bytes=500 * 1024**2,
        non_layer_bytes=2 * GIB,
    )

    # Blackwell sm_120 supported; sm_89 (L4) rejected cleanly
    assert nvfp4.check_support(topo, _hw(cc=(12, 0), vram_gb=16)).supported is True
    unsupported = nvfp4.check_support(topo, _hw(cc=(8, 9), vram_gb=24))
    assert unsupported.supported is False
    assert "sm_120" in unsupported.reason

    # VerdictPlanner + WeightedLadderSolver integrate drop-in nvfp4 with zero quantlab-core changes
    hw_5070ti = _hw(cc=(12, 0), vram_gb=16, ram_gb=32)
    verdict = VerdictPlanner().plan(topo, hw_5070ti, ("nvfp4",), codecs=discovered)
    assert verdict.codec_verdicts["nvfp4"].supported is True
    assert verdict.severity.value == "green"
    assert verdict.recommended_handle_mode == "shm_buffer"
    assert verdict.dimension_utilization["ram_plus_shm"] < 0.80

    solver = WeightedLadderSolver()
    ctx = StrategyContext(
        job=JobSpec(job_id="m8-nvfp4", model_source="/models/8b", codecs=("nvfp4",)),
        topology=topo,
        profile=hw_5070ti,
        gate=GatePolicy(threshold_avg=0.95, floor_task=0.90),
        baseline_summary={"informative_tasks": ("mmlu", "arc_challenge")},
        planned_budget={},
        priors=(),
    )
    plans = solver.plan_tracks(ctx, discovered)
    assert [p.codec_id for p in plans] == ["nvfp4"]
    recipe = solver.synthesize_next_candidate(ctx, plans[0], nvfp4, SharedModelAssets("fp", "c", "k"), [])
    assert recipe is not None
    assert recipe.codec_id == "nvfp4"
    assert recipe.variant_id == "NVFP4"
    recipe.validate(test_mode=False)

    # Sub-4-bit default check still enforced
    default_rec = default_recipe_for_codec("nvfp4")
    default_rec.validate(test_mode=False)
    with pytest.raises(ValueError, match="min_bits_per_weight < 4.0"):
        GatePolicy(min_bits_per_weight=3.0).validate()


def test_moe_qwen3_30b_a3b_router_protection_coupled_groups_and_active_params(tmp_path: Path) -> None:
    model_dir = tmp_path / "qwen3_30b_a3b"
    model_dir.mkdir()
    num_layers = 4
    num_experts = 16
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "hidden_size": 2048,
                "intermediate_size": 768,
                "num_hidden_layers": num_layers,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "vocab_size": 151936,
                "num_experts": num_experts,
                "num_experts_per_tok": 4,
                "tie_word_embeddings": False,
            }
        ),
        encoding="utf-8",
    )
    t_specs: dict[str, tuple[str, list[int], int]] = {
        "model.embed_tokens.weight": ("BF16", [151936, 2048], 151936 * 2048 * 2),
        "lm_head.weight": ("BF16", [151936, 2048], 151936 * 2048 * 2),
    }
    for l in range(num_layers):
        p = f"model.layers.{l}"
        t_specs[f"{p}.self_attn.q_proj.weight"] = ("BF16", [2048, 2048], 2048 * 2048 * 2)
        t_specs[f"{p}.self_attn.k_proj.weight"] = ("BF16", [512, 2048], 512 * 2048 * 2)
        t_specs[f"{p}.self_attn.v_proj.weight"] = ("BF16", [512, 2048], 512 * 2048 * 2)
        t_specs[f"{p}.self_attn.o_proj.weight"] = ("BF16", [2048, 2048], 2048 * 2048 * 2)
        t_specs[f"{p}.mlp.gate.weight"] = ("BF16", [num_experts, 2048], num_experts * 2048 * 2)
        for e in range(num_experts):
            t_specs[f"{p}.mlp.experts.{e}.gate_proj.weight"] = ("BF16", [768, 2048], 768 * 2048 * 2)
            t_specs[f"{p}.mlp.experts.{e}.up_proj.weight"] = ("BF16", [768, 2048], 768 * 2048 * 2)
            t_specs[f"{p}.mlp.experts.{e}.down_proj.weight"] = ("BF16", [2048, 768], 2048 * 768 * 2)

    _write_safetensors_header_only(model_dir / "model.safetensors", t_specs)
    topo = inspect_model_dir(model_dir, model_id="Qwen/Qwen3-30B-A3B")
    assert topo.arch.is_moe is True
    assert topo.arch.num_experts == num_experts

    # Router weights strictly protected across all codecs
    router_name = "model.layers.0.mlp.gate.weight"
    expert_gate = "model.layers.0.mlp.experts.0.gate_proj.weight"
    assert is_moe_router_tensor(router_name) is True
    assert is_moe_router_tensor(expert_gate) is False
    for fn in (is_fp8_quantizable_tensor, is_awq_quantizable_tensor, is_nvfp4_quantizable_tensor):
        assert fn(router_name) is False
        assert fn(expert_gate) is True

    # Coupled groups couple QKV + every expert's (gate_proj, up_proj)
    groups = extract_moe_coupled_groups(topo)
    assert len(groups) == num_layers * (1 + num_experts)
    assert ("model.layers.0.mlp.experts.3.gate_proj.weight", "model.layers.0.mlp.experts.3.up_proj.weight") in groups
    for codec in (FP8Codec(), AWQCodec(), NVFP4Codec()):
        assert codec.coupled_module_groups(topo) == groups

    active_params = compute_moe_active_params(topo, num_experts_per_tok=4)
    assert active_params < topo.param_count


def test_70b_two_gpu_g4_multi_gpu_offload_plan() -> None:
    topo_70b = ModelTopology(
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        source_path="/models/70b",
        behavior_fingerprint="fp-70b",
        arch=ArchitectureSpec("llama", "llama", "rmsnorm", False, "llama", 80, 8192, 28672, 128256, 64, 8, 128),
        checkpoint_bytes=140 * GIB,
        param_count=70_550_000_000,
        dtypes=("BF16",),
        max_layer_bytes=int(1.7 * GIB),
        non_layer_bytes=2 * GIB,
    )
    hw_g4 = _hw(cc=(12, 0), vram_gb=96, ram_gb=256)
    plan_2gpu = plan_multi_gpu_placement(topo_70b, hw_g4, num_gpus=2)

    assert plan_2gpu.num_gpus == 2
    assert plan_2gpu.eval_dtype == "bfloat16"
    assert plan_2gpu.offloaded_cpu_layers == 0
    assert plan_2gpu.offloaded_bytes == 0
    assert plan_2gpu.gpu_layers_per_device == {"cuda:0": 40, "cuda:1": 40}
    assert plan_2gpu.embed_device == "cuda:0"
    assert plan_2gpu.head_device == "cuda:1"

    # Single 24 GB L4 cannot hold all 80 layers -> gracefully offloads tail layers to CPU
    hw_l4 = _hw(cc=(8, 9), vram_gb=24, ram_gb=128)
    plan_1l4 = plan_multi_gpu_placement(topo_70b, hw_l4, num_gpus=1)
    assert plan_1l4.offloaded_cpu_layers > 0
    assert plan_1l4.offloaded_bytes > 0


def test_multimodal_vlm_inspection_and_vision_projector_protection(tmp_path: Path) -> None:
    vlm_dir = tmp_path / "tiny_vlm"
    vlm_dir.mkdir()
    (vlm_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2_vl",
                "architectures": ["Qwen2VLForConditionalGeneration"],
                "vision_config": {"hidden_size": 128, "depth": 2},
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 1000,
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors_header_only(
        vlm_dir / "model.safetensors",
        {
            "vision_tower.blocks.0.attn.qkv.weight": ("BF16", [384, 128], 384 * 128 * 2),
            "multi_modal_projector.linear_1.weight": ("BF16", [128, 128], 128 * 128 * 2),
            "language_model.model.embed_tokens.weight": ("BF16", [1000, 128], 1000 * 128 * 2),
            "language_model.model.layers.0.self_attn.q_proj.weight": ("BF16", [128, 128], 128 * 128 * 2),
            "language_model.model.layers.0.mlp.gate_proj.weight": ("BF16", [256, 128], 256 * 128 * 2),
        },
    )
    topo = inspect_model_dir(vlm_dir, model_id="test/tiny-vlm")
    mm = inspect_multimodal_topology(vlm_dir, topo)
    assert mm.is_multimodal is True
    assert mm.vision_tensor_count == 2
    assert mm.language_tensor_count == 3
    assert mm.language_prefix == "language_model."
    assert set(mm.vision_prefixes) == {"multi_modal_projector", "vision_tower"}

    for vname in (
        "vision_tower.blocks.0.attn.qkv.weight",
        "multi_modal_projector.linear_1.weight",
    ):
        assert is_vision_or_projector_tensor(vname) is True
        assert is_fp8_quantizable_tensor(vname) is False
        assert is_awq_quantizable_tensor(vname) is False
        assert is_nvfp4_quantizable_tensor(vname) is False

    lang_proj = "language_model.model.layers.0.self_attn.q_proj.weight"
    assert is_vision_or_projector_tensor(lang_proj) is False
    assert is_nvfp4_quantizable_tensor(lang_proj) is True
    assert is_fp8_quantizable_tensor(lang_proj) is True
    assert is_awq_quantizable_tensor(lang_proj) is True


def test_qwen2_moe_and_qwen25_vl_arch_registry_and_key_remapping() -> None:
    from quantlab_core.inspect.arch_registry import resolve_architecture
    from quantlab_engine.arch_adapters import remap_checkpoint_keys_for_model

    moe_arch = resolve_architecture(
        {
            "model_type": "qwen2_moe",
            "hidden_size": 2048,
            "intermediate_size": 5632,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "vocab_size": 151936,
            "num_experts": 60,
            "tie_word_embeddings": False,
        }
    )
    assert moe_arch.arch_family == "qwen2_moe"
    assert moe_arch.norm_kind == "rmsnorm"
    assert moe_arch.gguf_arch == "qwen2moe"
    assert moe_arch.is_moe is True
    assert moe_arch.num_experts == 60

    vl_arch = resolve_architecture(
        {
            "model_type": "qwen2_5_vl",
            "hidden_size": 2048,
            "intermediate_size": 11008,
            "num_hidden_layers": 36,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "vocab_size": 151936,
            "tie_word_embeddings": True,
        }
    )
    assert vl_arch.arch_family == "qwen2_5_vl"
    assert vl_arch.norm_kind == "rmsnorm"
    assert vl_arch.num_hidden_layers == 36
    assert vl_arch.tie_word_embeddings is True

    # Nested text_config fallback (e.g., LLaVA / Gemma3-VL / Qwen3-VL)
    nested_vl = resolve_architecture(
        {
            "model_type": "qwen2_5_vl",
            "text_config": {
                "hidden_size": 1024,
                "intermediate_size": 2048,
                "num_hidden_layers": 12,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "vocab_size": 32000,
                "tie_word_embeddings": True,
            },
        }
    )
    assert nested_vl.hidden_size == 1024
    assert nested_vl.num_hidden_layers == 12
    assert nested_vl.tie_word_embeddings is True

    # transformers 5.x Qwen2.5-VL checkpoint key remapping
    expected = {
        "model.visual.blocks.0.attn.qkv.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
    }
    remapped = remap_checkpoint_keys_for_model(
        {
            "visual.blocks.0.attn.qkv.weight": "v0",
            "model.embed_tokens.weight": "e0",
            "model.layers.0.self_attn.q_proj.weight": "q0",
            "model.norm.weight": "n0",
        },
        expected,
    )
    assert remapped == {
        "model.visual.blocks.0.attn.qkv.weight": "v0",
        "model.language_model.embed_tokens.weight": "e0",
        "model.language_model.layers.0.self_attn.q_proj.weight": "q0",
        "model.language_model.norm.weight": "n0",
    }


def test_nvfp4_moe_ladder_never_splits_routed_experts_down_proj() -> None:
    from quantlab_engine.solvers.weighted_ladder import _nvfp4_ignore_patterns

    dense_ign = _nvfp4_ignore_patterns("NVFP4+edges_bf16", 24, is_moe=False)
    assert "down_proj" in dense_ign

    moe_ign = _nvfp4_ignore_patterns("NVFP4+edges_bf16", 24, is_moe=True)
    assert "down_proj" not in moe_ign
    assert "shared_expert.down_proj" in moe_ign
    assert "layers.0." in moe_ign and "layers.23." in moe_ign
