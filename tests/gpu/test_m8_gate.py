"""M8 End-to-End GPU Acceptance Gate executed inside quantlab-worker:dev (architecture_v2.md §9.2)."""

from __future__ import annotations

import gc
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from quantlab_core.inspect import inspect_model_dir
from quantlab_core.ir import (
    ALLOWED_QUANT_OPTIONS,
    ArchitectureSpec,
    GateIntegrityError,
    GatePolicy,
    HardwareProfile,
    JobSpec,
    ModelTopology,
    PersistenceProfile,
    RecipeIR,
)
from quantlab_core.ports import DigestVerifiedRecipeHandle, SharedModelAssets, StageContext
from quantlab_engine.arch_adapters import (
    inspect_multimodal_topology,
    is_moe_router_tensor,
    verify_vision_weights_unchanged,
)
from quantlab_engine.cache import BaselineCache
from quantlab_engine.codecs import discover_codecs
from quantlab_engine.codecs.base_helpers import shm_root_dir, tensor_sha256
from quantlab_engine.codecs.nvfp4 import NVFP4Codec, quantize_tensor_nvfp4
from quantlab_engine.eval_daemon import (
    PersistentEvalDaemon,
    plan_multi_gpu_placement,
    total_shm_quantlab_bytes,
)
from quantlab_engine.scheduler import PipelineRunner, detect_hardware_profile
from safetensors import safe_open
from safetensors.torch import save_file

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def _resolve_cached_qwen_dir() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_ID, local_files_only=True))


def test_m8_gpu_nvfp4_e2e_reproduce_and_digest_drift(tmp_path: Path) -> None:
    assert torch.cuda.is_available()
    model_dir = _resolve_cached_qwen_dir()
    export_root = tmp_path / "export"
    export_root.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware_profile(scratch_root=Path("/data"), export_root=export_root)
    assert hw.compute_capability >= (12, 0), f"Expected sm_120+, got {hw.compute_capability}"

    discovered = discover_codecs()
    assert "nvfp4" in discovered and isinstance(discovered["nvfp4"], NVFP4Codec)

    # Higher batch_size=32 for fast GPU evaluation
    daemon = PersistentEvalDaemon(hw, batch_size=32, force_dtype="float32")
    runner = PipelineRunner(
        hardware=hw,
        export_root=export_root,
        scratch_root=Path("/data"),
        baseline_cache=BaselineCache(),
        daemon=daemon,
    )
    tasks = ("mmlu_marketing", "arc_easy", "hellaswag", "winogrande")
    job = JobSpec(
        job_id="m8-nvfp4-e2e",
        model_source=str(model_dir),
        codecs=("nvfp4",),
        persistence=PersistenceProfile.SSD_ENDURANCE,
        suite="core-v2",
        extra={"tasks_override": tasks},
    )
    policy = GatePolicy(
        threshold_avg=0.95,
        floor_task=0.90,
        familywise_confidence=0.95,
        user_topics=("commonsense_reading",),
    )
    res = runner.run_job(
        job,
        policy,
        limit_per_task=150,
        resamples=2000,
        enable_runtime_check=True,
    )
    assert not res.track_errors, f"NVFP4 track error: {res.track_errors}"
    assert [a.codec_id for a in res.sealed_artifacts] == ["nvfp4"]
    assert total_shm_quantlab_bytes() == 0

    art = res.sealed_artifacts[0]
    adir = Path(art.artifact_dir)
    assert (adir / "ARTIFACT_VERIFIED.json").is_file()
    assert (adir / "MODEL_CARD.md").is_file()

    # Verify packed uint8 weights + float8_e4m3fn micro-block scales inside safetensors
    packed_tensors = 0
    fp8_scales = 0
    for st in sorted(adir.glob("*.safetensors")):
        with safe_open(str(st), framework="pt", device="cpu") as fh:
            for k in sorted(fh.keys()):
                t = fh.get_tensor(k)
                if k.endswith(".weight_packed") and t.dtype == torch.uint8:
                    packed_tensors += 1
                elif k.endswith(".weight_scale") and t.dtype == torch.float8_e4m3fn:
                    fp8_scales += 1
    assert packed_tensors > 0 and fp8_scales == packed_tensors

    # Verify REPRODUCE.md quantlab eval-candidate --codec nvfp4 matches <= 0.001
    cand_res = next(r for r in res.results if r.codec_id == "nvfp4" and r.gate_decision.passed)
    assert cand_res.runtime_check is not None and cand_res.runtime_check.passed is True
    proc = subprocess.run(
        [
            "quantlab",
            "eval-candidate",
            "--model",
            str(model_dir),
            "--artifact",
            str(adir),
            "--codec",
            "nvfp4",
            "--tasks",
            ",".join(tasks),
            "--limit",
            "150",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    repro_json = json.loads(proc.stdout)
    for row in cand_res.gate_decision.task_results:
        if row.task_id in repro_json["tasks"]:
            assert abs(repro_json["tasks"][row.task_id]["scoring_acc"] - row.candidate_acc) <= 0.001

    # DigestVerifiedRecipeHandle catches 1-tensor digest drift on persist_artifact()
    codec = NVFP4Codec()
    topo = res.topology
    recipe = RecipeIR(
        codec_id="nvfp4",
        variant_id="NVFP4",
        global_defaults={"option": "NVFP4"},
        tensor_assignments={"*": ALLOWED_QUANT_OPTIONS["NVFP4"]},
        transform=None,
        calibration=None,
        screens=(),
        task_order=None,
        rationale="m8-drift",
    )
    ctx = StageContext(
        job_id="m8-drift",
        candidate_id="nvfp4-1",
        work_dir=tmp_path / "w_drift",
        source_dir=model_dir,
        hardware=hw,
        persistence=PersistenceProfile.SSD_ENDURANCE,
        metadata={"topology": topo, "force_digest_handle": True},
    )
    handle = codec.quantize(recipe, res.assets, PersistenceProfile.SSD_ENDURANCE, ctx)
    assert isinstance(handle, DigestVerifiedRecipeHandle)
    batches = list(codec.stream_reference_weights(handle, topo))
    assert len(batches) > 0
    tampered = dict(handle.per_tensor_compressed_sha256)
    first_k = next(k for k in tampered if k.endswith(".weight_packed"))
    tampered[first_k] = "00" * 32
    with pytest.raises(GateIntegrityError):
        codec.persist_artifact(replace(handle, per_tensor_compressed_sha256=tampered), tmp_path / "bad_nvfp4", ctx)

    del runner, daemon, res, handle, batches
    gc.collect()
    torch.cuda.empty_cache()


def test_m8_gpu_moe_and_multimodal_and_70b_scale_tensor(tmp_path: Path) -> None:
    assert torch.cuda.is_available()
    hw = detect_hardware_profile(scratch_root=Path("/data"), export_root=tmp_path)
    codec = NVFP4Codec()

    # 1. Live GPU MoE (qwen3_moe, 8 experts) in /dev/shm: routers stay BF16, experts quantize to NVFP4
    moe_src = shm_root_dir() / "m8_moe_src"
    moe_out = shm_root_dir() / "m8_moe_out"
    shutil.rmtree(moe_src, ignore_errors=True)
    shutil.rmtree(moe_out, ignore_errors=True)
    try:
        moe_src.mkdir(parents=True, exist_ok=True)
        (moe_src / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3_moe",
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "vocab_size": 256,
                    "num_experts": 8,
                    "num_experts_per_tok": 2,
                }
            ),
            encoding="utf-8",
        )
        sd: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": torch.randn((256, 128), dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": torch.randn((128, 128), dtype=torch.bfloat16),
            "model.layers.0.self_attn.k_proj.weight": torch.randn((64, 128), dtype=torch.bfloat16),
            "model.layers.0.self_attn.v_proj.weight": torch.randn((64, 128), dtype=torch.bfloat16),
            "model.layers.0.mlp.gate.weight": torch.randn((8, 128), dtype=torch.bfloat16),
        }
        for e in range(8):
            sd[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = torch.randn((256, 128), dtype=torch.bfloat16)
            sd[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = torch.randn((256, 128), dtype=torch.bfloat16)
            sd[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = torch.randn((128, 256), dtype=torch.bfloat16)
        save_file(sd, str(moe_src / "model.safetensors"))

        topo_moe = inspect_model_dir(moe_src, model_id="Qwen/Qwen3-30B-A3B-tiny")
        assert topo_moe.arch.is_moe is True
        router_sha = tensor_sha256(sd["model.layers.0.mlp.gate.weight"])

        recipe_moe = RecipeIR(
            codec_id="nvfp4",
            variant_id="NVFP4",
            global_defaults={"option": "NVFP4"},
            tensor_assignments={"*": ALLOWED_QUANT_OPTIONS["NVFP4"]},
            transform=None,
            calibration=None,
            screens=(),
            task_order=None,
            rationale="m8-moe-gpu",
        )
        ctx_moe = StageContext(
            job_id="m8-moe",
            candidate_id="c1",
            work_dir=tmp_path / "w_moe",
            source_dir=moe_src,
            hardware=hw,
            persistence=PersistenceProfile.SSD_ENDURANCE,
            metadata={"topology": topo_moe},
        )
        h_moe = codec.quantize(recipe_moe, SharedModelAssets("fp", "c", "k"), PersistenceProfile.SSD_ENDURANCE, ctx_moe)
        codec.persist_artifact(h_moe, moe_out, ctx_moe)
        with safe_open(str(moe_out / "model.safetensors"), framework="pt", device="cpu") as fh:
            keys = set(fh.keys())
            assert "model.layers.0.mlp.gate.weight" in keys
            assert is_moe_router_tensor("model.layers.0.mlp.gate.weight")
            assert tensor_sha256(fh.get_tensor("model.layers.0.mlp.gate.weight")) == router_sha
            assert "model.layers.0.mlp.experts.0.gate_proj.weight_packed" in keys
    finally:
        shutil.rmtree(moe_src, ignore_errors=True)
        shutil.rmtree(moe_out, ignore_errors=True)

    # 2. Live GPU Multimodal VLM in /dev/shm: vision_tower + multi_modal_projector bit-exact unchanged
    vlm_src = shm_root_dir() / "m8_vlm_src"
    vlm_out = shm_root_dir() / "m8_vlm_out"
    shutil.rmtree(vlm_src, ignore_errors=True)
    shutil.rmtree(vlm_out, ignore_errors=True)
    try:
        vlm_src.mkdir(parents=True, exist_ok=True)
        (vlm_src / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen2_vl",
                    "architectures": ["Qwen2VLForConditionalGeneration"],
                    "vision_config": {"hidden_size": 128, "depth": 1},
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "vocab_size": 256,
                }
            ),
            encoding="utf-8",
        )
        vlm_sd = {
            "vision_tower.blocks.0.attn.qkv.weight": torch.randn((384, 128), dtype=torch.bfloat16),
            "multi_modal_projector.linear_1.weight": torch.randn((128, 128), dtype=torch.bfloat16),
            "language_model.model.embed_tokens.weight": torch.randn((256, 128), dtype=torch.bfloat16),
            "language_model.model.layers.0.self_attn.q_proj.weight": torch.randn((128, 128), dtype=torch.bfloat16),
            "language_model.model.layers.0.mlp.gate_proj.weight": torch.randn((256, 128), dtype=torch.bfloat16),
        }
        save_file(vlm_sd, str(vlm_src / "model.safetensors"))
        topo_vlm = inspect_model_dir(vlm_src, model_id="test/tiny-vlm")
        mm_info = inspect_multimodal_topology(vlm_src, topo_vlm)
        assert mm_info.is_multimodal is True

        ctx_vlm = StageContext(
            job_id="m8-vlm",
            candidate_id="c1",
            work_dir=tmp_path / "w_vlm",
            source_dir=vlm_src,
            hardware=hw,
            persistence=PersistenceProfile.SSD_ENDURANCE,
            metadata={"topology": topo_vlm},
        )
        h_vlm = codec.quantize(
            RecipeIR("nvfp4", "NVFP4", {"option": "NVFP4"}, {"*": ALLOWED_QUANT_OPTIONS["NVFP4"]}, None, None, (), None, "vlm"),
            SharedModelAssets("fp", "c", "k"),
            PersistenceProfile.SSD_ENDURANCE,
            ctx_vlm,
        )
        codec.persist_artifact(h_vlm, vlm_out, ctx_vlm)
        ok_vis, vis_count = verify_vision_weights_unchanged(vlm_src, vlm_out)
        assert ok_vis is True and vis_count == 2
        with safe_open(str(vlm_out / "model.safetensors"), framework="pt", device="cpu") as fh:
            assert "language_model.model.layers.0.mlp.gate_proj.weight_packed" in set(fh.keys())
    finally:
        shutil.rmtree(vlm_src, ignore_errors=True)
        shutil.rmtree(vlm_out, ignore_errors=True)

    # 3. Live GPU 70B-width matrix (8192 x 28672) NVFP4 quantize + distortion + 2-GPU G4 placement
    gc.collect()
    torch.cuda.empty_cache()
    w_70b_mlp = torch.randn((8192, 28672), dtype=torch.bfloat16, device="cuda:0") * 0.02
    packed, w_scale, g_scale, deq = quantize_tensor_nvfp4(w_70b_mlp)
    assert packed.dtype == torch.uint8 and packed.shape == (8192, 28672 // 2)
    assert w_scale.dtype == torch.float8_e4m3fn and w_scale.shape == (8192, 28672 // 16)
    assert g_scale.dtype == torch.float32
    assert torch.isfinite(deq).all()
    pts = codec.score_tensor_distortion(
        "model.layers.0.mlp.down_proj.weight",
        w_70b_mlp,
        None,
        [ALLOWED_QUANT_OPTIONS["NVFP4"]],
    )
    assert len(pts) == 1 and pts[0].bits_per_weight == 4.5 and pts[0].distortion > 0.0
    del w_70b_mlp, packed, w_scale, g_scale, deq
    torch.cuda.empty_cache()

    topo_70b = ModelTopology(
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        source_path="/models/70b",
        behavior_fingerprint="fp-70b",
        arch=ArchitectureSpec("llama", "llama", "rmsnorm", False, "llama", 80, 8192, 28672, 128256, 64, 8, 128),
        checkpoint_bytes=140 * 1024**3,
        param_count=70_550_000_000,
        dtypes=("BF16",),
        max_layer_bytes=int(1.7 * 1024**3),
        non_layer_bytes=2 * 1024**3,
    )
    hw_g4 = HardwareProfile("RTX PRO 6000", "g4", (12, 0), 96 * 1024**3, 94 * 1024**3, 256 * 1024**3, 240 * 1024**3, 32 * 1024**3, 1000 * 1024**3, 1000 * 1024**3, 48, False)
    plan_2g4 = plan_multi_gpu_placement(topo_70b, hw_g4, num_gpus=2)
    assert plan_2g4.gpu_layers_per_device == {"cuda:0": 40, "cuda:1": 40}
    assert plan_2g4.offloaded_cpu_layers == 0
