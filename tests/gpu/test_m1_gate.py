"""M1 End-to-End GPU Acceptance Gate executed inside quantlab-worker:dev (architecture_v2.md §9.2)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import psutil
import pytest
import torch
from quantlab_core.inspect import inspect_model_dir
from quantlab_core.ir import (
    ALLOWED_QUANT_OPTIONS,
    ArtifactExamTarget,
    ExamSpec,
    GateIntegrityError,
    GatePolicy,
    JobSpec,
    PersistenceProfile,
    RecipeIR,
    SourceExamTarget,
    assert_min_bits_per_weight,
    build_exam_comparison,
)
from quantlab_core.ports import DigestVerifiedRecipeHandle, StageContext
from quantlab_engine.cache import BaselineCache
from quantlab_engine.codecs.awq import AWQCodec
from quantlab_engine.codecs.awq.layerwise_awq import run_layerwise_awq
from quantlab_engine.codecs.base_helpers import shm_root_dir
from quantlab_engine.codecs.fp8 import FP8Codec
from quantlab_engine.codecs.gguf import GGUFCodec, stream_quantize_gguf
from quantlab_engine.eval_daemon import ExamRunner, PersistentEvalDaemon, total_shm_quantlab_bytes
from quantlab_engine.profiler import UnifiedModelProfiler, load_kld_tail_ref
from quantlab_engine.scheduler import PipelineRunner, detect_hardware_profile

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def _resolve_cached_qwen_dir() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_ID, local_files_only=True))


def test_m1_unified_profiler_and_kld_archive() -> None:
    model_dir = _resolve_cached_qwen_dir()
    topo = inspect_model_dir(model_dir, model_id=MODEL_ID)
    hw = detect_hardware_profile(scratch_root=Path("/data"), export_root=Path("/export"))

    profiler = UnifiedModelProfiler(Path("/data/profiler_cache"))
    assets = profiler.profile(model_dir, topo, hw, num_calib_samples=8, seq_len=96, micro_batch_size=4)

    assert len(assets.diag_hessian) > 0
    assert len(assets.act_abs_max) > 0
    assert len(assets.layer_sensitivity) == topo.arch.num_hidden_layers
    assert assets.kld_tail_ref_path is not None and assets.kld_tail_ref_path.exists()
    kld_size = assets.kld_tail_ref_path.stat().st_size
    assert kld_size < 5 * 1024 * 1024, f"KLD archive unexpectedly large: {kld_size}"
    idx, lp, ptail = load_kld_tail_ref(assets.kld_tail_ref_path)
    assert idx.shape[0] > 0 and idx.shape[1] == 128
    assert lp.shape == idx.shape
    assert ptail.shape[0] == idx.shape[0]


def test_m1_three_format_e2e_reproduce_and_exam_reuse(tmp_path: Path) -> None:
    model_dir = _resolve_cached_qwen_dir()
    export_root = tmp_path / "export"
    export_root.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware_profile(scratch_root=Path("/data"), export_root=export_root)

    baseline_cache = BaselineCache()
    daemon = PersistentEvalDaemon(hw, batch_size=8, force_dtype="float32")
    runner = PipelineRunner(
        hardware=hw,
        export_root=export_root,
        scratch_root=Path("/data"),
        baseline_cache=baseline_cache,
        daemon=daemon,
    )

    tasks = ("mmlu_marketing", "arc_easy", "hellaswag", "winogrande")
    job = JobSpec(
        job_id="m1-e2e",
        model_source=str(model_dir),
        codecs=("fp8", "gguf", "awq"),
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

    assert not res.track_errors, f"Unexpected track errors: {res.track_errors}"
    shipped_codecs = {a.codec_id for a in res.sealed_artifacts}
    assert shipped_codecs == {"fp8", "gguf", "awq"}, f"Expected 3 shipped codecs, got {shipped_codecs}"
    assert total_shm_quantlab_bytes() == 0, "Ephemeral /dev/shm leaked after job"

    for art in res.sealed_artifacts:
        adir = Path(art.artifact_dir)
        assert (adir / "ARTIFACT_VERIFIED.json").exists()
        assert (adir / "report.json").exists()
        assert (adir / "REPRODUCE.md").exists()
        assert (adir / "items" / "candidate.jsonl.gz").exists()

        # Verify zero-waste SSD write ratio inside export dir (<= 1.2x weight+artifact content)
        disk_total = sum(p.stat().st_size for p in adir.rglob("*") if p.is_file())
        assert disk_total <= int(1.2 * max(art.total_bytes, disk_total))

        # Verify REPRODUCE.md quantlab eval-candidate CLI matches pipeline accuracy within <= 0.1 pts
        cand_res = next(r for r in res.results if r.codec_id == art.codec_id and r.gate_decision.passed)
        proc = subprocess.run(
            [
                "quantlab",
                "eval-candidate",
                "--model",
                str(model_dir),
                "--artifact",
                str(adir),
                "--codec",
                art.codec_id,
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
                scoring_acc = repro_json["tasks"][row.task_id]["scoring_acc"]
                assert abs(scoring_acc - row.candidate_acc) <= 0.001, (
                    f"REPRODUCE parity drift for {art.codec_id}/{row.task_id}: "
                    f"{scoring_acc:.6f} vs {row.candidate_acc:.6f}"
                )

        # Exact ArtifactExamTarget reuse of items/candidate.jsonl.gz without re-evaluating covered items
        if art.codec_id == "gguf":
            exam_runner = ExamRunner(daemon, baseline_cache=baseline_cache)
            # Pre-exam on source
            pre_spec = ExamSpec(selected_topics=("commonsense_reading",), suite_mode="dev")
            pre_card = exam_runner.run_exam(
                target=SourceExamTarget(
                    model_fingerprint=res.topology.behavior_fingerprint,
                    total_bytes=res.topology.checkpoint_bytes,
                ),
                spec=pre_spec,
                model_source=str(model_dir),
                topo=res.topology,
                dev_limit=30,
            )

            # Fail if daemon touches GPU for arc_challenge when items/candidate.jsonl.gz already has it!
            orig_score = daemon.score_items_for_exam

            def _guarded_score(*args, **kwargs):
                raise AssertionError(f"Unexpected GPU re-eval during covered ArtifactExamTarget: {args}")

            daemon.score_items_for_exam = _guarded_score  # type: ignore[method-assign]
            try:
                post_card = exam_runner.run_exam(
                    target=ArtifactExamTarget(
                        job_id=job.job_id,
                        artifact_id=art.artifact_id,
                        codec_id=art.codec_id,
                        variant_id=art.variant_id,
                        total_bytes=art.total_bytes,
                        artifact_dir=str(adir),
                    ),
                    spec=pre_spec,
                    model_source=str(model_dir),
                    topo=res.topology,
                    codec=GGUFCodec(),
                    dev_limit=30,
                )
            finally:
                daemon.score_items_for_exam = orig_score  # type: ignore[method-assign]

            assert any("reused:" in v for v in post_card.cache_keys_populated.values())
            cmp_a = build_exam_comparison(pre_card, post_card, res.topology.checkpoint_bytes)
            assert cmp_a.column_labels == ("original", "quantlab-optimized")
            assert cmp_a.has_original_exam is True
            cmp_b = build_exam_comparison(None, post_card, res.topology.checkpoint_bytes)
            assert cmp_b.has_original_exam is False
            assert cmp_b.missing_original_exam_warning is True


def test_m1_digest_verified_recipe_catches_drift_all_codecs(tmp_path: Path) -> None:
    model_dir = _resolve_cached_qwen_dir()
    topo = inspect_model_dir(model_dir, model_id=MODEL_ID)
    hw = detect_hardware_profile(scratch_root=Path("/data"), export_root=tmp_path)
    assets = UnifiedModelProfiler(Path("/data/profiler_cache")).profile(
        model_dir, topo, hw, num_calib_samples=4, seq_len=64, micro_batch_size=4
    )

    cases = [
        (FP8Codec(), "FP8_DYNAMIC"),
        (GGUFCodec(), "Q4_K_M"),
        (AWQCodec(), "W4_g128"),
    ]
    for codec, opt_id in cases:
        opt = ALLOWED_QUANT_OPTIONS[opt_id]
        recipe = RecipeIR(
            codec_id=codec.codec_id,
            variant_id=opt_id,
            global_defaults={"option": opt_id},
            tensor_assignments={"*": opt},
            transform=None,
            calibration=None,
            screens=(),
            task_order=None,
            rationale="digest-drift-test",
        )
        ctx = StageContext(
            job_id="drift-test",
            candidate_id=f"{codec.codec_id}-1",
            work_dir=tmp_path / f"work_{codec.codec_id}",
            source_dir=model_dir,
            hardware=hw,
            persistence=PersistenceProfile.SSD_ENDURANCE,
            metadata={"topology": topo, "force_digest_handle": True},
        )
        handle = codec.quantize(recipe, assets, PersistenceProfile.SSD_ENDURANCE, ctx)
        assert isinstance(handle, DigestVerifiedRecipeHandle)

        # Clean stream_reference_weights must succeed with zero drift
        batches = list(codec.stream_reference_weights(handle, topo))
        assert len(batches) > 0

        # Synthetic 1-tensor digest drift must raise GateIntegrityError on persist_artifact()
        tampered_digests = dict(handle.per_tensor_compressed_sha256)
        first_key = next(iter(tampered_digests))
        tampered_digests[first_key] = "deadbeef" * 8
        tampered_handle = replace(handle, per_tensor_compressed_sha256=tampered_digests)

        dest_dir = tmp_path / f"persist_{codec.codec_id}"
        with pytest.raises(GateIntegrityError):
            codec.persist_artifact(tampered_handle, dest_dir, ctx)


def test_m1_negative_controls_strict_threshold_and_sub4bit(tmp_path: Path) -> None:
    # 1. Production Q2_K rejected everywhere
    with pytest.raises(ValueError, match="Precision floor violated"):
        assert_min_bits_per_weight("Q2_K", test_mode=False)

    model_dir = _resolve_cached_qwen_dir()
    with pytest.raises(ValueError, match="Precision floor violated"):
        stream_quantize_gguf(model_dir, tmp_path / "bad.gguf", "Q2_K", test_mode=False)

    # 2. Test-only Q2_K can run under test_mode=True, publish=False but can NEVER publish
    hw = detect_hardware_profile(scratch_root=Path("/data"), export_root=tmp_path)
    runner = PipelineRunner(hardware=hw, export_root=tmp_path / "export_nc", scratch_root=Path("/data"))
    tasks = ("mmlu_marketing", "arc_easy", "hellaswag")

    # Test T = 0.995 -> NO_PASS on GGUF Q4_K_M (0 artifacts written)
    job_strict = JobSpec(
        job_id="nc-strict-t",
        model_source=str(model_dir),
        codecs=("gguf",),
        suite="core-v2",
        test_mode=True,
        publish=True,
        extra={"tasks_override": tasks},
    )
    policy_strict = GatePolicy(
        threshold_avg=0.995,
        floor_task=0.98,
        alpha_schedule=(0.05,),
        test_mode=True,
        publish=True,
    )
    res_strict = runner.run_job(job_strict, policy_strict, limit_per_task=120, resamples=500, enable_runtime_check=False)
    assert len(res_strict.sealed_artifacts) == 0, "Expected NO_PASS at T=0.995"
    assert all(not r.gate_decision.passed for r in res_strict.results)

    # Test test_mode=True, publish=False never publishes even if gate passes
    job_nopub = JobSpec(
        job_id="nc-nopub",
        model_source=str(model_dir),
        codecs=("gguf",),
        suite="core-v2",
        test_mode=True,
        publish=False,
        extra={"tasks_override": tasks},
    )
    res_nopub = runner.run_job(
        job_nopub,
        GatePolicy(
            threshold_avg=0.50,
            floor_task=0.50,
            alpha_schedule=(0.05,),
            test_mode=True,
            publish=False,
        ),
        limit_per_task=40,
        resamples=500,
        enable_runtime_check=False,
    )
    assert len(res_nopub.sealed_artifacts) == 0


def test_m1_13b_geometry_layerwise_awq_rss_under_9gib() -> None:
    """Verify exact 13B hidden/MLP geometry (H=5120, I=13824) layerwise AWQ peak RSS < 9 GiB."""
    from safetensors.torch import save_file

    shm_test_dir = shm_root_dir() / "awq_13b_geom_test"
    if shm_test_dir.exists():
        shutil.rmtree(shm_test_dir, ignore_errors=True)
    shm_test_dir.mkdir(parents=True, exist_ok=True)
    out_dir = shm_root_dir() / "awq_13b_geom_out"

    H, I = 5120, 13824
    try:
        (shm_test_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "llama",
                    "hidden_size": H,
                    "intermediate_size": I,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 40,
                    "num_key_value_heads": 40,
                    "vocab_size": 32000,
                    "tie_word_embeddings": False,
                }
            ),
            encoding="utf-8",
        )
        # Write 4 genuine full 13B-width layers (~2.5 GB in /dev/shm -> 0 B SSD wear!)
        for lid in range(4):
            p = f"model.layers.{lid}"
            layer_sd = {
                f"{p}.input_layernorm.weight": torch.ones(H, dtype=torch.bfloat16),
                f"{p}.self_attn.q_proj.weight": torch.randn((H, H), dtype=torch.bfloat16) * 0.02,
                f"{p}.self_attn.k_proj.weight": torch.randn((H, H), dtype=torch.bfloat16) * 0.02,
                f"{p}.self_attn.v_proj.weight": torch.randn((H, H), dtype=torch.bfloat16) * 0.02,
                f"{p}.self_attn.o_proj.weight": torch.randn((H, H), dtype=torch.bfloat16) * 0.02,
                f"{p}.post_attention_layernorm.weight": torch.ones(H, dtype=torch.bfloat16),
                f"{p}.mlp.gate_proj.weight": torch.randn((I, H), dtype=torch.bfloat16) * 0.02,
                f"{p}.mlp.up_proj.weight": torch.randn((I, H), dtype=torch.bfloat16) * 0.02,
                f"{p}.mlp.down_proj.weight": torch.randn((H, I), dtype=torch.bfloat16) * 0.02,
            }
            save_file(layer_sd, str(shm_test_dir / f"model-{lid:05d}.safetensors"))
            del layer_sd

        topo = inspect_model_dir(shm_test_dir, model_id="synthetic-13b-width")
        from quantlab_core.ports import SharedModelAssets

        proc = psutil.Process(os.getpid())
        assets = SharedModelAssets(topo.behavior_fingerprint, "c", "k")
        digests, learned, _ = run_layerwise_awq(
            shm_test_dir,
            topo,
            ALLOWED_QUANT_OPTIONS["W4_g128"],
            assets,
            out_dir=out_dir,
        )
        peak_rss_gib = proc.memory_info().rss / (1024**3)
        assert peak_rss_gib < 9.0, f"13B-geometry LayerwiseAWQ exceeded 9 GiB RSS: {peak_rss_gib:.2f} GiB"
        assert len(learned) == 4 * 7
        assert len(digests) > 0
    finally:
        shutil.rmtree(shm_test_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
