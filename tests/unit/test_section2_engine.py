"""Unit tests covering Roadmap Section 2.1, 2.2, and 2.3 engine upgrades."""

from __future__ import annotations

import hashlib
import json
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from quantlab_core.control_kernel import StageNode
from quantlab_core.ir import (
    ALLOWED_QUANT_OPTIONS,
    ArchitectureSpec,
    ExamItemRecord,
    ExamSpec,
    GatePolicy,
    HardwareProfile,
    JobSpec,
    ModelTopology,
    PerItemOutcome,
    PersistenceProfile,
    RateDistortionPoint,
    RecipeIR,
    ResourceVector,
    RuntimeCheckResult,
    ScreenMeasurement,
    SourceExamTarget,
    StageCostEstimate,
    SupportVerdict,
    TensorMetadata,
)
from quantlab_core.ports import (
    DigestVerifiedRecipeHandle,
    SharedModelAssets,
    ShmBufferHandle,
    StageContext,
    StrategyContext,
)


def _dummy_hw(cc: tuple[int, int] = (12, 0)) -> HardwareProfile:
    return HardwareProfile(
        gpu_name="Test GPU",
        gpu_uuid="gpu-test",
        compute_capability=cc,
        vram_total_bytes=16 * 1024**3,
        vram_free_bytes=15 * 1024**3,
        ram_total_bytes=32 * 1024**3,
        ram_available_bytes=24 * 1024**3,
        shm_bytes=12 * 1024**3,
        scratch_free_bytes=100 * 1024**3,
        export_free_bytes=100 * 1024**3,
        logical_cores=16,
    )


def _dummy_topo(source_path: str = "") -> ModelTopology:
    return ModelTopology(
        model_id="tiny-test",
        source_path=source_path,
        behavior_fingerprint="fp-test-1234",
        arch=ArchitectureSpec(
            arch_family="llama",
            model_type="llama",
            norm_kind="rmsnorm",
            tie_word_embeddings=False,
            gguf_arch="llama",
            num_hidden_layers=2,
            hidden_size=16,
            intermediate_size=32,
            vocab_size=64,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        ),
        checkpoint_bytes=64 * 1024**2,
        param_count=1_000_000,
        dtypes=("BF16",),
        max_layer_bytes=8 * 1024**2,
        non_layer_bytes=8 * 1024**2,
        tensors=(
            TensorMetadata(
                "model.layers.0.self_attn.q_proj.weight",
                "BF16",
                (16, 16),
                512,
                "model.safetensors",
            ),
        ),
        shard_files=("model.safetensors",),
    )


def _write_minimal_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    header: dict[str, Any] = {}
    offset = 0
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload.extend(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload))


def test_2_1_awq_activation_slab_mse_scale_search() -> None:
    torch = pytest.importorskip("torch")
    from quantlab_engine.codecs.awq.layerwise_awq import _search_coupled_awq_scale

    rng = torch.Generator().manual_seed(42)
    in_f, out_f = 64, 32
    w = torch.randn((out_f, in_f), generator=rng, dtype=torch.float32) * 0.2
    # Create an activation slab with strong salient outlier channels (0, 1)
    x = torch.randn((128, in_f), generator=rng, dtype=torch.float32) * 0.1
    x[:, 0] *= 25.0
    x[:, 1] *= 20.0

    opt = ALLOWED_QUANT_OPTIONS["W4_g64"]
    assets = SharedModelAssets("fp", "calib", "kld")
    scale = _search_coupled_awq_scale(
        [("model.layers.0.self_attn.q_proj.weight", w, opt)],
        assets,
        device=torch.device("cpu"),
        layer_activations={"model.layers.0.self_attn.q_proj.weight": x},
    )
    assert scale.shape == (in_f,)
    assert np.all(np.isfinite(scale))
    assert np.all(scale > 0.0)
    # Salient channels (0, 1) should be scaled noticeably above typical non-salient channels
    assert float(scale[0]) > float(np.median(scale)) * 1.2


def test_2_1_cheap_screens_validate_headers_and_catch_corruption(tmp_path: Path) -> None:
    from quantlab_engine.codecs.fp8.codec import FP8Codec
    from quantlab_engine.codecs.gguf.codec import GGUFCodec

    hw = _dummy_hw()
    topo = _dummy_topo(str(tmp_path))
    ctx = StageContext(
        job_id="j1",
        candidate_id="c1",
        work_dir=tmp_path / "work",
        source_dir=tmp_path,
        hardware=hw,
        persistence=PersistenceProfile.SSD_ENDURANCE,
        metadata={"topology": topo},
    )
    assets = SharedModelAssets("fp", "c", "k")

    # 1. FP8 cheap screen: valid headers PASS, missing scale FAIL, quantized lm_head FAIL
    fp8_good = tmp_path / "fp8_good"
    fp8_good.mkdir()
    _write_minimal_safetensors(
        fp8_good / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", (4, 4), b"\x00" * 16),
            "model.layers.0.self_attn.q_proj.weight_scale": ("F32", (4,), b"\x00\x00\x80\x3f" * 4),
            "lm_head.weight": ("BF16", (4, 4), b"\x00" * 32),
        },
    )
    (fp8_good / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "compressed-tensors", "format": "float-quantized"}}),
        encoding="utf-8",
    )
    fp8 = FP8Codec()
    res_ok = fp8.run_cheap_screens(fp8_good, assets, ctx)
    assert res_ok[0].kind == "fp8_header_dtype"
    assert res_ok[0].passed is True

    fp8_bad = tmp_path / "fp8_bad"
    fp8_bad.mkdir()
    _write_minimal_safetensors(
        fp8_bad / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", (4, 4), b"\x00" * 16),
            # missing weight_scale!
        },
    )
    res_bad = fp8.run_cheap_screens(fp8_bad, assets, ctx)
    assert res_bad[0].passed is False

    # 2. GGUF cheap screen: corrupt magic/truncated file FAILS, DigestVerifiedRecipeHandle with sub-4-bit FAILS
    gguf_bad = tmp_path / "gguf_bad"
    gguf_bad.mkdir()
    (gguf_bad / "model.gguf").write_bytes(b"NOPE" + b"\x00" * 64)
    gguf_codec = GGUFCodec()
    g_bad_res = gguf_codec.run_cheap_screens(gguf_bad, assets, ctx)
    assert g_bad_res[0].kind == "gguf_quantizer_crc"
    assert g_bad_res[0].passed is False

    bad_digest_handle = DigestVerifiedRecipeHandle(
        codec_id="gguf",
        variant_id="Q4_K_M",
        recipe=RecipeIR("gguf", "Q4_K_M", {}, {}, None, None, (), None, ""),
        per_tensor_compressed_sha256={"blk.0.attn_q.weight": "not-a-valid-sha256"},
        cached_quant_params_ref="missing-ref",
    )
    g_dig_bad = gguf_codec.run_cheap_screens(bad_digest_handle, assets, ctx)
    assert g_dig_bad[0].passed is False


def test_2_2_c4b_dockerfile_and_workflow_and_runtime_checks(tmp_path: Path, monkeypatch: Any) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    vllm_df_path = repo_root / "docker" / "worker-vllm.Dockerfile"
    if vllm_df_path.is_file():
        vllm_df = vllm_df_path.read_text(encoding="utf-8")
        assert "/opt/venv-vllm" in vllm_df
        assert "QUANTLAB_VLLM_PYTHON=/opt/venv-vllm/bin/python" in vllm_df

    docker_yml_path = repo_root / ".github" / "workflows" / "docker-public.yml"
    if docker_yml_path.is_file():
        docker_yml = docker_yml_path.read_text(encoding="utf-8")
        assert "worker-vllm.Dockerfile" in docker_yml
        assert "quantlab-worker-vllm" in docker_yml

    # vLLM runtime check: max_model_len=2050 + <=2% HF PPL agreement enforcement
    from quantlab_engine.eval_daemon import runtime_vllm

    fake_py = tmp_path / "python"
    fake_py.write_text("", encoding="utf-8")
    art_dir = tmp_path / "art"
    art_dir.mkdir()
    (art_dir / "config.json").write_text(json.dumps({"max_position_embeddings": 4096}), encoding="utf-8")

    captured_cmd: list[str] = []

    class _FakeProc:
        def __init__(self, ppl: float) -> None:
            self.returncode = 0
            self.stderr = ""
            payload = {
                "finite": True,
                "ppl": ppl,
                "nll": 2.302585,
                "n_tokens": 128,
                "n_out": 2,
                "prompt_token_ids": [[1, 2, 3, 4]],
            }
            self.stdout = runtime_vllm._JSON_MARKER + json.dumps(payload)

    from quantlab_engine.scheduler import stage_proc

    def _fake_run(cmd: list[str], **_kw: Any) -> _FakeProc:
        captured_cmd[:] = cmd
        return _FakeProc(ppl=10.15)  # 1.5% diff vs 10.0 -> PASS

    monkeypatch.setattr(stage_proc, "run_isolated_subprocess", _fake_run)
    res_pass = runtime_vllm.verify_artifact_with_vllm(
        art_dir,
        calib_prompts=["hello world"],
        vllm_python=str(fake_py),
        hf_reference_ppl=10.0,
        hw=_dummy_hw(cc=(8, 9)),
        codec_id="awq",
    )
    assert res_pass is not None
    assert res_pass.passed is True
    assert res_pass.metric_name == "vllm_ppl_rel_diff"
    assert captured_cmd[5] == "2050"

    # > 2% diff on sm_89 must FAIL
    monkeypatch.setattr(stage_proc, "run_isolated_subprocess", lambda _cmd, **_kw: _FakeProc(ppl=10.50))
    res_fail = runtime_vllm.verify_artifact_with_vllm(
        art_dir,
        calib_prompts=["hello world"],
        vllm_python=str(fake_py),
        hf_reference_ppl=10.0,
        hw=_dummy_hw(cc=(8, 9)),
        codec_id="fp8",
    )
    assert res_fail is not None
    assert res_fail.passed is False

    # Same >2% diff on FP8 sm_120 warns cleanly per §3.4
    res_warn = runtime_vllm.verify_artifact_with_vllm(
        art_dir,
        calib_prompts=["hello world"],
        vllm_python=str(fake_py),
        hf_reference_ppl=10.0,
        hw=_dummy_hw(cc=(12, 0)),
        codec_id="fp8",
    )
    assert res_warn is not None
    assert res_warn.passed is True
    assert res_warn.warning == "fp8_vllm_warn_non_89_90"

    # GGUF llama-perplexity fail-closed when binary missing
    from quantlab_engine.codecs.gguf import kld_screen

    monkeypatch.setattr(kld_screen, "_resolve_llama_binary", lambda _name: None)
    dummy_gguf = tmp_path / "model.gguf"
    dummy_gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    miss = kld_screen.run_llama_perplexity(dummy_gguf, "sample text", _dummy_hw(), _dummy_topo())
    assert miss.passed is False
    assert miss.metric_name == "llama_perplexity_missing"


def test_2_3_exam_runner_dev_doc_alignment_and_path_doc_ids(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from quantlab_engine.eval_daemon.daemon import PersistentEvalDaemon
    from quantlab_engine.eval_daemon.exam_runner import ExamRunner
    from quantlab_engine.scheduler.export_store import write_distilled_items_gz

    hw = _dummy_hw()
    topo = _dummy_topo(str(tmp_path))

    # Synthetic 200-item dataset for arc_challenge
    all_items = [
        PerItemOutcome(
            task_id="arc_challenge",
            doc_id=i,
            prompt_sha256_64=f"{i:016x}",
            correct=1 if (i % 3 != 0) else 0,
            chance=0.25,
            stratum="default",
        )
        for i in range(200)
    ]

    # Save full harvested artifact items
    art_dir = tmp_path / "artifact"
    write_distilled_items_gz(art_dir / "items" / "candidate.jsonl.gz", {"arc_challenge": all_items})

    class _FakeDaemon:
        hardware = hw

        def score_items_for_exam(
            self,
            _model_source: str,
            _topo: ModelTopology,
            tasks: list[str],
            doc_ids_by_task: dict[str, set[int]] | None = None,
            *,
            codec: Any = None,
            candidate: Any = None,
            limit: int | None = None,
        ) -> dict[str, list[ExamItemRecord]]:
            _ = doc_ids_by_task, codec, candidate
            out: dict[str, list[ExamItemRecord]] = {}
            for t in tasks:
                src = all_items if t == "arc_challenge" else [
                    PerItemOutcome(t, i, f"{t}-{i}", i % 2, 0.25, t if t.startswith("mmlu_") else "default")
                    for i in range(200)
                ]
                sliced = src[:limit] if limit is not None else src
                out[t] = [
                    ExamItemRecord(it.task_id, it.doc_id, it.prompt_sha256_64, it.correct, it.chance, it.stratum)
                    for it in sliced
                ]
            return out

    # Use a single-task topic check via _select_aligned_dev_scoring_items directly and full ExamRunner
    from quantlab_engine.eval_daemon.exam_runner import (
        _dev_raw_fetch_limit,
        _select_aligned_dev_scoring_items,
    )

    dev_lim = 25
    raw_lim = _dev_raw_fetch_limit(dev_lim)
    full_recs = [ExamItemRecord(it.task_id, it.doc_id, it.prompt_sha256_64, it.correct, it.chance, it.stratum) for it in all_items]
    src_picked = _select_aligned_dev_scoring_items(full_recs[:raw_lim], task_id="arc_challenge", dev_limit=dev_lim)
    art_picked = _select_aligned_dev_scoring_items(full_recs, task_id="arc_challenge", dev_limit=dev_lim)
    assert len(src_picked) == dev_lim
    assert [it.doc_id for it in src_picked] == [it.doc_id for it in art_picked]

    # Verify PersistentEvalDaemon.score_items_for_exam forwards doc_ids_by_task when candidate is a Path
    daemon = PersistentEvalDaemon(hw)
    received_doc_ids: dict[str, Any] = {}

    def _fake_eval_art(
        _model_dir: Path,
        _art_dir: Path,
        _codec: Any,
        _topo: ModelTopology,
        tasks: Any,
        *,
        limit: int | None = None,
        doc_ids_by_task: dict[str, set[int]] | None = None,
    ) -> dict[str, list[PerItemOutcome]]:
        received_doc_ids["doc_ids"] = doc_ids_by_task
        return {t: [PerItemOutcome(t, 7, "abc", 1, 0.25, "default")] for t in tasks}

    daemon.evaluate_artifact_dir = _fake_eval_art  # type: ignore[method-assign]
    out_recs = daemon.score_items_for_exam(
        str(tmp_path),
        topo,
        ["arc_challenge"],
        doc_ids_by_task={"arc_challenge": {7}},
        codec=object(),  # type: ignore[arg-type]
        candidate=art_dir,
    )
    assert received_doc_ids["doc_ids"] == {"arc_challenge": {7}}
    assert [r.doc_id for r in out_recs["arc_challenge"]] == [7]

    # Verify ExamRunner completes cleanly with _FakeDaemon
    er = ExamRunner(_FakeDaemon())  # type: ignore[arg-type]
    pre_card = er.run_exam(
        target=SourceExamTarget(model_fingerprint=topo.behavior_fingerprint, total_bytes=1000),
        spec=ExamSpec(selected_topics=("commonsense_reading",), suite_mode="dev"),
        model_source=str(tmp_path),
        topo=topo,
        dev_limit=20,
    )
    assert pre_card.topics and pre_card.topics[0].n_items > 0


def test_2_3_cloud_brain_real_distortion_and_serve_job_wiring(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from quantlab_engine.scheduler.serve_job import StdioJobServer
    from quantlab_engine.solvers.cloud_brain_proxy import CloudBrainSolverProxy, _extract_rd_points

    # Create a real safetensors shard on disk so _extract_rd_points uses codec.score_tensor_distortion
    w_bytes = np.ones((4, 4), dtype=np.float32).tobytes()
    _write_minimal_safetensors(
        tmp_path / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ("F32", (4, 4), w_bytes)},
    )
    topo = _dummy_topo(str(tmp_path))
    called_tensors: list[str] = []

    class _SpyCodec:
        codec_id = "awq"
        version = "1.0"

        def coupled_module_groups(self, _t: ModelTopology) -> list[tuple[str, ...]]:
            return [("model.layers.0.self_attn.q_proj.weight",)]

        def score_tensor_distortion(
            self,
            tensor_name: str,
            _weight: Any,
            _diag_hessian: Any,
            options: Any,
        ) -> list[RateDistortionPoint]:
            called_tensors.append(tensor_name)
            return [
                RateDistortionPoint(
                    tensor_name=tensor_name,
                    option_id=o.option_id,
                    bits_per_weight=o.bits_per_weight,
                    bytes_estimated=16,
                    distortion=0.1234,
                )
                for o in options
            ]

    sctx = StrategyContext(
        job=JobSpec("j1", str(tmp_path), ("awq",)),
        topology=topo,
        profile=_dummy_hw(),
        gate=GatePolicy(),
        baseline_summary={},
        planned_budget={},
    )
    pts = _extract_rd_points(sctx, _SpyCodec(), SharedModelAssets("fp", "c", "k"))  # type: ignore[arg-type]
    assert called_tensors == ["model.layers.0.self_attn.q_proj.weight"]
    assert all(abs(p.distortion - 0.1234) < 1e-9 for p in pts)

    srv = StdioJobServer(api_base_url="https://api.test.local", api_key="ql_live_secret")
    solver = srv._resolve_solver()
    assert isinstance(solver, CloudBrainSolverProxy)


def test_2_3_dag_runner_gpu_tokens_zero_async_overlap(tmp_path: Path, monkeypatch: Any) -> None:
    """Prove gpu_tokens=0 CPU stages genuinely overlap concurrently with gpu_tokens=1 tracks (§6.2)."""
    pytest.importorskip("torch")
    from quantlab_engine.scheduler import dag_runner

    hw = _dummy_hw()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "vocab_size": 64,
            }
        ),
        encoding="utf-8",
    )
    _write_minimal_safetensors(
        model_dir / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ("BF16", (16, 16), b"\x00" * 512)},
    )
    topo = _dummy_topo(str(model_dir))

    gpu_started = threading.Event()
    cpu_started = threading.Event()
    overlap_proven = {"yes": False}

    class _FastCodec:
        codec_id = "fp8"
        version = "1.0"

        def check_support(self, _t: ModelTopology, _h: HardwareProfile) -> SupportVerdict:
            return SupportVerdict(True)

        def plan_resources(
            self, _t: ModelTopology, _r: RecipeIR, _h: HardwareProfile, _p: PersistenceProfile
        ) -> list[StageCostEstimate]:
            return [
                StageCostEstimate(
                    stage_id="track:fp8",
                    track_id="fp8",
                    resources=ResourceVector(1024, 1024, 1024, 1024, 1),
                    estimated_seconds=1.0,
                )
            ]

        def coupled_module_groups(self, _t: ModelTopology) -> list[tuple[str, ...]]:
            return []

        def score_tensor_distortion(self, *_a: Any, **_k: Any) -> list[RateDistortionPoint]:
            return []

        def quantize(self, recipe: RecipeIR, _a: SharedModelAssets, _p: PersistenceProfile, ctx: StageContext) -> ShmBufferHandle:
            gpu_started.set()
            if cpu_started.wait(timeout=2.0):
                overlap_proven["yes"] = True
            shm_d = tmp_path / "shm_fp8"
            shm_d.mkdir(parents=True, exist_ok=True)
            f = shm_d / "weights.bin"
            f.write_bytes(b"ok")
            return ShmBufferHandle(
                codec_id="fp8",
                variant_id=recipe.variant_id,
                shm_dir=shm_d,
                file_sha256={"weights.bin": hashlib.sha256(b"ok").hexdigest()},
                total_bytes=2,
                recipe=recipe,
            )

        def run_cheap_screens(self, *_a: Any) -> list[ScreenMeasurement]:
            return [ScreenMeasurement("ok", 1.0, 1.0, True)]

        def stream_reference_weights(self, *_a: Any) -> Any:
            return iter(())

        def persist_artifact(self, _c: Any, dest_dir: Path, _ctx: StageContext) -> list[Path]:
            dest_dir.mkdir(parents=True, exist_ok=True)
            out = dest_dir / "weights.bin"
            out.write_bytes(b"ok")
            return [out]

        def verify_runtime(self, *_a: Any) -> RuntimeCheckResult:
            return RuntimeCheckResult(True, "ok", 1.0, 1.0)

    class _FakeDaemon:
        hardware = hw
        extra_cpu_offload_fraction = 0.0

        def evaluate_baseline(self, _ms: str, _t: ModelTopology, tasks: Any, **_kw: Any) -> dict[str, list[PerItemOutcome]]:
            return {
                t: [PerItemOutcome(t, i, f"p{i}", 1, 0.25, "default") for i in range(40)]
                for t in tasks
            }

        def evaluate_candidate(self, _c: Any, _h: Any, _t: ModelTopology, tasks: Any, _b: Any, **_kw: Any) -> tuple[dict[str, list[PerItemOutcome]], None]:
            return (
                {
                    t: [PerItemOutcome(t, i, f"p{i}", 1, 0.25, "default") for i in range(40)]
                    for t in tasks
                },
                None,
            )

    monkeypatch.setattr(dag_runner, "inspect_model_dir", lambda _p: topo)

    class _FakeProfiler:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            pass

        def profile(self, *_a: Any, **_k: Any) -> SharedModelAssets:
            return SharedModelAssets(topo.behavior_fingerprint, "c", "k")

    monkeypatch.setattr(dag_runner, "UnifiedModelProfiler", _FakeProfiler)

    def _cpu_sidecar() -> None:
        cpu_started.set()
        gpu_started.wait(timeout=2.0)
        time.sleep(0.05)

    cpu_node = StageNode(
        stage_id="cpu:telemetry_upload",
        track_id="shared_cpu",
        resources=ResourceVector(0, 1024, 0, 0, 0),
    )
    runner = dag_runner.PipelineRunner(
        hardware=hw,
        export_root=tmp_path / "export",
        scratch_root=tmp_path / "scratch",
        codecs={"fp8": _FastCodec()},  # type: ignore[dict-item]
        daemon=_FakeDaemon(),  # type: ignore[arg-type]
    )
    res = runner.run_job(
        JobSpec(
            job_id="job-overlap",
            model_source=str(model_dir),
            codecs=("fp8",),
            suite="dev-v2",
            test_mode=True,
            publish=True,
            extra={"tasks_override": ("arc_challenge", "hellaswag")},
        ),
        GatePolicy(test_mode=True, publish=True),
        resamples=200,
        enable_runtime_check=False,
        extra_cpu_stages=[(cpu_node, _cpu_sidecar)],
    )
    assert res.status == "COMPLETE"
    assert overlap_proven["yes"] is True
    assert len(res.sealed_artifacts) == 1


def test_sec24_live_validation_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression coverage for real Qwen3-8B / Llama-2-13B issues fixed in Section 2.4."""
    import ast
    import subprocess

    from quantlab_engine.codecs.gguf.dequant_stream import (
        _GGUF_TO_HF_LAYER,
        hf_to_gguf_tensor_name,
    )
    from quantlab_engine.eval_daemon import runtime_vllm

    # 1. Qwen3 GGUF q_norm / k_norm bidirectional mapping
    assert hf_to_gguf_tensor_name("model.layers.0.self_attn.q_norm.weight") == "blk.0.attn_q_norm.weight"
    assert hf_to_gguf_tensor_name("model.layers.3.self_attn.k_norm.weight") == "blk.3.attn_k_norm.weight"
    assert _GGUF_TO_HF_LAYER["attn_q_norm.weight"] == "self_attn.q_norm.weight"
    assert _GGUF_TO_HF_LAYER["attn_k_norm.weight"] == "self_attn.k_norm.weight"

    # 2. vLLM inline script parses cleanly with ast.parse() and strips expandable_segments
    art_dir = tmp_path / "art"
    art_dir.mkdir()
    (art_dir / "config.json").write_text(json.dumps({"max_position_embeddings": 4096}), encoding="utf-8")
    fake_py = tmp_path / "vllm_py"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")

    captured_script: list[str] = []
    captured_env: list[dict[str, str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_script.append(cmd[2])
        captured_env.append(dict(kwargs.get("env") or {}))
        payload = {
            "finite": True,
            "ppl": 10.0,
            "nll": 2.302585,
            "n_tokens": 128,
            "n_out": 1,
            "prompt_token_ids": [[1, 2, 3]],
        }
        return subprocess.CompletedProcess(
            cmd, 0, stdout=f"{runtime_vllm._JSON_MARKER}{json.dumps(payload)}\n", stderr=""
        )

    from quantlab_engine.scheduler import stage_proc

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
    monkeypatch.setattr(stage_proc, "run_isolated_subprocess", _fake_run)
    rt = runtime_vllm.verify_artifact_with_vllm(
        art_dir,
        calib_prompts=["hello world"],
        vllm_python=str(fake_py),
        hf_reference_ppl=10.05,
    )
    assert rt is not None and rt.passed is True and rt.warning == ""
    ast.parse(captured_script[0])
    assert "expandable_segments" not in captured_env[0].get("PYTORCH_CUDA_ALLOC_CONF", "")
    assert "max_split_size_mb:128" in captured_env[0].get("PYTORCH_CUDA_ALLOC_CONF", "")

    # 3. FP8 dynamic quantization preserves 2D (out_features, 1) weight_scale for vLLM
    try:
        import torch
        from quantlab_engine.codecs.fp8.quantizer import quantize_tensor_fp8_dynamic

        w = torch.randn(32, 64, dtype=torch.bfloat16)
        q, scale, _deq = quantize_tensor_fp8_dynamic(w, device=torch.device("cpu"))
        assert tuple(q.shape) == (32, 64)
        assert tuple(scale.shape) == (32, 1)
    except ImportError:
        pass

