"""Unit tests for M2: 5D VerdictPlanner, §6.1b Time Model, JSONL v2 Protocol, Staging & Resume."""

from __future__ import annotations

import errno
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from quantlab_core.ir import (
    ArchitectureSpec,
    HardwareProfile,
    ModelTopology,
    PersistenceProfile,
    RateDistortionPoint,
    RecipeIR,
    ResourceVector,
    RuntimeCheckResult,
    ScreenMeasurement,
    StageCostEstimate,
    SupportVerdict,
)
from quantlab_core.ports import LayerWeightBatch, QuantCodec, SharedModelAssets, StageContext
from quantlab_core.protocol import (
    ArtifactSealedEvent,
    CancelJobRequest,
    CandidateResultEvent,
    ErrorEvent,
    ExamFinishedEvent,
    ExamStartedEvent,
    HelloAckEvent,
    HelloRequest,
    HostStatusEvent,
    HostStatusUpdate,
    JobFinishedEvent,
    ProtocolError,
    RunExamRequest,
    ShutdownRequest,
    StageFinishedEvent,
    StageProgressEvent,
    StageStartedEvent,
    StartJobRequest,
    decode_client_message,
    decode_worker_event,
    encode_message,
)
from quantlab_core.requirements import (
    EwmaTimeCalibrator,
    GeometryProbeResult,
    VerdictPlanner,
    compute_effective_host_ram_bytes,
    compute_host_reserve_bytes,
    compute_recommended_wsl_memory_bytes,
    compute_recommended_wsl_processors,
    render_recommended_wslconfig,
)
from quantlab_engine.codecs.base_helpers import os_replace_with_retry
from quantlab_engine.scheduler import (
    Budget,
    BudgetExhaustedError,
    JobCancelledError,
    StdioJobServer,
    generate_ulid,
    reconcile_on_resume,
    run_with_gpu_oom_retry,
)
from quantlab_engine.scheduler.stage_proc import E_GPU_OOM, StageExecutionError

GIB = 1024**3


def _make_hw(
    *,
    gpu_name: str = "NVIDIA GeForce RTX 5070 Ti",
    vram_total_gib: float = 16.0,
    vram_free_gib: float = 15.2,
    ram_total_gib: float = 32.0,
    ram_avail_gib: float = 24.0,
    is_wsl2: bool = True,
    logical_cores: int = 16,
) -> HardwareProfile:
    return HardwareProfile(
        gpu_name=gpu_name,
        gpu_uuid="GPU-TEST-UUID",
        compute_capability=(12, 0),
        vram_total_bytes=int(vram_total_gib * GIB),
        vram_free_bytes=int(vram_free_gib * GIB),
        ram_total_bytes=int(ram_total_gib * GIB),
        ram_available_bytes=int(ram_avail_gib * GIB),
        shm_bytes=int(16 * GIB),
        scratch_free_bytes=int(200 * GIB),
        export_free_bytes=int(200 * GIB),
        logical_cores=logical_cores,
        is_wsl2=is_wsl2,
        numerics_key="test-key",
    )


def _make_topo(
    label: str,
    param_count: int,
    h: int,
    inter: int,
    vocab: int,
    layers: int,
) -> ModelTopology:
    return ModelTopology(
        model_id=label,
        source_path="/source",
        behavior_fingerprint=f"fp-{label}",
        arch=ArchitectureSpec(
            arch_family="llama",
            model_type="llama",
            norm_kind="rmsnorm",
            tie_word_embeddings=False,
            gguf_arch="llama",
            num_hidden_layers=layers,
            hidden_size=h,
            intermediate_size=inter,
            vocab_size=vocab,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=h // 32,
        ),
        checkpoint_bytes=param_count * 2,
        param_count=param_count,
        dtypes=("BF16",),
        max_layer_bytes=(param_count * 2) // layers,
        non_layer_bytes=vocab * h * 4,
    )


def test_calibration_matrix_0_5b_to_32b_and_wslconfig() -> None:
    hw_26 = _make_hw(ram_avail_gib=24.0, is_wsl2=True)  # M_use = 22 GiB
    hw_28 = _make_hw(ram_avail_gib=26.5, is_wsl2=True)  # M_use = 24.5 GiB
    hw_g4 = _make_hw(
        gpu_name="NVIDIA RTX PRO 6000 Blackwell Server (g4)",
        vram_total_gib=96.0,
        vram_free_gib=94.0,
        ram_total_gib=192.0,
        ram_avail_gib=180.0,
        is_wsl2=False,
    )
    planner = VerdictPlanner()

    t_05b = _make_topo("0.5B", 500_000_000, 896, 4864, 151936, 24)
    t_15b = _make_topo("1.5B", 1_540_000_000, 1536, 8960, 151936, 28)
    t_3b = _make_topo("3B", 3_090_000_000, 2048, 11008, 151936, 36)
    t_8b = _make_topo("8B", 8_030_000_000, 4096, 14336, 128256, 32)
    t_13b = _make_topo("13B", 13_015_000_000, 5120, 13824, 32000, 40)
    t_14b = _make_topo("14B", 14_770_000_000, 5120, 13824, 152064, 48)
    t_32b = _make_topo("32B", 32_760_000_000, 5120, 27648, 152064, 64)

    for small in (t_05b, t_15b, t_3b, t_8b):
        v = planner.plan(small, hw_26, ("fp8", "gguf", "awq"))
        assert v.severity.value == "green", f"{small.model_id} expected green, got {v}"

    v_13b = planner.plan(t_13b, hw_26, ("fp8", "gguf", "awq"))
    assert v_13b.severity.value == "yellow"
    assert 0.45 <= v_13b.offload_fraction <= 0.65
    assert v_13b.recommended_handle_mode == "digest_verified_recipe"

    v_14b_26 = planner.plan(t_14b, hw_26, ("fp8", "gguf", "awq"))
    assert v_14b_26.severity.value == "red"
    v_14b_28 = planner.plan(t_14b, hw_28, ("fp8", "gguf", "awq"))
    assert v_14b_28.severity.value == "yellow"

    v_32b_local = planner.plan(t_32b, hw_26, ("fp8", "gguf", "awq"))
    assert v_32b_local.severity.value == "red"
    v_32b_server = planner.plan(t_32b, hw_g4, ("fp8", "gguf", "awq"))
    assert v_32b_server.severity.value == "green"

    # §6.3 Adaptive Host Reserve + .wslconfig generation
    assert compute_host_reserve_bytes(32 * GIB, is_wsl2=True) == 5 * GIB
    assert compute_recommended_wsl_memory_bytes(32 * GIB) == 27 * GIB
    assert compute_recommended_wsl_memory_bytes(64 * GIB) == 56 * GIB
    assert compute_recommended_wsl_memory_bytes(128 * GIB) == 120 * GIB
    assert compute_recommended_wsl_processors(16) == 14
    assert compute_effective_host_ram_bytes(18 * GIB, 8 * GIB, 26 * GIB) == 26 * GIB
    wsl_cfg = render_recommended_wslconfig(32 * GIB, 16)
    assert "autoMemoryReclaim=gradual" in wsl_cfg
    assert "sparseVhd=true" in wsl_cfg
    assert "sysctl.vm.swappiness=1" in wsl_cfg
    assert "processors=14" in wsl_cfg


def test_verdict_planner_hexagonal_custom_codec() -> None:
    """Invariant 3: drop-in custom QuantCodec works without touching quantlab-core."""

    class _DummyNVFP4Codec:
        codec_id = "nvfp4"
        version = "0.1.0"

        def check_support(self, topo: ModelTopology, hw: HardwareProfile) -> SupportVerdict:
            _ = topo, hw
            return SupportVerdict(supported=True)

        def plan_resources(
            self,
            topo: ModelTopology,
            recipe: RecipeIR,
            hw: HardwareProfile,
            persistence: PersistenceProfile,
        ) -> list[StageCostEstimate]:
            _ = recipe, hw, persistence
            return [
                StageCostEstimate(
                    stage_id="nvfp4.quantize_and_eval",
                    track_id="nvfp4",
                    resources=ResourceVector(2 * GIB, 5 * GIB, 100 * 1024**2, topo.param_count // 2, 1),
                    estimated_seconds=90.0,
                )
            ]

        def coupled_module_groups(self, topo: ModelTopology) -> list[tuple[str, ...]]:
            return []

        def score_tensor_distortion(self, tensor_name, weight, diag_hessian, options):
            return [RateDistortionPoint(tensor_name, options[0].option_id, 4.0, 1024, 0.01)]

        def quantize(self, recipe, assets, persistence, ctx: StageContext):
            return Path(".")

        def run_cheap_screens(self, candidate, assets: SharedModelAssets, ctx: StageContext):
            return [ScreenMeasurement("nvfp4", 1.0, 1.0, True)]

        def stream_reference_weights(self, candidate, topo):
            yield LayerWeightBatch("layer.0", {})

        def persist_artifact(self, candidate, dest_dir: Path, ctx: StageContext):
            return []

        def verify_runtime(self, candidate_dir: Path, hw: HardwareProfile, ctx: StageContext):
            return RuntimeCheckResult(True, "ok", 1.0, 1.0)

    codec = _DummyNVFP4Codec()
    assert isinstance(codec, QuantCodec)
    hw = _make_hw()
    t_8b = _make_topo("8B", 8_030_000_000, 4096, 14336, 128256, 32)
    verdict = VerdictPlanner().plan(t_8b, hw, ("nvfp4",), codecs={"nvfp4": codec})
    assert verdict.severity.value == "green"
    assert verdict.codec_verdicts["nvfp4"].supported is True


def test_time_model_8b_13b_window_and_ewma_calibration() -> None:
    hw = _make_hw()
    planner = VerdictPlanner()
    t_8b = _make_topo("8B", 8_030_000_000, 4096, 14336, 128256, 32)
    t_13b = _make_topo("13B", 13_015_000_000, 5120, 13824, 32000, 40)

    probe_8b = GeometryProbeResult("GPU-TEST-UUID", "img", 4096, 14336, 128256, 6 * GIB, 42.0, 896.0, 12.0, 0.80)
    v_8b = planner.plan(t_8b, hw, ("fp8", "gguf", "awq"), probe=probe_8b)
    assert abs((v_8b.estimated_duration_s / 60.0) - 118.0) / 118.0 <= 0.10
    assert v_8b.time_estimate.primary_window_width_s <= 1800.0
    assert v_8b.time_estimate.probe_calibrated is True

    probe_13b = GeometryProbeResult("GPU-TEST-UUID", "img", 5120, 13824, 32000, 13 * GIB, 42.0, 896.0, 12.0, 0.80)
    v_13b = planner.plan(t_13b, hw, ("fp8", "gguf", "awq"), probe=probe_13b)
    assert abs((v_13b.estimated_duration_s / 60.0) - 221.0) / 221.0 <= 0.10
    assert v_13b.time_estimate.primary_window_width_s <= 1800.0

    # +extended GSM8K decode offload (~11.1 h)
    v_8b_ext = planner.plan(t_8b, hw, ("fp8", "gguf", "awq"), user_topics=("math_logic",), probe=probe_8b)
    assert abs((v_8b_ext.estimated_duration_s / 3600.0) - 11.1) / 11.1 <= 0.10
    assert v_8b_ext.time_estimate.decode_offload_warning is not None
    assert "Cloud L4/G4" in v_8b_ext.time_estimate.decode_offload_warning

    # Online EWMA convergence after Block 1 on 1.35x slower host
    ewma = EwmaTimeCalibrator()
    ewma.observe("baseline_block1", actual_s=270.0, predicted_s=200.0)
    assert abs(ewma.scale - 1.35) < 1e-6
    pt, lo, hi = ewma.predict_remaining(1000.0)
    assert abs(pt - 1350.0) < 1e-6
    assert (hi - lo) <= 600.0  # +-5 min live ETA cap


def test_jsonl_v2_protocol_roundtrip_and_stdio_server() -> None:
    # 1. Message & Event roundtrips
    msgs = [
        HelloRequest(client_version="0.2.0"),
        HostStatusUpdate(export_disk_free_bytes=50 * GIB, scratch_disk_free_bytes=50 * GIB, ram_available_bytes=20 * GIB),
        StartJobRequest(job_id="j1", model_source="/m", codecs=["fp8", "gguf"], user_topics=["math_logic"], resume=True),
        RunExamRequest(
            request_id="ex1",
            model_source="/m",
            target={"kind": "source", "model_fingerprint": "fp", "total_bytes": 1000},
            spec={"selected_topics": ["math_logic"], "suite_mode": "dev"},
        ),
        CancelJobRequest(job_id="j1"),
        ShutdownRequest(),
    ]
    for m in msgs:
        decoded = decode_client_message(encode_message(m))
        assert decoded == m

    events = [
        HelloAckEvent(engine_version="0.1.0", export_disk_free_bytes=100 * GIB, scratch_disk_free_bytes=100 * GIB, ram_available_bytes=20 * GIB),
        HostStatusEvent(export_disk_free_bytes=100 * GIB, scratch_disk_free_bytes=100 * GIB, ram_available_bytes=20 * GIB),
        StageStartedEvent(job_id="j1", stage_id="profiler.unified", track_id="shared", estimated_seconds=30.0),
        StageProgressEvent(job_id="j1", stage_id="track:fp8", track_id="fp8", fraction=0.5, eta_seconds=120.0, eta_low_seconds=100.0, eta_high_seconds=140.0, ewma_scale=1.05),
        StageFinishedEvent(job_id="j1", stage_id="track:fp8", track_id="fp8", status="ok", elapsed_seconds=45.0),
        CandidateResultEvent(job_id="j1", candidate_id="c1", codec_id="fp8", variant_id="FP8_DYNAMIC", recipe_summary={"option": "FP8_DYNAMIC"}, artifact_bytes=1000, status="PASS", lb_avg=0.98, ratio_avg=0.99, alpha_used=0.026),
        ArtifactSealedEvent(job_id="j1", artifact_id="a1", codec_id="fp8", variant_id="FP8_DYNAMIC", artifact_dir="/export/j1/a1", total_bytes=1000, report_path="/export/j1/a1/report.json", verified_manifest_path="/export/j1/a1/ARTIFACT_VERIFIED.json"),
        ExamStartedEvent(request_id="ex1", target_kind="source", selected_topics=["math_logic"], suite_mode="dev"),
        ExamFinishedEvent(request_id="ex1", report_card={"exam_id": "ex1", "overall_score_10": 7.5}),
        JobFinishedEvent(job_id="j1", status="COMPLETE", sealed_artifacts=[], track_errors={}, elapsed_seconds=60.0),
        ErrorEvent(code="E_DISK_LOW", message="low disk", job_id="j1"),
    ]
    for ev in events:
        decoded_ev = decode_worker_event(encode_message(ev))
        assert decoded_ev == ev

    with pytest.raises(ProtocolError):
        decode_client_message(json.dumps({"protocol_version": 1, "type": "hello"}))
    with pytest.raises(ProtocolError):
        decode_client_message("not-json")

    # 2. Live pipe-driven StdioJobServer test (exam + cancel + disk guard + shutdown)
    class _StubRunner:
        def __init__(self) -> None:
            self.hardware = _make_hw()
            self.codecs = {}
            self.daemon = None
            self.baseline_cache = None

        def run_job(self, job, policy, *, cancel_token=None, event_callback=None, **kwargs):
            _ = policy, kwargs
            if event_callback:
                event_callback(StageStartedEvent(job_id=job.job_id, stage_id="track:fp8", track_id="fp8"))
            assert cancel_token is not None
            for _ in range(50):
                if cancel_token.is_cancelled:
                    raise JobCancelledError(cancel_token.reason)
                time.sleep(0.02)
            raise AssertionError("Expected cancellation")

    class _StubExamRunner:
        def run_exam(self, *, target, spec, model_source, topo, codec=None, dev_limit=50):
            _ = model_source, topo, codec, dev_limit
            from quantlab_core.ir import ExamItemRecord, score_exam_card

            return score_exam_card(
                target,
                spec,
                {"commonsense_reading": [ExamItemRecord("hellaswag", 0, "h0", 1, 0.25)]},
                exam_id="ex-stub",
            )

    def _run_server_with_tmp(tmp_model_dir: Path) -> list[object]:
        req_lines = [
            encode_message(HelloRequest()),
            encode_message(
                RunExamRequest(
                    request_id="req-1",
                    model_source=str(tmp_model_dir),
                    target={"kind": "source", "model_fingerprint": "fp", "total_bytes": 100},
                    spec={"selected_topics": ["commonsense_reading"], "suite_mode": "dev"},
                )
            ),
            encode_message(
                StartJobRequest(job_id="j-disk", model_source=str(tmp_model_dir), codecs=["fp8"])
            ),
            # Trigger low-disk guard (< 5 GiB) while job is active
            encode_message(
                HostStatusUpdate(
                    export_disk_free_bytes=1 * GIB,
                    scratch_disk_free_bytes=50 * GIB,
                    ram_available_bytes=20 * GIB,
                )
            ),
        ]
        r_fd, w_fd = os.pipe()
        out_buf = io.StringIO()
        writer = os.fdopen(w_fd, "w", encoding="utf-8")
        reader = os.fdopen(r_fd, "r", encoding="utf-8")
        srv = StdioJobServer(
            stdin=reader,
            stdout=out_buf,
            export_root=tmp_model_dir,
            scratch_root=tmp_model_dir,
            host_status_interval_s=0.05,
            runner_factory=_StubRunner,  # type: ignore[arg-type]
            exam_runner_factory=lambda _r: _StubExamRunner(),  # type: ignore[arg-type]
        )

        import threading

        def _feed() -> None:
            for ln in req_lines[:3]:
                writer.write(ln)
                writer.flush()
                time.sleep(0.08)
            writer.write(req_lines[3])
            writer.flush()
            time.sleep(0.15)
            writer.write(encode_message(ShutdownRequest()))
            writer.flush()
            writer.close()

        t = threading.Thread(target=_feed, daemon=True)
        t.start()
        rc = srv.serve()
        t.join(timeout=2.0)
        reader.close()
        assert rc == 0
        return [decode_worker_event(line) for line in out_buf.getvalue().splitlines() if line.strip()]

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        (td_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "llama",
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "vocab_size": 100,
                }
            ),
            encoding="utf-8",
        )
        import struct

        hdr = json.dumps({"model.embed_tokens.weight": {"dtype": "BF16", "shape": [100, 64], "data_offsets": [0, 12800]}}).encode("utf-8")
        with (td_path / "model.safetensors").open("wb") as fh:
            fh.write(struct.pack("<Q", len(hdr)))
            fh.write(hdr)
            fh.write(b"\x00" * 12800)

        ev_list = _run_server_with_tmp(td_path)
        ev_types = [e.type for e in ev_list]
        assert "hello_ack" in ev_types
        assert "host_status" in ev_types
        assert "exam_started" in ev_types
        assert "exam_finished" in ev_types
        assert any(e.type == "error" and e.code == "E_DISK_LOW" for e in ev_list)
        assert any(e.type == "job_finished" and e.status == "CANCELLED" for e in ev_list)


def test_defender_retry_budget_cancel_and_kill_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Defender lock retry recovers after 3 EACCES failures, raises after >5
    src = tmp_path / "a.part"
    dst = tmp_path / "a.bin"
    src.write_text("ok", encoding="utf-8")
    attempts = {"n": 0}
    orig_replace = os.replace

    def _flaky_replace(s: object, d: object) -> None:
        attempts["n"] += 1
        if attempts["n"] <= 3:
            raise PermissionError(errno.EACCES, "Windows Defender lock")
        orig_replace(s, d)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "replace", _flaky_replace)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    os_replace_with_retry(src, dst, retries=5)
    assert dst.read_text(encoding="utf-8") == "ok"
    assert attempts["n"] == 4

    # 2. Budget & GPU OOM single offload-widening retry
    now = {"t": 100.0}
    b = Budget(limit_s=50.0, finalize_s=10.0, t0=100.0, clock=lambda: now["t"])
    assert b.allows_start() is True
    now["t"] = 142.0
    assert b.allows_start() is False
    with pytest.raises(BudgetExhaustedError):
        b.require_budget("stage.x")

    seen_widen: list[bool] = []

    def _oom_once(widen: bool) -> str:
        seen_widen.append(widen)
        if not widen:
            raise StageExecutionError(E_GPU_OOM, "CUDA out of memory")
        return "recovered"

    assert run_with_gpu_oom_retry(_oom_once, max_retries=1) == "recovered"
    assert seen_widen == [False, True]

    # 3. Real child process kill() mid-staging -> resume purges .staging-<ulid> & keeps sealed artifact
    job_dir = tmp_path / "export" / "job-crash"
    sealed_dir = job_dir / "fp8-FP8_DYNAMIC"
    sealed_dir.mkdir(parents=True, exist_ok=True)
    (sealed_dir / "model.safetensors").write_bytes(b"weights")
    (sealed_dir / "report.json").write_text("{}", encoding="utf-8")
    from quantlab_engine.codecs.base_helpers import sha256_file_dontneed

    (sealed_dir / "ARTIFACT_VERIFIED.json").write_text(
        json.dumps(
            {
                "job_id": "job-crash",
                "artifact_id": "fp8-FP8_DYNAMIC",
                "codec_id": "fp8",
                "variant_id": "FP8_DYNAMIC",
                "file_sha256": {
                    "model.safetensors": sha256_file_dontneed(sealed_dir / "model.safetensors")
                },
            }
        ),
        encoding="utf-8",
    )

    ulid = generate_ulid()
    assert len(ulid) == 26
    staging_dir = job_dir / f".staging-{ulid}"
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, time; "
                f"d = pathlib.Path(r'{staging_dir}'); "
                "d.mkdir(parents=True, exist_ok=True); "
                "(d / 'model.gguf.part').write_bytes(b'partial'); "
                "print('STAGING_READY', flush=True); "
                "time.sleep(30)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert child.stdout is not None
    ready_line = child.stdout.readline().strip()
    assert ready_line == "STAGING_READY"
    child.kill()
    child.wait(timeout=5)
    assert staging_dir.exists()

    purged, recovered = reconcile_on_resume(job_dir)
    assert any(p.name == staging_dir.name for p in purged)
    assert not staging_dir.exists()
    assert "fp8" in recovered
    assert (sealed_dir / "ARTIFACT_VERIFIED.json").exists()
