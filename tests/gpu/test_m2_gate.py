"""M2 End-to-End GPU Acceptance Gate executed inside quantlab-worker:dev (architecture_v2.md §9.2)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from quantlab_core.inspect import inspect_model_dir
from quantlab_core.ir import (
    ArchitectureSpec,
    GatePolicy,
    JobSpec,
    ModelTopology,
    PersistenceProfile,
)
from quantlab_core.protocol import (
    HelloRequest,
    RunExamRequest,
    ShutdownRequest,
    decode_worker_event,
    encode_message,
)
from quantlab_core.requirements import (
    EwmaTimeCalibrator,
    VerdictPlanner,
    estimate_job_time,
)
from quantlab_engine.codecs.base_helpers import sha256_file_dontneed
from quantlab_engine.eval_daemon import PersistentEvalDaemon, total_shm_quantlab_bytes
from quantlab_engine.hardware import ResourceSampler, run_geometry_probe
from quantlab_engine.scheduler import (
    PipelineRunner,
    detect_hardware_profile,
    generate_ulid,
    reconcile_on_resume,
)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def _resolve_cached_qwen_dir() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_ID, local_files_only=True))


def test_m2_live_geometry_probe_and_30min_window(tmp_path: Path) -> None:
    model_dir = _resolve_cached_qwen_dir()
    topo_05b = inspect_model_dir(model_dir, model_id=MODEL_ID)
    hw = detect_hardware_profile(scratch_root=Path("/data"), export_root=tmp_path)
    cache_dir = tmp_path / "probe_cache"

    # 1. Live 0.5B probe + disk cache hit
    p_05b = run_geometry_probe(topo_05b, hw, extended=False, cache_dir=cache_dir)
    assert p_05b.probe_duration_s <= 15.0
    assert p_05b.f_eff_tflops > 1.0
    assert p_05b.b_vram_gbps > 50.0
    assert p_05b.b_h2d_gbps > 1.0
    assert 0.50 <= p_05b.alpha_ov <= 0.96
    assert p_05b.cached is False

    t0_hit = time.monotonic()
    p_05b_hit = run_geometry_probe(topo_05b, hw, extended=False, cache_dir=cache_dir)
    assert p_05b_hit.cached is True
    assert (time.monotonic() - t0_hit) < 0.2

    # 2. Live 8B & 13B exact (H, I, V, O) geometry probes on RTX 5070 Ti -> Primary Window <= 30 min
    topo_8b = ModelTopology(
        model_id="Llama-3.1-8B-Instruct",
        source_path=str(model_dir),
        behavior_fingerprint="fp-8b",
        arch=ArchitectureSpec("llama", "llama", "rmsnorm", False, "llama", 32, 4096, 14336, 128256, 32, 8, 128),
        checkpoint_bytes=16_060_000_000,
        param_count=8_030_000_000,
        dtypes=("BF16",),
        max_layer_bytes=500_000_000,
        non_layer_bytes=2_100_000_000,
    )
    topo_13b = ModelTopology(
        model_id="Llama-13B-Dense",
        source_path=str(model_dir),
        behavior_fingerprint="fp-13b",
        arch=ArchitectureSpec("llama", "llama", "rmsnorm", False, "llama", 40, 5120, 13824, 32000, 40, 40, 128),
        checkpoint_bytes=26_030_000_000,
        param_count=13_015_000_000,
        dtypes=("BF16",),
        max_layer_bytes=650_000_000,
        non_layer_bytes=655_000_000,
    )
    p_8b = run_geometry_probe(topo_8b, hw, offloaded_bytes=6 * 1024**3, extended=False, cache_dir=cache_dir)
    p_13b = run_geometry_probe(topo_13b, hw, offloaded_bytes=13 * 1024**3, extended=False, cache_dir=cache_dir)
    assert p_8b.probe_duration_s <= 15.0
    assert p_13b.probe_duration_s <= 15.0

    est_8b = estimate_job_time(topo_8b, hw, ("fp8", "gguf", "awq"), suite="core-v2", probe=p_8b)
    est_13b = estimate_job_time(topo_13b, hw, ("fp8", "gguf", "awq"), suite="core-v2", probe=p_13b)
    assert est_8b.primary_window_width_s <= 1800.0
    assert est_13b.primary_window_width_s <= 1800.0

    # 3. Live +extended decode offload probe
    p_8b_ext = run_geometry_probe(topo_8b, hw, offloaded_bytes=6 * 1024**3, extended=True, cache_dir=cache_dir)
    assert p_8b_ext.decode_step_s is not None and p_8b_ext.decode_step_s > 0.0


def test_m2_resource_sampler_ewma_and_sigkill_resume(tmp_path: Path) -> None:
    model_dir = _resolve_cached_qwen_dir()
    export_root = tmp_path / "export"
    export_root.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware_profile(scratch_root=Path("/data"), export_root=export_root)
    topo = inspect_model_dir(model_dir, model_id=MODEL_ID)

    # 1. Measure live VRAM/RAM with ResourceSampler against VerdictPlanner envelope + EWMA
    verdict = VerdictPlanner().plan(topo, hw, ("fp8", "gguf"), suite="dev-v2")
    assert verdict.severity.value == "green"

    daemon = PersistentEvalDaemon(hw, batch_size=8, force_dtype="float32")
    runner = PipelineRunner(
        hardware=hw,
        export_root=export_root,
        scratch_root=Path("/data"),
        daemon=daemon,
    )
    job = JobSpec(
        job_id="m2-sigkill-job",
        model_source=str(model_dir),
        codecs=("fp8",),
        persistence=PersistenceProfile.SSD_ENDURANCE,
        suite="dev-v2",
        extra={"tasks_override": ("arc_easy", "hellaswag")},
    )
    policy = GatePolicy(threshold_avg=0.95, floor_task=0.90)

    with ResourceSampler(interval_s=0.1) as sampler:
        res_fp8 = runner.run_job(
            job,
            policy,
            limit_per_task=40,
            resamples=500,
            enable_runtime_check=False,
            run_probe=True,
        )
    assert sampler.snapshot is not None
    assert sampler.snapshot.peak_vram_bytes <= hw.v_use_bytes
    assert res_fp8.status == "COMPLETE"
    assert len(res_fp8.sealed_artifacts) == 1
    sealed_fp8_dir = Path(res_fp8.sealed_artifacts[0].artifact_dir)
    fp8_report_sha = sha256_file_dontneed(sealed_fp8_dir / "report.json")

    # Verify EwmaTimeCalibrator tightens remaining prediction cleanly
    ewma = EwmaTimeCalibrator()
    ewma.observe("block1", actual_s=12.0, predicted_s=10.0)
    pt, lo, hi = ewma.predict_remaining(100.0)
    assert abs(pt - 120.0) < 1e-6
    assert lo < pt < hi

    # 2. Real POSIX SIGKILL (kill -9) mid-staging of Track 2 -> resume purges .staging-* & preserves Track 1
    job_dir = export_root / job.job_id
    staging_dir = job_dir / f".staging-{generate_ulid()}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, time; "
                f"d = pathlib.Path('{staging_dir}'); "
                "d.mkdir(parents=True, exist_ok=True); "
                "(d / 'model.gguf.part').write_bytes(b'corrupt_partial'); "
                "print('READY', flush=True); "
                "time.sleep(30)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "READY"
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5)
    assert staging_dir.exists()

    # Resume with ("fp8", "gguf"): fp8 must NOT re-run; gguf must seal cleanly; .staging-* purged
    resumed_job = JobSpec(
        job_id=job.job_id,
        model_source=str(model_dir),
        codecs=("fp8", "gguf"),
        persistence=PersistenceProfile.SSD_ENDURANCE,
        suite="dev-v2",
        extra={"tasks_override": ("arc_easy", "hellaswag")},
    )
    res_resume = runner.run_job(
        resumed_job,
        policy,
        limit_per_task=40,
        resamples=500,
        enable_runtime_check=False,
        resume=True,
    )
    assert not staging_dir.exists(), "Unsealed .staging-* survived resume"
    assert any(Path(p).name == staging_dir.name for p in res_resume.purged_staging)
    assert sha256_file_dontneed(sealed_fp8_dir / "report.json") == fp8_report_sha
    assert {a.codec_id for a in res_resume.sealed_artifacts} == {"fp8", "gguf"}
    assert not any(r.codec_id == "fp8" for r in res_resume.results), "fp8 unexpectedly re-executed on resume"
    assert total_shm_quantlab_bytes() == 0

    # Verify reconcile_on_resume sees both sealed tracks cleanly
    purged2, sealed2 = reconcile_on_resume(job_dir)
    assert purged2 == []
    assert set(sealed2.keys()) == {"fp8", "gguf"}


def test_m2_serve_job_stdio_protocol_in_container(tmp_path: Path) -> None:
    model_dir = _resolve_cached_qwen_dir()
    topo = inspect_model_dir(model_dir, model_id=MODEL_ID)

    proc = subprocess.Popen(
        [
            "quantlab",
            "serve-job",
            "--export-root",
            str(tmp_path / "export"),
            "--scratch-root",
            "/data",
            "--host-status-interval",
            "0.2",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        payload = (
            encode_message(HelloRequest(client_version="0.2.0"))
            + encode_message(
                RunExamRequest(
                    request_id="gpu-exam-1",
                    model_source=str(model_dir),
                    target={
                        "kind": "source",
                        "model_fingerprint": topo.behavior_fingerprint,
                        "total_bytes": topo.checkpoint_bytes,
                    },
                    spec={"selected_topics": ["commonsense_reading"], "suite_mode": "dev"},
                    dev_limit=15,
                )
            )
            + encode_message(ShutdownRequest())
        )
        stdout_text, stderr_text = proc.communicate(input=payload, timeout=180)
        assert proc.returncode == 0, f"serve-job failed: {stderr_text}"
        events = [
            decode_worker_event(line)
            for line in stdout_text.splitlines()
            if line.strip()
        ]
        ev_types = [e.type for e in events]
        assert "hello_ack" in ev_types
        assert "exam_started" in ev_types
        assert "exam_finished" in ev_types
        exam_ev = next(e for e in events if e.type == "exam_finished")
        assert 1.0 <= exam_ev.report_card["overall_score_10"] <= 10.0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
