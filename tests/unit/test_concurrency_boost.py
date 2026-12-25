"""Concurrency, race-condition, and deadlock regression tests for quantlab."""

from __future__ import annotations

import io
import os
import signal
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import patch

import pytest
from quantlab_core.ir import (
    ArchitectureSpec,
    GatePolicy,
    HardwareProfile,
    ModelTopology,
    PerItemOutcome,
    PersistenceProfile,
    RecipeIR,
    TensorMetadata,
    TensorQuantOption,
)
from quantlab_core.ports import StageContext
from quantlab_core.protocol import (
    CancelJobRequest,
    ShutdownRequest,
    StartJobRequest,
    encode_message,
)
from quantlab_engine.eval_daemon.shm_dataset import SingleTaskShmStage
from quantlab_engine.scheduler.cancel import CancelToken
from quantlab_engine.scheduler.export_store import (
    LocalExportStore,
    generate_ulid,
    verify_sealed_artifact_dir,
)
from quantlab_engine.scheduler.ledger import JobLedger, load_job_ledger, save_job_ledger
from quantlab_engine.scheduler.serve_job import StdioJobServer


def _dummy_hw() -> HardwareProfile:
    gib = 1024**3
    return HardwareProfile(
        gpu_name="RTX 5070 Ti",
        gpu_uuid="GPU-boost-test",
        compute_capability=(12, 0),
        vram_total_bytes=16 * gib,
        vram_free_bytes=15 * gib,
        ram_total_bytes=32 * gib,
        ram_available_bytes=28 * gib,
        shm_bytes=14 * gib,
        scratch_free_bytes=200 * gib,
        export_free_bytes=200 * gib,
        logical_cores=16,
        is_wsl2=False,
        driver_version="570.00",
        numerics_key="GPU-boost-test:sm_120:570.00",
    )


def _dummy_topo(source_dir: Path) -> ModelTopology:
    return ModelTopology(
        model_id="test/boost",
        source_path=str(source_dir),
        arch=ArchitectureSpec(
            model_type="qwen2",
            arch_family="qwen2",
            gguf_arch="qwen2",
            norm_kind="rmsnorm",
            num_hidden_layers=2,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=16,
            vocab_size=256,
            tie_word_embeddings=False,
        ),
        tensors=(TensorMetadata("model.layers.0.self_attn.q_proj.weight", "BF16", (64, 64), 8192, "s.safetensors"),),
        dtypes=("BF16",),
        param_count=100_000,
        checkpoint_bytes=200_000,
        max_layer_bytes=65_536,
        non_layer_bytes=65_536,
        behavior_fingerprint="fp-boost",
    )


def test_generate_ulid_concurrent_uniqueness() -> None:
    results: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def _worker() -> None:
        barrier.wait()
        local = [generate_ulid() for _ in range(200)]
        with lock:
            results.extend(local)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert len(results) == 1600
    assert len(set(results)) == 1600


def test_concurrent_local_export_store_publish_does_not_delete_sibling_staging_or_ledger(
    tmp_path: Path,
) -> None:
    src_dir = tmp_path / "src_model"
    src_dir.mkdir()
    (src_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")

    export_root = tmp_path / "export"
    job_id = "job-concurrent-pub"
    job_dir = export_root / job_id
    # Seed a genuinely stale orphan .staging-* dir before concurrent publishes start
    stale_dir = job_dir / ".staging-STALEORPHAN"
    stale_dir.mkdir(parents=True)
    (stale_dir / "stale.bin").write_bytes(b"stale")

    store = LocalExportStore(export_root)
    topo = _dummy_topo(src_dir)
    hw = _dummy_hw()
    policy = GatePolicy(threshold_avg=0.95, floor_task=0.90, familywise_confidence=0.95)
    tasks = ("hellaswag", "arc_challenge")
    items = {
        t: [PerItemOutcome(t, i, f"{t}_{i}", 1, 0.25, "default") for i in range(25)]
        for t in tasks
    }

    both_in_staging = threading.Barrier(2, timeout=10.0)

    class _BarrierCodec:
        def __init__(self, cid: str) -> None:
            self.codec_id = cid

        def persist_artifact(self, _cand: Any, staging_dir: Path, _ctx: StageContext) -> list[Path]:
            out = staging_dir / f"model.{self.codec_id}"
            out.write_bytes(f"weights-{self.codec_id}".encode())
            # Wait until BOTH sibling publishes have active .staging-* dirs simultaneously!
            both_in_staging.wait()
            # Write another file after sibling called purge_unsealed_staging -> must still exist!
            out2 = staging_dir / f"extra.{self.codec_id}"
            out2.write_bytes(b"after-barrier")
            return [out, out2]

    errors: list[BaseException] = []
    sealed_dirs: list[Path] = []
    ledger_stop = threading.Event()

    def _ledger_writer() -> None:
        ledger = JobLedger(job_id=job_id, model_source=str(src_dir), suite="core-v2")
        while not ledger_stop.is_set():
            try:
                save_job_ledger(job_dir, ledger)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                return

    def _publish_track(cid: str) -> None:
        try:
            recipe = RecipeIR(
                codec_id=cid,
                variant_id="Q4_K_M" if cid == "gguf" else "FP8_DYNAMIC",
                global_defaults={},
                tensor_assignments={
                    "*": TensorQuantOption("Q4_K_M", 4.5, 128, True)
                },
                transform=None,
                calibration=None,
                screens=(),
                task_order=None,
                rationale="concurrent-test",
            )
            ctx = StageContext(
                job_id=job_id,
                candidate_id=f"{cid}-1",
                work_dir=tmp_path / "work" / cid,
                source_dir=src_dir,
                hardware=hw,
                persistence=PersistenceProfile.SSD_ENDURANCE,
            )
            sealed, _rep = store.publish(
                job_id=job_id,
                artifact_id=f"{cid}-art",
                topology=topo,
                codec=_BarrierCodec(cid),  # type: ignore[arg-type]
                candidate=src_dir,
                recipe=recipe,
                gate_policy=policy,
                alpha_used=0.04,
                baseline_items=items,
                candidate_items=items,
                suite_tasks=tasks,
                ctx=ctx,
            )
            sealed_dirs.append(Path(sealed.artifact_dir))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t_ledger = threading.Thread(target=_ledger_writer, daemon=True)
    t1 = threading.Thread(target=_publish_track, args=("gguf",))
    t2 = threading.Thread(target=_publish_track, args=("fp8",))
    t_ledger.start()
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)
    ledger_stop.set()
    t_ledger.join(timeout=5.0)

    assert errors == [], f"Unexpected concurrent publish/ledger errors: {errors}"
    assert len(sealed_dirs) == 2
    assert not stale_dir.exists(), "Stale orphan .staging dir should still be purged"
    for sdir in sealed_dirs:
        assert verify_sealed_artifact_dir(sdir, check_hashes=True) is not None
    assert load_job_ledger(job_dir) is not None


def test_cancel_token_signal_handler_does_not_deadlock_while_lock_held() -> None:
    tok = CancelToken()
    with tok.install_signal_handlers():
        handler = signal.getsignal(signal.SIGINT)
        assert callable(handler)
        # Re-enter signal handler on the SAME thread while holding tok._lock -> must NOT deadlock!
        with tok._lock:
            handler(signal.SIGINT, None)
            assert tok.is_cancelled is True
        # After releasing tok._lock, reaper thread completes cancel() and sets _event
        assert tok.wait(timeout_s=2.0) is True
        assert tok.reason == f"signal:{signal.SIGINT}"


def test_stdio_server_cancel_before_start_and_concurrent_get_runner(tmp_path: Path) -> None:
    # 1. Concurrent _get_runner() instantiates runner_factory exactly once
    calls = 0
    call_lock = threading.Lock()

    def _slow_factory() -> Any:
        nonlocal calls
        time.sleep(0.05)
        with call_lock:
            calls += 1
        return SimpleNamespace(hardware=_dummy_hw())

    srv_r = StdioJobServer(
        stdin=io.StringIO(""),
        stdout=io.StringIO(),
        export_root=tmp_path / "exp",
        scratch_root=tmp_path / "scr",
        runner_factory=_slow_factory,
    )
    barrier = threading.Barrier(4)
    got: list[Any] = []

    def _get() -> None:
        barrier.wait()
        got.append(srv_r._get_runner())

    ts = [threading.Thread(target=_get) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=5.0)
    assert calls == 1
    assert len({id(x) for x in got}) == 1

    # 2. CancelJobRequest arriving while StartJobRequest is still queued/initializing cancels it
    saw_cancelled: list[bool] = []

    class _CancelCheckRunner:
        hardware = _dummy_hw()

        def run_job(self, _job: Any, _policy: Any, *, cancel_token: CancelToken, **_kw: Any) -> Any:
            saw_cancelled.append(cancel_token.is_cancelled)
            cancel_token.check()
            raise AssertionError("Expected pre-queued cancel_token to be cancelled")

    start_line = encode_message(
        StartJobRequest(job_id="j-early-cancel", model_source=str(tmp_path), codecs=["gguf"])
    )
    cancel_line = encode_message(CancelJobRequest(job_id="j-early-cancel", reason="fast_user_cancel"))
    shutdown_line = encode_message(ShutdownRequest())

    # Slow runner factory ensures reader thread processes CancelJobRequest BEFORE _handle_start_job sets _active_cancel
    def _delayed_runner() -> Any:
        time.sleep(0.15)
        return _CancelCheckRunner()

    out_buf = io.StringIO()
    srv = StdioJobServer(
        stdin=io.StringIO(start_line + cancel_line + shutdown_line),
        stdout=out_buf,
        export_root=tmp_path / "exp2",
        scratch_root=tmp_path / "scr2",
        host_status_interval_s=60.0,
        runner_factory=_delayed_runner,
    )
    assert srv.serve() == 0
    assert saw_cancelled == [True]
    assert '"status":"CANCELLED"' in out_buf.getvalue().replace(" ", "")


def test_daemon_background_io_prevents_false_fd_leak_while_keeping_strict_solo_audit(
    tmp_path: Path,
) -> None:
    fake_prefix = types.ModuleType("quantlab_engine.eval_daemon.prefix_hflm")
    fake_prefix.PrefixHFLM = object  # type: ignore[attr-defined]
    fake_prefix.enforce_no_tf32 = lambda: None  # type: ignore[attr-defined]

    class _DummyTorch:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def empty_cache() -> None:
                pass

    injected: dict[str, Any] = {"torch": _DummyTorch}
    if "torch" not in sys.modules:
        injected["quantlab_engine.eval_daemon.prefix_hflm"] = fake_prefix

    hw = _dummy_hw()
    topo = _dummy_topo(tmp_path)
    fd_counter = {"n": 10}

    with (
        patch.dict(sys.modules, injected),
        patch("quantlab_engine.eval_daemon.shm_dataset.shm_root_dir", return_value=tmp_path / "shm"),
    ):
        from quantlab_core.ir import GateIntegrityError
        from quantlab_engine.eval_daemon import daemon as daemon_mod

        daemon = object.__new__(daemon_mod.PersistentEvalDaemon)
        daemon.hardware = hw
        daemon.batch_size = 8
        daemon.force_dtype = None
        daemon.extra_cpu_offload_fraction = 0.0
        daemon.allow_unsafe_code_in_sandbox = False
        daemon._fd_baseline_warm = True
        daemon.shm_stage = SingleTaskShmStage()

        class _Codec:
            def stream_reference_weights(self, *_a: Any, **_k: Any) -> list[Any]:
                return []

        def _fake_eval_opens_fd(*_a: Any, **_k: Any) -> dict[str, list[PerItemOutcome]]:
            fd_counter["n"] += 1  # Simulate FD opened by concurrent background publish thread
            return {"hellaswag": [PerItemOutcome("hellaswag", 0, "h0", 1, 0.25, "default")]}

        with (
            patch.object(daemon_mod, "_hydrate_clean_model", return_value=object()),
            patch.object(daemon_mod, "count_open_fds", side_effect=lambda *_a, **_k: fd_counter["n"]),
            patch.object(daemon_mod.PersistentEvalDaemon, "_run_lm_eval_on_model", _fake_eval_opens_fd),
        ):
            # 1. With concurrent background CPU I/O active, transient process FD delta does NOT false-fail
            daemon.begin_background_io()
            try:
                collected, _aborted = daemon.evaluate_candidate(
                    _Codec(),  # type: ignore[arg-type]
                    tmp_path,
                    topo,
                    ["hellaswag"],
                    {},
                )
                assert len(collected["hellaswag"]) == 1
            finally:
                daemon.end_background_io()

            # 2. When NO background CPU I/O is active, an actual FD leak STILL raises GateIntegrityError
            with pytest.raises(GateIntegrityError, match="Open file descriptor leak"):
                daemon.evaluate_candidate(
                    _Codec(),  # type: ignore[arg-type]
                    tmp_path,
                    topo,
                    ["hellaswag"],
                    {},
                )


def test_job_store_concurrent_sync_and_async_writes_preserve_latest_and_no_part_collision(
    tmp_path: Path,
) -> None:
    from quantlab_client.services.job_store import JobStore, StoredJobRecord

    store = JobStore(tmp_path / "client_store")
    rec_running = StoredJobRecord(
        job_id="job-race-1",
        model_source="/m",
        model_fingerprint="fp",
        source_bytes=100,
        codecs=["gguf"],
        suite="core-v2",
        status="RUNNING",
    )
    # Queue many async writes, then perform a synchronous final write -> async writes must NOT overwrite final state
    for _ in range(25):
        store.save_job_async(rec_running)

    rec_complete = StoredJobRecord(
        job_id="job-race-1",
        model_source="/m",
        model_fingerprint="fp",
        source_bytes=100,
        codecs=["gguf"],
        suite="core-v2",
        status="COMPLETE",
    )
    store.save_job(rec_complete)
    assert store.flush(timeout_s=5.0) is True

    # Reload cleanly from disk using a fresh JobStore instance
    fresh_store = JobStore(tmp_path / "client_store")
    loaded = fresh_store.load_job("job-race-1")
    assert loaded is not None
    assert loaded.status == "COMPLETE"


def test_worker_launcher_shutdown_during_launch_and_stale_inspector_discarded(
    tmp_path: Path,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from quantlab_client.services.worker_launcher import AsyncModelInspector, WorkerLauncher

    app = QApplication.instance() or QApplication([])

    # 1. Shutdown called while Popen is still launching must terminate the spawned process (no leak!)
    launcher = WorkerLauncher()
    popen_entered = threading.Event()
    allow_popen_finish = threading.Event()
    terminated = threading.Event()

    class _FakeProc:
        stdin = io.StringIO()
        stdout = io.StringIO()
        stderr = io.StringIO()
        returncode = 0

        def poll(self) -> int | None:
            return None if not terminated.is_set() else 0

        def terminate(self) -> None:
            terminated.set()

        def kill(self) -> None:
            terminated.set()

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            terminated.set()
            return 0

    def _slow_popen(*_a: Any, **_k: Any) -> _FakeProc:
        popen_entered.set()
        allow_popen_finish.wait(timeout=5.0)
        return _FakeProc()

    with patch("quantlab_client.services.worker_launcher.subprocess.Popen", side_effect=_slow_popen):
        launcher.start(["fake-cmd"], export_dir=tmp_path)
        assert popen_entered.wait(timeout=2.0)

        # Call shutdown while Popen is blocked; release Popen shortly after
        t_rel = threading.Timer(0.1, allow_popen_finish.set)
        t_rel.start()
        try:
            launcher.shutdown(timeout_s=1.0)
        finally:
            t_rel.join(timeout=2.0)

        assert terminated.wait(timeout=2.0), "Worker process spawned during shutdown must be terminated"
        assert launcher.is_running is False

    # 2. AsyncModelInspector discards stale earlier inspection if a newer one was started
    inspector = AsyncModelInspector()
    seen: list[str] = []
    inspector.finished.connect(lambda outcome: seen.append(outcome.topology.model_id))

    first_started = threading.Event()
    release_first = threading.Event()

    def _mock_inspect_dir(p: Path) -> ModelTopology:
        if p.name == "slow_model":
            first_started.set()
            release_first.wait(timeout=5.0)
        return ModelTopology(**{**_dummy_topo(p).__dict__, "model_id": p.name})

    fake_host_rep = SimpleNamespace(hardware=_dummy_hw())
    with (
        patch("quantlab_client.services.worker_launcher.inspect_model_dir", side_effect=_mock_inspect_dir),
        patch("quantlab_client.services.worker_launcher.probe_host_hardware", return_value=fake_host_rep),
        patch("quantlab_client.services.worker_launcher.VerdictPlanner.plan", return_value=object()),
    ):
        inspector.inspect_async(tmp_path / "slow_model", tmp_path, ("gguf",))
        assert first_started.wait(timeout=2.0)
        inspector.inspect_async(tmp_path / "fast_model", tmp_path, ("gguf",))
        time.sleep(0.15)
        release_first.set()
        time.sleep(0.15)
        app.processEvents()

    assert seen == ["fast_model"]


def test_local_export_store_live_skip_and_same_artifact_id_concurrent_publish(
    tmp_path: Path,
) -> None:
    from quantlab_engine.scheduler import export_store as es_mod

    src_dir = tmp_path / "src_model"
    src_dir.mkdir()
    (src_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")

    export_root = tmp_path / "export"
    job_id = "job-same-art"
    store = LocalExportStore(export_root)
    topo = _dummy_topo(src_dir)
    hw = _dummy_hw()
    policy = GatePolicy(threshold_avg=0.95, floor_task=0.90, familywise_confidence=0.95)
    tasks = ("hellaswag", "arc_challenge")
    items = {
        t: [PerItemOutcome(t, i, f"{t}_{i}", 1, 0.25, "default") for i in range(25)]
        for t in tasks
    }

    both_ready = threading.Barrier(2, timeout=10.0)

    class _SameArtCodec:
        codec_id = "gguf"

        def persist_artifact(self, _cand: Any, staging_dir: Path, ctx: StageContext) -> list[Path]:
            out = staging_dir / "model.gguf"
            out.write_bytes(f"weights-{ctx.candidate_id}".encode())
            both_ready.wait()
            return [out]

    errors: list[BaseException] = []

    def _pub(idx: int) -> None:
        try:
            recipe = RecipeIR(
                codec_id="gguf",
                variant_id="Q4_K_M",
                global_defaults={},
                tensor_assignments={"*": TensorQuantOption("Q4_K_M", 4.5, 128, True)},
                transform=None,
                calibration=None,
                screens=(),
                task_order=None,
                rationale=f"same-art-{idx}",
            )
            ctx = StageContext(
                job_id=job_id,
                candidate_id=f"gguf-{idx}",
                work_dir=tmp_path / "work" / str(idx),
                source_dir=src_dir,
                hardware=hw,
                persistence=PersistenceProfile.SSD_ENDURANCE,
            )
            store.publish(
                job_id=job_id,
                artifact_id="gguf-Q4_K_M",
                topology=topo,
                codec=_SameArtCodec(),  # type: ignore[arg-type]
                candidate=src_dir,
                recipe=recipe,
                gate_policy=policy,
                alpha_used=0.04,
                baseline_items=items,
                candidate_items=items,
                suite_tasks=tasks,
                ctx=ctx,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=_pub, args=(1,))
    t2 = threading.Thread(target=_pub, args=(2,))
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)

    assert errors == [], f"Unexpected same-artifact_id publish errors: {errors}"
    assert verify_sealed_artifact_dir(export_root / job_id / "gguf-Q4_K_M", check_hashes=True) is not None
    with es_mod._ACTIVE_PUBLISH_LOCK:
        assert not es_mod._ACTIVE_PUBLISH_COUNTS


def test_job_store_concurrent_sync_and_async_writes_are_linearizable(tmp_path: Path) -> None:
    from quantlab_client.services.job_store import JobStore, StoredJobRecord

    store = JobStore(tmp_path / "client_store_lin")
    barrier = threading.Barrier(6)
    errors: list[BaseException] = []

    def _writer(tid: int) -> None:
        try:
            barrier.wait()
            for step in range(15):
                rec = StoredJobRecord(
                    job_id="job-lin-1",
                    model_source="/models/m",
                    model_fingerprint="fp-lin",
                    source_bytes=1024,
                    codecs=["gguf"],
                    suite="core-v2",
                    status=f"T{tid}-S{step}",
                )
                if (tid + step) % 2 == 0:
                    store.save_job(rec)
                else:
                    store.save_job_async(rec)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    assert errors == []
    assert store.flush(timeout_s=5.0) is True

    cached = store.load_job("job-lin-1")
    disk_rec = JobStore(tmp_path / "client_store_lin").load_job("job-lin-1")
    assert cached is not None and disk_rec is not None
    assert disk_rec.status == cached.status, (
        f"Disk diverged from in-memory cache: disk={disk_rec.status}, cache={cached.status}"
    )


def test_dag_runner_cancel_reclaims_deferred_async_publish_handle(tmp_path: Path) -> None:
    from quantlab_core.control_kernel import StageNode
    from quantlab_core.ir import JobSpec, ResourceVector, SupportVerdict

    injected: dict[str, Any] = {}
    if "torch" not in sys.modules:
        fake_prefix = types.ModuleType("quantlab_engine.eval_daemon.prefix_hflm")
        fake_prefix.PrefixHFLM = object  # type: ignore[attr-defined]
        fake_prefix.enforce_no_tf32 = lambda: None  # type: ignore[attr-defined]
        injected["quantlab_engine.eval_daemon.prefix_hflm"] = fake_prefix

    src_dir = tmp_path / "model"
    src_dir.mkdir()
    (src_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    topo = _dummy_topo(src_dir)
    hw = _dummy_hw()
    policy = GatePolicy(threshold_avg=0.95, floor_task=0.90, familywise_confidence=0.95)
    items = {"hellaswag": [PerItemOutcome("hellaswag", i, f"h_{i}", 1, 0.25, "default") for i in range(25)]}

    cleanup_called = threading.Event()
    track_entered = threading.Event()
    cancel_done = threading.Event()
    cancel_tok = CancelToken()

    class _DummyCodec:
        codec_id = "gguf"

        def check_support(self, *_a: Any, **_k: Any) -> SupportVerdict:
            return SupportVerdict(supported=True)

        def plan_resources(self, *_a: Any, **_k: Any) -> list[Any]:
            return []

    class _DummySolver:
        def time_budget_s(self, *_a: Any, **_k: Any) -> float:
            return 600.0

        def plan_tracks(self, *_a: Any, **_k: Any) -> list[Any]:
            return [SimpleNamespace(codec_id="gguf", alpha_schedule=(0.04,), max_candidates=1)]

        def on_job_finished(self, *_a: Any, **_k: Any) -> None:
            pass

    def _fake_execute_track(**_kw: Any) -> Any:
        track_entered.set()
        cancel_done.wait(timeout=5.0)
        # Small delay ensures the DAG loop has already broken into finally: on cancel_token.is_cancelled
        time.sleep(0.05)
        pub_node = StageNode(
            stage_id="publish:gguf",
            track_id="gguf",
            resources=ResourceVector(0, 0, 0, 0, 0),
            depends_on=("track:gguf",),
        )
        return pub_node, (lambda: None), cleanup_called.set

    def _cancel_trigger_stage() -> None:
        assert track_entered.wait(timeout=5.0)
        cancel_tok.cancel("mid_track_cancel")
        cancel_done.set()

    cancel_node = StageNode(
        stage_id="cpu:cancel_trigger",
        track_id="aux",
        resources=ResourceVector(0, 0, 0, 0, 0),
    )

    fake_assets = SimpleNamespace(
        behavior_fingerprint=topo.behavior_fingerprint,
        calib_sha256="abc",
        calib_id="default",
    )

    with patch.dict(sys.modules, injected):
        from quantlab_engine.scheduler.dag_runner import PipelineRunner

        runner = PipelineRunner(
            hardware=hw,
            export_root=tmp_path / "export",
            scratch_root=tmp_path / "scratch",
            solver=_DummySolver(),  # type: ignore[arg-type]
            codecs={"gguf": _DummyCodec()},  # type: ignore[arg-type]
            daemon=SimpleNamespace(),  # type: ignore[arg-type]
        )
        with (
            patch("quantlab_engine.codecs.base_helpers.resolve_model_source_dir", return_value=src_dir),
            patch("quantlab_engine.scheduler.dag_runner.inspect_model_dir", return_value=topo),
            patch("quantlab_engine.scheduler.dag_runner.UnifiedModelProfiler.profile", return_value=fake_assets),
            patch.object(runner, "_get_or_eval_baseline", return_value=items),
            patch.object(runner, "_execute_track", side_effect=_fake_execute_track),
        ):
            job = JobSpec(
                job_id="job-cancel-cleanup",
                model_source=str(src_dir),
                codecs=("gguf",),
                persistence=PersistenceProfile.SSD_ENDURANCE,
                suite="core-v2",
                test_mode=True,
                publish=True,
                extra={"tasks_override": ("hellaswag",)},
            )
            res = runner.run_job(
                job,
                policy,
                cancel_token=cancel_tok,
                extra_cpu_stages=[(cancel_node, _cancel_trigger_stage)],
            )

    assert res.status == "CANCELLED"
    assert cleanup_called.is_set(), "Deferred async publish handle leaked on cancellation!"


def _build_fp8_fake_env(tmp_path: Path) -> dict[str, Any]:
    import json
    import struct

    import numpy as np
    from quantlab_core.ir import TensorMetadata

    def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
        return (np.asarray(arr, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)

    def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
        return (np.asarray(arr, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

    class _FakeTensor:
        def __init__(self, arr: np.ndarray, dtype: str = "bfloat16") -> None:
            self.arr = np.ascontiguousarray(arr)
            self.dtype = dtype
            self.shape = self.arr.shape
            self.ndim = self.arr.ndim
            self.device = SimpleNamespace(type="cpu")

        def numel(self) -> int:
            return int(self.arr.size)

        def element_size(self) -> int:
            return int(self.arr.itemsize)

        def clone(self) -> _FakeTensor:
            return _FakeTensor(self.arr.copy(), dtype=self.dtype)

        def reshape(self, shape: tuple[int, ...]) -> _FakeTensor:
            return _FakeTensor(self.arr.reshape(shape), dtype=self.dtype)

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def contiguous(self) -> _FakeTensor:
            return _FakeTensor(np.ascontiguousarray(self.arr), dtype=self.dtype)

        def numpy(self) -> np.ndarray:
            return self.arr

        def is_floating_point(self) -> bool:
            return self.dtype in ("float32", "bfloat16", "float16", "float8_e4m3fn")

        def float(self) -> _FakeTensor:
            if self.dtype == "bfloat16":
                f32 = _bf16_u16_to_f32(self.arr)
            elif self.dtype == "float8_e4m3fn":
                f32 = self.arr.view(np.int8).astype(np.float32)
            else:
                f32 = self.arr.astype(np.float32)
            return _FakeTensor(f32, dtype="float32")

        def to(self, *args: object, **kwargs: object) -> _FakeTensor:
            dt = kwargs.get("dtype")
            for a in args:
                if isinstance(a, str) and a != "cpu":
                    dt = a
            target_dt = str(dt or self.dtype)
            if target_dt == self.dtype:
                return _FakeTensor(self.arr.copy(), dtype=self.dtype)
            f32 = self.float().arr
            if target_dt == "float32":
                return _FakeTensor(f32, dtype="float32")
            if target_dt == "bfloat16":
                return _FakeTensor(_f32_to_bf16_u16(f32), dtype="bfloat16")
            if target_dt == "float8_e4m3fn":
                q = np.clip(np.round(f32), -127, 127).astype(np.int8).view(np.uint8)
                return _FakeTensor(q, dtype="float8_e4m3fn")
            return _FakeTensor(f32.copy(), dtype=target_dt)

        def abs(self) -> _FakeTensor:
            return _FakeTensor(np.abs(self.float().arr), dtype="float32")

        def amax(self, dim: int = -1, keepdim: bool = True) -> _FakeTensor:
            return _FakeTensor(
                np.max(self.float().arr, axis=dim, keepdims=keepdim), dtype="float32"
            )

        def max(self) -> _FakeTensor:
            return _FakeTensor(
                np.array([np.max(self.float().arr)], dtype=np.float32), dtype="float32"
            )

        def clamp(self, min: float = 0.0, max: float | None = None) -> _FakeTensor:
            return _FakeTensor(np.clip(self.float().arr, min, max), dtype="float32")

        def unsqueeze(self, dim: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self.arr, axis=dim), dtype=self.dtype)

        def __truediv__(self, other: object) -> _FakeTensor:
            o = other.float().arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.float().arr / o, dtype="float32")

        def __mul__(self, other: object) -> _FakeTensor:
            o = other.float().arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.float().arr * o, dtype="float32")

    _ST_DTYPES = {
        "float32": ("F32", np.float32),
        "bfloat16": ("BF16", np.uint16),
        "float8_e4m3fn": ("F8_E4M3", np.uint8),
        "uint8": ("U8", np.uint8),
        "int8": ("I8", np.int8),
        "int32": ("I32", np.int32),
        "int64": ("I64", np.int64),
    }
    _REV_ST_DTYPES = {st: (dt, np_dt) for dt, (st, np_dt) in _ST_DTYPES.items()}

    def _frombuffer(buf: bytearray | bytes, dtype: str = "float32") -> _FakeTensor:
        _st, np_dt = _ST_DTYPES[str(dtype)]
        arr = np.frombuffer(buf, dtype=np_dt).copy()
        return _FakeTensor(arr, dtype=str(dtype))

    def _save_safetensors(tensors: dict[str, _FakeTensor], filename: str) -> None:
        header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
        chunks: list[bytes] = []
        offset = 0
        for name in sorted(tensors.keys()):
            t = tensors[name].contiguous()
            st_dt, _ = _ST_DTYPES[t.dtype]
            raw = t.arr.tobytes()
            header[name] = {
                "dtype": st_dt,
                "shape": list(t.shape),
                "data_offsets": [offset, offset + len(raw)],
            }
            chunks.append(raw)
            offset += len(raw)
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        with Path(filename).open("wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_bytes)))
            fh.write(hdr_bytes)
            fh.writelines(chunks)

    class _FakeSafeOpen:
        def __init__(self, path: str, framework: str = "pt", device: str = "cpu") -> None:
            del framework, device
            self._path = Path(path)
            self._raw = self._path.read_bytes()
            (hlen,) = struct.unpack("<Q", self._raw[:8])
            hdr = json.loads(self._raw[8 : 8 + hlen].decode("utf-8"))
            self._base = 8 + hlen
            self._meta = {k: v for k, v in hdr.items() if k != "__metadata__"}

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def keys(self) -> list[str]:
            return list(self._meta.keys())

        def get_tensor(self, key: str) -> _FakeTensor:
            info = self._meta[key]
            dt, np_dt = _REV_ST_DTYPES[info["dtype"]]
            off0, off1 = info["data_offsets"]
            arr = np.frombuffer(
                self._raw[self._base + off0 : self._base + off1], dtype=np_dt
            ).copy()
            return _FakeTensor(arr.reshape(tuple(info["shape"])), dtype=dt)

    fake_torch = types.ModuleType("torch")
    fake_torch.float8_e4m3fn = "float8_e4m3fn"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.uint8 = "uint8"  # type: ignore[attr-defined]
    fake_torch.int8 = "int8"  # type: ignore[attr-defined]
    fake_torch.int32 = "int32"  # type: ignore[attr-defined]
    fake_torch.int64 = "int64"  # type: ignore[attr-defined]
    fake_torch.device = lambda _d: SimpleNamespace(type="cpu")  # type: ignore[attr-defined]
    fake_torch.is_tensor = lambda x: isinstance(x, _FakeTensor)  # type: ignore[attr-defined]
    fake_torch.finfo = lambda _dt: SimpleNamespace(max=448.0)  # type: ignore[attr-defined]
    fake_torch.clamp = lambda t, lo, hi: t.clamp(lo, hi)  # type: ignore[attr-defined]
    fake_torch.frombuffer = _frombuffer  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)  # type: ignore[attr-defined]

    fake_st_torch = types.ModuleType("safetensors.torch")
    fake_st_torch.save_file = _save_safetensors  # type: ignore[attr-defined]

    fake_prefix = types.ModuleType("quantlab_engine.eval_daemon.prefix_hflm")
    fake_prefix.PrefixHFLM = object  # type: ignore[attr-defined]
    fake_prefix.enforce_no_tf32 = lambda: None  # type: ignore[attr-defined]

    model_dir = tmp_path / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")

    t_down = "model.layers.0.mlp.down_proj.weight"
    t_q = "model.layers.0.self_attn.q_proj.weight"
    _save_safetensors(
        {
            t_down: _FakeTensor(_f32_to_bf16_u16(np.ones((4, 4), dtype=np.float32)), dtype="bfloat16"),
            t_q: _FakeTensor(_f32_to_bf16_u16(np.full((4, 4), 2.0, dtype=np.float32)), dtype="bfloat16"),
        },
        str(model_dir / "model.safetensors"),
    )

    topo = ModelTopology(
        model_id="test/fp8-ignore",
        source_path=str(model_dir),
        arch=ArchitectureSpec(
            model_type="qwen2",
            arch_family="qwen2",
            gguf_arch="qwen2",
            norm_kind="rmsnorm",
            num_hidden_layers=1,
            hidden_size=4,
            intermediate_size=4,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=4,
            vocab_size=8,
            tie_word_embeddings=False,
        ),
        tensors=(
            TensorMetadata(t_down, "BF16", (4, 4), 32, "model.safetensors"),
            TensorMetadata(t_q, "BF16", (4, 4), 32, "model.safetensors"),
        ),
        shard_files=("model.safetensors",),
        dtypes=("BF16",),
        param_count=32,
        checkpoint_bytes=64,
        max_layer_bytes=64,
        non_layer_bytes=0,
        behavior_fingerprint="fp-ignore",
    )
    return {
        "model_dir": model_dir,
        "topo": topo,
        "fake_torch": fake_torch,
        "fake_st_torch": fake_st_torch,
        "fake_prefix": fake_prefix,
        "safe_open": _FakeSafeOpen,
    }


@pytest.mark.parametrize("handle_mode", ["digest_verified_recipe", "shm_buffer"])
def test_fp8_codec_custom_ignore_end_to_end(tmp_path: Path, handle_mode: str) -> None:
    import json

    from quantlab_core.inspect.safetensors_header import (
        list_safetensors_shards,
        read_single_safetensors_header,
    )
    from quantlab_core.ports import DigestVerifiedRecipeHandle, SharedModelAssets, ShmBufferHandle
    from quantlab_engine.codecs.fp8.codec import FP8Codec

    env = _build_fp8_fake_env(tmp_path)
    topo: ModelTopology = env["topo"]
    model_dir: Path = env["model_dir"]
    recipe = RecipeIR(
        codec_id="fp8",
        variant_id="FP8_CUSTOM_IGNORE",
        global_defaults={"option": "FP8_DYNAMIC", "ignore": ["model.layers.0.mlp.down_proj"]},
        tensor_assignments={"*": TensorQuantOption("FP8_DYNAMIC", 8.0, None, True)},
        transform=None,
        calibration=None,
        screens=(),
        task_order=None,
        rationale="ignore-symmetry-test",
    )
    assets = SharedModelAssets(
        model_fingerprint="fp-ignore",
        calib_sha256="0" * 64,
        kld_key="kld-0",
    )
    ctx = StageContext(
        job_id=f"job-fp8-{handle_mode}",
        candidate_id="cand-1",
        work_dir=tmp_path / "work",
        source_dir=model_dir,
        hardware=_dummy_hw(),
        persistence=PersistenceProfile.SSD_ENDURANCE,
        metadata={
            "topology": topo,
            "force_digest_handle": handle_mode == "digest_verified_recipe",
            "skip_model_free_ptq": True,
        },
    )

    class _DummyMod:
        def __init__(self) -> None:
            self.hooks: list[Any] = []

        def register_forward_pre_hook(self, fn: Any) -> Any:
            self.hooks.append(fn)
            return SimpleNamespace(remove=lambda: None)

    down_mod = _DummyMod()
    q_mod = _DummyMod()
    fake_model = SimpleNamespace(
        named_modules=lambda: [
            ("model.layers.0.mlp.down_proj", down_mod),
            ("model.layers.0.self_attn.q_proj", q_mod),
        ]
    )

    sys_mods: dict[str, Any] = {
        "torch": env["fake_torch"],
        "safetensors.torch": env["fake_st_torch"],
    }
    if "quantlab_engine.eval_daemon.prefix_hflm" not in sys.modules:
        sys_mods["quantlab_engine.eval_daemon.prefix_hflm"] = env["fake_prefix"]

    dest_dir = tmp_path / "persisted" / handle_mode
    orig_fsync = os.fsync

    def _safe_fsync(fd: int) -> None:
        try:
            orig_fsync(fd)
        except OSError:
            if not sys.platform.startswith("win"):
                raise

    with (
        patch.dict(sys.modules, sys_mods),
        patch("quantlab_engine.codecs.fp8.codec.shm_root_dir", return_value=tmp_path / "shm"),
        patch("quantlab_engine.codecs.fp8.quantizer.safe_open", side_effect=env["safe_open"]),
        patch("quantlab_engine.codecs.base_helpers.os.fsync", side_effect=_safe_fsync),
    ):
        from quantlab_engine.eval_daemon.daemon import attach_fp8_activation_fake_quant_hooks

        codec = FP8Codec()
        cand = codec.quantize(recipe, assets, PersistenceProfile.SSD_ENDURANCE, ctx)
        if handle_mode == "digest_verified_recipe":
            assert isinstance(cand, DigestVerifiedRecipeHandle)
            assert "model.layers.0.mlp.down_proj.weight_scale" not in cand.per_tensor_compressed_sha256
            assert "model.layers.0.self_attn.q_proj.weight_scale" in cand.per_tensor_compressed_sha256
        else:
            assert isinstance(cand, ShmBufferHandle)

        screens = codec.run_cheap_screens(cand, assets, ctx)
        assert screens and screens[0].passed is True

        streamed_fq: dict[str, str] = {}
        for batch in codec.stream_reference_weights(cand, topo):
            streamed_fq.update(batch.activation_fake_quant)
        assert "model.layers.0.mlp.down_proj" not in streamed_fq
        assert streamed_fq.get("model.layers.0.self_attn.q_proj") == "fp8_e4m3fn_dynamic_token"

        attach_fp8_activation_fake_quant_hooks(fake_model, set(streamed_fq.keys()))
        assert len(down_mod.hooks) == 0
        assert len(q_mod.hooks) == 1

        written = codec.persist_artifact(cand, dest_dir, ctx)
        assert written

    headers: dict[str, dict[str, object]] = {}
    for shard in list_safetensors_shards(dest_dir):
        headers.update(read_single_safetensors_header(shard))
    assert headers["model.layers.0.mlp.down_proj.weight"]["dtype"] == "BF16"
    assert "model.layers.0.mlp.down_proj.weight_scale" not in headers
    assert headers["model.layers.0.self_attn.q_proj.weight"]["dtype"] == "F8_E4M3"
    assert "model.layers.0.self_attn.q_proj.weight_scale" in headers

    qcfg = json.loads((dest_dir / "config.json").read_text(encoding="utf-8"))["quantization_config"]
    assert "model.layers.0.mlp.down_proj" in qcfg["ignore"]


@pytest.mark.parametrize(
    ("ignore_val", "expected_in_cfg", "forbidden_in_cfg"),
    [
        ("model.layers.0.mlp.down_proj", "model.layers.0.mlp.down_proj", "m"),
        (["", "model.layers.0.mlp.down_proj"], "model.layers.0.mlp.down_proj", ""),
    ],
)
def test_fp8_codec_ignore_normalization_edge_cases(
    tmp_path: Path,
    ignore_val: Any,
    expected_in_cfg: str,
    forbidden_in_cfg: str,
) -> None:
    import json

    from quantlab_core.inspect.safetensors_header import (
        list_safetensors_shards,
        read_single_safetensors_header,
    )
    from quantlab_core.ports import SharedModelAssets, ShmBufferHandle
    from quantlab_engine.codecs.fp8.codec import FP8Codec

    env = _build_fp8_fake_env(tmp_path)
    topo: ModelTopology = env["topo"]
    model_dir: Path = env["model_dir"]
    recipe = RecipeIR(
        codec_id="fp8",
        variant_id="FP8_IGNORE_EDGE",
        global_defaults={"option": "FP8_DYNAMIC", "ignore": ignore_val},
        tensor_assignments={"*": TensorQuantOption("FP8_DYNAMIC", 8.0, None, True)},
        transform=None,
        calibration=None,
        screens=(),
        task_order=None,
        rationale="ignore-normalization-edge-test",
    )
    assets = SharedModelAssets(
        model_fingerprint="fp-ignore",
        calib_sha256="0" * 64,
        kld_key="kld-0",
    )
    ctx = StageContext(
        job_id="job-fp8-edge",
        candidate_id="cand-edge",
        work_dir=tmp_path / "work",
        source_dir=model_dir,
        hardware=_dummy_hw(),
        persistence=PersistenceProfile.SSD_ENDURANCE,
        metadata={"topology": topo, "skip_model_free_ptq": True},
    )
    dest_dir = tmp_path / "persisted_edge"
    orig_fsync = os.fsync

    def _safe_fsync(fd: int) -> None:
        try:
            orig_fsync(fd)
        except OSError:
            if not sys.platform.startswith("win"):
                raise

    with (
        patch.dict(
            sys.modules,
            {"torch": env["fake_torch"], "safetensors.torch": env["fake_st_torch"]},
        ),
        patch("quantlab_engine.codecs.fp8.codec.shm_root_dir", return_value=tmp_path / "shm"),
        patch("quantlab_engine.codecs.fp8.quantizer.safe_open", side_effect=env["safe_open"]),
        patch("quantlab_engine.codecs.base_helpers.os.fsync", side_effect=_safe_fsync),
    ):
        codec = FP8Codec()
        cand = codec.quantize(recipe, assets, PersistenceProfile.SSD_ENDURANCE, ctx)
        assert isinstance(cand, ShmBufferHandle)
        codec.persist_artifact(cand, dest_dir, ctx)

    headers: dict[str, dict[str, object]] = {}
    for shard in list_safetensors_shards(dest_dir):
        headers.update(read_single_safetensors_header(shard))
    assert headers["model.layers.0.mlp.down_proj.weight"]["dtype"] == "BF16"
    assert "model.layers.0.mlp.down_proj.weight_scale" not in headers
    assert headers["model.layers.0.self_attn.q_proj.weight"]["dtype"] == "F8_E4M3"
    assert "model.layers.0.self_attn.q_proj.weight_scale" in headers

    qcfg_ignore = json.loads((dest_dir / "config.json").read_text(encoding="utf-8"))[
        "quantization_config"
    ]["ignore"]
    assert expected_in_cfg in qcfg_ignore
    assert forbidden_in_cfg not in qcfg_ignore

