"""Wave 2 spec-gap verification tests for L-Q3 (Hybrid Cloud-Brain) & L-Q5 (Scheduler/Export Hardening)."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
import time
import types
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication
from quantlab_client.services.docker_env import build_docker_serve_cmd
from quantlab_client.services.host_probe import HostProbeReport
from quantlab_client.services.job_store import JobStore
from quantlab_client.services.server_client import ServerClient
from quantlab_client.services.worker_launcher import ModelInspectionOutcome
from quantlab_client.ui.main_window import MainWindow
from quantlab_core.ir import (
    ALLOWED_QUANT_OPTIONS,
    ArchitectureSpec,
    GatePolicy,
    HardwareProfile,
    JobSpec,
    ModelTopology,
    PerItemOutcome,
    PersistenceProfile,
    RecipeIR,
    ScreenMeasurement,
    SupportVerdict,
    TensorMetadata,
)
from quantlab_core.ports import (
    QuantCodec,
    SharedModelAssets,
    ShmBufferHandle,
    StageContext,
    StrategyContext,
    TrackPlan,
)
from quantlab_core.protocol import StartJobRequest, decode_worker_event, encode_message
from quantlab_core.requirements import VerdictPlanner
from quantlab_engine.calib.default_sets import tokenize_texts_with_llama_cpp
from quantlab_engine.codecs.gguf.kld_screen import run_llama_bench, run_llama_perplexity
from quantlab_engine.codecs.gguf.streamer_client import stream_quantize_gguf
from quantlab_engine.eval_daemon.runtime_vllm import verify_artifact_with_vllm
from quantlab_engine.scheduler.cancel import CancelToken, JobCancelledError
from quantlab_engine.scheduler.export_store import LocalExportStore
from quantlab_engine.scheduler.serve_job import StdioJobServer
from quantlab_engine.scheduler.stage_proc import (
    E_GPU_OOM,
    E_HOST_OOM,
    StageExecutionError,
    SubprocessOutcome,
    run_isolated_subprocess,
)
from quantlab_engine.solvers import CloudBrainSolverProxy, WeightedLadderSolver


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _dummy_topology(src_dir: Path) -> ModelTopology:
    return ModelTopology(
        model_id="test/tiny-wave2",
        source_path=str(src_dir),
        arch=ArchitectureSpec(
            model_type="llama",
            arch_family="llama",
            gguf_arch="llama",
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
        tensors=(
            TensorMetadata("model.layers.0.self_attn.q_proj.weight", "BF16", (64, 64), 8192, "s.safetensors"),
            TensorMetadata("model.layers.1.self_attn.q_proj.weight", "BF16", (64, 64), 8192, "s.safetensors"),
        ),
        dtypes=("BF16",),
        param_count=100_000,
        checkpoint_bytes=200_000,
        max_layer_bytes=65_536,
        non_layer_bytes=65_536,
        behavior_fingerprint="fp-wave2-tiny",
    )


def _dummy_hw() -> HardwareProfile:
    gib = 1024**3
    return HardwareProfile(
        gpu_name="TestGPU",
        gpu_uuid="GPU-wave2-test",
        compute_capability=(8, 9),
        vram_total_bytes=16 * gib,
        vram_free_bytes=14 * gib,
        ram_total_bytes=32 * gib,
        ram_available_bytes=24 * gib,
        shm_bytes=8 * gib,
        scratch_free_bytes=100 * gib,
        export_free_bytes=100 * gib,
        logical_cores=8,
        is_wsl2=False,
    )


def _baseline_items(n: int = 80) -> dict[str, list[PerItemOutcome]]:
    return {
        task: [
            PerItemOutcome(
                task_id=task,
                doc_id=i,
                prompt_sha256_64=f"{task}-hash-{i:04d}",
                correct=1 if i % 5 != 0 else 0,
                chance=0.25,
            )
            for i in range(n)
        ]
        for task in ("arc_challenge", "hellaswag")
    }


class _DummyCodec(QuantCodec):
    codec_id = "gguf"
    runtime_family = "llama.cpp"

    def check_support(self, topo: ModelTopology, profile: HardwareProfile) -> SupportVerdict:
        del topo, profile
        return SupportVerdict(supported=True)

    def plan_resources(self, topo: ModelTopology, recipe: RecipeIR, profile: HardwareProfile, persistence: PersistenceProfile) -> list[Any]:
        del topo, recipe, profile, persistence
        return []

    def coupled_module_groups(self, topo: ModelTopology) -> list[tuple[str, ...]]:
        return [(t.name,) for t in topo.tensors]

    def score_tensor_distortion(self, tensor_name: str, weight: Any, diag_hessian: Any, options: list[Any]) -> list[Any]:
        del tensor_name, weight, diag_hessian, options
        return []

    def quantize(self, recipe: RecipeIR, assets: SharedModelAssets, persistence: PersistenceProfile, ctx: StageContext) -> Any:
        del assets, persistence
        shm_dir = ctx.work_dir / "shm_stub"
        shm_dir.mkdir(parents=True, exist_ok=True)
        model_file = shm_dir / "model.gguf"
        data = f"gguf-{recipe.variant_id}".encode()
        model_file.write_bytes(data)
        return ShmBufferHandle(
            codec_id=self.codec_id,
            variant_id=recipe.variant_id,
            shm_dir=shm_dir,
            file_sha256={"model.gguf": hashlib.sha256(data).hexdigest()},
            total_bytes=len(data),
            recipe=recipe,
        )

    def stream_reference_weights(self, candidate: Any, topo: ModelTopology) -> Iterator[Any]:
        del candidate, topo
        return iter(())

    def run_cheap_screens(self, candidate: Any, assets: SharedModelAssets, ctx: StageContext) -> list[ScreenMeasurement]:
        del candidate, assets, ctx
        return [ScreenMeasurement(kind="kld", value=0.01, threshold=0.2, passed=True, details="ok")]

    def persist_artifact(self, candidate: Any, staging_dir: Path, ctx: StageContext) -> list[Path]:
        del ctx
        dst = staging_dir / "model.gguf"
        src = candidate.shm_dir / "model.gguf"
        dst.write_bytes(src.read_bytes())
        return [dst]

    def verify_runtime(self, artifact_dir: Path, profile: HardwareProfile, ctx: StageContext) -> Any:
        del artifact_dir, profile, ctx
        return None


# ---------------------------------------------------------------------------
# L-Q3: Hybrid Cloud-Brain Mode Wiring in Desktop Client & StdioJobServer
# ---------------------------------------------------------------------------


def test_l_q3_docker_cmd_env_passthrough_never_puts_secret_in_argv(tmp_path: Path) -> None:
    src = tmp_path / "model"
    exp = tmp_path / "export"
    src.mkdir()
    exp.mkdir()
    cmd = build_docker_serve_cmd(
        source_dir=src,
        export_dir=exp,
        ram_limit_bytes=16 * 1024**3,
        env_passthrough=("QUANTLAB_API_URL", "QUANTLAB_API_KEY", "BAD=SECRET"),
    )
    assert "-e" in cmd
    idx_url = cmd.index("QUANTLAB_API_URL")
    assert cmd[idx_url - 1] == "-e"
    idx_key = cmd.index("QUANTLAB_API_KEY")
    assert cmd[idx_key - 1] == "-e"
    assert not any("BAD=SECRET" in tok for tok in cmd)


def test_l_q3_main_window_local_run_wires_cloud_brain_redacted_and_clean_on_offline(
    tmp_path: Path,
) -> None:
    _qapp()
    src = tmp_path / "model"
    exp = tmp_path / "export"
    src.mkdir()
    exp.mkdir()
    secret_key = "ql_live_super_secret_wave2_key_12345"
    api_url = "https://api.quantlab.test"

    store_dir = tmp_path / "store"
    store = JobStore(store_dir)
    injected = ServerClient(api_url, secret_key)
    win = MainWindow(
        job_store=store,
        server_client=injected,
        worker_cmd_builder=lambda s, e, r: ["python", "-c", "pass"],
    )
    try:
        topo = _dummy_topology(src)
        hw = _dummy_hw()
        host_rep = HostProbeReport(
            hardware=hw,
            wsl_vm_working_set_bytes=0,
            recommended_wsl_memory_bytes=24 * 1024**3,
            effective_host_ram_bytes=24 * 1024**3,
            memory_hygiene_warning=None,
            storage_supported=True,
            storage_warning=None,
        )
        verdict = VerdictPlanner().plan(topo, hw, ("gguf",), persistence=PersistenceProfile.SSD_ENDURANCE)
        win._active_outcome = ModelInspectionOutcome(
            model_dir=src,
            topology=topo,
            host_report=host_rep,
            verdict=verdict,
        )
        win.model_page.export_path_edit.setText(str(exp))
        win.model_page.set_execution_mode("local")

        started_envs: list[dict[str, str] | None] = []
        sent_reqs: list[StartJobRequest] = []

        def _fake_start(cmd: Any, **kwargs: Any) -> None:
            del cmd
            started_envs.append(kwargs.get("env"))

        win.launcher.start = _fake_start  # type: ignore[method-assign]
        win.launcher.send_hello = lambda _v="0.1.0": None  # type: ignore[method-assign]
        win.launcher.send_start_job = lambda req: sent_reqs.append(req)  # type: ignore[method-assign]

        # 1. Active API key + local mode -> passes Cloud-Brain creds in worker env and StartJobRequest.extra
        win._api_key_state = "active"
        win._start_optimization_job()
        store.flush(timeout_s=2.0)

        assert len(started_envs) == 1
        assert started_envs[0] == {
            "QUANTLAB_API_URL": api_url,
            "QUANTLAB_API_KEY": secret_key,
        }
        assert len(sent_reqs) == 1
        assert sent_reqs[0].extra["cloud_brain_api_url"] == api_url
        assert sent_reqs[0].extra["cloud_brain_api_key"] == secret_key

        # Secret must NEVER be written to JobStore on disk
        persisted_files = [p for p in store_dir.rglob("*") if p.is_file()]
        assert persisted_files, "Expected JobStore to persist job record on disk"
        for pf in persisted_files:
            assert secret_key not in pf.read_text(encoding="utf-8")

        # 2. Revoked / offline state -> omits key and sets cloud_brain_enabled=False
        win._api_key_state = "revoked"
        win._start_optimization_job()
        assert len(sent_reqs) == 2
        assert "cloud_brain_api_key" not in sent_reqs[1].extra
        assert sent_reqs[1].extra.get("cloud_brain_enabled") is False
    finally:
        win.close()


def test_l_q3_serve_job_instantiates_cloud_brain_strips_key_and_resets_when_disabled(
    tmp_path: Path,
) -> None:
    secret_key = "ql_live_stdio_secret_98765"
    captured_solvers: list[Any] = []
    captured_extras: list[dict[str, Any]] = []

    class _FakeRunner:
        def __init__(self) -> None:
            self.solver: Any = WeightedLadderSolver()
            self.hardware = _dummy_hw()
            self.daemon = object()
            self.baseline_cache = None
            self.codecs: dict[str, Any] = {}

        def run_job(self, job: JobSpec, policy: GatePolicy, **kwargs: Any) -> Any:
            del policy, kwargs
            captured_solvers.append(self.solver)
            captured_extras.append(dict(job.extra))
            if job.job_id == "job-err":
                raise RuntimeError(f"upstream failed with bearer {secret_key}")

            class _Res:
                def __init__(self) -> None:
                    self.status = "COMPLETE"
                    self.sealed_artifacts: list[Any] = []
                    self.track_errors: dict[str, str] = {}

            return _Res()

    req1 = StartJobRequest(
        job_id="job-cb",
        model_source="/source",
        codecs=["gguf"],
        extra={
            "cloud_brain_api_url": "https://api.quantlab.test",
            "cloud_brain_api_key": secret_key,
            "benign_flag": True,
        },
    )
    req2 = StartJobRequest(
        job_id="job-err",
        model_source="/source",
        codecs=["gguf"],
        extra={
            "cloud_brain_api_url": "https://api.quantlab.test",
            "cloud_brain_api_key": secret_key,
        },
    )
    req3 = StartJobRequest(
        job_id="job-local",
        model_source="/source",
        codecs=["gguf"],
        extra={"cloud_brain_enabled": False},
    )

    stdin = io.StringIO(
        encode_message(req1) + encode_message(req2) + encode_message(req3)
    )
    stdout = io.StringIO()
    srv = StdioJobServer(
        stdin=stdin,
        stdout=stdout,
        export_root=tmp_path / "export",
        scratch_root=tmp_path / "scratch",
        runner_factory=_FakeRunner,  # type: ignore[arg-type]
    )
    assert srv.serve() == 0

    assert isinstance(captured_solvers[0], CloudBrainSolverProxy)
    assert isinstance(captured_solvers[1], CloudBrainSolverProxy)
    assert isinstance(captured_solvers[2], WeightedLadderSolver)
    # Credentials stripped from JobSpec.extra before reaching runner/reports
    assert captured_extras[0] == {"benign_flag": True}
    assert "cloud_brain_api_key" not in captured_extras[1]
    assert "cloud_brain_api_url" not in captured_extras[1]
    # Redacted from all emitted JSONL events even when exception echoed secret
    raw_out = stdout.getvalue()
    assert secret_key not in raw_out
    events = [decode_worker_event(line) for line in raw_out.splitlines() if line.strip()]
    assert any("[REDACTED]" in getattr(ev, "message", "") for ev in events)


def test_l_q3_cloud_brain_proxy_fallback_401_429_offline_and_frozen_alpha_and_4bit(
    tmp_path: Path,
) -> None:
    topo = _dummy_topology(tmp_path)
    hw = _dummy_hw()
    codec = _DummyCodec()
    assets = SharedModelAssets(
        model_fingerprint=topo.behavior_fingerprint,
        calib_sha256="cal-1",
        kld_key="kld-1",
        layer_sensitivity={0: 1.0, 1: 1.5},
    )
    ctx = StrategyContext(
        job=JobSpec(job_id="j1", model_source=str(tmp_path), codecs=("gguf",)),
        topology=topo,
        profile=hw,
        gate=GatePolicy(threshold_avg=0.95, floor_task=0.90, familywise_confidence=0.95),
    )

    class _StubResp:
        def __init__(self, status_code: int, body: dict[str, Any]) -> None:
            self.status_code = status_code
            self._body = body

        def json(self) -> dict[str, Any]:
            return self._body

    # 1. 401, 429, and offline transport exception all fall back cleanly to WeightedLadderSolver
    for mode in ("401", "429", "offline"):
        seen_payloads: list[dict[str, Any]] = []

        class _Client:
            def __init__(self, _mode: str = mode, _seen: list[dict[str, Any]] = seen_payloads) -> None:
                self._mode = _mode
                self._seen = _seen

            def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> Any:
                del url, headers
                self._seen.append(json)
                if self._mode == "offline":
                    raise ConnectionError("network unreachable")
                return _StubResp(int(self._mode), {"error": "fallback_trigger"})

        proxy = CloudBrainSolverProxy(
            api_base_url="https://api.quantlab.test",
            api_key="ql_live_test",
            http_client=_Client(),
        )
        tracks = proxy.plan_tracks(ctx, {"gguf": codec})
        recipe = proxy.synthesize_next_candidate(ctx, tracks[0], codec, assets, [])
        assert recipe is not None
        assert any(mode in r or "transport" in r for r in proxy.fallback_reasons)
        # Invariant 2: zero gated task/topic score fields in blind payload
        raw_payload = json.dumps(seen_payloads[0])
        assert "lb_avg" not in raw_payload
        assert "ratio_avg" not in raw_payload
        assert "task_results" not in raw_payload

    # 2. Tampered alpha_schedule in remote response is rejected
    class _TamperedAlphaClient:
        def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> Any:
            del url, json, headers
            return _StubResp(
                200,
                {
                    "alpha_schedule": [0.25, 0.25],
                    "recipe": {
                        "codec_id": "gguf",
                        "variant_id": "Q4_K_M",
                        "global_defaults": {"ftype": "Q4_K_M", "avg_bpw": 4.5},
                        "tensor_assignments": {
                            "model.layers.0.self_attn.q_proj.weight": {
                                "option_id": "Q4_K_M",
                                "bits_per_weight": 4.5,
                                "group_size": 256,
                                "symmetric": False,
                                "vllm_group_family": None,
                            }
                        },
                    },
                },
            )

    proxy_alpha = CloudBrainSolverProxy(
        api_base_url="https://api.quantlab.test",
        api_key="ql_live_test",
        http_client=_TamperedAlphaClient(),
    )
    tracks = proxy_alpha.plan_tracks(ctx, {"gguf": codec})
    with pytest.raises(ValueError, match="frozen alpha_schedule"):
        proxy_alpha.synthesize_next_candidate(ctx, tracks[0], codec, assets, [])

    # 3. Sub-4-bit remote recipe rejected (Invariant 1)
    class _Sub4Client:
        def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> Any:
            del url, json, headers
            return _StubResp(
                200,
                {
                    "recipe": {
                        "codec_id": "gguf",
                        "variant_id": "Q3_K_M",
                        "global_defaults": {"ftype": "Q3_K_M", "avg_bpw": 3.4},
                        "tensor_assignments": {
                            "model.layers.0.self_attn.q_proj.weight": {
                                "option_id": "Q3_K_M",
                                "bits_per_weight": 3.4,
                                "group_size": 256,
                                "symmetric": False,
                                "vllm_group_family": None,
                            }
                        },
                    }
                },
            )

    proxy_sub4 = CloudBrainSolverProxy(
        api_base_url="https://api.quantlab.test",
        api_key="ql_live_test",
        http_client=_Sub4Client(),
    )
    with pytest.raises(ValueError, match=r"4\.0|floor|sub-4"):
        proxy_sub4.synthesize_next_candidate(ctx, tracks[0], codec, assets, [])


# ---------------------------------------------------------------------------
# L-Q5: Per-Candidate E_GPU_OOM Retry, Isolated Subprocesses & Export Manifest
# ---------------------------------------------------------------------------


def test_l_q5_gpu_oom_retry_scoped_to_single_candidate_zero_duplicates(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    topo = _dummy_topology(src)
    hw = _dummy_hw()
    b_items = _baseline_items(80)
    codec = _DummyCodec()

    quantize_calls: list[tuple[str, bool]] = []

    class _TrackingCodec(_DummyCodec):
        def quantize(
            self,
            recipe: RecipeIR,
            assets: SharedModelAssets,
            persistence: PersistenceProfile,
            ctx: StageContext,
        ) -> Any:
            quantize_calls.append((recipe.variant_id, bool(ctx.metadata.get("force_digest_handle"))))
            return super().quantize(recipe, assets, persistence, ctx)

    class _TwoStepSolver:
        name = "two_step"
        version = "1.0"

        def plan_tracks(self, ctx: StrategyContext, codecs: dict[str, QuantCodec]) -> list[TrackPlan]:
            del ctx, codecs
            return [TrackPlan(codec_id="gguf", max_candidates=2, k_gate=2, alpha_schedule=(0.038, 0.012))]

        def time_budget_s(self, ctx: StrategyContext) -> float:
            del ctx
            return 600.0

        def synthesize_next_candidate(
            self,
            ctx: StrategyContext,
            track: TrackPlan,
            codec: QuantCodec,
            assets: SharedModelAssets,
            history: list[Any],
        ) -> RecipeIR | None:
            del ctx, track, codec, assets
            if len(history) == 0:
                return RecipeIR(
                    codec_id="gguf",
                    variant_id="Q4_K_M",
                    global_defaults={"ftype": "Q4_K_M", "avg_bpw": 4.5},
                    tensor_assignments={"model.layers.0.self_attn.q_proj.weight": ALLOWED_QUANT_OPTIONS["Q4_K_M"]},
                    transform=None,
                    calibration=None,
                    screens=(),
                    task_order=None,
                    rationale="step1",
                )
            if len(history) == 1:
                return RecipeIR(
                    codec_id="gguf",
                    variant_id="Q6_K",
                    global_defaults={"ftype": "Q6_K", "avg_bpw": 6.5},
                    tensor_assignments={"model.layers.0.self_attn.q_proj.weight": ALLOWED_QUANT_OPTIONS["Q6_K"]},
                    transform=None,
                    calibration=None,
                    screens=(),
                    task_order=None,
                    rationale="step2",
                )
            return None

        def on_job_finished(self, ctx: StrategyContext, results: list[Any]) -> None:
            del ctx, results

    class _OomOnCand2Daemon:
        def __init__(self) -> None:
            self.extra_cpu_offload_fraction = 0.0
            self.cand2_attempts = 0
            self.cand2_offloads: list[float] = []
            self.cand1_evals = 0

        def evaluate_baseline(self, *args: Any, **kwargs: Any) -> dict[str, list[PerItemOutcome]]:
            del args, kwargs
            return b_items

        def evaluate_candidate(
            self,
            codec_arg: Any,
            handle: Any,
            topo_arg: Any,
            suite_tasks: Sequence[str],
            baseline_items: dict[str, list[PerItemOutcome]],
            **kwargs: Any,
        ) -> tuple[dict[str, list[PerItemOutcome]], str | None]:
            del codec_arg, topo_arg, suite_tasks, baseline_items, kwargs
            if handle.variant_id == "Q4_K_M":
                self.cand1_evals += 1
                # Candidate #1 fails gate cleanly (low accuracy)
                bad = {
                    task: [
                        PerItemOutcome(it.task_id, it.doc_id, it.prompt_sha256_64, 0, it.chance)
                        for it in items
                    ]
                    for task, items in b_items.items()
                }
                return bad, None
            self.cand2_attempts += 1
            self.cand2_offloads.append(self.extra_cpu_offload_fraction)
            if self.cand2_attempts == 1:
                raise StageExecutionError(E_GPU_OOM, "CUDA out of memory during cand #2")
            return b_items, None

    daemon = _OomOnCand2Daemon()
    injected: dict[str, Any] = {}
    if "torch" not in sys.modules:
        fake_prefix = types.ModuleType("quantlab_engine.eval_daemon.prefix_hflm")
        fake_prefix.PrefixHFLM = object  # type: ignore[attr-defined]
        fake_prefix.enforce_no_tf32 = lambda: None  # type: ignore[attr-defined]
        injected["quantlab_engine.eval_daemon.prefix_hflm"] = fake_prefix

    with patch.dict(sys.modules, injected):
        from quantlab_engine.scheduler.dag_runner import PipelineRunner

        runner = PipelineRunner(
            export_root=tmp_path / "export",
            scratch_root=tmp_path / "scratch",
            hardware=hw,
            codecs={"gguf": _TrackingCodec()},
            solver=_TwoStepSolver(),  # type: ignore[arg-type]
            daemon=daemon,  # type: ignore[arg-type]
        )

        events: list[Any] = []
        job = JobSpec(
            job_id="job-oom-scope",
            model_source=str(src),
            codecs=("gguf",),
            suite="core-v2",
            publish=True,
            extra={"tasks_override": ("arc_challenge", "hellaswag")},
        )
        policy = GatePolicy(threshold_avg=0.95, floor_task=0.90, familywise_confidence=0.95)
        fake_assets = SharedModelAssets(topo.behavior_fingerprint, "c", "k")
        with (
            patch("quantlab_engine.codecs.base_helpers.resolve_model_source_dir", return_value=src),
            patch("quantlab_engine.scheduler.dag_runner.inspect_model_dir", return_value=topo),
            patch("quantlab_engine.scheduler.dag_runner.UnifiedModelProfiler.profile", return_value=fake_assets),
            patch.object(runner, "_get_or_eval_baseline", return_value=b_items),
        ):
            res = runner.run_job(
                job,
                policy,
                resamples=100,
                enable_runtime_check=False,
                event_callback=events.append,
                run_probe=False,
            )

    assert res.status == "COMPLETE"
    # Candidate #1 was evaluated ONCE (never restarted from step 0!)
    assert daemon.cand1_evals == 1
    # Candidate #2 was retried ONCE with +0.20 offload & force_digest_handle=True
    assert daemon.cand2_attempts == 2
    assert daemon.cand2_offloads == [0.0, pytest.approx(0.20)]
    assert quantize_calls == [("Q4_K_M", False), ("Q6_K", False), ("Q6_K", True)]
    # Exactly 2 CandidateResult rows (1 for Q4_K_M, 1 for Q6_K) — zero duplicates
    assert [r.variant_id for r in res.results] == ["Q4_K_M", "Q6_K"]
    cand_events = [ev for ev in events if getattr(ev, "type", "") == "candidate_result"]
    assert [ev.variant_id for ev in cand_events] == ["Q4_K_M", "Q6_K"]
    assert daemon.extra_cpu_offload_fraction == 0.0
    _ = codec


def test_l_q5_isolated_subprocess_cancel_kills_child_and_tools_routed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Real subprocess cancellation via CancelToken
    tok = CancelToken()
    t = threading.Timer(0.15, lambda: tok.cancel("user_stop"))
    t.start()
    t0 = time.monotonic()
    try:
        with pytest.raises(JobCancelledError):
            run_isolated_subprocess(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                cancel_token=tok,
                timeout_s=10.0,
            )
    finally:
        t.cancel()
    assert (time.monotonic() - t0) < 5.0

    # 2. Verify all 4 external tool wrappers call run_isolated_subprocess and forward cancel_token
    calls: list[tuple[list[str], Any]] = []

    def _fake_iso(cmd: Sequence[str], **kwargs: Any) -> SubprocessOutcome:
        calls.append((list(cmd), kwargs.get("cancel_token")))
        exe = str(cmd[0])
        if "llama-tokenize" in exe:
            return SubprocessOutcome(0, "[1, 2, 3]", "", 0.01)
        if "llama-bench" in exe:
            return SubprocessOutcome(
                0,
                json.dumps([{"n_prompt": 128, "n_gen": 0, "avg_ts": 500.0}, {"n_prompt": 0, "n_gen": 32, "avg_ts": 80.0}]),
                "",
                0.01,
            )
        if "llama-perplexity" in exe:
            return SubprocessOutcome(0, "Final estimate: PPL = 8.5000 +/- 0.1", "", 0.01)
        if "quantlab-gguf-streamer" in exe:
            raise StageExecutionError(E_HOST_OOM, "killed by cgroup OOM", returncode=137)
        # vLLM sidecar
        return SubprocessOutcome(
            0,
            '__QUANTLAB_VLLM_JSON__:{"finite": true, "ppl": 9.1, "nll": 2.2, "n_tokens": 16, "n_out": 1, "prompt_token_ids": [[1, 2, 3]]}',
            "",
            0.01,
        )

    monkeypatch.setattr(
        "quantlab_engine.scheduler.stage_proc.run_isolated_subprocess",
        _fake_iso,
    )

    ct = CancelToken()
    fake_bin = tmp_path / "llama-tokenize"
    fake_bin.write_text("stub", encoding="utf-8")
    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"gguf-bytes")

    # (a) llama-tokenize
    toks = tokenize_texts_with_llama_cpp(["hello world"], fake_gguf, llama_tokenize_bin=fake_bin, cancel_token=ct)
    assert toks == [[1, 2, 3]]

    # (b) llama-bench + llama-perplexity
    topo = _dummy_topology(tmp_path)
    hw = _dummy_hw()
    monkeypatch.setattr(
        "quantlab_engine.codecs.gguf.kld_screen._resolve_llama_binary",
        lambda name: tmp_path / name,
    )
    bench = run_llama_bench(fake_gguf, hw, topo, cancel_token=ct)
    assert bench["passed"] is True and bench["tg_tps"] == 80.0
    ppl_res = run_llama_perplexity(fake_gguf, "probe text", hw, topo, run_bench=True, cancel_token=ct)
    assert ppl_res.passed is True

    # (c) vLLM sidecar
    fake_py = tmp_path / "vllm_py"
    fake_py.write_text("stub", encoding="utf-8")
    vllm_res = verify_artifact_with_vllm(
        tmp_path,
        calib_prompts=["hello"],
        vllm_python=str(fake_py),
        cancel_token=ct,
    )
    assert vllm_res is not None and vllm_res.passed is True

    # (d) quantlab-gguf-streamer propagates StageExecutionError(E_HOST_OOM)
    fake_streamer = tmp_path / "quantlab-gguf-streamer"
    fake_streamer.write_text("stub", encoding="utf-8")
    monkeypatch.setattr("shutil.which", lambda name: str(fake_streamer) if name == "quantlab-gguf-streamer" else None)
    monkeypatch.setattr(
        "quantlab_engine.codecs.gguf.streamer_client.build_header_and_manifest",
        lambda *a, **kw: None,
    )
    with pytest.raises(StageExecutionError) as exc_info:
        stream_quantize_gguf(tmp_path, tmp_path / "out.gguf", "Q4_K_M", cancel_token=ct)
    assert exc_info.value.error_code == E_HOST_OOM

    assert len(calls) == 6
    assert all(tok_arg is ct for _cmd, tok_arg in calls)


def test_l_q5_export_manifest_hashes_model_card_license_notice_and_surfaces_warning(
    tmp_path: Path,
) -> None:
    b_items = _baseline_items(80)
    codec = _DummyCodec()
    hw = _dummy_hw()
    policy = GatePolicy(threshold_avg=0.95, floor_task=0.90, familywise_confidence=0.95)
    recipe = RecipeIR(
        codec_id="gguf",
        variant_id="Q4_K_M",
        global_defaults={"ftype": "Q4_K_M", "avg_bpw": 4.5},
        tensor_assignments={"model.layers.0.self_attn.q_proj.weight": ALLOWED_QUANT_OPTIONS["Q4_K_M"]},
        transform=None,
        calibration=None,
        screens=(),
        task_order=None,
        rationale="export-test",
    )

    # Case 1: Non-allowlisted custom license + NOTICE
    src_custom = tmp_path / "src_custom"
    src_custom.mkdir()
    (src_custom / "LICENSE").write_text("Proprietary Internal Research License v1\n", encoding="utf-8")
    (src_custom / "NOTICE").write_text("Copyright Example Corp\n", encoding="utf-8")

    topo_custom = _dummy_topology(src_custom)
    ctx_custom = StageContext(
        job_id="job-lic-1",
        candidate_id="cand-1",
        work_dir=tmp_path / "work1",
        source_dir=src_custom,
        hardware=hw,
        persistence=PersistenceProfile.SSD_ENDURANCE,
        metadata={"topology": topo_custom},
    )
    handle1 = codec.quantize(recipe, SharedModelAssets(topo_custom.behavior_fingerprint, "", ""), PersistenceProfile.SSD_ENDURANCE, ctx_custom)
    store = LocalExportStore(tmp_path / "export")
    sealed1, report1 = store.publish(
        job_id="job-lic-1",
        artifact_id="gguf-Q4_K_M",
        topology=topo_custom,
        codec=codec,
        candidate=handle1,
        recipe=recipe,
        gate_policy=policy,
        alpha_used=0.038,
        baseline_items=b_items,
        candidate_items=b_items,
        suite_tasks=("arc_challenge", "hellaswag"),
        ctx=ctx_custom,
    )

    art_dir1 = Path(sealed1.artifact_dir)
    verified1 = json.loads((art_dir1 / "ARTIFACT_VERIFIED.json").read_text(encoding="utf-8"))
    report_disk1 = json.loads((art_dir1 / "report.json").read_text(encoding="utf-8"))
    report_md1 = (art_dir1 / "report.md").read_text(encoding="utf-8")

    # MODEL_CARD.md, LICENSE, and NOTICE are all hashed in ARTIFACT_VERIFIED.json with exact SHA-256
    for fname in ("MODEL_CARD.md", "LICENSE", "NOTICE", "model.gguf", "items/candidate.jsonl.gz"):
        assert fname in verified1["file_sha256"]
        actual_sha = hashlib.sha256((art_dir1 / fname).read_bytes()).hexdigest()
        assert verified1["file_sha256"][fname] == actual_sha
        assert sealed1.file_sha256[fname] == actual_sha
    assert "LICENSE" in report_disk1["file_sha256"]
    assert "NOTICE" in report_disk1["file_sha256"]

    # Non-allowlisted license surfaced as structured warning in report.json and report.md
    assert any(w.get("code") == "license_not_allowlisted" for w in report1.warnings)
    assert any(w.get("code") == "license_not_allowlisted" for w in report_disk1["warnings"])
    assert report_disk1["recipe_summary"]["license"]["allowlisted"] is False
    assert "license_not_allowlisted" in report_md1

    # Case 2: Allowlisted Apache-2.0 license produces zero license_not_allowlisted warnings
    src_apache = tmp_path / "src_apache"
    src_apache.mkdir()
    (src_apache / "LICENSE").write_text("Apache License, Version 2.0\n", encoding="utf-8")
    topo_apache = _dummy_topology(src_apache)
    ctx_apache = StageContext(
        job_id="job-lic-2",
        candidate_id="cand-2",
        work_dir=tmp_path / "work2",
        source_dir=src_apache,
        hardware=hw,
        persistence=PersistenceProfile.SSD_ENDURANCE,
        metadata={"topology": topo_apache},
    )
    handle2 = codec.quantize(recipe, SharedModelAssets(topo_apache.behavior_fingerprint, "", ""), PersistenceProfile.SSD_ENDURANCE, ctx_apache)
    sealed2, report2 = store.publish(
        job_id="job-lic-2",
        artifact_id="gguf-Q4_K_M",
        topology=topo_apache,
        codec=codec,
        candidate=handle2,
        recipe=recipe,
        gate_policy=policy,
        alpha_used=0.038,
        baseline_items=b_items,
        candidate_items=b_items,
        suite_tasks=("arc_challenge", "hellaswag"),
        ctx=ctx_apache,
    )
    assert not any(w.get("code") == "license_not_allowlisted" for w in report2.warnings)
    assert report2.recipe_summary["license"]["allowlisted"] is True
    assert "LICENSE" in sealed2.file_sha256
    assert "MODEL_CARD.md" in sealed2.file_sha256


# ---------------------------------------------------------------------------
# Audit Regression Tests (L-Q3 & L-Q5 Concurrency / Security Hardening)
# ---------------------------------------------------------------------------


def test_l_q3_audit_hello_version_nested_scrub_event_redaction_and_q3kl_reject(
    tmp_path: Path,
) -> None:
    from quantlab_core.protocol import HelloRequest, StageFinishedEvent

    secret_key = "ql_live_nested_audit_secret_777"
    captured_solvers: list[Any] = []
    captured_extras: list[dict[str, Any]] = []

    class _FakeRunner:
        def __init__(self) -> None:
            self.solver: Any = WeightedLadderSolver()
            self.hardware = _dummy_hw()
            self.daemon = object()
            self.baseline_cache = None
            self.codecs: dict[str, Any] = {}

        def run_job(self, job: JobSpec, policy: GatePolicy, **kwargs: Any) -> Any:
            del policy
            captured_solvers.append(self.solver)
            captured_extras.append(dict(job.extra))
            cb = kwargs.get("event_callback")
            if callable(cb):
                cb(
                    StageFinishedEvent(
                        job_id=job.job_id,
                        stage_id="track:gguf",
                        track_id="gguf",
                        status="failed",
                        elapsed_seconds=0.1,
                        error_code="E_TOOL_FAILED",
                        error_detail=f"failed auth Bearer {secret_key}",
                    )
                )

            class _Res:
                def __init__(self) -> None:
                    self.status = "COMPLETE"
                    self.sealed_artifacts: list[Any] = []
                    self.track_errors: dict[str, str] = {}

            return _Res()

    hello = HelloRequest(client_version="0.2.5")
    req = StartJobRequest(
        job_id="job-nested",
        model_source="/source",
        codecs=["gguf"],
        extra={
            "cloud_brain_api_url": "https://api.quantlab.test",
            "cloud_brain_api_key": secret_key,
            "calib_metadata": {"API_KEY": secret_key, "keep": "ok"},
        },
    )
    bad_proto = json.dumps({"type": "start_job", "extra": {"cloud_brain_api_key": secret_key}}) + "\n"
    stdin = io.StringIO(encode_message(hello) + bad_proto + encode_message(req))
    stdout = io.StringIO()
    srv = StdioJobServer(
        stdin=stdin,
        stdout=stdout,
        export_root=tmp_path / "export",
        scratch_root=tmp_path / "scratch",
        runner_factory=_FakeRunner,  # type: ignore[arg-type]
    )
    assert srv.serve() == 0

    assert isinstance(captured_solvers[0], CloudBrainSolverProxy)
    assert captured_solvers[0].client_version == "0.2.5"
    assert captured_extras[0] == {"calib_metadata": {"keep": "ok"}}
    raw_out = stdout.getvalue()
    assert secret_key not in raw_out

    # Q3_K_L option_id rejected even if remote claims bits_per_weight >= 4.0
    topo = _dummy_topology(tmp_path)
    hw = _dummy_hw()
    codec = _DummyCodec()
    assets = SharedModelAssets(topo.behavior_fingerprint, "c", "k", layer_sensitivity={0: 1.0})
    ctx = StrategyContext(
        job=JobSpec(job_id="j-q3kl", model_source=str(tmp_path), codecs=("gguf",)),
        topology=topo,
        profile=hw,
        gate=GatePolicy(threshold_avg=0.95, floor_task=0.90, familywise_confidence=0.95),
    )

    class _Q3KLResp:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {
                "recipe": {
                    "codec_id": "gguf",
                    "variant_id": "Q3_K_L",
                    "global_defaults": {"ftype": "Q3_K_L", "avg_bpw": 4.27},
                    "tensor_assignments": {
                        "model.layers.0.self_attn.q_proj.weight": {
                            "option_id": "Q3_K_L",
                            "bits_per_weight": 4.27,
                            "group_size": 256,
                            "symmetric": False,
                            "vllm_group_family": None,
                        }
                    },
                }
            }

    class _Q3KLClient:
        def post(self, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            return _Q3KLResp()

    proxy = CloudBrainSolverProxy(
        api_base_url="https://api.quantlab.test",
        api_key="ql_live_test",
        http_client=_Q3KLClient(),
    )
    tracks = proxy.plan_tracks(ctx, {"gguf": codec})
    with pytest.raises(ValueError, match=r"4\.0|floor|Q3_K"):
        proxy.synthesize_next_candidate(ctx, tracks[0], codec, assets, [])


def test_l_q5_audit_stage_proc_utf8_stdout_gpu_oom_and_license_symlink_blocked(
    tmp_path: Path,
) -> None:
    # 1. UTF-8 delta output succeeds without UnicodeDecodeError
    res_utf8 = run_isolated_subprocess(
        [sys.executable, "-c", "import sys; sys.stdout.buffer.write('ok ΔNLL=0.01\\n'.encode('utf-8'))"],
        timeout_s=5.0,
    )
    assert "ΔNLL=0.01" in res_utf8.stdout

    # 2. CUDA C++ OOM printed to stdout is classified as E_GPU_OOM
    with pytest.raises(StageExecutionError) as exc_info:
        run_isolated_subprocess(
            [sys.executable, "-c", "import sys; print('CUDA error: out of memory'); sys.exit(1)"],
            timeout_s=5.0,
        )
    assert exc_info.value.error_code == E_GPU_OOM

    # 3. License detection & propagation skip symlinks (when OS allows symlink creation)
    from quantlab_core.licenses import detect_model_license, propagate_license_and_notices

    secret_outside = tmp_path / "outside_secret.txt"
    secret_outside.write_text("SECRET_ENV_VALUE=12345\n", encoding="utf-8")
    src = tmp_path / "model_sym"
    dst = tmp_path / "out_sym"
    src.mkdir()
    link_path = src / "LICENSE"
    try:
        link_path.symlink_to(secret_outside)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")
    info = detect_model_license(src)
    assert info.license_files == ()
    written = propagate_license_and_notices(src, dst)
    assert written == []
    assert not (dst / "LICENSE").exists()

