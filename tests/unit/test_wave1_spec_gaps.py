"""Wave 1 spec-gap regression tests for L-Q1, L-Q2, and L-Q4 (architecture_v2.md)."""

from __future__ import annotations

import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from quantlab_core.gate_kernel import (
    CANONICAL_MMLU_TASKS,
    TOPIC_TASK_PREFIXES,
    required_tasks_for_topics,
)
from quantlab_core.ir import (
    ArchitectureSpec,
    ArtifactExamTarget,
    ExamItemRecord,
    ExamSpec,
    GateIntegrityError,
    HardwareProfile,
    ModelTopology,
    PerItemOutcome,
    SourceExamTarget,
    TensorMetadata,
)
from quantlab_core.requirements import compute_host_reserve_bytes
from quantlab_engine.cache import BaselineCache
from quantlab_engine.eval_daemon.shm_dataset import SingleTaskShmStage
from quantlab_engine.scheduler.export_store import write_distilled_items_gz
from quantlab_engine.suites import load_suite

GIB = 1024**3


@contextmanager
def _stub_prefix_hflm():
    """Allow importing daemon/exam_runner/dag_runner cleanly on CPU-only dev hosts without torch."""
    if "torch" in sys.modules:
        yield
        return
    try:
        import torch  # noqa: F401

        yield
        return
    except ImportError:
        fake_prefix = types.ModuleType("quantlab_engine.eval_daemon.prefix_hflm")
        fake_prefix.PrefixHFLM = object  # type: ignore[attr-defined]
        fake_prefix.enforce_no_tf32 = lambda: None  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"quantlab_engine.eval_daemon.prefix_hflm": fake_prefix}):
            yield


def _import_daemon_mod() -> Any:
    with _stub_prefix_hflm():
        from quantlab_engine.eval_daemon import daemon as daemon_mod

        return daemon_mod


def _dummy_hw(*, is_wsl2: bool = False, ram_gib: int = 32) -> HardwareProfile:
    ram_total = ram_gib * GIB
    reserve = compute_host_reserve_bytes(ram_total, is_wsl2=is_wsl2)
    usable = ram_total - reserve
    return HardwareProfile(
        gpu_name="NVIDIA GeForce RTX 5070 Ti",
        gpu_uuid="GPU-wave1-test",
        compute_capability=(12, 0),
        vram_total_bytes=16 * GIB,
        vram_free_bytes=15 * GIB,
        ram_total_bytes=ram_total,
        ram_available_bytes=usable,
        shm_bytes=usable // 2,
        scratch_free_bytes=200 * GIB,
        export_free_bytes=200 * GIB,
        logical_cores=16,
        is_wsl2=is_wsl2,
        driver_version="570.00",
        numerics_key="GPU-wave1-test:sm_120:570.00",
    )


def _dummy_topo(source_path: str = "/tmp/model") -> ModelTopology:
    return ModelTopology(
        model_id="test/model",
        source_path=source_path,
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
            tie_word_embeddings=True,
        ),
        tensors=(TensorMetadata("model.layers.0.self_attn.q_proj.weight", (64, 64), "BF16", 8192, "s.safetensors"),),
        dtypes=("BF16",),
        param_count=100_000,
        checkpoint_bytes=200_000,
        max_layer_bytes=65_536,
        non_layer_bytes=65_536,
        behavior_fingerprint="fp-wave1-test",
    )


# ---------------------------------------------------------------------------
# L-Q1: Topic Exam Slice Names, coding_cs Parity, CLI --batch-size & MMLU Cache
# ---------------------------------------------------------------------------


def test_lq1_all_topic_task_names_are_canonical_lm_eval_names() -> None:
    assert len(CANONICAL_MMLU_TASKS) == 57
    assert len(set(CANONICAL_MMLU_TASKS)) == 57

    known_standalone = {
        "gsm8k",
        "mbpp",
        "humaneval",
        "arc_challenge",
        "hellaswag",
        "winogrande",
    }
    valid_registry = set(CANONICAL_MMLU_TASKS) | known_standalone

    invalid_legacy = {
        "mmlu_macroeconomics",
        "mmlu_microeconomics",
        "mmlu_world_history",
        "mmlu_us_history",
    }

    for topic, tasks in TOPIC_TASK_PREFIXES.items():
        assert len(tasks) > 0, f"Topic {topic} has no tasks"
        for task in tasks:
            assert task not in invalid_legacy, f"Invalid legacy task name {task} in {topic}"
            assert task in valid_registry, f"Non-canonical task name {task} in {topic}"

    assert "mmlu_high_school_macroeconomics" in TOPIC_TASK_PREFIXES["business_finance_law"]
    assert "mmlu_high_school_microeconomics" in TOPIC_TASK_PREFIXES["business_finance_law"]
    assert "mmlu_high_school_world_history" in TOPIC_TASK_PREFIXES["history_humanities"]
    assert "mmlu_high_school_us_history" in TOPIC_TASK_PREFIXES["history_humanities"]


def test_lq1_coding_cs_suite_parity_and_zero_unharvested_overlap(tmp_path: Path) -> None:
    suite = load_suite("core-v2", user_topics=("coding_cs",))
    assert "mbpp" in suite.tasks
    assert "humaneval" in suite.tasks
    assert "mmlu" in suite.tasks

    # Simulate candidate.jsonl.gz produced by running suite for business_finance_law + history_humanities + coding_cs
    art_dir = tmp_path / "art_gguf"
    items_path = art_dir / "items" / "candidate.jsonl.gz"

    mmlu_items: list[PerItemOutcome] = []
    for subj in CANONICAL_MMLU_TASKS:
        for i in range(10):
            mmlu_items.append(
                PerItemOutcome("mmlu", i, f"{subj}_{i:04d}", 1 if i % 4 != 0 else 0, 0.25, subj)
            )
    distilled: dict[str, list[PerItemOutcome]] = {
        "mmlu": mmlu_items,
        "mbpp": [PerItemOutcome("mbpp", i, f"mbpp_{i:04d}", 1, 0.0, "default") for i in range(20)],
        "humaneval": [PerItemOutcome("humaneval", i, f"he_{i:04d}", 1, 0.0, "default") for i in range(20)],
    }
    write_distilled_items_gz(items_path, distilled)

    class _FailIfCalledDaemon:
        hardware = _dummy_hw()

        def score_items_for_exam(self, *args: Any, **kwargs: Any) -> dict[str, list[ExamItemRecord]]:
            raise AssertionError(f"Expected 0 unharvested tasks, but daemon was called with {args} {kwargs}")

    with _stub_prefix_hflm():
        from quantlab_engine.eval_daemon.exam_runner import ExamRunner

        runner = ExamRunner(_FailIfCalledDaemon())  # type: ignore[arg-type]
    topo = _dummy_topo()
    target = ArtifactExamTarget(
        job_id="j1",
        artifact_id="art1",
        codec_id="gguf",
        variant_id="Q4_K_M",
        total_bytes=1234,
        artifact_dir=str(art_dir),
    )
    spec = ExamSpec(
        selected_topics=("business_finance_law", "history_humanities", "coding_cs"),
        suite_mode="full",
    )
    card = runner.run_exam(target=target, spec=spec, model_source=str(tmp_path), topo=topo)
    assert len(card.topics) == 3
    for tc in card.topics:
        assert tc.n_items > 0
    for req_t in required_tasks_for_topics(spec.selected_topics):
        assert req_t in card.cache_keys_populated
        assert card.cache_keys_populated[req_t].startswith("reused:")


def test_lq1_cli_exam_accepts_batch_size_and_help(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from quantlab_engine import cli as cli_mod

    with pytest.raises(SystemExit) as exc_help:
        cli_mod.main(["exam", "--help"])
    assert exc_help.value.code == 0
    out = capsys.readouterr().out
    assert "--batch-size" in out

    # Dry-run CLI execution with --batch-size wired into PersistentEvalDaemon (no AttributeError!)
    seen_batch_sizes: list[int | None] = []

    class _FakeDaemon:
        def __init__(self, hw: HardwareProfile, *, batch_size: int = 16) -> None:
            self.hardware = hw
            seen_batch_sizes.append(batch_size)

    class _FakeExamRunner:
        def __init__(self, daemon: Any) -> None:
            self.daemon = daemon

        def run_exam(self, **kwargs: Any) -> Any:
            return SimpleNamespace(exam_id="exam-cli-ok", topics=(), overall_score_10=7.5)

    with (
        _stub_prefix_hflm(),
        patch("quantlab_core.inspect.inspect_model_dir", return_value=_dummy_topo(str(tmp_path))),
        patch("quantlab_engine.scheduler.detect_hardware_profile", return_value=_dummy_hw()),
        patch("quantlab_engine.eval_daemon.PersistentEvalDaemon", _FakeDaemon),
        patch("quantlab_engine.eval_daemon.ExamRunner", _FakeExamRunner),
        patch("quantlab_engine.cli.asdict", lambda obj: obj.__dict__),
    ):
        rc = cli_mod.main(
            [
                "exam",
                "--model",
                str(tmp_path),
                "--topics",
                "history_humanities",
                "--mode",
                "dev",
                "--batch-size",
                "8",
            ]
        )
    assert rc == 0
    assert seen_batch_sizes == [8]


def test_lq1_mmlu_baseline_cache_reconciliation_bidirectional(tmp_path: Path) -> None:
    hw = _dummy_hw()
    topo = _dummy_topo(str(tmp_path))
    cache = BaselineCache()

    # Direction A: Full Baseline Pre-Exam populates 7 history_humanities MMLU subjects
    exam_eval_calls: list[list[str]] = []

    class _MockDaemon:
        hardware = hw
        extra_cpu_offload_fraction = 0.0

        def score_items_for_exam(
            self, _src: str, _topo: ModelTopology, tasks: list[str], **_kw: Any
        ) -> dict[str, list[ExamItemRecord]]:
            exam_eval_calls.append(list(tasks))
            return {
                t: [ExamItemRecord(t, i, f"{t}_{i}", 1, 0.25, t) for i in range(4)]
                for t in tasks
            }

        def evaluate_baseline(
            self, _src: str, _topo: ModelTopology, tasks: list[str], **_kw: Any
        ) -> dict[str, list[PerItemOutcome]]:
            exam_eval_calls.append(list(tasks))
            return {
                t: [PerItemOutcome(t, i, f"{t}_{i}", 1, 0.25, t) for i in range(4)]
                for t in tasks
            }

    with _stub_prefix_hflm():
        from quantlab_engine.eval_daemon.exam_runner import ExamRunner
        from quantlab_engine.scheduler.dag_runner import PipelineRunner

        mock_daemon = _MockDaemon()
    er = ExamRunner(mock_daemon, baseline_cache=cache)  # type: ignore[arg-type]
    pre_spec = ExamSpec(selected_topics=("history_humanities",), suite_mode="full")
    er.run_exam(
        target=SourceExamTarget(model_fingerprint=topo.behavior_fingerprint, total_bytes=topo.checkpoint_bytes),
        spec=pre_spec,
        model_source=str(tmp_path),
        topo=topo,
    )
    pre_cached_subjects = set(TOPIC_TASK_PREFIXES["history_humanities"])
    assert len(exam_eval_calls) == 1
    assert set(exam_eval_calls[0]) == pre_cached_subjects

    # Now PipelineRunner._get_or_eval_baseline(["mmlu"]) must reuse those 7 cached subjects and only eval the other 50!
    runner = PipelineRunner(
        hardware=hw,
        export_root=tmp_path / "exp",
        scratch_root=tmp_path / "scr",
        baseline_cache=cache,
        daemon=mock_daemon,  # type: ignore[arg-type]
    )
    baseline = runner._get_or_eval_baseline(str(tmp_path), topo, ["mmlu"], limit=None)
    assert len(exam_eval_calls) == 2
    assert set(exam_eval_calls[1]) == set(CANONICAL_MMLU_TASKS) - pre_cached_subjects
    assert pre_cached_subjects.isdisjoint(set(exam_eval_calls[1]))
    assert len(baseline["mmlu"]) == 57 * 4
    assert all(it.task_id == "mmlu" for it in baseline["mmlu"])

    # Direction B: Another Full Baseline Pre-Exam for business_finance_law hits BaselineCache with 0 new evals!
    er.run_exam(
        target=SourceExamTarget(model_fingerprint=topo.behavior_fingerprint, total_bytes=topo.checkpoint_bytes),
        spec=ExamSpec(selected_topics=("business_finance_law",), suite_mode="full"),
        model_source=str(tmp_path),
        topo=topo,
    )
    assert len(exam_eval_calls) == 2  # Zero extra evaluations!


# ---------------------------------------------------------------------------
# L-Q2: Native Linux Host_Reserve & Non-WSL2 Environment Handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ram_gib", "expected_reserve_gib"),
    [
        (32, 3.0),
        (64, 64 * 0.08),
    ],
)
def test_lq2_native_linux_host_reserve_and_container_limit(
    monkeypatch: pytest.MonkeyPatch,
    ram_gib: int,
    expected_reserve_gib: float,
) -> None:
    from quantlab_client.services import host_probe as hp_mod

    ram_total = ram_gib * GIB
    fake_vm = SimpleNamespace(total=ram_total, available=ram_total - GIB)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(hp_mod.psutil, "virtual_memory", lambda: fake_vm)
    monkeypatch.setattr(hp_mod.psutil, "cpu_count", lambda logical=True: 16)

    rep = hp_mod.probe_host_hardware()
    expected_reserve = compute_host_reserve_bytes(ram_total, is_wsl2=False)
    assert expected_reserve == int(expected_reserve_gib * GIB)
    assert rep.hardware.is_wsl2 is False
    assert rep.wsl_vm_working_set_bytes == 0
    assert rep.recommended_wsl_memory_bytes == ram_total - expected_reserve
    if ram_gib == 32:
        assert rep.recommended_wsl_memory_bytes == 29 * GIB
    else:
        assert round(rep.recommended_wsl_memory_bytes / GIB) == 59
    assert rep.memory_hygiene_warning is None


def test_lq2_environment_panel_zero_wsl_warnings_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from quantlab_client.services.docker_env import WslConfigCheck
    from quantlab_client.services.host_probe import HostProbeReport
    from quantlab_client.ui.environment_section import EnvironmentPanel

    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(sys, "platform", "linux")

    hw = _dummy_hw(is_wsl2=False, ram_gib=32)
    rep = HostProbeReport(
        hardware=hw,
        wsl_vm_working_set_bytes=0,
        recommended_wsl_memory_bytes=29 * GIB,
        effective_host_ram_bytes=29 * GIB,
        memory_hygiene_warning=None,
        storage_supported=True,
        storage_warning=None,
    )
    # Even if a non-compliant WslConfigCheck object is passed, native Linux must show ZERO WSL warnings
    bad_wsl = WslConfigCheck(
        path=Path("/tmp/.wslconfig"),
        exists=False,
        compliant=False,
        recommended_text="",
        current_text="",
        missing_settings=("memory",),
    )
    panel = EnvironmentPanel()
    panel._apply_probe_result(rep, bad_wsl, True, "27.0", True)

    assert panel.apply_wsl_btn.isVisible() is False
    assert panel.wsl_status_badge.text() == "Native Linux"
    assert "wsl" not in panel.banner.title_lbl.text().lower()
    assert "wsl" not in panel.banner.desc_lbl.text().lower()
    assert panel.banner.badge_lbl.text() == "READY"
    assert "29 GB" in panel.tile_mem.val_lbl.text()
    assert "3.0 GB" in panel.tile_swap.val_lbl.text()
    panel.deleteLater()


def test_lq2_main_window_passes_host_reserve_memory_limit_on_linux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from quantlab_client.services.host_probe import HostProbeReport
    from quantlab_client.services.job_store import JobStore
    from quantlab_client.ui.main_window import MainWindow

    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(sys, "platform", "linux")

    seen_limits: list[int] = []

    class _FakeLauncher:
        is_running = False

        def paths_match(self, *_a: Any, **_k: Any) -> bool:
            return False

        def start(self, *_a: Any, **_k: Any) -> None:
            pass

        def send_hello(self, *_a: Any, **_k: Any) -> None:
            pass

    def _cmd_builder(src: Path, exp: Path, ram_limit: int) -> list[str]:
        seen_limits.append(ram_limit)
        return ["echo", str(src), str(exp), str(ram_limit)]

    mw = MainWindow(job_store=JobStore(tmp_path / "jobs.json"), worker_cmd_builder=_cmd_builder)
    mw.launcher = _FakeLauncher()  # type: ignore[assignment]
    hw_64 = _dummy_hw(is_wsl2=False, ram_gib=64)
    # Even if recommended_wsl_memory_bytes were erroneously equal to ram_total, _ensure_worker_running clamps it!
    mw._active_outcome = SimpleNamespace(
        host_report=HostProbeReport(
            hardware=hw_64,
            wsl_vm_working_set_bytes=0,
            recommended_wsl_memory_bytes=64 * GIB,
            effective_host_ram_bytes=58 * GIB,
            memory_hygiene_warning=None,
            storage_supported=True,
            storage_warning=None,
        )
    )
    mw._ensure_worker_running(tmp_path / "src", tmp_path / "exp")
    expected_64_limit = 64 * GIB - compute_host_reserve_bytes(64 * GIB, is_wsl2=False)
    assert seen_limits == [expected_64_limit]
    mw.deleteLater()


# ---------------------------------------------------------------------------
# L-Q4: FP8 W8A8 Input-Activation Fake-Quant & Eval Daemon Hygiene Audits
# ---------------------------------------------------------------------------


def test_lq4_fp8_w8a8_activation_fake_quant_hooks_and_clean_teardown() -> None:
    daemon_mod = _import_daemon_mod()
    # 1. High-dynamic-range per-token input produces non-zero FP8 E4M3FN delta vs FP32/BF16
    x_hdr = np.array([[1000.0, 0.37, -12.13, 4.71]], dtype=np.float32)
    x_fq = daemon_mod.fake_quant_activations_fp8_dynamic(x_hdr)
    assert x_fq.shape == x_hdr.shape
    assert float(np.max(np.abs(x_fq - x_hdr))) > 1e-3

    # 2. Fake module tree mimicking quantized Linear + ignored modules (lm_head, embed_tokens, norm, router, visual)
    class _Handle:
        def __init__(self, store: dict[int, Any], hid: int) -> None:
            self._store = store
            self._hid = hid

        def remove(self) -> None:
            self._store.pop(self._hid, None)

    class _FakeLinear:
        def __init__(self, weight: np.ndarray) -> None:
            self.weight = weight
            self._forward_hooks: dict[int, Any] = {}
            self._forward_pre_hooks: dict[int, Any] = {}
            self._next_id = 1

        def register_forward_pre_hook(self, fn: Any) -> _Handle:
            hid = self._next_id
            self._next_id += 1
            self._forward_pre_hooks[hid] = fn
            return _Handle(self._forward_pre_hooks, hid)

        def __call__(self, x: np.ndarray) -> np.ndarray:
            args: tuple[Any, ...] = (x,)
            for fn in list(self._forward_pre_hooks.values()):
                args = fn(self, args)
            return args[0] @ self.weight.T

    w = np.eye(4, dtype=np.float32)
    modules = {
        "model.layers.0.self_attn.q_proj": _FakeLinear(w),
        "lm_head": _FakeLinear(w),
        "model.embed_tokens": _FakeLinear(w),
        "model.layers.0.input_layernorm": _FakeLinear(w),
        "model.layers.0.mlp.gate": _FakeLinear(w),
        "visual.blocks.0.attn.qkv": _FakeLinear(w),
    }

    class _FakeModel:
        _quantlab_hydrated = True

        def named_modules(self):
            return list(modules.items())

    model = _FakeModel()
    daemon_mod.assert_clean_module_hooks(model)

    handles = daemon_mod.attach_fp8_activation_fake_quant_hooks(model, list(modules.keys()))
    # Only model.layers.0.self_attn.q_proj gets hooked; all ignored modules are skipped!
    assert len(handles) == 1
    assert len(modules["model.layers.0.self_attn.q_proj"]._forward_pre_hooks) == 1
    for ignored_name in ("lm_head", "model.embed_tokens", "model.layers.0.input_layernorm", "model.layers.0.mlp.gate", "visual.blocks.0.attn.qkv"):
        assert len(modules[ignored_name]._forward_pre_hooks) == 0

    # Quantized linear applies W8A8 fake-quant -> non-zero delta vs unhooked identity forward
    out_q = modules["model.layers.0.self_attn.q_proj"](x_hdr)
    out_lm = modules["lm_head"](x_hdr)
    assert float(np.max(np.abs(out_q - x_hdr))) > 1e-3
    assert np.array_equal(out_lm, x_hdr)

    # Clean teardown removes every hook and passes assert_clean_module_hooks()
    with patch.object(daemon_mod, "_release_host_and_cuda_memory", lambda: None):
        daemon_mod._release_hydrated_model(model)
    daemon_mod.assert_clean_module_hooks(model)


def test_lq4_daemon_fd_leak_and_shm_cleanup_audits(tmp_path: Path) -> None:
    daemon_mod = _import_daemon_mod()
    # 1. /proc/self/fd leak audit (mocked proc fd directory)
    fake_fd_dir = tmp_path / "proc_self_fd"
    fake_fd_dir.mkdir()
    for fd in ("0", "1", "2"):
        (fake_fd_dir / fd).write_text("", encoding="utf-8")

    before = daemon_mod.count_open_fds(fake_fd_dir)
    assert before == 3
    daemon_mod.assert_no_fd_leak(before, daemon_mod.count_open_fds(fake_fd_dir))

    # Simulate an unclosed FD leak -> GateIntegrityError
    (fake_fd_dir / "3").write_text("", encoding="utf-8")
    with pytest.raises(GateIntegrityError, match="Open file descriptor leak"):
        daemon_mod.assert_no_fd_leak(before, daemon_mod.count_open_fds(fake_fd_dir))
    (fake_fd_dir / "3").unlink()

    # 2. /dev/shm/quantlab cleanup audit wired to SingleTaskShmStage.current_shm_bytes
    shm_root = tmp_path / "shm_quantlab"
    with patch("quantlab_engine.eval_daemon.shm_dataset.shm_root_dir", return_value=shm_root):
        stage = SingleTaskShmStage()
        tdir = stage.activate_task("mmlu")
        (tdir / "arrow_cache.bin").write_bytes(b"x" * 2048)
        assert stage.stage_bytes == 2048
        assert stage.current_shm_bytes == 2048

        # Clean teardown evicts eval_tasks -> 0 bytes leaked
        after = daemon_mod.assert_clean_shm_cleanup(stage, baseline_shm_bytes=0)
        assert after == 0
        assert stage.current_shm_bytes == 0

        # Stray leftover file in /dev/shm/quantlab outside eval_tasks triggers GateIntegrityError
        stray_dir = shm_root / "leaked_cand"
        stray_dir.mkdir(parents=True, exist_ok=True)
        (stray_dir / "leftover.bin").write_bytes(b"y" * 512)
        with pytest.raises(GateIntegrityError, match="Leaked /dev/shm/quantlab bytes"):
            daemon_mod.assert_clean_shm_cleanup(stage, baseline_shm_bytes=0)

        # After removing stray file, daemon.audit_between_candidates passes cleanly
        (stray_dir / "leftover.bin").unlink()
        daemon = object.__new__(daemon_mod.PersistentEvalDaemon)
        daemon.shm_stage = stage
        audit = daemon.audit_between_candidates(
            before_fds=before,
            before_shm_bytes=0,
            proc_fd_dir=fake_fd_dir,
        )
        assert audit == {"shm_bytes": 0, "open_fds": 3}
        assert daemon.last_shm_bytes == 0
        assert daemon.last_fd_count == 3


def test_lq4_hydrate_clean_model_wires_fp8_activation_fake_quant_batches_and_teardown(tmp_path: Path) -> None:
    """Verify LayerWeightBatch.activation_fake_quant flows through _hydrate_clean_model -> teardown cleanly."""
    from quantlab_core.ports import LayerWeightBatch

    daemon_mod = _import_daemon_mod()

    class _Handle:
        def __init__(self, store: dict[int, Any], hid: int) -> None:
            self._store = store
            self._hid = hid

        def remove(self) -> None:
            self._store.pop(self._hid, None)

    class _DummyParam:
        is_meta = False

        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr

    class _FakeLinear:
        def __init__(self, weight: np.ndarray) -> None:
            self.weight = weight
            self._forward_hooks: dict[int, Any] = {}
            self._forward_pre_hooks: dict[int, Any] = {}
            self._next_id = 1

        def register_forward_pre_hook(self, fn: Any) -> _Handle:
            hid = self._next_id
            self._next_id += 1
            self._forward_pre_hooks[hid] = fn
            return _Handle(self._forward_pre_hooks, hid)

        def __call__(self, x: np.ndarray) -> np.ndarray:
            args: tuple[Any, ...] = (x,)
            for fn in list(self._forward_pre_hooks.values()):
                args = fn(self, args)
            return args[0] @ self.weight.T

    w_eye = np.eye(4, dtype=np.float32)
    q_mod = _FakeLinear(w_eye)
    lm_mod = _FakeLinear(w_eye)

    class _FakeHydratedModel:
        def __init__(self) -> None:
            self._mods = {
                "model.layers.0.self_attn.q_proj": q_mod,
                "lm_head": lm_mod,
            }
            self.loaded: dict[str, Any] = {}

        def named_modules(self):
            return list(self._mods.items())

        def named_parameters(self):
            return [
                ("model.layers.0.self_attn.q_proj.weight", _DummyParam(w_eye)),
                ("lm_head.weight", _DummyParam(w_eye)),
            ]

        def named_buffers(self):
            return []

        def load_state_dict(self, state: dict[str, Any], **_kw: Any) -> None:
            self.loaded.update(state)

        def eval(self) -> None:
            pass

    class _NullCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: object) -> bool:
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)  # type: ignore[attr-defined]
    fake_torch.device = lambda _d: _NullCtx()  # type: ignore[attr-defined]
    fake_torch.is_tensor = lambda _x: False  # type: ignore[attr-defined]

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoConfig = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_k: SimpleNamespace()
    )

    fake_model = _FakeHydratedModel()
    batches = [
        LayerWeightBatch(
            layer_name="layer.0",
            tensors={"model.layers.0.self_attn.q_proj.weight": w_eye},
            activation_fake_quant={
                "model.layers.0.self_attn.q_proj": "fp8_e4m3fn_dynamic_token",
                "lm_head": "fp8_e4m3fn_dynamic_token",  # must still be skipped by ignore list
            },
        )
    ]

    topo = _dummy_topo(str(tmp_path))
    topo = ModelTopology(**{**topo.__dict__, "arch": ArchitectureSpec(**{**topo.arch.__dict__, "tie_word_embeddings": False})})
    with (
        patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}),
        patch.object(daemon_mod, "build_meta_model_from_config", return_value=fake_model),
    ):
        hydrated = daemon_mod._hydrate_clean_model(
            tmp_path,
            topo,
            device="cpu",
            dtype_str="float32",
            weight_batches=batches,
        )
        assert hydrated is fake_model
        assert len(q_mod._forward_pre_hooks) == 1
        assert len(lm_mod._forward_pre_hooks) == 0

        x_hdr = np.array([[1000.0, 0.37, -12.13, 4.71]], dtype=np.float32)
        assert float(np.max(np.abs(q_mod(x_hdr) - x_hdr))) > 1e-3
        assert np.array_equal(lm_mod(x_hdr), x_hdr)

        daemon_mod._release_hydrated_model(hydrated)
        daemon_mod.assert_clean_module_hooks(hydrated)

