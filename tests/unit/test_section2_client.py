"""Headless PySide6 unit tests covering Roadmap Section 2.5 and 2.6 desktop client features."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import httpx
import pytest
from PySide6.QtWidgets import QApplication
from quantlab_client import get_app_version
from quantlab_client.services import (
    HostProbeReport,
    JobStore,
    ModelInspectionOutcome,
    StoredJobRecord,
    inspect_hf_repo_headers,
)
from quantlab_client.services.github_notes import LatestCommitNote
from quantlab_client.ui import MainWindow
from quantlab_core.inspect import inspect_model_dir, is_hf_repo_id
from quantlab_core.ir import HardwareProfile, PersistenceProfile
from quantlab_core.protocol import (
    ExamStartedEvent,
    HelloAckEvent,
    JobFinishedEvent,
    StartJobRequest,
)
from quantlab_core.requirements import VerdictPlanner


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _fake_gpu_host_report() -> HostProbeReport:
    """Deterministic local GPU report so headless CPU-only CI runners get GREEN verdicts."""
    gib = 1024**3
    hw = HardwareProfile(
        gpu_name="NVIDIA GeForce RTX 5070 Ti",
        gpu_uuid="GPU-TEST-0",
        compute_capability=(12, 0),
        vram_total_bytes=16 * gib,
        vram_free_bytes=15 * gib,
        ram_total_bytes=32 * gib,
        ram_available_bytes=26 * gib,
        shm_bytes=8 * gib,
        scratch_free_bytes=200 * gib,
        export_free_bytes=200 * gib,
        logical_cores=14,
        is_wsl2=True,
        driver_version="621.14",
    )
    return HostProbeReport(
        hardware=hw,
        wsl_vm_working_set_bytes=0,
        recommended_wsl_memory_bytes=26 * gib,
        effective_host_ram_bytes=26 * gib,
        memory_hygiene_warning=None,
        storage_supported=True,
        storage_warning=None,
    )


def _write_fake_model_dir(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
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
    hdr = json.dumps(
        {
            "model.embed_tokens.weight": {
                "dtype": "BF16",
                "shape": [1000, 128],
                "data_offsets": [0, 256000],
            }
        }
    ).encode("utf-8")
    with (model_dir / "model.safetensors").open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr)))
        fh.write(hdr)
        fh.write(b"\x00" * 256000)


def test_2_5_math_logic_suite_promotion_and_worker_signals_and_wizard(
    qapp: QApplication, tmp_path: Path, monkeypatch: Any
) -> None:
    _ = qapp
    model_dir = tmp_path / "model"
    export_dir = tmp_path / "export"
    _write_fake_model_dir(model_dir)
    export_dir.mkdir()

    store = JobStore(tmp_path / "store")
    store.mark_setup_completed()
    win = MainWindow(job_store=store)

    sent_hello: list[str] = []
    sent_jobs: list[StartJobRequest] = []
    sleep_calls: list[bool] = []

    monkeypatch.setattr(win.launcher, "start", lambda *_a, **_k: None)
    monkeypatch.setattr(win.launcher, "send_hello", lambda ver: sent_hello.append(ver))
    monkeypatch.setattr(win.launcher, "send_start_job", lambda req: sent_jobs.append(req))
    monkeypatch.setattr(
        "quantlab_client.ui.main_window.set_windows_sleep_inhibited",
        lambda active: sleep_calls.append(bool(active)) or True,
    )

    topo = inspect_model_dir(model_dir)
    host_rep = _fake_gpu_host_report()
    verdict = VerdictPlanner().plan(
        topo, host_rep.hardware, ("fp8",), persistence=PersistenceProfile.SSD_ENDURANCE
    )
    outcome = ModelInspectionOutcome(model_dir=model_dir, topology=topo, host_report=host_rep, verdict=verdict)
    win.model_page.export_path_edit.setText(str(export_dir))
    win.model_page.set_inspection_outcome(outcome)

    # 2.5 #1: Option A math_logic must promote StartJobRequest.suite from core-v2 -> extended-v2
    win._active_user_topics = ("math_logic",)
    win.model_page.suite_combo.setCurrentText("core-v2")
    rec = win._start_optimization_job()
    assert rec is not None
    assert rec.suite == "extended-v2"
    assert len(sent_jobs) == 1
    assert sent_jobs[0].suite == "extended-v2"
    # 2.6 polish: send_hello receives stamped version (0.1.5), NOT hardcoded "0.1.0"
    assert sent_hello == [get_app_version()]
    assert get_app_version() == "0.1.5"

    # 2.5 #2: Missing WorkerLauncher signals connected (hello_ack, exam_started, stderr, process_exited)
    win.launcher.hello_ack_received.emit(
        HelloAckEvent(
            engine_version="0.1.5",
            export_disk_free_bytes=100 * 1024**3,
            scratch_disk_free_bytes=100 * 1024**3,
            ram_available_bytes=20 * 1024**3,
            gpu_name="RTX 5070 Ti",
            numerics_key="nk",
        )
    )
    assert "RTX 5070 Ti" in win.status_left.text()

    win.launcher.exam_started.emit(
        ExamStartedEvent(
            request_id="ex1",
            target_kind="source",
            selected_topics=["math_logic"],
            suite_mode="dev",
        )
    )
    assert "math_logic" in win.run_page.stage_label.text()

    win.launcher.stderr_line_received.emit("CUDA error: out of memory")
    win.launcher.process_exited.emit(137)
    assert sleep_calls[-1] is False
    assert win._current_job is not None and win._current_job.status == "FAILED"
    assert not win.run_page.resume_btn.isHidden()

    # 2.5 #3: Wizard buttons, cache_dir_changed, open_wizard_btn
    assert win.settings_page.env_panel.pull_image_btn is not None
    assert win.settings_page.env_panel.gpucheck_btn is not None
    assert win.settings_page.env_panel.doctor_btn is not None
    assert win.settings_page.open_wizard_btn is not None
    new_cache = str(tmp_path / "custom_cache")
    win.settings_page.env_panel.cache_dir_changed.emit(new_cache)
    assert str(win._cache_dir) == new_cache
    win.close()


def test_2_6_resume_ui_live_probe_hf_repo_and_version_polish(
    qapp: QApplication, tmp_path: Path, monkeypatch: Any
) -> None:
    _ = qapp
    # 1. HF Hub header-only inspection via mocked HTTP Range responses (0 weight downloads)
    assert is_hf_repo_id("Qwen/Qwen2.5-7B-Instruct") is True
    assert is_hf_repo_id(str(tmp_path)) is False

    cfg = {
        "model_type": "qwen2",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 1000,
        "tie_word_embeddings": True,
    }
    hdr = json.dumps(
        {
            "model.layers.0.self_attn.q_proj.weight": {
                "dtype": "BF16",
                "shape": [128, 128],
                "data_offsets": [0, 32768],
            }
        }
    ).encode("utf-8")
    st_prefix = struct.pack("<Q", len(hdr)) + hdr

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/config.json"):
            return httpx.Response(200, json=cfg)
        if path.endswith("/model.safetensors.index.json"):
            return httpx.Response(404)
        if path.endswith("/model.safetensors"):
            rng = request.headers.get("Range", "")
            if rng == "bytes=0-7":
                return httpx.Response(206, content=st_prefix[:8])
            return httpx.Response(206, content=st_prefix[8:])
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as mock_http:
        hf_topo = inspect_hf_repo_headers("Qwen/Qwen2.5-Test", http_client=mock_http)
    assert hf_topo.model_id == "Qwen/Qwen2.5-Test"
    assert hf_topo.checkpoint_bytes == 32768
    assert hf_topo.arch.num_hidden_layers == 2

    # 2. Resume UI in StatisticsPage + MainWindow + 15s live probe + About version preservation
    store = JobStore(tmp_path / "store2")
    store.mark_setup_completed()
    interrupted = StoredJobRecord(
        job_id="job-interrupted-42",
        model_source="Qwen/Qwen2.5-Test",
        model_fingerprint=hf_topo.behavior_fingerprint,
        source_bytes=hf_topo.checkpoint_bytes,
        codecs=["fp8", "gguf"],
        suite="core-v2",
        status="CANCELLED",
        export_dir=str(tmp_path / "export"),
    )
    store.save_job(interrupted)

    win = MainWindow(job_store=store)
    sent_jobs: list[StartJobRequest] = []
    monkeypatch.setattr(win.launcher, "start", lambda *_a, **_k: None)
    monkeypatch.setattr(win.launcher, "send_hello", lambda _v: None)
    monkeypatch.setattr(win.launcher, "send_start_job", lambda req: sent_jobs.append(req))

    # StatisticsPage Resume button triggers _on_resume_job with resume=True and HF repo model_source
    win.statistics_page.refresh_history()
    resume_widget = win.statistics_page.history_table.cellWidget(0, 5)
    assert resume_widget is not None
    resume_widget.click()  # type: ignore[union-attr]
    assert len(sent_jobs) == 1
    assert sent_jobs[0].job_id == "job-interrupted-42"
    assert sent_jobs[0].resume is True
    assert sent_jobs[0].model_source == "Qwen/Qwen2.5-Test"

    # VerdictPanel 15s live probe update
    host_rep = _fake_gpu_host_report()
    verdict = VerdictPlanner().plan(hf_topo, host_rep.hardware, ("fp8",))
    win.model_page.set_inspection_outcome(
        ModelInspectionOutcome(
            model_dir=Path("Qwen/Qwen2.5-Test"),
            topology=hf_topo,
            host_report=host_rep,
            verdict=verdict,
            hf_repo_id="Qwen/Qwen2.5-Test",
        )
    )
    assert win.preflight_page.live_probe_btn.isEnabled()
    win._on_live_probe_done(
        True,
        {
            "gpu_uuid": "gpu-0",
            "image_digest": "sha256:abc",
            "hidden_size": 128,
            "intermediate_size": 256,
            "vocab_size": 1000,
            "offloaded_bytes": 0,
            "f_eff_tflops": 88.5,
            "b_vram_gbps": 740.0,
            "b_h2d_gbps": 21.0,
            "alpha_ov": 0.80,
            "decode_step_s": None,
            "probe_duration_s": 8.4,
            "cached": False,
            "extended_probed": False,
        },
    )
    assert "88.5 TFLOPS" in win.preflight_page.probe_label.text()

    # About panel _on_commit_loaded must NEVER overwrite local APP_VERSION with remote tag
    about = win.settings_page.about_panel
    orig_badge = about.ver_badge.text()
    orig_note = about.update_note.text()
    about._on_commit_loaded(
        LatestCommitNote(
            sha_short="deadbee",
            date="2026-12-18",
            caption="Future release commit",
            description="Details",
            latest_version="v9.9.9",
        ),
        "",
    )
    assert about.ver_badge.text() == orig_badge
    assert about.update_note.text() == orig_note
    assert "v9.9.9" in about.notes_card.title_lbl.text()  # type: ignore[union-attr]

    # Finish job clears resume button only on COMPLETE
    win._on_job_finished(
        JobFinishedEvent(
            job_id="job-interrupted-42",
            status="COMPLETE",
            sealed_artifacts=[],
            track_errors={},
            elapsed_seconds=1.2,
        )
    )
    assert win.run_page.resume_btn.isHidden()
    win.close()
