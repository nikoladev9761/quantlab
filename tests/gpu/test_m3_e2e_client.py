"""M3 End-to-End Windows 11 PySide6 Client -> Docker RTX 5070 Ti 0.5B Gate (architecture_v2.md §9.2)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
from quantlab_client.services import build_docker_serve_cmd
from quantlab_client.ui import MainWindow

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _stage_qwen_headers_from_docker_volume(dest_dir: Path) -> str:
    """Copy ONLY config + safetensors header bytes (~30 KB) from quantlab-data for local inspect_model_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    snap_proc = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            "quantlab-data:/data:ro",
            "--entrypoint",
            "/opt/venv/bin/python",
            "quantlab-worker:dev",
            "-c",
            (
                "import json, struct; from pathlib import Path; "
                "from huggingface_hub import snapshot_download; "
                f"p = Path(snapshot_download({MODEL_ID!r}, local_files_only=True)); "
                "print(p); "
                "st = p / 'model.safetensors'; "
                "fh = st.open('rb'); hlen = struct.unpack('<Q', fh.read(8))[0]; fh.close(); "
                "print(hlen)"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in snap_proc.stdout.splitlines() if ln.strip()]
    container_model_path = lines[-2]
    header_len = int(lines[-1])
    total_header_bytes = 8 + header_len

    # Copy config.json + tokenizer files + safetensors header bytes via stdout tar/python stream
    stream_proc = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            "quantlab-data:/data:ro",
            "--entrypoint",
            "/opt/venv/bin/python",
            "quantlab-worker:dev",
            "-c",
            "\n".join(
                [
                    "import base64, json",
                    "from pathlib import Path",
                    f"p = Path({container_model_path!r})",
                    "out = {}",
                    "for fn in ('config.json', 'tokenizer_config.json'):",
                    "    fp = p / fn",
                    "    out[fn] = fp.read_text(encoding='utf-8') if fp.exists() else None",
                    "with (p / 'model.safetensors').open('rb') as f:",
                    f"    out['st_hdr_b64'] = base64.b64encode(f.read({total_header_bytes})).decode('ascii')",
                    "print(json.dumps(out))",
                ]
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = __import__("json").loads(stream_proc.stdout.strip().splitlines()[-1])
    (dest_dir / "config.json").write_text(payload["config.json"], encoding="utf-8")
    if payload.get("tokenizer_config.json"):
        (dest_dir / "tokenizer_config.json").write_text(
            payload["tokenizer_config.json"], encoding="utf-8"
        )
    import base64

    (dest_dir / "model.safetensors").write_bytes(base64.b64decode(payload["st_hdr_b64"]))
    return container_model_path


def test_m3_e2e_05b_client_docker_case_a_and_case_b(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)

    header_dir = tmp_path / "qwen05b_headers"
    export_dir = tmp_path / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    container_model_path = _stage_qwen_headers_from_docker_volume(header_dir)

    packages_mount = (REPO_ROOT / "packages").resolve().as_posix()

    def _cmd_builder(_src: Path, exp: Path, ram_limit: int) -> list[str]:
        return build_docker_serve_cmd(
            image="quantlab-worker:dev",
            source_dir=None,  # model weights read directly from /data/hf-cache inside quantlab-data
            export_dir=exp,
            data_volume="quantlab-data",
            ram_limit_bytes=ram_limit,
            shm_bytes=8 * 1024**3,
            extra_mounts=((packages_mount, "/opt/quantlab/packages", "ro"),),
            host_status_interval_s=5.0,
        )

    win = MainWindow(
        job_store= __import__("quantlab_client.services", fromlist=["JobStore"]).JobStore(
            tmp_path / "client_store"
        ),
        worker_cmd_builder=_cmd_builder,
        container_source_path=container_model_path,
        container_export_root="/export",
        host_status_interval_s=5.0,
        dev_exam_limit=15,
    )
    win.model_page.model_path_edit.setText(str(header_dir))
    win.model_page.export_path_edit.setText(str(export_dir))
    win.model_page.codec_fp8_cb.setChecked(True)
    win.model_page.codec_gguf_cb.setChecked(False)
    win.model_page.codec_awq_cb.setChecked(False)
    win.model_page.suite_combo.setCurrentText("core-v2")
    win.show()
    app.processEvents()

    job_done_events: list[object] = []

    def _log_ev(ev: object) -> None:
        ev_type = getattr(ev, "type", type(ev).__name__)
        if ev_type != "host_status":
            print(f"[E2E EVENT] {ev}", flush=True)
        if ev_type == "job_finished":
            job_done_events.append(ev)

    win.launcher.protocol_line_received.connect(_log_ev)

    stalls_ms: list[float] = []
    last_tick = [time.perf_counter()]
    probe_timer = QTimer()

    def _tick() -> None:
        now = time.perf_counter()
        stalls_ms.append((now - last_tick[0]) * 1000.0)
        last_tick[0] = now

    probe_timer.timeout.connect(_tick)
    probe_timer.start(10)

    def _wait_until(pred, timeout_s: float = 240.0) -> None:
        loop = QEventLoop()
        t0 = time.monotonic()

        def _poll() -> None:
            if pred() or (time.monotonic() - t0) > timeout_s:
                loop.quit()

        tmr = QTimer()
        tmr.timeout.connect(_poll)
        tmr.start(25)
        loop.exec()
        tmr.stop()
        assert pred(), "Timed out waiting for Docker worker GUI transition"

    try:
        # 1. Inspect headers on Windows host (0 B weights copied)
        win.model_page.trigger_inspect()
        _wait_until(lambda: win.model_page.test_first_btn.isEnabled(), timeout_s=15.0)

        # 2. Case A: Pre-Exam -> ScoreCard -> Optimize -> Post-Exam Comparison
        win.model_page.test_first_btn.click()
        assert win.stack.currentWidget() is win.topic_widget
        # Select commonsense_reading + Quick Preview so Option A + ArtifactExamTarget reuse runs fast
        for tid, cb in win.topic_widget.topic_checkboxes.items():
            cb.setChecked(tid == "commonsense_reading")
        win.topic_widget.dev_mode_radio.setChecked(True)
        win.topic_widget.run_exam_btn.click()

        _wait_until(lambda: win.stack.currentWidget() is win.pre_scorecard, timeout_s=180.0)
        assert win._pre_exam is not None
        assert 1.0 <= win._pre_exam.overall_score_10 <= 10.0

        # Click [ Optimize Model ] (sets pre_exam_id + runs FP8 on 0.5B directly to Windows /export)
        win._pre_exam = win._pre_exam
        win._active_user_topics = tuple(win._pre_exam.spec.selected_topics)
        job_done_events.clear()
        job_rec = win._start_optimization_job(
            limit_per_task=120,
            extra={"tasks_override": ("arc_easy", "hellaswag", "winogrande")},
        )
        assert job_rec is not None and job_rec.pre_exam_id == win._pre_exam.exam_id

        _wait_until(
            lambda: win.run_page.post_exam_box.isVisible() or len(job_done_events) > 0,
            timeout_s=240.0,
        )
        assert win.run_page.post_exam_box.isVisible(), f"Job finished without sealed artifact: {job_done_events}"
        assert win.run_page.take_exam_again_btn.isVisible() is True

        # Verify sealed artifact landed directly on Windows host export_dir
        art_dir = export_dir / job_rec.job_id / "fp8-FP8_DYNAMIC"
        assert (art_dir / "ARTIFACT_VERIFIED.json").is_file()
        assert (art_dir / "report.json").is_file()
        assert (art_dir / "items" / "candidate.jsonl.gz").is_file()
        report_sha_before = hashlib.sha256((art_dir / "report.json").read_bytes()).hexdigest()

        # Click [ Take Exam Again ] -> reuses items/candidate.jsonl.gz without re-prompting!
        win.run_page.take_exam_again_btn.click()
        _wait_until(lambda: win.stack.currentWidget() is win.comparison_view, timeout_s=180.0)
        assert win.comparison_view.table.columnCount() == 4
        assert [
            win.comparison_view.table.horizontalHeaderItem(c).text() for c in range(4)
        ] == ["Topic", "original", "quantlab-optimized", "Delta"]
        assert win.comparison_view.missing_baseline_banner.isHidden() is True
        assert hashlib.sha256((art_dir / "report.json").read_bytes()).hexdigest() == report_sha_before

        # 3. Case B: Skip pre-exam path on the sealed artifact -> warning banner + standalone comparison
        win._pre_exam = None
        if win._current_job is not None:
            win._current_job.pre_exam_id = None
        win._on_take_topic_exam_no_baseline(win.run_page._selected_artifact())
        assert win.stack.currentWidget() is win.topic_widget
        assert win.topic_widget.no_baseline_warning_banner.isHidden() is False
        win.topic_widget.run_exam_btn.click()

        _wait_until(lambda: win.stack.currentWidget() is win.comparison_view, timeout_s=180.0)
        assert win.comparison_view.missing_baseline_banner.isHidden() is False
        assert win.comparison_view.table.columnCount() == 2
        assert hashlib.sha256((art_dir / "report.json").read_bytes()).hexdigest() == report_sha_before

        max_stall = max(stalls_ms) if stalls_ms else 0.0
        print(f"\n[M3 E2E] max_ui_stall_ms={max_stall:.2f} ms")
        assert max_stall < 100.0, f"UI main-thread stall >= 100 ms: {max_stall:.2f} ms"
    finally:
        probe_timer.stop()
        win.launcher.shutdown(timeout_s=5.0)
        win.close()
