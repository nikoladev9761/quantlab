"""Unit & headless PySide6 UI tests for M3 desktop client (architecture_v2.md §2.2, §5.1, §6.3, §8)."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
from quantlab_client.services import (
    LICENSE_PUBKEY_HEX,
    RELEASE_SIGNING_PUBKEY_HEX,
    REPORT_ATTESTATION_PUBKEY_HEX,
    JobStore,
    ReleaseManifest,
    StoredJobRecord,
    apply_wslconfig,
    build_docker_serve_cmd,
    check_wslconfig,
    is_strictly_newer,
    is_unc_or_network_path,
    verify_downloaded_sha256,
    verify_release_manifest,
)
from quantlab_client.services.update_client import canonical_manifest_bytes
from quantlab_client.ui import (
    ExamComparisonViewWidget,
    MainWindow,
    TopicSelectionWidget,
)
from quantlab_core.ir.exam import (
    ArtifactExamTarget,
    ExamItemRecord,
    ExamSpec,
    SourceExamTarget,
    build_exam_comparison,
    score_exam_card,
)

GIB = 1024**3


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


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


def test_wslconfig_and_docker_cmd_direct_export(tmp_path: Path) -> None:
    cfg_path = tmp_path / ".wslconfig"
    cfg_path.write_text("[wsl2]\nmemory=16GB\n", encoding="utf-8")

    pre = check_wslconfig(32 * GIB, 16, path=cfg_path)
    assert pre.compliant is False

    apply_wslconfig(32 * GIB, 16, path=cfg_path)
    assert (tmp_path / ".wslconfig.bak").is_file()
    post = check_wslconfig(32 * GIB, 16, path=cfg_path)
    assert post.compliant is True
    assert "memory=27GB" in post.current_text
    assert "processors=14" in post.current_text
    assert "swap=4GB" in post.current_text
    assert "autoMemoryReclaim=gradual" in post.current_text
    assert "sparseVhd=true" in post.current_text
    assert "sysctl.vm.swappiness=1" in post.current_text

    assert is_unc_or_network_path(Path(r"\\nas-server\models\llama")) is True

    src_dir = tmp_path / "src"
    exp_dir = tmp_path / "export"
    src_dir.mkdir()
    exp_dir.mkdir()
    cmd = build_docker_serve_cmd(
        source_dir=src_dir,
        export_dir=exp_dir,
        ram_limit_bytes=26 * GIB,
        shm_bytes=8 * GIB,
    )
    joined = " ".join(cmd)
    assert ":/source:ro" in joined
    assert ":/export" in joined
    assert "/tmp/quantlab:rw,noexec,nosuid,size=2g" in joined
    assert "--memory=26g" in joined
    assert "serve-job" in cmd


def test_shared_topic_widget_and_comparison_case_a_and_b(qapp: QApplication) -> None:
    _ = qapp
    # Single shared TopicSelectionWidget toggles warning banner for Case B vs Pre-Exam
    w_pre = TopicSelectionWidget(show_no_baseline_warning=False)
    assert w_pre.no_baseline_warning_banner.isHidden() is True
    assert w_pre.selected_topics() == ()
    assert w_pre.run_exam_btn.isEnabled() is False
    w_pre.set_show_no_baseline_warning(True)
    assert w_pre.no_baseline_warning_banner.isHidden() is False
    w_pre.topic_checkboxes["math_logic"].setChecked(True)
    assert w_pre.run_exam_btn.isEnabled() is False  # Still disabled until model is ready
    w_pre.set_model_ready(True)
    assert w_pre.run_exam_btn.isEnabled() is True
    spec = w_pre.selected_spec()
    assert "math_logic" in spec.selected_topics

    pre_target = SourceExamTarget(model_fingerprint="fp1", total_bytes=16_000_000_000)
    post_target = ArtifactExamTarget(
        job_id="j1",
        artifact_id="a1",
        codec_id="gguf",
        variant_id="Q4_K_M",
        total_bytes=4_800_000_000,
    )
    exam_spec = ExamSpec(selected_topics=("math_logic", "commonsense_reading"), suite_mode="full")
    pre_card = score_exam_card(
        pre_target,
        exam_spec,
        {
            "math_logic": [ExamItemRecord("gsm8k", i, f"m{i}", 1 if i < 8 else 0, 0.0) for i in range(10)],
            "commonsense_reading": [ExamItemRecord("hellaswag", i, f"h{i}", 1 if i < 8 else 0, 0.25) for i in range(10)],
        },
        numerics_key="gpu-local",
    )
    post_card = score_exam_card(
        post_target,
        exam_spec,
        {
            "math_logic": [ExamItemRecord("gsm8k", i, f"m{i}", 1 if i < 7 else 0, 0.0) for i in range(10)],
            "commonsense_reading": [ExamItemRecord("hellaswag", i, f"h{i}", 1 if i < 8 else 0, 0.25) for i in range(10)],
        },
        numerics_key="gpu-cloud",
    )

    # Case A: "original" vs "quantlab-optimized" + hardware mismatch + size before/after
    cmp_a = build_exam_comparison(pre_card, post_card, source_bytes=16_000_000_000)
    view_w = ExamComparisonViewWidget()
    view_w.set_comparison_view(cmp_a)
    assert view_w.missing_baseline_banner.isHidden() is True
    assert view_w.hardware_mismatch_banner.isHidden() is False
    assert view_w.table.columnCount() == 4
    headers = [view_w.table.horizontalHeaderItem(c).text() for c in range(4)]
    assert headers == ["Topic", "original", "quantlab-optimized", "Delta"]
    assert "70.0% smaller" in view_w.size_summary_label.text()

    # Case B: skipped pre-exam -> warning banner visible, original/delta columns omitted
    cmp_b = build_exam_comparison(None, post_card, source_bytes=16_000_000_000)
    view_w.set_comparison_view(cmp_b)
    assert view_w.missing_baseline_banner.isHidden() is False
    assert view_w.table.columnCount() == 2
    headers_b = [view_w.table.horizontalHeaderItem(c).text() for c in range(2)]
    assert headers_b == ["Topic", "quantlab-optimized"]
    assert "70.0% smaller" in view_w.size_summary_label.text()


def test_job_store_persists_pre_exam_id_and_leaves_report_immutable(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "store")
    spec = ExamSpec(selected_topics=("commonsense_reading",), suite_mode="dev")
    pre = score_exam_card(
        SourceExamTarget(model_fingerprint="fp-1", total_bytes=1_000_000_000),
        spec,
        {"commonsense_reading": [ExamItemRecord("hellaswag", 0, "h0", 1, 0.25)]},
        exam_id="exam-pre-001",
    )
    store.save_exam(pre)
    rec = StoredJobRecord(
        job_id="job-123",
        model_source=str(tmp_path / "model"),
        model_fingerprint="fp-1",
        source_bytes=1_000_000_000,
        codecs=["fp8"],
        suite="core-v2",
        pre_exam_id=pre.exam_id,
    )
    store.save_job(rec)

    # Simulate sealed report.json on disk
    art_dir = tmp_path / "export" / "job-123" / "fp8-FP8_DYNAMIC"
    art_dir.mkdir(parents=True)
    report_path = art_dir / "report.json"
    report_path.write_text('{"sealed": true}', encoding="utf-8")
    before_sha = hashlib.sha256(report_path.read_bytes()).hexdigest()

    # Reload via fresh JobStore instance
    reloaded_store = JobStore(tmp_path / "store")
    reloaded_job = reloaded_store.load_job("job-123")
    assert reloaded_job is not None
    assert reloaded_job.pre_exam_id == "exam-pre-001"
    reloaded_exam = reloaded_store.load_exam(reloaded_job.pre_exam_id)
    assert reloaded_exam is not None and reloaded_exam.exam_id == "exam-pre-001"

    post = score_exam_card(
        ArtifactExamTarget(
            job_id="job-123",
            artifact_id="fp8-FP8_DYNAMIC",
            codec_id="fp8",
            variant_id="FP8_DYNAMIC",
            total_bytes=500_000_000,
        ),
        spec,
        {"commonsense_reading": [ExamItemRecord("hellaswag", 0, "h0", 1, 0.25)]},
    )
    reloaded_store.save_comparison("job-123", build_exam_comparison(reloaded_exam, post, 1_000_000_000))
    assert hashlib.sha256(report_path.read_bytes()).hexdigest() == before_sha


def test_key_client_and_updater_anti_downgrade(tmp_path: Path) -> None:
    assert len({LICENSE_PUBKEY_HEX, REPORT_ATTESTATION_PUBKEY_HEX, RELEASE_SIGNING_PUBKEY_HEX}) == 3

    priv = Ed25519PrivateKey.generate()
    pub_hex = priv.public_key().public_bytes_raw().hex()

    asset = tmp_path / "quantlab-setup-0.2.0.exe"
    asset.write_bytes(b"quantlab-installer-payload")
    asset_sha = hashlib.sha256(asset.read_bytes()).hexdigest()
    assert verify_downloaded_sha256(asset, asset_sha) is True
    assert verify_downloaded_sha256(asset, "00" * 32) is False

    manifest = ReleaseManifest(
        version="0.2.0",
        asset_name=asset.name,
        asset_bytes=asset.stat().st_size,
        asset_sha256=asset_sha,
        worker_image_digest="sha256:" + "ab" * 32,
        ed25519_sig="",
    )
    sig_hex = priv.sign(canonical_manifest_bytes(manifest)).hex()
    signed = ReleaseManifest(**{**asdict(manifest), "ed25519_sig": sig_hex})

    ok_up, _ = verify_release_manifest(signed, current_version="0.1.9", pubkey_hex=pub_hex)
    assert ok_up is True

    # Anti-downgrade blocks equal or older version even with valid signature
    assert is_strictly_newer("0.2.0", "0.2.0") is False
    ok_down, reason = verify_release_manifest(signed, current_version="0.2.0", pubkey_hex=pub_hex)
    assert ok_down is False
    assert "Anti-downgrade" in reason

    # Tampered signature fails
    bad_sig = ReleaseManifest(**{**asdict(signed), "ed25519_sig": "00" * 64})
    ok_tamper, _ = verify_release_manifest(bad_sig, current_version="0.1.0", pubkey_hex=pub_hex)
    assert ok_tamper is False


def test_mainwindow_full_flows_and_ui_stall_under_100ms(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quantlab_client.services.worker_launcher as wl_mod
    from quantlab_client.services.host_probe import HostProbeReport
    from quantlab_core.ir.topology import HardwareProfile

    mock_hw = HardwareProfile(
        gpu_name="Mock RTX 4080",
        gpu_uuid="GPU-MOCK-0000",
        compute_capability=(8, 9),
        vram_total_bytes=16 * 1024**3,
        vram_free_bytes=15 * 1024**3,
        ram_total_bytes=32 * 1024**3,
        ram_available_bytes=24 * 1024**3,
        shm_bytes=12 * 1024**3,
        scratch_free_bytes=100 * 1024**3,
        export_free_bytes=100 * 1024**3,
        logical_cores=8,
        is_wsl2=False,
        driver_version="570.00",
        numerics_key="mock:sm_89",
    )
    mock_probe = HostProbeReport(
        hardware=mock_hw,
        wsl_vm_working_set_bytes=0,
        recommended_wsl_memory_bytes=24 * 1024**3,
        effective_host_ram_bytes=24 * 1024**3,
        memory_hygiene_warning=None,
        storage_supported=True,
        storage_warning=None,
    )
    monkeypatch.setattr(wl_mod, "probe_host_hardware", lambda **_kw: mock_probe)

    model_dir = tmp_path / "model"
    export_dir = tmp_path / "export"
    _write_fake_model_dir(model_dir)
    export_dir.mkdir()

    # Lightweight mock JSONL v2 worker script executed as a real subprocess over stdio pipes
    mock_worker = tmp_path / "mock_worker.py"
    mock_worker.write_text(
        """
import json, sys, time
from pathlib import Path
for line in sys.stdin:
    if not line.strip():
        continue
    msg = json.loads(line)
    t = msg["type"]
    if t == "hello":
        print(json.dumps({"protocol_version": 2, "type": "hello_ack", "engine_version": "0.1.0", "export_disk_free_bytes": 100*1024**3, "scratch_disk_free_bytes": 100*1024**3, "ram_available_bytes": 24*1024**3, "gpu_name": "MockGPU", "numerics_key": "mock"}), flush=True)
    elif t == "run_exam":
        req_id = msg["request_id"]
        target = msg["target"]
        spec = msg["spec"]
        print(json.dumps({"protocol_version": 2, "type": "exam_started", "request_id": req_id, "target_kind": target["kind"], "selected_topics": spec["selected_topics"], "suite_mode": spec["suite_mode"]}), flush=True)
        time.sleep(0.05)
        topics = [
            {"topic_id": tid, "label": tid, "raw_accuracy": 0.85 if target["kind"]=="source" else 0.83, "chance_baseline": 0.25, "score_10": 8.2 if target["kind"]=="source" else 8.0, "n_items": 20, "informative": True, "small_slice_floor_used": True}
            for tid in spec["selected_topics"]
        ]
        card = {"exam_id": f"ex-{req_id}", "target": target, "spec": spec, "numerics_key": "mock", "topics": topics, "overall_score_10": topics[0]["score_10"], "cache_keys_populated": {}, "auto_enable_extended": False}
        print(json.dumps({"protocol_version": 2, "type": "exam_finished", "request_id": req_id, "report_card": card}), flush=True)
    elif t == "start_job":
        jid = msg["job_id"]
        print(json.dumps({"protocol_version": 2, "type": "stage_started", "job_id": jid, "stage_id": "track:fp8", "track_id": "fp8", "estimated_seconds": 5.0}), flush=True)
        print(json.dumps({"protocol_version": 2, "type": "stage_progress", "job_id": jid, "stage_id": "track:fp8", "track_id": "fp8", "fraction": 0.5, "eta_seconds": 1.0, "eta_low_seconds": 0.5, "eta_high_seconds": 1.5, "ewma_scale": 1.0}), flush=True)
        time.sleep(0.05)
        art_dir = Path(msg["out_dir"]) / jid / "fp8-FP8_DYNAMIC"
        art_dir.mkdir(parents=True, exist_ok=True)
        (art_dir / "report.json").write_text("{}", encoding="utf-8")
        (art_dir / "report.md").write_text("# Report", encoding="utf-8")
        (art_dir / "ARTIFACT_VERIFIED.json").write_text(json.dumps({"codec_id": "fp8", "variant_id": "FP8_DYNAMIC", "report_sha256": "abc"}), encoding="utf-8")
        print(json.dumps({"protocol_version": 2, "type": "candidate_result", "job_id": jid, "candidate_id": "c1", "codec_id": "fp8", "variant_id": "FP8_DYNAMIC", "recipe_summary": {"option": "FP8_DYNAMIC"}, "artifact_bytes": 128000, "status": "PASS", "lb_avg": 0.98, "ratio_avg": 0.99, "alpha_used": 0.026}), flush=True)
        art = {"artifact_id": "fp8-FP8_DYNAMIC", "job_id": jid, "codec_id": "fp8", "variant_id": "FP8_DYNAMIC", "artifact_dir": str(art_dir), "total_bytes": 128000, "report_path": str(art_dir / "report.json"), "verified_manifest_path": str(art_dir / "ARTIFACT_VERIFIED.json")}
        print(json.dumps({"protocol_version": 2, "type": "artifact_sealed", "protocol_version": 2, **art}), flush=True)
        print(json.dumps({"protocol_version": 2, "type": "job_finished", "job_id": jid, "status": "COMPLETE", "sealed_artifacts": [art], "track_errors": {}, "elapsed_seconds": 0.1}), flush=True)
    elif t == "shutdown":
        break
""",
        encoding="utf-8",
    )

    win = MainWindow(
        job_store=JobStore(tmp_path / "client_store"),
        worker_cmd_builder=lambda _s, _e, _r: [sys.executable, "-u", str(mock_worker)],
        container_source_path=str(model_dir),
        container_export_root=str(export_dir),
        host_status_interval_s=0.5,
    )
    win.model_page.model_path_edit.setText(str(model_dir))
    win.model_page.export_path_edit.setText(str(export_dir))
    win.show()
    qapp.processEvents()

    # Track max Qt event loop stall via 10ms timer
    stalls_ms: list[float] = []
    last_tick = [time.perf_counter()]
    probe_timer = QTimer()

    def _tick() -> None:
        now = time.perf_counter()
        stalls_ms.append((now - last_tick[0]) * 1000.0)
        last_tick[0] = now

    probe_timer.timeout.connect(_tick)
    probe_timer.start(10)

    def _wait_until(pred, timeout_s: float = 5.0) -> None:
        loop = QEventLoop()
        t0 = time.monotonic()

        def _poll() -> None:
            if pred() or (time.monotonic() - t0) > timeout_s:
                loop.quit()

        tmr = QTimer()
        tmr.timeout.connect(_poll)
        tmr.start(15)
        loop.exec()
        tmr.stop()
        assert pred(), "Timed out waiting for Qt UI state transition"

    try:
        # 1. Async inspection -> Pre-Exam -> Optimize -> Take Exam Again (Case A)
        win.model_page.trigger_inspect()
        _wait_until(lambda: win.model_page.test_first_btn.isEnabled())

        win.model_page.test_first_btn.click()
        assert win.stack.currentWidget() is win.topic_widget
        assert win.topic_widget.no_baseline_warning_banner.isHidden() is True
        win.topic_widget.topic_checkboxes["math_logic"].setChecked(True)
        win.topic_widget.run_exam_btn.click()

        _wait_until(lambda: win.stack.currentWidget() is win.pre_scorecard)
        win.pre_scorecard.optimize_btn.click()

        _wait_until(lambda: win.run_page.post_exam_box.isVisible())
        assert win.run_page.take_exam_again_btn.isVisible() is True
        win.run_page.take_exam_again_btn.click()

        _wait_until(lambda: win.stack.currentWidget() is win.comparison_view)
        assert win.comparison_view.table.columnCount() == 4
        assert win.comparison_view.missing_baseline_banner.isHidden() is True

        # 2. Case B: Skip pre-exam -> Optimize -> Take Topic Exam with warning banner
        win.stack.setCurrentWidget(win.model_page)
        win.model_page.skip_opt_btn.click()
        _wait_until(
            lambda: win.stack.currentWidget() is win.run_page
            and win.run_page.post_exam_box.isVisible()
            and win.run_page.take_topic_exam_btn.isVisible()
        )
        win.run_page.take_topic_exam_btn.click()
        assert win.stack.currentWidget() is win.topic_widget
        assert win.topic_widget.no_baseline_warning_banner.isHidden() is False
        win.topic_widget.run_exam_btn.click()

        _wait_until(lambda: win.stack.currentWidget() is win.comparison_view)
        assert win.comparison_view.missing_baseline_banner.isHidden() is False
        assert win.comparison_view.table.columnCount() == 2

        max_stall = max(stalls_ms) if stalls_ms else 0.0
        assert max_stall < 100.0, f"UI main-thread stall exceeded 100 ms: {max_stall:.1f} ms"
    finally:
        probe_timer.stop()
        win.launcher.shutdown(timeout_s=2.0)
        win.close()


def test_app_self_test_entrypoint(qapp: QApplication, tmp_path: Path) -> None:
    from quantlab_client.app import _run_self_test

    out_json = tmp_path / "self_test.json"
    rc = _run_self_test(qapp, out_json)
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert "fp8" in data["codecs_loaded"]
    assert "gguf" in data["codecs_loaded"]
    assert "awq" in data["codecs_loaded"]
    assert data["catalog_profiles"] >= 1


def test_check_for_update_states(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from quantlab_client.services.update_client import (
        ReleaseManifest,
        canonical_manifest_bytes,
        check_for_update,
    )

    priv = Ed25519PrivateKey.generate()
    pub_hex = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()

    def _signed_payload(version: str, *, bad_sig: bool = False) -> dict[str, object]:
        m = ReleaseManifest(
            version=version,
            asset_name=f"quantlab-client-{version}.zip",
            asset_bytes=12345,
            asset_sha256="a" * 64,
            worker_image_digest="sha256:" + "b" * 64,
            ed25519_sig="",
        )
        sig = priv.sign(canonical_manifest_bytes(m)).hex()
        if bad_sig:
            sig = "00" * 64
        return {
            "version": m.version,
            "asset_name": m.asset_name,
            "asset_bytes": m.asset_bytes,
            "asset_sha256": m.asset_sha256,
            "worker_image_digest": m.worker_image_digest,
            "ed25519_sig": sig,
        }

    # 1. Missing API key
    res_no_key = check_for_update("https://api.example", None, current_version="0.1.1", pubkey_hex=pub_hex)
    assert res_no_key.status == "no_key"

    # 2. Valid signed newer release -> available
    def _ok_newer(url: str, headers: dict[str, str], timeout: float) -> httpx.Response:
        return httpx.Response(200, json=_signed_payload("0.2.0"), request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", _ok_newer)
    res_avail = check_for_update("https://api.example", "ql_live_test", current_version="0.1.1", pubkey_hex=pub_hex)
    assert res_avail.status == "available"
    assert res_avail.manifest is not None
    assert res_avail.manifest.version == "0.2.0"

    # 3. Same version -> up_to_date
    def _ok_same(url: str, headers: dict[str, str], timeout: float) -> httpx.Response:
        return httpx.Response(200, json=_signed_payload("0.1.1"), request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", _ok_same)
    res_same = check_for_update("https://api.example", "ql_live_test", current_version="0.1.1", pubkey_hex=pub_hex)
    assert res_same.status == "up_to_date"

    # 4. Revoked key -> auth_error (401)
    def _unauth(url: str, headers: dict[str, str], timeout: float) -> httpx.Response:
        return httpx.Response(401, text="revoked key", request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", _unauth)
    res_auth = check_for_update("https://api.example", "ql_live_revoked", current_version="0.1.1", pubkey_hex=pub_hex)
    assert res_auth.status == "auth_error"
    assert res_auth.status_code == 401

    # 5. Downgrade -> tamper
    def _downgrade(url: str, headers: dict[str, str], timeout: float) -> httpx.Response:
        return httpx.Response(200, json=_signed_payload("0.1.0"), request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", _downgrade)
    res_down = check_for_update("https://api.example", "ql_live_test", current_version="0.1.1", pubkey_hex=pub_hex)
    assert res_down.status == "tamper"

    # 6. Bad signature -> tamper
    def _bad_sig(url: str, headers: dict[str, str], timeout: float) -> httpx.Response:
        return httpx.Response(200, json=_signed_payload("0.2.0", bad_sig=True), request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", _bad_sig)
    res_bad = check_for_update("https://api.example", "ql_live_test", current_version="0.1.1", pubkey_hex=pub_hex)
    assert res_bad.status == "tamper"


def test_apply_verified_update_and_relaunch_onedir_and_zip_slip(tmp_path: Path) -> None:
    import os
    import shutil
    import zipfile

    from quantlab_client.services.update_client import apply_verified_update_and_relaunch

    install_dir = tmp_path / "quantlab-client-0.1.1-onedir"
    install_dir.mkdir()
    exe_name = "quantlab-client.exe" if os.name == "nt" else "quantlab-client"
    (install_dir / exe_name).write_bytes(b"old-binary")

    # 1. Zip-slip path traversal must be rejected
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe path"):
        apply_verified_update_and_relaunch(
            evil_zip,
            current_pid=999999,
            install_dir=install_dir,
            launch_helper=False,
        )

    # 2. Valid --onedir zip generates swap + relaunch script cleanly
    good_zip = tmp_path / "quantlab-client-0.2.0-onedir.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr(f"quantlab-client-0.2.0-onedir/{exe_name}", b"new-binary")
        zf.writestr("quantlab-client-0.2.0-onedir/_internal/build_version.txt", "0.2.0\n")

    helper_path = apply_verified_update_and_relaunch(
        good_zip,
        current_pid=999999,
        install_dir=install_dir,
        launch_helper=False,
    )
    try:
        assert helper_path.is_file()
        script_text = helper_path.read_text(encoding="utf-8")
        assert str(install_dir.resolve()) in script_text
        assert exe_name in script_text
    finally:
        shutil.rmtree(helper_path.parent, ignore_errors=True)


def test_auto_updater_dialog_available_and_offline(qapp: QApplication) -> None:
    from quantlab_client.services.update_client import ReleaseManifest
    from quantlab_client.ui.modals import AutoUpdaterDialog

    manifest = ReleaseManifest(
        version="0.2.0",
        asset_name="quantlab-client-0.2.0-onedir.zip",
        asset_bytes=52_428_800,
        asset_sha256="a" * 64,
        worker_image_digest="sha256:" + "b" * 64,
        ed25519_sig="c" * 128,
    )
    dlg_avail = AutoUpdaterDialog(
        current_version="0.1.1",
        status="available",
        manifest=manifest,
        api_key="ql_live_test",
    )
    assert dlg_avail._update_btn.text() == "Update to v0.2.0"
    assert dlg_avail._update_btn.isEnabled() is True
    dlg_avail.close()

    dlg_offline = AutoUpdaterDialog(
        current_version="0.1.1",
        status="offline",
        error_detail="Connection refused",
    )
    assert "Unreachable" in dlg_offline.windowTitle()
    dlg_offline.close()


