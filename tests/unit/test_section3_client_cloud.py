"""Unit tests for Roadmap Section 3.4: Desktop Client Cloud Mode (C1 -> C5) & live quotas."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from PySide6.QtWidgets import QApplication
from quantlab_client.services.host_probe import HostProbeReport
from quantlab_client.services.job_store import JobStore
from quantlab_client.services.server_client import ServerClient
from quantlab_client.services.worker_launcher import ModelInspectionOutcome
from quantlab_client.ui.main_window import MainWindow
from quantlab_client.ui.statistics_page import StatisticsPage
from quantlab_core.ir import (
    ArchitectureSpec,
    HardwareProfile,
    ModelTopology,
    PreflightVerdict,
    TensorMetadata,
    VerdictSeverity,
)


def _qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_mock_cloud_client(tmp_path: Path) -> tuple[ServerClient, dict[str, Any]]:
    state: dict[str, Any] = {
        "uploaded_files": {},
        "upload_completed": False,
        "submitted_jobs": [],
        "cancelled_jobs": [],
        "poll_count": 0,
        "artifact_bytes": b"verified-cloud-gguf-payload-v2.5",
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v1/keys/verify":
            return httpx.Response(
                200,
                json={
                    "valid": True,
                    "key_id": "key_123",
                    "tier": "pro",
                    "quotas": {
                        "server_jobs_per_month": 12,
                        "exams_per_month": 24,
                        "gpu_seconds_limit": 72000.0,
                    },
                    "usage": {
                        "jobs_used_month": 3,
                        "exams_used_month": 4,
                        "gpu_seconds_used": 9000.0,
                    },
                },
            )
        if request.method == "POST" and path == "/v1/uploads":
            body = json.loads(request.content.decode("utf-8"))
            files = body.get("files") or [body]
            entries = [
                {
                    "filename": f["filename"],
                    "grant_id": f"g-{i}",
                    "upload_content_path": f"/v1/uploads/upl_test_1/content/g-{i}",
                }
                for i, f in enumerate(files)
            ]
            return httpx.Response(
                201,
                json={
                    "upload_id": "upl_test_1",
                    "status": "PREPARING",
                    "grant_id": entries[0]["grant_id"],
                    "upload_content_path": entries[0]["upload_content_path"],
                    "files": entries,
                },
            )
        if request.method == "PUT" and path.startswith("/v1/uploads/upl_test_1/content/"):
            gid = path.rsplit("/", 1)[-1]
            state["uploaded_files"][gid] = bytes(request.content)
            return httpx.Response(200, json={"grant_id": gid, "bytes_written": len(request.content)})
        if request.method == "POST" and path == "/v1/uploads/upl_test_1/complete":
            state["upload_completed"] = True
            return httpx.Response(200, json={"upload_id": "upl_test_1", "status": "COMPLETE"})
        if request.method == "POST" and path == "/v1/jobs":
            body = json.loads(request.content.decode("utf-8"))
            jid = f"job_cloud_{len(state['submitted_jobs']) + 1}"
            state["submitted_jobs"].append({"job_id": jid, **body})
            return httpx.Response(201, json={"job_id": jid, "status": "QUEUED", **body})
        if request.method == "GET" and path.startswith("/v1/jobs/"):
            jid = path.rsplit("/", 1)[-1]
            state["poll_count"] += 1
            if state["poll_count"] == 1:
                return httpx.Response(200, json={"job_id": jid, "status": "RUNNING", "artifacts": []})
            return httpx.Response(
                200,
                json={
                    "job_id": jid,
                    "status": "SUCCEEDED",
                    "artifacts": [
                        {
                            "artifact_id": f"{jid}_gguf",
                            "codec_id": "gguf",
                            "variant_id": "pareto-mckp-4.85bpw",
                            "total_bytes": len(state["artifact_bytes"]),
                            "expired": False,
                        }
                    ],
                },
            )
        if request.method == "POST" and path.endswith("/cancel"):
            jid = path.split("/")[3]
            state["cancelled_jobs"].append(jid)
            return httpx.Response(200, json={"job_id": jid, "status": "CANCELLED", "cancel": True})
        if request.method == "GET" and path.endswith("/report"):
            aid = path.split("/")[3]
            return httpx.Response(
                200,
                json={
                    "artifact_id": aid,
                    "codec_id": "gguf",
                    "variant_id": "pareto-mckp-4.85bpw",
                    "attestation_scope": "server_attested",
                    "report_sha256": hashlib.sha256(state["artifact_bytes"]).hexdigest(),
                },
            )
        if request.method == "GET" and path.endswith("/download"):
            return httpx.Response(200, content=state["artifact_bytes"])
        return httpx.Response(404, json={"error": "not_found"})

    http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    sc = ServerClient(
        "https://api.test",
        "ql_live_test_key",
        dl_base_url="https://dl.test",
        client=http_client,
        dl_client=http_client,
    )
    _ = tmp_path
    return sc, state


def test_server_client_2phase_upload_job_and_dl_download(tmp_path: Path) -> None:
    sc, state = _make_mock_cloud_client(tmp_path)
    model_dir = tmp_path / "local_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"safetensor-shard-bytes")

    q = sc.fetch_quotas()
    assert q["quotas"]["server_jobs_per_month"] == 12
    assert q["usage"]["jobs_used_month"] == 3

    upl_id = sc.upload_model_dir(model_dir, idempotency_key="upl-1")
    assert upl_id == "upl_test_1"
    assert state["upload_completed"] is True
    assert len(state["uploaded_files"]) == 2

    sub = sc.submit_job(
        {"job_kind": "optimize", "formats": ["gguf"], "source_upload_id": upl_id},
        idempotency_key="job-1",
    )
    assert sub["job_id"] == "job_cloud_1"
    assert sc.get_job("job_cloud_1")["status"] == "RUNNING"
    st2 = sc.get_job("job_cloud_1")
    assert st2["status"] == "SUCCEEDED"

    dl_file, report, sha = sc.download_artifact("job_cloud_1_gguf", tmp_path / "out")
    assert dl_file.read_bytes() == state["artifact_bytes"]
    assert report["attestation_scope"] == "server_attested"
    assert sha == hashlib.sha256(state["artifact_bytes"]).hexdigest()


def test_statistics_page_renders_real_quotas_and_main_window_cloud_mode(tmp_path: Path) -> None:
    app = _qapp()
    sc, state = _make_mock_cloud_client(tmp_path)
    store = JobStore(tmp_path / "jobs.json")

    stats = StatisticsPage(store)
    stats.set_key_state("active")
    stats.set_quotas(
        {"server_jobs_per_month": 12, "exams_per_month": 24, "gpu_seconds_limit": 72000.0},
        {"jobs_used_month": 3, "exams_used_month": 4, "gpu_seconds_used": 9000.0},
    )
    assert stats.jobs_card.value_l.text() == "3 / 12"
    assert stats.exams_card.value_l.text() == "4 / 24"
    assert stats.hours_card.value_l.text() == "2.5 / 20.0 h"

    # MainWindow in Cloud Mode submits to ServerClient and NEVER spawns local Docker
    docker_invoked = False

    def _forbidden_docker(*_a: Any, **_k: Any) -> list[str]:
        nonlocal docker_invoked
        docker_invoked = True
        return ["echo", "should-not-run"]

    win = MainWindow(
        job_store=store,
        worker_cmd_builder=_forbidden_docker,
        server_client=sc,
        cloud_poll_interval_s=0.05,
    )
    win._sync_key_badges("active")
    win.model_page.set_execution_mode("cloud")
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    win.model_page.export_path_edit.setText(str(export_dir))

    topo = ModelTopology(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        source_path="Qwen/Qwen2.5-0.5B-Instruct",
        behavior_fingerprint="fp-cloud-ui",
        arch=ArchitectureSpec("qwen2", "qwen2", "rmsnorm", True, "qwen2", 24, 896, 4864, 151936, 14, 2, 64),
        checkpoint_bytes=1_000_000_000,
        param_count=500_000_000,
        dtypes=("BF16",),
        max_layer_bytes=50_000_000,
        non_layer_bytes=150_000_000,
        tensors=(TensorMetadata("model.layers.0.self_attn.q_proj.weight", "BF16", (896, 896), 1605632, "m.safetensors"),),
    )
    hw = HardwareProfile("RTX", "gpu-0", (12, 0), 16 * 1024**3, 15 * 1024**3, 32 * 1024**3, 24 * 1024**3, 8 * 1024**3, 100 * 1024**3, 100 * 1024**3, 16)
    host_rep = HostProbeReport(
        hardware=hw,
        wsl_vm_working_set_bytes=0,
        recommended_wsl_memory_bytes=26 * 1024**3,
        effective_host_ram_bytes=26 * 1024**3,
        memory_hygiene_warning=None,
        storage_supported=True,
        storage_warning=None,
    )
    verdict = PreflightVerdict(
        severity=VerdictSeverity.GREEN,
        reasons=("ok",),
        stage_estimates=(),
        time_estimate=None,
    )
    win._active_outcome = ModelInspectionOutcome(
        model_dir=tmp_path,
        topology=topo,
        host_report=host_rep,
        verdict=verdict,
        hf_repo_id="Qwen/Qwen2.5-0.5B-Instruct",
    )

    rec = win._start_optimization_job()
    assert rec is not None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        app.processEvents()
        if win._current_job is not None and win._current_job.status == "COMPLETE":
            break
        time.sleep(0.05)

    assert docker_invoked is False
    assert len(state["submitted_jobs"]) == 1
    assert state["submitted_jobs"][0]["source_hf_repo"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert win._current_job is not None and win._current_job.status == "COMPLETE"
    assert (export_dir / "job_cloud_1" / "gguf" / "report.json").is_file()
    win.close()
