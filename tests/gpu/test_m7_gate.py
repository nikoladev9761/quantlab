"""M7 End-to-End GPU Acceptance Gate executed inside quantlab-worker:dev (architecture_v2.md §9.2)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import torch
from quantlab_core.inspect import inspect_model_dir
from quantlab_core.ir import GatePolicy, JobSpec, PersistenceProfile
from quantlab_core.report import (
    DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX,
    canonical_cert_signing_payload,
    compute_unsigned_report_sha256,
    verify_report_file,
)
from quantlab_core.requirements import VerdictPlanner
from quantlab_engine.cache import BaselineCache
from quantlab_engine.eval_daemon import PersistentEvalDaemon, total_shm_quantlab_bytes
from quantlab_engine.hardware import run_geometry_probe
from quantlab_engine.scheduler import PipelineRunner, detect_hardware_profile

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
_TEST_PRIVKEY_HEX = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"


def _resolve_cached_qwen_dir() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_ID, local_files_only=True))


def _encode_point(pt: tuple[int, int, int, int]) -> bytes:
    from quantlab_core.report.cert_verify import _P

    x, y, z, _ = pt
    zi = pow(z, _P - 2, _P)
    xp = (x * zi) % _P
    yp = (y * zi) % _P
    out = bytearray(yp.to_bytes(32, "little"))
    out[31] |= (xp & 1) << 7
    return bytes(out)


def _pure_ed25519_sign(priv_hex: str, msg: bytes) -> str:
    from quantlab_core.report.cert_verify import _BASE_POINT, _L, _point_mul

    seed = bytes.fromhex(priv_hex)
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    prefix = h[32:]
    pub_bytes = _encode_point(_point_mul(a, _BASE_POINT))
    r = int.from_bytes(hashlib.sha512(prefix + msg).digest(), "little") % _L
    r_bytes = _encode_point(_point_mul(r, _BASE_POINT))
    k = int.from_bytes(hashlib.sha512(r_bytes + pub_bytes + msg).digest(), "little") % _L
    s = (r + k * a) % _L
    return (r_bytes + s.to_bytes(32, "little")).hex()


def test_m7_gpu_reproduce_audit_model_card_and_verify_cert(tmp_path: Path) -> None:
    assert torch.cuda.is_available()
    model_dir = _resolve_cached_qwen_dir()
    export_root = tmp_path / "export"
    export_root.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware_profile(scratch_root=Path("/data"), export_root=export_root)
    topo = inspect_model_dir(model_dir, model_id=MODEL_ID)

    # 1. Live 15s geometry probe + 5D VerdictPlanner
    probe = run_geometry_probe(topo, hw, extended=False, cache_dir=tmp_path / "probe_cache")
    verdict = VerdictPlanner().plan(topo, hw, ("fp8", "gguf", "awq"), suite="core-v2", probe=probe)
    assert verdict.severity.value == "green"

    # 2. Run 3-codec optimization & check MODEL_CARD.md + REPRODUCE.md parity
    tasks = ("mmlu_marketing", "arc_easy", "hellaswag", "winogrande")
    daemon = PersistentEvalDaemon(hw, batch_size=8, force_dtype="float32")
    runner = PipelineRunner(
        hardware=hw,
        export_root=export_root,
        scratch_root=Path("/data"),
        baseline_cache=BaselineCache(),
        daemon=daemon,
    )
    job = JobSpec(
        job_id="m7-gpu-gate",
        model_source=str(model_dir),
        codecs=("fp8", "gguf", "awq"),
        persistence=PersistenceProfile.SSD_ENDURANCE,
        suite="core-v2",
        extra={"tasks_override": tasks},
    )
    res = runner.run_job(
        job,
        GatePolicy(
            threshold_avg=0.95,
            floor_task=0.90,
            familywise_confidence=0.95,
            user_topics=("commonsense_reading",),
        ),
        limit_per_task=150,
        resamples=2000,
        enable_runtime_check=False,
    )
    assert not res.track_errors
    assert {a.codec_id for a in res.sealed_artifacts} == {"fp8", "gguf", "awq"}
    assert total_shm_quantlab_bytes() == 0

    for art in res.sealed_artifacts:
        adir = Path(art.artifact_dir)
        assert (adir / "MODEL_CARD.md").is_file()
        assert (adir / "REPRODUCE.md").is_file()
        assert (adir / "ARTIFACT_VERIFIED.json").is_file()

        # Local self-reported report must be rejected by quantlab verify-cert
        local_proc = subprocess.run(
            ["quantlab", "verify-cert", str(adir / "report.json"), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert local_proc.returncode == 1
        assert json.loads(local_proc.stdout)["code"] == "local_self_reported"

    # 3. Independent REPRODUCE.md subprocess check on GGUF artifact
    gguf_art = next(a for a in res.sealed_artifacts if a.codec_id == "gguf")
    gguf_dir = Path(gguf_art.artifact_dir)
    cand_res = next(r for r in res.results if r.codec_id == "gguf" and r.gate_decision.passed)
    repro_proc = subprocess.run(
        [
            "quantlab",
            "eval-candidate",
            "--model",
            str(model_dir),
            "--artifact",
            str(gguf_dir),
            "--codec",
            "gguf",
            "--tasks",
            ",".join(tasks),
            "--limit",
            "150",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    repro_json = json.loads(repro_proc.stdout)
    for row in cand_res.gate_decision.task_results:
        if row.task_id in repro_json["tasks"]:
            assert abs(repro_json["tasks"][row.task_id]["scoring_acc"] - row.candidate_acc) <= 0.001

    # 4. Sign GGUF report with Ed25519 (pure Python RFC 8032 in container) & test CLI verify-cert
    rep = json.loads((gguf_dir / "report.json").read_text(encoding="utf-8"))
    rep["attestation_scope"] = "server_attested"
    rep.pop("signature", None)
    rep.pop("report_sha256", None)
    r_sha = compute_unsigned_report_sha256(rep)
    sig_hex = _pure_ed25519_sign(
        _TEST_PRIVKEY_HEX,
        canonical_cert_signing_payload(r_sha, rep["file_sha256"]),
    )
    rep["report_sha256"] = r_sha
    rep["signature"] = {"alg": "Ed25519", "key_id": "ql-report-m7", "sig": sig_hex}

    signed_path = gguf_dir / "server_signed_report.json"
    signed_path.write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")

    ok_proc = subprocess.run(
        [
            "quantlab",
            "verify-cert",
            str(signed_path),
            "--pubkey",
            DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX,
            "--verify-files",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stdout + ok_proc.stderr
    assert json.loads(ok_proc.stdout)["valid"] is True

    # 1-byte tamper rejected
    b = bytearray(signed_path.read_bytes())
    b[len(b) // 2] ^= 0x01
    tampered_path = gguf_dir / "tampered_report.json"
    tampered_path.write_bytes(bytes(b))
    tamper_proc = subprocess.run(
        ["quantlab", "verify-cert", str(tampered_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert tamper_proc.returncode == 1
    assert verify_report_file(signed_path, pubkey_hex=DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX).valid is True
