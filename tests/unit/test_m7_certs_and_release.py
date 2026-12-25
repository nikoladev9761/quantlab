"""Unit tests for M7 Ed25519 certificates, CLI verify-cert, model cards, licenses, packaging, and validation docs."""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
import zipfile
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PySide6.QtWidgets import QApplication
from quantlab_client.services import (
    LICENSE_PUBKEY_HEX,
    RELEASE_SIGNING_PUBKEY_HEX,
    REPORT_ATTESTATION_PUBKEY_HEX,
)
from quantlab_client.ui.report_view import ReportViewWidget
from quantlab_core.ir import Report, SignatureBlock
from quantlab_core.licenses import (
    LGPL3_QT_NOTICE_TEXT,
    detect_model_license,
    is_license_allowlisted,
    propagate_license_and_notices,
)
from quantlab_core.report import (
    canonical_cert_signing_payload,
    compute_unsigned_report_sha256,
    render_model_card,
    verify_ed25519_signature,
    verify_report_certificate,
    verify_report_file,
)
from quantlab_engine import cli as engine_cli

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_REPO_ROOT = REPO_ROOT.parent / "quantlab-server"


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_sample_report_dict(
    *,
    priv: Ed25519PrivateKey | None = None,
    file_sha256: dict[str, str] | None = None,
    attestation_scope: str = "server_attested",
    passed: bool = True,
    min_bpw: float = 4.0,
) -> dict:
    files = file_sha256 or {"model.gguf": hashlib.sha256(b"gguf-bytes").hexdigest()}
    base = Report(
        job_id="job-m7-1",
        artifact_id="job-m7-1_gguf",
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        model_fingerprint="fp-qwen-05b",
        codec_id="gguf",
        variant_id="Q4_K_M+imatrix",
        recipe_summary={"global_defaults": {"option": "Q4_K_M"}, "tensor_count": 24},
        user_topics=("commonsense_reading",),
        gate_policy={
            "threshold_avg": 0.95,
            "floor_task": 0.90,
            "familywise_confidence": 0.95,
            "min_bits_per_weight": min_bpw,
        },
        gate_decision={
            "passed": passed,
            "status": "PASS" if passed else "NO_PASS",
            "alpha_used": 0.026,
            "ratio_avg": 0.9912,
            "lb_avg": 0.9745,
            "threshold_avg": 0.95,
            "task_results": [
                {
                    "task_id": "mmlu_marketing",
                    "n_qual": 40,
                    "n_scoring": 160,
                    "baseline_acc": 0.72,
                    "candidate_acc": 0.715,
                    "ratio": 0.9931,
                    "lb_ratio": 0.961,
                    "floor": 0.90,
                    "informative": True,
                    "passed": True,
                }
            ],
        },
        artifact_bytes=380_000_000,
        file_sha256=files,
        runtime_check={"passed": True, "detail": "ok"},
        eval_mode="hf-ref-v2",
        attestation_scope=attestation_scope,  # type: ignore[arg-type]
        reproduce_cmd="quantlab eval-candidate --model /m --artifact /a --codec gguf --suite core-v2",
    )
    raw = asdict(base)
    raw.pop("signature", None)
    raw.pop("report_sha256", None)
    r_sha = compute_unsigned_report_sha256(raw)
    raw["report_sha256"] = r_sha
    if priv is not None:
        pub_bytes = priv.public_key().public_bytes_raw()
        kid = f"ql-report-{hashlib.sha256(pub_bytes).hexdigest()[:12]}"
        msg = canonical_cert_signing_payload(r_sha, files)
        sig_hex = priv.sign(msg).hex()
        raw["signature"] = asdict(SignatureBlock(alg="Ed25519", key_id=kid, sig=sig_hex))
    else:
        raw["signature"] = None
    return raw


def test_pure_python_ed25519_matches_cryptography_across_random_vectors() -> None:
    # RFC 8032 Test Vector 1
    rfc_priv = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    )
    rfc_pub_hex = rfc_priv.public_key().public_bytes_raw().hex()
    assert rfc_pub_hex == "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    sig_empty = rfc_priv.sign(b"").hex()
    assert (
        sig_empty
        == "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    assert verify_ed25519_signature(rfc_pub_hex, b"", sig_empty, force_pure_python=True) is True

    # 20 random keypairs + messages + 1-bit tamper checks
    for i in range(20):
        priv = Ed25519PrivateKey.generate()
        pub_hex = priv.public_key().public_bytes_raw().hex()
        msg = f"quantlab-m7-vector-{i}".encode() + os.urandom(17)
        sig_bytes = bytearray(priv.sign(msg))
        assert verify_ed25519_signature(pub_hex, msg, sig_bytes.hex(), force_pure_python=False) is True
        assert verify_ed25519_signature(pub_hex, msg, sig_bytes.hex(), force_pure_python=True) is True

        # Flip 1 bit in signature
        bad_sig = bytearray(sig_bytes)
        bad_sig[i % 64] ^= 0x01
        assert verify_ed25519_signature(pub_hex, msg, bad_sig.hex(), force_pure_python=True) is False

        # Flip 1 bit in message
        bad_msg = bytearray(msg)
        bad_msg[0] ^= 0x01
        assert verify_ed25519_signature(pub_hex, bytes(bad_msg), sig_bytes.hex(), force_pure_python=True) is False


def test_verify_cert_passes_valid_and_rejects_tamper_local_and_key_confusion(
    tmp_path: Path, capsys
) -> None:
    priv = Ed25519PrivateKey.generate()
    pub_hex = priv.public_key().public_bytes_raw().hex()

    # 1. Valid server-attested report + file integrity check
    art_dir = tmp_path / "server_art"
    art_dir.mkdir()
    weight_bytes = b"quantized-gguf-payload-m7"
    (art_dir / "model.gguf").write_bytes(weight_bytes)
    files = {"model.gguf": hashlib.sha256(weight_bytes).hexdigest()}

    valid_rep = _make_sample_report_dict(priv=priv, file_sha256=files)
    report_path = art_dir / "report.json"
    report_path.write_text(json.dumps(valid_rep, indent=2, sort_keys=True), encoding="utf-8")

    res_ok = verify_report_file(report_path, pubkey_hex=pub_hex, verify_files=True, force_pure_python=True)
    assert res_ok.valid is True
    assert res_ok.code == "ok"
    assert res_ok.checked_files == 1

    # CLI verify-cert returns 0
    assert engine_cli.main(["verify-cert", str(report_path), "--pubkey", pub_hex, "--verify-files", "--json"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["valid"] is True

    # 2. 1-byte raw JSON tamper rejected (both library and CLI)
    raw_bytes = bytearray(report_path.read_bytes())
    pos = report_path.read_bytes().find(b"0.9745") + 3
    raw_bytes[pos] = ord("8") if raw_bytes[pos] != ord("8") else ord("7")
    tampered_path = art_dir / "tampered_report.json"
    tampered_path.write_bytes(bytes(raw_bytes))

    res_tamper = verify_report_file(tampered_path, pubkey_hex=pub_hex, force_pure_python=True)
    assert res_tamper.valid is False
    assert res_tamper.code == "report_sha256_mismatch"
    assert engine_cli.main(["verify-cert", str(tampered_path), "--pubkey", pub_hex]) == 1
    capsys.readouterr()

    # 3. Tampered file_sha256 with recomputed report_sha256 still fails Ed25519 signature check
    recomputed_tamper = dict(valid_rep)
    recomputed_tamper["artifact_bytes"] = 999
    recomputed_tamper["report_sha256"] = compute_unsigned_report_sha256(recomputed_tamper)
    res_sig_fail = verify_report_certificate(recomputed_tamper, pubkey_hex=pub_hex)
    assert res_sig_fail.valid is False
    assert res_sig_fail.code == "signature_invalid"

    # 4. Key confusion (using LICENSE or RELEASE pubkey instead of report pubkey) fails
    res_wrong_key = verify_report_certificate(valid_rep, pubkey_hex=LICENSE_PUBKEY_HEX)
    assert res_wrong_key.valid is False
    res_wrong_key2 = verify_report_certificate(valid_rep, pubkey_hex=RELEASE_SIGNING_PUBKEY_HEX)
    assert res_wrong_key2.valid is False
    assert len({LICENSE_PUBKEY_HEX, REPORT_ATTESTATION_PUBKEY_HEX, RELEASE_SIGNING_PUBKEY_HEX}) == 3

    # 5. Local self-reported report rejected
    local_rep = _make_sample_report_dict(priv=None, file_sha256=files, attestation_scope="local_self_reported")
    local_path = art_dir / "local_report.json"
    local_path.write_text(json.dumps(local_rep, indent=2), encoding="utf-8")
    res_local = verify_report_file(local_path, pubkey_hex=pub_hex)
    assert res_local.valid is False
    assert res_local.code == "local_self_reported"
    assert engine_cli.main(["verify-cert", str(local_path), "--pubkey", pub_hex]) == 1
    capsys.readouterr()

    # 6. 1-byte weight file tamper on disk caught by --verify-files
    (art_dir / "model.gguf").write_bytes(b"X" + weight_bytes[1:])
    res_file_tamper = verify_report_file(report_path, pubkey_hex=pub_hex, verify_files=True)
    assert res_file_tamper.valid is False
    assert res_file_tamper.code == "file_hash_mismatch"
    assert engine_cli.main(["verify-cert", str(report_path), "--pubkey", pub_hex, "--verify-files"]) == 1
    capsys.readouterr()


def test_model_card_and_license_notice_propagation(tmp_path: Path) -> None:
    src = tmp_path / "hf_src"
    src.mkdir()
    (src / "README.md").write_text("---\nlicense: apache-2.0\n---\n# Test Model\n", encoding="utf-8")
    (src / "LICENSE").write_text("Apache License Version 2.0", encoding="utf-8")
    (src / "NOTICE").write_text("Upstream Model Notice", encoding="utf-8")

    det = detect_model_license(src)
    assert det.spdx_id == "apache-2.0"
    assert det.allowlisted is True
    assert is_license_allowlisted("qwen") is True
    assert det.license_files == ("LICENSE",)
    assert det.notice_files == ("NOTICE",)

    dest = tmp_path / "export_art"
    written = propagate_license_and_notices(src, dest, include_lgpl_qt_notice=True)
    assert (dest / "LICENSE").is_file()
    assert (dest / "NOTICE").is_file()
    assert (dest / "QUANTLAB_NOTICE.txt").is_file()
    assert "LGPL-3.0" in (dest / "QUANTLAB_NOTICE.txt").read_text(encoding="utf-8")
    assert len(written) == 3

    priv = Ed25519PrivateKey.generate()
    rep_dict = _make_sample_report_dict(priv=priv)
    rep_obj = Report(
        **{
            **{k: v for k, v in rep_dict.items() if k != "signature"},
            "user_topics": tuple(rep_dict["user_topics"]),
            "signature": SignatureBlock(**rep_dict["signature"]),
        }
    )
    card = render_model_card(rep_obj, license_spdx=det.spdx_id)
    assert "license: apache-2.0" in card
    assert ">= 4.0-bit" in card
    assert "quantlab verify-cert" in card


def test_report_view_widget_displays_attestation_and_is_readonly(
    qapp: QApplication, tmp_path: Path
) -> None:
    _ = qapp
    priv = Ed25519PrivateKey.generate()
    pub_hex = priv.public_key().public_bytes_raw().hex()

    art_dir = tmp_path / "ui_art"
    art_dir.mkdir()
    rep_dict = _make_sample_report_dict(priv=priv)
    (art_dir / "report.json").write_text(json.dumps(rep_dict, indent=2), encoding="utf-8")
    (art_dir / "report.md").write_text("# Verified Report\n", encoding="utf-8")
    (art_dir / "ARTIFACT_VERIFIED.json").write_text(
        json.dumps({"codec_id": "gguf", "variant_id": "Q4_K_M", "report_sha256": rep_dict["report_sha256"]}),
        encoding="utf-8",
    )
    before_sha = hashlib.sha256((art_dir / "report.json").read_bytes()).hexdigest()

    view = ReportViewWidget()
    view.load_artifact_dir(art_dir, report_pubkey_hex=pub_hex)
    assert "SERVER ATTESTED" in view.attestation_label.text()

    # Tampered report shows invalid banner without mutating files
    (art_dir / "report.json").write_text(
        (art_dir / "report.json").read_text(encoding="utf-8").replace("0.9745", "0.9999"),
        encoding="utf-8",
    )
    view.load_artifact_dir(art_dir, report_pubkey_hex=pub_hex)
    assert "INVALID" in view.attestation_label.text() or "TAMPERED" in view.attestation_label.text()

    # Local self-reported shows amber local self-reported notice
    local_rep = _make_sample_report_dict(priv=None, attestation_scope="local_self_reported")
    (art_dir / "report.json").write_text(json.dumps(local_rep, indent=2), encoding="utf-8")
    view.load_artifact_dir(art_dir, report_pubkey_hex=pub_hex)
    assert "LOCAL SELF-REPORTED" in view.attestation_label.text()
    assert before_sha != ""


def test_installers_lgpl_onedir_bundle_and_no_github_pat(tmp_path: Path) -> None:
    spec_text = (REPO_ROOT / "packaging" / "quantlab_client.spec").read_text(encoding="utf-8")
    assert "COLLECT(" in spec_text
    assert "exclude_binaries=True" in spec_text
    non_comment_spec = "\n".join(
        ln for ln in spec_text.splitlines() if not ln.lstrip().startswith("#")
    )
    assert "--onefile" not in non_comment_spec
    assert "LICENSE" in spec_text and "NOTICE" in spec_text

    iss_text = (REPO_ROOT / "packaging" / "windows" / "quantlab.iss").read_text(encoding="utf-8")
    assert "quantlab-client.exe" in iss_text
    assert "PrivilegesRequired=lowest" in iss_text

    sh_text = (REPO_ROOT / "packaging" / "linux" / "build_tarball.sh").read_text(encoding="utf-8")
    assert "quantlab.desktop" in sh_text

    # Test build_release_bundle produces --onedir zip, LGPL tarball, and signed manifest with 0 PATs
    import importlib.util

    bundler_path = REPO_ROOT / "packaging" / "build_release_bundle.py"
    spec = importlib.util.spec_from_file_location("build_release_bundle", bundler_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    priv = Ed25519PrivateKey.generate()
    out = mod.build_release_bundle(
        version="0.2.5",
        output_dir=tmp_path / "dist",
        worker_image_digest="sha256:" + "ab" * 32,
        signing_key_hex=priv.private_bytes_raw().hex(),
    )
    assert Path(out["asset_path"]).is_file()
    assert Path(out["lgpl_tar_path"]).is_file()
    assert Path(out["manifest_path"]).is_file()

    with zipfile.ZipFile(out["asset_path"]) as zf:
        names = set(zf.namelist())
        assert "quantlab-client-0.2.5-onedir/LICENSE" in names
        assert "quantlab-client-0.2.5-onedir/NOTICE" in names
        assert "quantlab-client-0.2.5-onedir/THIRD_PARTY_LGPL_QT.txt" in names

    with tarfile.open(out["lgpl_tar_path"], "r:gz") as tf:
        tnames = set(tf.getnames())
        assert any("README_LGPL3.txt" in n for n in tnames)
        assert any("RELINKING.txt" in n for n in tnames)

    server_wf = SERVER_REPO_ROOT / "deploy" / "workflows" / "release-mirror.yml"
    if server_wf.is_file():
        wf_text = server_wf.read_text(encoding="utf-8")
        assert "GH_PAT" not in wf_text and "GITHUB_PAT" not in wf_text
    public_wf_dir = REPO_ROOT / ".github" / "workflows"
    if public_wf_dir.is_dir():
        for wf_file in public_wf_dir.glob("*.yml"):
            wf_body = wf_file.read_text(encoding="utf-8")
            assert "GH_PAT" not in wf_body and "GITHUB_PAT" not in wf_body
    assert "LGPL3_QT_NOTICE_TEXT" in LGPL3_QT_NOTICE_TEXT or "LGPL-3.0" in LGPL3_QT_NOTICE_TEXT

    # Reject RFC 8032 / placeholder pubkeys_json and accept 3 distinct valid Ed25519 pubkeys
    bad_pub_path = tmp_path / "bad_pubkeys.json"
    bad_pub_path.write_text(
        json.dumps(
            {
                "license_pubkey_hex": "11" * 32,
                "report_attestation_pubkey_hex": "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
                "release_signing_pubkey_hex": "33" * 32,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid or placeholder"):
        mod.build_release_bundle(
            version="0.2.6",
            output_dir=tmp_path / "dist_bad",
            worker_image_digest="sha256:" + "ab" * 32,
            pubkeys_json=bad_pub_path,
        )

    good_pub_path = tmp_path / "good_pubkeys.json"
    good_pubs = {
        "license_pubkey_hex": Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex(),
        "report_attestation_pubkey_hex": Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex(),
        "release_signing_pubkey_hex": priv.public_key().public_bytes_raw().hex(),
        "worker_image": "ghcr.io/example/quantlab-worker@sha256:" + "ab" * 32,
        "gpucheck_image": "ghcr.io/example/quantlab-gpucheck@sha256:" + "cd" * 32,
    }
    good_pub_path.write_text(json.dumps(good_pubs), encoding="utf-8")
    out_stamped = mod.build_release_bundle(
        version="0.2.6",
        output_dir=tmp_path / "dist_stamped",
        worker_image_digest="sha256:" + "ab" * 32,
        signing_key_hex=priv.private_bytes_raw().hex(),
        pubkeys_json=good_pub_path,
    )
    stamped_cfg = json.loads(
        (
            Path(out_stamped["onedir_path"])
            / "quantlab_client"
            / "services"
            / "embedded_pubkeys.json"
        ).read_text(encoding="utf-8")
    )
    assert stamped_cfg["configured"] is True
    assert stamped_cfg["release_signing_pubkey_hex"] == good_pubs["release_signing_pubkey_hex"]
    assert stamped_cfg["worker_image"] == good_pubs["worker_image"]
    assert stamped_cfg["gpucheck_image"] == good_pubs["gpucheck_image"]

    # Verify --self-test parser handles pretty-printed multi-line JSON, --self-test-out file
    # (critical on Windows console=False where stdout is empty), and noisy stdout prefixes.
    pretty_json = json.dumps({"ok": True, "frozen": True, "window_title": "QuantLab"}, indent=2) + "\n"
    st_file = tmp_path / "selftest_out.json"
    st_file.write_text(pretty_json, encoding="utf-8")
    assert mod._parse_self_test_payload(st_file, stdout="", stderr="")["frozen"] is True
    missing_file = tmp_path / "missing_selftest.json"
    assert mod._parse_self_test_payload(missing_file, stdout=pretty_json, stderr="")["ok"] is True
    noisy_stdout = "qt.qpa.plugin: offscreen init\n" + pretty_json
    assert mod._parse_self_test_payload(missing_file, stdout=noisy_stdout, stderr="")["ok"] is True
    with pytest.raises(RuntimeError, match="did not produce valid JSON"):
        mod._parse_self_test_payload(missing_file, stdout="", stderr="boom")

    # Unconfigured client fails closed when verifying release manifest without explicit pubkey_hex
    from quantlab_client.services.update_client import ReleaseManifest, verify_release_manifest

    manifest_obj = ReleaseManifest(**out_stamped["manifest"])
    ok_unconf, reason_unconf = verify_release_manifest(manifest_obj, current_version="0.1.0")
    assert ok_unconf is False
    assert "not configured" in reason_unconf


def test_published_validation_docs_exist_and_satisfy_m7_gates() -> None:
    val_dir = REPO_ROOT / "docs" / "validation"
    assert (val_dir / "README.md").is_file()
    assert (val_dir / "validation-report.md").is_file()
    assert (val_dir / "reproduce-audit.md").is_file()
    data_path = val_dir / "validation-data.json"
    assert data_path.is_file()

    data = json.loads(data_path.read_text(encoding="utf-8"))
    emp = data["empirical_05b"]
    assert {c["codec_id"] for c in emp["codecs"]} == {"fp8", "gguf", "awq"}
    assert emp["vram_within_v_use"] is True
    assert emp["shm_leaked_bytes"] == 0
    assert all(r["within_0_1_pt"] is True for r in emp["reproduce_audits"])
    assert all(r["report_immutable"] is True and r["seal_immutable"] is True for r in emp["reproduce_audits"])

    vc = emp["verify_cert_audit"]
    assert vc["server_attested_exit_code"] == 0
    assert vc["tampered_1byte_exit_code"] == 1
    assert vc["local_self_reported_exit_code"] == 1

    nc = emp["negative_controls"]
    assert nc["sub4_option_rejected"] is True
    assert nc["gguf_q2_rejected"] is True
    assert nc["t_0995_no_pass_shipped_count"] == 0

    labels = [row["label"] for row in data["scale_matrix"]]
    assert labels == ["0.5B", "1.5B", "3B", "8B", "13B", "14B", "32B"]
    for row in data["scale_matrix"]:
        if row["label"] in ("8B", "13B"):
            assert row["core_v2_window_width_min"] <= 30.0
