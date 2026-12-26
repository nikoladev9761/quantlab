"""Wave 4 (L-Q7 & L-S5 bundler) unit tests: CI formal-model gate, docker pareto isolation, dual LGPL source mirror."""

from __future__ import annotations

import importlib.util
import json
import tarfile
from pathlib import Path
from unittest.mock import patch


def _load_bundler():
    p = Path(__file__).resolve().parents[2] / "packaging" / "build_release_bundle.py"
    spec = importlib.util.spec_from_file_location("quantlab_build_release_bundle", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ci_yml_runs_formal_model_check_on_prs_and_pushes() -> None:
    ci_yml = (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    assert "formal-model-check:" in ci_yml
    assert "github.event_name == 'push'" not in ci_yml
    assert "tests/unit/test_m5_models.py" in ci_yml


def test_docker_public_yml_enforces_pareto_isolation_before_push() -> None:
    yml = (
        Path(__file__).resolve().parents[2] / ".github" / "workflows" / "docker-public.yml"
    ).read_text(encoding="utf-8")
    assert "Verify quantlab-worker (C4a) zero quantlab_pareto* isolation" in yml
    assert "Verify quantlab-worker-vllm (C4b) zero quantlab_pareto* isolation" in yml
    assert "quantlab_pareto_core" in yml
    assert yml.index("Verify quantlab-worker (C4a)") < yml.index("Push verified quantlab-worker (C4a)")
    assert yml.index("Verify quantlab-worker-vllm (C4b)") < yml.index("Push verified quantlab-worker-vllm (C4b)")


def test_build_release_bundle_mirrors_both_pyside6_and_qt6_lgpl_sources(tmp_path: Path) -> None:
    """When --fetch-lgpl-sources is enabled, both PySide6 and Qt6 source archives are mirrored."""
    import io

    downloaded_urls: list[str] = []

    def _fake_urlopen(url: str, timeout: float = 120.0):
        assert timeout > 0
        downloaded_urls.append(str(url))
        return io.BytesIO(f"archive-content-for:{Path(url).name}".encode())

    bundler = _load_bundler()
    with patch.object(bundler.urllib.request, "urlopen", side_effect=_fake_urlopen):
        res = bundler.build_release_bundle(
            version="0.2.0",
            output_dir=tmp_path / "dist",
            worker_image_digest="sha256:" + ("a" * 64),
            stage_client_files=False,
            compile_binary=False,
            fetch_lgpl_sources=True,
        )

    assert len(downloaded_urls) == 2
    assert any("pyside-setup-everywhere-src" in u for u in downloaded_urls)
    assert any("qtbase-everywhere-src" in u for u in downloaded_urls)

    lgpl_tar = Path(res["lgpl_tar_path"])
    assert lgpl_tar.is_file()
    with tarfile.open(lgpl_tar, "r:gz") as tf:
        names = tf.getnames()
        meta_member = next(n for n in names if n.endswith("LGPL_COMPONENT_VERSIONS.json"))
        meta_file = tf.extractfile(meta_member)
        assert meta_file is not None
        meta = json.loads(meta_file.read().decode("utf-8"))

    assert any("sources/pyside-setup-everywhere-src-" in n for n in names)
    assert any("sources/qtbase-everywhere-src-" in n for n in names)
    assert "upstream_qt_source_archive_url" in meta
    assert "qt6_version" in meta


def test_docker_public_yml_uses_explicit_dash_c_and_positive_imports() -> None:
    """Audit P0-1: docker-public.yml never uses stdin heredoc without -i and asserts positive imports."""
    yml = (
        Path(__file__).resolve().parents[2] / ".github" / "workflows" / "docker-public.yml"
    ).read_text(encoding="utf-8")
    assert "- <<'PY'" not in yml
    assert "ISOLATION_GATE_PASS:C4a:" in yml
    assert "ISOLATION_GATE_PASS:C4b_main:" in yml
    assert "ISOLATION_GATE_PASS:C4b_vllm:" in yml
    assert "import importlib.util, sys, quantlab_core, quantlab_engine" in yml
    assert "import importlib.util, sys, vllm" in yml


def test_build_release_bundle_rejects_untrusted_lgpl_url(tmp_path: Path) -> None:
    """Audit P1-6: _download_first_available rejects non-HTTPS or non-download.qt.io URLs."""
    import pytest

    bundler = _load_bundler()
    with pytest.raises(ValueError, match="untrusted URL"):
        bundler._download_first_available(["file:///etc/passwd"], tmp_path)
    with pytest.raises(ValueError, match="untrusted URL"):
        bundler._download_first_available(["https://evil.example/qt.tar.xz"], tmp_path)


def test_client_426_update_required_state_allows_updater_and_license_entitlement_verify() -> None:
    """Audit L-Q3 & P1-4: 426 enters update_required (not offline) and license entitlement verifies offline."""
    import hashlib
    import time

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from quantlab_client.services.key_client import verify_license_entitlement_offline

    priv = Ed25519PrivateKey.generate()
    pub_bytes = priv.public_key().public_bytes_raw()
    pub_hex = pub_bytes.hex()
    kid = f"ql-license-{hashlib.sha256(pub_bytes).hexdigest()[:12]}"
    now = int(time.time())
    payload = {"key_id": "key_1", "tier": "pro", "issued_at": now, "expires_at": now + 3600}
    canonical = json.dumps(
        {"domain": "quantlab-license-v1", "signing_key_id": kid, **payload},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    ent = {
        "payload": payload,
        "alg": "Ed25519",
        "key_id": kid,
        "sig": priv.sign(canonical).hex(),
    }
    ok, _ = verify_license_entitlement_offline(ent, pubkey_hex=pub_hex, now_s=now + 10)
    assert ok is True
    # Missing key_id must fail closed
    ok_no_kid, _ = verify_license_entitlement_offline({**ent, "key_id": ""}, pubkey_hex=pub_hex, now_s=now + 10)
    assert ok_no_kid is False

    # Verify ApiKeyPanel emits update_required on 426 and MainWindow keeps updater enabled
    api_key_src = (
        Path(__file__).resolve().parents[2]
        / "apps"
        / "client"
        / "src"
        / "quantlab_client"
        / "ui"
        / "api_key_section.py"
    ).read_text(encoding="utf-8")
    assert '"update_required"' in api_key_src
    mw_src = (
        Path(__file__).resolve().parents[2]
        / "apps"
        / "client"
        / "src"
        / "quantlab_client"
        / "ui"
        / "main_window.py"
    ).read_text(encoding="utf-8")
    assert 'elif state == "update_required":' in mw_src
