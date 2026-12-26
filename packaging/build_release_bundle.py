"""Deterministic --onedir release & LGPL-3.0 Qt/PySide6 source archive bundler (§7.2, §8)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
import posixpath
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from quantlab_core.licenses import LGPL3_QT_NOTICE_TEXT
from quantlab_core.report import DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX

REPO_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_SECRET_PATTERNS = (
    "ghp_",
    "github_pat_",
    "GH_PAT",
    "GITHUB_PAT",
)

_FORBIDDEN_PUBKEYS_HEX = frozenset(
    {
        DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX.lower(),
        "00" * 32,
        "11" * 32,
        "22" * 32,
        "33" * 32,
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _scan_client_sources_for_forbidden_tokens(client_src: Path) -> None:
    for py in sorted(client_src.rglob("*.py")):
        text = py.read_text(encoding="utf-8")
        for pat in _FORBIDDEN_SECRET_PATTERNS:
            if pat in text:
                raise ValueError(f"Forbidden token pattern {pat!r} found in {py}")


def validate_pubkeys_config(pubkeys_json: Path) -> dict[str, Any]:
    """Validate 3 distinct production Ed25519 public keys, rejecting RFC 8032 & placeholders."""
    raw = json.loads(pubkeys_json.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("pubkeys_json must contain a JSON object")

    keys: dict[str, str] = {}
    for field in (
        "license_pubkey_hex",
        "report_attestation_pubkey_hex",
        "release_signing_pubkey_hex",
    ):
        val = str(raw.get(field, "")).strip().lower()
        if len(val) != 64 or val in _FORBIDDEN_PUBKEYS_HEX:
            raise ValueError(
                f"Invalid or placeholder Ed25519 public key for {field!r} in {pubkeys_json}"
            )
        try:
            Ed25519PublicKey.from_public_bytes(bytes.fromhex(val))
        except ValueError as exc:
            raise ValueError(f"Malformed Ed25519 public key for {field!r}: {exc}") from exc
        keys[field] = val

    if len(set(keys.values())) != 3:
        raise ValueError("All 3 purpose-bound Ed25519 public keys must be distinct (§8)")

    report_pub_bytes = bytes.fromhex(keys["report_attestation_pubkey_hex"])
    default_kid = f"ql-report-{hashlib.sha256(report_pub_bytes).hexdigest()[:12]}"
    out: dict[str, Any] = {
        "configured": True,
        "license_pubkey_hex": keys["license_pubkey_hex"],
        "report_attestation_pubkey_hex": keys["report_attestation_pubkey_hex"],
        "release_signing_pubkey_hex": keys["release_signing_pubkey_hex"],
        "report_key_id": str(raw.get("report_key_id") or default_kid),
    }
    worker_img = str(raw.get("worker_image", "")).strip()
    if worker_img:
        out["worker_image"] = worker_img
    gpucheck_img = str(raw.get("gpucheck_image", "")).strip()
    if gpucheck_img:
        out["gpucheck_image"] = gpucheck_img
    return out


def _parse_self_test_payload(
    out_file: Path,
    stdout: str,
    stderr: str,
) -> dict[str, Any]:
    """Parse JSON written by ``quantlab-client --self-test --self-test-out``."""
    if out_file.is_file():
        raw_file = out_file.read_text(encoding="utf-8").strip()
        if raw_file:
            parsed = json.loads(raw_file)
            if isinstance(parsed, dict):
                return parsed
            raise RuntimeError(f"Frozen binary --self-test output was not a JSON object: {parsed!r}")

    text = stdout.strip()
    if text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            decoder = json.JSONDecoder()
            idx = 0
            last_obj: dict[str, Any] | None = None
            while idx < len(text):
                brace = text.find("{", idx)
                if brace < 0:
                    break
                try:
                    candidate, end = decoder.raw_decode(text, brace)
                except json.JSONDecodeError:
                    idx = brace + 1
                    continue
                if isinstance(candidate, dict):
                    last_obj = candidate
                idx = end
            if last_obj is not None:
                return last_obj

    raise RuntimeError(
        "Frozen binary --self-test did not produce valid JSON output. "
        f"stdout={stdout!r} stderr={stderr!r}"
    )


def _detect_lgpl_component_metadata() -> dict[str, Any]:
    versions: dict[str, str] = {}
    for pkg in ("PySide6", "PySide6_Essentials", "PySide6_Addons", "shiboken6"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    pyside_ver = versions.get("PySide6", "6.8.0")
    qt_ver = pyside_ver
    try:
        from PySide6 import QtCore  # type: ignore[import-not-found]

        detected_qt = str(QtCore.qVersion()).strip()
        if detected_qt:
            qt_ver = detected_qt
    except (ImportError, AttributeError, RuntimeError):
        qt_ver = pyside_ver

    qt_parts = qt_ver.split(".")
    qt_minor = f"{qt_parts[0]}.{qt_parts[1]}" if len(qt_parts) >= 2 else "6.8"
    pyside_urls = [
        (
            f"https://download.qt.io/official_releases/QtForPython/pyside6/"
            f"PySide6-{pyside_ver}-src/pyside-setup-everywhere-src-{pyside_ver}.tar.xz"
        ),
        (
            f"https://download.qt.io/archive/QtForPython/pyside6/"
            f"PySide6-{pyside_ver}-src/pyside-setup-everywhere-src-{pyside_ver}.tar.xz"
        ),
    ]
    qt_urls = [
        (
            f"https://download.qt.io/official_releases/qt/{qt_minor}/{qt_ver}/submodules/"
            f"qtbase-everywhere-src-{qt_ver}.tar.xz"
        ),
        (
            f"https://download.qt.io/archive/qt/{qt_minor}/{qt_ver}/submodules/"
            f"qtbase-everywhere-src-{qt_ver}.tar.xz"
        ),
    ]
    return {
        "license": "LGPL-3.0-only",
        "linking_mode": "dynamic (--onedir)",
        "installed_packages": versions,
        "qt6_version": qt_ver,
        "upstream_source_archive_url": pyside_urls[0],
        "upstream_pyside_source_archive_urls": pyside_urls,
        "upstream_qt_source_archive_url": qt_urls[0],
        "upstream_qt_source_archive_urls": qt_urls,
        "upstream_git_tag": f"v{pyside_ver}",
        "upstream_git_repo": "https://code.qt.io/pyside/pyside-setup.git",
        "upstream_qt_git_repo": "https://code.qt.io/qt/qtbase.git",
    }


_ALLOWED_LGPL_HOSTS: frozenset[str] = frozenset({"download.qt.io"})


def _download_first_available(urls: list[str], dest_dir: Path, *, timeout_s: float = 120.0) -> Path:
    last_exc: Exception | None = None
    for url in urls:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or (parsed.hostname or "").lower() not in _ALLOWED_LGPL_HOSTS:
            raise ValueError(f"Refusing to fetch LGPL source from untrusted URL: {url!r}")
        fname = posixpath.basename(parsed.path)
        if not fname or fname in (".", "..") or "/" in fname or "\\" in fname:
            raise ValueError(f"Unsafe LGPL archive filename in URL: {url!r}")
        dl_dest = dest_dir / fname
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as resp, dl_dest.open("wb") as fh:
                shutil.copyfileobj(resp, fh, length=1024 * 1024)
            return dl_dest
        except Exception as exc:  # noqa: BLE001 - try archive mirror URL on 404/network fallback
            last_exc = exc
            dl_dest.unlink(missing_ok=True)
    assert last_exc is not None
    raise last_exc


def _authenticode_sign_file(target: Path, *, sign_cmd: str | None = None) -> None:
    """Sign a Windows PE binary/installer using explicit argv (no shlex corruption or secret echo)."""
    if not target.is_file():
        return
    signtool = os.environ.get("QUANTLAB_SIGNTOOL_PATH", "").strip()
    pfx_path = os.environ.get("QUANTLAB_SIGN_PFX_PATH", "").strip()
    pfx_pass = os.environ.get("QUANTLAB_SIGN_PFX_PASSWORD", "")
    if signtool and pfx_path and pfx_pass:
        subprocess.run(
            [
                signtool,
                "sign",
                "/fd",
                "SHA256",
                "/tr",
                "http://timestamp.digicert.com",
                "/td",
                "SHA256",
                "/f",
                pfx_path,
                "/p",
                pfx_pass,
                str(target),
            ],
            check=True,
        )
        return
    eff_sign = (sign_cmd or os.environ.get("QUANTLAB_WINDOWS_SIGN_CMD", "")).strip()
    if eff_sign:
        cmd_parts = [*shlex.split(eff_sign, posix=(os.name != "nt")), str(target)]
        subprocess.run(cmd_parts, check=True)


def build_release_bundle(
    *,
    version: str,
    output_dir: Path,
    worker_image_digest: str,
    signing_key_hex: str | None = None,
    stage_client_files: bool = True,
    compile_binary: bool = False,
    pubkeys_json: Path | None = None,
    pyside_source_archive: Path | None = None,
    qt_source_archive: Path | None = None,
    fetch_lgpl_sources: bool = False,
    sign_cmd: str | None = None,
    build_installer: bool = False,
    platform_tag: str | None = None,
    run_self_test: bool = False,
) -> dict[str, Any]:
    """Build --onedir client zip, LGPL-3.0 Qt/PySide6 source tarball, and signed manifest.json."""
    norm_version = version.strip().lstrip("v")
    output_dir.mkdir(parents=True, exist_ok=True)

    client_src = REPO_ROOT / "apps" / "client" / "src" / "quantlab_client"
    _scan_client_sources_for_forbidden_tokens(client_src)

    stamped_pubkeys: dict[str, Any] | None = None
    if pubkeys_json is not None:
        stamped_pubkeys = validate_pubkeys_config(pubkeys_json)

    onedir_name = f"quantlab-client-{norm_version}-onedir"
    onedir_path = output_dir / onedir_name
    if onedir_path.exists():
        shutil.rmtree(onedir_path)
    onedir_path.mkdir(parents=True, exist_ok=True)

    if compile_binary:
        pyi_tmp = output_dir / ".pyinstaller_tmp"
        if pyi_tmp.exists():
            shutil.rmtree(pyi_tmp)
        pyi_dist = pyi_tmp / "dist"
        pyi_work = pyi_tmp / "work"
        pyi_tmp.mkdir(parents=True, exist_ok=True)
        try:
            env = dict(os.environ)
            staged_ver_path = (pyi_tmp / "build_version.txt").resolve()
            staged_ver_path.write_text(f"{norm_version}\n", encoding="utf-8")
            env["QUANTLAB_BUILD_VERSION_FILE"] = str(staged_ver_path)
            if stamped_pubkeys is not None:
                staged_pub_path = (pyi_tmp / "embedded_pubkeys.json").resolve()
                staged_pub_path.write_text(
                    json.dumps(stamped_pubkeys, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                env["QUANTLAB_EMBEDDED_PUBKEYS_JSON"] = str(staged_pub_path)

            spec_path = REPO_ROOT / "packaging" / "quantlab_client.spec"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "PyInstaller",
                    "--noconfirm",
                    "--clean",
                    "--distpath",
                    str(pyi_dist),
                    "--workpath",
                    str(pyi_work),
                    str(spec_path),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                check=True,
            )
            compiled_dir = pyi_dist / "quantlab-client"
            if not compiled_dir.is_dir():
                raise RuntimeError(f"PyInstaller output missing at {compiled_dir}")
            shutil.copytree(compiled_dir, onedir_path, dirs_exist_ok=True)
        finally:
            shutil.rmtree(pyi_tmp, ignore_errors=True)

        # Verify LGPL-3.0 dynamic Qt6 shared libraries exist separately in --onedir
        qt_shared = [
            p
            for p in onedir_path.rglob("*")
            if p.is_file()
            and ("Qt6Core" in p.name or "libQt6Core" in p.name)
            and p.suffix.lower() in (".dll", ".so", ".dylib")
        ]
        if not qt_shared:
            qt_shared = [
                p for p in onedir_path.rglob("*Qt6Core*") if p.is_file()
            ]
        if not qt_shared:
            raise RuntimeError(
                "LGPL-3.0 check failed: Qt6Core shared library not found dynamically in --onedir bundle"
            )

        exe_file = onedir_path / ("quantlab-client.exe" if os.name == "nt" else "quantlab-client")
        if run_self_test and exe_file.is_file():
            st_env = dict(os.environ)
            st_env.setdefault("QT_QPA_PLATFORM", "offscreen")
            with tempfile.TemporaryDirectory(prefix="quantlab-selftest-") as st_tmp:
                st_out = Path(st_tmp) / "self_test.json"
                st_proc = subprocess.run(
                    [str(exe_file), "--self-test", "--self-test-out", str(st_out)],
                    capture_output=True,
                    text=True,
                    env=st_env,
                    timeout=60.0,
                    check=True,
                )
                st_payload = _parse_self_test_payload(st_out, st_proc.stdout, st_proc.stderr)
            if not (st_payload.get("ok") is True and st_payload.get("frozen") is True):
                raise RuntimeError(f"Frozen binary --self-test failed: {st_payload}")
        _authenticode_sign_file(exe_file, sign_cmd=sign_cmd)
    elif stage_client_files:
        app_dir = onedir_path / "quantlab_client"
        app_dir.mkdir(parents=True, exist_ok=True)
        for py in sorted(client_src.rglob("*.py")):
            rel = py.relative_to(client_src)
            dst = app_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(py.read_text(encoding="utf-8"), encoding="utf-8")
        services_dst = app_dir / "services" / "embedded_pubkeys.json"
        services_dst.parent.mkdir(parents=True, exist_ok=True)
        if stamped_pubkeys is not None:
            services_dst.write_text(
                json.dumps(stamped_pubkeys, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        else:
            default_pub = client_src / "services" / "embedded_pubkeys.json"
            if default_pub.is_file():
                services_dst.write_text(default_pub.read_text(encoding="utf-8"), encoding="utf-8")

    license_src = REPO_ROOT / "LICENSE"
    notice_src = REPO_ROOT / "NOTICE"
    if license_src.is_file():
        (onedir_path / "LICENSE").write_text(
            license_src.read_text(encoding="utf-8"), encoding="utf-8"
        )
    if notice_src.is_file():
        (onedir_path / "NOTICE").write_text(
            notice_src.read_text(encoding="utf-8"), encoding="utf-8"
        )
    (onedir_path / "THIRD_PARTY_LGPL_QT.txt").write_text(LGPL3_QT_NOTICE_TEXT, encoding="utf-8")

    installer_path: Path | None = None
    if build_installer and compile_binary:
        dist_alias = REPO_ROOT / "dist" / "quantlab-client"
        dist_alias.parent.mkdir(parents=True, exist_ok=True)
        if dist_alias.exists():
            shutil.rmtree(dist_alias)
        shutil.copytree(onedir_path, dist_alias)
        try:
            if os.name == "nt":
                iscc = shutil.which("iscc")
                if not iscc:
                    raise RuntimeError(
                        "Inno Setup compiler (iscc) not found in PATH while --build-installer was requested"
                    )
                subprocess.run(
                    [
                        iscc,
                        f"/DMyAppVersion={norm_version}",
                        f"/O{output_dir}",
                        str(REPO_ROOT / "packaging" / "windows" / "quantlab.iss"),
                    ],
                    check=True,
                )
                cand_inst = output_dir / f"quantlab-setup-{norm_version}.exe"
                if not cand_inst.is_file():
                    raise RuntimeError(f"Expected Inno Setup installer missing at {cand_inst}")
                _authenticode_sign_file(cand_inst, sign_cmd=sign_cmd)
                installer_path = cand_inst
            else:
                subprocess.run(
                    ["bash", str(REPO_ROOT / "packaging" / "linux" / "build_tarball.sh"), norm_version],
                    check=True,
                )
                cand_tar = REPO_ROOT / "dist" / f"quantlab-client-{norm_version}-linux-x86_64.tar.gz"
                if cand_tar.is_file():
                    installer_path = output_dir / cand_tar.name
                    shutil.copy2(cand_tar, installer_path)
        finally:
            shutil.rmtree(dist_alias, ignore_errors=True)

    norm_plat = (platform_tag or "").strip().lower()
    asset_name = (
        f"quantlab-client-{norm_version}-{norm_plat}.zip"
        if norm_plat
        else f"quantlab-client-{norm_version}.zip"
    )
    asset_path = output_dir / asset_name
    with zipfile.ZipFile(asset_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(onedir_path.rglob("*")):
            if fp.is_file():
                arcname = f"{onedir_name}/{fp.relative_to(onedir_path).as_posix()}"
                zf.write(fp, arcname=arcname)

    lgpl_meta = _detect_lgpl_component_metadata()
    lgpl_tar_name = f"lgpl-qt-pyside6-sources-{norm_version}.tar.gz"
    lgpl_tar_path = output_dir / lgpl_tar_name
    prefix = f"lgpl-qt-pyside6-sources-{norm_version}"
    with tempfile.TemporaryDirectory(prefix="quantlab-lgpl-src-", dir=str(output_dir)) as lgpl_tmp_str:
        lgpl_tmp = Path(lgpl_tmp_str)
        if fetch_lgpl_sources and pyside_source_archive is None:
            pyside_source_archive = _download_first_available(
                list(lgpl_meta["upstream_pyside_source_archive_urls"]), lgpl_tmp
            )
        if fetch_lgpl_sources and qt_source_archive is None:
            qt_source_archive = _download_first_available(
                list(lgpl_meta["upstream_qt_source_archive_urls"]), lgpl_tmp
            )

        with tarfile.open(lgpl_tar_path, "w:gz") as tf:
            notice_bytes = LGPL3_QT_NOTICE_TEXT.encode("utf-8")
            ti = tarfile.TarInfo(name=f"{prefix}/README_LGPL3.txt")
            ti.size = len(notice_bytes)
            tf.addfile(ti, io.BytesIO(notice_bytes))

            relink_notes = (
                b"QuantLab Desktop Client uses --onedir distribution to preserve dynamic linking\n"
                b"against Qt6 / PySide6 shared libraries under LGPL-3.0.\n"
                b"Users may replace Qt6Core/Qt6Gui/Qt6Widgets shared libraries in _internal/PySide6/\n"
                b"with compatible modified builds compiled from the corresponding Qt/PySide6 sources.\n"
            )
            ti2 = tarfile.TarInfo(name=f"{prefix}/RELINKING.txt")
            ti2.size = len(relink_notes)
            tf.addfile(ti2, io.BytesIO(relink_notes))

            meta_bytes = (json.dumps(lgpl_meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
            ti3 = tarfile.TarInfo(name=f"{prefix}/LGPL_COMPONENT_VERSIONS.json")
            ti3.size = len(meta_bytes)
            tf.addfile(ti3, io.BytesIO(meta_bytes))

            for src_arc in (pyside_source_archive, qt_source_archive):
                if src_arc is not None and src_arc.is_file():
                    tf.add(
                        src_arc,
                        arcname=f"{prefix}/sources/{src_arc.name}",
                    )

    asset_bytes = asset_path.stat().st_size
    asset_sha256 = _sha256_file(asset_path)

    manifest: dict[str, Any] = {
        "version": norm_version,
        "asset_name": asset_name,
        "asset_bytes": int(asset_bytes),
        "asset_sha256": asset_sha256,
        "worker_image_digest": worker_image_digest,
    }
    if signing_key_hex:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(signing_key_hex.strip()))
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest["ed25519_sig"] = priv.sign(canonical).hex()

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    result: dict[str, Any] = {
        "version": norm_version,
        "onedir_path": str(onedir_path),
        "asset_path": str(asset_path),
        "lgpl_tar_path": str(lgpl_tar_path),
        "manifest_path": str(manifest_path),
        "manifest": manifest,
    }
    if installer_path is not None:
        result["installer_path"] = str(installer_path)
    return result


def _detect_latest_git_tag() -> str:
    try:
        proc = subprocess.run(
            ["git", "tag", "-l", "--sort=-v:refname"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                tag = line.strip().lstrip("v")
                if tag:
                    return tag
    except (OSError, subprocess.SubprocessError):
        pass
    return "0.1.0"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build QuantLab desktop release bundle")
    parser.add_argument("--version", default=None)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "dist")
    parser.add_argument("--worker-image-digest", required=True)
    parser.add_argument("--signing-key-hex", default=None)
    parser.add_argument("--compile-binary", action="store_true", default=False)
    parser.add_argument("--pubkeys-json", type=Path, default=None)
    parser.add_argument("--pyside-source-archive", type=Path, default=None)
    parser.add_argument("--qt-source-archive", type=Path, default=None)
    parser.add_argument("--fetch-lgpl-sources", action="store_true", default=False)
    parser.add_argument("--sign-cmd", default=None)
    parser.add_argument("--build-installer", action="store_true", default=False)
    parser.add_argument("--platform", default=None, help="Optional platform suffix (windows-x64 / linux-x64)")
    parser.add_argument("--self-test", action="store_true", default=False, help="Run frozen --self-test before zipping")
    args = parser.parse_args(argv)
    eff_version = args.version or _detect_latest_git_tag()
    res = build_release_bundle(
        version=eff_version,
        output_dir=args.out,
        worker_image_digest=args.worker_image_digest,
        signing_key_hex=args.signing_key_hex,
        compile_binary=args.compile_binary,
        pubkeys_json=args.pubkeys_json,
        pyside_source_archive=args.pyside_source_archive,
        qt_source_archive=args.qt_source_archive,
        fetch_lgpl_sources=args.fetch_lgpl_sources,
        sign_cmd=args.sign_cmd,
        build_installer=args.build_installer,
        platform_tag=args.platform,
        run_self_test=args.self_test,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
