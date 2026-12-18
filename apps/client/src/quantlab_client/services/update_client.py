"""API-key-gated private release updater with Ed25519 + SHA-256 + anti-downgrade + self-relaunch (§7.2, §8)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from quantlab_client.services.key_client import (
    RELEASE_SIGNING_PUBKEY_HEX,
    get_trusted_pubkey_hex,
)

DEFAULT_API_BASE_URL = os.environ.get("QUANTLAB_API_URL", "https://api.quantlab.example")
DEFAULT_DL_BASE_URL = os.environ.get("QUANTLAB_DL_URL", "https://dl.quantlab.example")

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")

UpdateCheckStatus = Literal["available", "up_to_date", "no_key", "auth_error", "tamper", "offline"]


@dataclass(frozen=True)
class ReleaseManifest:
    version: str
    asset_name: str
    asset_bytes: int
    asset_sha256: str
    worker_image_digest: str
    ed25519_sig: str


@dataclass(frozen=True)
class UpdateCheckResult:
    status: UpdateCheckStatus
    manifest: ReleaseManifest | None = None
    detail: str = ""
    status_code: int = 0


def parse_semver(version: str) -> tuple[int, int, int]:
    m = _SEMVER_RE.match(version.strip())
    if not m:
        raise ValueError(f"Invalid semantic version: {version!r}")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def is_strictly_newer(new_version: str, current_version: str) -> bool:
    """Enforce monotonic anti-downgrade check: semver(new) > semver(current)."""
    return parse_semver(new_version) > parse_semver(current_version)


def canonical_manifest_bytes(manifest: ReleaseManifest) -> bytes:
    payload = {
        "version": manifest.version,
        "asset_name": manifest.asset_name,
        "asset_bytes": manifest.asset_bytes,
        "asset_sha256": manifest.asset_sha256,
        "worker_image_digest": manifest.worker_image_digest,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def verify_release_manifest(
    manifest: ReleaseManifest,
    *,
    current_version: str,
    pubkey_hex: str | None = None,
) -> tuple[bool, str]:
    """Verify Ed25519 signature over canonical manifest AND strict semver > current."""
    _ = RELEASE_SIGNING_PUBKEY_HEX
    if not is_strictly_newer(manifest.version, current_version):
        return False, f"Anti-downgrade blocked: {manifest.version} <= {current_version}"

    effective_pubkey = pubkey_hex if pubkey_hex is not None else get_trusted_pubkey_hex("release")
    if not effective_pubkey:
        return False, "Production release signing public key is not configured"

    try:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(effective_pubkey))
        sig_bytes = bytes.fromhex(manifest.ed25519_sig)
        pub.verify(sig_bytes, canonical_manifest_bytes(manifest))
        return True, "Verified"
    except (ValueError, InvalidSignature) as exc:
        return False, f"Ed25519 signature verification failed: {exc}"


def verify_downloaded_sha256(file_path: Path, expected_sha256: str) -> bool:
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower() == expected_sha256.lower()


def current_platform_id() -> str:
    """Return canonical release platform identifier ('windows-x64' or 'linux-x64')."""
    if os.name == "nt" or sys.platform.startswith("win"):
        return "windows-x64"
    return "linux-x64"


def fetch_latest_manifest(
    api_base_url: str,
    api_key: str,
    *,
    timeout_s: float = 10.0,
    platform: str | None = None,
) -> ReleaseManifest:
    """Query GET /v1/updates/latest requiring active Bearer API key (401 if revoked)."""
    url = api_base_url.rstrip("/") + "/v1/updates/latest"
    if platform:
        url = f"{url}?platform={platform}"
    resp = httpx.get(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout_s,
    )
    resp.raise_for_status()
    raw: dict[str, Any] = resp.json()
    return ReleaseManifest(
        version=str(raw["version"]),
        asset_name=str(raw["asset_name"]),
        asset_bytes=int(raw["asset_bytes"]),
        asset_sha256=str(raw["asset_sha256"]),
        worker_image_digest=str(raw["worker_image_digest"]),
        ed25519_sig=str(raw["ed25519_sig"]),
    )


def check_for_update(
    api_base_url: str,
    api_key: str | None,
    *,
    current_version: str,
    pubkey_hex: str | None = None,
    timeout_s: float = 8.0,
    platform: str | None = None,
) -> UpdateCheckResult:
    """Perform key-gated release check with Ed25519 signature and anti-downgrade verification."""
    if not api_key or not api_key.strip():
        return UpdateCheckResult(status="no_key", detail="No API key configured.")

    eff_plat = platform if platform is not None else current_platform_id()
    try:
        manifest = fetch_latest_manifest(
            api_base_url, api_key.strip(), timeout_s=timeout_s, platform=eff_plat
        )
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code in (401, 403, 426):
            return UpdateCheckResult(
                status="auth_error",
                status_code=code,
                detail=f"HTTP {code}: {exc.response.text[:200]}",
            )
        if code == 404:
            return UpdateCheckResult(
                status="up_to_date",
                status_code=404,
                detail="No newer releases published yet.",
            )
        return UpdateCheckResult(
            status="offline",
            status_code=code,
            detail=f"Update server returned HTTP {code}.",
        )
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        return UpdateCheckResult(status="offline", detail=str(exc))

    try:
        cur_tuple = parse_semver(current_version)
        new_tuple = parse_semver(manifest.version)
    except ValueError as exc:
        return UpdateCheckResult(status="tamper", manifest=manifest, detail=str(exc))

    if new_tuple == cur_tuple:
        return UpdateCheckResult(status="up_to_date", manifest=manifest, detail="Up to date")

    if new_tuple < cur_tuple:
        return UpdateCheckResult(
            status="tamper",
            manifest=manifest,
            detail=f"[FAIL] Anti-downgrade guard: semver({manifest.version}) < current({current_version})",
        )

    ok, reason = verify_release_manifest(
        manifest, current_version=current_version, pubkey_hex=pubkey_hex
    )
    if not ok:
        return UpdateCheckResult(status="tamper", manifest=manifest, detail=f"[FAIL] {reason}")

    return UpdateCheckResult(status="available", manifest=manifest, detail="Verified release available")


def download_verified_update(
    dl_base_url: str,
    api_key: str,
    manifest: ReleaseManifest,
    dest_dir: Path,
    *,
    current_version: str,
    pubkey_hex: str | None = None,
    timeout_s: float = 120.0,
    progress_cb: Callable[[int, int], None] | None = None,
    platform: str | None = None,
) -> Path:
    """Download metered update from quantlab-dl and enforce Ed25519 + SHA-256 + anti-downgrade."""
    if not api_key or not api_key.strip():
        raise ValueError("API key is required to download updates")
    ok, reason = verify_release_manifest(
        manifest, current_version=current_version, pubkey_hex=pubkey_hex
    )
    if not ok:
        raise ValueError(reason)

    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(manifest.asset_name).name
    if not safe_name or safe_name in (".", ".."):
        raise ValueError(f"Unsafe update asset name: {manifest.asset_name!r}")
    part_path = dest_dir / f"{safe_name}.part"
    final_path = dest_dir / safe_name
    url = f"{dl_base_url.rstrip('/')}/v1/updates/{manifest.version}/download"
    eff_plat = platform if platform is not None else current_platform_id()
    params = {"platform": eff_plat} if eff_plat else None

    try:
        downloaded = 0
        total_expected = max(0, int(manifest.asset_bytes))
        with httpx.stream(
            "GET",
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            params=params,
            timeout=timeout_s,
        ) as resp:
            resp.raise_for_status()
            if total_expected == 0:
                hdr_len = resp.headers.get("content-length")
                if hdr_len and hdr_len.isdigit():
                    total_expected = int(hdr_len)
            with part_path.open("wb") as fh:
                for chunk in resp.iter_bytes(256 * 1024):
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(downloaded, total_expected)
        if not verify_downloaded_sha256(part_path, manifest.asset_sha256):
            raise ValueError("Downloaded update asset SHA-256 mismatch")
        part_path.replace(final_path)
        return final_path
    finally:
        part_path.unlink(missing_ok=True)


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> Path:
    """Extract release zip safely (preventing zip-slip) and locate the --onedir payload root."""
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = extract_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (extract_dir / member.filename).resolve()
            if root_resolved != member_path and root_resolved not in member_path.parents:
                raise ValueError(f"Unsafe path in update archive: {member.filename!r}")
        zf.extractall(extract_dir)

    exe_name = "quantlab-client.exe" if os.name == "nt" else "quantlab-client"
    matches = [p for p in extract_dir.rglob(exe_name) if p.is_file()]
    if matches:
        return matches[0].parent

    top_entries = list(extract_dir.iterdir())
    if len(top_entries) == 1 and top_entries[0].is_dir():
        return top_entries[0]
    return extract_dir


def _ps_single_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def apply_verified_update_and_relaunch(
    asset_path: Path,
    *,
    current_pid: int | None = None,
    install_dir: Path | None = None,
    executable_path: Path | None = None,
    launch_helper: bool = True,
) -> Path:
    """Apply a verified installer (.exe) or --onedir (.zip) update and relaunch the app.

    Returns the launched installer path or generated helper script path.
    Caller should exit the Qt application right after this returns when launch_helper=True.
    """
    if not asset_path.is_file():
        raise FileNotFoundError(f"Verified update asset not found: {asset_path}")

    pid = int(current_pid if current_pid is not None else os.getpid())
    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    detached = getattr(subprocess, "DETACHED_PROCESS", 0) if os.name == "nt" else 0
    flags = no_win | detached

    # Case A: Windows Inno Setup installer (.exe)
    if asset_path.suffix.lower() == ".exe":
        if launch_helper:
            subprocess.Popen(
                [str(asset_path), "/SILENT", "/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"],
                close_fds=True,
                creationflags=flags,
            )
        return asset_path

    # Case B: --onedir release archive (.zip)
    if asset_path.suffix.lower() != ".zip":
        raise ValueError(f"Unsupported update asset format: {asset_path.name}")

    is_frozen = bool(getattr(sys, "frozen", False))
    if install_dir is None:
        if not is_frozen:
            raise RuntimeError(
                "In-place binary self-update requires a packaged executable. "
                "When running from source, update your checkout via Git."
            )
        install_dir = Path(sys.executable).resolve().parent

    exe_name = "quantlab-client.exe" if os.name == "nt" else "quantlab-client"
    target_exe = executable_path or (install_dir / exe_name)

    staging_root = Path(tempfile.mkdtemp(prefix="quantlab-apply-"))
    staged_app_dir = _safe_extract_zip(asset_path, staging_root / "extracted")
    backup_dir = install_dir.with_name(f"{install_dir.name}.bak-{pid}")

    if os.name == "nt":
        helper_path = staging_root / "apply_update.ps1"
        ps_script = (
            "$ErrorActionPreference = 'Stop'\n"
            f"$targetPid = {pid}\n"
            f"$installDir = {_ps_single_quote(str(install_dir.resolve()))}\n"
            f"$stagedDir = {_ps_single_quote(str(staged_app_dir.resolve()))}\n"
            f"$backupDir = {_ps_single_quote(str(backup_dir.resolve()))}\n"
            f"$targetExe = {_ps_single_quote(str(target_exe.resolve()))}\n"
            f"$stagingRoot = {_ps_single_quote(str(staging_root.resolve()))}\n"
            "$deadline = (Get-Date).AddSeconds(30)\n"
            "while ((Get-Date) -lt $deadline) {\n"
            "    if (-not (Get-Process -Id $targetPid -ErrorAction SilentlyContinue)) { break }\n"
            "    Start-Sleep -Milliseconds 200\n"
            "}\n"
            "Start-Sleep -Milliseconds 300\n"
            "$swapped = $false\n"
            "try {\n"
            "    if (Test-Path $backupDir) { Remove-Item -Recurse -Force $backupDir }\n"
            "    for ($i = 0; $i -lt 10; $i++) {\n"
            "        try {\n"
            "            Move-Item -Path $installDir -Destination $backupDir\n"
            "            break\n"
            "        } catch {\n"
            "            if ($i -eq 9) { throw }\n"
            "            Start-Sleep -Milliseconds 400\n"
            "        }\n"
            "    }\n"
            "    Move-Item -Path $stagedDir -Destination $installDir\n"
            "    $swapped = $true\n"
            "    Remove-Item -Recurse -Force $backupDir -ErrorAction SilentlyContinue\n"
            "} catch {\n"
            "    if (-not $swapped -and (Test-Path $backupDir) -and -not (Test-Path $installDir)) {\n"
            "        Move-Item -Path $backupDir -Destination $installDir -ErrorAction SilentlyContinue\n"
            "    }\n"
            "    throw\n"
            "} finally {\n"
            "    if (Test-Path $targetExe) {\n"
            "        Start-Process -FilePath $targetExe -WorkingDirectory $installDir\n"
            "    }\n"
            "    Remove-Item -Recurse -Force $stagingRoot -ErrorAction SilentlyContinue\n"
            "}\n"
        )
        helper_path.write_text(ps_script, encoding="utf-8", newline="\n")
        if launch_helper:
            subprocess.Popen(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-WindowStyle",
                    "Hidden",
                    "-File",
                    str(helper_path),
                ],
                close_fds=True,
                creationflags=flags,
            )
        return helper_path

    # POSIX / Linux shell swap helper
    helper_path = staging_root / "apply_update.sh"
    sh_script = (
        "#!/bin/sh\n"
        "set -e\n"
        f"TARGET_PID={pid}\n"
        f'INSTALL_DIR="{install_dir.resolve()}"\n'
        f'STAGED_DIR="{staged_app_dir.resolve()}"\n'
        f'BACKUP_DIR="{backup_dir.resolve()}"\n'
        f'TARGET_EXE="{target_exe.resolve()}"\n'
        f'STAGING_ROOT="{staging_root.resolve()}"\n'
        "i=0\n"
        'while [ "$i" -lt 150 ]; do\n'
        '  kill -0 "$TARGET_PID" 2>/dev/null || break\n'
        "  sleep 0.2\n"
        "  i=$((i + 1))\n"
        "done\n"
        'rm -rf "$BACKUP_DIR"\n'
        'mv "$INSTALL_DIR" "$BACKUP_DIR"\n'
        'if mv "$STAGED_DIR" "$INSTALL_DIR"; then\n'
        '  rm -rf "$BACKUP_DIR"\n'
        "else\n"
        '  mv "$BACKUP_DIR" "$INSTALL_DIR"\n'
        "fi\n"
        'if [ -x "$TARGET_EXE" ]; then\n'
        '  "$TARGET_EXE" >/dev/null 2>&1 &\n'
        "fi\n"
        'rm -rf "$STAGING_ROOT"\n'
    )
    helper_path.write_text(sh_script, encoding="utf-8", newline="\n")
    helper_path.chmod(0o700)
    if launch_helper:
        subprocess.Popen(["/bin/sh", str(helper_path)], start_new_session=True, close_fds=True)
    return helper_path
