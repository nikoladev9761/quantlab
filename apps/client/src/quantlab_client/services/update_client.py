"""API-key-gated private release updater with Ed25519 + SHA-256 + anti-downgrade (§7.2, §8)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from quantlab_client.services.key_client import (
    RELEASE_SIGNING_PUBKEY_HEX,
    get_trusted_pubkey_hex,
)

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True)
class ReleaseManifest:
    version: str
    asset_name: str
    asset_bytes: int
    asset_sha256: str
    worker_image_digest: str
    ed25519_sig: str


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


def fetch_latest_manifest(
    api_base_url: str,
    api_key: str,
    *,
    timeout_s: float = 10.0,
) -> ReleaseManifest:
    """Query GET /v1/updates/latest requiring active Bearer API key (401 if revoked)."""
    url = api_base_url.rstrip("/") + "/v1/updates/latest"
    resp = httpx.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout_s)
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


def download_verified_update(
    dl_base_url: str,
    api_key: str,
    manifest: ReleaseManifest,
    dest_dir: Path,
    *,
    current_version: str,
    pubkey_hex: str | None = None,
    timeout_s: float = 120.0,
) -> Path:
    """Download metered update from quantlab-dl and enforce Ed25519 + SHA-256 + anti-downgrade."""
    ok, reason = verify_release_manifest(
        manifest, current_version=current_version, pubkey_hex=pubkey_hex
    )
    if not ok:
        raise ValueError(reason)

    dest_dir.mkdir(parents=True, exist_ok=True)
    part_path = dest_dir / f"{manifest.asset_name}.part"
    final_path = dest_dir / manifest.asset_name
    url = f"{dl_base_url.rstrip('/')}/v1/updates/{manifest.version}/download"

    try:
        with httpx.stream(
            "GET", url, headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout_s
        ) as resp:
            resp.raise_for_status()
            with part_path.open("wb") as fh:
                for chunk in resp.iter_bytes(1024 * 1024):
                    fh.write(chunk)
        if not verify_downloaded_sha256(part_path, manifest.asset_sha256):
            raise ValueError("Downloaded update asset SHA-256 mismatch")
        part_path.replace(final_path)
        return final_path
    finally:
        part_path.unlink(missing_ok=True)
