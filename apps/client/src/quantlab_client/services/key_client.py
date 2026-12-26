"""API key keyring persistence, soft verify, and 3 purpose-bound Ed25519 public keys (§7.2, §8)."""

from __future__ import annotations

import json
import os
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import keyring
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from keyring.errors import KeyringError
from quantlab_core.report import DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX

KEYRING_SERVICE = "quantlab-desktop"
KEYRING_USER = "api-key"

_EMBEDDED_PUBKEYS_PATH = Path(__file__).with_name("embedded_pubkeys.json")
_FORBIDDEN_PUBKEYS_HEX = frozenset(
    {
        DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX.lower(),
        "00" * 32,
        "11" * 32,
        "22" * 32,
        "33" * 32,
    }
)


def _load_embedded_pubkeys() -> dict[str, Any]:
    if _EMBEDDED_PUBKEYS_PATH.is_file():
        with suppress(OSError, ValueError, TypeError):
            raw = json.loads(_EMBEDDED_PUBKEYS_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
    return {}


def _is_valid_production_pubkey_hex(pubkey_hex: str) -> bool:
    norm = pubkey_hex.strip().lower()
    if len(norm) != 64 or norm in _FORBIDDEN_PUBKEYS_HEX:
        return False
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(norm))
        return True
    except ValueError:
        return False


_BOOT_PUBKEYS = _load_embedded_pubkeys()

# Three separate purpose-bound Ed25519 public keys (§8)
LICENSE_PUBKEY_HEX = str(
    _BOOT_PUBKEYS.get(
        "license_pubkey_hex",
        "4bc83c16dc54ca3d2038bc767bed4a8b1296d01dd19ecba0b3fa8095bb852a7c",
    )
)
REPORT_ATTESTATION_PUBKEY_HEX = str(
    _BOOT_PUBKEYS.get(
        "report_attestation_pubkey_hex",
        "160b65d18728098f01b1cc9f1d5992d40636efafbf2348d2e965973d42246542",
    )
)
RELEASE_SIGNING_PUBKEY_HEX = str(
    _BOOT_PUBKEYS.get(
        "release_signing_pubkey_hex",
        "2045d6414c6fccbe536e9269f9658868be5df8c471502131bcdf321ff0bef82b",
    )
)

_ENV_BY_PURPOSE: dict[str, str] = {
    "license": "QUANTLAB_LICENSE_PUBKEY_HEX",
    "report": "QUANTLAB_REPORT_ATTESTATION_PUBKEY_HEX",
    "release": "QUANTLAB_RELEASE_SIGNING_PUBKEY_HEX",
}
_FIELD_BY_PURPOSE: dict[str, str] = {
    "license": "license_pubkey_hex",
    "report": "report_attestation_pubkey_hex",
    "release": "release_signing_pubkey_hex",
}


def get_trusted_pubkey_hex(purpose: Literal["license", "report", "release"]) -> str | None:
    """Resolve purpose-bound Ed25519 public key from env or stamped embedded_pubkeys.json (fail-closed if unconfigured)."""
    env_var = _ENV_BY_PURPOSE[purpose]
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val if _is_valid_production_pubkey_hex(env_val) else None

    embedded = _load_embedded_pubkeys()
    if embedded.get("configured") is True:
        candidate = str(embedded.get(_FIELD_BY_PURPOSE[purpose], "")).strip()
        if _is_valid_production_pubkey_hex(candidate):
            return candidate
    return None

_IN_MEMORY_FALLBACK_KEY: str | None = None


@dataclass(frozen=True)
class KeyVerifyResult:
    valid: bool
    status_code: int
    tier: str = "free"
    detail: str = ""
    quotas: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)


def save_api_key(api_key: str) -> None:
    global _IN_MEMORY_FALLBACK_KEY
    _IN_MEMORY_FALLBACK_KEY = api_key
    with suppress(KeyringError, RuntimeError, OSError):
        keyring.set_password(KEYRING_SERVICE, KEYRING_USER, api_key)


def load_api_key() -> str | None:
    with suppress(KeyringError, RuntimeError, OSError):
        val = keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
        if val:
            return val
    return _IN_MEMORY_FALLBACK_KEY


def delete_api_key() -> None:
    global _IN_MEMORY_FALLBACK_KEY
    _IN_MEMORY_FALLBACK_KEY = None
    with suppress(KeyringError, RuntimeError, OSError):
        keyring.delete_password(KEYRING_SERVICE, KEYRING_USER)


def verify_key_soft(
    api_base_url: str,
    api_key: str,
    *,
    timeout_s: float = 5.0,
    client_version: str | None = None,
) -> KeyVerifyResult:
    """Soft key verification allowing offline local execution when server unreachable."""
    url = api_base_url.rstrip("/") + "/v1/keys/verify"
    eff_ver = (client_version or "").strip()
    if not eff_ver:
        from quantlab_client import get_app_version

        eff_ver = get_app_version()
    try:
        headers = {"Authorization": f"Bearer {api_key}"}
        if eff_ver:
            headers["X-QuantLab-Client-Version"] = eff_ver
        resp = httpx.post(
            url,
            headers=headers,
            timeout=timeout_s,
        )
        if resp.status_code == 200:
            data = resp.json()
            return KeyVerifyResult(
                valid=True,
                status_code=200,
                tier=str(data.get("tier", "pro")),
                detail="Verified",
                quotas=dict(data.get("quotas") or {}),
                usage=dict(data.get("usage") or {}),
            )
        return KeyVerifyResult(
            valid=False,
            status_code=resp.status_code,
            detail=resp.text[:200],
        )
    except (httpx.HTTPError, ValueError, RuntimeError) as exc:
        return KeyVerifyResult(valid=False, status_code=0, detail=f"Offline/unreachable: {exc}")
