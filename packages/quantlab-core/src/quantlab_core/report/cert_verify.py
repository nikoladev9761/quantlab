"""Pure-core Ed25519 quality certificate verifier & canonical report hashing (§7.2, §9.2)."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

from quantlab_core.ir.recipe import MIN_PRODUCTION_BITS_PER_WEIGHT
from quantlab_core.ir.report import Report

# RFC 8032 Ed25519 Test Vector 1 public key (distinct from LICENSE and RELEASE keys).
# Production builds embed the live report-signing public key corresponding to GCP Secret Manager
# `report-signing-key`; callers/tests may also supply an explicit pubkey_hex or key_registry.
DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX = (
    "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
)

# Ed25519 field & group constants (RFC 8032 §5.1)
_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_D2 = (2 * _D) % _P
_I = pow(2, (_P - 1) // 4, _P)


def _xrecover(y: int) -> int:
    xx = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = (x * _I) % _P
    if x % 2 != 0:
        x = _P - x
    return x


_BY = (4 * pow(5, _P - 2, _P)) % _P
_BX = _xrecover(_BY)
_BASE_POINT: tuple[int, int, int, int] = (_BX, _BY, 1, (_BX * _BY) % _P)
_NEUTRAL_POINT: tuple[int, int, int, int] = (0, 1, 1, 0)


def _point_add(
    p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (t1 * _D2 * t2) % _P
    d = (z1 * 2 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_double(p: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return _point_add(p, p)


def _point_mul(s: int, p: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    q = _NEUTRAL_POINT
    addend = p
    while s > 0:
        if s & 1:
            q = _point_add(q, addend)
        addend = _point_double(addend)
        s >>= 1
    return q


def _point_equal(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> bool:
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    if (x1 * z2 - x2 * z1) % _P != 0:
        return False
    return (y1 * z2 - y2 * z1) % _P == 0


def _point_decompress(s: bytes) -> tuple[int, int, int, int] | None:
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little") & ((1 << 255) - 1)
    if y >= _P:
        return None
    sign = (s[31] >> 7) & 1

    u = (y * y - 1) % _P
    v = (_D * y * y + 1) % _P
    v3 = (v * v * v) % _P
    v7 = (v3 * v3 * v) % _P
    x = (u * v3 * pow((u * v7) % _P, (_P - 5) // 8, _P)) % _P

    vx2 = (v * x * x) % _P
    if vx2 != u:
        if vx2 == (-u) % _P:
            x = (x * _I) % _P
        else:
            return None

    if x == 0 and sign == 1:
        return None
    if (x & 1) != sign:
        x = _P - x
    return (x, y, 1, (x * y) % _P)


def _ed25519_verify_pure(pubkey_bytes: bytes, message: bytes, sig_bytes: bytes) -> bool:
    """Strict RFC 8032 §5.1.7 Ed25519 verification in pure Python stdlib."""
    if len(pubkey_bytes) != 32 or len(sig_bytes) != 64:
        return False
    a_pt = _point_decompress(pubkey_bytes)
    if a_pt is None:
        return False
    r_bytes = sig_bytes[:32]
    r_pt = _point_decompress(r_bytes)
    if r_pt is None:
        return False
    s_val = int.from_bytes(sig_bytes[32:], "little")
    if s_val >= _L:
        return False

    h = hashlib.sha512(r_bytes + pubkey_bytes + message).digest()
    k = int.from_bytes(h, "little") % _L
    lhs = _point_mul(s_val, _BASE_POINT)
    rhs = _point_add(r_pt, _point_mul(k, a_pt))
    return _point_equal(lhs, rhs)


def verify_ed25519_signature(
    pubkey_hex: str,
    message: bytes,
    sig_hex: str,
    *,
    force_pure_python: bool = False,
) -> bool:
    """Verify an Ed25519 signature using cryptography when available, else pure RFC 8032."""
    try:
        pub_bytes = bytes.fromhex(pubkey_hex.strip())
        sig_bytes = bytes.fromhex(sig_hex.strip())
    except ValueError:
        return False
    if len(pub_bytes) != 32 or len(sig_bytes) != 64:
        return False

    if not force_pure_python:
        try:
            from cryptography.exceptions import InvalidSignature
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

            pub = Ed25519PublicKey.from_public_bytes(pub_bytes)
            pub.verify(sig_bytes, message)
            return True
        except ImportError:
            pass
        except (ValueError, InvalidSignature):
            return False

    return _ed25519_verify_pure(pub_bytes, message, sig_bytes)


@dataclass(frozen=True)
class CertVerificationResult:
    """Structured outcome from offline Ed25519 quality certificate verification."""

    valid: bool
    code: str
    reason: str
    attestation_scope: str = ""
    report_sha256: str = ""
    key_id: str | None = None
    artifact_id: str | None = None
    checked_files: int = 0


def _report_to_dict(report: Report | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(report, Report):
        return asdict(report)
    if is_dataclass(report) and not isinstance(report, type):
        return asdict(report)
    if isinstance(report, Mapping):
        return dict(report)
    raise TypeError(f"Expected Report or Mapping, got {type(report).__name__}")


def canonical_unsigned_report_bytes(report: Report | Mapping[str, Any]) -> bytes:
    """Canonical unsigned JSON bytes matching Report.canonical_unsigned_bytes() (§7.2)."""
    payload = _report_to_dict(report)
    payload.pop("signature", None)
    payload.pop("report_sha256", None)
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_unsigned_report_sha256(report: Report | Mapping[str, Any]) -> str:
    """Compute SHA-256 over the canonical unsigned Report body."""
    return hashlib.sha256(canonical_unsigned_report_bytes(report)).hexdigest()


def canonical_cert_signing_payload(
    report_sha256: str,
    file_sha256: Mapping[str, str],
) -> bytes:
    """Canonical Ed25519 message binding (report_sha256, sorted_file_sha256_manifest) (§7.2)."""
    manifest = [[str(k), str(file_sha256[k])] for k in sorted(file_sha256.keys())]
    payload = {
        "file_sha256_manifest": manifest,
        "report_sha256": str(report_sha256),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_file_chunked(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_report_certificate(
    report: Report | Mapping[str, Any],
    *,
    pubkey_hex: str | None = None,
    key_registry: Mapping[str, str] | None = None,
    artifact_dir: Path | None = None,
    verify_files: bool = False,
    force_pure_python: bool = False,
) -> CertVerificationResult:
    """Verify server Ed25519 quality certificate and reject local self-reports or tampered reports."""
    try:
        raw = _report_to_dict(report)
    except TypeError as exc:
        return CertVerificationResult(valid=False, code="schema_invalid", reason=str(exc))

    artifact_id = str(raw.get("artifact_id", "")) or None
    scope = str(raw.get("attestation_scope", ""))
    recorded_sha = str(raw.get("report_sha256", ""))

    if scope == "local_self_reported":
        return CertVerificationResult(
            valid=False,
            code="local_self_reported",
            reason="Report has attestation_scope='local_self_reported' (not server_attested)",
            attestation_scope=scope,
            report_sha256=recorded_sha,
            artifact_id=artifact_id,
        )
    if scope != "server_attested":
        return CertVerificationResult(
            valid=False,
            code="invalid_scope",
            reason=f"Invalid attestation_scope={scope!r}; expected 'server_attested'",
            attestation_scope=scope,
            report_sha256=recorded_sha,
            artifact_id=artifact_id,
        )

    sig_obj = raw.get("signature")
    if not isinstance(sig_obj, Mapping):
        return CertVerificationResult(
            valid=False,
            code="missing_signature",
            reason="Missing Ed25519 signature block on server_attested report",
            attestation_scope=scope,
            report_sha256=recorded_sha,
            artifact_id=artifact_id,
        )

    alg = sig_obj.get("alg")
    key_id = str(sig_obj.get("key_id", ""))
    sig_hex = str(sig_obj.get("sig", ""))
    if alg != "Ed25519" or not key_id or len(sig_hex.strip()) != 128:
        return CertVerificationResult(
            valid=False,
            code="invalid_signature_block",
            reason="Signature block must contain alg='Ed25519', non-empty key_id, and 64-byte hex sig",
            attestation_scope=scope,
            report_sha256=recorded_sha,
            key_id=key_id or None,
            artifact_id=artifact_id,
        )

    gate_policy = raw.get("gate_policy")
    gate_decision = raw.get("gate_decision")
    file_sha256 = raw.get("file_sha256")
    if (
        not isinstance(gate_policy, Mapping)
        or not isinstance(gate_decision, Mapping)
        or not isinstance(file_sha256, Mapping)
    ):
        return CertVerificationResult(
            valid=False,
            code="schema_invalid",
            reason="Report missing gate_policy, gate_decision, or file_sha256 mapping",
            attestation_scope=scope,
            report_sha256=recorded_sha,
            key_id=key_id,
            artifact_id=artifact_id,
        )

    try:
        min_bpw = float(gate_policy.get("min_bits_per_weight", 0.0))
    except (TypeError, ValueError):
        min_bpw = 0.0
    if min_bpw < MIN_PRODUCTION_BITS_PER_WEIGHT:
        return CertVerificationResult(
            valid=False,
            code="precision_floor_violated",
            reason=f"Precision floor violated in gate_policy: {min_bpw} < {MIN_PRODUCTION_BITS_PER_WEIGHT}",
            attestation_scope=scope,
            report_sha256=recorded_sha,
            key_id=key_id,
            artifact_id=artifact_id,
        )

    if gate_decision.get("passed") is not True or gate_decision.get("status") != "PASS":
        return CertVerificationResult(
            valid=False,
            code="gate_not_passed",
            reason="Report gate_decision is not PASS",
            attestation_scope=scope,
            report_sha256=recorded_sha,
            key_id=key_id,
            artifact_id=artifact_id,
        )

    computed_sha = compute_unsigned_report_sha256(raw)
    if not recorded_sha or computed_sha != recorded_sha:
        return CertVerificationResult(
            valid=False,
            code="report_sha256_mismatch",
            reason=(
                f"report_sha256 mismatch (recorded={recorded_sha[:16]}..., "
                f"computed={computed_sha[:16]}...)"
            ),
            attestation_scope=scope,
            report_sha256=recorded_sha,
            key_id=key_id,
            artifact_id=artifact_id,
        )

    if key_registry is not None and pubkey_hex is None:
        effective_pubkey = key_registry.get(key_id)
        if effective_pubkey is None:
            return CertVerificationResult(
                valid=False,
                code="unknown_key_id",
                reason=f"Unknown signing key_id={key_id!r} not in trusted key_registry",
                attestation_scope=scope,
                report_sha256=recorded_sha,
                key_id=key_id,
                artifact_id=artifact_id,
            )
    else:
        effective_pubkey = pubkey_hex

    if effective_pubkey is None:
        env_pub = os.environ.get("QUANTLAB_REPORT_ATTESTATION_PUBKEY_HEX", "").strip()
        if not env_pub or env_pub.lower() == DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX:
            return CertVerificationResult(
                valid=False,
                code="unconfigured_test_pubkey",
                reason="Production report attestation public key not configured (RFC 8032 test key rejected)",
                attestation_scope=scope,
                report_sha256=recorded_sha,
                key_id=key_id,
                artifact_id=artifact_id,
            )
        effective_pubkey = env_pub

    signing_msg = canonical_cert_signing_payload(computed_sha, file_sha256)
    if not verify_ed25519_signature(
        effective_pubkey, signing_msg, sig_hex, force_pure_python=force_pure_python
    ):
        return CertVerificationResult(
            valid=False,
            code="signature_invalid",
            reason="Ed25519 signature verification failed",
            attestation_scope=scope,
            report_sha256=computed_sha,
            key_id=key_id,
            artifact_id=artifact_id,
        )

    checked_files = 0
    if verify_files and artifact_dir is not None:
        root_dir = artifact_dir.resolve()
        for rel, expected_digest in sorted(file_sha256.items()):
            rel_path = Path(str(rel))
            if rel_path.is_absolute() or ".." in rel_path.parts:
                return CertVerificationResult(
                    valid=False,
                    code="invalid_file_path",
                    reason=f"Unsafe manifest relative path rejected: {rel}",
                    attestation_scope=scope,
                    report_sha256=computed_sha,
                    key_id=key_id,
                    artifact_id=artifact_id,
                    checked_files=checked_files,
                )
            target = (root_dir / rel_path).resolve()
            if not target.is_relative_to(root_dir) or target == root_dir:
                return CertVerificationResult(
                    valid=False,
                    code="invalid_file_path",
                    reason=f"Manifest path escapes artifact directory: {rel}",
                    attestation_scope=scope,
                    report_sha256=computed_sha,
                    key_id=key_id,
                    artifact_id=artifact_id,
                    checked_files=checked_files,
                )
            if not target.is_file():
                return CertVerificationResult(
                    valid=False,
                    code="file_missing",
                    reason=f"Manifest file missing: {rel}",
                    attestation_scope=scope,
                    report_sha256=computed_sha,
                    key_id=key_id,
                    artifact_id=artifact_id,
                    checked_files=checked_files,
                )
            actual_digest = _sha256_file_chunked(target)
            if actual_digest.lower() != str(expected_digest).lower():
                return CertVerificationResult(
                    valid=False,
                    code="file_hash_mismatch",
                    reason=f"File SHA-256 mismatch for {rel}",
                    attestation_scope=scope,
                    report_sha256=computed_sha,
                    key_id=key_id,
                    artifact_id=artifact_id,
                    checked_files=checked_files,
                )
            checked_files += 1

    return CertVerificationResult(
        valid=True,
        code="ok",
        reason="Server Ed25519 quality certificate verified",
        attestation_scope=scope,
        report_sha256=computed_sha,
        key_id=key_id,
        artifact_id=artifact_id,
        checked_files=checked_files,
    )


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def verify_report_file(
    report_path: Path,
    *,
    pubkey_hex: str | None = None,
    key_registry: Mapping[str, str] | None = None,
    verify_files: bool = False,
    force_pure_python: bool = False,
) -> CertVerificationResult:
    """Load report.json strictly and verify its Ed25519 quality certificate offline."""
    try:
        text = report_path.read_text(encoding="utf-8")
        raw = json.loads(text, object_pairs_hook=_reject_duplicate_json_keys)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return CertVerificationResult(
            valid=False,
            code="invalid_json",
            reason=f"Failed to parse report JSON: {exc}",
        )
    if not isinstance(raw, dict):
        return CertVerificationResult(
            valid=False,
            code="schema_invalid",
            reason="Report JSON root must be an object",
        )
    return verify_report_certificate(
        raw,
        pubkey_hex=pubkey_hex,
        key_registry=key_registry,
        artifact_dir=report_path.parent,
        verify_files=verify_files,
        force_pure_python=force_pure_python,
    )
