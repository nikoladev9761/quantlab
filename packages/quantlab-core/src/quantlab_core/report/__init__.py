"""Report, certificate verifier, model card, and reproduction document renderers."""

from quantlab_core.report.cert_verify import (
    DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX,
    CertVerificationResult,
    canonical_cert_signing_payload,
    canonical_unsigned_report_bytes,
    compute_unsigned_report_sha256,
    verify_ed25519_signature,
    verify_report_certificate,
    verify_report_file,
)
from quantlab_core.report.model_card import render_model_card
from quantlab_core.report.render_md import render_report_markdown
from quantlab_core.report.reproduce_gen import build_reproduce_command, render_reproduce_markdown

__all__ = [
    "DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX",
    "CertVerificationResult",
    "build_reproduce_command",
    "canonical_cert_signing_payload",
    "canonical_unsigned_report_bytes",
    "compute_unsigned_report_sha256",
    "render_model_card",
    "render_report_markdown",
    "render_reproduce_markdown",
    "verify_ed25519_signature",
    "verify_report_certificate",
    "verify_report_file",
]
