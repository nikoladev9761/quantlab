"""Model card generator using string.Template for verified QuantLab artifacts (§1.4)."""

from __future__ import annotations

from pathlib import Path
from string import Template

from quantlab_core.ir.report import Report

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def render_model_card(
    report: Report,
    *,
    license_spdx: str | None = None,
    notice_summary: str | None = None,
) -> str:
    """Render a deterministic Hugging Face style MODEL_CARD.md from a Report."""
    tmpl_text = (_TEMPLATES_DIR / "model_card.md.tmpl").read_text(encoding="utf-8")
    gd = report.gate_decision
    gp = report.gate_policy

    table_lines = [
        "| Slice | Scoring N | Baseline | Candidate | Ratio | LB(r) | Floor | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in gd.get("task_results", ()):
        status_str = "PASS" if row.get("passed") else "FAIL"
        if not row.get("informative"):
            status_str = "UNINFORMATIVE"
        table_lines.append(
            f"| `{row['task_id']}` | {row['n_scoring']} | {row['baseline_acc']:.4f} | "
            f"{row['candidate_acc']:.4f} | {row['ratio']:.4f} | {row['lb_ratio']:.4f} | "
            f"{row['floor']:.2f} | {status_str} |"
        )

    spdx = (license_spdx or "unknown").strip() or "unknown"
    notice = (
        notice_summary.strip()
        if notice_summary and notice_summary.strip()
        else f"Upstream model license (`{spdx}`) and NOTICE files are propagated alongside this artifact."
    )
    repro = report.reproduce_cmd or f"quantlab eval-candidate --artifact {report.artifact_id}"

    return Template(tmpl_text).safe_substitute(
        model_id=report.model_id,
        license_spdx=spdx,
        codec_id=report.codec_id,
        artifact_id=report.artifact_id,
        model_fingerprint=report.model_fingerprint[:16],
        variant_id=report.variant_id,
        artifact_gib=f"{report.artifact_bytes / (1024**3):.3f}",
        artifact_bytes=f"{report.artifact_bytes:,}",
        min_bpw=f"{float(gp.get('min_bits_per_weight', 4.0)):.1f}",
        gate_status=str(gd.get("status", "UNKNOWN")),
        lb_avg=f"{float(gd.get('lb_avg', 0.0)):.4f}",
        threshold_avg=f"{float(gd.get('threshold_avg', 0.95)):.4f}",
        alpha_used=f"{float(gd.get('alpha_used', 0.0)):.4f}",
        eval_mode=report.eval_mode,
        attestation_scope=report.attestation_scope,
        report_sha256=report.report_sha256,
        task_table="\n".join(table_lines),
        license_notice=notice,
        reproduce_cmd=repro,
    )
