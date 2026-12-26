"""Markdown report generator for verified QuantLab artifacts."""

from __future__ import annotations

from quantlab_core.ir.report import Report


def render_report_markdown(report: Report) -> str:
    """Render a deterministic Markdown summary of a sealed Report."""
    gd = report.gate_decision
    lines = [
        f"# QuantLab Verification Report — `{report.artifact_id}`",
        "",
        f"- **Model**: `{report.model_id}` (`{report.model_fingerprint[:16]}`)",
        f"- **Codec / Variant**: `{report.codec_id}` / `{report.variant_id}`",
        f"- **Artifact Size**: `{report.artifact_bytes / (1024**3):.3f} GiB` (`{report.artifact_bytes:,}` bytes)",
        f"- **Status**: `{gd.get('status')}` (Aggregate `LB(R)={gd.get('lb_avg', 0.0):.4f}` vs `T={gd.get('threshold_avg', 0.95):.4f}`, `alpha={gd.get('alpha_used', 0.0):.4f}`)",
        f"- **Eval Mode**: `{report.eval_mode}`",
        f"- **Attestation Scope**: `{report.attestation_scope}`",
        f"- **Report SHA-256**: `{report.report_sha256}`",
        "",
        "## Task & Topic Gate Breakdown",
        "",
        "| Slice | Scoring N | Baseline | Candidate | Ratio | LB(r) | Floor | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in gd.get("task_results", ()):
        status_str = "PASS" if row.get("passed") else "FAIL"
        if not row.get("informative"):
            status_str = "UNINFORMATIVE"
        lines.append(
            f"| `{row['task_id']}` | {row['n_scoring']} | {row['baseline_acc']:.4f} | "
            f"{row['candidate_acc']:.4f} | {row['ratio']:.4f} | {row['lb_ratio']:.4f} | "
            f"{row['floor']:.2f} | {status_str} |"
        )

    if report.warnings:
        lines.extend(["", "## Warnings", ""])
        for warn in report.warnings:
            w_code = str(warn.get("code", "warning"))
            w_msg = str(warn.get("message", ""))
            lines.append(f"- **`{w_code}`**: {w_msg}")

    lines.extend(["", "## Reproduce", "", "```bash", report.reproduce_cmd or f"quantlab eval-candidate --artifact {report.artifact_id}", "```", ""])
    return "\n".join(lines)
