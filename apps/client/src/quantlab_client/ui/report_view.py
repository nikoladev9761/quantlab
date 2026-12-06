"""Read-only sealed Report & ARTIFACT_VERIFIED.json viewer with Ed25519 attestation check."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.report import verify_report_file

from quantlab_client.services.key_client import get_trusted_pubkey_hex


class ReportViewWidget(QWidget):
    """Displays immutable report.md / report.json / REPRODUCE.md and Ed25519 attestation status."""

    back_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setSpacing(8)

        self.seal_label = QLabel("Sealed Artifact Status: —")
        self.seal_label.setStyleSheet("font-size: 14px; font-weight: 700;")
        root.addWidget(self.seal_label)

        self.attestation_label = QLabel("Attestation: —")
        self.attestation_label.setStyleSheet("font-size: 13px; font-weight: 600;")
        root.addWidget(self.attestation_label)

        self.body_text = QPlainTextEdit()
        self.body_text.setReadOnly(True)
        root.addWidget(self.body_text)

        row = QHBoxLayout()
        row.addStretch()
        self.back_btn = QPushButton("Back")
        self.back_btn.clicked.connect(self.back_requested.emit)
        row.addWidget(self.back_btn)
        root.addLayout(row)

    def load_artifact_dir(
        self,
        artifact_dir: Path,
        *,
        report_pubkey_hex: str | None = None,
    ) -> None:
        verified = artifact_dir / "ARTIFACT_VERIFIED.json"
        report_json = artifact_dir / "report.json"
        report_md = artifact_dir / "report.md"

        if verified.is_file() and report_json.is_file():
            raw_v = json.loads(verified.read_text(encoding="utf-8"))
            self.seal_label.setText(
                f"ARTIFACT_VERIFIED.json SEALED | {raw_v.get('codec_id')} "
                f"({raw_v.get('variant_id')}) | sha256={str(raw_v.get('report_sha256', ''))[:16]}..."
            )
            self.seal_label.setStyleSheet("font-size: 14px; font-weight: 700; color: #34d399;")
        else:
            self.seal_label.setText("Unsealed or missing report.json")
            self.seal_label.setStyleSheet("font-size: 14px; font-weight: 700; color: #f87171;")

        if report_json.is_file():
            cert = verify_report_file(
                report_json,
                pubkey_hex=report_pubkey_hex or get_trusted_pubkey_hex("report"),
                verify_files=False,
            )
            if cert.valid:
                self.attestation_label.setText(
                    f"SERVER ATTESTED (Ed25519 Verified) | key_id={cert.key_id}"
                )
                self.attestation_label.setStyleSheet(
                    "font-size: 13px; font-weight: 600; color: #34d399;"
                )
            elif cert.code == "local_self_reported":
                self.attestation_label.setText(
                    "LOCAL SELF-REPORTED (Not Server-Attested)"
                )
                self.attestation_label.setStyleSheet(
                    "font-size: 13px; font-weight: 600; color: #fbbf24;"
                )
            else:
                self.attestation_label.setText(
                    f"ATTESTATION INVALID / TAMPERED [{cert.code}]: {cert.reason}"
                )
                self.attestation_label.setStyleSheet(
                    "font-size: 13px; font-weight: 600; color: #f87171;"
                )
        else:
            self.attestation_label.setText("Attestation: missing report.json")
            self.attestation_label.setStyleSheet(
                "font-size: 13px; font-weight: 600; color: #f87171;"
            )

        if report_md.is_file():
            self.body_text.setPlainText(report_md.read_text(encoding="utf-8"))
        elif report_json.is_file():
            self.body_text.setPlainText(report_json.read_text(encoding="utf-8"))
        else:
            self.body_text.setPlainText("No report found.")
