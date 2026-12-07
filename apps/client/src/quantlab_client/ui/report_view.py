"""Screen 9: Optimization Report & Sealed Artifacts viewer with Ed25519 verification (§2.4, §5.3, §7.2)."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.report import verify_report_file

from quantlab_client.services.key_client import get_trusted_pubkey_hex
from quantlab_client.ui.components import (
    Banner,
    Card,
    PageHeader,
    ScreenActions,
    make_badge,
    make_badge_button,
    make_button,
    set_badge,
)
from quantlab_client.ui.modals import CertVerifierDialog


class ReportViewWidget(QWidget):
    """Screen 9 matching quantlab_ui_mockup.html: Report table, provenance, Ed25519 cert & raw report."""

    back_requested = Signal()
    new_job_requested = Signal()
    post_exam_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")
        self._artifact_dir: Path | None = None
        self._report_json_path: Path | None = None
        self._report_pubkey_hex: str | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        self.cert_badge_btn = make_badge_button("No Report Loaded", "muted")
        self.cert_badge_btn.clicked.connect(self._open_cert_modal)
        self.header = PageHeader(
            "Optimization Report & Sealed Artifacts",
            "Review verified quality results, storage savings, and your exported model files.",
            right_widget=self.cert_badge_btn,
        )
        root.addWidget(self.header)

        self.status_banner = Banner(
            "No Completed Report Loaded",
            "Complete an optimization run or select a shipped artifact to inspect its sealed quality report and certificate.",
            tone="blue",
            badge_text="Awaiting Run",
        )
        root.addWidget(self.status_banner)

        # Compatibility labels preserved for unit tests (`test_report_view_widget_displays_attestation_and_is_readonly`)
        meta_row = QHBoxLayout()
        self.seal_label = QLabel("Sealed Artifact Status: —")
        self.seal_label.setObjectName("smallMuted")
        self.attestation_label = QLabel("Attestation: —")
        self.attestation_label.setObjectName("smallMuted")
        meta_row.addWidget(self.seal_label, 1)
        meta_row.addWidget(self.attestation_label)
        root.addLayout(meta_row)

        # Results summary table card
        table_card = Card()
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Format & Recipe", "Size", "Exp. Quality", "Worst Task", "Exam Topics", "Runtime Check", "Status"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 7):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumHeight(140)
        self.table.setMaximumHeight(240)
        table_card.body_layout.addWidget(self.table)
        root.addWidget(table_card)

        # Provenance & Files compact card
        prov_card = Card(compact=True)
        prov_row = QHBoxLayout()
        prov_row.setContentsMargins(0, 0, 0, 0)
        self.prov_label = QLabel("Files & Provenance: report.json · REPRODUCE.md · LICENSE + NOTICE")
        self.prov_label.setObjectName("smallMuted")
        self.prov_label.setWordWrap(True)
        self.view_repro_btn = make_button("View REPRODUCE.md", small=True)
        self.view_repro_btn.clicked.connect(self._show_reproduce_md)
        self.open_export_btn = make_button("Open /export Folder", small=True)
        self.open_export_btn.clicked.connect(self._open_export_folder)
        prov_row.addWidget(self.prov_label, 1)
        prov_row.addWidget(self.view_repro_btn)
        prov_row.addWidget(self.open_export_btn)
        prov_card.body_layout.addLayout(prov_row)
        root.addWidget(prov_card)

        # Read-only immutable report viewer
        raw_card = Card("Immutable Report Document (Read-Only)")
        self.body_text = QPlainTextEdit()
        self.body_text.setReadOnly(True)
        self.body_text.setMinimumHeight(140)
        raw_card.body_layout.addWidget(self.body_text)
        root.addWidget(raw_card, 1)

        # Footer ScreenActions
        self.back_btn = make_button("New Job")
        self.back_btn.clicked.connect(self.new_job_requested.emit)
        self.verify_cert_btn = make_button("Verify Ed25519 Cert")
        self.verify_cert_btn.clicked.connect(self._open_cert_modal)
        self.post_exam_btn = make_button("Take Exam Again / Compare →", variant="primary")
        self.post_exam_btn.clicked.connect(self.post_exam_requested.emit)
        root.addWidget(ScreenActions(self.back_btn, [self.verify_cert_btn, self.post_exam_btn]))

    def load_artifact_dir(
        self,
        artifact_dir: Path,
        *,
        report_pubkey_hex: str | None = None,
    ) -> None:
        self._artifact_dir = artifact_dir
        self._report_pubkey_hex = report_pubkey_hex
        verified = artifact_dir / "ARTIFACT_VERIFIED.json"
        report_json = artifact_dir / "report.json"
        report_md = artifact_dir / "report.md"
        self._report_json_path = report_json if report_json.is_file() else None

        raw_report: dict | None = None
        if report_json.is_file():
            try:
                raw_report = json.loads(report_json.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw_report = None

        if verified.is_file() and report_json.is_file():
            raw_v = json.loads(verified.read_text(encoding="utf-8"))
            sha_short = str(raw_v.get("report_sha256", ""))[:16]
            self.seal_label.setText(
                f"ARTIFACT_VERIFIED.json SEALED | {raw_v.get('codec_id')} "
                f"({raw_v.get('variant_id')}) | sha256={sha_short}..."
            )
            self.prov_label.setText(
                f"Files & Provenance: report_sha256: {sha_short}... · REPRODUCE.md · LICENSE + NOTICE"
            )
        else:
            self.seal_label.setText("Unsealed or missing report.json")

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
                set_badge(self.cert_badge_btn, "Ed25519 Server-Attested ✓", "green")
                self.status_banner.set_banner(
                    "Optimization Complete — Server-Attested Artifact Sealed",
                    "This exported model cleared your Expected Quality and per-task quality floors and carries a valid Ed25519 server certificate.",
                    tone="green",
                    badge_text="SERVER ATTESTED",
                )
            elif cert.code == "local_self_reported":
                self.attestation_label.setText("LOCAL SELF-REPORTED (Not Server-Attested)")
                set_badge(self.cert_badge_btn, "Local Self-Reported (Unsigned)", "muted")
                self.status_banner.set_banner(
                    "Optimization Complete — Local Sealed Artifact",
                    "Artifact passed all local quality gates and is protected by local ARTIFACT_VERIFIED.json integrity hashes.",
                    tone="amber",
                    badge_text="Local Unsigned",
                )
            else:
                self.attestation_label.setText(
                    f"ATTESTATION INVALID / TAMPERED [{cert.code}]: {cert.reason}"
                )
                set_badge(self.cert_badge_btn, "TAMPER DETECTED", "red")
                self.status_banner.set_banner(
                    "Certificate Verification Failed — Tamper or Key Mismatch",
                    f"{cert.code}: {cert.reason}",
                    tone="red",
                    badge_text="INVALID",
                )
        else:
            self.attestation_label.setText("Attestation: missing report.json")
            set_badge(self.cert_badge_btn, "Missing Report", "red")
            self.status_banner.set_banner(
                "Missing report.json",
                f"No report.json was found in {artifact_dir}.",
                tone="red",
                badge_text="Missing",
            )

        self._populate_table_from_report(raw_report)

        if report_md.is_file():
            self.body_text.setPlainText(report_md.read_text(encoding="utf-8"))
        elif report_json.is_file():
            self.body_text.setPlainText(report_json.read_text(encoding="utf-8"))
        else:
            self.body_text.setPlainText("No report found.")

    def _populate_table_from_report(self, raw: dict | None) -> None:
        if not isinstance(raw, dict):
            self.table.setRowCount(0)
            return
        self.table.setRowCount(1)
        self.table.setRowHeight(0, 42)
        codec = str(raw.get("codec_id", "")).upper()
        variant = str(raw.get("variant_id", ""))
        size_gb = int(raw.get("artifact_bytes", 0)) / (1024**3)
        gd = raw.get("gate_decision") or {}
        lb_avg = float(gd.get("lb_avg", 0.0)) * 100.0
        tasks = gd.get("task_results") or []
        worst_lb = min((float(t.get("lb_ratio", 0.0)) * 100.0 for t in tasks), default=lb_avg)
        passed = bool(gd.get("passed", False))
        rt = raw.get("runtime_check") or {}
        rt_ok = bool(rt.get("passed", True))

        fmt_item = QTableWidgetItem(f"{codec} ({variant})" if variant else codec)
        f = fmt_item.font()
        f.setBold(True)
        fmt_item.setFont(f)
        self.table.setItem(0, 0, fmt_item)

        sz_item = QTableWidgetItem(f"{size_gb:.2f} GB" if size_gb > 0 else "0.0 GB")
        sz_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.table.setItem(0, 1, sz_item)

        lb_item = QTableWidgetItem(f"{lb_avg:.1f}%")
        lb_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.table.setItem(0, 2, lb_item)

        wt_item = QTableWidgetItem(f"{worst_lb:.1f}%")
        wt_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.table.setItem(0, 3, wt_item)

        topics_txt = f"{len(raw.get('user_topics') or ())} topic(s)"
        tp_item = QTableWidgetItem(topics_txt)
        tp_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.table.setItem(0, 4, tp_item)

        self._set_badge_cell(0, 5, str(rt.get("detail") or ("OK" if rt_ok else "FAIL")), "green" if rt_ok else "red")
        self._set_badge_cell(0, 6, "SHIPPED" if passed else "FAILED", "green" if passed else "red")

    def _set_badge_cell(self, row: int, col: int, text: str, tone: str) -> None:
        w = QWidget()
        l = QHBoxLayout(w)
        l.setContentsMargins(6, 4, 6, 4)
        l.addWidget(make_badge(text, tone))
        l.addStretch()
        self.table.setCellWidget(row, col, w)

    def _open_cert_modal(self) -> None:
        dlg = CertVerifierDialog(
            report_json_path=self._report_json_path,
            report_pubkey_hex=self._report_pubkey_hex,
            parent=self,
        )
        dlg.exec()

    def _show_reproduce_md(self) -> None:
        if self._artifact_dir is None:
            return
        repro = self._artifact_dir / "REPRODUCE.md"
        if repro.is_file():
            self.body_text.setPlainText(repro.read_text(encoding="utf-8"))
        elif (self._artifact_dir / "report.json").is_file():
            raw = json.loads((self._artifact_dir / "report.json").read_text(encoding="utf-8"))
            cmd = raw.get("reproduce_cmd", "")
            if cmd:
                self.body_text.setPlainText(f"# Reproduce Command\n\n{cmd}\n")

    def _open_export_folder(self) -> None:
        if self._artifact_dir is not None and self._artifact_dir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._artifact_dir)))
