"""Live RunPage displaying EWMA ETA, candidates, sealed artifacts, and Post-Exam Offer (§5.1, §8)."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.protocol import (
    ArtifactSealedEvent,
    CandidateResultEvent,
    HostStatusEvent,
    JobFinishedEvent,
    StageFinishedEvent,
    StageProgressEvent,
    StageStartedEvent,
)


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    mins = max(0, round(seconds / 60.0))
    return f"~{mins} min" if mins >= 1 else f"~{round(seconds)} s"


class RunPage(QWidget):
    """Displays live optimization telemetry and the post-optimization Topic Exam offer."""

    cancel_requested = Signal()
    take_exam_again_clicked = Signal(dict)  # selected sealed artifact dict
    take_topic_exam_clicked = Signal(dict)  # selected sealed artifact dict
    skip_exam_clicked = Signal()
    view_report_clicked = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._has_pre_exam = False
        self._sealed_artifacts: list[dict] = []

        root = QVBoxLayout(self)
        root.setSpacing(10)

        status_box = QGroupBox("Execution Progress & Live EWMA ETA")
        st_layout = QVBoxLayout(status_box)
        self.stage_label = QLabel("Idle")
        self.stage_label.setStyleSheet("font-weight: 600;")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.eta_label = QLabel("ETA: — | Host Status: —")
        self.eta_label.setStyleSheet("color: #a1a6b0;")
        st_layout.addWidget(self.stage_label)
        st_layout.addWidget(self.progress_bar)
        st_layout.addWidget(self.eta_label)

        ctrl_row = QHBoxLayout()
        ctrl_row.addStretch()
        self.cancel_btn = QPushButton("Cancel Job")
        self.cancel_btn.setObjectName("dangerBtn")
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        ctrl_row.addWidget(self.cancel_btn)
        st_layout.addLayout(ctrl_row)
        root.addWidget(status_box)

        cand_box = QGroupBox("Candidate Gate Ledger (Redacted Solver + Certified Results)")
        cand_layout = QVBoxLayout(cand_box)
        self.cand_table = QTableWidget(0, 6)
        self.cand_table.setHorizontalHeaderLabels(
            ["Codec", "Variant", "Status", "LB(R)", "Ratio", "Size (MB)"]
        )
        self.cand_table.horizontalHeader().setStretchLastSection(True)
        self.cand_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        cand_layout.addWidget(self.cand_table)
        root.addWidget(cand_box)

        self.post_exam_box = QGroupBox("Optimization Finished — Evaluate Your Optimized Model?")
        pe_layout = QVBoxLayout(self.post_exam_box)
        self.post_exam_hint = QLabel("")
        self.post_exam_hint.setWordWrap(True)
        pe_layout.addWidget(self.post_exam_hint)

        pick_row = QHBoxLayout()
        pick_row.addWidget(QLabel("Shipped Artifact:"))
        self.artifact_combo = QComboBox()
        pick_row.addWidget(self.artifact_combo)
        pe_layout.addLayout(pick_row)

        btn_row = QHBoxLayout()
        self.view_report_btn = QPushButton("View Sealed Report")
        self.view_report_btn.clicked.connect(self._on_view_report)
        self.take_exam_again_btn = QPushButton("Take Exam Again")
        self.take_exam_again_btn.setObjectName("primaryBtn")
        self.take_exam_again_btn.clicked.connect(self._on_take_again)
        self.take_topic_exam_btn = QPushButton("Take Topic Exam")
        self.take_topic_exam_btn.setObjectName("primaryBtn")
        self.take_topic_exam_btn.clicked.connect(self._on_take_topic)
        self.skip_exam_btn = QPushButton("Skip")
        self.skip_exam_btn.clicked.connect(self.skip_exam_clicked.emit)
        btn_row.addWidget(self.view_report_btn)
        btn_row.addStretch()
        btn_row.addWidget(self.skip_exam_btn)
        btn_row.addWidget(self.take_exam_again_btn)
        btn_row.addWidget(self.take_topic_exam_btn)
        pe_layout.addLayout(btn_row)
        self.post_exam_box.setVisible(False)
        root.addWidget(self.post_exam_box)

    def reset_for_job(self, job_id: str, *, has_pre_exam: bool) -> None:
        self._has_pre_exam = has_pre_exam
        self._sealed_artifacts.clear()
        self.artifact_combo.clear()
        self.cand_table.setRowCount(0)
        self.progress_bar.setValue(0)
        self.stage_label.setText(f"Job {job_id}: starting...")
        self.eta_label.setText("ETA: calculating...")
        self.cancel_btn.setEnabled(True)
        self.post_exam_box.setVisible(False)

    def on_stage_started(self, ev: StageStartedEvent) -> None:
        self.stage_label.setText(f"Running {ev.stage_id} ({ev.track_id})")

    def on_stage_progress(self, ev: StageProgressEvent) -> None:
        self.progress_bar.setValue(max(0, min(100, round(ev.fraction * 100))))
        if ev.eta_seconds is not None:
            self.eta_label.setText(
                f"ETA: {_fmt_eta(ev.eta_seconds)} "
                f"[{_fmt_eta(ev.eta_low_seconds)} – {_fmt_eta(ev.eta_high_seconds)}]"
            )

    def on_stage_finished(self, ev: StageFinishedEvent) -> None:
        self.stage_label.setText(
            f"Finished {ev.stage_id} ({ev.status}, {ev.elapsed_seconds:.1f}s)"
        )

    def on_host_status(self, ev: HostStatusEvent) -> None:
        exp_gb = ev.export_disk_free_bytes / (1024**3)
        ram_gb = ev.ram_available_bytes / (1024**3)
        self.eta_label.setText(
            f"{self.eta_label.text().split('|')[0].strip()} | "
            f"Host /export free: {exp_gb:.1f} GiB | RAM avail: {ram_gb:.1f} GiB"
        )

    def on_candidate_result(self, ev: CandidateResultEvent) -> None:
        row = self.cand_table.rowCount()
        self.cand_table.insertRow(row)
        self.cand_table.setItem(row, 0, QTableWidgetItem(ev.codec_id))
        self.cand_table.setItem(row, 1, QTableWidgetItem(ev.variant_id))
        self.cand_table.setItem(row, 2, QTableWidgetItem(ev.status))
        self.cand_table.setItem(row, 3, QTableWidgetItem(f"{ev.lb_avg:.4f}"))
        self.cand_table.setItem(row, 4, QTableWidgetItem(f"{ev.ratio_avg:.4f}"))
        self.cand_table.setItem(row, 5, QTableWidgetItem(f"{ev.artifact_bytes / 1e6:.1f}"))

    def on_artifact_sealed(self, ev: ArtifactSealedEvent) -> None:
        art = {
            "artifact_id": ev.artifact_id,
            "job_id": ev.job_id,
            "codec_id": ev.codec_id,
            "variant_id": ev.variant_id,
            "artifact_dir": ev.artifact_dir,
            "total_bytes": ev.total_bytes,
            "report_path": ev.report_path,
            "verified_manifest_path": ev.verified_manifest_path,
        }
        self._sealed_artifacts.append(art)
        self.artifact_combo.addItem(f"{ev.codec_id} ({ev.variant_id})", art)

    def on_job_finished(self, ev: JobFinishedEvent, *, has_pre_exam: bool) -> None:
        self._has_pre_exam = has_pre_exam
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(100 if ev.status == "COMPLETE" else self.progress_bar.value())
        self.stage_label.setText(f"Job {ev.job_id} finished: {ev.status} ({ev.elapsed_seconds:.1f}s)")

        if ev.sealed_artifacts and not self._sealed_artifacts:
            for art in ev.sealed_artifacts:
                self._sealed_artifacts.append(dict(art))
                self.artifact_combo.addItem(
                    f"{art.get('codec_id')} ({art.get('variant_id')})", dict(art)
                )

        if self._sealed_artifacts:
            self.post_exam_box.setVisible(True)
            self.take_exam_again_btn.setVisible(has_pre_exam)
            self.take_topic_exam_btn.setVisible(not has_pre_exam)
            if has_pre_exam:
                self.post_exam_hint.setText(
                    "Re-run the exact same Topic Exam on your optimized model to compare before vs. after scores."
                )
            else:
                self.post_exam_hint.setText(
                    "Take a Topic Exam on your optimized model (standalone scores + model size before/after)."
                )

    def _selected_artifact(self) -> dict:
        data = self.artifact_combo.currentData()
        if isinstance(data, dict):
            return data
        return self._sealed_artifacts[0] if self._sealed_artifacts else {}

    def _on_take_again(self) -> None:
        art = self._selected_artifact()
        if art:
            self.take_exam_again_clicked.emit(art)

    def _on_take_topic(self) -> None:
        art = self._selected_artifact()
        if art:
            self.take_topic_exam_clicked.emit(art)

    def _on_view_report(self) -> None:
        art = self._selected_artifact()
        if art:
            self.view_report_clicked.emit(art)
