"""Screen 8: Live Optimization Run displaying telemetry, track cards, and post-exam prompt (§3, §4.2, §5.2)."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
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

from quantlab_client.ui.components import (
    Banner,
    Card,
    KVList,
    PageHeader,
    ScreenActions,
    make_badge,
    make_button,
    repolish,
    set_badge,
)


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    mins = max(0, round(seconds / 60.0))
    return f"{mins}m" if mins >= 1 else f"{round(seconds)}s"


class _TrackCard(Card):
    """Per-format optimization progress card matching Screen 8's 3-column track grid."""

    def __init__(self, index: int, codec_id: str, parent: QWidget | None = None) -> None:
        self.codec_id = codec_id.lower()
        self.status_badge = make_badge("QUEUED", "muted")
        super().__init__(f"Track {index}: {codec_id.upper()}", right_widget=self.status_badge, parent=parent)

        self.variant_lbl = QLabel("Waiting for schedule")
        self.variant_lbl.setObjectName("smallMuted")
        self.body_layout.addWidget(self.variant_lbl)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setProperty("tone", "blue")
        self.progress.setVisible(False)
        self.body_layout.addWidget(self.progress)

        self.kv = KVList(
            [
                ("Status", "Waiting for GPU"),
                ("Exp. Quality", "—"),
                ("Exported", "—"),
            ],
            key_width=95,
        )
        self.body_layout.addWidget(self.kv)

    def reset(self) -> None:
        self.set_border_tone("")
        set_badge(self.status_badge, "QUEUED", "muted")
        self.variant_lbl.setText("Waiting for schedule")
        self.progress.setValue(0)
        self.progress.setVisible(False)
        self.kv.set_value("Status", "Waiting for GPU", tone="")
        self.kv.set_value("Exp. Quality", "—", tone="")
        self.kv.set_value("Exported", "—", tone="")

    def set_running(self, stage_id: str, pct: int = 0) -> None:
        self.set_border_tone("blue")
        set_badge(self.status_badge, f"RUNNING ({pct}%)", "blue")
        self.progress.setVisible(True)
        self.progress.setValue(max(0, min(100, pct)))
        if self.progress.property("tone") != "blue":
            self.progress.setProperty("tone", "blue")
            repolish(self.progress)
        self.kv.set_value("Status", stage_id)

    def set_candidate_result(self, ev: CandidateResultEvent) -> None:
        self.variant_lbl.setText(ev.variant_id)
        if ev.status.upper() == "PASS":
            self.set_border_tone("green")
            set_badge(self.status_badge, "PASS · SHIPPED", "green")
            self.progress.setVisible(False)
            self.kv.set_value("Status", "Gate passed", tone="green")
            self.kv.set_value("Exp. Quality", f"{ev.lb_avg * 100:.1f}%", tone="green")
            self.kv.set_value("Exported", f"{ev.artifact_bytes / (1024**3):.2f} GB (verified)")
        else:
            self.set_border_tone("amber")
            set_badge(self.status_badge, f"{ev.status.upper()}", "red")
            self.kv.set_value("Status", f"Rejected ({ev.status})", tone="red")
            self.kv.set_value("Exp. Quality", f"{ev.lb_avg * 100:.1f}%", tone="amber")
            self.kv.set_value("Exported", "0 B (Discarded in RAM)", tone="green")


class RunPage(QWidget):
    """Screen 8: Live Optimization Run matching quantlab_ui_mockup.html."""

    cancel_requested = Signal()
    resume_requested = Signal()
    take_exam_again_clicked = Signal(dict)
    take_topic_exam_clicked = Signal(dict)
    skip_exam_clicked = Signal()
    view_report_clicked = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")
        self._has_pre_exam = False
        self._sealed_artifacts: list[dict] = []
        self._track_cards: dict[str, _TrackCard] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        self.eta_badge = make_badge("Idle", "blue")
        self.header = PageHeader(
            "Live Optimization Run",
            "Optimizing each selected format and verifying model quality in real time.",
            right_widget=self.eta_badge,
        )
        root.addWidget(self.header)

        self.status_banner = Banner(
            "Ready for Optimization",
            "Configure a model on Select Model and run Pre-Run Simulation to start an optimization job.",
            tone="blue",
            badge_text="Idle",
        )
        root.addWidget(self.status_banner)

        # 4-Column Telemetry KPI Grid
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)

        self.kpi_vram = self._make_kpi_card("Active VRAM", "—")
        self.kpi_ram = self._make_kpi_card("Host RAM Avail", "—")
        self.kpi_rejected = self._make_kpi_card("Rejected Disk Writes", "0.0 GB", tone="green")
        self.kpi_mode = self._make_kpi_card("Execution Mode", "Local")
        for c in (self.kpi_vram[0], self.kpi_ram[0], self.kpi_rejected[0], self.kpi_mode[0]):
            kpi_row.addWidget(c, 1)
        root.addLayout(kpi_row)

        # 3-Column Live Track Cards
        self.tracks_row = QHBoxLayout()
        self.tracks_row.setSpacing(12)
        root.addLayout(self.tracks_row)
        self._rebuild_track_cards(("fp8", "gguf", "awq"))

        # Compact Live Progress + Candidate Ledger Card
        self.progress_card = Card("Stage Progress & Candidate Gate Ledger")
        prog_row = QHBoxLayout()
        self.stage_label = QLabel("Idle")
        self.stage_label.setObjectName("strongText")
        self.eta_label = QLabel("ETA: — | Host Status: —")
        self.eta_label.setObjectName("smallMuted")
        prog_row.addWidget(self.stage_label, 1)
        prog_row.addWidget(self.eta_label)
        self.progress_card.body_layout.addLayout(prog_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_card.body_layout.addWidget(self.progress_bar)

        self.cand_table = QTableWidget(0, 6)
        self.cand_table.setHorizontalHeaderLabels(
            ["Codec", "Variant", "Status", "Exp. Quality", "Ratio", "Size (MB)"]
        )
        self.cand_table.verticalHeader().setVisible(False)
        self.cand_table.setShowGrid(False)
        self.cand_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.cand_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        chdr = self.cand_table.horizontalHeader()
        chdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.cand_table.setMinimumHeight(110)
        self.cand_table.setMaximumHeight(180)
        self.progress_card.body_layout.addWidget(self.cand_table)
        root.addWidget(self.progress_card)

        # Post-Optimization Action Card (preserved attributes for unit/e2e tests!)
        self.post_exam_box = Card(
            "Optimization Finished — Evaluate Your Optimized Model?",
            border_tone="green",
        )
        self.post_exam_hint = QLabel("")
        self.post_exam_hint.setObjectName("smallMuted")
        self.post_exam_hint.setWordWrap(True)
        self.post_exam_box.body_layout.addWidget(self.post_exam_hint)

        pick_row = QHBoxLayout()
        pick_lbl = QLabel("Shipped Artifact:")
        pick_lbl.setObjectName("smallMuted")
        self.artifact_combo = QComboBox()
        pick_row.addWidget(pick_lbl)
        pick_row.addWidget(self.artifact_combo, 1)
        self.post_exam_box.body_layout.addLayout(pick_row)

        pe_btns = QHBoxLayout()
        self.view_report_btn = make_button("View Sealed Report")
        self.view_report_btn.clicked.connect(self._on_view_report)
        self.skip_exam_btn = make_button("Skip")
        self.skip_exam_btn.clicked.connect(self.skip_exam_clicked.emit)
        self.take_exam_again_btn = make_button("Take Exam Again →", variant="primary")
        self.take_exam_again_btn.clicked.connect(self._on_take_again)
        self.take_topic_exam_btn = make_button("Take Model Exam →", variant="primary")
        self.take_topic_exam_btn.clicked.connect(self._on_take_topic)
        pe_btns.addWidget(self.view_report_btn)
        pe_btns.addStretch()
        pe_btns.addWidget(self.skip_exam_btn)
        pe_btns.addWidget(self.take_exam_again_btn)
        pe_btns.addWidget(self.take_topic_exam_btn)
        self.post_exam_box.body_layout.addLayout(pe_btns)
        self.post_exam_box.setVisible(False)
        root.addWidget(self.post_exam_box)

        root.addSpacing(4)

        # Footer ScreenActions matching Screen 8
        foot_note = QLabel("Temporary run logs are stored in memory only.")
        foot_note.setObjectName("smallMuted")
        self.cancel_btn = make_button("Cancel Run Safely", variant="danger", small=True)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        self.resume_btn = make_button("Resume Interrupted Run", variant="primary", small=True)
        self.resume_btn.setVisible(False)
        self.resume_btn.clicked.connect(self.resume_requested.emit)
        self.jump_report_btn = make_button("View Report →", variant="primary")
        self.jump_report_btn.setEnabled(False)
        self.jump_report_btn.clicked.connect(self._on_view_report)
        root.addWidget(ScreenActions(foot_note, [self.cancel_btn, self.resume_btn, self.jump_report_btn]))
        # Hide Cancel button completely whenever no optimization job is actively running
        self.cancel_btn.hide()
        root.addStretch()

    @staticmethod
    def _make_kpi_card(title: str, value: str, *, tone: str = "") -> tuple[Card, QLabel]:
        c = Card(compact=True)
        t = QLabel(title)
        t.setObjectName("smallMuted")
        v = QLabel(value)
        v.setObjectName("monoValue")
        if tone:
            v.setProperty("tone", tone)
        c.body_layout.addWidget(t)
        c.body_layout.addWidget(v)
        return c, v

    def _rebuild_track_cards(self, codecs: Sequence[str]) -> None:
        norm = [cid.lower() for cid in (codecs or ("fp8", "gguf", "awq"))]
        if list(self._track_cards.keys()) == norm:
            for tc in self._track_cards.values():
                tc.reset()
            return
        self._track_cards.clear()
        while self.tracks_row.count():
            item = self.tracks_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        for idx, cid in enumerate(norm, start=1):
            tc = _TrackCard(idx, cid)
            self._track_cards[cid] = tc
            self.tracks_row.addWidget(tc, 1)

    def reset_for_job(
        self,
        job_id: str,
        *,
        has_pre_exam: bool,
        codecs: Sequence[str] = ("fp8", "gguf", "awq"),
        execution_mode: str = "Local",
    ) -> None:
        self._has_pre_exam = has_pre_exam
        self._sealed_artifacts.clear()
        self.artifact_combo.clear()
        self.cand_table.setRowCount(0)
        self.progress_bar.setValue(0)
        self._rebuild_track_cards(codecs)

        self.kpi_mode[1].setText(execution_mode)
        self.kpi_rejected[1].setText("0.0 GB")
        self.stage_label.setText(f"Job {job_id}: starting…")
        self.eta_label.setText("ETA: calculating…")
        set_badge(self.eta_badge, "Remaining ETA: calculating…", "blue")
        self.status_banner.set_banner(
            "Optimizing Locally on Your GPU" if execution_mode == "Local" else "Optimizing on Cloud Server",
            "Model profiling is running and each format is quantized and verified in memory before writing final files.",
            tone="green",
            badge_text="Running",
        )
        self.cancel_btn.setVisible(True)
        self.cancel_btn.setEnabled(True)
        self.resume_btn.setVisible(False)
        self.jump_report_btn.setEnabled(False)
        self.post_exam_box.setVisible(False)

    def on_exam_started(self, topics: Sequence[str], suite_mode: str) -> None:
        t_str = ", ".join(topics) if topics else "selected topics"
        self.stage_label.setText(f"Running Topic Exam ({suite_mode}): {t_str}…")
        set_badge(self.eta_badge, f"Exam Running ({suite_mode})", "blue")
        self.status_banner.set_banner(
            "Model Topic Exam In Progress",
            f"Evaluating {t_str} ({suite_mode} mode) in the worker container…",
            tone="blue",
            badge_text="Exam",
        )

    def on_worker_crashed(self, exit_code: int, stderr_tail: str = "") -> None:
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        self.resume_btn.setVisible(True)
        set_badge(self.eta_badge, f"Worker Exited ({exit_code})", "red")
        detail = f" ({stderr_tail[-180:]})" if stderr_tail else ""
        self.status_banner.set_banner(
            "Worker Container Exited Unexpectedly",
            f"The Docker worker exited with code {exit_code}{detail}. Click Resume Interrupted Run to recover completed tracks and clean up unsealed staging files.",
            tone="red",
            badge_text="Interrupted",
        )

    def on_stage_started(self, ev: StageStartedEvent) -> None:
        self.stage_label.setText(f"Running {ev.stage_id} ({ev.track_id})")
        tc = self._track_cards.get(ev.track_id.lower())
        if tc is not None:
            tc.set_running(ev.stage_id, 5)

    def on_stage_progress(self, ev: StageProgressEvent) -> None:
        pct = max(0, min(100, round(ev.fraction * 100)))
        self.progress_bar.setValue(pct)
        tc = self._track_cards.get(ev.track_id.lower())
        if tc is not None:
            tc.set_running(ev.stage_id, pct)
        if ev.eta_seconds is not None:
            eta_str = f"Remaining ETA: {_fmt_eta(ev.eta_seconds)}"
            set_badge(self.eta_badge, eta_str, "blue")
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
        self.kpi_ram[1].setText(f"{ram_gb:.1f} GB")
        self.eta_label.setText(
            f"{self.eta_label.text().split('|')[0].strip()} | "
            f"/export free: {exp_gb:.1f} GiB | RAM avail: {ram_gb:.1f} GiB"
        )

    def on_candidate_result(self, ev: CandidateResultEvent) -> None:
        row = self.cand_table.rowCount()
        self.cand_table.insertRow(row)
        self.cand_table.setItem(row, 0, QTableWidgetItem(ev.codec_id.upper()))
        self.cand_table.setItem(row, 1, QTableWidgetItem(ev.variant_id))
        self.cand_table.setItem(row, 2, QTableWidgetItem(ev.status))
        self.cand_table.setItem(row, 3, QTableWidgetItem(f"{ev.lb_avg * 100:.1f}%"))
        self.cand_table.setItem(row, 4, QTableWidgetItem(f"{ev.ratio_avg * 100:.1f}%"))
        self.cand_table.setItem(row, 5, QTableWidgetItem(f"{ev.artifact_bytes / 1e6:.1f}"))

        tc = self._track_cards.get(ev.codec_id.lower())
        if tc is not None:
            tc.set_candidate_result(ev)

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
        self.artifact_combo.addItem(f"{ev.codec_id.upper()} ({ev.variant_id})", art)
        self.jump_report_btn.setEnabled(True)

    def on_job_finished(self, ev: JobFinishedEvent, *, has_pre_exam: bool) -> None:
        self._has_pre_exam = has_pre_exam
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        status_up = ev.status.upper()
        self.resume_btn.setVisible(status_up in ("CANCELLED", "PARTIAL", "FAILED"))
        self.progress_bar.setValue(100 if status_up == "COMPLETE" else self.progress_bar.value())
        self.stage_label.setText(f"Job {ev.job_id} finished: {ev.status} ({ev.elapsed_seconds:.1f}s)")

        if ev.sealed_artifacts and not self._sealed_artifacts:
            for art in ev.sealed_artifacts:
                self._sealed_artifacts.append(dict(art))
                self.artifact_combo.addItem(
                    f"{str(art.get('codec_id', '')).upper()} ({art.get('variant_id')})", dict(art)
                )

        if status_up == "CANCELLED":
            set_badge(self.eta_badge, "Job Status: CANCELLED", "red")
            self.status_banner.set_banner(
                "Run Cancelled Safely",
                "Optimization stopped cleanly and all incomplete temporary files were removed. Any already-finished formats remain intact.",
                tone="red",
                badge_text="Cancelled",
            )
        elif self._sealed_artifacts:
            set_badge(self.eta_badge, f"Complete ({ev.elapsed_seconds:.1f}s)", "green")
            self.status_banner.set_banner(
                f"Optimization Complete — {len(self._sealed_artifacts)} Format(s) Shipped",
                "Verified artifacts have been sealed safely to your export folder.",
                tone="green",
                badge_text="Complete",
            )
        else:
            set_badge(self.eta_badge, f"Finished: {status_up}", "amber")
            self.status_banner.set_banner(
                "Optimization Finished — 0 Formats Shipped",
                "No candidate cleared the configured statistical quality gate. Zero bytes were exported.",
                tone="red",
                badge_text="0 Shipped",
            )

        if self._sealed_artifacts:
            self.jump_report_btn.setEnabled(True)
            self.post_exam_box.setVisible(True)
            self.take_exam_again_btn.setVisible(has_pre_exam)
            self.take_topic_exam_btn.setVisible(not has_pre_exam)
            if has_pre_exam:
                self.post_exam_hint.setText(
                    "Re-run the exact same Model Exam on your optimized model to compare before vs. after scores."
                )
            else:
                self.post_exam_hint.setText(
                    "Take a Model Exam on your optimized model (standalone scores + model size before/after)."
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
