"""Screen 12: Statistics (Cloud Quotas & Local Job History) matching quantlab_ui_mockup.html."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from quantlab_client.services.job_store import JobStore
from quantlab_client.ui.components import (
    Banner,
    Card,
    PageHeader,
    ScreenActions,
    make_button,
    repolish,
)


class _QuotaCard(Card):
    """Single quota card matching Screen 12's 3-column quota display."""

    def __init__(self, title: str, tone: str, parent: QWidget | None = None) -> None:
        super().__init__(parent=parent)
        self._tone = tone
        self.title_l = QLabel(title)
        self.title_l.setObjectName("smallMuted")
        self.value_l = QLabel("— / —")
        self.value_l.setObjectName("bigMetric")
        self.value_l.setStyleSheet("font-size: 20px;")
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setProperty("tone", tone)
        self.note_l = QLabel("Requires active API key")
        self.note_l.setObjectName("smallMuted")
        self.note_l.setWordWrap(True)

        self.body_layout.addWidget(self.title_l)
        self.body_layout.addWidget(self.value_l)
        self.body_layout.addWidget(self.bar)
        self.body_layout.addWidget(self.note_l)

    def set_data(self, value_text: str, pct: int | None, note: str) -> None:
        self.value_l.setText(value_text)
        if pct is None:
            self.bar.setVisible(False)
            self.value_l.setProperty("tone", "dim")
        else:
            self.bar.setVisible(True)
            self.bar.setValue(max(0, min(100, pct)))
            self.value_l.setProperty("tone", "")
        repolish(self.value_l)
        self.note_l.setText(note)


class StatisticsPage(QWidget):
    """Screen 12: Statistics (Cloud Quotas & Recent Jobs)."""

    manage_key_clicked = Signal()
    select_model_clicked = Signal()
    resume_job_requested = Signal(object)  # StoredJobRecord

    def __init__(self, job_store: JobStore, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")
        self._job_store = job_store

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        self.manage_btn = make_button("Manage API Key in Settings", small=True)
        self.manage_btn.clicked.connect(self.manage_key_clicked.emit)
        self.header = PageHeader(
            "Statistics",
            "Track monthly Cloud optimization jobs, Cloud Model Exams, and GPU-hour consumption.",
            right_widget=self.manage_btn,
        )
        root.addWidget(self.header)

        self.banner = Banner(
            "Local-Only Mode — No Active Cloud Key",
            "Cloud monthly quotas are unavailable without an API key. Local jobs do not consume cloud quota.",
            tone="blue",
        )
        root.addWidget(self.banner)

        # 3-Column Quota Cards
        quota_row = QHBoxLayout()
        quota_row.setSpacing(12)
        self.jobs_card = _QuotaCard("Server Jobs / Month", "blue")
        self.exams_card = _QuotaCard("Cloud Exams / Month", "purple")
        self.hours_card = _QuotaCard("GPU Hours Used", "green")
        quota_row.addWidget(self.jobs_card, 1)
        quota_row.addWidget(self.exams_card, 1)
        quota_row.addWidget(self.hours_card, 1)
        root.addLayout(quota_row)

        # Recent Local Job History Card
        history_card = Card("Recent Optimization Jobs (Local Store)")
        self.history_table = QTableWidget(0, 6)
        self.history_table.setHorizontalHeaderLabels(
            ["Job ID", "Model Source", "Formats", "Suite", "Status", "Action"]
        )
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setShowGrid(False)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.history_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        hdr = self.history_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (2, 3, 4, 5):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.setMinimumHeight(140)
        history_card.body_layout.addWidget(self.history_table)
        root.addWidget(history_card)

        root.addSpacing(4)

        self.back_btn = make_button("← Select Model")
        self.back_btn.clicked.connect(self.select_model_clicked.emit)
        self.settings_btn = make_button("Open Settings →", variant="primary")
        self.settings_btn.clicked.connect(self.manage_key_clicked.emit)
        root.addWidget(ScreenActions(self.back_btn, [self.settings_btn]))
        root.addStretch()

        self.set_key_state("offline")
        self.refresh_history()

    def set_key_state(self, state: str) -> None:
        if state == "active":
            self.banner.set_banner(
                "Cloud Usage & Monthly Quotas",
                "Active monthly allowances for your QuantLab API key.",
                tone="green",
                badge_text="Active",
            )
            self.jobs_card.set_data("0 / 15", 0, "15 cloud optimization jobs remaining")
            self.exams_card.set_data("0 / 25", 0, "Separate quota — never burns job quota")
            self.hours_card.set_data("0.0 / 40.0 h", 0, "40.0 GPU-hours remaining this cycle")
        elif state == "revoked":
            self.banner.set_banner(
                "API Key Rejected (401) — Cloud Quotas Unavailable",
                "Your API key is revoked or expired. Update your key in Settings to restore Cloud Jobs and Cloud Exams.",
                tone="red",
                badge_text="HTTP 401",
            )
            self.jobs_card.set_data("— / —", None, "Disabled for revoked key")
            self.exams_card.set_data("— / —", None, "Disabled for revoked key")
            self.hours_card.set_data("— / —", None, "Local runs remain unrestricted")
        else:
            self.banner.set_banner(
                "Local-Only Mode — No Active Cloud Key",
                "Cloud monthly quotas are unavailable without an API key. Local jobs do not consume cloud quota.",
                tone="blue",
                badge_text="Local-Only",
            )
            self.jobs_card.set_data("— / —", None, "Requires active API key")
            self.exams_card.set_data("— / —", None, "Requires active API key")
            self.hours_card.set_data("— / —", None, "Local runs have no hour cap")

    def refresh_history(self) -> None:
        jobs = self._job_store.list_jobs()[:10]
        self.history_table.setRowCount(len(jobs))
        for r, rec in enumerate(jobs):
            self.history_table.setRowHeight(r, 34)
            self.history_table.setItem(r, 0, QTableWidgetItem(rec.job_id))
            self.history_table.setItem(r, 1, QTableWidgetItem(rec.model_source))
            self.history_table.setItem(r, 2, QTableWidgetItem(", ".join(c.upper() for c in rec.codecs)))
            self.history_table.setItem(r, 3, QTableWidgetItem(rec.suite))
            st_item = QTableWidgetItem(rec.status)
            st_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.history_table.setItem(r, 4, st_item)
            if rec.status.upper() in ("RUNNING", "CANCELLED", "PARTIAL", "FAILED"):
                res_btn = make_button("Resume", variant="primary", small=True)
                res_btn.clicked.connect(lambda _checked=False, _rec=rec: self.resume_job_requested.emit(_rec))
                self.history_table.setCellWidget(r, 5, res_btn)
            else:
                done_item = QTableWidgetItem("—")
                done_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.history_table.setItem(r, 5, done_item)
