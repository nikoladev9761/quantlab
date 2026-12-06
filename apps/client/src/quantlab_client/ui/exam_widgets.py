"""Shared TopicSelectionWidget & ExamScoreCardWidget for pre/post Topic Exams (§2.2, §5.1)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.ir.exam import TOPIC_LABELS, ExamReportCard, ExamSpec, TopicId

_NO_BASELINE_WARNING_TEXT = (
    "No original model exam was performed—results will be shown standalone "
    "without an original exam score comparison."
)


class TopicSelectionWidget(QWidget):
    """Single shared DRY topic selector used for both Pre-Exam and Post-Exam Case B."""

    run_exam_requested = Signal(object)  # ExamSpec
    cancel_requested = Signal()

    def __init__(
        self,
        *,
        show_no_baseline_warning: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._show_no_baseline_warning = show_no_baseline_warning

        root = QVBoxLayout(self)
        root.setSpacing(10)

        self.no_baseline_warning_banner = QLabel(_NO_BASELINE_WARNING_TEXT)
        self.no_baseline_warning_banner.setObjectName("warningBanner")
        self.no_baseline_warning_banner.setWordWrap(True)
        self.no_baseline_warning_banner.setVisible(show_no_baseline_warning)
        root.addWidget(self.no_baseline_warning_banner)

        topics_box = QGroupBox("Select Plain-English Exam Topics (Option A Gate)")
        topics_layout = QVBoxLayout(topics_box)
        self.topic_checkboxes: dict[TopicId, QCheckBox] = {}
        for tid, label in TOPIC_LABELS.items():
            cb = QCheckBox(label)
            cb.setChecked(tid in ("math_logic", "coding_cs", "commonsense_reading"))
            cb.stateChanged.connect(self._update_option_a_hint)
            self.topic_checkboxes[tid] = cb
            topics_layout.addWidget(cb)

        self.option_a_hint_label = QLabel("")
        self.option_a_hint_label.setWordWrap(True)
        self.option_a_hint_label.setStyleSheet("color: #38bdf8; font-size: 12px;")
        topics_layout.addWidget(self.option_a_hint_label)
        root.addWidget(topics_box)

        mode_box = QGroupBox("Evaluation Mode")
        mode_layout = QVBoxLayout(mode_box)
        self.full_mode_radio = QRadioButton(
            "Full Baseline Mode (Recommended — 100% BaselineCache reuse)"
        )
        self.dev_mode_radio = QRadioButton(
            "Quick Preview (Deterministic subset inside 80% scoring split)"
        )
        self.full_mode_radio.setChecked(True)
        self._mode_group = QButtonGroup(self)
        self._mode_group.addButton(self.full_mode_radio)
        self._mode_group.addButton(self.dev_mode_radio)
        mode_layout.addWidget(self.full_mode_radio)
        mode_layout.addWidget(self.dev_mode_radio)
        root.addWidget(mode_box)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.cancel_btn = QPushButton("Back")
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        self.run_exam_btn = QPushButton("Run Topic Exam")
        self.run_exam_btn.setObjectName("primaryBtn")
        self.run_exam_btn.clicked.connect(self._on_run_clicked)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.run_exam_btn)
        root.addLayout(btn_row)

        self._update_option_a_hint()

    def set_show_no_baseline_warning(self, visible: bool) -> None:
        self._show_no_baseline_warning = bool(visible)
        self.no_baseline_warning_banner.setVisible(self._show_no_baseline_warning)

    def _update_option_a_hint(self) -> None:
        selected = self.selected_topics()
        self.run_exam_btn.setEnabled(len(selected) > 0)
        if "math_logic" in selected:
            self.option_a_hint_label.setText(
                "Option A active: 'Math & Logic' automatically enables +extended (GSM8K) "
                "and enforces LB(r_u) >= F on all informative selected topics."
            )
        else:
            self.option_a_hint_label.setText(
                "Option A active: full core-v2 plus LB(r_u) >= F on every informative selected topic."
            )

    def selected_topics(self) -> tuple[TopicId, ...]:
        return tuple(tid for tid, cb in self.topic_checkboxes.items() if cb.isChecked())

    def selected_spec(self) -> ExamSpec:
        mode = "full" if self.full_mode_radio.isChecked() else "dev"
        return ExamSpec(selected_topics=self.selected_topics(), suite_mode=mode)  # type: ignore[arg-type]

    def set_spec(self, spec: ExamSpec) -> None:
        wanted = set(spec.selected_topics)
        for tid, cb in self.topic_checkboxes.items():
            cb.setChecked(tid in wanted)
        if spec.suite_mode == "full":
            self.full_mode_radio.setChecked(True)
        else:
            self.dev_mode_radio.setChecked(True)
        self._update_option_a_hint()

    def _on_run_clicked(self) -> None:
        topics = self.selected_topics()
        if not topics:
            return
        self.run_exam_requested.emit(self.selected_spec())


class ExamScoreCardWidget(QWidget):
    """Renders a standalone ExamReportCard (1.0-10.0) with [ Optimize Model ] / [ Cancel ]."""

    optimize_clicked = Signal(object)  # ExamReportCard
    cancel_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._card: ExamReportCard | None = None

        root = QVBoxLayout(self)
        root.setSpacing(10)

        self.header_label = QLabel("Topic Exam Results")
        self.header_label.setStyleSheet("font-size: 16px; font-weight: 700;")
        root.addWidget(self.header_label)

        self.overall_label = QLabel("Overall Average: — / 10.0")
        self.overall_label.setStyleSheet("font-size: 20px; font-weight: 700; color: #34d399;")
        root.addWidget(self.overall_label)

        self.extended_badge = QLabel("")
        self.extended_badge.setObjectName("infoBanner")
        self.extended_badge.setVisible(False)
        root.addWidget(self.extended_badge)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Topic", "Score (1.0–10.0)", "Raw Acc", "Items", "Floor Note"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        root.addWidget(self.table)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel_clicked.emit)
        self.optimize_btn = QPushButton("Optimize Model")
        self.optimize_btn.setObjectName("primaryBtn")
        self.optimize_btn.clicked.connect(self._on_optimize)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.optimize_btn)
        root.addLayout(btn_row)

    def set_report_card(self, card: ExamReportCard) -> None:
        self._card = card
        self.overall_label.setText(f"Overall Average: {card.overall_score_10:.1f} / 10.0")
        if card.auto_enable_extended:
            self.extended_badge.setText("Option A: +extended (GSM8K) will be auto-enabled during optimization.")
            self.extended_badge.setVisible(True)
        else:
            self.extended_badge.setVisible(False)

        self.table.setRowCount(len(card.topics))
        for r, tc in enumerate(card.topics):
            self.table.setItem(r, 0, QTableWidgetItem(tc.label))
            s_item = QTableWidgetItem(f"{tc.score_10:.1f}")
            s_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(r, 1, s_item)
            self.table.setItem(r, 2, QTableWidgetItem(f"{tc.raw_accuracy * 100:.1f}%"))
            self.table.setItem(r, 3, QTableWidgetItem(str(tc.n_items)))
            note = "F_small=0.85 (<800)" if tc.small_slice_floor_used else "F=0.90"
            self.table.setItem(r, 4, QTableWidgetItem(note))

    def _on_optimize(self) -> None:
        if self._card is not None:
            self.optimize_clicked.emit(self._card)
