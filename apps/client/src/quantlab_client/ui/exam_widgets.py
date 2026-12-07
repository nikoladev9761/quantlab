"""Screens 6 & 7: Model Exam Topic Selection & Scorecard (§2.2, §5.1)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.ir.exam import TOPIC_LABELS, ExamReportCard, ExamSpec, TopicId

from quantlab_client.ui.components import (
    Banner,
    Card,
    PageHeader,
    ScreenActions,
    SelectableRadioCard,
    SelectableTopicCard,
    make_badge,
    make_button,
    set_badge,
)

_TOPIC_META: dict[TopicId, tuple[str, str, str]] = {
    "math_logic": (
        "GSM8K + MMLU algebra, calculus, formal logic",
        "Auto-enables GSM8K",
        "amber",
    ),
    "coding_cs": (
        "MMLU CS/ML/security/logic + MBPP / HumanEval+",
        "800+ scoring items",
        "blue",
    ),
    "science_engineering": (
        "ARC-Challenge + MMLU physics, chemistry, biology, EE",
        "",
        "blue",
    ),
    "business_finance_law": (
        "MMLU econometrics, accounting, professional law",
        "",
        "blue",
    ),
    "medicine_health": (
        "MMLU clinical knowledge, medicine, anatomy, virology",
        "",
        "blue",
    ),
    "history_humanities": (
        "MMLU world/US history, philosophy, moral scenarios",
        "",
        "blue",
    ),
    "commonsense_reading": (
        "HellaSwag + WinoGrande",
        "",
        "blue",
    ),
}


class TopicSelectionWidget(QWidget):
    """Screen 6: Shared DRY Model Exam Topic Selector for Pre-Exam and Post-Exam Case B."""

    run_exam_requested = Signal(object)  # ExamSpec
    cancel_requested = Signal()

    def __init__(
        self,
        *,
        show_no_baseline_warning: bool = False,
        model_ready: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")
        self._show_no_baseline_warning = show_no_baseline_warning
        self._model_ready = model_ready

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        self.count_badge = make_badge("0 Topics Selected", "muted")
        self.header = PageHeader(
            "Model Exam — Topic Selection",
            "Choose the topics that matter most to benchmark your model before optimizing.",
            right_widget=self.count_badge,
        )
        root.addWidget(self.header)

        # Pre-exam info banner (added to layout BEFORE hide/show so it never flashes top-level)
        self.pre_exam_banner = Banner(
            "Test Your Model Before Optimization",
            "Pick the topics you want to verify. Selecting Math & Logic automatically includes extended reasoning tests (GSM8K).",
            tone="blue",
            badge_text="Pre-Optimization",
            parent=self,
        )
        root.addWidget(self.pre_exam_banner)
        if show_no_baseline_warning:
            self.pre_exam_banner.hide()

        # Post-exam (no prior baseline) warning banner — attribute preserved for unit/e2e tests
        self.no_baseline_warning_banner = Banner(
            "No Original Model Exam on File",
            "You skipped the pre-optimization exam, so results will be shown standalone without a before-and-after score comparison. Model size savings will still be displayed.",
            tone="amber",
            badge_text="Standalone Exam",
            parent=self,
        )
        root.addWidget(self.no_baseline_warning_banner)
        if not show_no_baseline_warning:
            self.no_baseline_warning_banner.hide()

        # 2-column selectable topic cards grid (unchecked by default so user picks topics)
        topic_grid = QGridLayout()
        topic_grid.setContentsMargins(0, 0, 0, 0)
        topic_grid.setSpacing(8)
        self.topic_checkboxes: dict[TopicId, QCheckBox] = {}
        self.topic_cards: dict[TopicId, SelectableTopicCard] = {}

        for idx, (tid, label) in enumerate(TOPIC_LABELS.items()):
            desc, badge_txt, badge_tone = _TOPIC_META.get(tid, ("", "", "blue"))
            card = SelectableTopicCard(
                label,
                desc,
                badge_text=badge_txt,
                badge_tone=badge_tone,
                checked=False,
                parent=self,
            )
            card.checkbox.stateChanged.connect(self._update_option_a_hint)
            self.topic_checkboxes[tid] = card.checkbox
            self.topic_cards[tid] = card
            topic_grid.addWidget(card, idx // 2, idx % 2)
        root.addLayout(topic_grid)

        # Exam Depth Mode card (2-column radio cards)
        mode_card = Card("Exam Depth Mode")
        mode_row = QHBoxLayout()
        mode_row.setSpacing(10)

        self.full_mode_card = SelectableRadioCard(
            "Full Baseline Mode (Recommended)",
            "Reuses 100% of answered baseline tasks in RAM — saves ~26 min during optimization.",
            checked=True,
        )
        self.dev_mode_card = SelectableRadioCard(
            "Quick Preview",
            "Runs a fast subset of questions for a quick spot-check before or after optimization.",
            checked=False,
        )
        self.full_mode_radio = self.full_mode_card.radio
        self.dev_mode_radio = self.dev_mode_card.radio

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_group.addButton(self.full_mode_radio)
        self._mode_group.addButton(self.dev_mode_radio)

        mode_row.addWidget(self.full_mode_card, 1)
        mode_row.addWidget(self.dev_mode_card, 1)
        mode_card.body_layout.addLayout(mode_row)
        root.addWidget(mode_card)

        root.addSpacing(4)

        # Footer ScreenActions
        self.cancel_btn = make_button("← Back")
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        self.run_exam_btn = make_button("Run Model Exam →", variant="primary")
        self.run_exam_btn.clicked.connect(self._on_run_clicked)
        root.addWidget(ScreenActions(self.cancel_btn, [self.run_exam_btn]))
        root.addStretch()

        self._update_option_a_hint()

    def set_show_no_baseline_warning(self, visible: bool) -> None:
        self._show_no_baseline_warning = bool(visible)
        self.no_baseline_warning_banner.setVisible(self._show_no_baseline_warning)
        self.pre_exam_banner.setVisible(not self._show_no_baseline_warning)
        if self._show_no_baseline_warning:
            self.header.set_title(
                "Model Exam — Topic Selection",
                "Choose topics to evaluate your optimized model in standalone mode.",
            )
        else:
            self.header.set_title(
                "Model Exam — Topic Selection",
                "Choose the topics that matter most to benchmark your model before optimizing.",
            )

    def set_model_ready(self, ready: bool) -> None:
        self._model_ready = bool(ready)
        self._update_option_a_hint()

    def _update_option_a_hint(self) -> None:
        selected = self.selected_topics()
        n = len(selected)
        set_badge(self.count_badge, f"{n} Topic{'s' if n != 1 else ''} Selected", "purple" if n > 0 else "muted")
        can_run = self._model_ready and n > 0
        self.run_exam_btn.setEnabled(can_run)
        if not self._model_ready:
            self.run_exam_btn.setToolTip("Select and inspect a model first on the Select Model step.")
        elif n == 0:
            self.run_exam_btn.setToolTip("Select at least one topic to run a Model Exam.")
        else:
            self.run_exam_btn.setToolTip("")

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
    """Screen 7: Model Exam Scorecard (1.0–10.0) matching quantlab_ui_mockup.html."""

    optimize_clicked = Signal(object)  # ExamReportCard
    cancel_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")
        self._card: ExamReportCard | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        # Header with right-aligned Overall Average metric
        score_box = QWidget()
        sb_col = QVBoxLayout(score_box)
        sb_col.setContentsMargins(0, 0, 0, 0)
        sb_col.setSpacing(0)
        ov_title = QLabel("Overall Average")
        ov_title.setObjectName("smallMuted")
        ov_title.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.overall_label = QLabel("— / 10.0")
        self.overall_label.setObjectName("bigMetric")
        self.overall_label.setProperty("tone", "green")
        self.overall_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        sb_col.addWidget(ov_title)
        sb_col.addWidget(self.overall_label)

        self.header = PageHeader(
            "Model Exam Scorecard",
            "Baseline scores (1.0–10.0) before optimization.",
            right_widget=score_box,
        )
        root.addWidget(self.header)

        self.status_banner = Banner(
            "Model Exam Complete — Ready to Optimize",
            "Your baseline scores are cached in memory for zero-waste reuse. Continuing will protect all selected topics alongside your overall quality target.",
            tone="green",
            badge_text="Ready",
        )
        root.addWidget(self.status_banner)

        # Scorecard Table inside Card
        table_card = Card()
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Topic", "Score (1–10)", "Raw Acc", "Chance", "Items", "Protection Level"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3, 4):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumHeight(210)
        table_card.body_layout.addWidget(self.table)
        root.addWidget(table_card)

        root.addSpacing(4)

        self.cancel_btn = make_button("Cancel & Return")
        self.cancel_btn.clicked.connect(self.cancel_clicked.emit)
        self.optimize_btn = make_button("Optimize Model →", variant="primary")
        self.optimize_btn.clicked.connect(self._on_optimize)
        root.addWidget(ScreenActions(self.cancel_btn, [self.optimize_btn]))
        root.addStretch()

    def set_report_card(self, card: ExamReportCard, *, model_label: str = "") -> None:
        self._card = card
        self.overall_label.setText(f"{card.overall_score_10:.1f} / 10.0")
        if model_label:
            self.header.set_title("Model Exam Scorecard", f"Baseline scores (1.0–10.0) for {model_label} before optimization.")

        has_noninf = any(not t.informative for t in card.topics)
        has_small = any(t.small_slice_floor_used for t in card.topics)
        if has_noninf or has_small:
            self.status_banner.set_banner(
                "Some Topics Have Adjusted Protection",
                "Topics near random guessing won't block optimization, and topics with fewer than 800 items use an 85% safety floor to avoid false failures.",
                tone="amber",
                badge_text="Adjusted",
            )
        else:
            extra = " Extended reasoning (GSM8K) is automatically enabled." if card.auto_enable_extended else ""
            self.status_banner.set_banner(
                "Model Exam Complete — Ready to Optimize",
                f"Your baseline scores are cached in memory for zero-waste reuse. Continuing will protect all {len(card.topics)} selected topics alongside your overall quality target.{extra}",
                tone="green",
                badge_text=f"{card.overall_score_10:.1f} / 10.0",
            )

        self.table.setRowCount(len(card.topics))
        for r, tc in enumerate(card.topics):
            self.table.setRowHeight(r, 40)
            name_item = QTableWidgetItem(tc.label)
            f = name_item.font()
            f.setBold(True)
            name_item.setFont(f)
            self.table.setItem(r, 0, name_item)

            score_item = QTableWidgetItem(f"{tc.score_10:.1f} / 10.0")
            score_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            score_item.setFont(f)
            self.table.setItem(r, 1, score_item)

            raw_item = QTableWidgetItem(f"{tc.raw_accuracy * 100:.1f}%")
            raw_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(r, 2, raw_item)

            ch_item = QTableWidgetItem(f"{tc.chance_baseline * 100:.1f}%")
            ch_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(r, 3, ch_item)

            n_item = QTableWidgetItem(f"{tc.n_items:,}")
            n_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(r, 4, n_item)

            if not tc.informative:
                b_txt, b_tone = "Not Protected (near guessing)", "muted"
            elif tc.small_slice_floor_used:
                b_txt, b_tone = "Small Topic (≥ 85% floor)", "amber"
            else:
                b_txt, b_tone = "Protected (≥ 90%)", "green"

            cell_w = QWidget()
            cell_l = QHBoxLayout(cell_w)
            cell_l.setContentsMargins(6, 4, 6, 4)
            cell_l.addWidget(make_badge(b_txt, b_tone))
            cell_l.addStretch()
            self.table.setCellWidget(r, 5, cell_w)

    def _on_optimize(self) -> None:
        if self._card is not None:
            self.optimize_clicked.emit(self._card)
