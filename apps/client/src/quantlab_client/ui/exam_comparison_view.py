"""Screen 11: Model Exam Comparison View (§2.2, §5.1).

Strictly scopes 'original' and 'quantlab-optimized' display labels to this UI view.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.ir.exam import ExamComparisonView

from quantlab_client.ui.components import (
    Banner,
    Card,
    PageHeader,
    ScreenActions,
    make_badge,
    make_button,
    repolish,
    set_badge,
)


def _fmt_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024**3):.1f} GB"


class ExamComparisonViewWidget(QWidget):
    """Screen 11 matching quantlab_ui_mockup.html: Before vs. After comparison + size hero cards."""

    back_requested = Signal()
    optimize_another_requested = Signal()
    test_another_format_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")
        self._view: ExamComparisonView | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        self.test_another_btn = make_button("Test Another Shipped Format", small=True)
        self.test_another_btn.clicked.connect(self.test_another_format_requested.emit)
        self.header = PageHeader(
            "Model Exam Comparison",
            "Compare scores (1.0–10.0) and file size between your original and quantlab-optimized model.",
            right_widget=self.test_another_btn,
        )
        root.addWidget(self.header)

        # Banners (preserve `missing_baseline_banner` and `hardware_mismatch_banner` for tests!)
        self.matched_banner = Banner(
            "Before & After Comparison Ready",
            "Scored items were reused directly from your optimization run with zero extra GPU time.",
            tone="green",
            badge_text="Matched",
        )
        self.matched_banner.setVisible(False)
        root.addWidget(self.matched_banner)

        self.empty_banner = Banner(
            "No Model Exam Comparison Yet",
            "Complete an optimization run and take a post-optimization Model Exam to compare original vs. quantlab-optimized scores.",
            tone="blue",
            badge_text="Pending",
        )
        root.addWidget(self.empty_banner)

        self.missing_baseline_banner = Banner(
            "Standalone Optimized Model Results",
            "You skipped the pre-optimization exam, so original scores and score deltas are omitted. Model size savings are still shown below.",
            tone="amber",
            badge_text="Standalone",
        )
        self.missing_baseline_banner.setVisible(False)
        root.addWidget(self.missing_baseline_banner)

        self.hardware_mismatch_banner = Banner(
            "Different Hardware Used for Before & After",
            "The original exam and post-optimization exam ran on different GPU/numerics environments. Minor score differences (~0.1 pts) can occur across hardware.",
            tone="amber",
            badge_text="Warning",
        )
        self.hardware_mismatch_banner.setVisible(False)
        root.addWidget(self.hardware_mismatch_banner)

        # 3-Card Hero Row (compare-hero: Model Size | original | quantlab-optimized)
        hero_row = QHBoxLayout()
        hero_row.setSpacing(12)

        # Card 1: Model Size Before -> After
        self.size_card = Card()
        sz_t = QLabel("Model Size Before → After")
        sz_t.setObjectName("smallMuted")
        self.size_summary_label = QLabel("— → —")
        self.size_summary_label.setObjectName("bigMetric")
        self.size_summary_label.setStyleSheet("font-size: 18px;")
        self.size_summary_label.setWordWrap(True)
        self.size_badge = make_badge("—", "green")
        self.size_badge.setVisible(False)
        self.size_card.body_layout.addWidget(sz_t)
        self.size_card.body_layout.addWidget(self.size_summary_label)
        self.size_card.body_layout.addWidget(self.size_badge)
        self.size_card.body_layout.addStretch()
        hero_row.addWidget(self.size_card, 12)

        # Card 2: original (Overall)
        self.orig_card = Card()
        orig_t = QLabel("original (Overall)")
        orig_t.setObjectName("smallMuted")
        self.orig_score_lbl = QLabel("— / 10")
        self.orig_score_lbl.setObjectName("bigMetric")
        self.orig_score_lbl.setProperty("tone", "orig")
        self.orig_sub_lbl = QLabel("Baseline model")
        self.orig_sub_lbl.setObjectName("smallMuted")
        self.orig_card.body_layout.addWidget(orig_t)
        self.orig_card.body_layout.addWidget(self.orig_score_lbl)
        self.orig_card.body_layout.addWidget(self.orig_sub_lbl)
        self.orig_card.body_layout.addStretch()
        hero_row.addWidget(self.orig_card, 10)

        # Card 3: quantlab-optimized (Overall)
        self.opt_card = Card(border_tone="blue")
        opt_t = QLabel("quantlab-optimized (Overall)")
        opt_t.setObjectName("smallMuted")
        self.opt_score_lbl = QLabel("— / 10.0")
        self.opt_score_lbl.setObjectName("bigMetric")
        self.opt_score_lbl.setProperty("tone", "opt")
        self.delta_badge = make_badge("—", "green")
        self.delta_badge.setVisible(False)
        self.overall_summary_label = QLabel("—")
        self.overall_summary_label.setObjectName("smallMuted")
        self.opt_card.body_layout.addWidget(opt_t)
        self.opt_card.body_layout.addWidget(self.opt_score_lbl)
        self.opt_card.body_layout.addWidget(self.delta_badge)
        self.opt_card.body_layout.addWidget(self.overall_summary_label)
        self.opt_card.body_layout.addStretch()
        hero_row.addWidget(self.opt_card, 10)

        root.addLayout(hero_row)

        # Comparison Table Card
        table_card = Card()
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Topic", "original", "quantlab-optimized", "Delta"])
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumHeight(160)
        table_card.body_layout.addWidget(self.table)
        root.addWidget(table_card)

        root.addSpacing(4)

        self.back_btn = make_button("← Back to Report")
        self.back_btn.clicked.connect(self.back_requested.emit)
        self.another_model_btn = make_button("Optimize Another Model", variant="primary")
        self.another_model_btn.clicked.connect(self.optimize_another_requested.emit)
        root.addWidget(ScreenActions(self.back_btn, [self.another_model_btn]))
        root.addStretch()

    def set_comparison_view(self, view: ExamComparisonView) -> None:
        self._view = view
        self.empty_banner.setVisible(False)
        self.missing_baseline_banner.setVisible(view.missing_original_exam_warning)
        self.hardware_mismatch_banner.setVisible(view.hardware_mismatch_warning)
        self.matched_banner.setVisible(
            view.has_original_exam and not view.hardware_mismatch_warning
        )

        saved_gb = max(0, view.size_before_bytes - view.size_after_bytes) / (1024**3)
        self.size_summary_label.setText(
            f"{_fmt_gb(view.size_before_bytes)} → {_fmt_gb(view.size_after_bytes)} ({view.size_reduction_pct:.1f}% smaller)"
        )
        set_badge(
            self.size_badge,
            f"{view.size_reduction_pct:.1f}% Smaller (-{saved_gb:.1f} GB)"
            if saved_gb > 0.05
            else f"{view.size_reduction_pct:.1f}% Smaller",
            "green",
        )
        self.size_badge.setVisible(True)

        orig_lbl, opt_lbl = view.column_labels  # ("original", "quantlab-optimized")
        self.opt_score_lbl.setText(f"{view.overall_optimized_score_10:.1f} / 10.0")

        if view.has_original_exam and view.overall_original_score_10 is not None:
            self.orig_score_lbl.setText(f"{view.overall_original_score_10:.1f} / 10.0")
            if self.orig_score_lbl.property("tone") != "orig":
                self.orig_score_lbl.setProperty("tone", "orig")
                repolish(self.orig_score_lbl)
            self.orig_sub_lbl.setText("Original baseline")

            delta = view.overall_optimized_score_10 - view.overall_original_score_10
            ret = (
                100.0 * view.overall_optimized_score_10 / max(1e-9, view.overall_original_score_10)
            )
            set_badge(
                self.delta_badge,
                f"Δ {delta:+.1f} ({min(100.0, ret):.1f}% retained)",
                "green" if delta >= -0.3 else "amber",
            )
            self.delta_badge.setVisible(True)
            self.overall_summary_label.setText(
                f"{orig_lbl}: {view.overall_original_score_10:.1f}  |  {opt_lbl}: {view.overall_optimized_score_10:.1f}"
            )

            self.table.setColumnCount(4)
            self.table.setHorizontalHeaderLabels(["Topic", orig_lbl, opt_lbl, "Delta"])
            hdr = self.table.horizontalHeader()
            hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            for c in (1, 2, 3):
                hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
            self.table.setRowCount(len(view.rows))
            for r, row in enumerate(view.rows):
                self.table.setRowHeight(r, 38)
                t_item = QTableWidgetItem(row.label)
                f = t_item.font()
                f.setBold(True)
                t_item.setFont(f)
                self.table.setItem(r, 0, t_item)
                orig_txt = f"{row.original_score_10:.1f}" if row.original_score_10 is not None else "—"
                opt_txt = f"{row.optimized_score_10:.1f}"
                delta_txt = (
                    f"{row.delta_score_10:+.1f}" if row.delta_score_10 is not None else "—"
                )
                for col, txt in ((1, orig_txt), (2, opt_txt), (3, delta_txt)):
                    item = QTableWidgetItem(txt)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    if col == 2:
                        item.setFont(f)
                    self.table.setItem(r, col, item)
        else:
            self.orig_score_lbl.setText("— / 10")
            if self.orig_score_lbl.property("tone") != "dim":
                self.orig_score_lbl.setProperty("tone", "dim")
                repolish(self.orig_score_lbl)
            self.orig_sub_lbl.setText("Pre-exam skipped")
            self.delta_badge.setVisible(False)
            self.overall_summary_label.setText(
                f"{opt_lbl}: {view.overall_optimized_score_10:.1f} / 10.0 (Standalone)"
            )

            self.table.setColumnCount(2)
            self.table.setHorizontalHeaderLabels(["Topic", opt_lbl])
            hdr = self.table.horizontalHeader()
            hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            self.table.setRowCount(len(view.rows))
            for r, row in enumerate(view.rows):
                self.table.setRowHeight(r, 38)
                t_item = QTableWidgetItem(row.label)
                f = t_item.font()
                f.setBold(True)
                t_item.setFont(f)
                self.table.setItem(r, 0, t_item)
                item = QTableWidgetItem(f"{row.optimized_score_10:.1f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setFont(f)
                self.table.setItem(r, 1, item)
