"""Post-Optimization ExamComparisonViewWidget (§2.2, §5.1).

Strictly scopes 'original' and 'quantlab-optimized' display labels to this UI view.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.ir.exam import ExamComparisonView


def _fmt_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024**3):.2f} GiB ({num_bytes / 1e9:.2f} GB)"


class ExamComparisonViewWidget(QWidget):
    """Side-by-side comparison ('original' vs 'quantlab-optimized') + model size before/after."""

    back_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._view: ExamComparisonView | None = None

        root = QVBoxLayout(self)
        root.setSpacing(10)

        title = QLabel("Post-Optimization Topic Exam & Compression Summary")
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        root.addWidget(title)

        self.missing_baseline_banner = QLabel(
            "No original model exam was performed—results are shown standalone "
            "without an original exam score comparison."
        )
        self.missing_baseline_banner.setObjectName("warningBanner")
        self.missing_baseline_banner.setWordWrap(True)
        self.missing_baseline_banner.setVisible(False)
        root.addWidget(self.missing_baseline_banner)

        self.hardware_mismatch_banner = QLabel(
            "Hardware mismatch notice: the original exam and post-optimization exam ran on "
            "different GPU/numerics environments."
        )
        self.hardware_mismatch_banner.setObjectName("warningBanner")
        self.hardware_mismatch_banner.setWordWrap(True)
        self.hardware_mismatch_banner.setVisible(False)
        root.addWidget(self.hardware_mismatch_banner)

        summary_row = QHBoxLayout()
        self.overall_card = QGroupBox("Score Summary (1.0–10.0)")
        ov_layout = QVBoxLayout(self.overall_card)
        self.overall_summary_label = QLabel("—")
        self.overall_summary_label.setStyleSheet("font-size: 15px; font-weight: 700;")
        ov_layout.addWidget(self.overall_summary_label)

        self.size_card = QGroupBox("Model Size Before vs. After")
        sz_layout = QVBoxLayout(self.size_card)
        self.size_summary_label = QLabel("—")
        self.size_summary_label.setStyleSheet("font-size: 14px; font-weight: 600; color: #34d399;")
        sz_layout.addWidget(self.size_summary_label)

        summary_row.addWidget(self.overall_card)
        summary_row.addWidget(self.size_card)
        root.addLayout(summary_row)

        self.table = QTableWidget(0, 4)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        root.addWidget(self.table)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.back_btn = QPushButton("Back to Run Summary")
        self.back_btn.clicked.connect(self.back_requested.emit)
        btn_row.addWidget(self.back_btn)
        root.addLayout(btn_row)

    def set_comparison_view(self, view: ExamComparisonView) -> None:
        self._view = view
        self.missing_baseline_banner.setVisible(view.missing_original_exam_warning)
        self.hardware_mismatch_banner.setVisible(view.hardware_mismatch_warning)

        self.size_summary_label.setText(
            f"Before: {_fmt_gb(view.size_before_bytes)}  ->  "
            f"After: {_fmt_gb(view.size_after_bytes)}  "
            f"({view.size_reduction_pct:.1f}% smaller)"
        )

        orig_lbl, opt_lbl = view.column_labels  # ("original", "quantlab-optimized")
        if view.has_original_exam:
            self.overall_summary_label.setText(
                f"{orig_lbl}: {view.overall_original_score_10:.1f} / 10.0   |   "
                f"{opt_lbl}: {view.overall_optimized_score_10:.1f} / 10.0"
            )
            self.table.setColumnCount(4)
            self.table.setHorizontalHeaderLabels(["Topic", orig_lbl, opt_lbl, "Delta"])
            self.table.setRowCount(len(view.rows))
            for r, row in enumerate(view.rows):
                self.table.setItem(r, 0, QTableWidgetItem(row.label))
                orig_txt = f"{row.original_score_10:.1f}" if row.original_score_10 is not None else "—"
                opt_txt = f"{row.optimized_score_10:.1f}"
                delta_txt = (
                    f"{row.delta_score_10:+.1f}" if row.delta_score_10 is not None else "—"
                )
                for col, txt in ((1, orig_txt), (2, opt_txt), (3, delta_txt)):
                    item = QTableWidgetItem(txt)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.table.setItem(r, col, item)
        else:
            # Case B: no original exam performed -> omit original & delta columns
            self.overall_summary_label.setText(
                f"{opt_lbl}: {view.overall_optimized_score_10:.1f} / 10.0 (Standalone)"
            )
            self.table.setColumnCount(2)
            self.table.setHorizontalHeaderLabels(["Topic", opt_lbl])
            self.table.setRowCount(len(view.rows))
            for r, row in enumerate(view.rows):
                self.table.setItem(r, 0, QTableWidgetItem(row.label))
                item = QTableWidgetItem(f"{row.optimized_score_10:.1f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(r, 1, item)
