"""5D Hardware VerdictPanel displaying VRAM, RAM+SHM, Disk, Offload & Time Window (§6.1, §6.1b)."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.ir.verdict import PreflightVerdict, VerdictSeverity


def _fmt_dur(seconds: float) -> str:
    mins = round(seconds / 60.0)
    if mins < 60:
        return f"{mins} min"
    hrs = mins // 60
    rem = mins % 60
    return f"{hrs}h {rem:02d}m"


class VerdictPanel(QWidget):
    """Displays GREEN/YELLOW/RED 5D preflight verdict and <= 30 min Primary Time Window."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        box = QGroupBox("5D Hardware Preflight Verdict & Time Estimate")
        layout = QVBoxLayout(box)

        top = QHBoxLayout()
        self.badge_label = QLabel("PENDING")
        self.badge_label.setStyleSheet(
            "padding: 4px 10px; border-radius: 4px; font-weight: 700; background: #2a2c31;"
        )
        self.time_label = QLabel("Estimated time: —")
        self.time_label.setStyleSheet("font-weight: 600;")
        top.addWidget(self.badge_label)
        top.addWidget(self.time_label)
        top.addStretch()
        layout.addLayout(top)

        grid = QGridLayout()
        self.bars: dict[str, QProgressBar] = {}
        labels = [
            ("vram", "VRAM"),
            ("ram_plus_shm", "RAM + /dev/shm"),
            ("scratch_disk", "Scratch (/data)"),
            ("export_disk", "Export (/export)"),
        ]
        for row_idx, (key, title) in enumerate(labels):
            grid.addWidget(QLabel(title), row_idx, 0)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            self.bars[key] = bar
            grid.addWidget(bar, row_idx, 1)
        layout.addLayout(grid)

        self.meta_label = QLabel("Offload: — | Handle Mode: —")
        self.meta_label.setStyleSheet("color: #a1a6b0;")
        layout.addWidget(self.meta_label)

        self.addons_label = QLabel("")
        self.addons_label.setStyleSheet("color: #a1a6b0; font-size: 12px;")
        self.addons_label.setWordWrap(True)
        layout.addWidget(self.addons_label)

        self.reasons_label = QLabel("")
        self.reasons_label.setWordWrap(True)
        layout.addWidget(self.reasons_label)

        root.addWidget(box)

    def set_verdict(self, verdict: PreflightVerdict) -> None:
        sev = verdict.severity
        if sev == VerdictSeverity.GREEN:
            self.badge_label.setText("GREEN — FITS CLEANLY")
            self.badge_label.setStyleSheet(
                "padding: 4px 10px; border-radius: 4px; font-weight: 700; "
                "background: rgba(52, 211, 153, 0.2); color: #34d399; border: 1px solid #34d399;"
            )
        elif sev == VerdictSeverity.YELLOW:
            self.badge_label.setText("YELLOW — TIGHT / OFFLOAD")
            self.badge_label.setStyleSheet(
                "padding: 4px 10px; border-radius: 4px; font-weight: 700; "
                "background: rgba(251, 191, 36, 0.2); color: #fbbf24; border: 1px solid #fbbf24;"
            )
        else:
            self.badge_label.setText("RED — EXCEEDS LOCAL BUDGET")
            self.badge_label.setStyleSheet(
                "padding: 4px 10px; border-radius: 4px; font-weight: 700; "
                "background: rgba(248, 113, 113, 0.2); color: #f87171; border: 1px solid #f87171;"
            )

        for key, bar in self.bars.items():
            pct = min(100, max(0, round(verdict.dimension_utilization.get(key, 0.0) * 100)))
            bar.setValue(pct)

        o_gib = verdict.offloaded_bytes / (1024**3)
        self.meta_label.setText(
            f"Offload: {verdict.offload_fraction * 100:.0f}% ({o_gib:.2f} GiB) | "
            f"Handle Mode: {verdict.recommended_handle_mode}"
        )

        te = verdict.time_estimate
        if te is not None:
            self.time_label.setText(
                f"Primary Window: {_fmt_dur(te.primary_low_s)} – {_fmt_dur(te.primary_high_s)} "
                f"(point ~{_fmt_dur(te.point_estimate_s)})"
            )
            add = te.conditional_addons
            self.addons_label.setText(
                f"Conditional Add-Ons: Cached baseline {_fmt_dur(add.cached_baseline_delta_s)} | "
                f"15% futility fail +{_fmt_dur(add.futility_block1_fail_s)} | "
                f"Fallback rung +{_fmt_dur(add.full_borderline_fallback_s)}"
            )
        else:
            self.time_label.setText(f"Estimated time: ~{_fmt_dur(verdict.estimated_duration_s)}")
            self.addons_label.setText("")

        notes = list(verdict.reasons) + list(verdict.warnings)
        self.reasons_label.setText("\n".join(f"• {n}" for n in notes))
