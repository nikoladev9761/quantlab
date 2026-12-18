"""Screen 4: Pre-Run Simulation & 5D Hardware VerdictPanel (§6.1, §6.1b, §6.3)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.ir.verdict import PreflightVerdict, VerdictSeverity

from quantlab_client.services.worker_launcher import ModelInspectionOutcome
from quantlab_client.ui.components import (
    Banner,
    Card,
    MetricBar,
    PageHeader,
    ScreenActions,
    make_badge,
    make_button,
    repolish,
    set_badge,
)


def _fmt_dur(seconds: float) -> str:
    sign = "-" if seconds < 0 else ""
    abs_s = abs(seconds)
    mins = round(abs_s / 60.0)
    if mins < 60:
        return f"{sign}{mins} min"
    hrs = mins // 60
    rem = mins % 60
    return f"{sign}{hrs}h {rem:02d}m"


def _fmt_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024**3):.1f} GB"


def _tone_for_pct(pct: int, severity: VerdictSeverity) -> str:
    if severity == VerdictSeverity.RED and pct >= 95:
        return "red"
    if pct >= 85:
        return "amber"
    return "green"


class _MiniListCard(Card):
    """Compact subcard rendering key/value or key/badge breakdown rows."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(subcard=True, compact=True, parent=parent)
        self._hdr = QLabel(title)
        self._hdr.setObjectName("strongText")
        self.body_layout.addWidget(self._hdr)
        self._rows_host = QVBoxLayout()
        self._rows_host.setContentsMargins(0, 0, 0, 0)
        self._rows_host.setSpacing(2)
        self.body_layout.addLayout(self._rows_host)

    def set_rows(self, rows: list[tuple[str, str, str | None]]) -> None:
        while self._rows_host.count():
            item = self._rows_host.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        for idx, (label, val, badge_tone) in enumerate(rows):
            row_frame = QFrame()
            row_frame.setObjectName("miniRow")
            if idx == len(rows) - 1:
                row_frame.setProperty("last", "true")
            hl = QHBoxLayout(row_frame)
            hl.setContentsMargins(0, 3, 0, 4)
            hl.setSpacing(8)
            k = QLabel(label)
            k.setObjectName("mutedText")
            k.setWordWrap(True)
            hl.addWidget(k, 1)
            if badge_tone:
                hl.addWidget(make_badge(val, badge_tone))
            else:
                v = QLabel(val)
                v.setObjectName("kvVal")
                hl.addWidget(v)
            self._rows_host.addWidget(row_frame)


class VerdictPanel(QWidget):
    """Screen 4: Pre-Run Simulation matching quantlab_ui_mockup.html."""

    back_to_model_clicked = Signal()
    continue_clicked = Signal()
    switch_to_cloud_clicked = Signal()
    run_live_probe_requested = Signal()

    def __init__(self, *, standalone_page: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")
        self._standalone = standalone_page
        self._verdict: PreflightVerdict | None = None
        self._cloud_enabled = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        if standalone_page:
            self.header = PageHeader(
                "Pre-Run Simulation",
                "Simulates the run to estimate hardware resources and execution time before optimizing your model.",
            )
            root.addWidget(self.header)

        # Primary verdict banner
        self.status_banner = Banner(
            "Awaiting Model Selection",
            "Select a model folder and click Inspect Headers on the Select Model page to simulate VRAM, Host RAM, disk writes, and execution time.",
            tone="blue",
            badge_text="Pending",
        )
        root.addWidget(self.status_banner)

        # Optional Cloud Speedup tip banner
        self.cloud_tip_btn = make_button("Switch to Cloud Server", variant="primary", small=True)
        self.cloud_tip_btn.setEnabled(False)
        self.cloud_tip_btn.setToolTip("Requires an active API key (configure in Settings → API Key).")
        self.cloud_tip_btn.clicked.connect(self.switch_to_cloud_clicked.emit)
        self.cloud_tip_banner = Banner(
            "Cloud Speedup Tip",
            "Running extended reasoning or offloaded models on Cloud Server avoids PCIe layer streaming and completes significantly faster.",
            tone="blue",
            action_widget=self.cloud_tip_btn,
        )
        self.cloud_tip_banner.setVisible(False)
        root.addWidget(self.cloud_tip_banner)

        # 2-column grid: Expected Resource Usage | Estimated Time
        grid_row = QHBoxLayout()
        grid_row.setSpacing(14)

        # Left card: Resource usage bars
        res_card = Card("Expected Resource Usage")
        self.vram_bar = MetricBar("VRAM", "—", pct=0, tone="green")
        self.ram_bar = MetricBar("Host RAM", "—", pct=0, tone="green")
        self.scratch_bar = MetricBar("Cache & Temp Disk", "—", pct=0, tone="blue")
        self.export_bar = MetricBar("Export Disk", "—", pct=0, tone="purple")
        res_card.body_layout.addWidget(self.vram_bar)
        res_card.body_layout.addSpacing(4)
        res_card.body_layout.addWidget(self.ram_bar)
        res_card.body_layout.addSpacing(4)
        res_card.body_layout.addWidget(self.scratch_bar)
        res_card.body_layout.addSpacing(4)
        res_card.body_layout.addWidget(self.export_bar)
        res_card.body_layout.addSpacing(6)
        self.reasons_label = QLabel("")
        self.reasons_label.setObjectName("smallMuted")
        self.reasons_label.setWordWrap(True)
        res_card.body_layout.addWidget(self.reasons_label)
        res_card.body_layout.addStretch()
        grid_row.addWidget(res_card, 1)

        # Right card: Estimated Time
        self.span_badge = make_badge("Pending", "blue")
        time_card = Card("Estimated Time", right_widget=self.span_badge)

        window_row = QHBoxLayout()
        window_row.setSpacing(10)
        left_w = QVBoxLayout()
        left_w.setSpacing(2)
        pw_lbl = QLabel("Primary Window")
        pw_lbl.setObjectName("smallMuted")
        self.window_val = QLabel("—")
        self.window_val.setObjectName("bigMetric")
        self.window_val.setProperty("tone", "blue")
        left_w.addWidget(pw_lbl)
        left_w.addWidget(self.window_val)
        window_row.addLayout(left_w, 1)

        right_w = QVBoxLayout()
        right_w.setSpacing(2)
        pe_lbl = QLabel("Point Est.")
        pe_lbl.setObjectName("smallMuted")
        pe_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.point_val = QLabel("—")
        self.point_val.setObjectName("monoValue")
        self.point_val.setAlignment(Qt.AlignmentFlag.AlignRight)
        right_w.addWidget(pe_lbl)
        right_w.addWidget(self.point_val)
        window_row.addLayout(right_w)
        time_card.body_layout.addLayout(window_row)

        probe_row = QHBoxLayout()
        probe_row.setContentsMargins(0, 0, 0, 0)
        probe_row.setSpacing(8)
        self.probe_label = QLabel("15s probe: pending")
        self.probe_label.setObjectName("smallMuted")
        self.live_probe_btn = make_button("Run 15s Live Probe", small=True)
        self.live_probe_btn.setEnabled(False)
        self.live_probe_btn.clicked.connect(self.run_live_probe_requested.emit)
        probe_row.addWidget(self.probe_label, 1)
        probe_row.addWidget(self.live_probe_btn)
        time_card.body_layout.addLayout(probe_row)

        self.breakdown_card = _MiniListCard("Stage Breakdown")
        self.breakdown_card.set_rows([("Inspect a model to compute per-stage breakdown", "—", None)])
        time_card.body_layout.addWidget(self.breakdown_card)

        self.addons_card = _MiniListCard("Possible Time Adjustments")
        self.addons_card.set_rows([("Cached baseline / early stop / fallback", "—", "muted")])
        time_card.body_layout.addWidget(self.addons_card)

        grid_row.addWidget(time_card, 1)
        root.addLayout(grid_row)

        # Estimated SSD Writes Card
        ssd_card = Card(compact=True)
        ssd_row = QHBoxLayout()
        ssd_row.setContentsMargins(0, 0, 0, 0)
        ssd_title = QLabel("<b>Estimated SSD Writes</b>")
        self.ssd_badge = make_badge("—", "muted")
        ssd_row.addWidget(ssd_title)
        ssd_row.addStretch()
        ssd_row.addWidget(self.ssd_badge)
        ssd_card.body_layout.addLayout(ssd_row)
        root.addWidget(ssd_card)

        if standalone_page:
            root.addSpacing(4)
            self.back_btn = make_button("← Model Config")
            self.back_btn.clicked.connect(self.back_to_model_clicked.emit)
            self.cloud_cta_btn = make_button("Switch to Cloud Server →")
            self.cloud_cta_btn.setEnabled(False)
            self.cloud_cta_btn.setToolTip("Requires an active API key (configure in Settings → API Key).")
            self.cloud_cta_btn.clicked.connect(self.switch_to_cloud_clicked.emit)
            self.cloud_cta_btn.setVisible(False)
            self.continue_btn = make_button("Continue →", variant="primary")
            self.continue_btn.setEnabled(False)
            self.continue_btn.clicked.connect(self.continue_clicked.emit)
            root.addWidget(ScreenActions(self.back_btn, [self.cloud_cta_btn, self.continue_btn]))
            root.addStretch()

        # Legacy attribute aliases for tests/consumers
        self.bars = {
            "vram": self.vram_bar.bar,
            "ram_plus_shm": self.ram_bar.bar,
            "scratch_disk": self.scratch_bar.bar,
            "export_disk": self.export_bar.bar,
        }

    def set_probe_running(self, running: bool, message: str = "") -> None:
        self.live_probe_btn.setEnabled(not running and self._verdict is not None)
        self.live_probe_btn.setText("Probing (~15s)…" if running else "Run 15s Live Probe")
        if message:
            self.probe_label.setText(message)

    def set_cloud_enabled(self, enabled: bool) -> None:
        self._cloud_enabled = bool(enabled)
        tip = "" if self._cloud_enabled else "Requires an active API key (configure in Settings → API Key)."
        self.cloud_tip_btn.setEnabled(self._cloud_enabled)
        self.cloud_tip_btn.setToolTip(tip)
        if self._standalone:
            self.cloud_cta_btn.setEnabled(self._cloud_enabled)
            self.cloud_cta_btn.setToolTip(tip)

    def set_verdict(
        self,
        verdict: PreflightVerdict,
        *,
        outcome: ModelInspectionOutcome | None = None,
    ) -> None:
        self._verdict = verdict
        sev = verdict.severity
        model_id = outcome.topology.model_id if outcome is not None else "this model"
        hw = outcome.host_report.hardware if outcome is not None else None
        peak = verdict.peak_resources
        offload_gb = verdict.offloaded_bytes / (1024**3)

        # Banner state
        if sev == VerdictSeverity.GREEN:
            self.status_banner.set_banner(
                "Ready to Run Locally",
                f"Your PC comfortably fits {model_id} with smooth memory usage and minimal disk writes.",
                tone="green",
                badge_text="Ready",
            )
            self.cloud_tip_banner.setVisible(False)
            if self._standalone:
                self.cloud_cta_btn.setVisible(False)
                self.continue_btn.setEnabled(True)
        elif sev == VerdictSeverity.YELLOW:
            desc = (
                f"{model_id} will stream {offload_gb:.1f} GB from system RAM during evaluation."
                if offload_gb > 0.1
                else f"{model_id} fits locally with tighter memory headroom or longer runtime."
            )
            self.status_banner.set_banner(
                "Fits Locally with Slower Runtime",
                desc,
                tone="amber",
                badge_text="Warning",
            )
            self.cloud_tip_banner.setVisible(offload_gb > 0.5)
            if self._standalone:
                self.cloud_cta_btn.setVisible(True)
                self.cloud_cta_btn.setText("Run on Cloud Instead")
                self.continue_btn.setEnabled(True)
        else:
            self.status_banner.set_banner(
                "Too Large for This PC",
                f"{model_id} needs more memory than your computer has available. Switch to Cloud Server to optimize it safely.",
                tone="red",
                badge_text="Blocked Locally",
            )
            self.cloud_tip_banner.setVisible(False)
            if self._standalone:
                self.cloud_cta_btn.setVisible(True)
                self.cloud_cta_btn.setText("Switch to Cloud Server (Ready) →")
                self.continue_btn.setEnabled(False)

        # 4 Resource bars
        vram_pct = min(100, max(0, round(verdict.dimension_utilization.get("vram", 0.0) * 100)))
        ram_pct = min(100, max(0, round(verdict.dimension_utilization.get("ram_plus_shm", 0.0) * 100)))
        scr_pct = min(100, max(0, round(verdict.dimension_utilization.get("scratch_disk", 0.0) * 100)))
        exp_pct = min(100, max(0, round(verdict.dimension_utilization.get("export_disk", 0.0) * 100)))

        if hw is not None:
            vram_cap = hw.vram_total_bytes
            vram_txt = (
                f"{_fmt_gb(peak.vram_bytes)} / {_fmt_gb(vram_cap)} (Offload {offload_gb:.1f} GB)"
                if offload_gb > 0.1
                else f"{_fmt_gb(peak.vram_bytes)} / {_fmt_gb(vram_cap)} ({vram_pct}%)"
            )
            ram_txt = f"{_fmt_gb(peak.ram_plus_shm_bytes)} / {_fmt_gb(hw.ram_available_bytes)}"
            if sev == VerdictSeverity.RED and ram_pct >= 100:
                ram_txt += " (Over Limit)"
            scr_txt = f"{_fmt_gb(peak.scratch_disk_bytes)} / {_fmt_gb(hw.scratch_free_bytes)}"
            n_codecs = len(verdict.codec_verdicts) or 1
            exp_txt = f"{_fmt_gb(peak.export_disk_bytes)} / {_fmt_gb(hw.export_free_bytes)} ({n_codecs} format{'s' if n_codecs != 1 else ''})"
        else:
            vram_txt = f"{vram_pct}%"
            ram_txt = f"{ram_pct}%"
            scr_txt = f"{scr_pct}%"
            exp_txt = f"{exp_pct}%"

        self.vram_bar.set_metric(vram_txt, vram_pct, tone=_tone_for_pct(vram_pct, sev))
        self.ram_bar.set_metric(ram_txt, ram_pct, tone=_tone_for_pct(ram_pct, sev))
        self.scratch_bar.set_metric(scr_txt, max(4, scr_pct) if peak.scratch_disk_bytes > 0 else scr_pct, tone="blue")
        self.export_bar.set_metric(exp_txt, max(4, exp_pct) if peak.export_disk_bytes > 0 else exp_pct, tone="purple")

        notes = list(verdict.reasons) + list(verdict.warnings)
        self.reasons_label.setText("\n".join(f"• {n}" for n in notes))
        self.reasons_label.setVisible(bool(notes))

        # Time estimate
        te = verdict.time_estimate
        self.live_probe_btn.setEnabled(sev != VerdictSeverity.RED)
        if sev == VerdictSeverity.RED:
            self.window_val.setText("Blocked Locally")
            self.window_val.setProperty("tone", "red")
            repolish(self.window_val)
            self.point_val.setText("Over Memory Limit")
            set_badge(self.span_badge, "N/A", "red")
            self.probe_label.setText("15s probe: skipped")
            self.breakdown_card.set_rows(
                [
                    ("Local Run", "Blocked (over local memory limit)", None),
                    ("Cloud Server (L4 / g4-standard-48)", "Ready", None),
                ]
            )
            self.addons_card.set_rows(
                [("Switch execution target", "Use Cloud Server", "blue")]
            )
            set_badge(self.ssd_badge, "0 GB (Local run blocked)", "red")
            return

        self.window_val.setProperty("tone", "blue")
        repolish(self.window_val)

        if te is not None:
            self.window_val.setText(f"{_fmt_dur(te.primary_low_s)} – {_fmt_dur(te.primary_high_s)}")
            self.point_val.setText(f"~{_fmt_dur(te.point_estimate_s)}")
            win_min = max(1, round(te.primary_window_width_s / 60.0))
            set_badge(
                self.span_badge,
                "Live-probed" if te.probe_calibrated else f"{win_min} min window",
                "blue",
            )
            self.probe_label.setText(
                "15s probe: live measured" if te.probe_calibrated else "15s probe: cached / analytical"
            )

            # Breakdown rows
            b_rows: list[tuple[str, str, str | None]] = []
            for stage_name, secs in te.stage_breakdown_s.items():
                pretty = stage_name.replace("_", " ").replace(":", " — ").title()
                b_rows.append((pretty, f"~{_fmt_dur(secs)}", None))
            if not b_rows:
                b_rows.append(("Estimated Total Pipeline", f"~{_fmt_dur(te.point_estimate_s)}", None))
            self.breakdown_card.set_rows(b_rows[:6])

            add = te.conditional_addons
            a_rows: list[tuple[str, str, str | None]] = []
            if abs(add.cached_baseline_delta_s) >= 30:
                a_rows.append(("Cached baseline available", _fmt_dur(add.cached_baseline_delta_s), "green"))
            if add.futility_block1_fail_s >= 30:
                a_rows.append(("Early stop on a failed candidate", f"+{_fmt_dur(add.futility_block1_fail_s)}", "amber"))
            if add.full_borderline_fallback_s >= 30:
                a_rows.append(("Extra quality fallback step", f"+{_fmt_dur(add.full_borderline_fallback_s)}", "amber"))
            if not a_rows:
                a_rows.append(("Minimal variance expected", "Stable", "green"))
            self.addons_card.set_rows(a_rows)
        else:
            self.window_val.setText(f"~{_fmt_dur(verdict.estimated_duration_s)}")
            self.point_val.setText(f"~{_fmt_dur(verdict.estimated_duration_s)}")
            set_badge(self.span_badge, "Estimated", "blue")
            self.probe_label.setText("15s probe: analytical estimate")
            self.breakdown_card.set_rows([("Full Optimization Pipeline", f"~{_fmt_dur(verdict.estimated_duration_s)}", None)])
            self.addons_card.set_rows([("Cached baseline reuse", "Enabled", "green")])

        ssd_total_gb = (peak.export_disk_bytes + peak.scratch_disk_bytes) / (1024**3)
        ssd_tone = "green" if ssd_total_gb < 30 else ("amber" if ssd_total_gb < 75 else "red")
        set_badge(self.ssd_badge, f"~{ssd_total_gb:.1f} GB", ssd_tone)
