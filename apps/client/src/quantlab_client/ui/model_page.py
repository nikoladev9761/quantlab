"""Screen 3: Model Selection, Formats & Quality Gate (§1.1, §2.1, §4.2, §6.1)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QLocale, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.ir.verdict import VerdictSeverity
from quantlab_core.licenses import detect_model_license

from quantlab_client.services.worker_launcher import AsyncModelInspector, ModelInspectionOutcome
from quantlab_client.ui.components import (
    Card,
    KVList,
    PageHeader,
    ScreenActions,
    make_badge,
    make_button,
    repolish,
    set_badge,
)
from quantlab_client.ui.verdict_panel import VerdictPanel


class ModelPage(QWidget):
    """Screen 3 matching quantlab_ui_mockup.html: Model Source, Header Inspection, Formats & Quality Gate."""

    test_model_first_clicked = Signal()
    skip_to_optimize_clicked = Signal()
    server_run_clicked = Signal()
    inspection_ready = Signal(object)  # ModelInspectionOutcome
    preflight_requested = Signal()
    environment_requested = Signal()
    execution_mode_changed = Signal(str)  # "local" | "cloud"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")
        self._inspector = AsyncModelInspector(self)
        self._inspector.finished.connect(self._on_inspect_finished)
        self._inspector.failed.connect(self._on_inspect_failed)
        self._last_outcome: ModelInspectionOutcome | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        self.header = PageHeader(
            "Model Selection, Formats & Quality Gate",
            "Inspect checkpoint headers without loading weights, choose target formats, and configure the statistical gate.",
        )
        root.addWidget(self.header)

        # Card 1: Model Source (Local Folder or HF Repo)
        src_btns = QWidget()
        src_btn_row = QHBoxLayout(src_btns)
        src_btn_row.setContentsMargins(0, 0, 0, 0)
        src_btn_row.setSpacing(6)
        self.browse_model_btn = make_button("Browse Local File", small=True)
        self.browse_model_btn.clicked.connect(self._browse_model)
        self.inspect_btn = make_button("Inspect Headers", variant="primary", small=True)
        self.inspect_btn.clicked.connect(self.trigger_inspect)
        src_btn_row.addWidget(self.browse_model_btn)
        src_btn_row.addWidget(self.inspect_btn)

        source_card = Card("Model Source (Local Folder or Hugging Face Repo)", right_widget=src_btns)

        m_row = QHBoxLayout()
        m_row.setSpacing(8)
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText("Local safetensors folder OR Hugging Face repo (e.g., Qwen/Qwen2.5-7B-Instruct)…")
        self.model_path_edit.returnPressed.connect(self.trigger_inspect)
        self.source_badge = make_badge("Not inspected", "muted")
        m_row.addWidget(self.model_path_edit, 1)
        m_row.addWidget(self.source_badge)
        source_card.body_layout.addLayout(m_row)

        exp_row = QHBoxLayout()
        exp_row.setSpacing(8)
        exp_lbl = QLabel("Export Folder:")
        exp_lbl.setObjectName("smallMuted")
        default_export = str(Path.home() / "quantlab_exports")
        self.export_path_edit = QLineEdit(default_export)
        self.browse_export_btn = make_button("Browse…", small=True)
        self.browse_export_btn.clicked.connect(self._browse_export)
        exp_row.addWidget(exp_lbl)
        exp_row.addWidget(self.export_path_edit, 1)
        exp_row.addWidget(self.browse_export_btn)
        source_card.body_layout.addLayout(exp_row)

        root.addWidget(source_card)

        # 2-Column Grid: Header-Only Inspection | Execution Mode & Output Formats
        mid_row = QHBoxLayout()
        mid_row.setSpacing(14)

        # Left: Header-Only Inspection
        self.inspect_badge = make_badge("PENDING", "muted")
        self.inspect_card = Card("Header-Only Inspection", right_widget=self.inspect_badge)
        self.inspect_kv = KVList(
            [
                ("Architecture", "—"),
                ("Params / Dtype", "—"),
                ("Coupled Groups", "—"),
                ("Detected License", "—"),
            ],
            key_width=130,
        )
        self.inspect_card.body_layout.addWidget(self.inspect_kv)

        self.error_block = QPlainTextEdit()
        self.error_block.setObjectName("errorCodeBlock")
        self.error_block.setReadOnly(True)
        self.error_block.setMaximumHeight(92)
        self.error_block.setVisible(False)
        self.inspect_card.body_layout.addWidget(self.error_block)

        self.summary_label = QLabel("Select a model folder and click Inspect Headers.")
        self.summary_label.setObjectName("smallMuted")
        self.summary_label.setWordWrap(True)
        self.inspect_card.body_layout.addWidget(self.summary_label)
        self.inspect_card.body_layout.addStretch()
        mid_row.addWidget(self.inspect_card, 1)

        # Right: Execution Mode & Output Formats
        fmt_card = Card("Execution Mode & Output Formats")

        self._cloud_enabled = False

        # Mode pill chips
        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        self.local_mode_btn = QPushButton("● Local Disk")
        self.local_mode_btn.setObjectName("chipBtn")
        self.local_mode_btn.setCheckable(True)
        self.local_mode_btn.setChecked(True)
        self.cloud_mode_btn = QPushButton("○ Cloud Server")
        self.cloud_mode_btn.setObjectName("chipBtn")
        self.cloud_mode_btn.setCheckable(True)
        self.cloud_mode_btn.setEnabled(False)
        self.cloud_mode_btn.setToolTip("Requires an active API key (configure in Settings → API Key).")
        self._exec_mode_group = QButtonGroup(self)
        self._exec_mode_group.setExclusive(True)
        self._exec_mode_group.addButton(self.local_mode_btn)
        self._exec_mode_group.addButton(self.cloud_mode_btn)
        self.local_mode_btn.toggled.connect(self._on_exec_mode_toggled)
        mode_row.addWidget(self.local_mode_btn)
        mode_row.addWidget(self.cloud_mode_btn)
        mode_row.addStretch()
        fmt_card.body_layout.addLayout(mode_row)

        # Output format checkboxes (styled clean grid)
        fmt_grid_row1 = QHBoxLayout()
        fmt_grid_row1.setSpacing(10)
        self.codec_fp8_cb = QCheckBox("FP8 (FP8_DYNAMIC)")
        self.codec_gguf_cb = QCheckBox("GGUF (>= Q4_K_S)")
        self.codec_awq_cb = QCheckBox("AWQ (W4_g128/64/32)")
        self.codec_fp8_cb.setChecked(True)
        self.codec_gguf_cb.setChecked(True)
        self.codec_awq_cb.setChecked(True)
        fmt_grid_row1.addWidget(self.codec_fp8_cb)
        fmt_grid_row1.addWidget(self.codec_gguf_cb)
        fmt_grid_row1.addStretch()
        fmt_card.body_layout.addLayout(fmt_grid_row1)

        fmt_grid_row2 = QHBoxLayout()
        fmt_grid_row2.setSpacing(10)
        fmt_grid_row2.addWidget(self.codec_awq_cb)
        nvfp4_badge = make_badge("NVFP4 (Plugin Ready)", "muted")
        nvfp4_badge.setToolTip("Drop-in Blackwell sm_120 plugin")
        fmt_grid_row2.addWidget(nvfp4_badge)
        fmt_grid_row2.addStretch()
        fmt_card.body_layout.addLayout(fmt_grid_row2)

        # Suite selector
        suite_row = QHBoxLayout()
        suite_row.setSpacing(8)
        suite_lbl = QLabel("Benchmark Suite:")
        suite_lbl.setObjectName("smallMuted")
        self.suite_combo = QComboBox()
        self.suite_combo.addItems(["core-v2", "extended-v2", "dev-v2"])
        self.suite_combo.setMinimumWidth(140)
        suite_row.addWidget(suite_lbl)
        suite_row.addWidget(self.suite_combo)
        suite_row.addStretch()
        fmt_card.body_layout.addLayout(suite_row)

        floor_note = QLabel(
            "2-bit and 3-bit options are not allowed as they do not satisfy our quality standards."
        )
        floor_note.setObjectName("smallMuted")
        floor_note.setWordWrap(True)
        fmt_card.body_layout.addWidget(floor_note)
        fmt_card.body_layout.addStretch()

        mid_row.addWidget(fmt_card, 1)
        root.addLayout(mid_row)

        # Card 3: Statistical Quality Gate (3 subcards)
        gate_badge = make_badge("False-Pass Risk ≤ 5%", "green")
        gate_card = Card("Statistical Quality Gate", right_widget=gate_badge)
        gate_row = QHBoxLayout()
        gate_row.setSpacing(12)

        # Subcard 1: Expected Quality (single bold percentage display with crisp -/+ stepper synced with threshold_spin)
        sc1 = Card(subcard=True, compact=True)
        sc1_lbl = QLabel("Expected Quality")
        sc1_lbl.setObjectName("smallMuted")
        sc1_val_row = QHBoxLayout()
        sc1_val_row.setContentsMargins(0, 0, 0, 0)
        sc1_val_row.setSpacing(6)

        self.expected_pct_lbl = QLabel("95%")
        self.expected_pct_lbl.setObjectName("monoValue")
        self.expected_pct_lbl.setStyleSheet("font-size: 16px;")

        self.pct_dec_btn = QPushButton("−")
        self.pct_dec_btn.setObjectName("stepperBtn")
        self.pct_dec_btn.setFixedSize(24, 24)
        self.pct_dec_btn.clicked.connect(lambda: self._step_expected_pct(-1))

        self.pct_inc_btn = QPushButton("+")
        self.pct_inc_btn.setObjectName("stepperBtn")
        self.pct_inc_btn.setFixedSize(24, 24)
        self.pct_inc_btn.clicked.connect(lambda: self._step_expected_pct(1))

        # Hidden float spinbox (0.95..0.99) kept in sync for MainWindow & tests
        self.threshold_spin = QDoubleSpinBox(self)
        self.threshold_spin.setLocale(QLocale.c())
        self.threshold_spin.setRange(0.95, 0.99)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setValue(0.95)
        self.threshold_spin.hide()
        self.threshold_spin.valueChanged.connect(self._on_threshold_spin_changed)
        self._on_threshold_spin_changed(self.threshold_spin.value())

        sc1_val_row.addWidget(self.expected_pct_lbl)
        sc1_val_row.addStretch()
        sc1_val_row.addWidget(self.pct_dec_btn)
        sc1_val_row.addWidget(self.pct_inc_btn)
        sc1.body_layout.addWidget(sc1_lbl)
        sc1.body_layout.addLayout(sc1_val_row)
        gate_row.addWidget(sc1, 1)

        # Subcard 2: Per-Task Guaranteed Quality
        sc2 = Card(subcard=True, compact=True)
        sc2_lbl = QLabel("Per-Task Guaranteed Quality")
        sc2_lbl.setObjectName("smallMuted")
        sc2_val = QLabel("90%")
        sc2_val.setObjectName("monoValue")
        sc2_val.setStyleSheet("font-size: 16px;")
        sc2.body_layout.addWidget(sc2_lbl)
        sc2.body_layout.addWidget(sc2_val)
        gate_row.addWidget(sc2, 1)

        # Subcard 3: Verification Certainty
        sc3 = Card(subcard=True, compact=True)
        sc3_lbl = QLabel("Verification Certainty")
        sc3_lbl.setObjectName("smallMuted")
        sc3_val = QLabel("95%")
        sc3_val.setObjectName("monoValue")
        sc3_val.setStyleSheet("font-size: 16px;")
        sc3.body_layout.addWidget(sc3_lbl)
        sc3.body_layout.addWidget(sc3_val)
        gate_row.addWidget(sc3, 1)

        gate_card.body_layout.addLayout(gate_row)
        root.addWidget(gate_card)

        root.addSpacing(4)

        # Compatibility action buttons (parented to self so they never create top-level windows)
        self.verdict_panel = VerdictPanel(standalone_page=False, parent=self)
        self.verdict_panel.hide()
        self.test_first_btn = make_button("Test Model First")
        self.test_first_btn.setParent(self)
        self.test_first_btn.setEnabled(False)
        self.test_first_btn.hide()
        self.test_first_btn.clicked.connect(self.test_model_first_clicked.emit)
        self.skip_opt_btn = make_button("Skip Straight to Optimization")
        self.skip_opt_btn.setParent(self)
        self.skip_opt_btn.setEnabled(False)
        self.skip_opt_btn.hide()
        self.skip_opt_btn.clicked.connect(self.skip_to_optimize_clicked.emit)
        self.server_run_btn = make_button("Server Run")
        self.server_run_btn.setParent(self)
        self.server_run_btn.setEnabled(False)
        self.server_run_btn.hide()
        self.server_run_btn.clicked.connect(self.server_run_clicked.emit)

        # Footer ScreenActions matching mockup Screen 3
        self.env_btn = make_button("← Environment")
        self.env_btn.clicked.connect(self.environment_requested.emit)
        self.preflight_btn = make_button("Pre-Run Simulation →", variant="primary")
        self.preflight_btn.setEnabled(False)
        self.preflight_btn.clicked.connect(self.preflight_requested.emit)
        root.addWidget(ScreenActions(self.env_btn, [self.preflight_btn]))
        root.addStretch()

    def _step_expected_pct(self, delta: int) -> None:
        cur = round(self.threshold_spin.value() * 100)
        nxt = max(95, min(99, cur + delta))
        self.threshold_spin.setValue(round(nxt / 100.0, 2))

    def _on_threshold_spin_changed(self, val: float) -> None:
        pct = max(95, min(99, round(val * 100)))
        self.expected_pct_lbl.setText(f"{pct}%")
        self.pct_dec_btn.setEnabled(pct > 95)
        self.pct_inc_btn.setEnabled(pct < 99)

    def _on_exec_mode_toggled(self) -> None:
        is_local = self.local_mode_btn.isChecked()
        self.local_mode_btn.setText("● Local Disk" if is_local else "○ Local Disk")
        self.cloud_mode_btn.setText("○ Cloud Server" if is_local else "● Cloud Server")
        self.execution_mode_changed.emit("local" if is_local else "cloud")

    @property
    def execution_mode(self) -> str:
        return "local" if self.local_mode_btn.isChecked() else "cloud"

    def set_cloud_enabled(self, enabled: bool) -> None:
        """Enable Cloud Server mode only when an active API key is present."""
        self._cloud_enabled = bool(enabled)
        self.cloud_mode_btn.setEnabled(self._cloud_enabled)
        if not self._cloud_enabled:
            self.cloud_mode_btn.setToolTip("Requires an active API key (configure in Settings → API Key).")
            if self.cloud_mode_btn.isChecked():
                self.local_mode_btn.setChecked(True)
        else:
            self.cloud_mode_btn.setToolTip("")
        if self._last_outcome is not None:
            self.server_run_btn.setEnabled(self._cloud_enabled)

    def set_execution_mode(self, mode: str) -> None:
        if mode == "cloud" and self._cloud_enabled:
            self.cloud_mode_btn.setChecked(True)
        else:
            self.local_mode_btn.setChecked(True)

    def selected_codecs(self) -> tuple[str, ...]:
        out: list[str] = []
        if self.codec_fp8_cb.isChecked():
            out.append("fp8")
        if self.codec_gguf_cb.isChecked():
            out.append("gguf")
        if self.codec_awq_cb.isChecked():
            out.append("awq")
        return tuple(out) or ("fp8",)

    def _browse_model(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Model Folder")
        if chosen:
            self.model_path_edit.setText(chosen)
            self.trigger_inspect()

    def _browse_export(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Export Folder")
        if chosen:
            self.export_path_edit.setText(chosen)

    def trigger_inspect(self) -> None:
        m_txt = self.model_path_edit.text().strip()
        if not m_txt:
            return
        self.inspect_btn.setEnabled(False)
        self.inspect_btn.setText("Inspecting…")
        set_badge(self.inspect_badge, "INSPECTING", "blue")
        self.error_block.setVisible(False)
        self.inspect_kv.setVisible(True)
        self.model_path_edit.setProperty("error", "false")
        repolish(self.model_path_edit)
        self.inspect_card.set_border_tone("")
        self.summary_label.setText("Inspecting safetensors headers in background (0 B weights loaded)…")
        self._inspector.inspect_async(
            m_txt,
            Path(self.export_path_edit.text().strip() or str(Path.home())),
            self.selected_codecs(),
            suite=self.suite_combo.currentText(),
        )

    def set_inspection_outcome(self, outcome: ModelInspectionOutcome) -> None:
        self._last_outcome = outcome
        topo = outcome.topology
        is_red = outcome.verdict.severity == VerdictSeverity.RED

        size_gib = topo.checkpoint_bytes / (1024**3)
        n_shards = len(topo.shard_files)
        dtypes_str = ", ".join(topo.dtypes) if topo.dtypes else "bfloat16"
        is_fp32 = any("32" in dt.upper() for dt in topo.dtypes)

        self.model_path_edit.setProperty("error", "false")
        repolish(self.model_path_edit)
        self.inspect_card.set_border_tone("")
        self.error_block.setVisible(False)
        self.inspect_kv.setVisible(True)

        src_prefix = "HF Hub" if outcome.hf_repo_id else "NVMe"
        if is_fp32:
            set_badge(self.source_badge, f"{src_prefix} · FP32 · {size_gib:.1f} GiB · {n_shards} shard(s)", "blue")
            set_badge(self.inspect_badge, "AUTO-CAST", "blue")
            dtype_display = f"{dtypes_str} ({size_gib:.1f} GiB) → stream as bf16"
        else:
            set_badge(self.source_badge, f"{src_prefix} · {size_gib:.1f} GiB · {n_shards} shard(s)", "green")
            set_badge(self.inspect_badge, "HEADER OK", "green")
            dtype_display = f"{topo.param_count / 1e9:.2f}B · {dtypes_str} · {size_gib:.1f} GiB"

        arch_str = f"{topo.arch.arch_family} ({topo.arch.norm_kind} · {topo.arch.num_hidden_layers} layers)"
        coupled_str = "{q,k,v}_proj & {gate,up}_proj locked"
        if outcome.hf_repo_id:
            lic_str = f"HF Hub ({outcome.hf_repo_id})"
        else:
            try:
                lic = detect_model_license(outcome.model_dir)
                lic_str = f"{lic.spdx_id} (NOTICE auto-propagated)" if lic.spdx_id else "Local checkpoint"
            except Exception:  # noqa: BLE001
                lic_str = "Local checkpoint"

        self.inspect_kv.set_value("Architecture", arch_str)
        self.inspect_kv.set_value("Params / Dtype", dtype_display)
        self.inspect_kv.set_value("Coupled Groups", coupled_str)
        self.inspect_kv.set_value("Detected License", lic_str)

        if is_red:
            self.summary_label.setText(
                f"Model: {topo.model_id} | LOCAL RUN DISABLED (RED 5D Preflight: use Cloud Server)"
            )
        else:
            self.summary_label.setText(f"Header verified for {topo.model_id}. Proceed to Pre-Run Simulation.")

        self.verdict_panel.set_verdict(outcome.verdict, outcome=outcome)
        self.test_first_btn.setEnabled(not is_red)
        self.skip_opt_btn.setEnabled(not is_red)
        self.server_run_btn.setEnabled(self._cloud_enabled)
        self.preflight_btn.setEnabled(True)
        self.inspection_ready.emit(outcome)

    def skip_to_optimize_clicked_enable(self) -> None:
        is_red = (
            self._last_outcome is not None
            and self._last_outcome.verdict.severity == VerdictSeverity.RED
        )
        self.skip_opt_btn.setEnabled(not is_red)

    def _on_inspect_finished(self, outcome: object) -> None:
        self.inspect_btn.setEnabled(True)
        self.inspect_btn.setText("Inspect Headers")
        if isinstance(outcome, ModelInspectionOutcome):
            self.set_inspection_outcome(outcome)

    def _on_inspect_failed(self, err: str) -> None:
        self.inspect_btn.setEnabled(True)
        self.inspect_btn.setText("Inspect Headers")
        set_badge(self.source_badge, "Header Error", "red")
        set_badge(self.inspect_badge, "INSPECT FAIL", "red")
        self.model_path_edit.setProperty("error", "true")
        repolish(self.model_path_edit)
        self.inspect_card.set_border_tone("red")
        self.inspect_kv.setVisible(False)
        self.error_block.setPlainText(
            f"{err}\nRemedy: Re-verify source shard checksums or select a valid HF safetensors directory."
        )
        self.error_block.setVisible(True)
        self.summary_label.setText("Header inspection failed.")
        self.preflight_btn.setEnabled(False)
        self.test_first_btn.setEnabled(False)
        self.skip_opt_btn.setEnabled(False)

    @property
    def last_outcome(self) -> ModelInspectionOutcome | None:
        return self._last_outcome
