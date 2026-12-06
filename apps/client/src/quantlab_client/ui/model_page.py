"""Model selection, async header inspection, 5D VerdictPanel, and Pre-Exam offer (§5.1, §6.1)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.ir.verdict import VerdictSeverity

from quantlab_client.services.worker_launcher import AsyncModelInspector, ModelInspectionOutcome
from quantlab_client.ui.verdict_panel import VerdictPanel


class ModelPage(QWidget):
    """Landing configuration page: model dir, export dir, codecs, preflight, and pre-exam offer."""

    test_model_first_clicked = Signal()
    skip_to_optimize_clicked = Signal()
    server_run_clicked = Signal()
    inspection_ready = Signal(object)  # ModelInspectionOutcome

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._inspector = AsyncModelInspector(self)
        self._inspector.finished.connect(self._on_inspect_finished)
        self._inspector.failed.connect(self._on_inspect_failed)
        self._last_outcome: ModelInspectionOutcome | None = None

        root = QVBoxLayout(self)
        root.setSpacing(10)

        paths_box = QGroupBox("Model & Direct /export Paths (NVMe / SATA 3 SSD)")
        form = QFormLayout(paths_box)

        m_row = QHBoxLayout()
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText("Select local Hugging Face safetensors folder...")
        self.browse_model_btn = QPushButton("Browse...")
        self.browse_model_btn.clicked.connect(self._browse_model)
        self.inspect_btn = QPushButton("Inspect Headers")
        self.inspect_btn.clicked.connect(self.trigger_inspect)
        m_row.addWidget(self.model_path_edit)
        m_row.addWidget(self.browse_model_btn)
        m_row.addWidget(self.inspect_btn)
        form.addRow("Model Folder:", m_row)

        e_row = QHBoxLayout()
        default_export = str(Path.home() / "quantlab_exports")
        self.export_path_edit = QLineEdit(default_export)
        self.browse_export_btn = QPushButton("Browse...")
        self.browse_export_btn.clicked.connect(self._browse_export)
        e_row.addWidget(self.export_path_edit)
        e_row.addWidget(self.browse_export_btn)
        form.addRow("Export Folder:", e_row)
        root.addWidget(paths_box)

        cfg_box = QGroupBox("Optimization Targets & Gate Policy (>= 4-Bit Floor Enforced)")
        cfg_layout = QHBoxLayout(cfg_box)
        self.codec_fp8_cb = QCheckBox("FP8_DYNAMIC")
        self.codec_gguf_cb = QCheckBox("GGUF (Q4_K_M..Q8_0)")
        self.codec_awq_cb = QCheckBox("AWQ (W4_g128..W8)")
        self.codec_fp8_cb.setChecked(True)
        self.codec_gguf_cb.setChecked(True)
        self.codec_awq_cb.setChecked(True)
        cfg_layout.addWidget(self.codec_fp8_cb)
        cfg_layout.addWidget(self.codec_gguf_cb)
        cfg_layout.addWidget(self.codec_awq_cb)

        self.suite_combo = QComboBox()
        self.suite_combo.addItems(["core-v2", "extended-v2", "dev-v2"])
        cfg_layout.addWidget(QLabel("Suite:"))
        cfg_layout.addWidget(self.suite_combo)

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.95, 0.99)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setValue(0.95)
        cfg_layout.addWidget(QLabel("LB(R) >= "))
        cfg_layout.addWidget(self.threshold_spin)
        root.addWidget(cfg_box)

        self.summary_label = QLabel("Select a model folder and click Inspect Headers.")
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        self.verdict_panel = VerdictPanel()
        root.addWidget(self.verdict_panel)

        offer_box = QGroupBox("Test this model on your topics before optimizing?")
        offer_layout = QHBoxLayout(offer_box)
        offer_layout.addWidget(
            QLabel("Run a quick plain-English Topic Exam first, or jump straight to optimization.")
        )
        offer_layout.addStretch()
        self.test_first_btn = QPushButton("Test Model First")
        self.test_first_btn.setEnabled(False)
        self.test_first_btn.clicked.connect(self.test_model_first_clicked.emit)
        self.skip_opt_btn = QPushButton("Skip Straight to Optimization")
        self.skip_opt_btn.setObjectName("primaryBtn")
        self.skip_opt_btn.setEnabled(False)
        self.skip_opt_btn.clicked.connect(self.skip_to_optimize_clicked.emit)
        self.server_run_btn = QPushButton("Server Run")
        self.server_run_btn.setEnabled(False)
        self.server_run_btn.clicked.connect(self.server_run_clicked.emit)
        offer_layout.addWidget(self.test_first_btn)
        offer_layout.addWidget(self.skip_opt_btn)
        offer_layout.addWidget(self.server_run_btn)
        root.addWidget(offer_box)
        root.addStretch()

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
        self.summary_label.setText("Inspecting safetensors headers in background...")
        self._inspector.inspect_async(
            Path(m_txt),
            Path(self.export_path_edit.text().strip() or str(Path.home())),
            self.selected_codecs(),
            suite=self.suite_combo.currentText(),
        )

    def set_inspection_outcome(self, outcome: ModelInspectionOutcome) -> None:
        self._last_outcome = outcome
        topo = outcome.topology
        is_red = outcome.verdict.severity == VerdictSeverity.RED
        base_summary = (
            f"Model: {topo.model_id} | Arch: {topo.arch.arch_family} ({topo.arch.norm_kind}) | "
            f"Params: {topo.param_count / 1e9:.2f}B | Size: {topo.checkpoint_bytes / (1024**3):.2f} GiB"
        )
        if is_red:
            self.summary_label.setText(
                base_summary
                + " | LOCAL RUN DISABLED (RED 5D Preflight: use Server Run)"
            )
        else:
            self.summary_label.setText(base_summary)
        self.verdict_panel.set_verdict(outcome.verdict)
        self.test_first_btn.setEnabled(not is_red)
        self.skip_opt_btn.setEnabled(not is_red)
        self.server_run_btn.setEnabled(True)
        self.inspection_ready.emit(outcome)

    def skip_to_optimize_clicked_enable(self) -> None:
        is_red = (
            self._last_outcome is not None
            and self._last_outcome.verdict.severity == VerdictSeverity.RED
        )
        self.skip_opt_btn.setEnabled(not is_red)

    def _on_inspect_finished(self, outcome: object) -> None:
        self.inspect_btn.setEnabled(True)
        if isinstance(outcome, ModelInspectionOutcome):
            self.set_inspection_outcome(outcome)

    def _on_inspect_failed(self, err: str) -> None:
        self.inspect_btn.setEnabled(True)
        self.summary_label.setText(f"Inspection failed: {err}")

    @property
    def last_outcome(self) -> ModelInspectionOutcome | None:
        return self._last_outcome
