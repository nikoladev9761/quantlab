"""First-Run Setup Wizard validating SSD, .wslconfig (§6.3), Docker GPU, and doctor --gpu (§8)."""

from __future__ import annotations

import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from quantlab_client.services.docker_env import (
    DEFAULT_GPUCHECK_IMAGE,
    DEFAULT_WORKER_IMAGE,
    apply_wslconfig,
    check_docker_available,
    check_image_present,
    check_wslconfig,
    default_worker_image,
    pull_worker_image,
    run_gpucheck,
    run_worker_doctor,
)
from quantlab_client.services.host_probe import probe_host_hardware


class SetupWizardDialog(QDialog):
    """Interactive Windows/WSL2/Docker readiness wizard (zero terminal commands required)."""

    _check_done = Signal(str, bool, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("QuantLab First-Run Environment Setup")
        self.resize(680, 520)

        root = QVBoxLayout(self)
        self.host_rep = probe_host_hardware()
        hw = self.host_rep.hardware
        self.wsl_check = check_wslconfig(hw.ram_total_bytes, hw.logical_cores)

        wsl_box = QGroupBox("1. Maximum Safe RAM Allocation & WSL2 Tuning (§6.3)")
        wsl_layout = QVBoxLayout(wsl_box)
        self.wsl_status_label = QLabel(
            "Compliant"
            if self.wsl_check.compliant
            else f"Needs update ({', '.join(self.wsl_check.missing_settings)})"
        )
        self.wsl_preview = QPlainTextEdit(self.wsl_check.recommended_text)
        self.wsl_preview.setReadOnly(True)
        self.wsl_preview.setMaximumHeight(140)
        self.apply_wsl_btn = QPushButton("Apply Recommended .wslconfig")
        self.apply_wsl_btn.setObjectName("primaryBtn")
        self.apply_wsl_btn.clicked.connect(self._on_apply_wslconfig)
        wsl_layout.addWidget(self.wsl_status_label)
        wsl_layout.addWidget(self.wsl_preview)
        wsl_layout.addWidget(self.apply_wsl_btn)
        root.addWidget(wsl_box)

        docker_box = QGroupBox("2. Docker Desktop, GPU & Worker Image Checks")
        docker_layout = QVBoxLayout(docker_box)
        self.docker_status_label = QLabel("Click 'Run Environment Checks' to verify Docker, GPU, and worker image.")
        self.docker_status_label.setWordWrap(True)
        self.check_log = QPlainTextEdit()
        self.check_log.setReadOnly(True)
        self.run_checks_btn = QPushButton("Run Environment Checks")
        self.run_checks_btn.setObjectName("primaryBtn")
        self.run_checks_btn.clicked.connect(self._on_run_checks)
        self.pull_image_btn = QPushButton("Pull Worker Image")
        self.pull_image_btn.clicked.connect(self._on_pull_image)
        btn_row = QHBoxLayout()
        btn_row.addWidget(self.run_checks_btn)
        btn_row.addWidget(self.pull_image_btn)
        docker_layout.addWidget(self.docker_status_label)
        docker_layout.addWidget(self.check_log)
        docker_layout.addLayout(btn_row)
        root.addWidget(docker_box)

        close_row = QHBoxLayout()
        close_row.addStretch()
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.accept)
        close_row.addWidget(self.close_btn)
        root.addLayout(close_row)

        self._check_done.connect(self._on_check_result)

    def _on_apply_wslconfig(self) -> None:
        hw = self.host_rep.hardware
        path = apply_wslconfig(hw.ram_total_bytes, hw.logical_cores)
        self.wsl_check = check_wslconfig(hw.ram_total_bytes, hw.logical_cores, path=path)
        self.wsl_status_label.setText(
            f"Saved {path} cleanly (backup at .wslconfig.bak). Restart WSL/Docker if values changed."
        )

    def _on_run_checks(self) -> None:
        self.run_checks_btn.setEnabled(False)
        self.check_log.clear()
        self.docker_status_label.setText("Running checks in background...")

        def _worker() -> None:
            ok_d, ver = check_docker_available()
            self._check_done.emit("Docker Daemon", ok_d, ver)
            if ok_d:
                has_gpu_img = check_image_present(DEFAULT_GPUCHECK_IMAGE)
                if has_gpu_img:
                    ok_g, g_out = run_gpucheck(DEFAULT_GPUCHECK_IMAGE)
                    self._check_done.emit("quantlab-gpucheck", ok_g, g_out[:300])
                has_w_img = check_image_present(DEFAULT_WORKER_IMAGE)
                self._check_done.emit("quantlab-worker image", has_w_img, DEFAULT_WORKER_IMAGE)
                if has_w_img:
                    ok_doc, doc_out = run_worker_doctor(DEFAULT_WORKER_IMAGE)
                    self._check_done.emit("doctor --gpu", ok_doc, doc_out[:400])
            self._check_done.emit("__DONE__", True, "")

        threading.Thread(target=_worker, daemon=True, name="ql-wizard-checks").start()

    def _on_pull_image(self) -> None:
        self.pull_image_btn.setEnabled(False)
        img = default_worker_image()
        self.docker_status_label.setText(f"Pulling worker image {img} in background...")

        def _pull() -> None:
            ok, out = pull_worker_image(img)
            self._check_done.emit(f"Pull {img}", ok, out[:400])
            self._check_done.emit("__PULL_DONE__", True, "")

        threading.Thread(target=_pull, daemon=True, name="ql-wizard-pull").start()

    def _on_check_result(self, name: str, ok: bool, detail: str) -> None:
        if name == "__DONE__":
            self.run_checks_btn.setEnabled(True)
            self.docker_status_label.setText("Environment checks finished.")
            return
        if name == "__PULL_DONE__":
            self.pull_image_btn.setEnabled(True)
            self.docker_status_label.setText("Worker image pull finished.")
            return
        tag = "PASS" if ok else "FAIL"
        self.check_log.appendPlainText(f"[{tag}] {name}: {detail}")
