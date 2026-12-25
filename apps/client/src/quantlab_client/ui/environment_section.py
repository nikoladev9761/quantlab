"""Reusable Environment (Hardware, Storage & WSL) screen matching quantlab_ui_mockup.html."""

from __future__ import annotations

import platform
import shutil
import sys
import threading
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.requirements import (
    compute_host_reserve_bytes,
    compute_recommended_wsl_memory_bytes,
    compute_recommended_wsl_processors,
)

from quantlab_client.services.docker_env import (
    WslConfigCheck,
    apply_wslconfig,
    check_docker_available,
    check_image_present,
    check_wslconfig,
    default_gpucheck_image,
    default_worker_image,
    pull_worker_image,
    run_gpucheck,
    run_worker_doctor,
    run_wsl_shutdown,
)
from quantlab_client.services.host_probe import HostProbeReport, probe_host_hardware
from quantlab_client.ui.components import (
    Banner,
    Card,
    KVList,
    PageHeader,
    ScreenActions,
    SettingTile,
    make_badge,
    make_button,
    set_badge,
)


def _fmt_gib(n_bytes: int) -> str:
    return f"{n_bytes / (1024**3):.1f} GB"


class EnvironmentPanel(QWidget):
    """Screen 2 (First Install) & Settings -> Environment sub-view."""

    back_clicked = Signal()
    next_clicked = Signal()
    export_dir_changed = Signal(str)
    cache_dir_changed = Signal(str)
    probe_completed = Signal(object)  # HostProbeReport

    _probe_ready = Signal(object, object, bool, str, bool)
    _action_done = Signal(str, bool, str)  # action_kind, ok, detail

    def __init__(
        self,
        *,
        is_settings: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")
        self._is_settings = is_settings
        self._cache_dir = Path.home() / "QuantLab" / "data"
        self._export_dir = Path.home() / "quantlab_exports"
        self._last_report: HostProbeReport | None = None
        self._last_wsl: WslConfigCheck | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        self.recheck_btn = make_button("Check Again", small=True)
        self.recheck_btn.clicked.connect(self.run_probe_async)
        self.header = PageHeader(
            "Settings — Your Environment" if is_settings else "Your Environment",
            "Verifies your hardware to make sure minimum requirements are met.",
            right_widget=self.recheck_btn,
        )
        root.addWidget(self.header)

        self.banner = Banner(
            "Checking Hardware, Storage & Container Runtime…",
            "Running non-blocking host hardware and container memory probes.",
            tone="blue",
            badge_text="PROBING",
        )
        root.addWidget(self.banner)

        # 2-column grid: GPU & Container Runtime | Storage and RAM
        cards_row = QHBoxLayout()
        cards_row.setSpacing(14)

        self.gpu_badge = make_badge("CHECKING", "muted")
        self.gpu_card = Card("GPU & Container Runtime", right_widget=self.gpu_badge)
        self.gpu_kv = KVList(
            [
                ("GPU Device", "Detecting…"),
                ("Docker Runtime", "Checking…"),
                ("Worker Image", default_worker_image()),
            ],
            key_width=130,
        )
        self.gpu_card.body_layout.addWidget(self.gpu_kv)

        # Container setup & readiness actions (§8 First-Run Wizard)
        docker_actions_row = QHBoxLayout()
        docker_actions_row.setContentsMargins(0, 4, 0, 0)
        docker_actions_row.setSpacing(6)
        self.pull_image_btn = make_button("Pull Worker Image", small=True)
        self.pull_image_btn.clicked.connect(self._on_pull_worker_image)
        self.gpucheck_btn = make_button("Run GPU Check", small=True)
        self.gpucheck_btn.clicked.connect(self._on_run_gpucheck)
        self.doctor_btn = make_button("Run Doctor (--gpu)", small=True)
        self.doctor_btn.clicked.connect(self._on_run_doctor)
        docker_actions_row.addWidget(self.pull_image_btn)
        docker_actions_row.addWidget(self.gpucheck_btn)
        docker_actions_row.addWidget(self.doctor_btn)
        docker_actions_row.addStretch()
        self.gpu_card.body_layout.addLayout(docker_actions_row)

        self.docker_action_status = QLabel("")
        self.docker_action_status.setObjectName("smallMuted")
        self.docker_action_status.setWordWrap(True)
        self.docker_action_status.setVisible(False)
        self.gpu_card.body_layout.addWidget(self.docker_action_status)

        cards_row.addWidget(self.gpu_card, 1)

        self.storage_badge = make_badge("NVMe SSD", "green")
        self.storage_card = Card("Storage and RAM", right_widget=self.storage_badge)

        cache_row_w = QWidget()
        cache_col = QVBoxLayout(cache_row_w)
        cache_col.setContentsMargins(0, 0, 0, 0)
        cache_col.setSpacing(5)
        self.cache_lbl = QLabel(str(self._cache_dir))
        self.cache_lbl.setObjectName("kvVal")
        self.cache_lbl.setWordWrap(True)
        self.browse_cache_btn = make_button("Browse…", small=True)
        self.browse_cache_btn.clicked.connect(self._browse_cache)
        cache_col.addWidget(self.cache_lbl)
        cache_col.addWidget(self.browse_cache_btn, 0, Qt.AlignmentFlag.AlignLeft)

        export_row_w = QWidget()
        export_col = QVBoxLayout(export_row_w)
        export_col.setContentsMargins(0, 0, 0, 0)
        export_col.setSpacing(5)
        self.export_lbl = QLabel(str(self._export_dir))
        self.export_lbl.setObjectName("kvVal")
        self.export_lbl.setWordWrap(True)
        self.browse_export_btn = make_button("Browse…", small=True)
        self.browse_export_btn.clicked.connect(self._browse_export)
        export_col.addWidget(self.export_lbl)
        export_col.addWidget(self.browse_export_btn, 0, Qt.AlignmentFlag.AlignLeft)

        self.storage_kv = KVList(
            [
                ("Cache & Temp Data", cache_row_w),
                ("Export to:", export_row_w),
                ("Currently available RAM", "Measuring…"),
            ],
            key_width=130,
        )
        self.storage_card.body_layout.addWidget(self.storage_kv)
        cards_row.addWidget(self.storage_card, 1)
        root.addLayout(cards_row)

        # WSL Configuration Card (Clean 3x2 human-readable SettingTile grid)
        self.wsl_right_host = QWidget()
        wsl_right_row = QHBoxLayout(self.wsl_right_host)
        wsl_right_row.setContentsMargins(0, 0, 0, 0)
        wsl_right_row.setSpacing(6)
        self.wsl_status_badge = make_badge("Applied", "green")
        self.apply_wsl_btn = make_button("Apply Optimal WSL Config", variant="primary", small=True)
        self.apply_wsl_btn.clicked.connect(self._on_apply_wsl)
        self.apply_wsl_btn.setVisible(False)
        wsl_right_row.addWidget(self.wsl_status_badge)
        wsl_right_row.addWidget(self.apply_wsl_btn)

        is_windows = sys.platform.startswith("win")
        is_linux = sys.platform.startswith("linux")
        non_win_title = (
            "Linux Host Memory & Container Limits"
            if is_linux
            else "Host Memory & Container Limits"
        )
        self.wsl_card = Card(
            "WSL Configuration" if is_windows else non_win_title,
            right_widget=self.wsl_right_host,
        )
        wsl_grid = QGridLayout()
        wsl_grid.setContentsMargins(0, 0, 0, 0)
        wsl_grid.setSpacing(8)

        self.tile_mem = SettingTile("Memory Limit" if is_windows else "Container Memory Cap", "—")
        self.tile_cpu = SettingTile("CPU Threads", "—")
        self.tile_swap = SettingTile(
            "Swap Space" if is_windows else "Host OS Reserve",
            "4 GB" if is_windows else "—",
        )
        self.tile_reclaim = SettingTile(
            "Memory Reclaim" if is_windows else "Memory Isolation",
            "Gradual (automatic)" if is_windows else "Native cgroup (--memory)",
        )
        self.tile_vhd = SettingTile(
            "Virtual Disk" if is_windows else "Model Storage I/O",
            "Sparse VHD enabled" if is_windows else "Direct SSD bind mount",
        )
        self.tile_swappiness = SettingTile(
            "Swappiness" if is_windows else "OOM Containment",
            "Low (1) — avoids disk paging" if is_windows else "Per-stage oom_score_adj=1000",
        )

        tiles = [
            self.tile_mem,
            self.tile_cpu,
            self.tile_swap,
            self.tile_reclaim,
            self.tile_vhd,
            self.tile_swappiness,
        ]
        for idx, tile in enumerate(tiles):
            wsl_grid.addWidget(tile, idx // 3, idx % 3)
        self.wsl_card.body_layout.addLayout(wsl_grid)
        root.addWidget(self.wsl_card)

        root.addSpacing(4)

        back_lbl = "← API Key Settings" if is_settings else "← Back to API Key"
        next_lbl = "Back to Select Model →" if is_settings else "Finish Setup & Select Model →"
        self.back_btn = make_button(back_lbl)
        self.back_btn.clicked.connect(self.back_clicked.emit)
        self.next_btn = make_button(next_lbl, variant="primary")
        self.next_btn.clicked.connect(self.next_clicked.emit)
        root.addWidget(ScreenActions(self.back_btn, [self.next_btn]))
        root.addStretch()

        self._probe_ready.connect(self._apply_probe_result)
        self._action_done.connect(self._on_docker_action_done)

    def _set_docker_actions_enabled(self, enabled: bool) -> None:
        self.pull_image_btn.setEnabled(enabled)
        self.gpucheck_btn.setEnabled(enabled)
        self.doctor_btn.setEnabled(enabled)

    def _run_docker_action_async(self, kind: str, status_msg: str, fn: object) -> None:
        self._set_docker_actions_enabled(False)
        self.docker_action_status.setText(status_msg)
        self.docker_action_status.setVisible(True)

        def _bg() -> None:
            ok, detail = fn()  # type: ignore[operator]
            self._action_done.emit(kind, bool(ok), str(detail))

        threading.Thread(target=_bg, daemon=True, name=f"ql-env-{kind}").start()

    def _on_pull_worker_image(self) -> None:
        img = default_worker_image()
        self._run_docker_action_async(
            "pull",
            f"Pulling {img}…",
            lambda: pull_worker_image(img),
        )

    def _on_run_gpucheck(self) -> None:
        img = default_gpucheck_image()
        self._run_docker_action_async(
            "gpucheck",
            f"Running GPU check ({img})…",
            lambda: run_gpucheck(img),
        )

    def _on_run_doctor(self) -> None:
        img = default_worker_image()
        self._run_docker_action_async(
            "doctor",
            f"Running worker doctor --gpu ({img})…",
            lambda: run_worker_doctor(img),
        )

    def _on_docker_action_done(self, kind: str, ok: bool, detail: str) -> None:
        self._set_docker_actions_enabled(True)
        label_map = {
            "pull": "Worker image pull",
            "gpucheck": "GPU check",
            "doctor": "Worker doctor (--gpu)",
        }
        prefix = label_map.get(kind, kind)
        short = detail.strip().splitlines()[-1][:180] if detail.strip() else ""
        if ok:
            self.docker_action_status.setText(f"✓ {prefix} passed{(': ' + short) if short else ''}")
        else:
            self.docker_action_status.setText(f"✗ {prefix} failed: {short or 'see Docker logs'}")
        self.docker_action_status.setVisible(True)
        if ok and kind == "pull":
            self.run_probe_async()

    def set_cache_dir(self, path_str: str) -> None:
        if path_str:
            self._cache_dir = Path(path_str)
            self._update_path_labels()

    def set_export_dir(self, path_str: str) -> None:
        if path_str:
            self._export_dir = Path(path_str)
            self._update_path_labels()

    def _update_path_labels(self) -> None:
        try:
            c_target = self._cache_dir if self._cache_dir.exists() else Path.home()
            c_free = shutil.disk_usage(c_target).free / (1024**3)
            self.cache_lbl.setText(f"{self._cache_dir} ({c_free:.0f} GB free)")
        except OSError:
            self.cache_lbl.setText(str(self._cache_dir))

        try:
            e_target = self._export_dir if self._export_dir.exists() else Path.home()
            e_free = shutil.disk_usage(e_target).free / (1024**3)
            self.export_lbl.setText(f"{self._export_dir} ({e_free:.0f} GB free)")
        except OSError:
            self.export_lbl.setText(str(self._export_dir))

    def _browse_cache(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Cache & Temp Data Folder")
        if chosen:
            self._cache_dir = Path(chosen)
            self._update_path_labels()
            self.cache_dir_changed.emit(chosen)

    def _browse_export(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Export Folder")
        if chosen:
            self._export_dir = Path(chosen)
            self._update_path_labels()
            self.export_dir_changed.emit(chosen)

    def run_probe_async(self) -> None:
        self.recheck_btn.setEnabled(False)
        self.recheck_btn.setText("Checking…")
        cache_p = self._cache_dir if self._cache_dir.exists() else None
        export_p = self._export_dir if self._export_dir.exists() else None

        def _bg() -> None:
            rep = probe_host_hardware(scratch_path=cache_p, export_path=export_p)
            hw = rep.hardware
            wsl = (
                check_wslconfig(hw.ram_total_bytes, hw.logical_cores)
                if (sys.platform.startswith("win") and hw.is_wsl2)
                else None
            )
            ok_docker, docker_ver = check_docker_available(timeout_s=4.0)
            has_gpucheck = check_image_present(default_gpucheck_image(), timeout_s=3.0) if ok_docker else False
            self._probe_ready.emit(rep, wsl, ok_docker, docker_ver, has_gpucheck)

        threading.Thread(target=_bg, daemon=True, name="ql-env-probe").start()

    def _apply_probe_result(
        self,
        rep: object,
        wsl: object,
        ok_docker: bool,
        docker_ver: str,
        has_gpucheck: bool,
    ) -> None:
        self.recheck_btn.setEnabled(True)
        self.recheck_btn.setText("Check Again")
        if not isinstance(rep, HostProbeReport):
            return
        wsl_check = wsl if isinstance(wsl, WslConfigCheck) else None
        self._last_report = rep
        self._last_wsl = wsl_check
        hw = rep.hardware
        self._update_path_labels()

        is_windows_wsl = sys.platform.startswith("win") and hw.is_wsl2
        has_cuda = hw.gpu_name.lower() != "cpu" and hw.vram_total_bytes > 0
        host_reserve_bytes = compute_host_reserve_bytes(hw.ram_total_bytes, is_wsl2=is_windows_wsl)
        reserve_gb = host_reserve_bytes / (1024**3)
        rec_mem_bytes = (
            compute_recommended_wsl_memory_bytes(hw.ram_total_bytes)
            if is_windows_wsl
            else max(min(hw.ram_total_bytes, 4 * (1024**3)), hw.ram_total_bytes - host_reserve_bytes)
        )
        rec_gb = max(4, round(rec_mem_bytes / (1024**3)))
        total_gb = round(hw.ram_total_bytes / (1024**3))
        avail_gb = rep.effective_host_ram_bytes / (1024**3)
        rec_procs = compute_recommended_wsl_processors(hw.logical_cores)

        # GPU card
        if has_cuda:
            cc_str = f"sm_{hw.compute_capability[0]}{hw.compute_capability[1]}"
            vram_gb = hw.vram_total_bytes / (1024**3)
            self.gpu_kv.set_value("GPU Device", f"{hw.gpu_name} ({vram_gb:.1f} GB, {cc_str})", tone="green")
            set_badge(self.gpu_badge, "PASS" if ok_docker else "GPU OK", "green" if ok_docker else "amber")
            self.gpu_card.set_border_tone("")
        else:
            self.gpu_kv.set_value("GPU Device", f"No NVIDIA CUDA GPU detected ({platform.system()})", tone="red")
            set_badge(self.gpu_badge, "FAILED", "red")
            self.gpu_card.set_border_tone("red")

        if ok_docker:
            gc_txt = "gpucheck ready" if has_gpucheck else "daemon connected"
            self.gpu_kv.set_value("Docker Runtime", f"Docker {docker_ver} ({gc_txt})", tone="green")
        else:
            docker_msg = "Docker Desktop not running" if is_windows_wsl else "Docker daemon not running"
            self.gpu_kv.set_value("Docker Runtime", docker_msg, tone="amber")

        self.gpu_kv.set_value("Worker Image", default_worker_image())

        # Storage & RAM
        ram_ok = rep.memory_hygiene_warning is None
        if is_windows_wsl:
            ram_str = f"{avail_gb:.1f} GB (WSL target: {rec_gb} GB on {total_gb} GB host)"
        else:
            ram_str = f"{avail_gb:.1f} GB (container cap: {rec_gb} GB, {reserve_gb:.1f} GB host reserve on {total_gb} GB host)"
        self.storage_kv.set_value("Currently available RAM", ram_str, tone="" if ram_ok else "amber")
        if not rep.storage_supported:
            set_badge(self.storage_badge, "NETWORK PATH", "red")
        elif not ram_ok:
            set_badge(self.storage_badge, "LOW RAM", "amber")
        else:
            set_badge(self.storage_badge, "NVMe / SSD", "green")

        # Host memory / WSL tiles (gate .wslconfig checks & warnings strictly to Windows hosts)
        wsl_ok = True
        if is_windows_wsl:
            if self.wsl_card.title_lbl is not None:
                self.wsl_card.title_lbl.setText("WSL Configuration")
            self.tile_mem.label_lbl.setText("Memory Limit")
            self.tile_swap.label_lbl.setText("Swap Space")
            self.tile_reclaim.label_lbl.setText("Memory Reclaim")
            self.tile_vhd.label_lbl.setText("Virtual Disk")
            self.tile_swappiness.label_lbl.setText("Swappiness")
            wsl_ok = bool(wsl_check is not None and wsl_check.compliant)
            if wsl_ok:
                self.wsl_status_badge.setVisible(True)
                set_badge(self.wsl_status_badge, "Applied", "green")
                self.apply_wsl_btn.setVisible(False)
                self.tile_mem.set_value(f"{rec_gb} GB")
                self.tile_cpu.set_value(f"{rec_procs} of {hw.logical_cores} ({max(1, hw.logical_cores - rec_procs)} reserved)")
                self.tile_swap.set_value("4 GB")
                self.tile_reclaim.set_value("Gradual (automatic)")
                self.tile_vhd.set_value("Sparse VHD enabled")
                self.tile_swappiness.set_value("Low (1) — avoids disk paging")
            else:
                self.wsl_status_badge.setVisible(True)
                set_badge(self.wsl_status_badge, "Needs Adjustments", "amber")
                self.apply_wsl_btn.setVisible(True)
                default_cap = max(4, total_gb // 2)
                self.tile_mem.set_value(f"{default_cap} GB → {rec_gb} GB", tone="amber")
                self.tile_cpu.set_value(f"Default → {rec_procs} of {hw.logical_cores}")
                self.tile_swap.set_value("Default → 4 GB")
                self.tile_reclaim.set_value("Off → Gradual", tone="amber")
                self.tile_vhd.set_value("Standard → Sparse VHD")
                self.tile_swappiness.set_value("60 → 1 (Low)")
        else:
            is_linux = sys.platform.startswith("linux")
            if self.wsl_card.title_lbl is not None:
                self.wsl_card.title_lbl.setText(
                    "Linux Host Memory & Container Limits"
                    if is_linux
                    else "Host Memory & Container Limits"
                )
            self.wsl_status_badge.setVisible(True)
            set_badge(self.wsl_status_badge, "Native Linux" if is_linux else "Native Host", "green")
            self.apply_wsl_btn.setVisible(False)
            self.tile_mem.label_lbl.setText("Container Memory Cap")
            self.tile_mem.set_value(f"{rec_gb} GB (of {total_gb} GB)")
            self.tile_cpu.set_value(f"{hw.logical_cores} logical cores")
            self.tile_swap.label_lbl.setText("Host OS Reserve")
            self.tile_swap.set_value(f"{reserve_gb:.1f} GB reserved")
            self.tile_reclaim.label_lbl.setText("Memory Isolation")
            self.tile_reclaim.set_value("Native cgroup (--memory)")
            self.tile_vhd.label_lbl.setText("Model Storage I/O")
            self.tile_vhd.set_value("Direct SSD bind mount")
            self.tile_swappiness.label_lbl.setText("OOM Containment")
            self.tile_swappiness.set_value("Per-stage oom_score_adj=1000")

        # Top banner
        if not has_cuda:
            self.banner.set_banner(
                "Local GPU Execution Unavailable (No NVIDIA CUDA GPU)",
                "No compatible NVIDIA CUDA GPU was detected on this machine. Local optimization is disabled, but Cloud Server Mode remains available.",
                tone="red",
                badge_text="LOCAL BLOCKED",
            )
            self.next_btn.setText("Continue in Cloud Server Mode →")
        elif not wsl_ok or not ram_ok or not ok_docker:
            reasons: list[str] = []
            if is_windows_wsl and not wsl_ok:
                reasons.append(f"WSL config can be upgraded to {rec_gb} GB")
            if not ram_ok:
                reasons.append(f"only {avail_gb:.1f} GB RAM currently available")
            if not ok_docker:
                reasons.append(
                    "Docker Desktop daemon is not reachable"
                    if is_windows_wsl
                    else "Docker daemon is not reachable"
                )
            hint = (
                "Apply the recommended WSL configuration or close heavy apps for peak 8B+ throughput."
                if is_windows_wsl
                else "Ensure Docker is running and close heavy background apps for peak 8B+ throughput."
            )
            self.banner.set_banner(
                "Action Needed: Environment Optimization Recommended",
                " · ".join(reasons) + f". {hint}",
                tone="amber",
                badge_text="Warning",
            )
            self.next_btn.setText("Back to Select Model →" if self._is_settings else "Finish Setup & Select Model →")
        else:
            ready_desc = (
                f"Adaptive WSL memory allocation is active ({rec_gb} GB on {total_gb} GB host RAM). Fast internal SSD and GPU runtime verified."
                if is_windows_wsl
                else (
                    f"{'Native Linux' if sys.platform.startswith('linux') else 'Native host'} container memory limit is active "
                    f"({rec_gb} GB cap, {reserve_gb:.1f} GB host reserve on {total_gb} GB host RAM). Fast internal SSD and GPU runtime verified."
                )
            )
            self.banner.set_banner(
                "All Hardware, Storage & Container Checks Passed",
                ready_desc,
                tone="green",
                badge_text="READY",
            )
            self.next_btn.setText("Back to Select Model →" if self._is_settings else "Finish Setup & Select Model →")

        self.probe_completed.emit(rep)

    def _on_apply_wsl(self) -> None:
        if not sys.platform.startswith("win") or self._last_report is None:
            return
        hw = self._last_report.hardware
        cfg_path = apply_wslconfig(hw.ram_total_bytes, hw.logical_cores)
        self.docker_action_status.setText(
            f"Updated {cfg_path}. Run `wsl --shutdown` (then restart Docker Desktop) to activate new WSL2 limits."
        )
        self.docker_action_status.setVisible(True)
        if QApplication.instance() is not None and self.isVisible():
            ans = QMessageBox.question(
                self,
                "Restart WSL2 to Apply .wslconfig?",
                f"Updated {cfg_path} with adaptive Host_Reserve settings.\n\n"
                "WSL2 requires `wsl --shutdown` to apply the new memory and CPU limits. "
                "Run `wsl --shutdown` now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans == QMessageBox.StandardButton.Yes:
                ok, msg = run_wsl_shutdown()
                self.docker_action_status.setText(
                    f"wsl --shutdown {'completed' if ok else 'failed'}: {msg}"
                )
        self.run_probe_async()

    @property
    def last_report(self) -> HostProbeReport | None:
        return self._last_report
