"""QuantLab v2.5 MainWindow implementing the complete mockup shell, navigation & workflows."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.ir import PersistenceProfile
from quantlab_core.ir.exam import (
    TOPIC_LABELS,
    ExamReportCard,
    ExamSpec,
    SourceExamTarget,
    build_exam_comparison,
)
from quantlab_core.protocol import (
    ArtifactSealedEvent,
    ErrorEvent,
    ExamFinishedEvent,
    ExamStartedEvent,
    HelloAckEvent,
    JobFinishedEvent,
    RunExamRequest,
    StageProgressEvent,
    StartJobRequest,
)
from quantlab_core.requirements import (
    GeometryProbeResult,
    VerdictPlanner,
    compute_host_reserve_bytes,
)

from quantlab_client.services.docker_env import (
    build_docker_serve_cmd,
    run_geometry_probe_in_docker,
)
from quantlab_client.services.job_store import JobStore, StoredJobRecord
from quantlab_client.services.key_client import load_api_key
from quantlab_client.services.server_client import ServerClient
from quantlab_client.services.update_client import (
    DEFAULT_API_BASE_URL,
    DEFAULT_DL_BASE_URL,
    UpdateCheckResult,
    check_for_update,
)
from quantlab_client.services.worker_launcher import ModelInspectionOutcome, WorkerLauncher
from quantlab_client.ui.api_key_section import ApiKeyPanel
from quantlab_client.ui.components import (
    NavStepItem,
    make_badge_button,
    set_badge,
)
from quantlab_client.ui.environment_section import EnvironmentPanel
from quantlab_client.ui.exam_comparison_view import ExamComparisonViewWidget
from quantlab_client.ui.exam_widgets import ExamScoreCardWidget, TopicSelectionWidget
from quantlab_client.ui.modals import (
    AutoUpdaterDialog,
    CancelConfirmDialog,
    PostExamOfferDialog,
    PreExamOfferDialog,
    RamPressureDialog,
)
from quantlab_client.ui.model_page import ModelPage
from quantlab_client.ui.report_view import ReportViewWidget
from quantlab_client.ui.run_page import RunPage
from quantlab_client.ui.settings_page import APP_VERSION, SettingsPage
from quantlab_client.ui.statistics_page import StatisticsPage
from quantlab_client.ui.theme import ThemeMode, get_theme_qss, set_active_theme_mode
from quantlab_client.ui.verdict_panel import VerdictPanel
from quantlab_client.ui.wizard_dialog import SetupWizardDialog

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def set_windows_sleep_inhibited(active: bool) -> bool:
    """Inhibit Windows sleep while an active local job/exam is running, restoring on finish (F-15)."""
    if sys.platform != "win32":
        return False
    kernel32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
    if kernel32 is None or not hasattr(kernel32, "SetThreadExecutionState"):
        return False
    flags = _ES_CONTINUOUS | (_ES_SYSTEM_REQUIRED if active else 0)
    kernel32.SetThreadExecutionState(flags)
    return True


class _AutoSizeStackedWidget(QStackedWidget):
    """QStackedWidget sizing itself to the active page so QScrollArea never adds phantom blank space."""

    def sizeHint(self) -> QSize:
        cur = self.currentWidget()
        return cur.sizeHint() if cur is not None else super().sizeHint()

    def minimumSizeHint(self) -> QSize:
        cur = self.currentWidget()
        return cur.minimumSizeHint() if cur is not None else super().minimumSizeHint()


class MainWindow(QMainWindow):
    """Top-level QuantLab v2.5 Desktop window matching quantlab_ui_mockup.html."""

    _update_check_done = Signal(object, bool)  # UpdateCheckResult, open_dialog_when_done
    _live_probe_done = Signal(bool, object)  # ok, dict | str
    _cloud_quotas_loaded = Signal(object, object)  # quotas dict, usage dict
    _cloud_stage_progress = Signal(object)  # StageProgressEvent
    _cloud_artifact_sealed = Signal(object)  # ArtifactSealedEvent
    _cloud_job_finished = Signal(object)  # JobFinishedEvent
    _cloud_exam_finished = Signal(object)  # ExamFinishedEvent
    _cloud_error = Signal(object)  # ErrorEvent
    _cloud_job_id_assigned = Signal(str)  # cloud_job_id
    _cloud_exam_ended = Signal()

    def __init__(
        self,
        *,
        job_store: JobStore | None = None,
        worker_launcher: WorkerLauncher | None = None,
        worker_cmd_builder: Callable[[Path, Path, int], Sequence[str]] | None = None,
        server_client: ServerClient | None = None,
        cloud_poll_interval_s: float = 10.0,
        container_source_path: str = "/source",
        container_export_root: str = "/export",
        host_status_interval_s: float = 30.0,
        dev_exam_limit: int = 50,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("QuantLab Desktop - LLM Optimization Tool")
        self.resize(1180, 790)
        self.setMinimumSize(960, 660)

        self.job_store = job_store or JobStore()
        self.launcher = worker_launcher or WorkerLauncher(self)
        self._cmd_builder = worker_cmd_builder
        self._injected_server_client = server_client
        self._cloud_poll_interval_s = max(0.05, float(cloud_poll_interval_s))
        self._container_source_path = container_source_path
        self._container_export_root = container_export_root
        self._host_status_interval_s = host_status_interval_s
        self._dev_exam_limit = dev_exam_limit

        self._theme_mode: ThemeMode = "dark"
        self._onboarding_mode = not self.job_store.is_setup_completed()
        self._api_key_state = "offline"
        self._current_version = APP_VERSION
        self._latest_update_result: UpdateCheckResult | None = None
        self._checking_updates = False

        self._active_outcome: ModelInspectionOutcome | None = None
        self._pre_exam: ExamReportCard | None = None
        self._current_job: StoredJobRecord | None = None
        self._pending_exam_kind: str = "pre"  # "pre" | "post"
        self._pending_post_artifact: dict | None = None
        self._pending_exam_req_id: str | None = None
        self._active_user_topics: tuple[str, ...] = ()
        self._wizard_env_probed = False
        self._cache_dir: Path = Path.home() / "QuantLab" / "data"
        self._worker_hello_ack: HelloAckEvent | None = None
        self._worker_stderr_tail: list[str] = []
        self._active_exam_running = False
        self._live_probe_running = False
        self._active_cloud_job_id: str | None = None
        self._cloud_state_lock = threading.Lock()
        self._cloud_cancel_event = threading.Event()
        self._last_cloud_upload_id: str | None = None
        self._last_cloud_upload_dir: str | None = None

        # Root layout: Top Titlebar | (Left Nav + Scrollable Content Stack) | Bottom Statusbar
        central = QWidget()
        central.setObjectName("centralRoot")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # 1. Top Header Bar (.qt-titlebar)
        outer.addWidget(self._build_titlebar())

        # 2. Body (.qt-body: Left Sidebar + Right Content Area)
        body = QWidget()
        body_row = QHBoxLayout(body)
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)

        self._nav_frame = QFrame()
        self._nav_frame.setObjectName("qtNav")
        self._nav_frame.setFixedWidth(212)
        self._nav_layout = QVBoxLayout(self._nav_frame)
        self._nav_layout.setContentsMargins(10, 14, 10, 12)
        self._nav_layout.setSpacing(4)

        self._nav_steps_host = QVBoxLayout()
        self._nav_steps_host.setContentsMargins(0, 0, 0, 0)
        self._nav_steps_host.setSpacing(4)
        self._nav_layout.addLayout(self._nav_steps_host)
        self._nav_layout.addStretch()
        body_row.addWidget(self._nav_frame)

        # Right scrollable content host
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content_wrap = QWidget()
        content_wrap.setObjectName("contentHost")
        content_layout = QVBoxLayout(content_wrap)
        content_layout.setContentsMargins(22, 16, 22, 18)
        content_layout.setSpacing(0)

        self.stack = _AutoSizeStackedWidget()
        content_layout.addWidget(self.stack)
        self._scroll.setWidget(content_wrap)
        body_row.addWidget(self._scroll, 1)

        outer.addWidget(body, 1)

        # 3. Bottom Statusbar (.qt-statusbar)
        outer.addWidget(self._build_statusbar())

        # Instantiate all screens matching quantlab_ui_mockup.html
        self.wizard_key_page = ApiKeyPanel(is_settings=False)
        self.wizard_env_page = EnvironmentPanel(is_settings=False)
        self.model_page = ModelPage()
        self.preflight_page = VerdictPanel(standalone_page=True)
        self.topic_widget = TopicSelectionWidget(show_no_baseline_warning=False)
        self.pre_scorecard = ExamScoreCardWidget()
        self.run_page = RunPage()
        self.report_view = ReportViewWidget()
        self.comparison_view = ExamComparisonViewWidget()
        self.statistics_page = StatisticsPage(self.job_store)
        self.settings_page = SettingsPage()

        self._pages_by_id: dict[str, QWidget] = {
            "wizard_key": self.wizard_key_page,
            "wizard_host": self.wizard_env_page,
            "model_select": self.model_page,
            "preflight": self.preflight_page,
            "topic_picker": self.topic_widget,
            "pre_exam_card": self.pre_scorecard,
            "live_run": self.run_page,
            "report_view": self.report_view,
            "exam_comparison": self.comparison_view,
            "statistics": self.statistics_page,
            "settings": self.settings_page,
        }
        for page in self._pages_by_id.values():
            page.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            self.stack.addWidget(page)

        self._nav_items: list[NavStepItem] = []
        self._active_stack_widget: QWidget | None = None
        self._rebuild_sidebar()
        self.stack.currentChanged.connect(self._on_stack_changed)

        # Wire all screen signals
        self._wire_signals()

        # First-install launch starts at Setup Wizard; subsequent launches start at Select Model
        self._navigate("wizard_key" if self._onboarding_mode else "model_select")
        self._on_stack_changed(self.stack.currentIndex())
        self._sync_key_badges(self.settings_page.api_key_panel.current_state)

        # Pull latest version & notes asynchronously from public GitHub quantlab repo (skip in headless offscreen tests)
        if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            self.settings_page._about_loaded = True
            self.settings_page.about_panel.fetch_latest_commit_async()

    def _build_titlebar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("qtTitlebar")
        bar.setFixedHeight(44)
        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 0, 14, 0)
        row.setSpacing(10)

        logo = QLabel("Q")
        logo.setObjectName("qtLogo")
        logo.setFixedSize(24, 24)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title = QLabel("QuantLab Desktop")
        title.setObjectName("qtTitleText")

        self.title_ver_lbl = QLabel(f"v{APP_VERSION}")
        self.title_ver_lbl.setObjectName("qtTitleVer")

        row.addWidget(logo)
        row.addWidget(title)
        row.addWidget(self.title_ver_lbl)
        row.addStretch()

        self.api_key_pill = make_badge_button("Local-Only (No Key)", "muted")
        self.api_key_pill.clicked.connect(self._on_key_pill_clicked)
        row.addWidget(self.api_key_pill)

        self.update_pill = make_badge_button("Check Updates", "blue")
        self.update_pill.clicked.connect(self._on_open_updater)
        row.addWidget(self.update_pill)

        self.theme_toggle_btn = QPushButton("☀ White Mode")
        self.theme_toggle_btn.setObjectName("themeToggleBtn")
        self.theme_toggle_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.theme_toggle_btn.clicked.connect(self.toggle_theme)
        row.addWidget(self.theme_toggle_btn)

        return bar

    def _build_statusbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("qtStatusbar")
        bar.setFixedHeight(28)
        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 0, 14, 0)

        self.status_left = QLabel(f"QuantLab v{APP_VERSION}")
        self.status_left.setObjectName("qtStatusText")
        self.status_right = QLabel("Theme: Dark Gray")
        self.status_right.setObjectName("qtStatusText")

        row.addWidget(self.status_left)
        row.addStretch()
        row.addWidget(self.status_right)
        return bar

    def _rebuild_sidebar(self, *, sync_highlight: bool = True) -> None:
        self._nav_items.clear()
        while self._nav_steps_host.count():
            item = self._nav_steps_host.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        if self._onboarding_mode:
            steps = [
                ("wizard_key", "Setup Wizard"),
                ("wizard_host", "Environment"),
                ("model_select", "Select Model"),
                ("preflight", "Pre-Run Simulation"),
                ("topic_picker", "Model Exam"),
                ("live_run", "Running Job"),
                ("report_view", "Report & Export"),
                ("exam_comparison", "Comparison"),
                ("statistics", "Statistics"),
            ]
        else:
            steps = [
                ("model_select", "Select Model"),
                ("preflight", "Pre-Run Simulation"),
                ("topic_picker", "Model Exam"),
                ("live_run", "Running Job"),
                ("report_view", "Report & Export"),
                ("exam_comparison", "Comparison"),
                ("statistics", "Statistics"),
                ("settings", "Settings"),
            ]

        for idx, (target_id, label) in enumerate(steps, start=1):
            nav_item = NavStepItem(target_id, idx, label)
            nav_item.clicked.connect(self._navigate)
            self._nav_items.append(nav_item)
            self._nav_steps_host.addWidget(nav_item)

        if sync_highlight:
            self._sync_sidebar_highlight()

    def _sync_sidebar_highlight(self) -> None:
        cur = self.stack.currentWidget()
        cur_id = "model_select"
        for pid, widget in self._pages_by_id.items():
            if widget is cur:
                cur_id = pid
                break
        # Pre-exam scorecard highlights "Model Exam" step
        if cur_id == "pre_exam_card":
            cur_id = "topic_picker"

        active_idx = next((i for i, it in enumerate(self._nav_items) if it.target_id == cur_id), -1)
        for i, item in enumerate(self._nav_items):
            is_onboarding_step = self._onboarding_mode and item.target_id in ("wizard_key", "wizard_host")
            is_done = is_onboarding_step and active_idx > -1 and i < active_idx
            item.set_state(active=(i == active_idx), done=is_done)

    def _on_stack_changed(self, _index: int) -> None:
        cur = self.stack.currentWidget()
        prev = self._active_stack_widget
        if prev is not None and prev is not cur:
            prev.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        if cur is not None:
            cur.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._active_stack_widget = cur
        self.stack.updateGeometry()
        self._scroll.verticalScrollBar().setValue(0)
        self._sync_sidebar_highlight()

    def _navigate(self, target_id: str) -> None:
        widget = self._pages_by_id.get(target_id)
        if widget is None:
            return
        # Match mockup sidebar transition: once user gets past 'Select Model', switch to Regular Launch sidebar (with Settings)
        if self._onboarding_mode and target_id not in ("wizard_key", "wizard_host", "model_select"):
            self.job_store.mark_setup_completed_async()
            if self.settings_page.api_key_panel.current_state != self.wizard_key_page.current_state:
                self.settings_page.api_key_panel.refresh_from_keyring()
            self._onboarding_mode = False
            will_change = self.stack.currentWidget() is not widget
            self._rebuild_sidebar(sync_highlight=not will_change)
        if target_id == "wizard_host" and not self._wizard_env_probed:
            self._wizard_env_probed = True
            self.wizard_env_page.run_probe_async()
        elif target_id == "statistics":
            self.statistics_page.refresh_history()
        self.stack.setCurrentWidget(widget)

    def toggle_theme(self) -> None:
        self._theme_mode = "light" if self._theme_mode == "dark" else "dark"
        set_active_theme_mode(self._theme_mode)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(get_theme_qss(self._theme_mode))
        if self._theme_mode == "light":
            self.theme_toggle_btn.setText("☾ Dark Mode")
            self.status_right.setText("Theme: White")
        else:
            self.theme_toggle_btn.setText("☀ White Mode")
            self.status_right.setText("Theme: Dark Gray")

    def _wire_signals(self) -> None:
        # Onboarding pages
        self.wizard_key_page.key_state_changed.connect(self._on_key_state_changed)
        self.wizard_key_page.primary_action_clicked.connect(lambda: self._navigate("wizard_host"))
        self.wizard_env_page.back_clicked.connect(lambda: self._navigate("wizard_key"))
        self.wizard_env_page.next_clicked.connect(self._finish_onboarding)
        self.wizard_env_page.export_dir_changed.connect(self._sync_export_dir)
        self.wizard_env_page.cache_dir_changed.connect(self._sync_cache_dir)

        # Select Model page
        self.model_page.inspection_ready.connect(self._on_inspection_ready)
        self.model_page.test_model_first_clicked.connect(self._on_test_model_first)
        self.model_page.skip_to_optimize_clicked.connect(self._on_skip_to_optimize)
        self.model_page.preflight_requested.connect(lambda: self._navigate("preflight"))
        self.model_page.environment_requested.connect(self._open_environment_view)

        # Pre-Run Simulation page
        self.preflight_page.back_to_model_clicked.connect(lambda: self._navigate("model_select"))
        self.preflight_page.continue_clicked.connect(self._on_preflight_continue)
        self.preflight_page.switch_to_cloud_clicked.connect(self._on_switch_to_cloud)
        self.preflight_page.run_live_probe_requested.connect(self._on_run_live_probe)

        # Model Exam & Scorecard
        self.topic_widget.cancel_requested.connect(self._on_topic_cancel)
        self.topic_widget.run_exam_requested.connect(self._on_run_exam_requested)
        self.pre_scorecard.cancel_clicked.connect(lambda: self._navigate("model_select"))
        self.pre_scorecard.optimize_clicked.connect(self._on_optimize_after_pre_exam)

        # Live Run page
        self.run_page.cancel_requested.connect(self._on_cancel_active_job)
        self.run_page.resume_requested.connect(self._on_resume_current_job)
        self.run_page.take_exam_again_clicked.connect(self._on_take_exam_again)
        self.run_page.take_topic_exam_clicked.connect(self._on_take_topic_exam_no_baseline)
        self.run_page.skip_exam_clicked.connect(lambda: self._navigate("model_select"))
        self.run_page.view_report_clicked.connect(self._on_view_report)

        # Report & Comparison pages
        self.report_view.back_requested.connect(lambda: self._navigate("live_run"))
        self.report_view.new_job_requested.connect(lambda: self._navigate("model_select"))
        self.report_view.post_exam_requested.connect(self._open_post_exam_modal)
        self.comparison_view.back_requested.connect(lambda: self._navigate("report_view"))
        self.comparison_view.optimize_another_requested.connect(lambda: self._navigate("model_select"))
        self.comparison_view.test_another_format_requested.connect(self._open_post_exam_modal)

        # Statistics & Settings
        self.statistics_page.manage_key_clicked.connect(self._open_settings_key)
        self.statistics_page.select_model_clicked.connect(lambda: self._navigate("model_select"))
        self.statistics_page.resume_job_requested.connect(self._on_resume_job)
        self.settings_page.key_state_changed.connect(self._on_key_state_changed)
        self.settings_page.view_statistics_requested.connect(lambda: self._navigate("statistics"))
        self.settings_page.back_to_model_requested.connect(lambda: self._navigate("model_select"))
        self.settings_page.check_updates_requested.connect(self._on_open_updater)
        self.settings_page.update_now_requested.connect(self._on_open_updater)
        self.settings_page.export_dir_changed.connect(self._sync_export_dir)
        self.settings_page.cache_dir_changed.connect(self._sync_cache_dir)
        self.settings_page.open_wizard_requested.connect(self._open_wizard)
        self._update_check_done.connect(self._on_update_check_done)
        self._live_probe_done.connect(self._on_live_probe_done)
        self._cloud_quotas_loaded.connect(self._on_cloud_quotas_loaded)
        self._cloud_stage_progress.connect(self.run_page.on_stage_progress)
        self._cloud_artifact_sealed.connect(self.run_page.on_artifact_sealed)
        self._cloud_job_finished.connect(self._on_job_finished)
        self._cloud_exam_finished.connect(self._on_exam_finished)
        self._cloud_error.connect(self._on_worker_error)
        self._cloud_job_id_assigned.connect(self._on_cloud_job_id_assigned)
        self._cloud_exam_ended.connect(self._on_cloud_exam_ended)

        # WorkerLauncher signals
        self.launcher.hello_ack_received.connect(self._on_hello_ack)
        self.launcher.stage_started.connect(self.run_page.on_stage_started)
        self.launcher.stage_progress.connect(self.run_page.on_stage_progress)
        self.launcher.stage_finished.connect(self.run_page.on_stage_finished)
        self.launcher.host_status_received.connect(self.run_page.on_host_status)
        self.launcher.candidate_result.connect(self.run_page.on_candidate_result)
        self.launcher.artifact_sealed.connect(self.run_page.on_artifact_sealed)
        self.launcher.exam_started.connect(self._on_exam_started)
        self.launcher.exam_finished.connect(self._on_exam_finished)
        self.launcher.job_finished.connect(self._on_job_finished)
        self.launcher.error_received.connect(self._on_worker_error)
        self.launcher.stderr_line_received.connect(self._on_worker_stderr)
        self.launcher.process_exited.connect(self._on_worker_process_exited)

    def _sync_export_dir(self, path_str: str) -> None:
        if path_str:
            self.model_page.export_path_edit.setText(path_str)
            self.wizard_env_page.set_export_dir(path_str)
            self.settings_page.env_panel.set_export_dir(path_str)

    def _sync_cache_dir(self, path_str: str) -> None:
        if path_str:
            self._cache_dir = Path(path_str)
            self.wizard_env_page.set_cache_dir(path_str)
            self.settings_page.env_panel.set_cache_dir(path_str)

    def _finish_onboarding(self) -> None:
        self.job_store.mark_setup_completed_async()
        if self.settings_page.api_key_panel.current_state != self.wizard_key_page.current_state:
            self.settings_page.api_key_panel.refresh_from_keyring()
        # Keep First-Install sidebar with checkmarks while on Select Model (matches mockup);
        # moving past Select Model transitions immediately to Regular Launch sidebar (1..8 Settings).
        self._navigate("model_select")

    def _open_environment_view(self) -> None:
        if self._onboarding_mode:
            self._navigate("wizard_host")
        else:
            self.settings_page.select_tab("environment")
            self._navigate("settings")

    def _open_settings_key(self) -> None:
        self._onboarding_mode = False
        self._rebuild_sidebar()
        self.settings_page.select_tab("api_key")
        self._navigate("settings")

    def _on_key_pill_clicked(self) -> None:
        if self._onboarding_mode:
            self._navigate("wizard_key")
        else:
            self._open_settings_key()

    def _on_key_state_changed(self, state: str, _detail: str) -> None:
        self._sync_key_badges(state)

    def _sync_key_badges(self, state: str) -> None:
        self._api_key_state = state
        cloud_allowed = state == "active"
        self.model_page.set_cloud_enabled(cloud_allowed)
        self.preflight_page.set_cloud_enabled(cloud_allowed)
        self.statistics_page.set_key_state(state)
        if state == "active":
            set_badge(self.api_key_pill, "API Key: Active", "green")
            if (
                self._latest_update_result is not None
                and self._latest_update_result.status == "available"
                and self._latest_update_result.manifest is not None
            ):
                ver = self._latest_update_result.manifest.version.lstrip("v")
                set_badge(self.update_pill, f"Update v{ver} available", "green")
                self.settings_page.about_panel.set_update_available(ver)
            else:
                set_badge(self.update_pill, "Check Updates", "blue")
                self.settings_page.about_panel.set_update_available(None)
                if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
                    self._trigger_update_check(open_dialog=False)
            self._trigger_cloud_quota_refresh()
        elif state == "revoked":
            self._latest_update_result = None
            self.settings_page.about_panel.set_update_available(None)
            set_badge(self.api_key_pill, "API Key: Revoked", "red")
            set_badge(self.update_pill, "Updates blocked", "red")
        elif state == "update_required":
            set_badge(self.api_key_pill, "Update Required (426)", "amber")
            set_badge(self.update_pill, "Update Required", "amber")
            if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
                self._trigger_update_check(open_dialog=False)
        else:
            self._latest_update_result = None
            self.settings_page.about_panel.set_update_available(None)
            set_badge(self.api_key_pill, "Local-Only (No Key)", "muted")
            set_badge(self.update_pill, "Updates Locked", "muted")

    def _get_server_client(self) -> ServerClient | None:
        if self._injected_server_client is not None:
            return self._injected_server_client
        api_key = load_api_key()
        if not api_key:
            return None
        return ServerClient(
            DEFAULT_API_BASE_URL,
            api_key,
            dl_base_url=DEFAULT_DL_BASE_URL,
            client_version=self._current_version,
        )

    def _cloud_brain_credentials(self) -> tuple[str, str] | None:
        """Return (api_base_url, api_key) for Hybrid Cloud-Brain local mode when API key is active."""
        if self._api_key_state != "active":
            return None
        if self._injected_server_client is not None:
            url = str(self._injected_server_client.api_base_url or "").strip()
            key = str(self._injected_server_client.api_key or "").strip()
            return (url, key) if (url and key) else None
        api_key = (load_api_key() or "").strip()
        if not api_key:
            return None
        return (DEFAULT_API_BASE_URL, api_key)

    def _build_cloud_brain_extra(self, extra: dict | None = None) -> dict:
        """Attach active Cloud-Brain credentials (or explicit disable) to StartJobRequest.extra."""
        job_extra = dict(extra or {})
        cloud_creds = self._cloud_brain_credentials()
        if cloud_creds is not None:
            job_extra.setdefault("cloud_brain_api_url", cloud_creds[0])
            job_extra.setdefault("cloud_brain_api_key", cloud_creds[1])
            job_extra.setdefault("client_version", self._current_version)
        else:
            job_extra.pop("cloud_brain_api_key", None)
            job_extra["cloud_brain_enabled"] = False
        return job_extra

    def _is_cloud_execution_selected(self) -> bool:
        return (
            self.model_page.execution_mode == "cloud"
            and self._api_key_state == "active"
            and self._get_server_client() is not None
        )

    def _trigger_cloud_quota_refresh(self) -> None:
        client = self._get_server_client()
        if client is None:
            return
        if self._injected_server_client is None and os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            return

        def _bg() -> None:
            with suppress(Exception):
                data = client.fetch_quotas()
                quotas = dict(data.get("quotas") or {})
                usage = dict(data.get("usage") or {})
                if quotas:
                    self._cloud_quotas_loaded.emit(quotas, usage)

        threading.Thread(target=_bg, daemon=True, name="ql-quota-refresh").start()

    def _on_cloud_quotas_loaded(self, quotas: object, usage: object) -> None:
        if isinstance(quotas, dict):
            self.statistics_page.set_quotas(quotas, usage if isinstance(usage, dict) else {})

    def _on_cloud_job_id_assigned(self, cloud_job_id: str) -> None:
        if self._current_job is not None and cloud_job_id:
            self._current_job.job_id = cloud_job_id

    def _on_cloud_exam_ended(self) -> None:
        self._active_exam_running = False

    def _trigger_update_check(self, *, open_dialog: bool) -> None:
        if self._checking_updates:
            return
        api_key = load_api_key()
        if not api_key:
            if open_dialog:
                self._show_updater_dialog(UpdateCheckResult(status="no_key"))
            return
        self._checking_updates = True
        if open_dialog:
            set_badge(self.update_pill, "Checking updates…", "blue")
        cur_ver = self._current_version

        def _bg() -> None:
            res = check_for_update(
                DEFAULT_API_BASE_URL,
                api_key,
                current_version=cur_ver,
                timeout_s=6.0,
            )
            self._update_check_done.emit(res, open_dialog)

        threading.Thread(target=_bg, daemon=True, name="ql-update-check").start()

    def _on_update_check_done(self, res: object, open_dialog: bool) -> None:
        self._checking_updates = False
        if not isinstance(res, UpdateCheckResult):
            return
        self._latest_update_result = res
        if res.status == "available" and res.manifest is not None:
            ver = res.manifest.version.lstrip("v")
            set_badge(self.update_pill, f"Update v{ver} available", "green")
            self.settings_page.about_panel.set_update_available(ver)
        elif res.status == "auth_error":
            set_badge(self.update_pill, "Updates blocked", "red")
            self.settings_page.about_panel.set_update_available(None)
        elif res.status == "tamper":
            set_badge(self.update_pill, "Update blocked", "red")
            self.settings_page.about_panel.set_update_available(None)
        elif self._api_key_state == "active":
            set_badge(self.update_pill, "Check Updates", "blue")
            self.settings_page.about_panel.set_update_available(None)

        if open_dialog:
            self._show_updater_dialog(res)

    def _show_updater_dialog(self, res: UpdateCheckResult) -> None:
        dlg = AutoUpdaterDialog(
            current_version=self._current_version,
            status=res.status,
            manifest=res.manifest,
            api_key=load_api_key(),
            dl_base_url=DEFAULT_DL_BASE_URL,
            error_detail=res.detail,
            parent=self,
        )
        dlg.exec()
        if dlg.manage_key_requested:
            self._open_settings_key()
        elif dlg.relaunch_requested:
            set_windows_sleep_inhibited(False)
            self.launcher.shutdown(timeout_s=3.0)
            app = QApplication.instance()
            if app is not None:
                app.quit()

    def _on_open_updater(self) -> None:
        if self._api_key_state == "revoked":
            self._show_updater_dialog(UpdateCheckResult(status="auth_error"))
            return
        if self._api_key_state == "offline":
            self._show_updater_dialog(UpdateCheckResult(status="no_key"))
            return
        if (
            self._latest_update_result is not None
            and self._latest_update_result.status == "available"
            and self._latest_update_result.manifest is not None
        ):
            self._show_updater_dialog(self._latest_update_result)
            return
        self._trigger_update_check(open_dialog=True)

    def _open_wizard(self) -> None:
        dlg = SetupWizardDialog(self)
        dlg.exec()

    def _on_inspection_ready(self, outcome: object) -> None:
        if isinstance(outcome, ModelInspectionOutcome):
            self._active_outcome = outcome
            self._pre_exam = None
            self._active_user_topics = ()
            self.topic_widget.set_model_ready(True)
            self.preflight_page.set_verdict(outcome.verdict, outcome=outcome)
            hw = outcome.host_report.hardware
            vram_gb = hw.vram_total_bytes / (1024**3)
            self.run_page.kpi_vram[1].setText(f"{vram_gb:.1f} GB" if vram_gb > 0 else "CPU")

    def _on_preflight_continue(self) -> None:
        if self._active_outcome is None:
            return
        # Check host RAM pressure warning (§6.3) if present on Windows
        hr = self._active_outcome.host_report
        if hr.memory_hygiene_warning and self.model_page.execution_mode == "local":
            avail_gb = hr.effective_host_ram_bytes / (1024**3)
            req_gb = hr.recommended_wsl_memory_bytes / (1024**3)
            ram_dlg = RamPressureDialog(available_gb=avail_gb, required_gb=req_gb, parent=self)
            if ram_dlg.exec() != RamPressureDialog.DialogCode.Accepted:
                return

        model_name = self._active_outcome.topology.model_id
        dlg = PreExamOfferDialog(model_name=model_name, parent=self)
        res = dlg.exec()
        if res == PreExamOfferDialog.RESULT_TEST_FIRST:
            self._on_test_model_first()
        elif res == PreExamOfferDialog.RESULT_SKIP_TO_OPT:
            self._on_skip_to_optimize()

    def _on_switch_to_cloud(self) -> None:
        if self._api_key_state != "active":
            self._open_settings_key()
            return
        self.model_page.set_execution_mode("cloud")
        self._navigate("model_select")

    def _open_post_exam_modal(self) -> None:
        arts = list(self.run_page._sealed_artifacts)
        if not arts and self._current_job is not None:
            arts = list(self._current_job.sealed_artifacts)
        if not arts:
            self._navigate("topic_picker")
            return
        has_pre = self._pre_exam is not None
        pre_topics = [
            TOPIC_LABELS.get(tid, str(tid))
            for tid in (self._pre_exam.spec.selected_topics if self._pre_exam is not None else ())
        ]
        src_bytes = (
            self._current_job.source_bytes
            if self._current_job is not None
            else (self._active_outcome.topology.checkpoint_bytes if self._active_outcome else 0)
        )
        dlg = PostExamOfferDialog(
            artifacts=arts,
            has_pre_exam=has_pre,
            pre_exam_topics=pre_topics,
            source_bytes=src_bytes,
            parent=self,
        )
        if dlg.exec() == PostExamOfferDialog.DialogCode.Accepted and dlg.selected_artifact:
            if has_pre:
                self._on_take_exam_again(dlg.selected_artifact)
            else:
                self._on_take_topic_exam_no_baseline(dlg.selected_artifact)

    def _on_run_live_probe(self) -> None:
        if self._active_outcome is None or self._live_probe_running:
            return
        self._live_probe_running = True
        self.preflight_page.set_probe_running(True, "15s probe: measuring live GPU & PCIe throughput…")
        outcome = self._active_outcome
        extended = (
            self.model_page.suite_combo.currentText() == "extended-v2"
            or "math_logic" in self._active_user_topics
        )

        def _bg() -> None:
            ok, payload = run_geometry_probe_in_docker(
                source_dir=None if outcome.hf_repo_id else outcome.model_dir,
                hf_repo_id=outcome.hf_repo_id,
                extended=extended,
            )
            self._live_probe_done.emit(ok, payload)

        threading.Thread(target=_bg, daemon=True, name="ql-live-probe").start()

    def _on_live_probe_done(self, ok: bool, payload: object) -> None:
        self._live_probe_running = False
        if not ok or not isinstance(payload, dict) or self._active_outcome is None:
            err_txt = str(payload)[:120] if not ok else "invalid probe response"
            self.preflight_page.set_probe_running(False, f"15s probe failed: {err_txt}")
            return
        try:
            probe_res = GeometryProbeResult(
                gpu_uuid=str(payload.get("gpu_uuid", "")),
                image_digest=str(payload.get("image_digest", "local")),
                hidden_size=int(payload.get("hidden_size", self._active_outcome.topology.arch.hidden_size)),
                intermediate_size=int(payload.get("intermediate_size", self._active_outcome.topology.arch.intermediate_size)),
                vocab_size=int(payload.get("vocab_size", self._active_outcome.topology.arch.vocab_size)),
                offloaded_bytes=int(payload.get("offloaded_bytes", 0)),
                f_eff_tflops=float(payload["f_eff_tflops"]),
                b_vram_gbps=float(payload["b_vram_gbps"]),
                b_h2d_gbps=float(payload["b_h2d_gbps"]),
                alpha_ov=float(payload.get("alpha_ov", 0.80)),
                decode_step_s=(
                    float(payload["decode_step_s"])
                    if payload.get("decode_step_s") is not None
                    else None
                ),
                probe_duration_s=float(payload.get("probe_duration_s", 0.0)),
                cached=bool(payload.get("cached", False)),
                extended_probed=bool(payload.get("extended_probed", False)),
            )
            new_verdict = VerdictPlanner().plan(
                self._active_outcome.topology,
                self._active_outcome.host_report.hardware,
                self.model_page.selected_codecs(),
                persistence=PersistenceProfile.SSD_ENDURANCE,
                suite=self.model_page.suite_combo.currentText(),
                user_topics=self._active_user_topics,
                probe=probe_res,
            )
            updated = ModelInspectionOutcome(
                model_dir=self._active_outcome.model_dir,
                topology=self._active_outcome.topology,
                host_report=self._active_outcome.host_report,
                verdict=new_verdict,
                hf_repo_id=self._active_outcome.hf_repo_id,
            )
            self._active_outcome = updated
            self.preflight_page.set_verdict(new_verdict, outcome=updated)
            self.preflight_page.set_probe_running(
                False,
                f"15s probe: live ({probe_res.f_eff_tflops:.1f} TFLOPS, {probe_res.b_h2d_gbps:.1f} GB/s H2D)",
            )
        except (KeyError, TypeError, ValueError) as exc:
            self.preflight_page.set_probe_running(False, f"15s probe parse error: {exc}")

    def _ensure_worker_running(self, source_dir: Path | None, export_dir: Path) -> None:
        cloud_creds = self._cloud_brain_credentials()
        worker_env: dict[str, str] | None = None
        env_passthrough: tuple[str, ...] = ()
        if cloud_creds is not None:
            worker_env = {
                "QUANTLAB_API_URL": cloud_creds[0],
                "QUANTLAB_API_KEY": cloud_creds[1],
            }
            env_passthrough = ("QUANTLAB_API_URL", "QUANTLAB_API_KEY")
        if self.launcher.is_running:
            if self.launcher.paths_match(source_dir, export_dir) and self.launcher.env_matches(
                worker_env
            ):
                return
            # F-07 / L-Q3: Restart Docker worker cleanly whenever bind mounts or API key state changed
            self.launcher.shutdown(timeout_s=5.0)
        self._worker_stderr_tail.clear()
        if self._active_outcome is not None:
            hr = self._active_outcome.host_report
            hw = hr.hardware
            reserve = compute_host_reserve_bytes(hw.ram_total_bytes, is_wsl2=hw.is_wsl2)
            safe_limit = max(min(hw.ram_total_bytes, 4 * 1024**3), hw.ram_total_bytes - reserve)
            ram_limit = (
                min(hr.recommended_wsl_memory_bytes, safe_limit)
                if hr.recommended_wsl_memory_bytes > 0
                else safe_limit
            )
        else:
            ram_limit = 24 * 1024**3
        if self._cmd_builder is not None:
            cmd = self._cmd_builder(source_dir or export_dir, export_dir, ram_limit)
        else:
            cmd = build_docker_serve_cmd(
                source_dir=source_dir,
                export_dir=export_dir,
                ram_limit_bytes=ram_limit,
                env_passthrough=env_passthrough,
                host_status_interval_s=self._host_status_interval_s,
            )
        export_dir.mkdir(parents=True, exist_ok=True)
        scratch_ref = self._cache_dir if self._cache_dir.exists() else (source_dir or export_dir)
        self.launcher.start(
            cmd,
            export_dir=export_dir,
            source_dir=source_dir,
            scratch_dir=scratch_ref,
            host_status_interval_s=self._host_status_interval_s,
            env=worker_env,
        )
        self.launcher.send_hello(self._current_version)

    def _on_test_model_first(self) -> None:
        self._pending_exam_kind = "pre"
        self.topic_widget.set_show_no_baseline_warning(False)
        self.stack.setCurrentWidget(self.topic_widget)

    def _on_skip_to_optimize(self) -> None:
        self._pre_exam = None
        self._active_user_topics = ()
        self._start_optimization_job()

    def _on_topic_cancel(self) -> None:
        if self._pending_exam_kind == "post":
            self.stack.setCurrentWidget(self.run_page)
        else:
            self.stack.setCurrentWidget(self.model_page)

    def _on_run_exam_requested(self, spec: object) -> None:
        if not isinstance(spec, ExamSpec) or self._active_outcome is None:
            return
        hf_repo = self._active_outcome.hf_repo_id
        source_dir = None if hf_repo else self._active_outcome.model_dir
        export_dir = Path(self.model_page.export_path_edit.text().strip() or str(Path.home()))
        req_id = f"exam-{uuid.uuid4().hex[:10]}"
        self._pending_exam_req_id = req_id
        topo = self._active_outcome.topology

        if self._pending_exam_kind == "pre":
            target_dict = {
                "kind": "source",
                "model_fingerprint": topo.behavior_fingerprint,
                "total_bytes": topo.checkpoint_bytes,
            }
        else:
            art = self._pending_post_artifact or {}
            art_dir = str(art.get("artifact_dir", ""))
            if art_dir and not art_dir.startswith("/export"):
                try:
                    rel = Path(art_dir).resolve().relative_to(export_dir.resolve()).as_posix()
                    art_dir = f"{self._container_export_root.rstrip('/')}/{rel}"
                except ValueError:
                    pass
            target_dict = {
                "kind": "artifact",
                "job_id": str(art.get("job_id", self._current_job.job_id if self._current_job else "")),
                "artifact_id": str(art.get("artifact_id", "")),
                "codec_id": str(art.get("codec_id", "")),
                "variant_id": str(art.get("variant_id", "")),
                "total_bytes": int(art.get("total_bytes", 0)),
                "artifact_dir": art_dir,
            }

        if self._is_cloud_execution_selected():
            client = self._get_server_client()
            assert client is not None
            self._active_exam_running = True
            self._cloud_cancel_event.clear()
            self.run_page.on_exam_started(list(spec.selected_topics), spec.suite_mode)
            exam_spec_dict = {
                "selected_topics": list(spec.selected_topics),
                "suite_mode": spec.suite_mode,
            }
            self._run_cloud_exam_async(
                client=client,
                req_id=req_id,
                hf_repo=hf_repo,
                source_dir=source_dir,
                target_dict=target_dict,
                exam_spec_dict=exam_spec_dict,
            )
            return

        self._ensure_worker_running(source_dir, export_dir)
        worker_model_src = hf_repo or self._container_source_path

        self._active_exam_running = True
        set_windows_sleep_inhibited(True)
        self.launcher.send_run_exam(
            RunExamRequest(
                request_id=req_id,
                model_source=worker_model_src,
                target=target_dict,
                spec={
                    "selected_topics": list(spec.selected_topics),
                    "suite_mode": spec.suite_mode,
                },
                dev_limit=self._dev_exam_limit,
            )
        )

    def _run_cloud_exam_async(
        self,
        *,
        client: ServerClient,
        req_id: str,
        hf_repo: str | None,
        source_dir: Path | None,
        target_dict: dict,
        exam_spec_dict: dict,
    ) -> None:
        def _bg() -> None:
            try:
                upload_id: str | None = None
                if target_dict.get("kind") == "source" and not hf_repo and source_dir is not None:
                    src_key = str(source_dir.resolve())
                    with self._cloud_state_lock:
                        cached_dir = self._last_cloud_upload_dir
                        cached_id = self._last_cloud_upload_id
                    if cached_dir == src_key and cached_id:
                        upload_id = cached_id
                    else:
                        upload_id = client.upload_model_dir(
                            source_dir,
                            idempotency_key=f"upl-exam-{req_id}",
                        )
                        with self._cloud_state_lock:
                            self._last_cloud_upload_dir = src_key
                            self._last_cloud_upload_id = upload_id

                submitted = client.submit_exam_job(
                    exam_target=target_dict,
                    exam_spec=exam_spec_dict,
                    idempotency_key=f"exam-{req_id}",
                    source_hf_repo=hf_repo,
                    source_upload_id=upload_id,
                )
                cloud_job_id = str(submitted["job_id"])
                with self._cloud_state_lock:
                    self._active_cloud_job_id = cloud_job_id

                terminal_states = {
                    "EXAM_COMPLETE",
                    "SUCCEEDED",
                    "FAILED",
                    "CANCELLED",
                    "E_WORKER_CRASH",
                    "E_TIMEOUT",
                    "E_DRIVER",
                    "E_SOURCE_GONE",
                }
                while not self._cloud_cancel_event.is_set():
                    st_doc = client.get_job(cloud_job_id)
                    status = str(st_doc.get("status", "QUEUED")).upper()
                    if status in terminal_states or status.startswith("E_"):
                        exams = list(st_doc.get("exams") or ())
                        if status == "EXAM_COMPLETE" and exams:
                            self._cloud_exam_finished.emit(
                                ExamFinishedEvent(request_id=req_id, report_card=dict(exams[-1]))
                            )
                        else:
                            self._cloud_error.emit(
                                ErrorEvent(
                                    code="CLOUD_EXAM_FAILED",
                                    message=f"Cloud exam {cloud_job_id} ended with status {status}",
                                )
                            )
                        return
                    self._cloud_cancel_event.wait(self._cloud_poll_interval_s)
            except Exception as exc:  # noqa: BLE001 - surface cloud exam failures cleanly in UI
                self._cloud_error.emit(
                    ErrorEvent(code="CLOUD_EXAM_ERROR", message=f"Cloud exam error: {exc}")
                )
            finally:
                with self._cloud_state_lock:
                    self._active_cloud_job_id = None
                self._cloud_exam_ended.emit()
                self._trigger_cloud_quota_refresh()

        threading.Thread(target=_bg, daemon=True, name="ql-cloud-exam").start()

    def _on_optimize_after_pre_exam(self, card: object) -> None:
        if isinstance(card, ExamReportCard):
            self._pre_exam = card
            self._active_user_topics = tuple(card.spec.selected_topics)
        self._start_optimization_job()

    def _start_optimization_job(
        self,
        *,
        limit_per_task: int | None = None,
        extra: dict | None = None,
        resume_job_id: str | None = None,
    ) -> StoredJobRecord | None:
        if self._active_outcome is None:
            return None
        hf_repo = self._active_outcome.hf_repo_id
        source_dir = None if hf_repo else self._active_outcome.model_dir
        export_dir = Path(self.model_page.export_path_edit.text().strip() or str(Path.home()))
        topo = self._active_outcome.topology
        codecs = list(self.model_page.selected_codecs())
        suite = self.model_page.suite_combo.currentText()
        if suite == "core-v2" and "math_logic" in self._active_user_topics:
            suite = "extended-v2"

        if self._is_cloud_execution_selected() and not resume_job_id:
            client = self._get_server_client()
            assert client is not None
            job_id = f"cloud-{uuid.uuid4().hex[:8]}"
            rec = StoredJobRecord(
                job_id=job_id,
                model_source=hf_repo or str(self._active_outcome.model_dir),
                model_fingerprint=topo.behavior_fingerprint,
                source_bytes=topo.checkpoint_bytes,
                codecs=codecs,
                suite=suite,
                pre_exam_id=self._pre_exam.exam_id if self._pre_exam is not None else None,
                status="RUNNING",
                export_dir=str(export_dir),
            )
            self._current_job = rec
            self.job_store.save_job_async(rec)
            self.run_page.reset_for_job(
                job_id,
                has_pre_exam=(self._pre_exam is not None),
                codecs=codecs,
                execution_mode="Cloud Server",
            )
            self.stack.setCurrentWidget(self.run_page)
            self._cloud_cancel_event.clear()
            self._run_cloud_optimize_async(
                client=client,
                local_rec=rec,
                hf_repo=hf_repo,
                source_dir=source_dir,
                export_dir=export_dir,
                codecs=codecs,
                suite=suite,
                threshold_avg=float(self.model_page.threshold_spin.value()),
                param_count=int(topo.param_count),
            )
            return rec

        self._ensure_worker_running(source_dir, export_dir)

        job_id = resume_job_id or f"job-{uuid.uuid4().hex[:8]}"
        rec = StoredJobRecord(
            job_id=job_id,
            model_source=hf_repo or str(self._active_outcome.model_dir),
            model_fingerprint=topo.behavior_fingerprint,
            source_bytes=topo.checkpoint_bytes,
            codecs=codecs,
            suite=suite,
            pre_exam_id=self._pre_exam.exam_id if self._pre_exam is not None else None,
            status="RUNNING",
            export_dir=str(export_dir),
        )
        self._current_job = rec
        self.job_store.save_job_async(rec)

        self.run_page.reset_for_job(
            job_id,
            has_pre_exam=(self._pre_exam is not None),
            codecs=codecs,
            execution_mode="Local",
        )
        self.stack.setCurrentWidget(self.run_page)

        set_windows_sleep_inhibited(True)
        job_extra = self._build_cloud_brain_extra(extra)
        self.launcher.send_start_job(
            StartJobRequest(
                job_id=job_id,
                model_source=hf_repo or self._container_source_path,
                codecs=codecs,
                suite=suite,
                threshold_avg=float(self.model_page.threshold_spin.value()),
                floor_task=0.90,
                user_topics=list(self._active_user_topics),
                pre_exam_id=rec.pre_exam_id,
                out_dir=self._container_export_root,
                limit_per_task=limit_per_task,
                resume=bool(resume_job_id),
                extra=job_extra,
            )
        )
        return rec

    def _run_cloud_optimize_async(
        self,
        *,
        client: ServerClient,
        local_rec: StoredJobRecord,
        hf_repo: str | None,
        source_dir: Path | None,
        export_dir: Path,
        codecs: list[str],
        suite: str,
        threshold_avg: float,
        param_count: int,
    ) -> None:
        rec_snapshot = JobStore._clone_job(local_rec)

        def _bg() -> None:
            t0 = time.monotonic()
            cloud_job_id = rec_snapshot.job_id
            try:
                upload_id: str | None = None
                if not hf_repo and source_dir is not None:
                    src_key = str(source_dir.resolve())
                    with self._cloud_state_lock:
                        cached_dir = self._last_cloud_upload_dir
                        cached_id = self._last_cloud_upload_id
                    if cached_dir == src_key and cached_id:
                        upload_id = cached_id
                    else:
                        self._cloud_stage_progress.emit(
                            StageProgressEvent(
                                job_id=cloud_job_id,
                                stage_id="cloud.upload",
                                track_id="cloud",
                                fraction=0.05,
                                message="Uploading model files to QuantLab Cloud…",
                            )
                        )

                        def _upl_cb(fname: str, sent: int, total: int) -> None:
                            frac = min(0.95, sent / max(1, total))
                            self._cloud_stage_progress.emit(
                                StageProgressEvent(
                                    job_id=cloud_job_id,
                                    stage_id="cloud.upload",
                                    track_id="cloud",
                                    fraction=frac,
                                    message=f"Uploading {fname} ({sent // (1024 * 1024)}/{max(1, total // (1024 * 1024))} MiB)…",
                                )
                            )

                        upload_id = client.upload_model_dir(
                            source_dir,
                            idempotency_key=f"upl-{rec_snapshot.job_id}",
                            progress_cb=_upl_cb,
                        )
                        with self._cloud_state_lock:
                            self._last_cloud_upload_dir = src_key
                            self._last_cloud_upload_id = upload_id

                payload: dict[str, object] = {
                    "job_kind": "optimize",
                    "formats": list(codecs),
                    "min_bits_per_weight": 4.0,
                    "pre_exam_id": rec_snapshot.pre_exam_id,
                    "gate_policy": {
                        "threshold_avg": threshold_avg,
                        "floor_task": 0.90,
                        "user_topics": list(self._active_user_topics),
                        "suite": suite,
                        "param_count": param_count,
                    },
                }
                if hf_repo:
                    payload["source_hf_repo"] = hf_repo
                elif upload_id:
                    payload["source_upload_id"] = upload_id

                submitted = client.submit_job(payload, idempotency_key=f"opt-{rec_snapshot.job_id}")
                cloud_job_id = str(submitted["job_id"])
                with self._cloud_state_lock:
                    self._active_cloud_job_id = cloud_job_id
                rec_snapshot.job_id = cloud_job_id
                self.job_store.save_job(rec_snapshot)
                self._cloud_job_id_assigned.emit(cloud_job_id)

                self._cloud_stage_progress.emit(
                    StageProgressEvent(
                        job_id=cloud_job_id,
                        stage_id="cloud.batch",
                        track_id="cloud",
                        fraction=0.15,
                        message=f"Submitted cloud job {cloud_job_id} (QUEUED)…",
                    )
                )

                terminal_states = {"SUCCEEDED", "PARTIAL", "FAILED", "NO_PASS", "CANCELLED"}
                status_fracs = {
                    "QUEUED": 0.15,
                    "DISPATCHED": 0.25,
                    "PROVISIONING": 0.35,
                    "RUNNING": 0.65,
                    "PREEMPTED": 0.50,
                    "FINALIZING": 0.85,
                }
                final_doc: dict[str, object] = {}
                while not self._cloud_cancel_event.is_set():
                    st_doc = client.get_job(cloud_job_id)
                    status = str(st_doc.get("status", "QUEUED")).upper()
                    if status in terminal_states or status.startswith("E_"):
                        final_doc = st_doc
                        break
                    self._cloud_stage_progress.emit(
                        StageProgressEvent(
                            job_id=cloud_job_id,
                            stage_id="cloud.batch",
                            track_id="cloud",
                            fraction=status_fracs.get(status, 0.5),
                            message=f"Cloud Batch job {cloud_job_id}: {status}…",
                        )
                    )
                    self._cloud_cancel_event.wait(self._cloud_poll_interval_s)

                if self._cloud_cancel_event.is_set():
                    with suppress(Exception):
                        client.cancel_job(cloud_job_id)
                    self._cloud_job_finished.emit(
                        JobFinishedEvent(
                            job_id=cloud_job_id,
                            status="CANCELLED",
                            sealed_artifacts=[],
                            track_errors={},
                            elapsed_seconds=round(max(0.0, time.monotonic() - t0), 2),
                        )
                    )
                    return

                final_status = str(final_doc.get("status", "FAILED")).upper()
                sealed_list: list[dict[str, object]] = []
                if final_status in ("SUCCEEDED", "PARTIAL"):
                    for art in list(final_doc.get("artifacts") or ()):
                        if not isinstance(art, dict) or art.get("expired"):
                            continue
                        art_id = str(art["artifact_id"])
                        codec_id = str(art.get("codec_id", "gguf"))
                        variant_id = str(art.get("variant_id", ""))
                        art_dir = export_dir / cloud_job_id / codec_id
                        self._cloud_stage_progress.emit(
                            StageProgressEvent(
                                job_id=cloud_job_id,
                                stage_id=f"cloud.download.{codec_id}",
                                track_id=codec_id,
                                fraction=0.90,
                                message=f"Downloading verified {codec_id.upper()} artifact via quantlab-dl…",
                            )
                        )
                        dl_file, _rep, _sha = client.download_artifact(art_id, art_dir)
                        ev_art = ArtifactSealedEvent(
                            job_id=cloud_job_id,
                            artifact_id=art_id,
                            codec_id=codec_id,
                            variant_id=variant_id,
                            artifact_dir=str(art_dir),
                            total_bytes=int(dl_file.stat().st_size),
                            report_path=str(art_dir / "report.json"),
                            verified_manifest_path=str(art_dir / "report.json"),
                        )
                        self._cloud_artifact_sealed.emit(ev_art)
                        sealed_list.append(
                            {
                                "job_id": cloud_job_id,
                                "artifact_id": art_id,
                                "codec_id": codec_id,
                                "variant_id": variant_id,
                                "artifact_dir": str(art_dir),
                                "total_bytes": int(dl_file.stat().st_size),
                                "report_path": str(art_dir / "report.json"),
                            }
                        )

                mapped_status = (
                    "COMPLETE"
                    if final_status == "SUCCEEDED"
                    else (final_status if final_status in ("PARTIAL", "NO_PASS", "CANCELLED") else "FAILED")
                )
                self._cloud_job_finished.emit(
                    JobFinishedEvent(
                        job_id=cloud_job_id,
                        status=mapped_status,  # type: ignore[arg-type]
                        sealed_artifacts=sealed_list,
                        track_errors={} if final_status in ("SUCCEEDED", "PARTIAL") else {"cloud": final_status},
                        elapsed_seconds=round(max(0.0, time.monotonic() - t0), 2),
                    )
                )
            except Exception as exc:  # noqa: BLE001 - surface cloud optimization error cleanly
                self._cloud_error.emit(
                    ErrorEvent(code="CLOUD_JOB_ERROR", message=f"Cloud optimization failed: {exc}")
                )
                self._cloud_job_finished.emit(
                    JobFinishedEvent(
                        job_id=cloud_job_id,
                        status="FAILED",
                        sealed_artifacts=[],
                        track_errors={"cloud": str(exc)},
                        elapsed_seconds=round(max(0.0, time.monotonic() - t0), 2),
                    )
                )
            finally:
                with self._cloud_state_lock:
                    self._active_cloud_job_id = None
                self._trigger_cloud_quota_refresh()

        threading.Thread(target=_bg, daemon=True, name="ql-cloud-opt").start()

    def _on_resume_current_job(self) -> None:
        if self._current_job is not None:
            self._on_resume_job(self._current_job)

    def _on_resume_job(self, rec_obj: object) -> None:
        if not isinstance(rec_obj, StoredJobRecord):
            return
        from quantlab_core.inspect import is_hf_repo_id

        rec = rec_obj
        is_hf = is_hf_repo_id(rec.model_source)
        source_dir = None if is_hf else Path(rec.model_source)
        export_dir = Path(rec.export_dir or self.model_page.export_path_edit.text().strip() or str(Path.home()))
        if rec.pre_exam_id and self._pre_exam is None:
            self._pre_exam = self.job_store.load_exam(rec.pre_exam_id)
            if self._pre_exam is not None:
                self._active_user_topics = tuple(self._pre_exam.spec.selected_topics)

        self._ensure_worker_running(source_dir, export_dir)
        rec.status = "RUNNING"
        self._current_job = rec
        self.job_store.save_job_async(rec)

        self.run_page.reset_for_job(
            rec.job_id,
            has_pre_exam=(self._pre_exam is not None),
            codecs=rec.codecs,
            execution_mode="Local",
        )
        self.run_page.stage_label.setText(f"Resuming job {rec.job_id} (purging unsealed staging)…")
        self.stack.setCurrentWidget(self.run_page)

        set_windows_sleep_inhibited(True)
        self.launcher.send_start_job(
            StartJobRequest(
                job_id=rec.job_id,
                model_source=rec.model_source if is_hf else self._container_source_path,
                codecs=list(rec.codecs),
                suite=rec.suite,
                threshold_avg=float(self.model_page.threshold_spin.value()),
                floor_task=0.90,
                user_topics=list(self._active_user_topics),
                pre_exam_id=rec.pre_exam_id,
                out_dir=self._container_export_root,
                resume=True,
                extra=self._build_cloud_brain_extra(),
            )
        )

    def _on_cancel_active_job(self) -> None:
        if self._current_job is None:
            return
        if self.isVisible():
            dlg = CancelConfirmDialog(self)
            if dlg.exec() != CancelConfirmDialog.DialogCode.Accepted:
                return
        with self._cloud_state_lock:
            cid = self._active_cloud_job_id
        if cid is not None:
            self._cloud_cancel_event.set()
            client = self._get_server_client()
            if client is not None:
                threading.Thread(
                    target=lambda: client.cancel_job(cid),
                    daemon=True,
                    name="ql-cloud-cancel",
                ).start()
            return
        self.launcher.send_cancel_job(self._current_job.job_id)

    def _on_job_finished(self, ev: object) -> None:
        if not isinstance(ev, JobFinishedEvent):
            return
        set_windows_sleep_inhibited(False)
        if self._current_job is not None:
            self._current_job.status = ev.status
            self._current_job.sealed_artifacts = [dict(a) for a in ev.sealed_artifacts]
            self.job_store.save_job_async(self._current_job)
            pre_exam_id = self._current_job.pre_exam_id
            if self._pre_exam is None and pre_exam_id:
                self._pre_exam = self.job_store.load_exam(pre_exam_id)
        self.run_page.on_job_finished(ev, has_pre_exam=(self._pre_exam is not None))
        if self.stack.currentWidget() is self.statistics_page:
            self.statistics_page.refresh_history()

    def _on_take_exam_again(self, art: dict) -> None:
        if self._pre_exam is None:
            self._on_take_topic_exam_no_baseline(art)
            return
        # Case A: auto-evaluate exact same pre_exam.spec with zero re-selection prompt
        self._pending_exam_kind = "post"
        self._pending_post_artifact = art
        self._on_run_exam_requested(self._pre_exam.spec)

    def _on_take_topic_exam_no_baseline(self, art: dict) -> None:
        # Case B: reuse shared TopicSelectionWidget(show_no_baseline_warning=True)
        self._pending_exam_kind = "post"
        self._pending_post_artifact = art
        self.topic_widget.set_model_ready(True)
        self.topic_widget.set_show_no_baseline_warning(True)
        self.stack.setCurrentWidget(self.topic_widget)

    def _on_hello_ack(self, ev: object) -> None:
        if not isinstance(ev, HelloAckEvent):
            return
        self._worker_hello_ack = ev
        gpu_txt = f" · {ev.gpu_name}" if ev.gpu_name else ""
        self.status_left.setText(
            f"QuantLab v{self._current_version} · Worker v{ev.engine_version}{gpu_txt}"
        )

    def _on_exam_started(self, ev: object) -> None:
        if not isinstance(ev, ExamStartedEvent):
            return
        self._active_exam_running = True
        self.status_left.setText(
            f"QuantLab v{self._current_version} · Running {ev.target_kind} exam ({ev.suite_mode})…"
        )
        self.run_page.on_exam_started(ev.selected_topics, ev.suite_mode)

    def _on_worker_stderr(self, line: str) -> None:
        cleaned = line.strip()
        if cleaned:
            self._worker_stderr_tail.append(cleaned)
            if len(self._worker_stderr_tail) > 40:
                del self._worker_stderr_tail[:-40]

    def _on_worker_process_exited(self, exit_code: int) -> None:
        set_windows_sleep_inhibited(False)
        was_running_job = self._current_job is not None and self._current_job.status == "RUNNING"
        was_running_exam = self._active_exam_running
        self._active_exam_running = False
        if not was_running_job and not was_running_exam and exit_code == 0:
            return
        tail = " | ".join(self._worker_stderr_tail[-3:])
        if was_running_job and self._current_job is not None:
            self._current_job.status = "FAILED"
            self.job_store.save_job_async(self._current_job)
            self.run_page.on_worker_crashed(exit_code, stderr_tail=tail)
            if self.stack.currentWidget() is self.statistics_page:
                self.statistics_page.refresh_history()
        self.status_left.setText(
            f"QuantLab v{self._current_version} · Worker exited (code {exit_code})"
        )
        if (was_running_job or was_running_exam or exit_code != 0) and QApplication.instance() is not None and self.isVisible():
            QMessageBox.warning(
                self,
                "QuantLab Worker Exited Unexpectedly",
                f"The local worker container exited with code {exit_code}.\n"
                + (f"\nLast worker stderr:\n{tail}" if tail else ""),
            )

    def _on_exam_finished(self, ev: object) -> None:
        if not isinstance(ev, ExamFinishedEvent):
            return
        self._active_exam_running = False
        set_windows_sleep_inhibited(False)
        card = self.job_store.exam_from_dict(ev.report_card)
        self.job_store.save_exam_async(card)

        if isinstance(card.target, SourceExamTarget) or self._pending_exam_kind == "pre":
            self._pre_exam = card
            model_lbl = self._active_outcome.topology.model_id if self._active_outcome else ""
            self.pre_scorecard.set_report_card(card, model_label=model_lbl)
            self.stack.setCurrentWidget(self.pre_scorecard)
            return

        # Post-optimization exam finished -> build Comparison View
        src_bytes = (
            self._current_job.source_bytes
            if self._current_job is not None
            else (self._active_outcome.topology.checkpoint_bytes if self._active_outcome else 0)
        )
        pre_card = self._pre_exam
        if pre_card is None and self._current_job is not None and self._current_job.pre_exam_id:
            pre_card = self.job_store.load_exam(self._current_job.pre_exam_id)

        cmp_view = build_exam_comparison(pre_card, card, source_bytes=src_bytes)
        if self._current_job is not None:
            self.job_store.save_comparison_async(self._current_job.job_id, cmp_view)
        self.comparison_view.set_comparison_view(cmp_view)
        self.stack.setCurrentWidget(self.comparison_view)

    def _on_view_report(self, art: dict) -> None:
        art_dir_str = str(art.get("artifact_dir", ""))
        export_dir = Path(self.model_page.export_path_edit.text().strip() or str(Path.home()))
        if art_dir_str.startswith(self._container_export_root):
            rel = art_dir_str[len(self._container_export_root) :].lstrip("/")
            local_dir = export_dir / rel
        else:
            local_dir = Path(art_dir_str)
        self.report_view.load_artifact_dir(local_dir)
        self.stack.setCurrentWidget(self.report_view)

    def _on_worker_error(self, ev: object) -> None:
        set_windows_sleep_inhibited(False)
        msg = getattr(ev, "message", str(ev))
        if QApplication.instance() is not None and self.isVisible():
            QMessageBox.warning(self, "QuantLab Worker Notice", msg)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        set_windows_sleep_inhibited(False)
        self.launcher.shutdown(timeout_s=3.0)
        self.job_store.flush(timeout_s=2.0)
        super().closeEvent(event)
