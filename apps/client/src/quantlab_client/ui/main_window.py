"""QuantLab MainWindow integrating pre/post Topic Exams, Option A, Docker worker & Comparison View."""

from __future__ import annotations

import ctypes
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.ir.exam import (
    ExamReportCard,
    ExamSpec,
    SourceExamTarget,
    build_exam_comparison,
)
from quantlab_core.protocol import (
    ExamFinishedEvent,
    JobFinishedEvent,
    RunExamRequest,
    StartJobRequest,
)

from quantlab_client.services.docker_env import build_docker_serve_cmd
from quantlab_client.services.job_store import JobStore, StoredJobRecord
from quantlab_client.services.worker_launcher import ModelInspectionOutcome, WorkerLauncher
from quantlab_client.ui.exam_comparison_view import ExamComparisonViewWidget
from quantlab_client.ui.exam_widgets import ExamScoreCardWidget, TopicSelectionWidget
from quantlab_client.ui.model_page import ModelPage
from quantlab_client.ui.report_view import ReportViewWidget
from quantlab_client.ui.run_page import RunPage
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


class MainWindow(QMainWindow):
    """Top-level QuantLab Desktop window orchestrating the full §5.1 DRY exam & optimization flow."""

    def __init__(
        self,
        *,
        job_store: JobStore | None = None,
        worker_launcher: WorkerLauncher | None = None,
        worker_cmd_builder: Callable[[Path, Path, int], Sequence[str]] | None = None,
        container_source_path: str = "/source",
        container_export_root: str = "/export",
        host_status_interval_s: float = 30.0,
        dev_exam_limit: int = 50,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("QuantLab v2.5 — LLM Optimization & Statistical Quality Gate")
        self.resize(1040, 760)

        self.job_store = job_store or JobStore()
        self.launcher = worker_launcher or WorkerLauncher(self)
        self._cmd_builder = worker_cmd_builder
        self._container_source_path = container_source_path
        self._container_export_root = container_export_root
        self._host_status_interval_s = host_status_interval_s
        self._dev_exam_limit = dev_exam_limit

        self._active_outcome: ModelInspectionOutcome | None = None
        self._pre_exam: ExamReportCard | None = None
        self._current_job: StoredJobRecord | None = None
        self._pending_exam_kind: str = "pre"  # "pre" | "post"
        self._pending_post_artifact: dict | None = None
        self._pending_exam_req_id: str | None = None
        self._active_user_topics: tuple[str, ...] = ()

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        # Top navigation / status bar
        nav = QHBoxLayout()
        self.title_lbl = QLabel("QuantLab v2.5")
        self.title_lbl.setStyleSheet("font-size: 16px; font-weight: 700; color: #38bdf8;")
        self.wizard_btn = QPushButton("Environment Setup Wizard")
        self.wizard_btn.clicked.connect(self._open_wizard)
        nav.addWidget(self.title_lbl)
        nav.addStretch()
        nav.addWidget(self.wizard_btn)
        outer.addLayout(nav)

        self.stack = QStackedWidget()
        outer.addWidget(self.stack)

        # Pages
        self.model_page = ModelPage()
        self.topic_widget = TopicSelectionWidget(show_no_baseline_warning=False)
        self.pre_scorecard = ExamScoreCardWidget()
        self.run_page = RunPage()
        self.comparison_view = ExamComparisonViewWidget()
        self.report_view = ReportViewWidget()

        for p in (
            self.model_page,
            self.topic_widget,
            self.pre_scorecard,
            self.run_page,
            self.comparison_view,
            self.report_view,
        ):
            self.stack.addWidget(p)

        # Wire page signals
        self.model_page.inspection_ready.connect(self._on_inspection_ready)
        self.model_page.test_model_first_clicked.connect(self._on_test_model_first)
        self.model_page.skip_to_optimize_clicked.connect(self._on_skip_to_optimize)

        self.topic_widget.cancel_requested.connect(self._on_topic_cancel)
        self.topic_widget.run_exam_requested.connect(self._on_run_exam_requested)

        self.pre_scorecard.cancel_clicked.connect(lambda: self.stack.setCurrentWidget(self.model_page))
        self.pre_scorecard.optimize_clicked.connect(self._on_optimize_after_pre_exam)

        self.run_page.cancel_requested.connect(self._on_cancel_active_job)
        self.run_page.take_exam_again_clicked.connect(self._on_take_exam_again)
        self.run_page.take_topic_exam_clicked.connect(self._on_take_topic_exam_no_baseline)
        self.run_page.skip_exam_clicked.connect(lambda: self.stack.setCurrentWidget(self.model_page))
        self.run_page.view_report_clicked.connect(self._on_view_report)

        self.comparison_view.back_requested.connect(lambda: self.stack.setCurrentWidget(self.run_page))
        self.report_view.back_requested.connect(lambda: self.stack.setCurrentWidget(self.run_page))

        # Wire WorkerLauncher signals
        self.launcher.stage_started.connect(self.run_page.on_stage_started)
        self.launcher.stage_progress.connect(self.run_page.on_stage_progress)
        self.launcher.stage_finished.connect(self.run_page.on_stage_finished)
        self.launcher.host_status_received.connect(self.run_page.on_host_status)
        self.launcher.candidate_result.connect(self.run_page.on_candidate_result)
        self.launcher.artifact_sealed.connect(self.run_page.on_artifact_sealed)
        self.launcher.exam_finished.connect(self._on_exam_finished)
        self.launcher.job_finished.connect(self._on_job_finished)
        self.launcher.error_received.connect(self._on_worker_error)

    def _open_wizard(self) -> None:
        dlg = SetupWizardDialog(self)
        dlg.exec()

    def _on_inspection_ready(self, outcome: object) -> None:
        if isinstance(outcome, ModelInspectionOutcome):
            self._active_outcome = outcome
            self._pre_exam = None
            self._active_user_topics = ()

    def _ensure_worker_running(self, source_dir: Path, export_dir: Path) -> None:
        if self.launcher.is_running:
            if self.launcher.paths_match(source_dir, export_dir):
                return
            # F-07: Restart Docker worker cleanly whenever /source or /export bind mount path changed
            self.launcher.shutdown(timeout_s=5.0)
        ram_limit = (
            self._active_outcome.host_report.recommended_wsl_memory_bytes
            if self._active_outcome is not None
            else 24 * 1024**3
        )
        if self._cmd_builder is not None:
            cmd = self._cmd_builder(source_dir, export_dir, ram_limit)
        else:
            cmd = build_docker_serve_cmd(
                source_dir=source_dir,
                export_dir=export_dir,
                ram_limit_bytes=ram_limit,
                host_status_interval_s=self._host_status_interval_s,
            )
        export_dir.mkdir(parents=True, exist_ok=True)
        self.launcher.start(
            cmd,
            export_dir=export_dir,
            source_dir=source_dir,
            scratch_dir=source_dir,
            host_status_interval_s=self._host_status_interval_s,
        )
        self.launcher.send_hello("0.1.0")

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
        source_dir = self._active_outcome.model_dir
        export_dir = Path(self.model_page.export_path_edit.text().strip() or str(Path.home()))
        self._ensure_worker_running(source_dir, export_dir)

        req_id = f"exam-{uuid.uuid4().hex[:10]}"
        self._pending_exam_req_id = req_id
        topo = self._active_outcome.topology

        if self._pending_exam_kind == "pre":
            target_dict = {
                "kind": "source",
                "model_fingerprint": topo.behavior_fingerprint,
                "total_bytes": topo.checkpoint_bytes,
            }
            worker_model_src = self._container_source_path
        else:
            art = self._pending_post_artifact or {}
            art_dir = str(art.get("artifact_dir", ""))
            # Translate Windows host export path to container /export path if needed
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
            worker_model_src = self._container_source_path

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
    ) -> StoredJobRecord | None:
        if self._active_outcome is None:
            return None
        source_dir = self._active_outcome.model_dir
        export_dir = Path(self.model_page.export_path_edit.text().strip() or str(Path.home()))
        self._ensure_worker_running(source_dir, export_dir)

        topo = self._active_outcome.topology
        job_id = f"job-{uuid.uuid4().hex[:8]}"
        codecs = list(self.model_page.selected_codecs())
        suite = self.model_page.suite_combo.currentText()
        if suite == "core-v2" and "math_logic" in self._active_user_topics:
            suite = "extended-v2"

        rec = StoredJobRecord(
            job_id=job_id,
            model_source=str(source_dir),
            model_fingerprint=topo.behavior_fingerprint,
            source_bytes=topo.checkpoint_bytes,
            codecs=codecs,
            suite=suite,
            pre_exam_id=self._pre_exam.exam_id if self._pre_exam is not None else None,
            status="RUNNING",
            export_dir=str(export_dir),
        )
        self._current_job = rec
        self.job_store.save_job(rec)

        self.run_page.reset_for_job(job_id, has_pre_exam=(self._pre_exam is not None))
        self.stack.setCurrentWidget(self.run_page)

        set_windows_sleep_inhibited(True)
        self.launcher.send_start_job(
            StartJobRequest(
                job_id=job_id,
                model_source=self._container_source_path,
                codecs=codecs,
                suite=self.model_page.suite_combo.currentText(),
                threshold_avg=float(self.model_page.threshold_spin.value()),
                floor_task=0.90,
                user_topics=list(self._active_user_topics),
                pre_exam_id=rec.pre_exam_id,
                out_dir=self._container_export_root,
                limit_per_task=limit_per_task,
                extra=dict(extra or {}),
            )
        )
        return rec

    def _on_cancel_active_job(self) -> None:
        if self._current_job is not None:
            self.launcher.send_cancel_job(self._current_job.job_id)

    def _on_job_finished(self, ev: object) -> None:
        if not isinstance(ev, JobFinishedEvent):
            return
        set_windows_sleep_inhibited(False)
        if self._current_job is not None:
            self._current_job.status = ev.status
            self._current_job.sealed_artifacts = [dict(a) for a in ev.sealed_artifacts]
            self.job_store.save_job(self._current_job)
            pre_exam_id = self._current_job.pre_exam_id
            if self._pre_exam is None and pre_exam_id:
                self._pre_exam = self.job_store.load_exam(pre_exam_id)
        self.run_page.on_job_finished(ev, has_pre_exam=(self._pre_exam is not None))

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
        self.topic_widget.set_show_no_baseline_warning(True)
        self.stack.setCurrentWidget(self.topic_widget)

    def _on_exam_finished(self, ev: object) -> None:
        if not isinstance(ev, ExamFinishedEvent):
            return
        set_windows_sleep_inhibited(False)
        card = self.job_store.exam_from_dict(ev.report_card)
        self.job_store.save_exam(card)

        if isinstance(card.target, SourceExamTarget) or self._pending_exam_kind == "pre":
            self._pre_exam = card
            self.pre_scorecard.set_report_card(card)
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
            self.job_store.save_comparison(self._current_job.job_id, cmp_view)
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
        super().closeEvent(event)
