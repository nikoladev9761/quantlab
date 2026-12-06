"""PySide6 desktop UI components for QuantLab v2.5."""

from quantlab_client.ui.exam_comparison_view import ExamComparisonViewWidget
from quantlab_client.ui.exam_widgets import ExamScoreCardWidget, TopicSelectionWidget
from quantlab_client.ui.main_window import MainWindow
from quantlab_client.ui.model_page import ModelPage
from quantlab_client.ui.report_view import ReportViewWidget
from quantlab_client.ui.run_page import RunPage
from quantlab_client.ui.theme import DARK_QSS
from quantlab_client.ui.verdict_panel import VerdictPanel
from quantlab_client.ui.wizard_dialog import SetupWizardDialog

__all__ = [
    "DARK_QSS",
    "ExamComparisonViewWidget",
    "ExamScoreCardWidget",
    "MainWindow",
    "ModelPage",
    "ReportViewWidget",
    "RunPage",
    "SetupWizardDialog",
    "TopicSelectionWidget",
    "VerdictPanel",
]
