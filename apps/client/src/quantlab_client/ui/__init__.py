"""PySide6 desktop UI components for QuantLab v2.5."""

from quantlab_client.ui.api_key_section import ApiKeyPanel
from quantlab_client.ui.environment_section import EnvironmentPanel
from quantlab_client.ui.exam_comparison_view import ExamComparisonViewWidget
from quantlab_client.ui.exam_widgets import ExamScoreCardWidget, TopicSelectionWidget
from quantlab_client.ui.main_window import MainWindow
from quantlab_client.ui.modals import (
    AutoUpdaterDialog,
    CancelConfirmDialog,
    CertVerifierDialog,
    PostExamOfferDialog,
    PreExamOfferDialog,
    RamPressureDialog,
)
from quantlab_client.ui.model_page import ModelPage
from quantlab_client.ui.report_view import ReportViewWidget
from quantlab_client.ui.run_page import RunPage
from quantlab_client.ui.settings_page import SettingsPage
from quantlab_client.ui.statistics_page import StatisticsPage
from quantlab_client.ui.theme import DARK_QSS, LIGHT_QSS, get_theme_qss
from quantlab_client.ui.verdict_panel import VerdictPanel
from quantlab_client.ui.wizard_dialog import SetupWizardDialog

__all__ = [
    "ApiKeyPanel",
    "AutoUpdaterDialog",
    "CancelConfirmDialog",
    "CertVerifierDialog",
    "DARK_QSS",
    "EnvironmentPanel",
    "ExamComparisonViewWidget",
    "ExamScoreCardWidget",
    "LIGHT_QSS",
    "MainWindow",
    "ModelPage",
    "PostExamOfferDialog",
    "PreExamOfferDialog",
    "RamPressureDialog",
    "ReportViewWidget",
    "RunPage",
    "SettingsPage",
    "SetupWizardDialog",
    "StatisticsPage",
    "TopicSelectionWidget",
    "VerdictPanel",
    "get_theme_qss",
]
