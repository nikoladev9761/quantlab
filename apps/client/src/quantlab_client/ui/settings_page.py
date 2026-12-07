"""Screen 13: Settings (API Key, Environment & About QuantLab) matching quantlab_ui_mockup.html."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from quantlab_client import get_app_version
from quantlab_client.ui.api_key_section import ApiKeyPanel
from quantlab_client.ui.components import (
    Banner,
    Card,
    KVList,
    PageHeader,
    ScreenActions,
    make_badge,
    make_button,
    repolish,
)
from quantlab_client.ui.environment_section import EnvironmentPanel

APP_VERSION = get_app_version()


class _AboutPanel(QWidget):
    """Settings -> About QuantLab sub-view matching mockup Screen 13 (About)."""

    back_to_env_clicked = Signal()
    back_to_model_clicked = Signal()
    check_updates_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        ver_badge = make_badge(f"v{APP_VERSION}", "blue")
        self.header = PageHeader(
            "Settings — About QuantLab",
            "Release notes, software updates, and developer contact details.",
            right_widget=ver_badge,
        )
        root.addWidget(self.header)

        # Update check subcard
        self.update_subcard = Card(subcard=True, compact=True)
        u_row = QHBoxLayout()
        u_row.setContentsMargins(0, 0, 0, 0)
        self.update_note = QLabel(
            f"You are running <b>QuantLab v{APP_VERSION}</b>. Click to check if a newer signed release is available."
        )
        self.update_note.setObjectName("smallMuted")
        self.update_note.setTextFormat(Qt.TextFormat.RichText)
        self.check_update_btn = make_button("Check for Updates", variant="primary", small=True)
        self.check_update_btn.clicked.connect(self.check_updates_clicked.emit)
        u_row.addWidget(self.update_note, 1)
        u_row.addWidget(self.check_update_btn)
        self.update_subcard.body_layout.addLayout(u_row)
        root.addWidget(self.update_subcard)

        # What's New card
        notes_card = Card(
            f"What's New in v{APP_VERSION} (Current Version)",
            right_widget=make_badge("2026-12-07", "muted"),
        )
        bullets = QLabel(
            "• <b>Pre-Run Simulation:</b> 15-second live GPU geometry probe for tight execution time estimates.<br>"
            "• <b>Unified Model Exam:</b> Compare 1.0–10.0 topic scores and model size before vs. after optimization.<br>"
            "• <b>Cloud Server &amp; Signed Certificates:</b> Hybrid optimization recipes and Ed25519 cryptographic verification.<br>"
            "• <b>Adaptive WSL Memory Policy:</b> Automatic safe RAM allocation and low-wear sequential SSD writes."
        )
        bullets.setObjectName("smallMuted")
        bullets.setWordWrap(True)
        bullets.setTextFormat(Qt.TextFormat.RichText)
        notes_card.body_layout.addWidget(bullets)
        root.addWidget(notes_card)

        # Developer & Contact card (matches mockup Screen 13 About)
        dev_card = Card("Developer & Contact")
        dev_name = QLabel("QuantLab Team")
        dev_name.setObjectName("strongText")
        email_lbl = QLabel('<a href="mailto:contact@quantlab.example" style="color:#38bdf8;text-decoration:none;">contact@quantlab.example</a>')
        email_lbl.setOpenExternalLinks(True)
        linkedin_lbl = QLabel('<a href="https://www.linkedin.com/in/quantlab-developer" style="color:#38bdf8;text-decoration:underline;">linkedin.com/in/quantlab-developer</a>')
        linkedin_lbl.setOpenExternalLinks(True)
        dev_kv = KVList(
            [
                ("Developer", dev_name),
                ("Contact Email", email_lbl),
                ("LinkedIn", linkedin_lbl),
            ],
            key_width=155,
        )
        dev_card.body_layout.addWidget(dev_kv)
        root.addWidget(dev_card)

        root.addSpacing(4)

        self.back_env_btn = make_button("← Environment")
        self.back_env_btn.clicked.connect(self.back_to_env_clicked.emit)
        self.back_model_btn = make_button("Back to Select Model →", variant="primary")
        self.back_model_btn.clicked.connect(self.back_to_model_clicked.emit)
        root.addWidget(ScreenActions(self.back_env_btn, [self.back_model_btn]))
        root.addStretch()


class SettingsPage(QWidget):
    """Screen 13: Settings container with pill sub-navigation (API Key | Environment | About)."""

    view_statistics_requested = Signal()
    back_to_model_requested = Signal()
    check_updates_requested = Signal()
    key_state_changed = Signal(str, str)
    export_dir_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        # Top sub-navigation pill bar
        sub_row = QHBoxLayout()
        sub_row.setContentsMargins(0, 0, 0, 4)
        sub_row.setSpacing(8)
        self.tab_key_btn = make_button("API Key", variant="primary", small=True)
        self.tab_env_btn = make_button("Environment", small=True)
        self.tab_about_btn = make_button("About", small=True)
        self.tab_key_btn.clicked.connect(lambda: self.select_tab("api_key"))
        self.tab_env_btn.clicked.connect(lambda: self.select_tab("environment"))
        self.tab_about_btn.clicked.connect(lambda: self.select_tab("about"))
        sub_row.addWidget(self.tab_key_btn)
        sub_row.addWidget(self.tab_env_btn)
        sub_row.addWidget(self.tab_about_btn)
        sub_row.addStretch()
        root.addLayout(sub_row)

        self.sub_stack = QStackedWidget()
        self.api_key_panel = ApiKeyPanel(is_settings=True)
        self.env_panel = EnvironmentPanel(is_settings=True)
        self.about_panel = _AboutPanel()

        self.sub_stack.addWidget(self.api_key_panel)
        self.sub_stack.addWidget(self.env_panel)
        self.sub_stack.addWidget(self.about_panel)
        root.addWidget(self.sub_stack, 1)

        # Signals
        self.api_key_panel.key_state_changed.connect(self.key_state_changed.emit)
        self.api_key_panel.primary_action_clicked.connect(self.view_statistics_requested.emit)
        self.env_panel.back_clicked.connect(lambda: self.select_tab("api_key"))
        self.env_panel.next_clicked.connect(self.back_to_model_requested.emit)
        self.env_panel.export_dir_changed.connect(self.export_dir_changed.emit)
        self.about_panel.back_to_env_clicked.connect(lambda: self.select_tab("environment"))
        self.about_panel.back_to_model_clicked.connect(self.back_to_model_requested.emit)
        self.about_panel.check_updates_clicked.connect(self.check_updates_requested.emit)

        self._env_probed = False
        self.select_tab("api_key")

    def select_tab(self, tab: str) -> None:
        mapping = {
            "api_key": (self.api_key_panel, self.tab_key_btn),
            "environment": (self.env_panel, self.tab_env_btn),
            "about": (self.about_panel, self.tab_about_btn),
        }
        target_widget, active_btn = mapping.get(tab, (self.api_key_panel, self.tab_key_btn))
        self.sub_stack.setCurrentWidget(target_widget)
        for btn in (self.tab_key_btn, self.tab_env_btn, self.tab_about_btn):
            btn.setObjectName("primaryBtn" if btn is active_btn else "")
            repolish(btn)
        if tab == "environment" and not self._env_probed:
            self._env_probed = True
            self.env_panel.run_probe_async()
