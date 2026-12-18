"""Screen 13: Settings (API Key, Environment & About QuantLab) matching quantlab_ui_mockup.html."""

from __future__ import annotations

import threading

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from quantlab_client import get_app_version
from quantlab_client.services.github_notes import (
    PUBLIC_GITHUB_OWNER,
    PUBLIC_GITHUB_REPO,
    LatestCommitNote,
    fetch_latest_public_commit,
)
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
    set_badge,
)
from quantlab_client.ui.environment_section import EnvironmentPanel

APP_VERSION = get_app_version()


class _AboutPanel(QWidget):
    """Settings -> About QuantLab sub-view matching mockup Screen 13 (About)."""

    back_to_env_clicked = Signal()
    back_to_model_clicked = Signal()
    check_updates_clicked = Signal()
    update_now_clicked = Signal()
    github_version_fetched = Signal(str)

    _commit_loaded = Signal(object, str)  # LatestCommitNote | None, error_str

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")
        self._loading_commit = False
        self._display_version = APP_VERSION

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        self.ver_badge = make_badge(f"v{self._display_version}", "blue")
        self.header = PageHeader(
            "Settings — About QuantLab",
            "Release notes, software updates, and developer contact details.",
            right_widget=self.ver_badge,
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

        # Green banner shown when a verified newer release is available for this active API key
        self.update_now_btn = make_button("Update", variant="success", small=True)
        self.update_now_btn.clicked.connect(self.update_now_clicked.emit)
        self.update_avail_banner = Banner(
            "New Version Available",
            "Click Update to download the verified release, install it, and re-open QuantLab.",
            tone="green",
            action_widget=self.update_now_btn,
            parent=self,
        )
        root.addWidget(self.update_avail_banner)
        self.update_avail_banner.hide()

        # What's New card — dynamically fetches latest commit caption & description from public quantlab repo
        notes_right = QWidget()
        nr_row = QHBoxLayout(notes_right)
        nr_row.setContentsMargins(0, 0, 0, 0)
        nr_row.setSpacing(6)
        self.commit_meta_badge = make_badge(f"{PUBLIC_GITHUB_OWNER}/{PUBLIC_GITHUB_REPO}", "muted")
        self.refresh_notes_btn = make_button("Refresh", small=True)
        self.refresh_notes_btn.clicked.connect(self.fetch_latest_commit_async)
        nr_row.addWidget(self.commit_meta_badge)
        nr_row.addWidget(self.refresh_notes_btn)

        self.notes_card = Card(
            f"What's New in v{APP_VERSION}",
            right_widget=notes_right,
        )
        self.commit_caption_lbl = QLabel("Loading latest notes from GitHub…")
        self.commit_caption_lbl.setObjectName("strongText")
        self.commit_caption_lbl.setWordWrap(True)
        self.commit_caption_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.commit_desc_lbl = QLabel("")
        self.commit_desc_lbl.setObjectName("smallMuted")
        self.commit_desc_lbl.setWordWrap(True)
        self.commit_desc_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.notes_card.body_layout.addWidget(self.commit_caption_lbl)
        self.notes_card.body_layout.addWidget(self.commit_desc_lbl)
        self.commit_desc_lbl.hide()
        root.addWidget(self.notes_card)

        # Developer & Contact card (matches mockup Screen 13 About)
        dev_card = Card("Developer & Contact")
        dev_name = QLabel("QuantLab Team")
        dev_name.setObjectName("strongText")
        email_lbl = QLabel(
            '<a href="mailto:contact@quantlab.example" style="color:#38bdf8;text-decoration:none;">'
            "contact@quantlab.example</a>"
        )
        email_lbl.setOpenExternalLinks(True)
        linkedin_lbl = QLabel(
            '<a href="https://www.linkedin.com/in/quantlab-developer" style="color:#38bdf8;text-decoration:underline;">'
            "linkedin.com/in/quantlab-developer</a>"
        )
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

        self._commit_loaded.connect(self._on_commit_loaded)

    def set_update_available(self, new_version: str | None) -> None:
        if new_version:
            clean = new_version.strip().lstrip("v")
            self.update_avail_banner.set_banner(
                f"New Version Available — v{clean}",
                "Click Update to download the signed release, install it, and re-open QuantLab automatically.",
                tone="green",
            )
            self.update_now_btn.setText(f"Update to v{clean}")
            self.update_subcard.hide()
            self.update_avail_banner.show()
        else:
            self.update_avail_banner.hide()
            self.update_subcard.show()

    def fetch_latest_commit_async(self) -> None:
        if self._loading_commit:
            return
        self._loading_commit = True
        self.refresh_notes_btn.setEnabled(False)
        self.refresh_notes_btn.setText("Loading…")

        def _bg() -> None:
            try:
                note = fetch_latest_public_commit(timeout_s=5.0)
                self._commit_loaded.emit(note, "")
            except Exception as exc:  # noqa: BLE001
                self._commit_loaded.emit(None, str(exc))

        threading.Thread(target=_bg, daemon=True, name="ql-github-notes").start()

    def _on_commit_loaded(self, note: object, err: str) -> None:
        self._loading_commit = False
        self.refresh_notes_btn.setEnabled(True)
        self.refresh_notes_btn.setText("Refresh")

        if isinstance(note, LatestCommitNote):
            # Never overwrite local APP_VERSION with remote GitHub tag (Section 2.6);
            # keep local build version in ver_badge and update_note, show remote tag only in What's New.
            remote_ver = (note.latest_version or f"v{APP_VERSION}").lstrip("v")
            if self.notes_card.title_lbl is not None:
                self.notes_card.title_lbl.setText(f"What's New in v{remote_ver}")
            meta_parts = [p for p in (note.date, note.sha_short) if p]
            set_badge(
                self.commit_meta_badge,
                " · ".join(meta_parts) if meta_parts else PUBLIC_GITHUB_REPO,
                "blue",
            )
            self.commit_caption_lbl.setText(note.caption or "(Untitled commit)")
            if note.description:
                self.commit_desc_lbl.setText(note.description)
                self.commit_desc_lbl.show()
            else:
                self.commit_desc_lbl.setText("No additional commit description.")
                self.commit_desc_lbl.show()
            self.github_version_fetched.emit(remote_ver)
        else:
            set_badge(self.commit_meta_badge, "Offline", "muted")
            self.commit_caption_lbl.setText(f"QuantLab v{APP_VERSION} ({PUBLIC_GITHUB_OWNER}/{PUBLIC_GITHUB_REPO})")
            self.commit_desc_lbl.setText(
                f"Could not fetch latest commit from GitHub right now ({err[:120]}). Click Refresh when online."
            )
            self.commit_desc_lbl.show()


class SettingsPage(QWidget):
    """Screen 13: Settings container with pill sub-navigation (API Key | Environment | About)."""

    view_statistics_requested = Signal()
    back_to_model_requested = Signal()
    check_updates_requested = Signal()
    update_now_requested = Signal()
    key_state_changed = Signal(str, str)
    export_dir_changed = Signal(str)
    cache_dir_changed = Signal(str)
    open_wizard_requested = Signal()
    github_version_fetched = Signal(str)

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
        self.open_wizard_btn = make_button("Setup Wizard…", small=True)
        self.open_wizard_btn.clicked.connect(self.open_wizard_requested.emit)
        sub_row.addWidget(self.open_wizard_btn)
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
        self.env_panel.cache_dir_changed.connect(self.cache_dir_changed.emit)
        self.about_panel.back_to_env_clicked.connect(lambda: self.select_tab("environment"))
        self.about_panel.back_to_model_clicked.connect(self.back_to_model_requested.emit)
        self.about_panel.check_updates_clicked.connect(self.check_updates_requested.emit)
        self.about_panel.update_now_clicked.connect(self.update_now_requested.emit)
        self.about_panel.github_version_fetched.connect(self.github_version_fetched.emit)

        self._env_probed = False
        self._about_loaded = False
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
        elif tab == "about" and not self._about_loaded:
            self._about_loaded = True
            self.about_panel.fetch_latest_commit_async()
