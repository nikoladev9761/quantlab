"""Reusable API Key configuration panel used by Setup Wizard & Settings (§7.2, §8)."""

from __future__ import annotations

import os
import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from quantlab_client.services.key_client import (
    delete_api_key,
    load_api_key,
    save_api_key,
    verify_key_soft,
)
from quantlab_client.ui.components import (
    Banner,
    Card,
    PageHeader,
    ScreenActions,
    make_button,
)

DEFAULT_API_BASE_URL = os.environ.get("QUANTLAB_API_URL", "https://api.quantlab.example")


class ApiKeyPanel(QWidget):
    """Screen 1 (First Install) & Settings -> API Key sub-view."""

    key_state_changed = Signal(str, str)  # state: "active" | "offline" | "revoked", detail
    primary_action_clicked = Signal()

    def __init__(
        self,
        *,
        is_settings: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("pageRoot")
        self._is_settings = is_settings
        self._state = "offline"

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        self.header = PageHeader(
            "Settings — API Key" if is_settings else "Welcome to QuantLab",
            "Enter your API key to optimize larger models more efficiently and receive signed updates, or continue locally.",
        )
        root.addWidget(self.header)

        self.banner = Banner(
            "Running in Local-Only Mode (No Key)",
            "Optimization and Topic Exams run locally on your hardware. Enter an API key anytime to unlock Cloud features and updates.",
            tone="blue",
        )
        root.addWidget(self.banner)

        key_card = Card("QuantLab API Key (Stored in OS Keyring)")
        input_row = QHBoxLayout()
        input_row.setSpacing(8)

        # Styled input container with right-aligned keyring://quantlab/api_key hint inside (matches mockup)
        input_box = QFrame()
        input_box.setObjectName("inputBox")
        ib_row = QHBoxLayout(input_box)
        ib_row.setContentsMargins(10, 2, 10, 2)
        ib_row.setSpacing(8)

        self.key_edit = QLineEdit()
        self.key_edit.setObjectName("inlineInput")
        self.key_edit.setPlaceholderText("(No API key entered — Local-Only Mode)")
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)

        self.keyring_hint = QLabel("keyring://quantlab/api_key")
        self.keyring_hint.setObjectName("dimText")

        ib_row.addWidget(self.key_edit, 1)
        ib_row.addWidget(self.keyring_hint)

        self.verify_btn = make_button("Verify Key", variant="primary")
        self.verify_btn.clicked.connect(self._on_verify_clicked)

        self.local_btn = make_button("Use Local-Only", variant="ghost")
        self.local_btn.clicked.connect(self._on_use_local)

        input_row.addWidget(input_box, 1)
        input_row.addWidget(self.verify_btn)
        input_row.addWidget(self.local_btn)
        key_card.body_layout.addLayout(input_row)

        self.solver_note = QLabel(
            "You can run optimization and Topic Exams locally on your GPU without an API key."
        )
        self.solver_note.setObjectName("smallMuted")
        self.solver_note.setWordWrap(True)
        key_card.body_layout.addWidget(self.solver_note)

        root.addWidget(key_card)
        root.addSpacing(4)

        left_hint = QLabel("View monthly quotas in the Statistics tab." if is_settings else "First-run setup")
        left_hint.setObjectName("smallMuted")
        cta_label = "View Usage Statistics →" if is_settings else "Next: Environment Check →"
        self.next_btn = make_button(cta_label, variant="primary")
        self.next_btn.clicked.connect(self.primary_action_clicked.emit)
        root.addWidget(ScreenActions(left_hint, [self.next_btn]))
        root.addStretch()

        self._verify_finished_signal_connect()
        self.refresh_from_keyring()

    _verify_done = Signal(bool, int, str)

    def _verify_finished_signal_connect(self) -> None:
        self._verify_done.connect(self._on_verify_done)

    def refresh_from_keyring(self) -> None:
        existing = load_api_key()
        if existing:
            self.key_edit.setText(existing)
            self._apply_state("active", "Stored in OS Keyring")
        else:
            self.key_edit.clear()
            self._apply_state("offline", "")

    def _apply_state(self, state: str, detail: str = "") -> None:
        self._state = state
        if state == "active":
            self.banner.set_banner(
                "API Key Active — Full Cloud capabilities unlocked",
                "Optimize larger models efficiently in the cloud and receive verified software updates.",
                tone="green",
                badge_text="Active",
            )
            self.solver_note.setText(
                "Your key unlocks full cloud optimization, cloud exams, and signed application updates."
            )
        elif state == "revoked":
            self.banner.set_banner(
                "API Key Rejected — Revoked or Expired",
                detail or "Cloud features and software updates are blocked for this key. Local optimization remains available.",
                tone="red",
                badge_text="HTTP 401",
            )
            self.solver_note.setText(
                "Cloud optimization and software updates are unavailable with this key. You can still optimize models locally."
            )
        elif state == "update_required":
            self.banner.set_banner(
                "Client Update Required (HTTP 426)",
                detail or "Your QuantLab Desktop version is below the server minimum. Download the latest update to restore Cloud features.",
                tone="amber",
                badge_text="HTTP 426",
            )
            self.solver_note.setText(
                "Cloud optimization is paused until you update QuantLab Desktop. Your saved key can still download signed updates, and local optimization remains available."
            )
        else:
            self.banner.set_banner(
                "Running in Local-Only Mode (No Key)",
                detail or "Optimization and Topic Exams run locally on your hardware. Enter an API key anytime to unlock Cloud features and updates.",
                tone="blue",
                badge_text="Local-Only",
            )
            self.solver_note.setText(
                "You can run optimization and Topic Exams locally on your GPU without an API key."
            )
        self.key_state_changed.emit(state, detail)

    def _on_verify_clicked(self) -> None:
        raw = self.key_edit.text().strip()
        if not raw:
            self._on_use_local()
            return
        self.verify_btn.setEnabled(False)
        self.verify_btn.setText("Verifying…")

        def _bg() -> None:
            res = verify_key_soft(DEFAULT_API_BASE_URL, raw, timeout_s=4.0)
            self._verify_done.emit(res.valid, res.status_code, res.detail)

        threading.Thread(target=_bg, daemon=True, name="ql-key-verify").start()

    def _on_verify_done(self, valid: bool, status_code: int, detail: str) -> None:
        self.verify_btn.setEnabled(True)
        self.verify_btn.setText("Verify Key")
        raw = self.key_edit.text().strip()
        if valid:
            save_api_key(raw)
            self._apply_state("active", detail)
        elif status_code in (401, 403):
            self._apply_state("revoked", f"Server rejected key (HTTP {status_code}). Local optimization remains available.")
        elif status_code == 426:
            save_api_key(raw)
            self._apply_state(
                "update_required",
                "Client version is below server minimum (HTTP 426). Please update QuantLab Desktop.",
            )
        else:
            # Soft verification: server unreachable/offline -> save key locally & notify
            save_api_key(raw)
            self._apply_state("active", "Saved locally (offline soft verify)")

    def _on_use_local(self) -> None:
        delete_api_key()
        self.key_edit.clear()
        self._apply_state("offline", "")

    @property
    def current_state(self) -> str:
        return self._state
