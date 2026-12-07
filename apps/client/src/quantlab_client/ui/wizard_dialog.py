"""First-Run Setup Wizard dialog styled with QuantLab v2.5 mockup components (§6.3, §8)."""

from __future__ import annotations

from PySide6.QtWidgets import QVBoxLayout, QWidget

from quantlab_client.ui.components import make_button
from quantlab_client.ui.environment_section import EnvironmentPanel
from quantlab_client.ui.modals import StyledModalDialog


class SetupWizardDialog(StyledModalDialog):
    """Modal wrapper around EnvironmentPanel for quick hardware/WSL2/Docker readiness checks."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            "QuantLab Environment Setup & Readiness Check",
            badge_text="Hardware & WSL",
            badge_tone="blue",
            min_width=760,
            parent=parent,
        )
        self.resize(820, 620)
        self.env_panel = EnvironmentPanel(is_settings=True, parent=self)
        # Hide embedded ScreenActions since dialog has its own modal footer
        self.env_panel.back_btn.setVisible(False)
        self.env_panel.next_btn.setVisible(False)
        self.body_layout.addWidget(self.env_panel)

        self.close_btn = make_button("Done", variant="primary")
        self.close_btn.clicked.connect(self.accept)
        self.foot_layout.addWidget(self.close_btn)

        self.env_panel.run_probe_async()
