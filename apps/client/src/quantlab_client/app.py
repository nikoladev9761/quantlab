"""QuantLab Desktop Client GUI entrypoint."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from quantlab_client.ui.main_window import MainWindow
from quantlab_client.ui.theme import DARK_QSS


def main(argv: list[str] | None = None) -> int:
    app = QApplication(argv if argv is not None else sys.argv)
    app.setStyleSheet(DARK_QSS)
    win = MainWindow()
    win.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
