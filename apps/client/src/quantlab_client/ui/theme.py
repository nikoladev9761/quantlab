"""Neutral dark-gray theme QSS for QuantLab Desktop Client."""

from __future__ import annotations

DARK_QSS = """
QMainWindow, QDialog, QWidget {
    background-color: #1b1c1f;
    color: #eceef2;
    font-family: "Segoe UI", "Inter", Arial, sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #222428;
    border: 1px solid #34373e;
    border-radius: 6px;
    margin-top: 10px;
    padding: 12px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: #a1a6b0;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit {
    background-color: #141518;
    border: 1px solid #34373e;
    border-radius: 4px;
    padding: 6px 8px;
    color: #eceef2;
}
QPushButton {
    background-color: #2a2c31;
    border: 1px solid #3d4048;
    border-radius: 5px;
    padding: 7px 14px;
    color: #eceef2;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #33363d;
}
QPushButton:disabled {
    color: #737885;
    background-color: #191a1e;
}
QPushButton#primaryBtn {
    background-color: #6366f1;
    border-color: #7578f6;
    color: #ffffff;
}
QPushButton#primaryBtn:hover {
    background-color: #7578f6;
}
QPushButton#dangerBtn {
    background-color: #7f1d1d;
    border-color: #f87171;
    color: #fee2e2;
}
QTableWidget {
    background-color: #191a1e;
    alternate-background-color: #1f2126;
    border: 1px solid #34373e;
    gridline-color: #2a2c31;
}
QHeaderView::section {
    background-color: #1c1e22;
    color: #a1a6b0;
    padding: 6px;
    border: none;
    border-bottom: 1px solid #34373e;
    font-weight: 600;
}
QProgressBar {
    background-color: #131417;
    border: 1px solid #34373e;
    border-radius: 4px;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #6366f1;
    border-radius: 3px;
}
QLabel#warningBanner {
    background-color: rgba(251, 191, 36, 0.14);
    border: 1px solid rgba(251, 191, 36, 0.45);
    border-radius: 5px;
    padding: 8px 10px;
    color: #fef3c7;
    font-weight: 600;
}
QLabel#infoBanner {
    background-color: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.45);
    border-radius: 5px;
    padding: 8px 10px;
    color: #e0f2fe;
}
"""
