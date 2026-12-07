"""Neutral Dark-Gray and Soft Light-Gray QSS themes matching QuantLab v2.5 UI Mockup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QProxyStyle, QStyle

ThemeMode = Literal["dark", "light"]

_ACTIVE_STYLE_MODE: ThemeMode = "dark"


def set_active_theme_mode(mode: ThemeMode) -> None:
    """Update active theme mode read by QuantLabStyle custom primitive painter."""
    global _ACTIVE_STYLE_MODE
    _ACTIVE_STYLE_MODE = mode


class QuantLabStyle(QProxyStyle):
    """Fusion-based proxy style painting crisp anti-aliased checkmarks and radio dots."""

    def __init__(self, mode: ThemeMode = "dark") -> None:
        super().__init__("Fusion")
        set_active_theme_mode(mode)

    def drawPrimitive(self, element, option, painter: QPainter, widget=None) -> None:  # type: ignore[override]
        tokens = get_theme_tokens(_ACTIVE_STYLE_MODE)
        if element == QStyle.PrimitiveElement.PE_IndicatorCheckBox:
            rect = QRectF(option.rect).adjusted(0.5, 0.5, -0.5, -0.5)
            checked = bool(option.state & QStyle.StateFlag.State_On)
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            if checked:
                painter.setBrush(QColor(tokens.accent))
                painter.setPen(QPen(QColor(tokens.accent), 1.0))
            else:
                painter.setBrush(QColor(tokens.app_input))
                painter.setPen(QPen(QColor(tokens.app_border), 1.2))
            painter.drawRoundedRect(rect, 4.0, 4.0)
            if checked:
                pen = QPen(QColor("#ffffff"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                path = QPainterPath()
                path.moveTo(rect.left() + rect.width() * 0.23, rect.top() + rect.height() * 0.53)
                path.lineTo(rect.left() + rect.width() * 0.43, rect.top() + rect.height() * 0.72)
                path.lineTo(rect.left() + rect.width() * 0.77, rect.top() + rect.height() * 0.30)
                painter.drawPath(path)
            painter.restore()
            return

        if element == QStyle.PrimitiveElement.PE_IndicatorRadioButton:
            rect = QRectF(option.rect).adjusted(1.0, 1.0, -1.0, -1.0)
            checked = bool(option.state & QStyle.StateFlag.State_On)
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setBrush(QColor(tokens.app_input))
            painter.setPen(QPen(QColor(tokens.accent if checked else tokens.app_border), 1.8))
            painter.drawEllipse(rect)
            if checked:
                inner = rect.adjusted(3.5, 3.5, -3.5, -3.5)
                painter.setBrush(QColor(tokens.accent))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(inner)
            painter.restore()
            return

        super().drawPrimitive(element, option, painter, widget)


@dataclass(frozen=True)
class ThemeTokens:
    mode: ThemeMode
    app_bg: str
    app_titlebar: str
    app_nav: str
    app_surface: str
    app_surface_2: str
    app_surface_3: str
    app_subcard: str
    app_input: str
    app_code: str
    app_bar_bg: str
    app_table_head: str
    app_border: str
    app_window_bd: str
    app_modal_bg: str
    app_modal_head: str
    app_modal_bd: str
    hover_subtle: str
    table_row_bd: str
    text: str
    text_strong: str
    text_muted: str
    text_dim: str
    code_text: str
    code_error_text: str
    col_orig: str
    col_opt: str
    green: str
    green_bg: str
    green_bd: str
    banner_green_text: str
    amber: str
    amber_bg: str
    amber_bd: str
    banner_amber_text: str
    red: str
    red_bg: str
    red_bd: str
    banner_red_text: str
    blue: str
    blue_bg: str
    blue_bd: str
    banner_blue_text: str
    purple: str
    purple_bg: str
    purple_bd: str
    banner_purple_text: str
    accent: str
    accent_hover: str
    accent_soft: str
    accent_soft_bd: str


DARK_TOKENS = ThemeTokens(
    mode="dark",
    app_bg="#1b1c1f",
    app_titlebar="#141518",
    app_nav="#16171a",
    app_surface="#222428",
    app_surface_2="#2a2c31",
    app_surface_3="#33363d",
    app_subcard="#191a1e",
    app_input="#141518",
    app_code="#141518",
    app_bar_bg="#131417",
    app_table_head="#1c1e22",
    app_border="#34373e",
    app_window_bd="#3d4048",
    app_modal_bg="#202226",
    app_modal_head="#18191d",
    app_modal_bd="#454954",
    hover_subtle="rgba(255, 255, 255, 0.05)",
    table_row_bd="rgba(255, 255, 255, 0.07)",
    text="#eceef2",
    text_strong="#ffffff",
    text_muted="#a1a6b0",
    text_dim="#737885",
    code_text="#d6dae2",
    code_error_text="#fca5a5",
    col_orig="#d0d4dc",
    col_opt="#38bdf8",
    green="#34d399",
    green_bg="rgba(52, 211, 153, 0.12)",
    green_bd="rgba(52, 211, 153, 0.34)",
    banner_green_text="#d1fae5",
    amber="#fbbf24",
    amber_bg="rgba(251, 191, 36, 0.12)",
    amber_bd="rgba(251, 191, 36, 0.36)",
    banner_amber_text="#fef3c7",
    red="#f87171",
    red_bg="rgba(248, 113, 113, 0.12)",
    red_bd="rgba(248, 113, 113, 0.36)",
    banner_red_text="#fee2e2",
    blue="#38bdf8",
    blue_bg="rgba(56, 189, 248, 0.12)",
    blue_bd="rgba(56, 189, 248, 0.34)",
    banner_blue_text="#e0f2fe",
    purple="#a78bfa",
    purple_bg="rgba(167, 139, 250, 0.13)",
    purple_bd="rgba(167, 139, 250, 0.36)",
    banner_purple_text="#ede9fe",
    accent="#6366f1",
    accent_hover="#7578f6",
    accent_soft="rgba(99, 102, 241, 0.15)",
    accent_soft_bd="rgba(99, 102, 241, 0.40)",
)

LIGHT_TOKENS = ThemeTokens(
    mode="light",
    app_bg="#f8f9fb",
    app_titlebar="#f1f3f6",
    app_nav="#f2f4f7",
    app_surface="#ffffff",
    app_surface_2="#eef1f5",
    app_surface_3="#e3e7ee",
    app_subcard="#f4f6f9",
    app_input="#ffffff",
    app_code="#f3f5f8",
    app_bar_bg="#e6e9ef",
    app_table_head="#f2f4f8",
    app_border="#d6dbe4",
    app_window_bd="#c5ccd8",
    app_modal_bg="#ffffff",
    app_modal_head="#f5f7fa",
    app_modal_bd="#c2c9d6",
    hover_subtle="rgba(15, 23, 42, 0.045)",
    table_row_bd="#e7ebf1",
    text="#1c1e24",
    text_strong="#111318",
    text_muted="#525866",
    text_dim="#737b8c",
    code_text="#272c36",
    code_error_text="#b91c1c",
    col_orig="#374151",
    col_opt="#0284c7",
    green="#15803d",
    green_bg="#eafaf1",
    green_bd="#a7e3be",
    banner_green_text="#14532d",
    amber="#b45309",
    amber_bg="#fef7e6",
    amber_bd="#f5d08a",
    banner_amber_text="#78350f",
    red="#b91c1c",
    red_bg="#fef0f0",
    red_bd="#f5b4b4",
    banner_red_text="#7f1d1d",
    blue="#0369a1",
    blue_bg="#eef7fd",
    blue_bd="#a6d8f5",
    banner_blue_text="#0c4a6e",
    purple="#6d28d9",
    purple_bg="#f3eefe",
    purple_bd="#cbb8fa",
    banner_purple_text="#4c1d95",
    accent="#4f46e5",
    accent_hover="#4338ca",
    accent_soft="rgba(79, 70, 229, 0.10)",
    accent_soft_bd="rgba(79, 70, 229, 0.35)",
)


def build_qss(t: ThemeTokens) -> str:
    """Render complete PySide6 QSS matching QuantLab v2.5 mockup tokens."""
    return f"""
/* Global Base */
QMainWindow, QDialog {{
    background-color: {t.app_bg};
    color: {t.text};
    font-family: "Segoe UI", "Inter", Arial, sans-serif;
    font-size: 13px;
}}
QWidget {{
    color: {t.text};
    font-family: "Segoe UI", "Inter", Arial, sans-serif;
    font-size: 13px;
}}
QWidget#centralRoot, QWidget#contentHost, QWidget#pageRoot {{
    background-color: {t.app_bg};
}}
QScrollArea {{
    background-color: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background-color: transparent;
}}

/* Custom Scrollbars */
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px 0;
}}
QScrollBar::handle:vertical {{
    background: {t.app_border};
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: {t.text_dim};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
    height: 0px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
    margin: 0 2px;
}}
QScrollBar::handle:horizontal {{
    background: {t.app_border};
    border-radius: 4px;
    min-width: 28px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: none;
    width: 0px;
}}

/* Top Titlebar */
QFrame#qtTitlebar {{
    background-color: {t.app_titlebar};
    border-bottom: 1px solid {t.app_border};
}}
QLabel#qtLogo {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #5b5ee8, stop:1 #3b82f6);
    color: #ffffff;
    font-weight: 800;
    font-size: 12px;
    border-radius: 6px;
}}
QLabel#qtTitleText {{
    font-weight: 700;
    font-size: 13px;
    color: {t.text_strong};
}}
QLabel#qtTitleVer {{
    font-family: "Consolas", "Cascadia Mono", "Courier New", monospace;
    font-size: 11px;
    color: {t.text_dim};
}}

/* Bottom Statusbar */
QFrame#qtStatusbar {{
    background-color: {t.app_titlebar};
    border-top: 1px solid {t.app_border};
}}
QLabel#qtStatusText {{
    font-family: "Consolas", "Cascadia Mono", "Courier New", monospace;
    font-size: 11px;
    color: {t.text_dim};
}}

/* Left Sidebar Navigation */
QFrame#qtNav {{
    background-color: {t.app_nav};
    border-right: 1px solid {t.app_border};
}}
QFrame#navStep {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 7px;
}}
QFrame#navStep:hover {{
    background-color: {t.hover_subtle};
}}
QFrame#navStep[active="true"] {{
    background-color: {t.accent_soft};
    border: 1px solid {t.accent_soft_bd};
}}
QLabel#navStepNum {{
    background-color: {t.app_surface_2};
    color: {t.text_muted};
    border-radius: 9px;
    font-size: 10px;
    font-weight: 700;
}}
QLabel#navStepNum[active="true"] {{
    background-color: {t.accent};
    color: #ffffff;
}}
QLabel#navStepNum[done="true"] {{
    background-color: {t.green_bg};
    color: {t.green};
    border: 1px solid {t.green_bd};
}}
QLabel#navStepLabel {{
    color: {t.text_muted};
    font-size: 12px;
    font-weight: 500;
}}
QLabel#navStepLabel[active="true"] {{
    color: {t.text_strong};
    font-weight: 600;
}}

/* Page Header */
QLabel#pageTitle {{
    font-size: 18px;
    font-weight: 700;
    color: {t.text_strong};
}}
QLabel#pageSub {{
    font-size: 12.5px;
    color: {t.text_muted};
}}

/* Cards & Subcards */
QFrame#card {{
    background-color: {t.app_surface};
    border: 1px solid {t.app_border};
    border-radius: 9px;
}}
QFrame#card[borderTone="green"] {{ border-color: {t.green_bd}; }}
QFrame#card[borderTone="amber"] {{ border-color: {t.amber_bd}; }}
QFrame#card[borderTone="red"]   {{ border-color: {t.red_bd}; }}
QFrame#card[borderTone="blue"]  {{ border-color: {t.blue_bd}; }}
QFrame#card[borderTone="purple"]{{ border-color: {t.purple_bd}; }}

QFrame#subcard {{
    background-color: {t.app_subcard};
    border: 1px solid {t.app_border};
    border-radius: 8px;
}}
QFrame#settingItem {{
    background-color: {t.app_subcard};
    border: 1px solid {t.app_border};
    border-radius: 7px;
}}
QLabel#cardTitle {{
    font-size: 12.5px;
    font-weight: 700;
    color: {t.text_strong};
}}
QLabel#settingLabel {{
    font-size: 11px;
    color: {t.text_muted};
}}
QLabel#settingVal {{
    font-size: 12.5px;
    font-weight: 600;
    color: {t.text_strong};
}}
QLabel#settingVal[tone="amber"] {{ color: {t.amber}; }}
QLabel#settingVal[tone="green"] {{ color: {t.green}; }}
QLabel#settingVal[tone="red"]   {{ color: {t.red}; }}

/* Typography helpers */
QLabel#mutedText {{ color: {t.text_muted}; font-size: 12px; }}
QLabel#smallMuted {{ color: {t.text_muted}; font-size: 11.5px; }}
QLabel#dimText {{ color: {t.text_dim}; font-size: 11.5px; }}
QLabel#strongText {{ color: {t.text_strong}; font-weight: 600; }}
QLabel#kvKey {{ color: {t.text_muted}; font-size: 12px; }}
QLabel#kvVal {{
    font-family: "Consolas", "Cascadia Mono", "Courier New", monospace;
    color: {t.text};
    font-size: 12px;
}}
QLabel#kvVal[tone="green"] {{ color: {t.green}; }}
QLabel#kvVal[tone="amber"] {{ color: {t.amber}; }}
QLabel#kvVal[tone="red"]   {{ color: {t.red}; }}
QLabel#kvVal[tone="blue"]  {{ color: {t.blue}; }}
QLabel#kvVal[tone="muted"] {{ color: {t.text_muted}; }}

QLabel#monoValue {{
    font-family: "Consolas", "Cascadia Mono", "Courier New", monospace;
    font-weight: 700;
    color: {t.text_strong};
}}
QLabel#monoValue[tone="green"] {{ color: {t.green}; }}
QLabel#monoValue[tone="blue"]  {{ color: {t.blue}; }}
QLabel#monoValue[tone="amber"] {{ color: {t.amber}; }}
QLabel#monoValue[tone="red"]   {{ color: {t.red}; }}
QLabel#monoValue[tone="muted"] {{ color: {t.text_muted}; }}

QLabel#bigMetric {{
    font-family: "Consolas", "Cascadia Mono", "Courier New", monospace;
    font-size: 22px;
    font-weight: 800;
    color: {t.text_strong};
}}
QLabel#bigMetric[tone="green"] {{ color: {t.green}; }}
QLabel#bigMetric[tone="blue"]  {{ color: {t.blue}; }}
QLabel#bigMetric[tone="amber"] {{ color: {t.amber}; }}
QLabel#bigMetric[tone="red"]   {{ color: {t.red}; }}
QLabel#bigMetric[tone="orig"]  {{ color: {t.col_orig}; }}
QLabel#bigMetric[tone="opt"]   {{ color: {t.col_opt}; }}
QLabel#bigMetric[tone="dim"]   {{ color: {t.text_dim}; }}

/* Pills / Badges */
QLabel#badge, QPushButton#badgeBtn {{
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid {t.app_border};
    background-color: {t.app_surface_2};
    color: {t.text_muted};
}}
QLabel#badge[tone="green"], QPushButton#badgeBtn[tone="green"] {{
    background-color: {t.green_bg};
    color: {t.green};
    border-color: {t.green_bd};
}}
QLabel#badge[tone="amber"], QPushButton#badgeBtn[tone="amber"] {{
    background-color: {t.amber_bg};
    color: {t.amber};
    border-color: {t.amber_bd};
}}
QLabel#badge[tone="red"], QPushButton#badgeBtn[tone="red"] {{
    background-color: {t.red_bg};
    color: {t.red};
    border-color: {t.red_bd};
}}
QLabel#badge[tone="blue"], QPushButton#badgeBtn[tone="blue"] {{
    background-color: {t.blue_bg};
    color: {t.blue};
    border-color: {t.blue_bd};
}}
QLabel#badge[tone="purple"], QPushButton#badgeBtn[tone="purple"] {{
    background-color: {t.purple_bg};
    color: {t.purple};
    border-color: {t.purple_bd};
}}
QPushButton#badgeBtn:hover {{
    border-color: {t.accent};
}}

/* Theme Toggle Pill */
QPushButton#themeToggleBtn {{
    background-color: {t.app_surface};
    border: 1px solid {t.app_border};
    border-radius: 11px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
    color: {t.text};
}}
QPushButton#themeToggleBtn:hover {{
    background-color: {t.app_surface_2};
    border-color: {t.accent};
}}

/* Banners */
QFrame#banner {{
    border-radius: 8px;
    border: 1px solid {t.app_border};
    background-color: {t.app_surface};
}}
QFrame#banner[tone="green"]  {{ background-color: {t.green_bg};  border-color: {t.green_bd}; }}
QFrame#banner[tone="amber"]  {{ background-color: {t.amber_bg};  border-color: {t.amber_bd}; }}
QFrame#banner[tone="red"]    {{ background-color: {t.red_bg};    border-color: {t.red_bd}; }}
QFrame#banner[tone="blue"]   {{ background-color: {t.blue_bg};   border-color: {t.blue_bd}; }}
QFrame#banner[tone="purple"] {{ background-color: {t.purple_bg}; border-color: {t.purple_bd}; }}

QLabel#bannerTitle, QLabel#bannerDesc {{
    background-color: transparent;
}}
QLabel#bannerTitle {{ font-weight: 700; font-size: 12.5px; }}
QLabel#bannerDesc  {{ font-size: 12px; }}

QFrame#banner[tone="green"] QLabel#bannerTitle,
QFrame#banner[tone="green"] QLabel#bannerDesc {{ color: {t.banner_green_text}; }}
QFrame#banner[tone="amber"] QLabel#bannerTitle,
QFrame#banner[tone="amber"] QLabel#bannerDesc {{ color: {t.banner_amber_text}; }}
QFrame#banner[tone="red"] QLabel#bannerTitle,
QFrame#banner[tone="red"] QLabel#bannerDesc {{ color: {t.banner_red_text}; }}
QFrame#banner[tone="blue"] QLabel#bannerTitle,
QFrame#banner[tone="blue"] QLabel#bannerDesc {{ color: {t.banner_blue_text}; }}
QFrame#banner[tone="purple"] QLabel#bannerTitle,
QFrame#banner[tone="purple"] QLabel#bannerDesc {{ color: {t.banner_purple_text}; }}

/* Legacy standalone banner labels */
QLabel#warningBanner {{
    background-color: {t.amber_bg};
    border: 1px solid {t.amber_bd};
    border-radius: 8px;
    padding: 10px 14px;
    color: {t.banner_amber_text};
    font-weight: 600;
}}
QLabel#infoBanner {{
    background-color: {t.blue_bg};
    border: 1px solid {t.blue_bd};
    border-radius: 8px;
    padding: 10px 14px;
    color: {t.banner_blue_text};
}}

/* Buttons */
QPushButton {{
    background-color: {t.app_surface_2};
    border: 1px solid {t.app_border};
    border-radius: 7px;
    padding: 7px 14px;
    color: {t.text};
    font-size: 12.5px;
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: {t.app_surface_3};
}}
QPushButton:disabled {{
    color: {t.text_dim};
    background-color: {t.app_subcard};
    border-color: {t.app_border};
}}
QPushButton#primaryBtn {{
    background-color: {t.accent};
    border-color: {t.accent};
    color: #ffffff;
}}
QPushButton#primaryBtn:hover {{
    background-color: {t.accent_hover};
    border-color: {t.accent_hover};
}}
QPushButton#primaryBtn:disabled {{
    background-color: {t.app_surface_2};
    border-color: {t.app_border};
    color: {t.text_dim};
}}
QPushButton#successBtn {{
    background-color: #16a34a;
    border-color: #22c55e;
    color: #ffffff;
}}
QPushButton#successBtn:hover {{
    background-color: #15803d;
}}
QPushButton#dangerBtn {{
    background-color: #b91c1c;
    border-color: #ef4444;
    color: #ffffff;
}}
QPushButton#dangerBtn:hover {{
    background-color: #991b1b;
}}
QPushButton#dangerBtn:disabled {{
    background-color: {t.app_surface_2};
    border-color: {t.app_border};
    color: {t.text_dim};
}}
QPushButton#ghostBtn {{
    background-color: transparent;
    border: 1px solid {t.app_border};
    color: {t.text};
}}
QPushButton#ghostBtn:hover {{
    background-color: {t.hover_subtle};
}}
QPushButton[size="sm"] {{
    padding: 4px 10px;
    font-size: 11.5px;
    border-radius: 6px;
}}

/* Mode / Format Selectable Chips */
QPushButton#chipBtn {{
    background-color: {t.app_surface_2};
    border: 1px solid {t.app_border};
    border-radius: 11px;
    padding: 4px 11px;
    font-size: 11.5px;
    font-weight: 600;
    color: {t.text_muted};
}}
QPushButton#chipBtn:hover {{
    border-color: {t.accent};
    color: {t.text};
}}
QPushButton#chipBtn:checked {{
    background-color: {t.blue_bg};
    border-color: {t.blue_bd};
    color: {t.blue};
}}
QPushButton#chipBtn[tone="green"]:checked {{
    background-color: {t.green_bg};
    border-color: {t.green_bd};
    color: {t.green};
}}
QPushButton#chipBtn:disabled {{
    background-color: {t.app_subcard};
    border-color: {t.app_border};
    color: {t.text_dim};
}}

/* Inputs & Code Blocks */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {t.app_input};
    border: 1px solid {t.app_border};
    border-radius: 7px;
    padding: 7px 10px;
    color: {t.text};
    font-family: "Consolas", "Cascadia Mono", "Courier New", monospace;
    font-size: 12px;
    selection-background-color: {t.accent};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {t.accent};
}}
QLineEdit[error="true"] {{
    border-color: {t.red_bd};
}}
QFrame#inputBox {{
    background-color: {t.app_input};
    border: 1px solid {t.app_border};
    border-radius: 7px;
}}
QFrame#inputBox:focus-within {{
    border-color: {t.accent};
}}
QLineEdit#inlineInput {{
    background-color: transparent;
    border: none;
    padding: 6px 2px;
    color: {t.text};
    font-family: "Consolas", "Cascadia Mono", "Courier New", monospace;
    font-size: 12px;
}}
QSpinBox#pctSpin {{
    background-color: transparent;
    border: none;
    padding: 0px 2px;
    color: {t.text_strong};
    font-family: "Consolas", "Cascadia Mono", "Courier New", monospace;
    font-size: 16px;
    font-weight: 700;
}}
QPushButton#stepperBtn {{
    background-color: {t.app_surface_2};
    border: 1px solid {t.app_border};
    border-radius: 5px;
    padding: 0px;
    color: {t.text};
    font-size: 14px;
    font-weight: 700;
}}
QPushButton#stepperBtn:hover {{
    background-color: {t.app_surface_3};
    border-color: {t.accent};
}}
QPushButton#stepperBtn:disabled {{
    color: {t.text_dim};
    background-color: {t.app_subcard};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background-color: {t.app_surface};
    border: 1px solid {t.app_border};
    color: {t.text};
    selection-background-color: {t.accent_soft};
    selection-color: {t.text_strong};
}}
QPlainTextEdit, QTextEdit {{
    background-color: {t.app_code};
    border: 1px solid {t.app_border};
    border-radius: 7px;
    padding: 8px 10px;
    color: {t.code_text};
    font-family: "Consolas", "Cascadia Mono", "Courier New", monospace;
    font-size: 11.5px;
}}
QPlainTextEdit#errorCodeBlock {{
    color: {t.code_error_text};
    border-color: {t.red_bd};
}}

/* Selectable Topic & Mode Cards */
QFrame#topicCard {{
    background-color: {t.app_subcard};
    border: 1px solid {t.app_border};
    border-radius: 8px;
}}
QFrame#topicCard:hover {{
    border-color: {t.accent_soft_bd};
}}
QFrame#topicCard[selected="true"] {{
    background-color: {t.accent_soft};
    border: 1px solid {t.accent};
}}

/* Checkboxes & Radio buttons (indicators painted crisply by QuantLabStyle) */
QCheckBox, QRadioButton {{
    spacing: 8px;
    color: {t.text};
    background-color: transparent;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
}}
QRadioButton::indicator {{
    width: 16px;
    height: 16px;
}}

/* Progress Bars (Thin Mockup Style) */
QProgressBar {{
    background-color: {t.app_bar_bg};
    border: 1px solid {t.app_border};
    border-radius: 4px;
    text-align: center;
    max-height: 9px;
    min-height: 9px;
}}
QProgressBar::chunk {{
    background-color: {t.accent};
    border-radius: 3px;
}}
QProgressBar[tone="green"]::chunk  {{ background-color: {t.green}; }}
QProgressBar[tone="amber"]::chunk  {{ background-color: {t.amber}; }}
QProgressBar[tone="red"]::chunk    {{ background-color: {t.red}; }}
QProgressBar[tone="blue"]::chunk   {{ background-color: {t.blue}; }}
QProgressBar[tone="purple"]::chunk {{ background-color: {t.purple}; }}

/* Tables */
QTableWidget {{
    background-color: transparent;
    border: none;
    gridline-color: {t.table_row_bd};
    selection-background-color: {t.accent_soft};
    selection-color: {t.text_strong};
    font-size: 12px;
    outline: 0;
}}
QTableWidget::item {{
    padding: 7px 10px;
    border-bottom: 1px solid {t.table_row_bd};
}}
QHeaderView::section {{
    background-color: {t.app_table_head};
    color: {t.text_muted};
    padding: 8px 10px;
    border: none;
    border-bottom: 1px solid {t.app_border};
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
}}
QTableCornerButton::section {{
    background-color: {t.app_table_head};
    border: none;
}}

/* Screen Actions Footer */
QFrame#screenActions {{
    background-color: transparent;
    border-top: 1px solid {t.app_border};
}}

/* Mini List Row */
QFrame#miniRow {{
    background-color: transparent;
    border-bottom: 1px solid {t.table_row_bd};
}}
QFrame#miniRow[last="true"] {{
    border-bottom: none;
}}

/* Modal Dialog Styling */
QDialog#styledModal {{
    background-color: {t.app_modal_bg};
    border: 1px solid {t.app_modal_bd};
}}
QFrame#modalHead {{
    background-color: {t.app_modal_head};
    border-bottom: 1px solid {t.app_border};
}}
QFrame#modalFoot {{
    background-color: {t.app_modal_head};
    border-top: 1px solid {t.app_border};
}}
QLabel#modalTitle {{
    font-size: 14px;
    font-weight: 700;
    color: {t.text_strong};
}}

/* Legacy QGroupBox fallback */
QGroupBox {{
    background-color: {t.app_surface};
    border: 1px solid {t.app_border};
    border-radius: 9px;
    margin-top: 10px;
    padding: 14px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: {t.text_muted};
}}
"""


DARK_QSS = build_qss(DARK_TOKENS)
LIGHT_QSS = build_qss(LIGHT_TOKENS)


def get_theme_qss(mode: ThemeMode) -> str:
    return LIGHT_QSS if mode == "light" else DARK_QSS


def get_theme_tokens(mode: ThemeMode) -> ThemeTokens:
    return LIGHT_TOKENS if mode == "light" else DARK_TOKENS
