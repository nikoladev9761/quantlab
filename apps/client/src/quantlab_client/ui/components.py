"""Reusable QuantLab v2.5 UI primitives matching quantlab_ui_mockup.html."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCursor, QMouseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


def repolish(widget: QWidget) -> None:
    """Force Qt QSS dynamic property re-evaluation on a widget."""
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


def make_badge(text: str, tone: str = "muted") -> QLabel:
    """Create a rounded pill badge matching `.badge.<tone>`."""
    lbl = QLabel(text)
    lbl.setObjectName("badge")
    lbl.setProperty("tone", tone)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return lbl


def set_badge(lbl: QLabel | QPushButton, text: str, tone: str) -> None:
    if lbl.text() != text:
        lbl.setText(text)
    if lbl.property("tone") != tone:
        lbl.setProperty("tone", tone)
        repolish(lbl)


def make_badge_button(text: str, tone: str = "muted") -> QPushButton:
    """Create a clickable pill badge button (used in top bar & cert badges)."""
    btn = QPushButton(text)
    btn.setObjectName("badgeBtn")
    btn.setProperty("tone", tone)
    btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
    btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return btn


def make_button(
    text: str,
    *,
    variant: str = "default",
    small: bool = False,
) -> QPushButton:
    """Create a styled button: default | primary | success | danger | ghost."""
    btn = QPushButton(text)
    if variant == "primary":
        btn.setObjectName("primaryBtn")
    elif variant == "success":
        btn.setObjectName("successBtn")
    elif variant == "danger":
        btn.setObjectName("dangerBtn")
    elif variant == "ghost":
        btn.setObjectName("ghostBtn")
    if small:
        btn.setProperty("size", "sm")
    btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
    return btn


class PageHeader(QWidget):
    """Consistent screen header with 18px bold title, muted subtitle, and optional right widget."""

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        *,
        right_widget: QWidget | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 6)
        row.setSpacing(14)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(3)
        self.title_lbl = QLabel(title, self)
        self.title_lbl.setObjectName("pageTitle")
        self.sub_lbl = QLabel(subtitle, self)
        self.sub_lbl.setObjectName("pageSub")
        self.sub_lbl.setWordWrap(True)
        left.addWidget(self.title_lbl)
        left.addWidget(self.sub_lbl)
        if not subtitle:
            self.sub_lbl.hide()
        row.addLayout(left, 1)

        self._right_container = QHBoxLayout()
        self._right_container.setContentsMargins(0, 0, 0, 0)
        self._right_container.setSpacing(8)
        if right_widget is not None:
            self._right_container.addWidget(right_widget, 0, Qt.AlignmentFlag.AlignTop)
        row.addLayout(self._right_container)

    def set_title(self, title: str, subtitle: str | None = None) -> None:
        self.title_lbl.setText(title)
        if subtitle is not None:
            self.sub_lbl.setText(subtitle)
            self.sub_lbl.setVisible(bool(subtitle))


class Banner(QFrame):
    """Tinted alert banner matching `.banner.<tone>` with bold title, description, and optional right badge/button."""

    def __init__(
        self,
        title: str = "",
        description: str = "",
        *,
        tone: str = "blue",
        badge_text: str = "",
        action_widget: QWidget | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("banner")
        self.setProperty("tone", tone)

        row = QHBoxLayout(self)
        row.setContentsMargins(14, 11, 14, 11)
        row.setSpacing(12)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        self.title_lbl = QLabel(title, self)
        self.title_lbl.setObjectName("bannerTitle")
        self.title_lbl.setWordWrap(True)
        self.desc_lbl = QLabel(description, self)
        self.desc_lbl.setObjectName("bannerDesc")
        self.desc_lbl.setWordWrap(True)

        text_col.addWidget(self.title_lbl)
        text_col.addWidget(self.desc_lbl)
        if not description:
            self.desc_lbl.hide()
        row.addLayout(text_col, 1)

        self.badge_lbl = make_badge(badge_text, tone)
        self.badge_lbl.setParent(self)
        row.addWidget(self.badge_lbl, 0, Qt.AlignmentFlag.AlignTop)
        if not badge_text:
            self.badge_lbl.hide()

        self._action_widget = action_widget
        if action_widget is not None:
            row.addWidget(action_widget, 0, Qt.AlignmentFlag.AlignVCenter)

    def set_banner(
        self,
        title: str,
        description: str = "",
        *,
        tone: str = "blue",
        badge_text: str = "",
    ) -> None:
        tone_changed = self.property("tone") != tone
        if tone_changed:
            self.setProperty("tone", tone)
        if self.title_lbl.text() != title:
            self.title_lbl.setText(title)
        if self.desc_lbl.text() != description:
            self.desc_lbl.setText(description)
        self.desc_lbl.setVisible(bool(description))
        if badge_text:
            set_badge(self.badge_lbl, badge_text, tone)
            self.badge_lbl.setVisible(True)
        else:
            self.badge_lbl.setVisible(False)
        if tone_changed:
            repolish(self)
            repolish(self.title_lbl)
            repolish(self.desc_lbl)


class Card(QFrame):
    """Rounded container card matching `.card` / `.subcard` with optional title & right widget."""

    def __init__(
        self,
        title: str = "",
        *,
        right_widget: QWidget | None = None,
        subcard: bool = False,
        compact: bool = False,
        border_tone: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("subcard" if subcard else "card")
        if border_tone:
            self.setProperty("borderTone", border_tone)

        self.body_layout = QVBoxLayout(self)
        pad_v = 9 if compact else 12
        pad_h = 12 if compact else 15
        self.body_layout.setContentsMargins(pad_h, pad_v, pad_h, pad_v)
        self.body_layout.setSpacing(7 if compact else 8)

        self.header_row: QHBoxLayout | None = None
        self.title_lbl: QLabel | None = None
        if title or right_widget is not None:
            self.header_row = QHBoxLayout()
            self.header_row.setContentsMargins(0, 0, 0, 0)
            self.header_row.setSpacing(8)
            self.title_lbl = QLabel(title)
            self.title_lbl.setObjectName("cardTitle")
            self.header_row.addWidget(self.title_lbl)
            self.header_row.addStretch()
            if right_widget is not None:
                self.header_row.addWidget(right_widget)
            self.body_layout.addLayout(self.header_row)

    def set_border_tone(self, tone: str) -> None:
        if self.property("borderTone") != tone:
            self.setProperty("borderTone", tone)
            repolish(self)


class KVList(QWidget):
    """Two-column key-value list matching `.kv-list`."""

    def __init__(
        self,
        rows: Sequence[tuple[str, str | QWidget]] = (),
        *,
        key_width: int = 165,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._key_width = key_width
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(12)
        self._grid.setVerticalSpacing(7)
        self._grid.setColumnMinimumWidth(0, key_width)
        self._grid.setColumnStretch(1, 1)
        self._value_labels: dict[str, QLabel] = {}
        self.set_rows(rows)

    def clear(self) -> None:
        self._value_labels.clear()
        while self._grid.count():
            item = self._grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def set_rows(self, rows: Sequence[tuple[str, str | QWidget]]) -> None:
        self.clear()
        for idx, (k, v) in enumerate(rows):
            k_lbl = QLabel(k)
            k_lbl.setObjectName("kvKey")
            k_lbl.setWordWrap(True)
            self._grid.addWidget(k_lbl, idx, 0, Qt.AlignmentFlag.AlignTop)
            if isinstance(v, QWidget):
                self._grid.addWidget(v, idx, 1)
            else:
                v_lbl = QLabel(v)
                v_lbl.setObjectName("kvVal")
                v_lbl.setWordWrap(True)
                v_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                self._value_labels[k] = v_lbl
                self._grid.addWidget(v_lbl, idx, 1)

    def set_value(self, key: str, value: str, *, tone: str = "") -> None:
        lbl = self._value_labels.get(key)
        if lbl is not None:
            if lbl.text() != value:
                lbl.setText(value)
            if lbl.property("tone") != tone:
                lbl.setProperty("tone", tone)
                repolish(lbl)


class MetricBar(QWidget):
    """Labeled horizontal progress bar matching `.bar-wrap` / `.bar-fill`."""

    def __init__(
        self,
        label: str,
        value_text: str = "—",
        *,
        pct: int = 0,
        tone: str = "accent",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(5)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.name_lbl = QLabel(label)
        self.name_lbl.setObjectName("smallMuted")
        self.val_lbl = QLabel(value_text)
        self.val_lbl.setObjectName("kvVal")
        top.addWidget(self.name_lbl)
        top.addStretch()
        top.addWidget(self.val_lbl)
        col.addLayout(top)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(max(0, min(100, pct)))
        self.bar.setTextVisible(False)
        self.bar.setProperty("tone", tone)
        col.addWidget(self.bar)

    def set_metric(self, value_text: str, pct: int, *, tone: str = "accent") -> None:
        if self.val_lbl.text() != value_text:
            self.val_lbl.setText(value_text)
        self.bar.setValue(max(0, min(100, pct)))
        if self.bar.property("tone") != tone:
            self.bar.setProperty("tone", tone)
            repolish(self.bar)


class SettingTile(QFrame):
    """Human-readable setting tile matching `.setting-item` (WSL 3x2 grid)."""

    def __init__(
        self,
        label: str,
        value: str,
        *,
        tone: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("settingItem")
        col = QVBoxLayout(self)
        col.setContentsMargins(10, 8, 10, 8)
        col.setSpacing(2)
        self.label_lbl = QLabel(label)
        self.label_lbl.setObjectName("settingLabel")
        self.val_lbl = QLabel(value)
        self.val_lbl.setObjectName("settingVal")
        self.val_lbl.setWordWrap(True)
        if tone:
            self.val_lbl.setProperty("tone", tone)
        col.addWidget(self.label_lbl)
        col.addWidget(self.val_lbl)

    def set_value(self, value: str, *, tone: str = "") -> None:
        if self.val_lbl.text() != value:
            self.val_lbl.setText(value)
        if self.val_lbl.property("tone") != tone:
            self.val_lbl.setProperty("tone", tone)
            repolish(self.val_lbl)


class ScreenActions(QFrame):
    """Footer bar with top border separating primary screen navigation actions."""

    def __init__(
        self,
        left_widget: QWidget | None = None,
        right_widgets: Sequence[QWidget] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("screenActions")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 10, 0, 0)
        row.setSpacing(10)
        if left_widget is not None:
            row.addWidget(left_widget)
        row.addStretch()
        for w in right_widgets:
            row.addWidget(w)


class SelectableTopicCard(QFrame):
    """Clickable card wrapping a QCheckBox matching `.topic-card`."""

    def __init__(
        self,
        title: str,
        desc: str,
        *,
        badge_text: str = "",
        badge_tone: str = "blue",
        checked: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("topicCard")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

        row = QHBoxLayout(self)
        row.setContentsMargins(12, 10, 12, 10)
        row.setSpacing(10)

        self.checkbox = QCheckBox()
        self.checkbox.setChecked(checked)
        self.checkbox.stateChanged.connect(self._sync_selected)
        row.addWidget(self.checkbox, 0, Qt.AlignmentFlag.AlignTop)

        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(3)
        self.title_lbl = QLabel(title)
        self.title_lbl.setObjectName("strongText")
        self.desc_lbl = QLabel(desc)
        self.desc_lbl.setObjectName("smallMuted")
        self.desc_lbl.setWordWrap(True)
        col.addWidget(self.title_lbl)
        col.addWidget(self.desc_lbl)
        if badge_text:
            badge = make_badge(badge_text, badge_tone)
            col.addSpacing(2)
            col.addWidget(badge, 0, Qt.AlignmentFlag.AlignLeft)
        row.addLayout(col, 1)

        self._sync_selected()

    def _sync_selected(self) -> None:
        sel = "true" if self.checkbox.isChecked() else "false"
        if self.property("selected") != sel:
            self.setProperty("selected", sel)
            repolish(self)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.checkbox.toggle()
        super().mousePressEvent(event)


class SelectableRadioCard(QFrame):
    """Clickable card wrapping a QRadioButton matching `.topic-card` for Exam Depth Mode."""

    def __init__(
        self,
        title: str,
        desc: str,
        *,
        checked: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("topicCard")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

        row = QHBoxLayout(self)
        row.setContentsMargins(12, 10, 12, 10)
        row.setSpacing(10)

        self.radio = QRadioButton()
        self.radio.setChecked(checked)
        self.radio.toggled.connect(self._sync_selected)
        row.addWidget(self.radio, 0, Qt.AlignmentFlag.AlignTop)

        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)
        self.title_lbl = QLabel(title)
        self.title_lbl.setObjectName("strongText")
        self.desc_lbl = QLabel(desc)
        self.desc_lbl.setObjectName("smallMuted")
        self.desc_lbl.setWordWrap(True)
        col.addWidget(self.title_lbl)
        col.addWidget(self.desc_lbl)
        row.addLayout(col, 1)

        self._sync_selected()

    def _sync_selected(self) -> None:
        sel = "true" if self.radio.isChecked() else "false"
        if self.property("selected") != sel:
            self.setProperty("selected", sel)
            repolish(self)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.radio.setChecked(True)
        super().mousePressEvent(event)


class NavStepItem(QFrame):
    """Sidebar navigation item matching `.qt-nav-step` with numbered/check badge."""

    clicked = Signal(str)

    def __init__(
        self,
        target_id: str,
        number: int,
        label: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.target_id = target_id
        self._number = number
        self.setObjectName("navStep")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

        row = QHBoxLayout(self)
        row.setContentsMargins(10, 7, 10, 7)
        row.setSpacing(9)

        self.num_lbl = QLabel(str(number))
        self.num_lbl.setObjectName("navStepNum")
        self.num_lbl.setFixedSize(18, 18)
        self.num_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.text_lbl = QLabel(label)
        self.text_lbl.setObjectName("navStepLabel")

        row.addWidget(self.num_lbl)
        row.addWidget(self.text_lbl, 1)

    def set_state(self, *, active: bool = False, done: bool = False) -> None:
        active_val = "true" if active else "false"
        done_val = "true" if (done and not active) else "false"
        num_txt = "✓" if (done and not active) else str(self._number)
        if self.num_lbl.text() != num_txt:
            self.num_lbl.setText(num_txt)
        if self.property("active") != active_val:
            self.setProperty("active", active_val)
            repolish(self)
        num_changed = (
            self.num_lbl.property("active") != active_val
            or self.num_lbl.property("done") != done_val
        )
        if num_changed:
            self.num_lbl.setProperty("active", active_val)
            self.num_lbl.setProperty("done", done_val)
            repolish(self.num_lbl)
        if self.text_lbl.property("active") != active_val:
            self.text_lbl.setProperty("active", active_val)
            repolish(self.text_lbl)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.target_id)
        super().mousePressEvent(event)


def wrap_in_scroll(content: QWidget) -> QScrollArea:
    """Wrap a page widget in a clean borderless vertical scroll area."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setWidget(content)
    return scroll
