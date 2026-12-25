"""Editor-style code viewer/editor widgets for the Qt6 harness GUI.

`CodeEditor` is a QPlainTextEdit with a painted line-number gutter, current
line highlight, 4-space tab insertion and a modern monospace font.  It keeps
all QPlainTextEdit APIs so existing code and tests work unchanged.
"""
from __future__ import annotations

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QTextFormat
from PySide6.QtWidgets import QFrame, QPlainTextEdit, QTextEdit, QWidget

MONO_FONT = QFont("Consolas", 10)
MONO_FONT.setStyleHint(QFont.Monospace)
MONO_FONT.setFixedPitch(True)


class LineNumberArea(QWidget):
    def __init__(self, editor: "CodeEditor"):
        super().__init__(editor)
        self.editor = editor

    def sizeHint(self) -> QSize:
        return QSize(self.editor.line_number_area_width(), 0)

    def paintEvent(self, event) -> None:
        self.editor.line_number_area_paint_event(event)


class CodeEditor(QPlainTextEdit):
    def __init__(self, parent: QWidget | None = None, *, read_only: bool = False,
                 wrap: bool = True, show_line_numbers: bool = True,
                 font: QFont | None = None):
        super().__init__(parent)
        self._show_line_numbers = show_line_numbers
        self._tab_size = 4
        self._gutter_bg = "#252526"
        self._gutter_fg = "#858585"
        self._gutter_fg_current = "#c6c6c6"
        self._line_sep = "#333333"
        self._current_line_bg = "#282828"
        self._line_area = LineNumberArea(self)
        self._line_area.setObjectName("lineNumberGutter")
        self.setFont(QFont(font) if font is not None else QFont(MONO_FONT))
        self.setFrameShape(QFrame.NoFrame)
        self.setReadOnly(read_only)
        self.setLineWrapMode(QPlainTextEdit.WidgetWidth if wrap else QPlainTextEdit.NoWrap)
        self.setTabStopDistance(self.fontMetrics().horizontalAdvance(" ") * 4)
        self.setCursorWidth(2)
        self.blockCountChanged.connect(self._update_line_number_area_width)
        self.updateRequest.connect(self._update_line_number_area)
        self.cursorPositionChanged.connect(self._highlight_current_line)
        self._update_line_number_area_width(0)
        self._highlight_current_line()

    # -- public helpers -------------------------------------------------
    def line_number_area(self) -> "LineNumberArea":
        return self._line_area

    def has_line_numbers(self) -> bool:
        return bool(self._show_line_numbers)

    def set_show_line_numbers(self, show: bool) -> None:
        self._show_line_numbers = bool(show)
        self._line_area.setVisible(self._show_line_numbers)
        self._update_line_number_area_width(0)
        self._line_area.update()

    def set_mono_font(self, size: int = 10) -> None:
        f = QFont("Consolas", size)
        f.setStyleHint(QFont.Monospace)
        f.setFixedPitch(True)
        self.setFont(f)
        self.setTabStopDistance(self.fontMetrics().horizontalAdvance(" ") * self._tab_size)
        self._update_line_number_area_width(0)

    def apply_appearance(self, *, font_size: int | None = None,
                         show_line_numbers: bool | None = None,
                         tab_size: int | None = None, wrap: bool | None = None,
                         gutter_bg: str | None = None, gutter_fg: str | None = None,
                         gutter_fg_current: str | None = None, line_sep: str | None = None,
                         current_line_bg: str | None = None) -> None:
        """Apply live customisation (theme colours, font, gutter, wrap, tabs)."""
        if tab_size is not None:
            self._tab_size = max(1, int(tab_size))
        if font_size is not None:
            self.set_mono_font(int(font_size))
        else:
            self.setTabStopDistance(self.fontMetrics().horizontalAdvance(" ") * self._tab_size)
        if show_line_numbers is not None:
            self.set_show_line_numbers(bool(show_line_numbers))
        if wrap is not None:
            self.setLineWrapMode(QPlainTextEdit.WidgetWidth if wrap else QPlainTextEdit.NoWrap)
        if gutter_bg is not None:
            self._gutter_bg = gutter_bg
        if gutter_fg is not None:
            self._gutter_fg = gutter_fg
        if gutter_fg_current is not None:
            self._gutter_fg_current = gutter_fg_current
        if line_sep is not None:
            self._line_sep = line_sep
        if current_line_bg is not None:
            self._current_line_bg = current_line_bg
        self._highlight_current_line()
        self._line_area.update()
        self.viewport().update()

    def line_number_area_width(self) -> int:
        if not self._show_line_numbers:
            return 0
        digits = max(2, len(str(max(1, self.blockCount()))))
        return 14 + self.fontMetrics().horizontalAdvance("9") * digits

    # -- geometry / painting -------------------------------------------
    def _update_line_number_area_width(self, _block_count: int = 0) -> None:
        if not self._show_line_numbers:
            self.setViewportMargins(0, 0, 0, 0)
            return
        width = self.line_number_area_width()
        self.setViewportMargins(width, 0, 0, 0)
        cr = self.contentsRect()
        self._line_area.setGeometry(QRect(cr.left(), cr.top(), width, cr.height()))

    def _update_line_number_area(self, rect: QRect, dy: int) -> None:
        if not self._show_line_numbers:
            return
        if dy:
            self._line_area.scroll(0, dy)
        else:
            self._line_area.update(0, rect.y(), self._line_area.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._update_line_number_area_width(0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._show_line_numbers:
            cr = self.contentsRect()
            self._line_area.setGeometry(
                QRect(cr.left(), cr.top(), self.line_number_area_width(), cr.height()))

    def line_number_area_paint_event(self, event) -> None:
        painter = QPainter(self._line_area)
        painter.fillRect(event.rect(), QColor(self._gutter_bg))
        painter.setPen(QColor(self._line_sep))
        painter.drawLine(self._line_area.width() - 1, event.rect().top(),
                         self._line_area.width() - 1, event.rect().bottom())
        block = self.firstVisibleBlock()
        block_number = block.blockNumber()
        offset = self.contentOffset()
        top = int(round(self.blockBoundingGeometry(block).translated(offset).top()))
        bottom = top + int(round(self.blockBoundingRect(block).height()))
        current_line = self.textCursor().blockNumber()
        painter.setFont(self.font())
        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                number = str(block_number + 1)
                painter.setPen(QColor(self._gutter_fg_current) if block_number == current_line
                               else QColor(self._gutter_fg))
                painter.drawText(
                    0, top, self._line_area.width() - 8,
                    self.fontMetrics().height(),
                    Qt.AlignRight | Qt.AlignVCenter, number)
            block = block.next()
            top = bottom
            bottom = top + int(round(self.blockBoundingRect(block).height()))
            block_number += 1

    def _highlight_current_line(self) -> None:
        selections = []
        if self.hasFocus() and not self.isReadOnly():
            sel = QTextEdit.ExtraSelection()
            sel.format.setBackground(QColor(self._current_line_bg))
            sel.format.setProperty(QTextFormat.FullWidthSelection, True)
            sel.cursor = self.textCursor()
            sel.cursor.clearSelection()
            selections.append(sel)
        self.setExtraSelections(selections)

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self._highlight_current_line()

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self._highlight_current_line()

    def keyPressEvent(self, event) -> None:
        if (event.key() == Qt.Key_Tab and not self.isReadOnly()
                and not self.tabChangesFocus()):
            self.insertPlainText(" " * self._tab_size)
            return
        super().keyPressEvent(event)
