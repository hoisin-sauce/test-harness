"""Quick-action / command palette (Ctrl+K) for the Qt6 harness GUI."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import (
    QDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout,
)


class CommandPalette(QDialog):
    """Type-to-filter list of GUI commands.  Non-blocking ``show()`` friendly."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Command Palette")
        self.setModal(False)
        self.resize(660, 460)
        self.setObjectName("commandPalette")
        self._commands: list[dict] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        self.palette_search = QLineEdit()
        self.palette_search.setPlaceholderText(
            "Type a command or tab name… (Enter to run, Esc to close, ↑/↓ to select)")
        self.palette_search.textChanged.connect(self.filter_commands)
        self.palette_search.installEventFilter(self)
        lay.addWidget(self.palette_search)
        self.palette_list = QListWidget()
        self.palette_list.setObjectName("paletteList")
        self.palette_list.itemClicked.connect(lambda _it: self.run_selected())
        lay.addWidget(self.palette_list, 1)
        self.palette_hint = QLabel("")
        self.palette_hint.setStyleSheet("color:#8a8a8a; font-size:8.5pt;")
        lay.addWidget(self.palette_hint)

    def set_commands(self, commands: list[dict]) -> None:
        self._commands = list(commands or [])
        self.palette_search.clear()
        self.filter_commands("")

    def visible_commands(self) -> list[dict]:
        return [it["command"] for it in self._visible_items()]

    def _visible_items(self) -> list[dict]:
        out = []
        for i in range(self.palette_list.count()):
            it = self.palette_list.item(i)
            cmd = it.data(Qt.UserRole)
            if isinstance(cmd, dict):
                out.append({"item": it, "command": cmd})
        return out

    def filter_commands(self, text: str = "") -> None:
        q = (text or "").strip().lower()
        words = [w for w in q.split() if w]
        self.palette_list.clear()
        shown = 0
        for cmd in self._commands:
            hay = " ".join([
                str(cmd.get("title", "")), str(cmd.get("category", "")),
                str(cmd.get("shortcut", "")),
            ]).lower()
            if words and not all(w in hay for w in words):
                continue
            sc = f"   [{cmd['shortcut']}]" if cmd.get("shortcut") else ""
            label = f"{cmd.get('category', 'General'):<12}  {cmd.get('title', '')}{sc}"
            it = QListWidgetItem(label)
            it.setData(Qt.UserRole, cmd)
            it.setToolTip(cmd.get("tooltip") or cmd.get("title", ""))
            self.palette_list.addItem(it)
            shown += 1
        if shown:
            self.palette_list.setCurrentRow(0)
        self.palette_hint.setText(
            f"{shown} command(s)" + (f" matching {q!r}" if q else "") +
            " · Enter runs · Esc closes")

    def run_selected(self) -> bool:
        it = self.palette_list.currentItem()
        if it is None:
            return False
        cmd = it.data(Qt.UserRole)
        if not isinstance(cmd, dict):
            return False
        self.accept()
        cb = cmd.get("callback")
        if callable(cb):
            cb()
        return True

    def eventFilter(self, obj, event) -> bool:
        if obj is self.palette_search and event.type() == QEvent.KeyPress:
            key = event.key()
            if key in (Qt.Key_Down, Qt.Key_Up):
                n = self.palette_list.count()
                if n:
                    row = self.palette_list.currentRow()
                    row = (row + 1) % n if key == Qt.Key_Down else (row - 1) % n
                    self.palette_list.setCurrentRow(row)
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter):
                self.run_selected()
                return True
            if key == Qt.Key_Escape:
                self.reject()
                return True
        return super().eventFilter(obj, event)
