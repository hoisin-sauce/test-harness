"""Minimal Qt6 (PySide6) control surface for the long-scope harness.

Tabs
    Run               task/mode/protocol, output, gpuq options, command preview, Launch/Stop
    Flags             every executor/planner/server/harness/sampling flag, with tooltips
    Planned Changes   free-form human plan injected as USER PLANNED CHANGES into prompts
    Input & Context   collapsible folder tree of all input files, checkboxes for extra
                      context, syntax-highlighted selected-file viewer and full model
                      input preview with token estimate / context window bar
    Alignment Q&A     live pending questions from the running harness, answer fields,
                      Save answers, and a live alignment/survey event feed
    Changes           live changed files, coloured unified diffs, activity log, result
                      summary and clarification answers

Run:
    buildchain\\gui-venv\\Scripts\\python.exe tools\\harness_gui.py
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QAction, QColor, QDesktopServices, QFont, QIcon, QPainter, QPixmap,
    QSyntaxHighlighter, QTextCharFormat,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDockWidget,
    QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QStatusBar,
    QStyle, QTabWidget, QTextBrowser, QTextEdit, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_log as alog  # noqa: E402
import docs_builder as db  # noqa: E402
import gui_config as gc  # noqa: E402
import gui_editor as ge  # noqa: E402
import gui_highlight as gh  # noqa: E402
import gui_prefs as gp  # noqa: E402
import gui_theme as gt  # noqa: E402
from command_palette import CommandPalette  # noqa: E402

MONO = QFont("Consolas", 10)
MONO.setStyleHint(QFont.Monospace)

_DARK_COLORS = {
    "keyword": "#569cd6", "string": "#ce9178", "comment": "#6a9955",
    "number": "#b5cea8", "defname": "#dcdcaa", "classname": "#4ec9b0",
    "builtin": "#4ec9b0", "decorator": "#dcdcaa", "self": "#9cdcfe",
    "key": "#9cdcfe", "fileheader": "#c586c0", "label": "#dcdcaa",
    "heading": "#569cd6", "bullet": "#c586c0", "code": "#ce9178", "bold": "#ffffff",
}
_LIGHT_COLORS = {
    "keyword": "#0000c0", "string": "#a31515", "comment": "#008000",
    "number": "#098658", "defname": "#795e26", "classname": "#267f99",
    "builtin": "#267f99", "decorator": "#795e26", "self": "#001080",
    "key": "#0451a5", "fileheader": "#8f00b3", "label": "#795e26",
    "heading": "#000080", "bullet": "#8f00b3", "code": "#a31515", "bold": "#000000",
}
_CONTRAST_COLORS = {
    "keyword": "#ffff00", "string": "#ffff99", "comment": "#c0c0c0",
    "number": "#66ff99", "defname": "#ffff66", "classname": "#66ffff",
    "builtin": "#66ffff", "decorator": "#ffff66", "self": "#66ffff",
    "key": "#66ffff", "fileheader": "#ff99ff", "label": "#ffff66",
    "heading": "#ffff00", "bullet": "#ff99ff", "code": "#ffff99", "bold": "#ffffff",
}


def _is_dark() -> bool:
    app = QApplication.instance()
    return bool(app and app.palette().base().color().lightness() < 128)


class CodeHighlighter(QSyntaxHighlighter):
    """Applies precomputed (line, col, len, kind) spans as character formats."""

    def __init__(self, document, dark: bool | None = None, theme: str | None = None):
        super().__init__(document)
        if theme is None:
            theme = "dark" if (dark if dark is not None else _is_dark()) else "light"
        self.theme = gt.theme_name(theme)
        self.dark = self.theme != "light"
        self._formats: dict[str, QTextCharFormat] = {}
        self._build_formats(self.theme)
        self._by_line: dict[int, list[tuple[int, int, str]]] = {}

    def _build_formats(self, theme: str) -> None:
        theme = gt.theme_name(theme)
        self.theme = theme
        self.dark = theme != "light"
        colors = (_LIGHT_COLORS if theme == "light" else
                  _CONTRAST_COLORS if theme == "contrast" else _DARK_COLORS)
        self._formats = {}
        for kind, color in colors.items():
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(color))
            if kind in ("comment", "self"):
                fmt.setFontItalic(True)
            if kind in ("defname", "classname", "fileheader", "label", "heading", "bold"):
                fmt.setFontWeight(QFont.Bold)
            if kind == "fileheader":
                fmt.setBackground(QColor("#333300" if theme == "contrast" else
                                         "#26323d" if theme == "dark" else "#f2e6ff"))
            elif kind == "code":
                fmt.setBackground(QColor("#222200" if theme == "contrast" else
                                         "#2a2a2a" if theme == "dark" else "#f3f3f3"))
            self._formats[kind] = fmt

    def set_theme(self, theme: str) -> None:
        theme = gt.theme_name(theme)
        if theme == self.theme:
            return
        self._build_formats(theme)
        self.rehighlight()

    def set_spans(self, spans: list[tuple[int, int, int, str]]) -> None:
        by: dict[int, list[tuple[int, int, str]]] = {}
        for line, col, length, kind in spans:
            if length > 0:
                by.setdefault(int(line), []).append((int(col), int(length), kind))
        self._by_line = by
        self.rehighlight()

    def highlightBlock(self, text: str) -> None:
        for col, length, kind in self._by_line.get(self.currentBlock().blockNumber(), []):
            fmt = self._formats.get(kind)
            if fmt is not None and 0 <= col < len(text):
                self.setFormat(col, min(length, len(text) - col), fmt)


class AnswersDialog(QDialog):
    """Fill design clarification answers and save a JSON answers file."""

    def __init__(self, questions: list[dict], default_path: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Clarification answers")
        self.resize(760, 520)
        self.questions = questions
        self.edits: dict[str, QLineEdit] = {}
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Answer the questions below. The file can be passed back with --answers."))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        form = QFormLayout(inner)
        for q in questions:
            qid = str(q.get("id") or "")
            text = q.get("text") or q.get("question") or ""
            why = q.get("why") or ""
            opts = q.get("options") or []
            label = f"{qid}: {text}"
            if opts:
                label += "\nOptions: " + " | ".join(str(o) for o in opts)
            if why:
                label += f"\n({why})"
            lbl = QLabel(label)
            lbl.setWordWrap(True)
            edit = QLineEdit(str(q.get("answer") or ""))
            edit.setPlaceholderText("answer")
            self.edits[qid] = edit
            form.addRow(lbl, edit)
        scroll.setWidget(inner)
        lay.addWidget(scroll)
        btns = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        btns.accepted.connect(self._save)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)
        self.saved_path: str | None = None
        self.default_path = default_path

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save answers JSON", self.default_path,
                                              "JSON files (*.json)")
        if not path:
            return
        answers = {qid: edit.text().strip() for qid, edit in self.edits.items()}
        gc.save_answers(path, answers, self.questions)
        self.saved_path = path
        self.accept()


class PreferencesDialog(QDialog):
    """Customisation dialog: theme, fonts, editor behaviour, questions panel, layout."""

    def __init__(self, parent=None, prefs: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.resize(560, 500)
        self._base = gp.sanitize(prefs or gp.default_prefs())
        lay = QVBoxLayout(self)
        info = QLabel("Customise the appearance, editor behaviour and layout. "
                      "Changes are applied immediately and saved for the next launch.")
        info.setWordWrap(True)
        lay.addWidget(info)
        form = QFormLayout()
        self.theme_combo = QComboBox()
        for name in gp.THEMES:
            self.theme_combo.addItem(gp.THEME_LABELS.get(name, name), name)
        self.theme_combo.setToolTip("Overall colour theme for every tab and dialog")
        form.addRow("Theme", self.theme_combo)

        self.ui_font_spin = QSpinBox()
        self.ui_font_spin.setRange(8, 16)
        self.ui_font_spin.setToolTip("Base font size for labels, buttons and forms")
        form.addRow("UI font size", self.ui_font_spin)

        self.code_font_spin = QSpinBox()
        self.code_font_spin.setRange(8, 20)
        self.code_font_spin.setToolTip("Monospace font size for code/editors/input previews")
        form.addRow("Code font size", self.code_font_spin)

        self.tab_combo = QComboBox()
        for n in (2, 4, 8):
            self.tab_combo.addItem(f"{n} spaces", n)
        self.tab_combo.setToolTip("Spaces inserted by Tab in editable code editors")
        form.addRow("Tab size", self.tab_combo)

        self.line_numbers_cb = QCheckBox("Show line numbers in code editors")
        form.addRow("", self.line_numbers_cb)
        self.wrap_file_cb = QCheckBox("Wrap long lines in the Selected file viewer")
        form.addRow("", self.wrap_file_cb)
        self.wrap_input_cb = QCheckBox("Wrap long lines in the Model input preview")
        form.addRow("", self.wrap_input_cb)

        self.auto_panel_cb = QCheckBox("Auto-open the alignment questions side panel")
        self.auto_panel_cb.setToolTip(
            "Show the side panel automatically when unanswered questions arrive; when off, "
            "open it from the banner, Alignment tab or command palette")
        form.addRow("", self.auto_panel_cb)

        self.panel_area_combo = QComboBox()
        for area in gp.PANEL_AREAS:
            self.panel_area_combo.addItem(gp.PANEL_AREA_LABELS.get(area, area), area)
        self.panel_area_combo.setToolTip("Default docking side for the questions panel")
        form.addRow("Questions panel side", self.panel_area_combo)

        self.remember_cb = QCheckBox("Remember window size and last active tab")
        form.addRow("", self.remember_cb)
        lay.addLayout(form)
        self._hint = QLabel("")
        self._hint.setStyleSheet("color:#8a8a8a; font-size:8.5pt;")
        self._hint.setWordWrap(True)
        lay.addWidget(self._hint)
        buttons = QDialogButtonBox(
            QDialogButtonBox.Save | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        buttons.button(QDialogButtonBox.Save).setText("Save && Apply")
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.restore_defaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self._load(self._base)

    def _load(self, prefs: dict) -> None:
        p = gp.sanitize(prefs)
        self.theme_combo.setCurrentIndex(max(0, self.theme_combo.findData(p["theme"])))
        self.ui_font_spin.setValue(int(p["ui_font_size"]))
        self.code_font_spin.setValue(int(p["code_font_size"]))
        self.tab_combo.setCurrentIndex(max(0, self.tab_combo.findData(int(p["tab_size"]))))
        self.line_numbers_cb.setChecked(bool(p["show_line_numbers"]))
        self.wrap_file_cb.setChecked(bool(p["wrap_file_viewer"]))
        self.wrap_input_cb.setChecked(bool(p["wrap_model_input"]))
        self.auto_panel_cb.setChecked(bool(p["auto_open_questions"]))
        self.panel_area_combo.setCurrentIndex(
            max(0, self.panel_area_combo.findData(p["question_panel_area"])))
        self.remember_cb.setChecked(bool(p["remember_layout"]))
        self._hint.setText(
            "Tip: Ctrl+K opens the command palette; View menu switches themes and fonts.")

    def restore_defaults(self) -> None:
        self._load(gp.default_prefs())

    def preferences(self) -> dict:
        out = dict(self._base)
        out.update({
            "theme": self.theme_combo.currentData() or "dark",
            "ui_font_size": int(self.ui_font_spin.value()),
            "code_font_size": int(self.code_font_spin.value()),
            "tab_size": int(self.tab_combo.currentData() or 4),
            "show_line_numbers": bool(self.line_numbers_cb.isChecked()),
            "wrap_file_viewer": bool(self.wrap_file_cb.isChecked()),
            "wrap_model_input": bool(self.wrap_input_cb.isChecked()),
            "auto_open_questions": bool(self.auto_panel_cb.isChecked()),
            "question_panel_area": self.panel_area_combo.currentData() or "right",
            "remember_layout": bool(self.remember_cb.isChecked()),
        })
        return gp.sanitize(out)


class MainWindow(QMainWindow):
    def __init__(self, prefs_path: Path | str | None = None,
                 persist_prefs: bool = False) -> None:
        super().__init__()
        self._prefs_explicit = prefs_path is not None
        self._prefs_path = Path(prefs_path) if prefs_path is not None else gp.DEFAULT_PATH
        self._persist_prefs = bool(persist_prefs)
        self._prefs = (gp.sanitize(gp.load(self._prefs_path)) if prefs_path is not None
                       else gp.default_prefs())
        self._theme = self._prefs["theme"]
        gt.apply_theme(QApplication.instance(), self._theme, self._prefs["ui_font_size"])
        self.setWindowTitle("Long-Scope Harness — Qt6 Control")
        self.resize(int(self._prefs.get("window_width", 1520)),
                    int(self._prefs.get("window_height", 940)))
        self.cfg: dict = gc.default_config()
        self.widgets: dict[str, QWidget] = {}
        self._loading = True
        self._loading_list = False
        self.job_id: str | None = None
        self.job_log_path: str | None = None
        self.run_proc: subprocess.Popen | None = None
        self.direct_log_path: Path | None = None
        self.running = False
        self.launch_time: float | None = None
        self.workspace: Path | None = None
        self.selected_rel: str | None = None
        self._viewed_file_rel: str = ""
        self.summary: dict | None = None
        self._result_sig: tuple | None = None
        self._file_sig: tuple | None = None
        self._diff_sig: tuple | None = None
        self._change_seen: dict[str, tuple] = {}
        self._gate_sig: str = ""
        self._job_terminal_logged = False
        self._last_activity = ""
        self._tree_rels: dict[str, QTreeWidgetItem] = {}
        self._alignment_banners: list[tuple[QFrame, QLabel]] = []
        self._menu_actions: dict[str, QAction] = {}
        self._flag_rows: list[tuple[str, QGroupBox, QLabel | None, QWidget]] = []
        self._flag_groups: dict[str, QGroupBox] = {}
        self._question_panel_area: str = "right"
        self._palette_dialog: CommandPalette | None = None
        self._docs_current_item: QTreeWidgetItem | None = None

        # generated codebase documentation state
        self._docs_out: Path = gc.DOCS_DIR
        self._docs_repo: Path = gc.REPO
        self._docs_data: dict | None = None
        self._docs_stats: dict | None = None
        self._docs_last_build: dict | None = None
        self._docs_current_module: str = ""
        self._docs_current_symbol: str = ""
        self._docs_module_items: dict[str, QTreeWidgetItem] = {}
        self._docs_symbol_items: dict[tuple[str, str], QTreeWidgetItem] = {}
        self._docs_tab_idx: int = 7
        self._log_tab_idx: int = 6

        # live agent transcript/action log state
        self._live_status_text: str = (
            "Idle \u2014 configure a run on the Run tab, or load a result on Changes.")
        self._agent_log_entries: list[dict] = []
        self._agent_log_offset: int = 0
        self._agent_log_output: str = ""
        self._agent_log_selected_seq = None
        self._agent_log_follow: bool = True
        self._agent_log_jsonl_path: Path | None = None
        self._agent_log_md_path: Path | None = None

        # planned changes / alignment live state
        self.planned_count: QLabel | None = None
        if not hasattr(self, "pending_questions"):
            self.pending_questions: list[dict] = []
            self.question_edits: dict[str, QLineEdit] = {}
            self._wrapped_labels: list[QLabel] = []
            self._questions_sig: tuple | None = None
            self._event_offset: int = 0
            self._align_tab_idx: int = 4

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(250)
        self._debounce.timeout.connect(self.refresh_input_preview)

        self._timer = QTimer(self)
        self._timer.setInterval(600)
        self._timer.timeout.connect(self._tick)

        self._build_ui()
        self._load_cfg_into_widgets(self.cfg)
        self._loading = False
        self._sync_file_list_checks()
        self._refresh_planned_count()
        self.refresh_command_preview()
        self.refresh_input_preview()
        self.refresh_alignment(force=True)
        self._update_tab_status(0)
        self._set_live_status(self._live_status_text)
        self._apply_editor_preferences()
        self._apply_theme_styles()
        self._set_question_panel_area(self._prefs.get("question_panel_area", "right"))
        if self._prefs.get("remember_layout") and self._prefs_explicit:
            last = int(self._prefs.get("last_tab", 0) or 0)
            if 0 <= last < self.tabs.count():
                self.tabs.setCurrentIndex(last)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.tabs = QTabWidget(self)
        self.setObjectName("mainTabs")
        self.setCentralWidget(self.tabs)
        self.tabs.addTab(self._build_run_tab(), "Run")                 # 0
        self.tabs.addTab(self._build_flags_tab(), "Flags")             # 1
        self.tabs.addTab(self._build_planned_tab(), "Planned Changes") # 2
        self.tabs.addTab(self._build_input_tab(), "Input & Context")   # 3
        self.tabs.addTab(self._build_alignment_tab(), "Alignment Questions")  # 4
        self._align_tab_idx = 4
        self.tabs.addTab(self._build_changes_tab(), "Changes")         # 5
        self._log_tab_idx = 6
        self.tabs.addTab(self._build_agent_log_tab(), "Agent Log")     # 6
        self._docs_tab_idx = 7
        self.tabs.addTab(self._build_docs_tab(), "Documentation")      # 7
        self._build_status_bar()
        self._build_question_dock()
        self._build_menu_bar()
        self.tabs.currentChanged.connect(self._on_tab_changed)

    # ------------------------------------------------------------------
    # Global status bar / tab hook
    # ------------------------------------------------------------------
    def _build_status_bar(self) -> None:
        sb = QStatusBar(self)
        sb.setSizeGripEnabled(False)
        self.status_bar = sb
        self.setStatusBar(sb)
        self.sb_left = QLabel("Long-Scope Harness \u00b7 local models \u00b7 deterministic verification")
        self.sb_tab = QLabel("Run")
        sb.addWidget(self.sb_left, 1)
        sb.addPermanentWidget(self.sb_tab)

    # ------------------------------------------------------------------
    # Customisation: preferences, themes, menus, command palette
    # ------------------------------------------------------------------
    def _ui_colors(self) -> dict[str, str]:
        theme = gt.theme_name(getattr(self, "_theme", "dark"))
        tc = gt.theme_colors(theme)
        c = dict(tc)
        if theme == "light":
            c.update({
                "title": "#111111", "muted": "#666666", "warn": "#9a6700",
                "error": "#cf222e", "live_tag": "#005fb8", "live_fg": "#0b3a5c",
                "file": "#0550ae", "card_bg": "#ffffff", "card_border": "#d4d4d4",
                "banner_bg": "#fff8e1", "banner_border": "#d9a300",
                "banner_fg": "#5c4200", "live_bg": "#eef6ff",
                "live_border": "#b6d4f0",
            })
        elif theme == "contrast":
            c.update({
                "title": "#ffffff", "muted": "#e0e0e0", "warn": "#ffff00",
                "error": "#ff6600", "live_tag": "#ffff00", "live_fg": "#ffffff",
                "file": "#ffff66", "card_bg": "#0a0a0a", "card_border": "#ffffff",
                "banner_bg": "#333300", "banner_border": "#ffff00",
                "banner_fg": "#ffff66", "live_bg": "#000000",
                "live_border": "#ffff00",
            })
        else:
            c.update({
                "title": "#ffffff", "muted": "#8a8a8a", "warn": "#e2c56b",
                "error": "#f48771", "live_tag": "#7dd3fc", "live_fg": "#cfe8ff",
                "file": "#9cdcfe", "card_bg": "#252526", "card_border": "#2d2d2d",
                "banner_bg": "#3d3417", "banner_border": "#c9a227",
                "banner_fg": "#ffe8a3", "live_bg": "#142233",
                "live_border": "#24405d",
            })
        return c

    def _banner_qss(self) -> str:
        c = self._ui_colors()
        return (f"QFrame#alignmentBanner {{ background:{c['banner_bg']}; "
                f"border:1px solid {c['banner_border']}; border-radius:4px; }} "
                f"QFrame#alignmentBanner QLabel {{ color:{c['banner_fg']}; }}")

    def _live_card_qss(self) -> str:
        c = self._ui_colors()
        return (f"QFrame#liveStatusCard {{ background-color:{c['live_bg']}; "
                f"border:1px solid {c['live_border']}; border-radius:6px; }} "
                f"QFrame#liveStatusCard QLabel {{ color:{c['live_fg']}; }}")

    def _question_card_qss(self) -> str:
        c = self._ui_colors()
        return (f"QFrame#questionCard {{ background-color:{c['card_bg']}; "
                f"border:1px solid {c['card_border']}; border-radius:6px; }}")

    def _log_placeholder_html(self) -> str:
        c = self._ui_colors()
        return (f'<div style="font-family:Segoe UI; color:{c["muted"]}; padding:24px;">'
                f'<h2 style="color:{c["title"]};">Agent Log</h2>'
                '<p>No log loaded yet. When a run starts, every model thought, tool call, '
                'edit, gate, oracle check and repair is written here in full.</p></div>')

    def _docs_placeholder_html(self) -> str:
        c = self._ui_colors()
        return (f'<div style="font-family:Segoe UI; color:{c["muted"]}; padding:24px;">'
                f'<h2 style="color:{c["title"]};">Codebase documentation</h2>'
                '<p>Open this tab to auto-generate the documentation for the repository.</p></div>')

    def _apply_theme_styles(self) -> None:
        c = self._ui_colors()
        for frame, _lbl in getattr(self, "_alignment_banners", []):
            frame.setStyleSheet(self._banner_qss())
        for frame, val in ((getattr(self, "run_status_card", None), getattr(self, "run_activity_label", None)),
                           (getattr(self, "changes_status_card", None), getattr(self, "changes_live_label", None))):
            if frame is None:
                continue
            frame.setStyleSheet(self._live_card_qss())
            for lbl in frame.findChildren(QLabel):
                if "LIVE STATUS" in lbl.text():
                    lbl.setStyleSheet(
                        f"color:{c['live_tag']}; font-size:8pt; font-weight:700;")
            if val is not None:
                val.setStyleSheet(f"color:{c['live_fg']};")
        if hasattr(self, "questions_host"):
            for box in self.questions_host.findChildren(QFrame, "questionCard"):
                box.setStyleSheet(self._question_card_qss())
            for lbl in self.questions_host.findChildren(QLabel):
                if lbl.text().startswith("Why:"):
                    lbl.setStyleSheet(f"color:{c['muted']};")
        for lbl in self.findChildren(QLabel):
            role = lbl.property("theme_role")
            if not role:
                continue
            if role == "title":
                lbl.setStyleSheet(f"font-size:14pt; font-weight:600; color:{c['title']};")
            elif role == "muted":
                lbl.setStyleSheet(f"color:{c['muted']};")
            elif role == "muted_small":
                lbl.setStyleSheet(f"color:{c['muted']}; font-size:8.5pt;")
            elif role == "warn":
                lbl.setStyleSheet(f"font-weight:bold; color:{c['warn']};")
            elif role == "error":
                lbl.setStyleSheet(f"color:{c['error']};")
        if hasattr(self, "agent_log_status"):
            self.agent_log_status.setStyleSheet(f"color:{c['muted']};")
        if hasattr(self, "docs_stats"):
            self.docs_stats.setStyleSheet(f"color:{c['muted']};")
        if hasattr(self, "align_path_label"):
            self.align_path_label.setStyleSheet(f"color:{c['muted']}; font-size:8.5pt;")
        if hasattr(self, "align_status"):
            self.align_status.setStyleSheet(f"font-weight: bold; color:{c['warn']};")
        if hasattr(self, "input_warn"):
            self.input_warn.setStyleSheet(f"color: {c['error']};")
        if hasattr(self, "file_view_label"):
            self.file_view_label.setStyleSheet(
                f"color:{c['file']}; font-family:Consolas; font-size:9pt; padding:6px 8px; "
                f"background:{c['card_bg']}; border:1px solid {c['border']}; border-bottom:none;")
        if hasattr(self, "planned_status"):
            self.planned_status.setStyleSheet(
                f"color:{c['muted']}; font-family:Consolas; font-size:8.5pt; padding:2px 2px;")
        if hasattr(self, "editor_status"):
            self.editor_status.setStyleSheet(
                f"color:{c['muted']}; font-family:Consolas; font-size:8.5pt; padding:1px 4px;")
        if hasattr(self, "docs_view"):
            self.docs_view.setStyleSheet(
                f"background-color:{c['bg']}; color:{c['text']}; "
                f"border:1px solid {c['border']}; border-radius:4px;")
        if hasattr(self, "agent_log_detail"):
            self.agent_log_detail.setStyleSheet(
                f"background-color:{c['bg']}; color:{c['text']}; "
                f"border:1px solid {c['border']}; border-radius:4px;")

    def _apply_editor_preferences(self) -> None:
        p = self._prefs
        colors = gt.editor_colors(p.get("theme", "dark"))
        specs = [
            ("planned_edit", True),
            ("input_preview", bool(p.get("wrap_model_input", True))),
            ("file_view", bool(p.get("wrap_file_viewer", False))),
            ("cmd_preview", False),
            ("result_view", bool(p.get("wrap_model_input", True))),
            ("activity_view", False),
        ]
        for attr, wrap in specs:
            ed = getattr(self, attr, None)
            if ed is None:
                continue
            try:
                ed.apply_appearance(
                    font_size=int(p.get("code_font_size", 10)),
                    show_line_numbers=bool(p.get("show_line_numbers", True)),
                    tab_size=int(p.get("tab_size", 4)),
                    wrap=wrap,
                    gutter_bg=colors["gutter_bg"],
                    gutter_fg=colors["gutter_fg"],
                    gutter_fg_current=colors["gutter_fg_current"],
                    line_sep=colors["line_sep"],
                    current_line_bg=colors["current_line_bg"])
            except Exception:
                pass

    def _set_question_panel_area(self, area: str) -> None:
        area = str(area or "right").lower()
        if area not in gp.PANEL_AREAS:
            area = "right"
        self._question_panel_area = area
        if not hasattr(self, "question_dock"):
            return
        target = {"right": Qt.RightDockWidgetArea, "left": Qt.LeftDockWidgetArea,
                  "bottom": Qt.BottomDockWidgetArea}[area]
        current = self.dockWidgetArea(self.question_dock)
        if current == target:
            return
        visible = self.question_dock.isVisible()
        self.removeDockWidget(self.question_dock)
        self.addDockWidget(target, self.question_dock)
        if visible:
            self.question_dock.show()

    def apply_preferences(self, prefs: dict, save: bool = False) -> None:
        new = gp.sanitize(prefs)
        self._prefs = new
        self._theme = new["theme"]
        gt.apply_theme(QApplication.instance(), new["theme"], new["ui_font_size"])
        for attr in ("planned_highlighter", "input_highlighter", "file_highlighter"):
            hl = getattr(self, attr, None)
            if hl is not None:
                hl.set_theme(new["theme"])
        self._apply_editor_preferences()
        self._apply_theme_styles()
        self._set_question_panel_area(new.get("question_panel_area", "right"))
        if new.get("auto_open_questions", True) and self.pending_questions:
            self._show_questions_panel()
        self._filter_flags()
        # refresh themed HTML pages currently visible
        if hasattr(self, "docs_view"):
            if self._docs_data is not None:
                item = self._docs_current_item
                if item is not None:
                    self._on_docs_selected(item, None)
                elif self._docs_current_module:
                    self._render_current_docs()
                else:
                    self.docs_view.setHtml(self._docs_placeholder_html())
            else:
                self.docs_view.setHtml(self._docs_placeholder_html())
        if hasattr(self, "agent_log_detail"):
            if self._agent_log_selected_seq is not None:
                e = next((x for x in self._agent_log_entries
                          if x.get("seq") == self._agent_log_selected_seq), None)
                if e is not None:
                    self._show_agent_log_entry(e)
                else:
                    self._show_agent_log_placeholder()
            elif not self._agent_log_entries:
                self._show_agent_log_placeholder()
        if save:
            gp.save(self._prefs_path, new)
        if hasattr(self, "sb_left"):
            self.sb_left.setText(
                f"Preferences applied \u00b7 theme={new['theme']} \u00b7 "
                f"ui={new['ui_font_size']}pt \u00b7 code={new['code_font_size']}pt")

    def _render_current_docs(self) -> None:
        if not hasattr(self, "docs_view") or not self._docs_data:
            return
        path = self._docs_current_module
        mod = getattr(self, "_docs_modules_by_path", {}).get(path)
        if mod is None:
            return
        try:
            if self._docs_current_symbol:
                frag = db.render_qt_symbol_html(mod, self._docs_current_symbol,
                                                theme=self._theme)
            else:
                frag = db.render_qt_module_html(mod, theme=self._theme)
        except Exception as exc:
            c = self._ui_colors()
            frag = (f'<p style="color:{c["error"]};">Could not render documentation: '
                    f'{html.escape(str(exc))}</p>')
        self.docs_view.setHtml(frag)

    def _save_prefs(self) -> None:
        gp.save(self._prefs_path, self._prefs)

    def open_preferences(self) -> None:
        dlg = PreferencesDialog(self, self._prefs)
        if dlg.exec() == QDialog.Accepted:
            self.apply_preferences(dlg.preferences(),
                                   save=(self._prefs_explicit or self._persist_prefs))

    def _set_theme(self, theme: str) -> None:
        prefs = dict(self._prefs)
        prefs["theme"] = theme
        self.apply_preferences(prefs, save=(self._prefs_explicit or self._persist_prefs))

    def _bump_code_font(self, delta: int) -> None:
        prefs = dict(self._prefs)
        prefs["code_font_size"] = max(8, min(20, int(prefs.get("code_font_size", 10)) + delta))
        self.apply_preferences(prefs, save=(self._prefs_explicit or self._persist_prefs))

    def _build_menu_bar(self) -> None:
        mb = self.menuBar()
        self._menu_actions = {}

        def add(menu, key, text, slot, shortcut=None, tip=None):
            act = QAction(text, self)
            if shortcut:
                act.setShortcut(shortcut)
            if tip:
                act.setToolTip(tip)
                act.setStatusTip(tip)
            act.triggered.connect(lambda _checked=False, s=slot: s())
            menu.addAction(act)
            self._menu_actions[key] = act
            return act

        file_menu = mb.addMenu("&File")
        add(file_menu, "preferences", "Preferences\u2026", self.open_preferences, "Ctrl+,",
            "Customise theme, fonts, editor behaviour and layout")
        add(file_menu, "quick_actions", "Command Palette\u2026", self.open_palette, "Ctrl+K")
        file_menu.addSeparator()
        add(file_menu, "load_preset", "Load preset\u2026", self.load_preset)
        add(file_menu, "save_preset", "Save preset\u2026", self.save_preset)
        add(file_menu, "reset_defaults", "Reset defaults", self.reset_defaults)
        file_menu.addSeparator()
        add(file_menu, "exit", "Exit", self.close, "Ctrl+Q")

        run_menu = mb.addMenu("&Run")
        add(run_menu, "launch", "Launch run", self.start_run, "F5")
        add(run_menu, "stop", "Stop / Cancel", self.stop_run, "Shift+F5")
        run_menu.addSeparator()
        add(run_menu, "copy_command", "Copy command", self._copy_command)
        add(run_menu, "copy_input", "Copy full input", self._copy_input)

        view_menu = mb.addMenu("&View")
        add(view_menu, "show_questions", "Show Questions Panel", self._show_questions_panel)
        add(view_menu, "alignment_feed", "Open Alignment Feed",
            lambda: self.tabs.setCurrentIndex(self._align_tab_idx))
        view_menu.addSeparator()
        for theme in gp.THEMES:
            add(view_menu, f"theme_{theme}", f"{gp.THEME_LABELS.get(theme, theme)} theme",
                lambda t=theme: self._set_theme(t))
        view_menu.addSeparator()
        add(view_menu, "font_bigger", "Increase Code Font", lambda: self._bump_code_font(1),
            "Ctrl+=")
        add(view_menu, "font_smaller", "Decrease Code Font", lambda: self._bump_code_font(-1),
            "Ctrl+-")

        go_menu = mb.addMenu("&Go")
        for i in range(self.tabs.count()):
            name = self.tabs.tabText(i)
            add(go_menu, f"tab_{i}", f"Go to {name}",
                lambda idx=i: self.tabs.setCurrentIndex(idx), f"Ctrl+{i + 1}")

        tools_menu = mb.addMenu("&Tools")
        add(tools_menu, "refresh_input", "Refresh input preview", self.refresh_input_preview)
        add(tools_menu, "refresh_docs", "Refresh docs", lambda: self._refresh_docs(force=True))
        add(tools_menu, "open_docs_site", "Open docs website", self._open_docs_site)
        add(tools_menu, "open_api_reference", "Open API reference", self._open_docs_markdown)
        tools_menu.addSeparator()
        add(tools_menu, "copy_log", "Copy agent log", self._copy_agent_log)
        add(tools_menu, "export_log", "Export agent log\u2026", self._export_agent_log)
        add(tools_menu, "insert_outline", "Insert planned-changes outline",
            self._insert_plan_outline)
        add(tools_menu, "preview_plan", "Preview plan in input", self._preview_plan_in_input)

        help_menu = mb.addMenu("&Help")
        add(help_menu, "about", "About Long-Scope Harness",
            lambda: QMessageBox.about(
                self, "Long-Scope Harness",
                "Qt6 control surface for local coding-agent runs.\n"
                "Ctrl+K: command palette \u00b7 Ctrl+,: preferences"))

    def _palette_commands(self) -> list[dict]:
        cmds: list[dict] = []

        def add(title, category, cb, shortcut="", tooltip=""):
            cmds.append({"title": title, "category": category, "callback": cb,
                         "shortcut": shortcut, "tooltip": tooltip or title})

        for i in range(self.tabs.count()):
            name = self.tabs.tabText(i)
            add(f"Go to {name}", "Navigate",
                lambda idx=i: self.tabs.setCurrentIndex(idx), f"Ctrl+{i + 1}")
        add("Open Preferences\u2026", "Appearance", self.open_preferences, "Ctrl+,")
        add("Show Questions Panel", "Alignment", self._show_questions_panel)
        add("Open Alignment Feed", "Alignment", self._open_alignment_feed)
        add("Theme: Dark", "Appearance", lambda: self._set_theme("dark"))
        add("Theme: Light", "Appearance", lambda: self._set_theme("light"))
        add("Theme: High contrast", "Appearance", lambda: self._set_theme("contrast"))
        add("Increase code font", "Appearance", lambda: self._bump_code_font(1), "Ctrl+=")
        add("Decrease code font", "Appearance", lambda: self._bump_code_font(-1), "Ctrl+-")
        add("Launch run", "Run", self.start_run, "F5")
        add("Stop / cancel run", "Run", self.stop_run, "Shift+F5")
        add("Copy launch command", "Run", self._copy_command)
        add("Copy full model input", "Run", self._copy_input)
        add("Insert planned-changes outline", "Planning", self._insert_plan_outline)
        add("Preview plan in input", "Planning", self._preview_plan_in_input)
        add("Save planned changes now", "Planning", self._save_planned)
        add("Refresh input preview", "Input", self.refresh_input_preview)
        add("Refresh codebase documentation", "Documentation",
            lambda: self._refresh_docs(force=True))
        add("Open docs website", "Documentation", self._open_docs_site)
        add("Open API reference", "Documentation", self._open_docs_markdown)
        add("Copy agent log", "Agent Log", self._copy_agent_log)
        add("Export agent log\u2026", "Agent Log", self._export_agent_log)
        add("Reset defaults", "Configuration", self.reset_defaults)
        add("Load preset\u2026", "Configuration", self.load_preset)
        add("Save preset\u2026", "Configuration", self.save_preset)
        return cmds

    def open_palette(self) -> None:
        dlg = CommandPalette(self)
        dlg.set_commands(self._palette_commands())
        self._palette_dialog = dlg
        self.palette_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        dlg.palette_search.setFocus()

    def _make_live_status_card(self) -> tuple[QFrame, QLabel]:
        frame = QFrame()
        frame.setObjectName("liveStatusCard")
        frame.setStyleSheet(
            "QFrame#liveStatusCard { background-color:#142233; border:1px solid #24405d; "
            "border-radius:6px; } QFrame#liveStatusCard QLabel { color:#cfe8ff; }")
        lay = QHBoxLayout(frame)
        lay.setContentsMargins(10, 6, 10, 6)
        tag = QLabel("\u25cf  LIVE STATUS")
        tag.setStyleSheet("color:#7dd3fc; font-size:8pt; font-weight:700;")
        val = QLabel("")
        val.setWordWrap(True)
        val.setStyleSheet("color:#cfe8ff;")
        lay.addWidget(tag)
        lay.addWidget(val, 1)
        return frame, val

    def _set_live_status(self, text: str) -> None:
        self._live_status_text = str(text or "")
        self._render_live_status()

    def _render_live_status(self) -> None:
        text = self._live_status_text
        if self.running and self.launch_time:
            text += f"  \u00b7  elapsed {int(max(0, time.time() - self.launch_time))}s"
        for attr in ("run_activity_label", "changes_live_label"):
            lbl = getattr(self, attr, None)
            if lbl is not None:
                lbl.setText(text)

    def _update_tab_status(self, idx: int) -> None:
        if hasattr(self, "sb_tab") and hasattr(self, "tabs"):
            name = self.tabs.tabText(idx) if 0 <= idx < self.tabs.count() else ""
            self.sb_tab.setText(name)

    def _on_tab_changed(self, idx: int) -> None:
        self._update_tab_status(idx)
        if hasattr(self, "_log_tab_idx") and idx == self._log_tab_idx:
            self.refresh_agent_log()
        if hasattr(self, "_align_tab_idx") and idx == self._align_tab_idx and self.pending_questions:
            self._show_questions_panel()
        if hasattr(self, "_docs_tab_idx") and idx == self._docs_tab_idx:
            self._ensure_docs()

    def _make_control(self, field: dict) -> tuple[QWidget, QWidget]:
        key = field["key"]
        kind = field["kind"]
        val = self.cfg.get(key, field.get("default"))
        if kind == "bool":
            w = QCheckBox()
            w.setChecked(bool(val))
            w.toggled.connect(lambda v, k=key: self._on_widget_changed(k))
            w.setToolTip(field.get("tip", ""))
            return w, w
        if kind == "int":
            w = QSpinBox()
            w.setRange(int(field.get("min", -1000000)), int(field.get("max", 100000000)))
            w.setValue(int(val))
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda v, k=key: self._on_widget_changed(k))
            w.setToolTip(field.get("tip", ""))
            return w, w
        if kind == "float":
            w = QDoubleSpinBox()
            w.setDecimals(3)
            w.setRange(float(field.get("min", -1e6)), float(field.get("max", 1e6)))
            w.setSingleStep(float(field.get("step", 0.1)))
            w.setValue(float(val))
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda v, k=key: self._on_widget_changed(k))
            w.setToolTip(field.get("tip", ""))
            return w, w
        if kind == "choice":
            w = QComboBox()
            choices = field.get("choices") or []
            if str(val) not in [str(c) for c in choices]:
                w.addItem(str(val), str(val))
            for c in choices:
                label = "(inherit KV)" if c == "" else str(c)
                w.addItem(label, str(c))
            idx = w.findData(str(val))
            if idx >= 0:
                w.setCurrentIndex(idx)
            w.currentIndexChanged.connect(lambda i, k=key: self._on_widget_changed(k))
            w.setToolTip(field.get("tip", ""))
            return w, w
        edit = QLineEdit(str(val))
        edit.textChanged.connect(lambda t, k=key: self._on_widget_changed(k))
        edit.setToolTip(field.get("tip", ""))
        browse = field.get("browse")
        if browse:
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(edit, 1)
            btn = QPushButton("…")
            btn.setFixedWidth(32)
            btn.setToolTip("Browse")
            btn.clicked.connect(lambda _=False, k=key, mode=browse: self._browse_field(k, mode))
            h.addWidget(btn)
            return row, edit
        return edit, edit

    def _build_group(self, group_key: str) -> QGroupBox:
        box = QGroupBox(gc.GROUP_TITLES[group_key])
        form = QFormLayout(box)
        for field in gc.FIELDS:
            if field["group"] != group_key:
                continue
            container, widget = self._make_control(field)
            self.widgets[field["key"]] = widget
            widget.setObjectName(field["key"])
            form.addRow(field["label"], container)
            if group_key in ("server", "planner", "harness", "sampling"):
                lbl = form.labelForField(container)
                self._flag_rows.append((field["key"], box, lbl, container))
        return box

    def _make_alignment_banner(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("alignmentBanner")
        frame.setStyleSheet(
            "QFrame#alignmentBanner { background: #3d3417; border: 1px solid #c9a227; "
            "border-radius: 4px; } QFrame#alignmentBanner QLabel { color: #ffe8a3; }")
        h = QHBoxLayout(frame)
        h.setContentsMargins(10, 6, 10, 6)
        lbl = QLabel("")
        lbl.setWordWrap(True)
        btn = QPushButton("Focus Questions Panel \u2192")
        btn.setToolTip("Show and focus the side panel with the pending alignment questions")
        btn.clicked.connect(self._go_to_alignment)
        h.addWidget(lbl, 1)
        h.addWidget(btn)
        frame.setVisible(False)
        self._alignment_banners.append((frame, lbl))
        return frame

    def _show_questions_panel(self) -> None:
        if not hasattr(self, "question_dock"):
            return
        self.question_dock.show()
        self.question_dock.raise_()
        try:
            self.resizeDocks([self.question_dock], [460], Qt.Horizontal)
        except Exception:
            pass
        QTimer.singleShot(0, self._fit_question_heights)
        if getattr(self, "question_edits", None):
            first = next(iter(self.question_edits.values()), None)
            if first is not None:
                first.setFocus()

    def _open_alignment_feed(self) -> None:
        if hasattr(self, "tabs"):
            self.tabs.setCurrentIndex(self._align_tab_idx)
            if self.pending_questions:
                self._show_questions_panel()

    def _go_to_alignment(self) -> None:
        """Focus the side-panel questions if pending, else open the feed tab."""
        if self.pending_questions and hasattr(self, "question_dock"):
            self._show_questions_panel()
            return
        if not hasattr(self, "tabs"):
            return
        self.tabs.setCurrentIndex(self._align_tab_idx)

    def _build_run_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.run_alignment_banner = self._make_alignment_banner()
        lay.addWidget(self.run_alignment_banner)
        self.run_status_card, self.run_activity_label = self._make_live_status_card()
        lay.addWidget(self.run_status_card)
        top = QHBoxLayout()
        for text, slot in (("Reset defaults", self.reset_defaults),
                           ("Load preset…", self.load_preset),
                           ("Save preset…", self.save_preset)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            top.addWidget(b)
        top.addStretch(1)
        self.quick_actions_btn = QPushButton("\u2318 Quick actions")
        self.quick_actions_btn.setToolTip("Open the command palette (Ctrl+K)")
        self.quick_actions_btn.clicked.connect(self.open_palette)
        top.addWidget(self.quick_actions_btn)
        self.prefs_btn = QPushButton("\u2699 Preferences…")
        self.prefs_btn.setToolTip("Customise theme, fonts, editor behaviour and questions panel (Ctrl+,)")
        self.prefs_btn.clicked.connect(self.open_preferences)
        top.addWidget(self.prefs_btn)
        lay.addLayout(top)
        lay.addWidget(self._build_group("run"))

        box = QGroupBox("Command & environment preview")
        bl = QVBoxLayout(box)
        self.cmd_preview = ge.CodeEditor(read_only=True, wrap=False)
        bl.addWidget(self.cmd_preview)
        row = QHBoxLayout()
        copy_btn = QPushButton("Copy command")
        copy_btn.clicked.connect(self._copy_command)
        row.addWidget(copy_btn)
        row.addStretch(1)
        bl.addLayout(row)
        lay.addWidget(box, 1)

        lrow = QHBoxLayout()
        self.launch_btn = QPushButton("\u25b6  Launch run")
        self.launch_btn.setProperty("primary", True)
        self.launch_btn.setDefault(True)
        self.launch_btn.clicked.connect(self.start_run)
        self.stop_btn = QPushButton("\u25a0  Stop / Cancel")
        self.stop_btn.setProperty("danger", True)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_run)
        self.status_label = QLabel("Idle")
        lrow.addWidget(self.launch_btn)
        lrow.addWidget(self.stop_btn)
        lrow.addWidget(self.status_label, 1)
        lay.addLayout(lrow)
        return w

    def _build_flags_tab(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)
        bar = QHBoxLayout()
        self.flags_search = QLineEdit()
        self.flags_search.setPlaceholderText(
            "Filter flags by name, env var or tooltip\u2026")
        self.flags_search.setClearButtonEnabled(True)
        self.flags_search.textChanged.connect(lambda _t: self._filter_flags())
        bar.addWidget(self.flags_search, 1)
        self.flags_modified_only = QCheckBox("Modified only")
        self.flags_modified_only.setToolTip("Show only flags whose value differs from the default")
        self.flags_modified_only.toggled.connect(lambda _v: self._filter_flags())
        bar.addWidget(self.flags_modified_only)
        self.flags_count = QLabel("")
        self.flags_count.setProperty("theme_role", "muted")
        bar.addWidget(self.flags_count)
        outer.addLayout(bar)
        self.flags_scroll = QScrollArea()
        self.flags_scroll.setWidgetResizable(True)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        for group in ("server", "planner", "harness", "sampling"):
            box = self._build_group(group)
            self._flag_groups[group] = box
            lay.addWidget(box)
        lay.addStretch(1)
        self.flags_scroll.setWidget(inner)
        outer.addWidget(self.flags_scroll, 1)
        return w

    def _filter_flags(self) -> None:
        if not hasattr(self, "flags_search") or not self._flag_rows:
            return
        q = self.flags_search.text().strip().lower()
        words = [w for w in q.split() if w]
        modified_only = self.flags_modified_only.isChecked()
        c = self._ui_colors()
        shown = 0
        modified_count = 0
        group_visible = {g: False for g in self._flag_groups}
        for key, box, lbl, container in self._flag_rows:
            field = gc.FIELDS_BY_KEY[key]
            try:
                val = self._widget_value(key)
            except Exception:
                val = self.cfg.get(key)
            default = field.get("default")
            if isinstance(default, bool) or not isinstance(default, (int, float)):
                modified = val != default
            else:
                try:
                    modified = abs(float(val) - float(default)) > 1e-9
                except (TypeError, ValueError):
                    modified = val != default
            if modified:
                modified_count += 1
            hay = (key + " " + str(field.get("label", "")) + " " +
                   str(field.get("tip", ""))).lower()
            match = (not words or all(w in hay for w in words)) and (
                not modified_only or modified)
            container.setVisible(match)
            if lbl is not None:
                lbl.setVisible(match)
                lbl.setStyleSheet(f"color:{c['warn']}; font-weight:600;" if modified else "")
            if match:
                shown += 1
                group_visible[field["group"]] = True
        for gk, box in self._flag_groups.items():
            box.setVisible(group_visible.get(gk, False))
        total = len(self._flag_rows)
        self.flags_count.setText(
            f"{shown} / {total} flags shown \u00b7 {modified_count} modified")

    def _build_planned_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        info = QLabel(
            "Describe the planned changes in your own words. This text is injected into the "
            "design stages (D1-D3, alignment, repair) and every executor/planner prompt as "
            "USER PLANNED CHANGES (human guidance; follow unless tests contradict).")
        info.setWordWrap(True)
        lay.addWidget(info)
        row = QHBoxLayout()
        row.addWidget(QLabel("File"))
        container, widget = self._make_control(gc.FIELDS_BY_KEY["planned_changes_file"])
        self.widgets["planned_changes_file"] = widget
        row.addWidget(container, 1)
        save_btn = QPushButton("Save now")
        save_btn.clicked.connect(self._save_planned)
        row.addWidget(save_btn)
        tpl_btn = QPushButton("Insert outline")
        tpl_btn.clicked.connect(self._insert_plan_outline)
        row.addWidget(tpl_btn)
        self.plan_preview_btn = QPushButton("Preview in input \u2192")
        self.plan_preview_btn.setToolTip(
            "Show how this text appears in the Design/Executor model input preview")
        self.plan_preview_btn.clicked.connect(self._preview_plan_in_input)
        row.addWidget(self.plan_preview_btn)
        self.planned_count = QLabel("0 chars")
        row.addWidget(self.planned_count)
        lay.addLayout(row)
        self.planned_edit = ge.CodeEditor(wrap=True, read_only=False)
        self.planned_edit.setToolTip(gc.FIELDS_BY_KEY["planned_changes"].get("tip", ""))
        self.planned_edit.setPlaceholderText(
            "Goal:\nFiles / area to change:\nConstraints and non-goals:\nEdge cases:\n"
            "Acceptance / how I will check:")
        self.planned_edit.setTabChangesFocus(True)
        self.widgets["planned_changes"] = self.planned_edit
        self.planned_edit.textChanged.connect(lambda: self._on_widget_changed("planned_changes"))
        self.planned_edit.cursorPositionChanged.connect(self._update_planned_status)
        lay.addWidget(self.planned_edit, 1)
        self.planned_status = QLabel("Ln 1, Col 1 \u00b7 0 lines \u00b7 Markdown")
        self.planned_status.setStyleSheet(
            "color:#8a8a8a; font-family:Consolas; font-size:8.5pt; padding:2px 2px;")
        lay.addWidget(self.planned_status)
        self.planned_highlighter = CodeHighlighter(self.planned_edit.document(), dark=_is_dark())
        self.planned_highlighter.set_spans(gh.markdown_spans(""))
        self._update_planned_status()
        return w

    def _build_input_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        split = QSplitter(Qt.Horizontal)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.file_filter = QLineEdit()
        self.file_filter.setPlaceholderText("Filter files/folders…")
        self.file_filter.textChanged.connect(self._filter_files)
        ll.addWidget(self.file_filter)
        lrow = QHBoxLayout()
        all_btn = QPushButton("Include all")
        all_btn.clicked.connect(lambda: self._set_all_extra(True))
        clear_btn = QPushButton("Clear extra")
        clear_btn.clicked.connect(lambda: self._set_all_extra(False))
        lrow.addWidget(all_btn)
        lrow.addWidget(clear_btn)
        ll.addLayout(lrow)
        self.file_tree = QTreeWidget()
        self.file_tree.setHeaderHidden(True)
        self.file_tree.setColumnCount(1)
        self.file_tree.setIndentation(14)
        self.file_tree.setIconSize(QSize(16, 16))
        self.file_tree.setUniformRowHeights(True)
        self.file_tree.setAnimated(True)
        self.file_tree.itemChanged.connect(self._file_tree_changed)
        self.file_tree.currentItemChanged.connect(self._file_tree_selected)
        ll.addWidget(self.file_tree, 1)
        hint = QLabel("Folders collapse/expand. Check extra files to pack them into the cached "
                      "model input; required files and visible tests are always included.")
        hint.setWordWrap(True)
        ll.addWidget(hint)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        prow = QHBoxLayout()
        prow.addWidget(QLabel("Preview"))
        self.preview_view = QComboBox()
        self.preview_view.addItem("Executor phase prompt", "executor")
        self.preview_view.addItem("Design D1 prompt", "design")
        self.preview_view.addItem("Raw input files", "files")
        if str(self.cfg.get("protocol")) == "design":
            self.preview_view.setCurrentIndex(1)
        self.preview_view.currentIndexChanged.connect(lambda _i: self.refresh_input_preview())
        prow.addWidget(self.preview_view, 1)
        for text, slot in (("Refresh", self.refresh_input_preview),
                           ("Copy full input", self._copy_input),
                           ("Save preview…", self._save_input_preview)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            prow.addWidget(b)
        rl.addLayout(prow)
        self.input_stats = QLabel("—")
        rl.addWidget(self.input_stats)
        self.ctx_bar = QProgressBar()
        self.ctx_bar.setRange(0, 100)
        rl.addWidget(self.ctx_bar)
        self.input_warn = QLabel("")
        self.input_warn.setWordWrap(True)
        self.input_warn.setStyleSheet("color: #f48771;")
        rl.addWidget(self.input_warn)

        self.input_view_tabs = QTabWidget()
        # full model input (syntax highlighted)
        tab_input = QWidget()
        til = QVBoxLayout(tab_input)
        til.setContentsMargins(0, 0, 0, 0)
        self.input_preview = ge.CodeEditor(read_only=True, wrap=True)
        self.input_highlighter = CodeHighlighter(self.input_preview.document(), dark=_is_dark())
        til.addWidget(self.input_preview)
        self.input_view_tabs.addTab(tab_input, "Model input (highlighted)")
        # selected file viewer (syntax highlighted)
        tab_file = QWidget()
        tfl = QVBoxLayout(tab_file)
        tfl.setContentsMargins(0, 0, 0, 0)
        self.file_view_label = QLabel("Select a file in the tree to view it with syntax highlighting")
        self.file_view_label.setStyleSheet(
            "color:#9cdcfe; font-family:Consolas; font-size:9pt; padding:6px 8px; "
            "background:#252526; border:1px solid #2d2d2d; border-bottom:none;")
        tfl.addWidget(self.file_view_label)
        self.file_view = ge.CodeEditor(read_only=True, wrap=False)
        self.file_view.cursorPositionChanged.connect(self._update_file_status)
        self.file_highlighter = CodeHighlighter(self.file_view.document(), dark=_is_dark())
        tfl.addWidget(self.file_view)
        self.editor_status = QLabel("Ln 1, Col 1")
        self.editor_status.setStyleSheet(
            "color:#8a8a8a; font-family:Consolas; font-size:8.5pt; padding:1px 4px;")
        tfl.addWidget(self.editor_status)
        self.input_view_tabs.addTab(tab_file, "Selected file")
        rl.addWidget(self.input_view_tabs, 1)

        split.addWidget(right)
        split.setSizes([330, 1030])
        lay.addWidget(split)
        self.input_info: dict | None = None
        return w

    # ------------------------------------------------------------------
    # Agent Log tab: complete thoughts / actions transcript
    # ------------------------------------------------------------------
    def _build_agent_log_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        head = QHBoxLayout()
        title = QLabel("Agent Log")
        title.setStyleSheet("font-size:14pt; font-weight:600; color:#ffffff;")
        title.setProperty("theme_role", "title")
        head.addWidget(title)
        self.agent_log_status = QLabel(
            "No agent log yet \u2014 launch a run to record agent thoughts and actions.")
        self.agent_log_status.setStyleSheet("color:#8a8a8a;")
        head.addWidget(self.agent_log_status, 1)
        self.agent_log_refresh_btn = QPushButton("\u21bb  Refresh")
        self.agent_log_refresh_btn.setToolTip("Re-read the live agent log file")
        self.agent_log_refresh_btn.clicked.connect(lambda: self.refresh_agent_log(force=True))
        head.addWidget(self.agent_log_refresh_btn)
        self.agent_log_copy_btn = QPushButton("Copy full log")
        self.agent_log_copy_btn.setToolTip("Copy every thought and action entry as plain text")
        self.agent_log_copy_btn.clicked.connect(self._copy_agent_log)
        head.addWidget(self.agent_log_copy_btn)
        self.agent_log_export_btn = QPushButton("Export Markdown\u2026")
        self.agent_log_export_btn.setToolTip("Save the complete transcript as a Markdown file")
        self.agent_log_export_btn.clicked.connect(self._export_agent_log)
        head.addWidget(self.agent_log_export_btn)
        lay.addLayout(head)

        row = QHBoxLayout()
        self.agent_log_filter = QLineEdit()
        self.agent_log_filter.setPlaceholderText(
            "Search titles, thoughts, actions, phases, file paths\u2026")
        self.agent_log_filter.textChanged.connect(self._on_agent_log_filter_changed)
        row.addWidget(self.agent_log_filter, 1)
        row.addWidget(QLabel("Role"))
        self.agent_log_role = QComboBox()
        for label, val in (("All roles", ""), ("planner", "planner"),
                           ("executor", "executor"), ("supervisor", "supervisor"),
                           ("designer", "designer"), ("validator", "validator"),
                           ("harness", "harness"), ("system", "system")):
            self.agent_log_role.addItem(label, val)
        self.agent_log_role.currentIndexChanged.connect(self._on_agent_log_filter_changed)
        row.addWidget(self.agent_log_role)
        row.addWidget(QLabel("Kind"))
        self.agent_log_kind = QComboBox()
        for label, val in (("All kinds", ""), ("thoughts", "thought"),
                           ("actions", "action"), ("system", "system"),
                           ("errors", "error")):
            self.agent_log_kind.addItem(label, val)
        self.agent_log_kind.currentIndexChanged.connect(self._on_agent_log_filter_changed)
        row.addWidget(self.agent_log_kind)
        self.agent_log_follow_cb = QCheckBox("Follow latest")
        self.agent_log_follow_cb.setChecked(True)
        self.agent_log_follow_cb.setToolTip(
            "Automatically select and scroll to new log entries; turning this off keeps your selected entry")
        self.agent_log_follow_cb.toggled.connect(self._on_agent_log_follow_toggled)
        row.addWidget(self.agent_log_follow_cb)
        lay.addLayout(row)

        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.agent_log_list = QListWidget()
        self.agent_log_list.setObjectName("agentLogList")
        self.agent_log_list.setUniformItemSizes(False)
        self.agent_log_list.currentItemChanged.connect(self._on_agent_log_selected)
        ll.addWidget(self.agent_log_list, 1)
        self.agent_log_counts = QLabel("0 entries")
        self.agent_log_counts.setStyleSheet("color:#8a8a8a; font-size:8.5pt;")
        self.agent_log_counts.setProperty("theme_role", "muted_small")
        ll.addWidget(self.agent_log_counts)
        hint = QLabel("Every planner/executor/supervisor thought and action is recorded to "
                      "<out>.agent_log.jsonl and <out>.agent_log.md.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8a8a8a; font-size:8.5pt;")
        hint.setProperty("theme_role", "muted_small")
        ll.addWidget(hint)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.agent_log_detail = QTextBrowser()
        self.agent_log_detail.setObjectName("agentLogDetail")
        self.agent_log_detail.setOpenExternalLinks(False)
        self.agent_log_detail.setHtml(self._log_placeholder_html())
        rl.addWidget(self.agent_log_detail, 1)
        split.addWidget(right)
        split.setSizes([500, 1100])
        lay.addWidget(split, 1)
        return w

    def _reset_agent_log_state(self) -> None:
        self._agent_log_entries = []
        self._agent_log_offset = 0
        self._agent_log_output = ""
        self._agent_log_selected_seq = None
        self._agent_log_follow = True
        if hasattr(self, "agent_log_list"):
            self.agent_log_list.blockSignals(True)
            self.agent_log_list.clear()
            self.agent_log_list.blockSignals(False)
        if hasattr(self, "agent_log_counts"):
            self.agent_log_counts.setText("0 entries")
        if hasattr(self, "agent_log_status"):
            self.agent_log_status.setText(
                "No agent log yet \u2014 launch a run to record agent thoughts and actions.")
        if hasattr(self, "agent_log_follow_cb"):
            self.agent_log_follow_cb.blockSignals(True)
            self.agent_log_follow_cb.setChecked(True)
            self.agent_log_follow_cb.blockSignals(False)

    def refresh_agent_log(self, force: bool = False) -> None:
        if not hasattr(self, "agent_log_list"):
            return
        self._config_from_widgets()
        jp = gc.agent_log_path(self.cfg)
        mp = gc.agent_log_md_path(self.cfg)
        if str(jp) != self._agent_log_output:
            self._agent_log_entries = []
            self._agent_log_offset = 0
            self._agent_log_selected_seq = None
            self._agent_log_follow = True
            self._agent_log_output = str(jp)
            if hasattr(self, "agent_log_follow_cb"):
                self.agent_log_follow_cb.blockSignals(True)
                self.agent_log_follow_cb.setChecked(True)
                self.agent_log_follow_cb.blockSignals(False)
        elif force:
            self._agent_log_entries = []
            self._agent_log_offset = 0
        self._agent_log_jsonl_path = jp
        self._agent_log_md_path = mp
        new_entries = 0
        if jp.exists():
            try:
                size = jp.stat().st_size
            except OSError:
                size = 0
            if size < self._agent_log_offset:
                self._agent_log_entries = []
                self._agent_log_offset = 0
            if size > self._agent_log_offset:
                try:
                    with open(jp, "r", encoding="utf-8", errors="replace") as fh:
                        fh.seek(self._agent_log_offset)
                        chunk = fh.read()
                        self._agent_log_offset = fh.tell()
                    for line in chunk.splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(entry, dict):
                            continue
                        if "seq" not in entry:
                            entry["seq"] = len(self._agent_log_entries) + 1
                        self._agent_log_entries.append(entry)
                        new_entries += 1
                except OSError:
                    pass
        self._rebuild_agent_log_list(new_entries=new_entries)

    def _filtered_agent_log_entries(self) -> list[dict]:
        q = (self.agent_log_filter.text() if hasattr(self, "agent_log_filter") else "").strip().lower()
        words = [w for w in q.split() if w]
        role = self.agent_log_role.currentData() if hasattr(self, "agent_log_role") else ""
        kind = self.agent_log_kind.currentData() if hasattr(self, "agent_log_kind") else ""
        out = []
        for e in self._agent_log_entries:
            if role and str(e.get("role") or "") != role:
                continue
            if kind and str(e.get("kind") or "") != kind:
                continue
            if words:
                hay = " ".join([
                    str(e.get("title") or ""), str(e.get("text") or ""),
                    str(e.get("role") or ""), str(e.get("kind") or ""),
                    str(e.get("phase") or ""),
                    json.dumps(e.get("data") or {}, default=str),
                ]).lower()
                if not all(w in hay for w in words):
                    continue
            out.append(e)
        return out

    def _rebuild_agent_log_list(self, new_entries: int = 0) -> None:
        if not hasattr(self, "agent_log_list"):
            return
        filtered = self._filtered_agent_log_entries()
        self.agent_log_list.blockSignals(True)
        self.agent_log_list.clear()
        seq_to_row = {}
        kind_icon = {
            "thought": ("T", "#d7ba7d"),
            "action": ("A", "#4fc1ff"),
            "system": ("S", "#9d9d9d"),
            "error": ("!", "#f48771"),
        }
        for row, e in enumerate(filtered):
            ts = time.strftime("%H:%M:%S", time.localtime(float(e.get("ts") or 0)))
            kind = str(e.get("kind") or "action")
            role = str(e.get("role") or "harness")
            phase = f" · P{e['phase']}" if e.get("phase") not in (None, "") else ""
            label = f"{ts}  {role:<10} {kind.upper():<6}{phase}  {e.get('title', '')}"
            item = QListWidgetItem(label)
            letter, color = kind_icon.get(kind, ("?", "#9d9d9d"))
            item.setIcon(self._glyph_icon(letter, color))
            item.setData(Qt.UserRole, e.get("seq"))
            preview = str(e.get("text") or "").replace("\n", " ")[:180]
            item.setToolTip(f"{e.get('title', '')}\n{preview}")
            self.agent_log_list.addItem(item)
            seq_to_row[e.get("seq")] = row
        chosen = None
        if filtered:
            if self._agent_log_follow:
                chosen = len(filtered) - 1
            elif self._agent_log_selected_seq in seq_to_row:
                chosen = seq_to_row[self._agent_log_selected_seq]
            elif self._agent_log_selected_seq is None:
                chosen = len(filtered) - 1 if self._agent_log_follow else None
        if chosen is not None:
            self.agent_log_list.setCurrentRow(chosen)
            seq = filtered[chosen].get("seq")
            self._agent_log_selected_seq = seq
        else:
            self._agent_log_selected_seq = None
        self.agent_log_list.blockSignals(False)
        if chosen is not None:
            self.agent_log_list.scrollToItem(self.agent_log_list.item(chosen))
            self._show_agent_log_entry(filtered[chosen])
        else:
            self._show_agent_log_placeholder()
        total = len(self._agent_log_entries)
        thoughts = sum(1 for e in self._agent_log_entries if e.get("kind") == "thought")
        actions = sum(1 for e in self._agent_log_entries if e.get("kind") == "action")
        self.agent_log_counts.setText(
            f"{len(filtered)} shown / {total} entries \u00b7 {thoughts} thoughts \u00b7 "
            f"{actions} actions")
        if total:
            latest = self._agent_log_entries[-1]
            self.agent_log_status.setText(
                f"{total} entries \u00b7 {thoughts} thoughts \u00b7 {actions} actions "
                f"\u00b7 latest: [{latest.get('role')}/{latest.get('kind')}] {latest.get('title')}")
        else:
            self.agent_log_status.setText(
                "No agent log yet \u2014 launch a run to record agent thoughts and actions.")
        if new_entries and self._agent_log_follow and filtered:
            # live status strip also gets a compact cue from the newest agent entry
            if not self.running:
                self._render_live_status()

    def _show_agent_log_placeholder(self) -> None:
        if hasattr(self, "agent_log_detail"):
            c = self._ui_colors()
            self.agent_log_detail.setHtml(
                f'<div style="font-family:Segoe UI; color:{c["muted"]}; padding:24px;">'
                f'<h2 style="color:{c["title"]};">Agent Log</h2>'
                '<p>No entries match the current filter, or no log has been recorded yet.</p></div>')

    def _show_agent_log_entry(self, e: dict) -> None:
        if not hasattr(self, "agent_log_detail"):
            return
        c = self._ui_colors()
        theme = gt.theme_name(self._theme)
        if theme == "light":
            role_colors = {"planner": "#8250df", "executor": "#116329",
                           "supervisor": "#9a6700", "designer": "#0550ae",
                           "validator": "#cf222e", "harness": "#57606a",
                           "system": "#57606a"}
            kind_colors = {"thought": "#9a6700", "action": "#0550ae",
                           "system": "#57606a", "error": "#cf222e"}
            pre_bg = "#f6f8fa"
            pre_fg = "#24292f"
        elif theme == "contrast":
            role_colors = {"planner": "#ffff66", "executor": "#66ff99",
                           "supervisor": "#ffff00", "designer": "#66ffff",
                           "validator": "#ff6600", "harness": "#ffffff",
                           "system": "#ffffff"}
            kind_colors = {"thought": "#ffff00", "action": "#66ffff",
                           "system": "#ffffff", "error": "#ff6600"}
            pre_bg = "#000000"
            pre_fg = "#ffffff"
        else:
            role_colors = {"planner": "#c586c0", "executor": "#4ec9b0",
                           "supervisor": "#dcdcaa", "designer": "#569cd6",
                           "validator": "#f48771", "harness": "#9d9d9d",
                           "system": "#9d9d9d"}
            kind_colors = {"thought": "#d7ba7d", "action": "#4fc1ff",
                           "system": "#9d9d9d", "error": "#f48771"}
            pre_bg = "#161616"
            pre_fg = "#d4d4d4"
        role = str(e.get("role") or "harness")
        kind = str(e.get("kind") or "action")
        rcol = role_colors.get(role, c["muted"])
        kcol = kind_colors.get(kind, c["muted"])
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(e.get("ts") or 0)))
        parts = [
            f'<div style="font-family:Segoe UI; color:{c["text"]}; background:{c["bg"]};">',
            f'<p style="font-size:13pt; font-weight:600; color:{c["title"]}; margin:0 0 4px 0;">'
            f'{html.escape(str(e.get("title") or ""))}</p>',
            f'<p style="margin:0 0 6px 0;">'
            f'<span style="color:{rcol}; font-family:Consolas; font-size:9pt; font-weight:700;">'
            f'{html.escape(role.upper())}</span> &nbsp;'
            f'<span style="color:{kcol}; font-family:Consolas; font-size:9pt; font-weight:700;">'
            f'{html.escape(kind.upper())}</span>'
            + (f' &nbsp; <span style="color:{c["muted"]}; font-size:9pt;">phase '
               f'{html.escape(str(e.get("phase")))}</span>' if e.get("phase") not in (None, "") else "")
            + f' &nbsp; <span style="color:{c["muted"]}; font-family:Consolas; font-size:8.5pt;">'
              f'#{html.escape(str(e.get("seq", "")))} \u00b7 {html.escape(ts)}</span></p>',
        ]
        text = str(e.get("text") or "")
        if text:
            parts.append(f'<p style="color:{c["muted"]}; font-size:8.5pt; margin:8px 0 2px 0;">FULL OUTPUT</p>')
            parts.append(
                f'<pre style="font-family:Consolas,monospace; font-size:9pt; color:{pre_fg}; '
                f'background-color:{pre_bg}; padding:8px;">' + html.escape(text) + '</pre>')
        data = e.get("data") or {}
        if data:
            parts.append(f'<p style="color:{c["muted"]}; font-size:8.5pt; margin:8px 0 2px 0;">METADATA</p>')
            parts.append(
                f'<pre style="font-family:Consolas,monospace; font-size:8.5pt; color:{pre_fg}; '
                f'background-color:{pre_bg}; padding:8px;">'
                + html.escape(json.dumps(data, indent=1, default=str, ensure_ascii=False)) + '</pre>')
        parts.append("</div>")
        self.agent_log_detail.setHtml("".join(parts))
        self.agent_log_detail.verticalScrollBar().setValue(0)

    def _on_agent_log_selected(self, current: QListWidgetItem | None,
                               previous: QListWidgetItem | None) -> None:
        if current is None:
            self._agent_log_selected_seq = None
            return
        seq = current.data(Qt.UserRole)
        self._agent_log_selected_seq = seq
        for row in range(self.agent_log_list.count()):
            it = self.agent_log_list.item(row)
            if it.data(Qt.UserRole) == seq:
                e = next((x for x in self._agent_log_entries if x.get("seq") == seq), None)
                if e is not None:
                    self._show_agent_log_entry(e)
                break
        filtered = self._filtered_agent_log_entries()
        if filtered and current is not self.agent_log_list.item(len(filtered) - 1):
            if self.agent_log_follow_cb.isChecked():
                self.agent_log_follow_cb.blockSignals(True)
                self.agent_log_follow_cb.setChecked(False)
                self.agent_log_follow_cb.blockSignals(False)
            self._agent_log_follow = False

    def _on_agent_log_filter_changed(self, *_args) -> None:
        if not hasattr(self, "agent_log_list"):
            return
        self._rebuild_agent_log_list()

    def _on_agent_log_follow_toggled(self, checked: bool) -> None:
        self._agent_log_follow = bool(checked)
        if checked and hasattr(self, "agent_log_list"):
            self._rebuild_agent_log_list()

    def _copy_agent_log(self) -> None:
        text = alog.render_text(self._agent_log_entries)
        QApplication.clipboard().setText(text)
        if hasattr(self, "sb_left"):
            self.sb_left.setText(f"Copied {len(self._agent_log_entries)} agent-log entries to clipboard")

    def _export_agent_log(self) -> None:
        self._config_from_widgets()
        default = str(gc.agent_log_md_path(self.cfg))
        path, _ = QFileDialog.getSaveFileName(self, "Export agent log Markdown", default,
                                              "Markdown (*.md);;All files (*)")
        if not path:
            return
        try:
            alog.write_markdown(path, self._agent_log_entries)
            if hasattr(self, "sb_left"):
                self.sb_left.setText(f"Exported agent log to {path}")
        except OSError as exc:
            QMessageBox.warning(self, "Agent log", f"Could not export log: {exc}")

    def _live_status_for_event(self, ev: dict) -> str | None:
        t = ev.get("event")
        if t == "run_start":
            return (f"Starting run \u00b7 task {ev.get('task')} \u00b7 mode {ev.get('mode')} "
                    f"\u00b7 protocol {ev.get('protocol')} \u00b7 planner {ev.get('planner', 'model')}")
        if t == "plan":
            return f"Plan ready \u00b7 {len(ev.get('phases') or [])} phase(s) \u00b7 {ev.get('source', '')}"
        if t == "design_start":
            return (f"Designing requirements \u2192 tests \u2192 phases "
                    f"({ev.get('clarifications', 0)} clarification(s))")
        if t == "design_stage":
            status = "\u2713" if ev.get("ok") else "\u2717"
            return f"Design stage {ev.get('stage')} {status} \u00b7 {ev.get('count', 0)} item(s)"
        if t == "alignment":
            return (f"Design supervisor: {ev.get('verdict')} \u00b7 {ev.get('issues', 0)} issue(s), "
                    f"{ev.get('questions', 0)} question(s)")
        if t == "clarifications":
            return f"Using {len(ev.get('items') or [])} resolved clarification(s)"
        if t == "questions":
            return (f"Waiting for your answers: {ev.get('count', 0)} question(s) "
                    f"\u2014 open Alignment Questions")
        if t == "alignment_wait":
            return f"Model paused waiting for live answers (timeout {ev.get('timeout_s', 0)}s)"
        if t == "alignment_answers":
            return f"Live answers received \u00b7 resuming design ({ev.get('ids')})"
        if t == "alignment_wait_timeout":
            return "Live answer wait timed out"
        if t == "survey_unknowns":
            unk = ev.get("unknowns") or []
            return (f"Phase {ev.get('phase')} executor survey \u00b7 {len(unk)} question(s)"
                    + (": " + " | ".join(str(u) for u in unk[:2]) if unk else ""))
        if t == "phase_start":
            return f"Phase {ev.get('phase')} started \u00b7 {ev.get('goal')}"
        if t == "phase_plan":
            return (f"Phase {ev.get('phase')} planner directives ready "
                    f"\u00b7 {len(ev.get('directives') or [])} directive(s)")
        if t == "edits":
            return (f"Phase {ev.get('phase')} edits applied={len(ev.get('applied') or [])} "
                    f"rejected={len(ev.get('rejected') or [])}")
        if t == "agent_test":
            r = ev.get("result") or {}
            return (f"Phase {ev.get('phase')} agent test \u00b7 written={r.get('written')} "
                    f"passed={r.get('passed_now')} discarded={r.get('discarded')}")
        if t == "phase_gate":
            return f"Phase {ev.get('phase')} visible gate exit={ev.get('exit')}"
        if t == "phase_oracle":
            return (f"Phase {ev.get('phase')} oracle "
                    f"{'passed' if ev.get('ok') else 'failed'} "
                    f"\u00b7 invariant failures={len(ev.get('invariant_failures') or [])}")
        if t == "repair":
            return (f"Phase {ev.get('phase')} repair attempt {ev.get('attempt')} "
                    f"\u00b7 applied={ev.get('applied')} rejected={ev.get('rejected')} "
                    f"gate={ev.get('gate_exit')}")
        if t == "design_result":
            return (f"Design finished: {ev.get('status')} \u00b7 {ev.get('requirements')} requirements, "
                    f"{ev.get('tests')} tests, {ev.get('phases')} phases")
        if t == "phase_end":
            return (f"Phase {ev.get('phase')} finished \u00b7 gate={ev.get('gate_exit')} "
                    f"oracle_ok={ev.get('oracle_ok')}")
        if t == "run_end":
            return (f"Run finished \u00b7 outcome={ev.get('outcome')} \u00b7 ok={ev.get('ok')} "
                    f"\u00b7 elapsed={ev.get('elapsed_s')}s")
        return None

    # ------------------------------------------------------------------
    # Documentation tab: auto-generated codebase reference
    # ------------------------------------------------------------------
    def _build_docs_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        head = QHBoxLayout()
        title = QLabel("Codebase Documentation")
        title.setStyleSheet("font-size:14pt; font-weight:600; color:#ffffff;")
        title.setProperty("theme_role", "title")
        head.addWidget(title)
        self.docs_stats = QLabel("Documentation not generated yet")
        self.docs_stats.setStyleSheet("color:#8a8a8a;")
        head.addWidget(self.docs_stats, 1)
        self.docs_refresh_btn = QPushButton("\u21bb  Refresh docs")
        self.docs_refresh_btn.setToolTip("Re-scan the codebase and regenerate docs_index.json, API_REFERENCE.md and index.html")
        self.docs_refresh_btn.clicked.connect(lambda: self._refresh_docs(force=True))
        head.addWidget(self.docs_refresh_btn)
        self.docs_site_btn = QPushButton("Open docs website")
        self.docs_site_btn.setToolTip("Open the generated searchable HTML documentation in your browser")
        self.docs_site_btn.clicked.connect(self._open_docs_site)
        head.addWidget(self.docs_site_btn)
        self.docs_md_btn = QPushButton("Open API reference")
        self.docs_md_btn.setToolTip("Open the generated Markdown API_REFERENCE.md")
        self.docs_md_btn.clicked.connect(self._open_docs_markdown)
        head.addWidget(self.docs_md_btn)
        lay.addLayout(head)

        row = QHBoxLayout()
        self.docs_filter = QLineEdit()
        self.docs_filter.setPlaceholderText("Search modules, classes, functions\u2026")
        self.docs_filter.textChanged.connect(self._filter_docs_tree)
        row.addWidget(self.docs_filter, 1)
        self.docs_auto_cb = QCheckBox("Auto-generate / refresh on open")
        self.docs_auto_cb.setChecked(True)
        self.docs_auto_cb.setToolTip(
            "When this tab opens, build documentation automatically if it is missing or stale")
        row.addWidget(self.docs_auto_cb)
        self.docs_open_source_btn = QPushButton("Open source in Input & Context \u2192")
        self.docs_open_source_btn.setEnabled(False)
        self.docs_open_source_btn.setToolTip("Show the documented source file in the syntax-highlighted file viewer")
        self.docs_open_source_btn.clicked.connect(self._open_docs_source)
        row.addWidget(self.docs_open_source_btn)
        lay.addLayout(row)

        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.docs_tree = QTreeWidget()
        self.docs_tree.setHeaderHidden(True)
        self.docs_tree.setColumnCount(1)
        self.docs_tree.setIndentation(14)
        self.docs_tree.setIconSize(QSize(16, 16))
        self.docs_tree.setUniformRowHeights(True)
        self.docs_tree.setAnimated(True)
        self.docs_tree.currentItemChanged.connect(self._on_docs_selected)
        ll.addWidget(self.docs_tree, 1)
        hint = QLabel(
            "Documentation is generated automatically from the codebase using AST signatures, "
            "dataclass fields and source docstrings. Select a module or symbol to read its reference.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8a8a8a; font-size:8.5pt;")
        hint.setProperty("theme_role", "muted_small")
        ll.addWidget(hint)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.docs_view = QTextBrowser()
        self.docs_view.setObjectName("docsView")
        self.docs_view.setOpenExternalLinks(False)
        self.docs_view.setHtml(self._docs_placeholder_html())
        rl.addWidget(self.docs_view, 1)
        split.addWidget(right)
        split.setSizes([380, 1200])
        lay.addWidget(split, 1)
        return w

    def _task_package(self) -> str:
        task_id = str(self.cfg.get("task") or gc.default_task_id())
        return gc.task_package(gc.TASKS / task_id) or gc.default_package()

    def _ensure_docs(self, force: bool = False) -> None:
        if not hasattr(self, "docs_tree"):
            return
        repo = Path(self._docs_repo)
        out = Path(self._docs_out)
        pkg = self._task_package()
        if not force and self._docs_data is not None:
            if not self.docs_auto_cb.isChecked() or not db.docs_need_refresh(repo, out, pkg):
                return
            self._refresh_docs(force=True)
            return
        if not force:
            data = db.load_docs_index(out)
            if data is not None and not db.docs_need_refresh(repo, out, pkg):
                self._docs_data = data
                self._docs_stats = data.get("stats") or {}
                self._populate_docs_tree()
                self._update_docs_stats_label()
                return
        self._refresh_docs(force=True)

    def _refresh_docs(self, force: bool = False) -> None:
        if not hasattr(self, "docs_view"):
            return
        repo = Path(self._docs_repo)
        out = Path(self._docs_out)
        self.docs_stats.setText("Generating documentation\u2026")
        QApplication.processEvents()
        try:
            pkg = self._task_package()
            summary = db.build_docs(repo, out, package=pkg,
                                    title=f"{pkg} Codebase Documentation")
        except Exception as exc:
            self.docs_stats.setText(f"Docs generation failed: {exc}")
            self.docs_view.setHtml(
                f'<p style="color:#f48771;">Could not generate documentation: '
                f'{html.escape(str(exc))}</p>')
            return
        self._docs_last_build = summary
        data = db.load_docs_index(out)
        if data is None:
            self.docs_stats.setText("Docs generation produced no index")
            return
        self._docs_data = data
        self._docs_stats = data.get("stats") or {}
        self._populate_docs_tree()
        self._update_docs_stats_label()
        if hasattr(self, "sb_left"):
            s = self._docs_stats
            self.sb_left.setText(
                f"Documentation generated \u00b7 {s.get('modules', 0)} modules \u00b7 "
                f"{s.get('classes', 0)} classes \u00b7 "
                f"{s.get('functions', 0) + s.get('methods', 0)} functions/methods")

    def _update_docs_stats_label(self) -> None:
        if not hasattr(self, "docs_stats"):
            return
        s = self._docs_stats or {}
        if not s:
            self.docs_stats.setText("Documentation not generated yet")
            return
        fns = int(s.get("functions", 0)) + int(s.get("methods", 0))
        self.docs_stats.setText(
            f"{s.get('modules', 0)} modules \u00b7 {s.get('classes', 0)} classes \u00b7 "
            f"{fns} functions/methods \u00b7 {s.get('documented', 0)} docstrings + "
            f"{s.get('generated', 0)} auto-generated \u00b7 {s.get('elapsed_s', 0)}s")

    def _populate_docs_tree(self) -> None:
        if not hasattr(self, "docs_tree") or not self._docs_data:
            return
        data = self._docs_data
        self.docs_tree.blockSignals(True)
        self.docs_tree.clear()
        self._docs_module_items = {}
        self._docs_symbol_items = {}
        self._docs_modules_by_path = {m["path"]: m for m in data.get("modules", [])}
        style = self.style()
        folder_icon = style.standardIcon(QStyle.SP_DirIcon)
        package = (data.get("meta") or {}).get("package") or self._task_package()
        root = QTreeWidgetItem([package])
        root.setIcon(0, folder_icon)
        root.setData(0, Qt.UserRole, ("folder", "", ""))
        self.docs_tree.addTopLevelItem(root)
        folders: dict[str, QTreeWidgetItem] = {package: root}
        for mod in data.get("modules", []):
            parts = mod["path"].split("/")
            parent = root
            acc = parts[0]
            for part in parts[1:-1]:
                acc += "/" + part
                if acc not in folders:
                    fi = QTreeWidgetItem([part])
                    fi.setIcon(0, folder_icon)
                    fi.setData(0, Qt.UserRole, ("folder", "", ""))
                    parent.addChild(fi)
                    folders[acc] = fi
                parent = folders[acc]
            mtext = " ".join([mod["path"], mod["name"], mod.get("summary", ""), mod.get("doc", "")[:400]]).lower()
            mi = QTreeWidgetItem([mod["name"]])
            mi.setIcon(0, self._file_icon(mod["path"]))
            mi.setData(0, Qt.UserRole, ("module", mod["path"], ""))
            mi.setData(0, Qt.UserRole + 2, mtext)
            mi.setToolTip(0, f"{mod['path']}\n{mod.get('summary', '')[:220]}")
            parent.addChild(mi)
            self._docs_module_items[mod["path"]] = mi
            self._docs_symbol_items[(mod["path"], "")] = mi
            lines = mod.get("source", "").splitlines()
            for cls in mod.get("classes", []):
                ctext = " ".join([cls["name"], cls.get("signature", ""), cls.get("summary", ""),
                                  cls.get("doc", "")]).lower()
                ci = QTreeWidgetItem([cls["name"]])
                ci.setIcon(0, self._glyph_icon("C", "#4ec9b0"))
                ci.setData(0, Qt.UserRole, ("symbol", mod["path"], cls["id"]))
                ci.setData(0, Qt.UserRole + 2, ctext)
                ci.setToolTip(0, f"{cls.get('signature', cls['name'])}\n{cls.get('summary', '')[:200]}")
                mi.addChild(ci)
                self._docs_symbol_items[(mod["path"], cls["id"])] = ci
                for meth in cls.get("methods", []):
                    if not meth.get("public"):
                        continue
                    meth_text = " ".join([meth["name"], meth.get("signature", ""),
                                          meth.get("summary", ""), meth.get("doc", "")]).lower()
                    mmi = QTreeWidgetItem([meth["name"]])
                    mmi.setIcon(0, self._glyph_icon("m", "#dcdcaa"))
                    mmi.setData(0, Qt.UserRole, ("symbol", mod["path"], meth["id"]))
                    mmi.setData(0, Qt.UserRole + 2, meth_text)
                    mmi.setToolTip(0, f"{meth.get('signature', meth['name'])}\n{meth.get('summary', '')[:200]}")
                    ci.addChild(mmi)
                    self._docs_symbol_items[(mod["path"], meth["id"])] = mmi
            for fn in mod.get("functions", []):
                if not fn.get("public"):
                    continue
                ftext = " ".join([fn["name"], fn.get("signature", ""), fn.get("summary", ""),
                                  fn.get("doc", "")]).lower()
                fi = QTreeWidgetItem([fn["name"]])
                fi.setIcon(0, self._glyph_icon("f", "#9cdcfe"))
                fi.setData(0, Qt.UserRole, ("symbol", mod["path"], fn["id"]))
                fi.setData(0, Qt.UserRole + 2, ftext)
                fi.setToolTip(0, f"{fn.get('signature', fn['name'])}\n{fn.get('summary', '')[:200]}")
                mi.addChild(fi)
                self._docs_symbol_items[(mod["path"], fn["id"])] = fi
        root.setExpanded(True)
        default_path = next(iter(self._docs_module_items), "")
        if default_path not in self._docs_module_items:
            default_path = ""
        if default_path:
            target = self._docs_module_items[default_path]
            p = target.parent()
            while p is not None:
                p.setExpanded(True)
                p = p.parent()
            self.docs_tree.setCurrentItem(target)
        self.docs_tree.blockSignals(False)
        self._filter_docs_tree(self.docs_filter.text() if hasattr(self, "docs_filter") else "")
        if default_path:
            self._on_docs_selected(self._docs_module_items.get(default_path), None)

    def _filter_docs_tree(self, text: str) -> None:
        if not hasattr(self, "docs_tree"):
            return
        needle = (text or "").strip().lower()

        def visit(item: QTreeWidgetItem) -> bool:
            kind = ""
            try:
                info = item.data(0, Qt.UserRole)
                kind = info[0] if info else ""
            except Exception:
                kind = ""
            searchable = str(item.data(0, Qt.UserRole + 2) or item.text(0)).lower()
            if kind == "folder" or item.childCount() > 0:
                name_match = bool(needle) and (
                    needle in item.text(0).lower() or needle in searchable)
                child_any = False
                for i in range(item.childCount()):
                    if visit(item.child(i)):
                        child_any = True
                visible = (not needle) or name_match or child_any
                item.setHidden(not visible)
                if needle and (name_match or child_any):
                    item.setExpanded(True)
                return visible
            match = (not needle) or (needle in searchable)
            item.setHidden(not match)
            return match

        for i in range(self.docs_tree.topLevelItemCount()):
            visit(self.docs_tree.topLevelItem(i))

    def _on_docs_selected(self, current: QTreeWidgetItem | None, previous: QTreeWidgetItem | None) -> None:
        if current is None or not self._docs_data or not hasattr(self, "docs_view"):
            return
        info = current.data(0, Qt.UserRole)
        if not isinstance(info, (tuple, list)) or len(info) < 3:
            return
        kind, path, symbol_id = info
        if kind == "folder" or not path:
            return
        mod = getattr(self, "_docs_modules_by_path", {}).get(path)
        if mod is None:
            return
        self._docs_current_module = path
        self._docs_current_symbol = symbol_id or ""
        self._docs_current_item = current
        try:
            if symbol_id:
                fragment = db.render_qt_symbol_html(mod, symbol_id, theme=self._theme)
            else:
                fragment = db.render_qt_module_html(mod, theme=self._theme)
        except Exception as exc:
            c = self._ui_colors()
            fragment = (f'<p style="color:{c["error"]};">Could not render documentation: '
                        f'{html.escape(str(exc))}</p>')
        self.docs_view.setHtml(fragment)
        self.docs_view.verticalScrollBar().setValue(0)
        self.docs_open_source_btn.setEnabled(bool(path))

    def _open_docs_site(self) -> None:
        self._ensure_docs()
        p = Path(self._docs_out) / "index.html"
        if not p.exists():
            self._refresh_docs(force=True)
        if p.exists():
            webbrowser.open(p.as_uri())
            if hasattr(self, "sb_left"):
                self.sb_left.setText(f"Opened documentation website: {p}")

    def _open_docs_markdown(self) -> None:
        self._ensure_docs()
        p = Path(self._docs_out) / "API_REFERENCE.md"
        if not p.exists():
            self._refresh_docs(force=True)
        if p.exists():
            webbrowser.open(p.as_uri())
            if hasattr(self, "sb_left"):
                self.sb_left.setText(f"Opened API reference: {p}")

    def _open_docs_source(self) -> None:
        path = self._docs_current_module
        if not path:
            return
        item = self._tree_rels.get(path)
        if item is not None:
            self.tabs.setCurrentIndex(3)
            self.file_tree.setCurrentItem(item)
            self.file_tree.scrollToItem(item)
            self._show_selected_file(item)
        elif hasattr(self, "sb_left"):
            self.sb_left.setText(f"Source file not in the current task tree: {path}")

    def _build_questions_panel(self) -> QWidget:
        """Compact question cards + answer controls hosted in a popup side dock."""
        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(8, 8, 8, 8)
        self.live_wait_cb = QCheckBox("Wait for my answers while running")
        self.live_wait_cb.setChecked(bool(self.cfg.get("live_wait", True)))
        self.live_wait_cb.setToolTip(gc.FIELDS_BY_KEY["live_wait"]["tip"])
        self.live_wait_cb.toggled.connect(lambda v: self._on_widget_changed("live_wait"))
        self.widgets["live_wait"] = self.live_wait_cb
        pl.addWidget(self.live_wait_cb)
        trow = QHBoxLayout()
        trow.addWidget(QLabel("timeout (s)"))
        self.live_wait_spin = QSpinBox()
        self.live_wait_spin.setToolTip(gc.FIELDS_BY_KEY["live_wait_timeout"].get("tip", ""))
        self.live_wait_spin.setRange(0, 3600)
        self.live_wait_spin.setValue(int(self.cfg.get("live_wait_timeout", 600)))
        self.live_wait_spin.setKeyboardTracking(False)
        self.live_wait_spin.valueChanged.connect(lambda v: self._on_widget_changed("live_wait_timeout"))
        self.widgets["live_wait_timeout"] = self.live_wait_spin
        trow.addWidget(self.live_wait_spin)
        trow.addStretch(1)
        pl.addLayout(trow)
        self.align_status = QLabel("No pending questions")
        self.align_status.setWordWrap(True)
        self.align_status.setStyleSheet("font-weight: bold; color:#e2c56b;")
        pl.addWidget(self.align_status)
        self.align_path_label = QLabel("")
        self.align_path_label.setWordWrap(True)
        self.align_path_label.setStyleSheet("color:#8a8a8a; font-size:8.5pt;")
        pl.addWidget(self.align_path_label)

        self.questions_scroll = QScrollArea()
        self.questions_scroll.setWidgetResizable(True)
        self.questions_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.questions_host = QWidget()
        self.questions_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.questions_layout = QVBoxLayout(self.questions_host)
        self.questions_scroll.setWidget(self.questions_host)
        pl.addWidget(self.questions_scroll, 1)
        brow = QHBoxLayout()
        self.save_live_btn = QPushButton("Save answers")
        self.save_live_btn.setProperty("primary", True)
        self.save_live_btn.setEnabled(False)
        self.save_live_btn.clicked.connect(self._save_live_answers)
        brow.addWidget(self.save_live_btn, 1)
        self.open_feed_btn = QPushButton("Live feed \u2192")
        self.open_feed_btn.setToolTip("Open the Alignment Questions tab with the full live event feed")
        self.open_feed_btn.clicked.connect(self._open_alignment_feed)
        brow.addWidget(self.open_feed_btn)
        pl.addLayout(brow)
        return panel

    def _build_question_dock(self) -> None:
        self.question_dock = QDockWidget("Alignment Questions", self)
        self.question_dock.setObjectName("questionDock")
        self.question_dock.setFeatures(
            QDockWidget.DockWidgetClosable | QDockWidget.DockWidgetMovable |
            QDockWidget.DockWidgetFloatable)
        self.question_dock.setAllowedAreas(
            Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea | Qt.BottomDockWidgetArea)
        self.question_dock.setWidget(self._build_questions_panel())
        self.addDockWidget(Qt.RightDockWidgetArea, self.question_dock)
        self.question_dock.hide()
        self.question_dock.visibilityChanged.connect(
            lambda _visible: QTimer.singleShot(0, self._fit_question_heights))
        self.pending_questions = []
        self.question_edits = {}
        self._wrapped_labels = []
        self._questions_sig = None
        self._event_offset = 0
        self._set_pending_questions([], status="none")

    def _build_alignment_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        head = QHBoxLayout()
        title = QLabel("Alignment Feed")
        title.setStyleSheet("font-size:14pt; font-weight:600; color:#ffffff;")
        title.setProperty("theme_role", "title")
        head.addWidget(title)
        hint = QLabel("Unanswered questions pop up in the side panel on every tab; "
                      "the live event feed stays here.")
        hint.setStyleSheet("color:#8a8a8a;")
        hint.setProperty("theme_role", "muted")
        hint.setWordWrap(True)
        head.addWidget(hint, 1)
        self.align_show_panel_btn = QPushButton("Show questions panel")
        self.align_show_panel_btn.clicked.connect(self._show_questions_panel)
        head.addWidget(self.align_show_panel_btn)
        lay.addLayout(head)
        self.alignment_feed = QPlainTextEdit()
        self.alignment_feed.setReadOnly(True)
        self.alignment_feed.setFont(MONO)
        self.alignment_feed.setMaximumBlockCount(4000)
        lay.addWidget(self.alignment_feed, 1)
        return w

    def _build_changes_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        self.ws_label = QLabel("Workspace: —")
        top.addWidget(self.ws_label, 1)
        self.auto_refresh = QCheckBox("Auto-refresh")
        self.auto_refresh.setChecked(True)
        self.auto_refresh.toggled.connect(lambda on: self._timer.start() if on else self._timer.stop())
        top.addWidget(self.auto_refresh)
        for text, slot in (("Load result JSON…", self._choose_result_file),
                           ("Set workspace…", self._choose_workspace),
                           ("Refresh now", lambda: (self.refresh_changes(force=True), self.refresh_alignment(force=True)))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            top.addWidget(b)
        lay.addLayout(top)
        self.changes_alignment_banner = self._make_alignment_banner()
        lay.addWidget(self.changes_alignment_banner)
        self.changes_status_card, self.changes_live_label = self._make_live_status_card()
        lay.addWidget(self.changes_status_card)

        split = QSplitter(Qt.Horizontal)
        self.changed_list = QListWidget()
        self.changed_list.currentRowChanged.connect(self._on_change_selected)
        split.addWidget(self.changed_list)
        right = QSplitter(Qt.Vertical)
        self.diff_view = QTextEdit()
        self.diff_view.setReadOnly(True)
        self.diff_view.setFont(MONO)
        right.addWidget(self.diff_view)
        self.detail_tabs = QTabWidget()
        self.result_view = ge.CodeEditor(read_only=True, wrap=True)
        self.activity_view = ge.CodeEditor(read_only=True, wrap=False)
        self.activity_view.setMaximumBlockCount(2000)
        self.detail_tabs.addTab(self.result_view, "Run result")
        self.detail_tabs.addTab(self.activity_view, "Activity")
        right.addWidget(self.detail_tabs)
        row = QHBoxLayout()
        self.answers_btn = QPushButton("Fill answers…")
        self.answers_btn.setEnabled(False)
        self.answers_btn.clicked.connect(self._open_answers_dialog)
        row.addWidget(self.answers_btn)
        row.addStretch(1)
        rw = QWidget()
        rwl = QVBoxLayout(rw)
        rwl.setContentsMargins(0, 0, 0, 0)
        rwl.addWidget(self.detail_tabs)
        rwl.addLayout(row)
        right.addWidget(rw)
        right.setSizes([420, 300])
        split.addWidget(right)
        split.setSizes([330, 1030])
        lay.addWidget(split, 1)
        return w

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if getattr(self, "_wrapped_labels", None):
            self._fit_question_heights()

    # ------------------------------------------------------------------
    # Widget <-> config wiring
    # ------------------------------------------------------------------
    def _widget_value(self, key: str):
        field = gc.FIELDS_BY_KEY[key]
        w = self.widgets[key]
        kind = field["kind"]
        if kind == "bool":
            return bool(w.isChecked())
        if kind == "int":
            return int(w.value())
        if kind == "float":
            return float(w.value())
        if kind == "choice":
            data = w.currentData()
            return "" if data is None else str(data)
        if kind == "text":
            return w.toPlainText()
        return w.text()

    def _load_cfg_into_widgets(self, cfg: dict) -> None:
        self._loading = True
        self.cfg = gc.coerce_config(cfg)
        for key, w in self.widgets.items():
            field = gc.FIELDS_BY_KEY[key]
            val = self.cfg.get(key, field["default"])
            kind = field["kind"]
            if kind == "bool":
                w.setChecked(bool(val))
            elif kind == "int":
                w.setValue(int(val))
            elif kind == "float":
                w.setValue(float(val))
            elif kind == "choice":
                idx = w.findData(str(val))
                if idx < 0 and str(val) not in [str(c) for c in field.get("choices") or []]:
                    w.addItem(str(val), str(val))
                    idx = w.findData(str(val))
                if idx >= 0:
                    w.setCurrentIndex(idx)
            elif kind == "text":
                w.setPlainText(str(val))
            else:
                w.setText(str(val))
        self._loading = False
        self.rebuild_file_list()
        self._sync_file_list_checks()
        self._refresh_planned_count()
        self._set_planned_highlight()
        if hasattr(self, "flags_search"):
            self._filter_flags()

    def _on_widget_changed(self, key: str) -> None:
        if self._loading:
            return
        self.cfg[key] = self._widget_value(key)
        if key == "task":
            self.rebuild_file_list()
            self._sync_file_list_checks()
        if key == "extra_context":
            if not self._loading_list:
                self._sync_file_list_checks()
        if key == "planned_changes":
            self._refresh_planned_count()
            self._set_planned_highlight()
        if hasattr(self, "flags_search") and any(key == r[0] for r in self._flag_rows):
            self._filter_flags()
        self.refresh_command_preview()
        if key in ("task", "extra_context", "answers", "protocol", "planned_changes",
                   "planned_changes_file", "live_wait", "live_wait_timeout",
                   "HARNESS_CTX", "HARNESS_PACK_CAP"):
            self._debounce.start()

    def _browse_field(self, key: str, mode: str) -> None:
        w = self.widgets[key]
        start = str(gc.ROOT)
        if mode == "open":
            path, _ = QFileDialog.getOpenFileName(self, f"Select {key}", start)
            if path:
                w.setText(path)
                if key == "planned_changes_file":
                    try:
                        txt = Path(path).read_text(encoding="utf-8", errors="replace")
                        self.planned_edit.setPlainText(txt)
                    except OSError:
                        pass
        elif mode == "save":
            d = gc.ROOT / "results"
            d.mkdir(exist_ok=True)
            default = str(d / ("gui_run.json" if key == "output" else f"{key}.md")) if key != "planned_changes_file" else str(gc.planned_changes_path(self.cfg))
            path, _ = QFileDialog.getSaveFileName(self, f"Select {key}", default, "All files (*)")
            if path:
                w.setText(path)
        elif mode == "multi":
            paths, _ = QFileDialog.getOpenFileNames(self, "Select extra context files",
                                                    str(gc.REPO))
            if paths:
                rels = []
                for p in paths:
                    pp = Path(p)
                    try:
                        rels.append(pp.relative_to(gc.REPO).as_posix())
                    except ValueError:
                        try:
                            rels.append(pp.relative_to(gc.ROOT).as_posix())
                        except ValueError:
                            rels.append(str(pp))
                w.setText(", ".join(rels))

    def _config_from_widgets(self) -> dict:
        for key in self.widgets:
            self.cfg[key] = self._widget_value(key)
        return self.cfg

    def refresh_command_preview(self) -> None:
        if hasattr(self, "cmd_preview"):
            self._config_from_widgets()
            self.cmd_preview.setPlainText(gc.preview_command(self.cfg))

    def _copy_command(self) -> None:
        QApplication.clipboard().setText(self.cmd_preview.toPlainText())
        self.status_label.setText("Command copied to clipboard")

    # ------------------------------------------------------------------
    # planned changes tab
    # ------------------------------------------------------------------
    def _refresh_planned_count(self) -> None:
        if self.planned_count is None or not hasattr(self, "planned_edit"):
            return
        n = len(self.planned_edit.toPlainText())
        self.planned_count.setText(f"{n} chars")
        self._update_planned_status()

    def _cursor_info(self, editor, language: str = "") -> str:
        cur = editor.textCursor()
        line = cur.blockNumber() + 1
        col = cur.positionInBlock() + 1
        text = f"Ln {line}, Col {col} \u00b7 {max(1, editor.blockCount())} lines"
        if language:
            text += f" \u00b7 {language}"
        return text

    def _update_planned_status(self) -> None:
        if hasattr(self, "planned_status") and hasattr(self, "planned_edit"):
            self.planned_status.setText(self._cursor_info(self.planned_edit, "Markdown"))

    def _update_file_status(self) -> None:
        if not hasattr(self, "editor_status") or not hasattr(self, "file_view"):
            return
        rel = getattr(self, "_viewed_file_rel", "") or ""
        suffix = Path(rel).suffix.lower() if rel else ""
        lang = {".py": "Python", ".json": "JSON", ".md": "Markdown", ".txt": "Text",
                ".toml": "TOML", ".csv": "CSV", ".html": "HTML", ".sql": "SQL",
                ".ps1": "PowerShell", ".cmd": "Batch"}.get(suffix, suffix.lstrip(".") or "Text")
        self.editor_status.setText(self._cursor_info(self.file_view, lang))

    def _glyph_icon(self, label: str, color: str, size: int = 16) -> QIcon:
        pix = QPixmap(size, size)
        pix.fill(Qt.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QColor(color))
        p.setBrush(QColor(color))
        p.drawRoundedRect(1, 1, size - 2, size - 2, 3, 3)
        p.setPen(QColor("#ffffff"))
        f = QFont("Segoe UI", 7)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRect(1, 1, size - 2, size - 2), Qt.AlignCenter, label[:1])
        p.end()
        return QIcon(pix)

    def _file_icon(self, rel: str) -> QIcon:
        suffix = Path(str(rel)).suffix.lower()
        mapping = {
            ".py": ("P", "#3572a5"), ".pyw": ("P", "#3572a5"),
            ".json": ("J", "#c9a227"), ".jsonl": ("J", "#c9a227"),
            ".md": ("M", "#4b8bbe"), ".markdown": ("M", "#4b8bbe"),
            ".txt": ("T", "#7a7a7a"), ".toml": ("T", "#6a9955"),
            ".yaml": ("Y", "#6a9955"), ".yml": ("Y", "#6a9955"),
            ".csv": ("C", "#4ec9b0"), ".html": ("H", "#e44d26"),
            ".htm": ("H", "#e44d26"), ".xml": ("X", "#e44d26"),
            ".sql": ("S", "#e38c00"), ".ps1": ("$", "#4f8cc9"),
            ".cmd": ("$", "#858585"), ".bat": ("$", "#858585"),
        }
        label, color = mapping.get(suffix, ("\u2022", "#6e7681"))
        return self._glyph_icon(label, color)

    def _set_planned_highlight(self) -> None:
        """Re-highlight the plan text without re-entering textChanged."""
        if not hasattr(self, "planned_edit") or not hasattr(self, "planned_highlighter"):
            return
        if getattr(self, "_in_planned_highlight", False):
            return
        self._in_planned_highlight = True
        try:
            self.planned_highlighter.set_spans(
                gh.markdown_spans(self.planned_edit.toPlainText()))
        finally:
            self._in_planned_highlight = False

    def _save_planned(self) -> None:
        self._config_from_widgets()
        try:
            p = gc.save_planned_changes(self.cfg)
            self.status_label.setText(f"Planned changes saved to {p}")
        except OSError as exc:
            QMessageBox.warning(self, "Planned changes", str(exc))

    def _insert_plan_outline(self) -> None:
        outline = ("# Planned changes\n\n"
                   "## Goal\n- \n\n"
                   "## Files / area\n- \n\n"
                   "## Constraints / non-goals\n- \n\n"
                   "## Edge cases\n- \n\n"
                   "## Acceptance\n- \n")
        cur = self.planned_edit.toPlainText()
        self.planned_edit.setPlainText((cur.rstrip() + "\n\n" + outline) if cur.strip() else outline)

    def _preview_plan_in_input(self) -> None:
        """Jump from Planned Changes to the input preview showing the plan block."""
        self._config_from_widgets()
        self._debounce.stop()
        self.refresh_command_preview()
        proto = str(self.cfg.get("protocol") or "design")
        want = "design" if proto == "design" else "executor"
        if hasattr(self, "preview_view"):
            idx = self.preview_view.findData(want)
            if idx >= 0:
                self.preview_view.blockSignals(True)
                self.preview_view.setCurrentIndex(idx)
                self.preview_view.blockSignals(False)
        if hasattr(self, "input_view_tabs"):
            self.input_view_tabs.setCurrentIndex(0)
        self.refresh_input_preview()
        self.tabs.setCurrentIndex(3)

    # ------------------------------------------------------------------
    # presets
    # ------------------------------------------------------------------
    def reset_defaults(self) -> None:
        self._load_cfg_into_widgets(gc.default_config())
        self.refresh_command_preview()
        self.refresh_input_preview()

    def load_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load preset", str(gc.ROOT), "JSON (*.json)")
        if path:
            try:
                data = json.loads(Path(path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                QMessageBox.warning(self, "Load preset", str(exc))
                return
            self.load_config_file(Path(path))
            self.status_label.setText(f"Loaded preset {Path(path).name}")

    def load_config_file(self, path: Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self._load_cfg_into_widgets(data)
        self.refresh_command_preview()
        self.refresh_input_preview()

    def save_preset(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save preset", str(gc.ROOT / "results" / "preset.json"),
                                              "JSON (*.json)")
        if path:
            self._config_from_widgets()
            Path(path).write_text(json.dumps(self.cfg, indent=1), encoding="utf-8")
            self.status_label.setText(f"Saved preset {Path(path).name}")

    # ------------------------------------------------------------------
    # Input & Context: folder tree + highlighted views
    # ------------------------------------------------------------------
    def _iter_tree(self, parent: QTreeWidgetItem | None = None):
        if parent is None:
            for i in range(self.file_tree.topLevelItemCount()):
                top = self.file_tree.topLevelItem(i)
                yield top
                yield from self._iter_tree(top)
            return
        for i in range(parent.childCount()):
            ch = parent.child(i)
            yield ch
            yield from self._iter_tree(ch)

    def rebuild_file_list(self) -> None:
        if not hasattr(self, "file_tree"):
            return
        self._loading_list = True
        self.file_tree.blockSignals(True)
        self.file_tree.clear()
        self._tree_rels = {}

        style = self.style()
        folder_icon = style.standardIcon(QStyle.SP_DirIcon)
        file_icon = style.standardIcon(QStyle.SP_FileIcon)
        task_id = str(self.cfg.get("task") or gc.default_task_id())
        task_dir = gc.TASKS / task_id
        try:
            task = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            task = {}
        package = gc.task_package(task_dir) or gc.default_package()
        required = set(task.get("required_files") or [])
        extra = set(gc.split_extra_context(self.cfg.get("extra_context")))

        def make_folder(label: str, path_key: str, parent: QTreeWidgetItem | None) -> QTreeWidgetItem:
            it = QTreeWidgetItem([label])
            it.setIcon(0, folder_icon)
            it.setData(0, Qt.UserRole, "folder")
            it.setData(0, Qt.UserRole + 1, path_key)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(0, Qt.Checked)
            if parent is None:
                self.file_tree.addTopLevelItem(it)
            else:
                parent.addChild(it)
            self._tree_rels[path_key] = it
            return it

        # task repository package tree
        root = make_folder(package, package, None)
        for rel in gc.list_repo_files(package=package):
            parts = rel.split("/")
            parent = root
            acc = package
            for part in parts[1:-1]:
                acc += "/" + part
                if acc not in self._tree_rels:
                    parent = make_folder(part, acc, parent)
                else:
                    parent = self._tree_rels[acc]
            kind = "required" if rel in required else "optional"
            it = QTreeWidgetItem([parts[-1]])
            it.setIcon(0, self._file_icon(rel))
            it.setData(0, Qt.UserRole, kind)
            it.setData(0, Qt.UserRole + 1, rel)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(0, Qt.Checked if (kind == "required" or rel in extra) else Qt.Unchecked)
            if kind == "required":
                it.setToolTip(0, rel + " — required (always packed)")
            else:
                it.setToolTip(0, rel + " — check to include as extra context")
            parent.addChild(it)
            self._tree_rels[rel] = it

        # visible tests
        tests_root = None
        vis = task_dir / "visible"
        if vis.exists():
            tests_root = make_folder("tests", "tests", None)
            for p in sorted(vis.glob("*.py")):
                rel = f"tests/test_ls_visible_{p.name}"
                it = QTreeWidgetItem([p.name])
                it.setIcon(0, self._file_icon(rel))
                it.setData(0, Qt.UserRole, "visible")
                it.setData(0, Qt.UserRole + 1, rel)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(0, Qt.Checked)
                it.setToolTip(0, rel + " — visible test (always packed)")
                tests_root.addChild(it)
                self._tree_rels[rel] = it

        # task information files
        task_root = make_folder("task", "task", None)
        info_items = [("task.json", "task/task.json"), ("spec.md", "task/spec.md")]
        if task.get("relations"):
            info_items.append(("relations.py", "task/relations.py"))
        if task.get("corpus"):
            info_items.append(("corpus.json", "task/corpus.json"))
        for label, rel in info_items:
            it = QTreeWidgetItem([label])
            it.setIcon(0, self._file_icon(rel))
            it.setData(0, Qt.UserRole, "info")
            it.setData(0, Qt.UserRole + 1, rel)
            it.setToolTip(0, "Task information (read-only; click to view)")
            task_root.addChild(it)
            self._tree_rels[rel] = it

        self.file_tree.expandItem(root)
        for acc, item in list(self._tree_rels.items()):
            if (acc.startswith(package + "/")
                    and acc.count("/") == 1
                    and item.data(0, Qt.UserRole) == "folder"):
                self.file_tree.expandItem(item)
        if tests_root is not None:
            self.file_tree.expandItem(tests_root)
        self.file_tree.expandItem(task_root)
        self._loading_list = False
        self.file_tree.blockSignals(False)
        self._update_folder_states()
        self._filter_files(self.file_filter.text() if hasattr(self, "file_filter") else "")

    def _filter_files(self, text: str) -> None:
        if not hasattr(self, "file_tree"):
            return
        needle = (text or "").strip().lower()

        def visit(item: QTreeWidgetItem) -> bool:
            kind = item.data(0, Qt.UserRole)
            rel = str(item.data(0, Qt.UserRole + 1) or "")
            if kind == "folder":
                name_match = bool(needle) and needle in item.text(0).lower()
                child_any = False
                for i in range(item.childCount()):
                    if visit(item.child(i)):
                        child_any = True
                visible = (not needle) or name_match or child_any
                item.setHidden(not visible)
                if needle and name_match:
                    item.setExpanded(True)
                return visible
            match = (not needle) or needle in item.text(0).lower() or needle in rel.lower()
            item.setHidden(not match)
            return match

        for i in range(self.file_tree.topLevelItemCount()):
            visit(self.file_tree.topLevelItem(i))

    def _update_folder_states(self) -> None:
        if not hasattr(self, "file_tree"):
            return
        self._loading_list = True
        self.file_tree.blockSignals(True)

        def visit(item: QTreeWidgetItem) -> None:
            for i in range(item.childCount()):
                visit(item.child(i))
            if item.data(0, Qt.UserRole) != "folder":
                return
            states = []
            for i in range(item.childCount()):
                ch = item.child(i)
                if ch.data(0, Qt.UserRole) == "folder" or ch.flags() & Qt.ItemIsUserCheckable:
                    if ch.data(0, Qt.UserRole) == "folder":
                        st = ch.checkState(0)
                    else:
                        st = ch.checkState(0)
                    if st == Qt.PartiallyChecked:
                        states.append("partial")
                    elif st == Qt.Checked:
                        states.append("on")
                    else:
                        states.append("off")
            if not states or all(s == "on" for s in states):
                item.setCheckState(0, Qt.Checked)
            elif all(s == "off" for s in states):
                item.setCheckState(0, Qt.Unchecked)
            else:
                item.setCheckState(0, Qt.PartiallyChecked)

        for i in range(self.file_tree.topLevelItemCount()):
            visit(self.file_tree.topLevelItem(i))
        self.file_tree.blockSignals(False)
        self._loading_list = False

    def _sync_file_list_checks(self) -> None:
        if not hasattr(self, "file_tree"):
            return
        extra = set(gc.split_extra_context(self.cfg.get("extra_context")))
        self._loading_list = True
        self.file_tree.blockSignals(True)
        for kind in ("optional", "required", "visible"):
            for rel, it in self._tree_rels.items():
                if it.data(0, Qt.UserRole) != kind:
                    continue
                if kind == "optional":
                    it.setCheckState(0, Qt.Checked if rel in extra else Qt.Unchecked)
                else:
                    it.setCheckState(0, Qt.Checked)
        self.file_tree.blockSignals(False)
        self._loading_list = False
        self._update_folder_states()

    def _file_tree_changed(self, item: QTreeWidgetItem, col: int) -> None:
        if self._loading_list or self._loading:
            return
        kind = item.data(0, Qt.UserRole)
        if kind in ("required", "visible", "info"):
            if kind in ("required", "visible") and item.checkState(0) != Qt.Checked:
                self._loading_list = True
                item.setCheckState(0, Qt.Checked)
                self._loading_list = False
            return
        if kind == "folder":
            # clicking a folder checks/unchecks all optional descendants; required
            # and visible-test files stay checked.  Parent folder tristate is
            # recomputed bottom-up in _update_folder_states (no Qt auto-tristate,
            # which would echo the partial state back as a user click).
            target = Qt.Unchecked if item.checkState(0) == Qt.Unchecked else Qt.Checked
            self._loading_list = True
            def walk(it: QTreeWidgetItem):
                for i in range(it.childCount()):
                    ch = it.child(i)
                    ckind = ch.data(0, Qt.UserRole)
                    if ckind == "folder":
                        ch.setCheckState(0, target)
                        walk(ch)
                    elif ckind == "optional":
                        ch.setCheckState(0, target)
            walk(item)
            self._loading_list = False
        self._apply_tree_extra()

    def _apply_tree_extra(self) -> None:
        checked = []
        for rel in gc.list_repo_files():
            it = self._tree_rels.get(rel)
            if (it is not None and it.data(0, Qt.UserRole) == "optional"
                    and it.checkState(0) == Qt.Checked):
                checked.append(rel)
        text = ", ".join(checked)
        self._loading = True
        self.widgets["extra_context"].setText(text)
        self._loading = False
        self.cfg["extra_context"] = text
        self._update_folder_states()
        self.refresh_command_preview()
        self._debounce.start()

    def _set_all_extra(self, checked: bool) -> None:
        if not hasattr(self, "file_tree"):
            return
        self._loading_list = True
        self.file_tree.blockSignals(True)
        for rel, it in self._tree_rels.items():
            if it.data(0, Qt.UserRole) == "optional":
                it.setCheckState(0, Qt.Checked if checked else Qt.Unchecked)
        self.file_tree.blockSignals(False)
        self._loading_list = False
        self._apply_tree_extra()

    def _file_tree_selected(self, current: QTreeWidgetItem | None, previous: QTreeWidgetItem | None) -> None:
        if current is None:
            return
        if current.data(0, Qt.UserRole) == "folder":
            return
        self._show_selected_file(current)

    def _file_content_for(self, rel: str) -> tuple[str, str, str]:
        """Return (display_path, language_rel, content) for a tree file item."""
        task_id = str(self.cfg.get("task") or gc.default_task_id())
        task_dir = gc.TASKS / task_id
        if rel == "task/task.json":
            p = task_dir / "task.json"
            return rel, "task.json", (p.read_text(encoding="utf-8", errors="replace") if p.exists() else "")
        if rel == "task/spec.md":
            try:
                task = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                task = {}
            text = "# Task spec\n\n" + "\n".join(
                f"{i + 1}. {s}" for i, s in enumerate(task.get("spec") or [])) + "\n"
            return rel, "task/spec.md", text
        if rel == "task/relations.py":
            p = task_dir / "relations.py"
            return rel, "relations.py", (p.read_text(encoding="utf-8", errors="replace") if p.exists() else "")
        if rel == "task/corpus.json":
            p = task_dir / "corpus.json"
            return rel, "corpus.json", (p.read_text(encoding="utf-8", errors="replace") if p.exists() else "")
        if rel.startswith("tests/test_ls_visible_"):
            orig = rel[len("tests/test_ls_visible_"):]
            p = task_dir / "visible" / orig
            return rel, rel, (p.read_text(encoding="utf-8", errors="replace") if p.exists() else "")
        p = gc.REPO / rel
        return rel, rel, (p.read_text(encoding="utf-8", errors="replace") if p.exists() else "")

    def _show_selected_file(self, item: QTreeWidgetItem) -> None:
        rel = str(item.data(0, Qt.UserRole + 1) or "")
        if not rel:
            return
        try:
            _, lang_rel, text = self._file_content_for(rel)
        except OSError as exc:
            text, lang_rel = f"Could not read {rel}: {exc}", rel
        self._viewed_file_rel = rel
        spans = gh.spans_for_file(lang_rel, text)
        self.file_view_label.setText(
            f"{rel} · {len(text):,} chars · {len(text.splitlines())} lines · "
            + (Path(lang_rel).suffix or "text"))
        self.file_view.setPlainText(text)
        self.file_highlighter.set_spans(spans)
        self._update_file_status()
        self.input_view_tabs.setCurrentIndex(1)

    def refresh_input_preview(self) -> None:
        if not hasattr(self, "input_preview"):
            return
        self._config_from_widgets()
        view = self.preview_view.currentData() if hasattr(self, "preview_view") else "executor"
        try:
            info = gc.build_input_preview(self.cfg, view=view)
        except Exception as exc:
            self.input_preview.setPlainText(f"Could not build preview: {exc}")
            self.input_stats.setText("preview error")
            self.input_warn.setText(str(exc))
            return
        self.input_info = info
        self.input_preview.setPlainText(info["text"])
        self.input_highlighter.set_spans(
            gh.prompt_spans(info["text"], blocks=info.get("highlight_blocks")))
        self.input_stats.setText(
            f"{len(info['files'])} files · {info['chars']:,} chars · "
            f"≈{info['tokens_est']:,} tokens / {info['ctx_tokens']:,} ctx "
            f"({info['raw_usage_pct']:.1f}% of window)")
        self.ctx_bar.setValue(int(min(100, max(0, info["raw_usage_pct"]))))
        self.ctx_bar.setFormat(f"{info['raw_usage_pct']:.1f}% of context window used")
        self.input_warn.setText("  •  ".join(info["warnings"]))

    def _copy_input(self) -> None:
        if self.input_preview:
            QApplication.clipboard().setText(self.input_preview.toPlainText())
            self.input_warn.setText("Full input copied to clipboard")

    def _save_input_preview(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save model input preview",
                                              str(gc.ROOT / "results" / "input_preview.txt"),
                                              "Text (*.txt)")
        if path:
            Path(path).write_text(self.input_preview.toPlainText(), encoding="utf-8")
            self.input_warn.setText(f"Saved preview to {path}")

    # ------------------------------------------------------------------
    # Alignment questions (live)
    # ------------------------------------------------------------------
    def _update_alignment_tab_title(self) -> None:
        if not hasattr(self, "tabs"):
            return
        n = len(self.pending_questions)
        self.tabs.setTabText(self._align_tab_idx,
                             f"Alignment Questions ({n})" if n else "Alignment Questions")
        if hasattr(self, "question_dock"):
            self.question_dock.setWindowTitle(
                f"Alignment Questions ({n})" if n else "Alignment Questions")
        for frame, lbl in getattr(self, "_alignment_banners", []):
            frame.setVisible(n > 0)
            if n > 0:
                if self.running:
                    lbl.setText(
                        f"{n} alignment question(s) are waiting \u2014 answer them in the side "
                        f"panel; the model is paused.")
                else:
                    lbl.setText(
                        f"{n} pending alignment question(s) \u2014 answer them in the side panel.")

    def _clear_question_widgets(self) -> None:
        while self.questions_layout.count():
            item = self.questions_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.question_edits = {}
        self._wrapped_labels = []

    def _fit_question_heights(self) -> None:
        """Give word-wrapped question labels their full height inside the scroll area.

        QScrollArea + heightForWidth labels can otherwise shrink cards below
        their wrapped text height, clipping the question/why text.
        """
        labels = getattr(self, "_wrapped_labels", None)
        if not labels:
            return
        vp = self.questions_scroll.viewport().width()
        avail = max(240, vp - 64) if vp > 100 else 560
        for lbl in labels:
            try:
                # Reset any previous minimum before measuring: QLabel.heightForWidth
                # includes the current minimumHeight, so measuring with it in place
                # grows every label by +2px on each call (cards drift downward).
                lbl.setMinimumHeight(0)
                h = lbl.heightForWidth(avail)
                if h <= 0:
                    h = lbl.sizeHint().height()
                lbl.setMinimumHeight(max(16, h + 2))
            except RuntimeError:
                pass
        self.questions_layout.activate()
        self.questions_host.setMinimumHeight(self.questions_layout.sizeHint().height() + 8)
        self.questions_host.updateGeometry()

    def _set_pending_questions(self, questions: list[dict], status: str = "pending",
                               answers: dict | None = None) -> None:
        if not hasattr(self, "questions_layout"):
            return
        preserve = {qid: e.text() for qid, e in self.question_edits.items()}
        self._clear_question_widgets()
        if status in ("answered", "none") or not questions:
            self.pending_questions = []
            self._wrapped_labels = []
            if hasattr(self, "question_dock"):
                self.question_dock.hide()
            lbl = QLabel("All questions answered; alignment continuing." if status == "answered"
                         else "No pending questions.")
            lbl.setWordWrap(True)
            self.questions_layout.addWidget(lbl)
            self.questions_layout.addStretch(1)
            self.save_live_btn.setEnabled(False)
            self._update_alignment_tab_title()
            return
        normalized = []
        for idx, q in enumerate(questions):
            qid = str(q.get("id") or f"Q{idx + 1}")
            text = str(q.get("text") or q.get("question") or "")
            why = str(q.get("why") or "")
            opts = [str(o) for o in (q.get("options") or [])]
            normalized.append({"id": qid, "text": text, "why": why, "options": opts,
                               "default": q.get("default")})
            box = QFrame()
            box.setObjectName("questionCard")
            box.setStyleSheet(self._question_card_qss())
            box.setFrameShape(QFrame.StyledPanel)
            box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            bl = QVBoxLayout(box)
            lbl = QLabel(f"{qid}: {text}")
            lbl.setWordWrap(True)
            lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            f = lbl.font()
            f.setBold(True)
            lbl.setFont(f)
            bl.addWidget(lbl)
            if why:
                wl = QLabel("Why: " + why)
                wl.setWordWrap(True)
                wl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
                wl.setStyleSheet(f"color:{self._ui_colors()['muted']};")
                bl.addWidget(wl)
            edit = QLineEdit()
            val = (answers or {}).get(qid) or preserve.get(qid) or ""
            edit.setText(str(val))
            edit.setPlaceholderText("Your answer")
            if opts:
                # one option per row so long suggestions are never clipped
                for opt in opts[:5]:
                    b = QPushButton(opt)
                    b.setToolTip("Use this answer: " + opt)
                    b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                    b.setStyleSheet("text-align: left; padding: 3px 6px;")
                    b.clicked.connect(lambda _=False, e=edit, o=opt: e.setText(o))
                    bl.addWidget(b)
            bl.addWidget(edit)
            self.questions_layout.addWidget(box)
            self.question_edits[qid] = edit
            self._wrapped_labels.extend([lbl] + ([wl] if why else []))
        self.questions_layout.addStretch(1)
        self.pending_questions = normalized
        self.save_live_btn.setEnabled(True)
        self._update_alignment_tab_title()
        self._fit_question_heights()
        QTimer.singleShot(0, self._fit_question_heights)
        if hasattr(self, "question_dock"):
            self.question_dock.setWindowTitle(f"Alignment Questions ({len(normalized)})")
            if self._prefs.get("auto_open_questions", True):
                self.question_dock.show()
                try:
                    self.resizeDocks([self.question_dock], [460], Qt.Horizontal)
                except Exception:
                    pass
            QTimer.singleShot(0, self._fit_question_heights)

    def _save_live_answers(self) -> None:
        if not self.pending_questions:
            return
        self._config_from_widgets()
        answers = {qid: edit.text().strip() for qid, edit in self.question_edits.items()}
        if self.running and self.live_wait_cb.isChecked():
            path = gc.live_answers_path(self.cfg)
        else:
            out = gc._resolve(self.cfg, self.cfg.get("output") or "results/gui_run.json")
            path = out.with_suffix(".answers.json")
        try:
            gc.save_answers(path, answers, self.pending_questions)
        except OSError as exc:
            self.align_status.setText(f"Could not save answers: {exc}")
            return
        self._loading = True
        self.widgets["answers"].setText(str(path))
        self._loading = False
        self.cfg["answers"] = str(path)
        self.refresh_command_preview()
        self._append_activity(f"answers saved: {path}")
        self.align_status.setText(
            f"Answers saved to {path}" + (" — model should resume shortly" if self.running else
                                          " — rerun (or it will be reused if still pending)"))

    def _on_event(self, ev: dict) -> None:
        t = ev.get("event")
        ts = time.strftime("%H:%M:%S", time.localtime(float(ev.get("ts") or time.time())))
        line = None
        if t == "run_start":
            line = (f"run start task={ev.get('task')} mode={ev.get('mode')} "
                    f"protocol={ev.get('protocol')} planned_changes={ev.get('planned_changes_chars')} chars")
        elif t == "design_start":
            line = f"design start (clarifications {ev.get('clarifications')}, planned_changes={ev.get('planned_changes_chars')} chars)"
        elif t == "design_stage":
            line = f"design stage {ev.get('stage')}: ok={ev.get('ok')} count={ev.get('count')}"
        elif t == "alignment":
            line = (f"alignment verdict={ev.get('verdict')} issues={ev.get('issues')} "
                    f"questions={ev.get('questions')} dropped={ev.get('dropped')}")
        elif t == "questions":
            qs = ev.get("questions") or []
            if qs:
                line = "QUESTIONS (" + str(ev.get("status")) + "): " + " | ".join(
                    f"{q.get('id')}: {q.get('text')}" for q in qs[:4])
            else:
                line = f"questions: {ev.get('status')}"
        elif t == "clarifications":
            line = f"clarifications supplied: {len(ev.get('items') or [])}"
        elif t == "alignment_wait":
            line = f"waiting for live answers up to {float(ev.get('timeout_s') or 0):.0f}s -> {ev.get('file')}"
        elif t == "alignment_answers":
            line = f"live answers received: {ev.get('ids')}"
        elif t == "alignment_wait_timeout":
            line = "live wait timed out; design will stop with questions pending"
        elif t == "survey_unknowns":
            unk = ev.get("unknowns") or []
            line = "phase %s survey questions: %s" % (
                ev.get("phase"), " | ".join(unk) if unk else "(none)")
        elif t == "phase_plan":
            line = f"phase {ev.get('phase')} plan directives: {len(ev.get('directives') or [])}"
        elif t == "phase_start":
            line = f"phase {ev.get('phase')} start: {ev.get('goal')}"
        elif t == "edits":
            line = (f"phase {ev.get('phase')} edits applied={len(ev.get('applied') or [])} "
                    f"rejected={len(ev.get('rejected') or [])}")
        elif t == "agent_test":
            r = ev.get("result") or {}
            line = (f"phase {ev.get('phase')} agent test: written={r.get('written')} "
                    f"passed={r.get('passed_now')} discarded={r.get('discarded')} note={r.get('note')}")
        elif t == "phase_gate":
            line = f"phase {ev.get('phase')} gate exit={ev.get('exit')}"
        elif t == "phase_oracle":
            line = (f"phase {ev.get('phase')} oracle ok={ev.get('ok')} "
                    f"invariant_failures={ev.get('invariant_failures')}")
        elif t == "repair":
            line = (f"phase {ev.get('phase')} repair #{ev.get('attempt')}: "
                    f"applied={ev.get('applied')} rejected={ev.get('rejected')} gate={ev.get('gate_exit')}")
        elif t == "design_result":
            line = (f"design result: status={ev.get('status')} rounds={ev.get('rounds')} "
                    f"reqs={ev.get('requirements')} tests={ev.get('tests')} phases={ev.get('phases')}")
        elif t == "phase_end":
            line = f"phase {ev.get('phase')} end gate={ev.get('gate_exit')} oracle_ok={ev.get('oracle_ok')}"
        elif t == "run_end":
            line = (f"RUN END outcome={ev.get('outcome')} ok={ev.get('ok')} "
                    f"elapsed={ev.get('elapsed_s')}s")
        if line:
            self.alignment_feed.appendPlainText(f"[{ts}] {line}")
        status = self._live_status_for_event(ev)
        if status:
            self._set_live_status(status)

    def refresh_alignment(self, force: bool = False) -> None:
        if not hasattr(self, "alignment_feed"):
            return
        had_pending = bool(getattr(self, "pending_questions", []))
        self._config_from_widgets()
        out_path = gc._resolve(self.cfg, self.cfg.get("output") or "results/gui_run.json")
        events_path = out_path.with_suffix(".events.jsonl")
        q_path = out_path.with_suffix(".questions.json")
        if events_path.exists():
            try:
                size = events_path.stat().st_size
            except OSError:
                size = 0
            if size < self._event_offset:
                self._event_offset = 0
            if size > self._event_offset:
                try:
                    with open(events_path, "r", encoding="utf-8", errors="replace") as fh:
                        fh.seek(self._event_offset)
                        chunk = fh.read()
                        self._event_offset = fh.tell()
                    for line in chunk.splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            self._on_event(json.loads(line))
                        except json.JSONDecodeError:
                            continue
                except OSError:
                    pass
        if q_path.exists():
            try:
                st = q_path.stat()
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                sig = None
            if sig and (sig != self._questions_sig or force):
                self._questions_sig = sig
                data = None
                try:
                    data = json.loads(q_path.read_text(encoding="utf-8", errors="replace"))
                except (OSError, json.JSONDecodeError):
                    pass
                if isinstance(data, dict):
                    status = str(data.get("status") or "pending")
                    qs = data.get("questions")
                    if not isinstance(qs, list):
                        qs = [{"id": c.get("id"), "text": c.get("question"),
                               "why": c.get("why"), "options": c.get("options") or [],
                               "default": c.get("default")}
                              for c in (data.get("clarifications") or [])]
                    answers = {str(c.get("id")): c.get("answer")
                               for c in (data.get("clarifications") or []) if c.get("answer")}
                    self.align_path_label.setText(f"questions file: {q_path}")
                    if status == "pending" and qs:
                        self._set_pending_questions(qs, status="pending", answers=answers)
                    elif status == "answered":
                        self._set_pending_questions([], status="answered")
                        self.align_status.setText("Answers received; alignment is continuing")
        if self.pending_questions:
            if self.running and self.live_wait_cb.isChecked():
                self.align_status.setText(
                    f"Model is waiting for your answers — {len(self.pending_questions)} pending · "
                    f"save to {gc.live_answers_path(self.cfg)}")
                self.align_path_label.setText(f"live answers: {gc.live_answers_path(self.cfg)}")
            elif self.running:
                self.align_status.setText(
                    f"{len(self.pending_questions)} pending question(s) — model is running "
                    f"(live wait is off; answer below and pass the saved file as --answers)")
            else:
                self.align_status.setText(
                    f"{len(self.pending_questions)} pending question(s) — answer below and "
                    f"Save answers (live wait resumes the model when it is running)")
        elif not self.running and not self.align_status.text().startswith("Answers received"):
            self.align_status.setText("No pending questions")
        self._update_alignment_tab_title()
        _ = had_pending  # kept for signature stability; questions now pop out in the side panel

    # ------------------------------------------------------------------
    # Launch / stop / monitor
    # ------------------------------------------------------------------
    def start_run(self) -> None:
        if self.running:
            return
        self._config_from_widgets()
        # persist planned changes before building the command
        if str(self.cfg.get("planned_changes") or "").strip():
            try:
                gc.save_planned_changes(self.cfg)
            except OSError as exc:
                QMessageBox.warning(self, "Planned changes", f"Could not save planned changes: {exc}")
                return
        out_path = gc._resolve(self.cfg, self.cfg.get("output") or "results/gui_run.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # clear previous live answers so stale answers cannot be consumed
        if self.cfg.get("live_wait", True):
            try:
                lp = gc.live_answers_path(self.cfg)
                if lp.exists():
                    lp.unlink()
            except OSError:
                pass
        # clear previous view state
        self.job_id = None
        self.job_log_path = None
        self.run_proc = None
        self.direct_log_path = None
        self.workspace = None
        self.selected_rel = None
        self.summary = None
        self._result_sig = None
        self._file_sig = None
        self._diff_sig = None
        self._change_seen = {}
        self._gate_sig = ""
        self._job_terminal_logged = False
        self.launch_time = time.time()
        self.changed_list.clear()
        self.diff_view.setHtml("")
        self.result_view.setPlainText("")
        self.activity_view.clear()
        self.answers_btn.setEnabled(False)
        self.ws_label.setText("Workspace: (waiting for run to start)")
        self._last_activity = ""
        self._event_offset = 0
        self._questions_sig = None
        if hasattr(self, "alignment_feed"):
            self.alignment_feed.clear()
        self._set_pending_questions([], status="none")
        self.align_status.setText("Run starting — waiting for model/alignment events")
        self._reset_agent_log_state()
        self._set_live_status(
            f"Launching run \u00b7 task {self.cfg.get('task')} \u00b7 mode {self.cfg.get('mode')} "
            f"\u00b7 protocol {self.cfg.get('protocol')}")
        self._append_activity(f"Launching: {self.cfg.get('task')} mode={self.cfg.get('mode')} "
                              f"protocol={self.cfg.get('protocol')}")
        if self.cfg.get("use_gpuq", True):
            cmd = gc.launch_command(self.cfg)
            try:
                proc = subprocess.run(cmd, cwd=str(gc.ROOT), capture_output=True,
                                      text=True, timeout=60)
            except Exception as exc:
                self._append_activity(f"gpuq submit failed: {exc}")
                self.status_label.setText("gpuq submit failed")
                return
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            m = re.search(r"job-[0-9a-f]+", out)
            if not m:
                self._append_activity(f"gpuq submit error: {out.strip()[:300]}")
                self.status_label.setText("gpuq submit error (see Activity)")
                return
            self.job_id = m.group(0)
            self._append_activity(f"submitted to gpuq: {self.job_id}")
            self.status_label.setText(f"Queued/running: {self.job_id}")
        else:
            log_dir = gc.ROOT / "buildchain" / "gui_runs"
            log_dir.mkdir(parents=True, exist_ok=True)
            self.direct_log_path = log_dir / f"{out_path.stem}-{int(time.time())}.log"
            env = dict(os.environ)
            env.update(gc.env_for(self.cfg))
            fh = open(self.direct_log_path, "w", encoding="utf-8", errors="replace")
            try:
                self.run_proc = subprocess.Popen(
                    gc.args_for(self.cfg), cwd=str(gc.ROOT), stdout=fh, stderr=subprocess.STDOUT,
                    env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
            except Exception as exc:
                self._append_activity(f"launch failed: {exc}")
                self.status_label.setText("launch failed")
                return
            finally:
                fh.close()
            self._append_activity(f"direct process pid={self.run_proc.pid}")
            self.status_label.setText(f"Running pid {self.run_proc.pid}")
        self.running = True
        self.launch_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        if self.auto_refresh.isChecked():
            self._timer.start()
        self.tabs.setCurrentIndex(5)

    def stop_run(self) -> None:
        if not self.running:
            return
        if self.job_id:
            try:
                subprocess.run([str(self.cfg.get("gpuq_cmd") or gc.GPUQ), "cancel", self.job_id],
                               capture_output=True, text=True, timeout=30)
                self._append_activity(f"cancel requested for {self.job_id}")
            except Exception as exc:
                self._append_activity(f"cancel failed: {exc}")
        elif self.run_proc is not None:
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.run_proc.pid)],
                                   capture_output=True, timeout=30)
                else:
                    self.run_proc.terminate()
                self._append_activity("killed direct process tree")
            except Exception as exc:
                self._append_activity(f"stop failed: {exc}")
        self.status_label.setText("Stopped by user")
        self._set_live_status("Stopped by user")
        self.running = False
        self.launch_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def _api_job(self, job_id: str) -> dict | None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:8765/api/jobs/{job_id}", timeout=3) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            return None

    def _tick(self) -> None:
        if self.running:
            if self.job_id:
                job = self._api_job(self.job_id)
                if job:
                    status = job.get("status")
                    self.status_label.setText(f"gpuq {self.job_id}: {status}")
                    self.job_log_path = job.get("log_path") or self.job_log_path
                    if status in ("succeeded", "failed", "cancelled") and not self._job_terminal_logged:
                        self._job_terminal_logged = True
                        self.running = False
                        self.launch_btn.setEnabled(True)
                        self.stop_btn.setEnabled(False)
                        self._append_activity(
                            f"job {status} exit={job.get('exit_code')} error={job.get('error')}")
            elif self.run_proc is not None:
                rc = self.run_proc.poll()
                if rc is not None:
                    self.running = False
                    self.launch_btn.setEnabled(True)
                    self.stop_btn.setEnabled(False)
                    self.status_label.setText(f"Finished (exit {rc})")
                    self._append_activity(f"process exited rc={rc}")
        self.refresh_changes()
        self.refresh_alignment()
        self.refresh_agent_log()
        if self.running:
            self._render_live_status()

    def _append_activity(self, msg: str) -> None:
        if not hasattr(self, "activity_view"):
            return
        ts = time.strftime("%H:%M:%S")
        self.activity_view.appendPlainText(f"[{ts}] {msg}")

    def _find_workspace(self) -> Path | None:
        task = str(self.cfg.get("task") or gc.default_task_id())
        runs = gc.ROOT / "agent" / "runs"
        if not runs.exists() or self.launch_time is None:
            return None
        prefix = f"ls{task}-"
        best: Path | None = None
        best_t = 0.0
        for p in runs.iterdir():
            if not p.is_dir() or not p.name.startswith(prefix):
                continue
            if "-gate-" in p.name or p.name.endswith("-base") or p.name.endswith("-mm"):
                continue
            try:
                m = p.stat().st_mtime
            except OSError:
                continue
            if m >= self.launch_time - 5 and m >= best_t:
                best, best_t = p, m
        return best

    def refresh_changes(self, force: bool = False) -> None:
        if not hasattr(self, "changed_list"):
            return
        out_path = gc._resolve(self.cfg, self.cfg.get("output") or "results/gui_run.json")
        if out_path.exists():
            st = out_path.stat()
            sig = (str(out_path), st.st_mtime_ns, st.st_size)
            if sig != self._result_sig or force:
                self._result_sig = sig
                summary = gc.summarize_run_result(out_path)
                if summary:
                    self.summary = summary
                    self._render_result(summary)
                    if summary.get("workspace") and Path(summary["workspace"]).exists():
                        self.workspace = Path(summary["workspace"])
                    self._append_activity(
                        f"result: outcome={summary.get('outcome')} ok={summary.get('ok')} "
                        f"elapsed={summary.get('elapsed_s')}s")
                    self._update_answers_button()
                    if summary.get("questions") and not self.pending_questions:
                        self._set_pending_questions(summary["questions"], status="pending")
        if self.workspace is None and self.launch_time is not None:
            ws = self._find_workspace()
            if ws is not None:
                self.workspace = ws
                self._append_activity(f"workspace: {ws}")
                self._file_sig = None
                self._change_seen = {}
        if self.workspace is None:
            self.ws_label.setText("Workspace: —")
        else:
            self.ws_label.setText(f"Workspace: {self.workspace}")
            task_dir = gc.TASKS / str(self.cfg.get("task") or gc.default_task_id())
            files = gc.discover_changed_files(self.workspace, task_dir)
            sig = tuple((f["path"], f["status"], f["added"], f["removed"], round(f["mtime"], 3))
                        for f in files)
            if sig != self._file_sig or force:
                self._file_sig = sig
                self._rebuild_changed_list(files)
                for f in files:
                    prev = self._change_seen.get(f["path"])
                    cur = (f["status"], f["added"], f["removed"])
                    if prev != cur:
                        self._change_seen[f["path"]] = cur
                        self._append_activity(
                            f"{f['status']} {f['path']}  +{f['added']} -{f['removed']}")
            self._refresh_gate_log()
            self._refresh_selected_diff()
        self._refresh_run_log()

    def _rebuild_changed_list(self, files: list[dict]) -> None:
        cur_rel = self.selected_rel
        self.changed_list.blockSignals(True)
        self.changed_list.clear()
        row_to_select = None
        for i, f in enumerate(files):
            text = f"{f['status']}  {f['path']}   +{f['added']} -{f['removed']}"
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, f["path"])
            self.changed_list.addItem(it)
            if f["path"] == cur_rel:
                row_to_select = i
        self.changed_list.blockSignals(False)
        if row_to_select is None and files:
            row_to_select = 0
        if row_to_select is not None:
            self.changed_list.setCurrentRow(row_to_select)
            self.selected_rel = files[row_to_select]["path"]
        elif not files:
            self.selected_rel = None
            self.diff_view.setHtml("<i>No changes yet.</i>")

    def _on_change_selected(self, row: int) -> None:
        it = self.changed_list.item(row) if row >= 0 else None
        self.selected_rel = it.data(Qt.UserRole) if it is not None else None
        self._diff_sig = None
        self._refresh_selected_diff()

    def _refresh_selected_diff(self) -> None:
        if self.workspace is None or not self.selected_rel:
            return
        task_dir = gc.TASKS / str(self.cfg.get("task") or gc.default_task_id())
        ws = self.workspace
        rel = self.selected_rel
        try:
            m = (ws / rel).stat().st_mtime_ns if (ws / rel).exists() else 0
        except OSError:
            m = 0
        sig = (str(ws), rel, m)
        if sig == self._diff_sig:
            return
        self._diff_sig = sig
        try:
            d = gc.compute_diff(ws, task_dir, rel)
        except Exception as exc:
            self.diff_view.setHtml(f"<pre>{html.escape(str(exc))}</pre>")
            return
        parts = ['<pre style="font-family:Consolas,monospace; font-size:10pt; margin:0; '
                 'color:#d4d4d4; background-color:#1e1e1e;">']
        for line in (d["diff"] or "(no textual diff)").splitlines():
            esc = html.escape(line)
            if line.startswith("+++") or line.startswith("---"):
                parts.append(f'<span style="color:#8b949e;font-weight:bold;">{esc}</span>')
            elif line.startswith("@@"):
                parts.append(f'<span style="color:#7dcfff;background-color:#1b2a3a;">{esc}</span>')
            elif line.startswith("+"):
                parts.append(f'<span style="color:#b5f4c0;background-color:#1f3b24;">{esc}</span>')
            elif line.startswith("-"):
                parts.append(f'<span style="color:#ffb4b4;background-color:#4a1f1f;">{esc}</span>')
            else:
                parts.append(esc)
            parts.append("\n")
        parts.append("</pre>")
        self.diff_view.setHtml("".join(parts))

    def _refresh_gate_log(self) -> None:
        if self.workspace is None:
            return
        best = None
        for name in (".gate-phase.log", ".gate-final.log"):
            p = self.workspace / name
            if p.exists():
                try:
                    if best is None or p.stat().st_mtime >= best.stat().st_mtime:
                        best = p
                except OSError:
                    pass
        if best is None:
            return
        try:
            lines = best.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        except OSError:
            return
        tail = lines[-8:]
        sig = f"{best.name}:{len(lines)}:" + "|".join(tail[-2:])
        if sig == self._gate_sig:
            return
        self._gate_sig = sig
        self._append_activity(f"--- {best.name} (tail) ---")
        for ln in tail:
            self._append_activity(f"  {ln[:240]}")

    def _refresh_run_log(self) -> None:
        log_path = None
        if self.job_id and self.job_log_path:
            log_path = Path(self.job_log_path)
        elif self.direct_log_path and self.direct_log_path.exists():
            log_path = self.direct_log_path
        if log_path is None or not log_path.exists():
            return
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        except OSError:
            return
        tail = " | ".join(lines[-2:]) if lines else ""
        if tail and tail != self._last_activity:
            self._last_activity = tail
            self._append_activity(f"log: {tail[:240]}")

    def _render_result(self, s: dict) -> None:
        lines = [
            f"OUTCOME: {s.get('outcome')}   ok={s.get('ok')}   elapsed={s.get('elapsed_s')}s",
            f"reasons: {'; '.join(s.get('reasons') or [])}",
            f"task={s.get('task')} mode={s.get('mode')} protocol={s.get('protocol')}",
            f"gates: visible={s.get('visible_exit')} hidden={s.get('hidden_exit')}",
            f"oracle: ok={s.get('oracle_ok')} counts={s.get('oracle_counts')}",
            f"corpus: ok={s.get('corpus_ok')} regressions={s.get('corpus_regressions')}",
            f"integrity: ok={s.get('integrity_ok')} tamper={s.get('integrity_tamper')}",
            f"design: status={s.get('design_status')} rounds={s.get('design_rounds')} "
            f"elapsed={s.get('design_elapsed_s')}s reqs={s.get('design_requirements')} "
            f"tests={s.get('design_tests')} phases={s.get('design_phases')}",
            f"design clarifications used: {len(s.get('clarifications') or [])}",
        ]
        for ph in s.get("phases") or []:
            lines.append(
                f"  phase {ph.get('phase')}: gate={ph.get('gate_exit')} oracle_ok={ph.get('oracle_ok')} "
                f"applied={ph.get('applied')} rejected={ph.get('rejected')}")
        lines += [
            f"repairs: calls={s.get('repair_calls')} applied={s.get('repair_applied')} "
            f"rejected={s.get('repair_rejected')}",
            f"agent tests: kept={s.get('agent_tests_kept')}/{s.get('agent_tests')}",
            f"mutation: killed={s['mutation']['killed']}/{s['mutation']['total']} "
            f"survived={s['mutation']['survived']} uncovered={s['mutation']['uncovered']}",
        ]
        qs = s.get("questions") or []
        if qs:
            lines.append(f"\nPENDING CLARIFICATION QUESTIONS ({len(qs)}):")
            for q in qs:
                lines.append(f"  {q.get('id')}: {q.get('text') or q.get('question')}")
                if q.get("options"):
                    lines.append(f"      options: {' | '.join(q['options'])}")
                if q.get("why"):
                    lines.append(f"      why: {q['why']}")
            lines.append("Use 'Fill answers…' or the Alignment Questions tab to answer.")
        if s.get("questions_file"):
            lines.append(f"questions file: {s['questions_file']}")
        self.result_view.setPlainText("\n".join(lines))

    def _update_answers_button(self) -> None:
        qs = (self.summary or {}).get("questions") or []
        self.answers_btn.setEnabled(bool(qs))

    def _open_answers_dialog(self) -> None:
        qs = (self.summary or {}).get("questions") or self.pending_questions
        if not qs:
            QMessageBox.information(self, "Answers", "No pending clarification questions.")
            return
        out_path = gc._resolve(self.cfg, self.cfg.get("output") or "results/gui_run.json")
        default = str(out_path.with_suffix(".answers.json"))
        dlg = AnswersDialog(qs, default, self)
        if dlg.exec() and dlg.saved_path:
            self._loading = True
            self.widgets["answers"].setText(dlg.saved_path)
            self._loading = False
            self.cfg["answers"] = dlg.saved_path
            self.refresh_command_preview()
            self._debounce.start()
            self._append_activity(f"answers saved: {dlg.saved_path}")
            self.status_label.setText("Answers saved; rerun with the same button")

    def _choose_result_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load result JSON",
                                              str(gc.ROOT / "results"), "JSON (*.json)")
        if not path:
            return
        self._loading = True
        self.widgets["output"].setText(path)
        self._loading = False
        self.cfg["output"] = path
        self._result_sig = None
        self._question_sig_reset()
        self.summary = None
        summary = gc.summarize_run_result(path)
        if summary:
            self.summary = summary
            self._render_result(summary)
            self._update_answers_button()
            if summary.get("workspace") and Path(summary["workspace"]).exists():
                self.workspace = Path(summary["workspace"])
            self._file_sig = None
            self._change_seen = {}
            if summary.get("questions"):
                self._set_pending_questions(summary["questions"], status="pending")
            self._append_activity(f"loaded result {Path(path).name}: outcome={summary.get('outcome')}")
            self.refresh_changes(force=True)
            self.refresh_alignment(force=True)
            self._reset_agent_log_state()
            self.refresh_agent_log(force=True)
        else:
            self.result_view.setPlainText(f"Could not parse result file:\n{path}")

    def _question_sig_reset(self) -> None:
        self._questions_sig = None
        self._event_offset = 0
        if hasattr(self, "alignment_feed"):
            self.alignment_feed.clear()
        self._set_pending_questions([], status="none")

    def _choose_workspace(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select run workspace",
                                                str(gc.ROOT / "agent" / "runs"))
        if path:
            self.workspace = Path(path)
            self._file_sig = None
            self._diff_sig = None
            self._change_seen = {}
            self._gate_sig = ""
            self._append_activity(f"workspace set: {path}")
            self.refresh_changes(force=True)

    def closeEvent(self, event) -> None:
        if (self._prefs_explicit or self._persist_prefs) and self._prefs.get("remember_layout"):
            p = dict(self._prefs)
            p["window_width"] = int(self.width())
            p["window_height"] = int(self.height())
            p["last_tab"] = int(self.tabs.currentIndex())
            try:
                gp.save(self._prefs_path, p)
                self._prefs = gp.sanitize(p)
            except OSError:
                pass
        super().closeEvent(event)

    def load_demo(self, ws: str | None, out: str | None) -> None:
        """Populate the window from an existing workspace/result (demo/screenshots)."""
        if out:
            self._loading = True
            self.widgets["output"].setText(out)
            self._loading = False
            self.cfg["output"] = out
            self._result_sig = None
            self._questions_sig = None
            self._event_offset = 0
            if hasattr(self, "alignment_feed"):
                self.alignment_feed.clear()
            self.summary = gc.summarize_run_result(out)
            if self.summary:
                self._render_result(self.summary)
                self._update_answers_button()
                if self.summary.get("questions"):
                    self._set_pending_questions(self.summary["questions"], status="pending")
        if ws:
            self.workspace = Path(ws)
        elif self.summary and self.summary.get("workspace"):
            self.workspace = Path(self.summary["workspace"])
        self._file_sig = None
        self._diff_sig = None
        self._change_seen = {}
        self._gate_sig = ""
        if self.workspace:
            self._append_activity(f"loaded workspace {self.workspace}")
        self.refresh_changes(force=True)
        self.refresh_alignment(force=True)
        self._reset_agent_log_state()
        self.refresh_agent_log(force=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="preset JSON to load at startup")
    ap.add_argument("--screenshot", default=None,
                    help="render every tab to PNG files in DIR and exit")
    ap.add_argument("--demo-workspace", default=None)
    ap.add_argument("--demo-out", default=None)
    args = ap.parse_args(argv)
    if args.screenshot:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication(sys.argv[:1])
    win = MainWindow(prefs_path=gp.DEFAULT_PATH, persist_prefs=True)
    win.resize(int(win._prefs.get("window_width", 1440)),
               int(win._prefs.get("window_height", 900)))
    if args.config:
        win.load_config_file(Path(args.config))
    if args.demo_workspace or args.demo_out:
        win.load_demo(args.demo_workspace, args.demo_out)
        win.tabs.setCurrentIndex(5)
    # Automatically load or generate codebase documentation at launch.
    win._ensure_docs()
    if args.screenshot:
        win.show()
        app.processEvents()
        outdir = Path(args.screenshot)
        outdir.mkdir(parents=True, exist_ok=True)
        names = ["run", "flags", "planned", "input", "alignment", "changes",
                 "agent_log", "documentation"]
        for i in range(win.tabs.count()):
            win.tabs.setCurrentIndex(i)
            if i == 3:
                win.refresh_input_preview()
            if i == 4:
                win.refresh_alignment(force=True)
            if i == 5:
                win.refresh_changes(force=True)
            if i == 6:
                win.refresh_agent_log()
            app.processEvents()
            pix = win.grab()
            pix.save(str(outdir / f"{i + 1}_{names[i]}.png"))
        win.tabs.setCurrentIndex(5)
        app.processEvents()
        return 0
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
