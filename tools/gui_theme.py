"""Theme system for the Qt6 harness GUI.

Supports Dark (VS Code-like), Light and High-contrast themes, with a shared
stylesheet template and palette/editor colour helpers.  No Qt imports at top
level so palette/stylesheet helpers are plain-Python testable.
"""
from __future__ import annotations

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#1e1e1e", "panel": "#252526", "panel_dark": "#181818",
        "input": "#3c3c3c", "border": "#2d2d2d", "border_soft": "#333333",
        "text": "#cccccc", "text_bright": "#ffffff", "muted": "#969696",
        "accent": "#007acc", "accent_hover": "#1177bb", "accent_text": "#ffffff",
        "accent_soft": "#094771", "selection": "#264f78", "selection_text": "#ffffff",
        "button": "#3a3d41", "button_hover": "#45494e", "button_border": "#45494e",
        "button_text": "#e0e0e0", "disabled_bg": "#2d2d2d", "disabled_text": "#6b6b6b",
        "primary": "#0e639c", "primary_border": "#1177bb", "primary_text": "#ffffff",
        "primary_hover": "#1177bb", "danger_hover": "#a1260d",
        "danger_border": "#c42b1c", "scroll": "#424242", "scroll_hover": "#4f4f4f",
        "progress_bg": "#333333", "progress_text": "#ffffff",
        "dock_title_bg": "#252526", "dock_title_fg": "#9cdcfe",
        "status_bg": "#007acc", "status_fg": "#ffffff",
        "tooltip_bg": "#252526", "tooltip_fg": "#d4d4d4", "link": "#3794ff",
        "placeholder": "#7a7a7a", "input_border": "#4a4a4a",
    },
    "light": {
        "bg": "#f4f4f4", "panel": "#ffffff", "panel_dark": "#ececec",
        "input": "#ffffff", "border": "#d4d4d4", "border_soft": "#e0e0e0",
        "text": "#2b2b2b", "text_bright": "#111111", "muted": "#666666",
        "accent": "#005fb8", "accent_hover": "#0066cc", "accent_text": "#ffffff",
        "accent_soft": "#cce5ff", "selection": "#add6ff", "selection_text": "#111111",
        "button": "#e6e6e6", "button_hover": "#dcdcdc", "button_border": "#c8c8c8",
        "button_text": "#222222", "disabled_bg": "#ececec", "disabled_text": "#999999",
        "primary": "#0067c0", "primary_border": "#007acc", "primary_text": "#ffffff",
        "primary_hover": "#007acc", "danger_hover": "#c72e0f",
        "danger_border": "#e03e1a", "scroll": "#c1c1c1", "scroll_hover": "#a6a6a6",
        "progress_bg": "#d4d4d4", "progress_text": "#222222",
        "dock_title_bg": "#ffffff", "dock_title_fg": "#005fb8",
        "status_bg": "#005fb8", "status_fg": "#ffffff",
        "tooltip_bg": "#ffffff", "tooltip_fg": "#222222", "link": "#0067c0",
        "placeholder": "#8a8a8a", "input_border": "#c8c8c8",
    },
    "contrast": {
        "bg": "#000000", "panel": "#0a0a0a", "panel_dark": "#000000",
        "input": "#111111", "border": "#ffffff", "border_soft": "#dddddd",
        "text": "#ffffff", "text_bright": "#ffffff", "muted": "#e0e0e0",
        "accent": "#ffff00", "accent_hover": "#ffff66", "accent_text": "#000000",
        "accent_soft": "#333300", "selection": "#555500", "selection_text": "#ffffff",
        "button": "#1a1a1a", "button_hover": "#333300", "button_border": "#ffffff",
        "button_text": "#ffffff", "disabled_bg": "#111111", "disabled_text": "#a0a0a0",
        "primary": "#ffff00", "primary_border": "#ffff00", "primary_text": "#000000",
        "primary_hover": "#ffff66", "danger_hover": "#ff3300",
        "danger_border": "#ff6600", "scroll": "#d0d0d0", "scroll_hover": "#ffffff",
        "progress_bg": "#222222", "progress_text": "#ffffff",
        "dock_title_bg": "#000000", "dock_title_fg": "#ffff00",
        "status_bg": "#ffff00", "status_fg": "#000000",
        "tooltip_bg": "#000000", "tooltip_fg": "#ffffff", "link": "#ffff66",
        "placeholder": "#c0c0c0", "input_border": "#888888",
    },
}

# Backwards-compatible alias for the default dark palette.
PALETTE = dict(THEMES["dark"])

_STYLE_TEMPLATE = """
QWidget {
    background-color: __BG__;
    color: __TEXT__;
}
QMainWindow { background-color: __BG__; }
QToolTip {
    background-color: __TOOLTIP_BG__; color: __TOOLTIP_FG__;
    border: 1px solid __BORDER_SOFT__; padding: 4px 6px;
}
/* ---- menus ---- */
QMenuBar {
    background-color: __PANEL__; color: __TEXT__;
    border-bottom: 1px solid __BORDER__; padding: 2px 4px;
}
QMenuBar::item { background: transparent; padding: 4px 10px; border-radius: 3px; }
QMenuBar::item:selected { background: __ACCENT_SOFT__; color: __TEXT_BRIGHT__; }
QMenu {
    background-color: __PANEL__; color: __TEXT__;
    border: 1px solid __BORDER_SOFT__; padding: 4px;
}
QMenu::item { padding: 5px 24px 5px 18px; border-radius: 3px; }
QMenu::item:selected { background: __ACCENT_SOFT__; color: __TEXT_BRIGHT__; }
QMenu::separator { height: 1px; background: __BORDER__; margin: 4px 8px; }
/* ---- tabs (editor-style) ---- */
QTabWidget::pane {
    border: 1px solid __BORDER__;
    background-color: __BG__;
    top: -1px;
}
QTabBar::tab {
    background: __PANEL__;
    color: __MUTED__;
    padding: 7px 14px;
    border: 1px solid __BORDER__;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    margin-right: 1px;
}
QTabBar::tab:selected {
    background: __BG__;
    color: __TEXT_BRIGHT__;
    border-top: 2px solid __ACCENT__;
    border-left: 1px solid __BORDER__;
    border-right: 1px solid __BORDER__;
}
QTabBar::tab:hover:!selected { background: __BUTTON_HOVER__; color: __TEXT__; }
/* ---- groups ---- */
QGroupBox {
    background-color: __PANEL__;
    border: 1px solid __BORDER__;
    border-radius: 6px;
    margin-top: 12px;
    padding: 10px 10px 8px 10px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 5px;
    color: __DOCK_TITLE_FG__;
    background-color: __BG__;
    border-radius: 2px;
}
/* ---- buttons ---- */
QPushButton {
    background: __BUTTON__;
    color: __BUTTON_TEXT__;
    border: 1px solid __BUTTON_BORDER__;
    border-radius: 4px;
    padding: 5px 11px;
    min-height: 18px;
}
QPushButton:hover { background: __BUTTON_HOVER__; border-color: __ACCENT__; }
QPushButton:pressed { background: __ACCENT__; border-color: __ACCENT__; color: __ACCENT_TEXT__; }
QPushButton:disabled { background: __DISABLED_BG__; color: __DISABLED_TEXT__; border-color: __BORDER__; }
QPushButton[primary="true"] {
    background: __PRIMARY__; border-color: __PRIMARY_BORDER__;
    color: __PRIMARY_TEXT__; font-weight: 600;
}
QPushButton[primary="true"]:hover { background: __PRIMARY_HOVER__; border-color: __ACCENT__; }
QPushButton[danger="true"]:hover { background: __DANGER_HOVER__; border-color: __DANGER_BORDER__; }
/* ---- inputs ---- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: __INPUT__;
    color: __TEXT__;
    border: 1px solid __INPUT_BORDER__;
    border-radius: 4px;
    padding: 4px 7px;
    min-height: 20px;
    selection-background-color: __SELECTION__;
    selection-color: __SELECTION_TEXT__;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 1px solid __ACCENT__;
}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    color: __DISABLED_TEXT__; background: __DISABLED_BG__;
}
QComboBox::drop-down {
    subcontrol-origin: padding; subcontrol-position: top right; width: 20px;
    border-left: 1px solid __BORDER_SOFT__;
}
QComboBox QAbstractItemView {
    background: __PANEL__; color: __TEXT__; border: 1px solid __BORDER_SOFT__;
    selection-background-color: __ACCENT_SOFT__; selection-color: __TEXT_BRIGHT__; outline: 0;
}
/* ---- editors / text ---- */
QPlainTextEdit, QTextEdit, QTextBrowser {
    background: __BG__;
    color: __TEXT__;
    border: 1px solid __BORDER__;
    border-radius: 4px;
    selection-background-color: __SELECTION__;
    selection-color: __SELECTION_TEXT__;
}
QPlainTextEdit:focus, QTextEdit:focus, QTextBrowser:focus { border-color: __ACCENT__; }
/* ---- sidebars / lists ---- */
QTreeWidget, QListWidget {
    background: __PANEL__;
    color: __TEXT__;
    border: 1px solid __BORDER__;
    border-radius: 4px;
    outline: 0;
    alternate-background-color: __PANEL__;
}
QTreeWidget::item, QListWidget::item { padding: 3px 4px; border-radius: 3px; }
QTreeWidget::item:hover, QListWidget::item:hover { background: __BUTTON_HOVER__; }
QTreeWidget::item:selected, QListWidget::item:selected {
    background: __ACCENT_SOFT__; color: __TEXT_BRIGHT__;
}
QTreeWidget::branch { background: transparent; }
QHeaderView::section {
    background: __PANEL__; color: __TEXT__; border: none; padding: 4px;
}
/* ---- scrollbars ---- */
QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar::handle:vertical {
    background: __SCROLL__; min-height: 24px; border-radius: 5px;
}
QScrollBar::handle:vertical:hover { background: __SCROLL_HOVER__; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; background: none; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0; }
QScrollBar::handle:horizontal {
    background: __SCROLL__; min-width: 24px; border-radius: 5px;
}
QScrollBar::handle:horizontal:hover { background: __SCROLL_HOVER__; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; background: none; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: none; }
/* ---- splitters, progress, status, docks ---- */
QSplitter::handle { background: __BORDER__; }
QSplitter::handle:hover { background: __ACCENT__; }
QProgressBar {
    background: __PROGRESS_BG__; border: none; border-radius: 4px;
    height: 18px; text-align: center; color: __PROGRESS_TEXT__; font-size: 8pt;
}
QProgressBar::chunk { background: __ACCENT__; border-radius: 4px; }
QCheckBox { spacing: 6px; color: __TEXT__; background: transparent; }
QCheckBox::indicator {
    width: 14px; height: 14px; border: 1px solid __BORDER__;
    border-radius: 3px; background: __INPUT__;
}
QCheckBox::indicator:hover { border-color: __ACCENT__; }
QCheckBox::indicator:checked { background: __ACCENT__; border-color: __ACCENT__; }
QCheckBox::indicator:disabled { background: __DISABLED_BG__; border-color: __BORDER__; }
QLabel { background: transparent; }
QDockWidget { color: __TEXT__; font-weight: 600; }
QDockWidget::title {
    background: __DOCK_TITLE_BG__; color: __DOCK_TITLE_FG__; padding: 7px 10px;
    text-align: left; border: 1px solid __BORDER__; border-bottom: none;
}
QDockWidget::close-button, QDockWidget::float-button {
    background: __BUTTON__; border: 1px solid __BUTTON_BORDER__; border-radius: 3px;
    width: 16px; height: 16px; margin: 2px;
}
QStatusBar { background: __STATUS_BG__; color: __STATUS_FG__; }
QStatusBar::item { border: none; }
QStatusBar QLabel { color: __STATUS_FG__; padding: 0 8px; }
QScrollArea { border: none; background: transparent; }
"""

_TOKENS = {
    "BG": "bg", "TEXT": "text", "TEXT_BRIGHT": "text_bright", "MUTED": "muted",
    "PANEL": "panel", "PANEL_DARK": "panel_dark", "INPUT": "input",
    "BORDER": "border", "BORDER_SOFT": "border_soft", "ACCENT": "accent",
    "ACCENT_HOVER": "accent_hover", "ACCENT_TEXT": "accent_text",
    "ACCENT_SOFT": "accent_soft", "SELECTION": "selection",
    "SELECTION_TEXT": "selection_text", "BUTTON": "button",
    "BUTTON_HOVER": "button_hover", "BUTTON_BORDER": "button_border",
    "BUTTON_TEXT": "button_text", "DISABLED_BG": "disabled_bg",
    "DISABLED_TEXT": "disabled_text", "PRIMARY": "primary",
    "PRIMARY_BORDER": "primary_border", "PRIMARY_TEXT": "primary_text",
    "PRIMARY_HOVER": "primary_hover", "DANGER_HOVER": "danger_hover",
    "DANGER_BORDER": "danger_border", "SCROLL": "scroll",
    "SCROLL_HOVER": "scroll_hover", "PROGRESS_BG": "progress_bg",
    "PROGRESS_TEXT": "progress_text", "DOCK_TITLE_BG": "dock_title_bg",
    "DOCK_TITLE_FG": "dock_title_fg", "STATUS_BG": "status_bg",
    "STATUS_FG": "status_fg", "TOOLTIP_BG": "tooltip_bg",
    "TOOLTIP_FG": "tooltip_fg", "INPUT_BORDER": "input_border",
}


def theme_name(name: str | None) -> str:
    n = str(name or "dark").strip().lower()
    return n if n in THEMES else "dark"


def theme_colors(name: str | None = "dark") -> dict[str, str]:
    return dict(THEMES[theme_name(name)])


def is_dark(name: str | None = "dark") -> bool:
    return theme_name(name) != "light"


def editor_colors(name: str | None = "dark") -> dict[str, str]:
    n = theme_name(name)
    if n == "light":
        return {"gutter_bg": "#ececec", "gutter_fg": "#6e7781",
                "gutter_fg_current": "#1f2328", "line_sep": "#d0d7de",
                "current_line_bg": "#eef4fb", "bg": "#ffffff", "fg": "#1f2328"}
    if n == "contrast":
        return {"gutter_bg": "#000000", "gutter_fg": "#d0d0d0",
                "gutter_fg_current": "#ffffff", "line_sep": "#ffffff",
                "current_line_bg": "#222200", "bg": "#000000", "fg": "#ffffff"}
    return {"gutter_bg": "#252526", "gutter_fg": "#858585",
            "gutter_fg_current": "#c6c6c6", "line_sep": "#333333",
            "current_line_bg": "#282828", "bg": "#1e1e1e", "fg": "#d4d4d4"}


def stylesheet(name: str = "dark") -> str:
    c = theme_colors(name)
    s = _STYLE_TEMPLATE
    for token, key in _TOKENS.items():
        s = s.replace(f"__{token}__", c.get(key, "#888888"))
    return s


STYLESHEET = stylesheet("dark")


def apply_theme(app, theme: str = "dark", ui_font_size: int = 9) -> bool:
    """Apply palette, font size and stylesheet to a QApplication.

    Returns True when the theme/font actually changed.
    """
    if app is None:
        return False
    theme = theme_name(theme)
    ui_font_size = max(8, min(16, int(ui_font_size or 9)))
    key = f"{theme}:{ui_font_size}"
    if app.property("longscope_theme_key") == key:
        return False
    from PySide6.QtGui import QColor, QFont, QPalette

    app.setStyle("Fusion")
    c = theme_colors(theme)
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(c["bg"]))
    pal.setColor(QPalette.WindowText, QColor(c["text"]))
    pal.setColor(QPalette.Base, QColor(c["bg"]))
    pal.setColor(QPalette.AlternateBase, QColor(c["panel"]))
    pal.setColor(QPalette.ToolTipBase, QColor(c["tooltip_bg"]))
    pal.setColor(QPalette.ToolTipText, QColor(c["tooltip_fg"]))
    pal.setColor(QPalette.Text, QColor(c["text"]))
    pal.setColor(QPalette.Button, QColor(c["button"]))
    pal.setColor(QPalette.ButtonText, QColor(c["button_text"]))
    pal.setColor(QPalette.BrightText, QColor(c["text_bright"]))
    pal.setColor(QPalette.Highlight, QColor(c["accent_soft"]))
    pal.setColor(QPalette.HighlightedText, QColor(c["text_bright"]))
    pal.setColor(QPalette.Link, QColor(c["link"]))
    pal.setColor(QPalette.PlaceholderText, QColor(c["placeholder"]))
    pal.setColor(QPalette.Mid, QColor(c["border"]))
    pal.setColor(QPalette.Dark, QColor(c["bg"]))
    pal.setColor(QPalette.Light, QColor(c["border"]))
    app.setPalette(pal)
    app.setFont(QFont("Segoe UI", ui_font_size))
    app.setStyleSheet(stylesheet(theme))
    app.setProperty("longscope_theme_key", key)
    app.setProperty("longscope_dark_theme", theme != "light")
    app.setProperty("longscope_theme", theme)
    return True
