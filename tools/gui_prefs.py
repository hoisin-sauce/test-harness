"""Persistent user preferences for the Qt6 harness GUI.

Plain dict model with validation; no Qt imports so it is unit-testable.
Preferences are stored as JSON (default ``buildchain/gui_prefs.json``).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "buildchain" / "gui_prefs.json"

THEMES = ("dark", "light", "contrast")
THEME_LABELS = {"dark": "Dark (VS Code)", "light": "Light", "contrast": "High contrast"}
PANEL_AREAS = ("right", "left", "bottom")
PANEL_AREA_LABELS = {"right": "Right side", "left": "Left side", "bottom": "Bottom"}

DEFAULTS: dict = {
    "theme": "dark",
    "ui_font_size": 9,
    "code_font_size": 10,
    "show_line_numbers": True,
    "wrap_file_viewer": False,
    "wrap_model_input": True,
    "tab_size": 4,
    "auto_open_questions": True,
    "question_panel_area": "right",
    "remember_layout": True,
    "last_tab": 0,
    "window_width": 1520,
    "window_height": 940,
}


def default_prefs() -> dict:
    return dict(DEFAULTS)


def _as_bool(v, default: bool) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off", ""):
            return False
        return default
    if v in (0, 1):
        return bool(v)
    return default


def _as_int(v, default: int, lo: int, hi: int) -> int:
    try:
        iv = int(v)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, iv))


def sanitize(data: dict | None) -> dict:
    d = default_prefs()
    src = data if isinstance(data, dict) else {}
    theme = str(src.get("theme", d["theme"]) or "").strip().lower()
    d["theme"] = theme if theme in THEMES else "dark"
    d["ui_font_size"] = _as_int(src.get("ui_font_size", d["ui_font_size"]),
                                d["ui_font_size"], 8, 16)
    d["code_font_size"] = _as_int(src.get("code_font_size", d["code_font_size"]),
                                  d["code_font_size"], 8, 20)
    d["show_line_numbers"] = _as_bool(src.get("show_line_numbers"),
                                      d["show_line_numbers"])
    d["wrap_file_viewer"] = _as_bool(src.get("wrap_file_viewer"),
                                     d["wrap_file_viewer"])
    d["wrap_model_input"] = _as_bool(src.get("wrap_model_input"),
                                     d["wrap_model_input"])
    tab = _as_int(src.get("tab_size", d["tab_size"]), d["tab_size"], 1, 8)
    d["tab_size"] = tab if tab in (2, 4, 8) else d["tab_size"]
    d["auto_open_questions"] = _as_bool(src.get("auto_open_questions"),
                                        d["auto_open_questions"])
    area = str(src.get("question_panel_area", d["question_panel_area"]) or "").strip().lower()
    d["question_panel_area"] = area if area in PANEL_AREAS else "right"
    d["remember_layout"] = _as_bool(src.get("remember_layout"), d["remember_layout"])
    d["last_tab"] = _as_int(src.get("last_tab", d["last_tab"]), d["last_tab"], 0, 32)
    d["window_width"] = _as_int(src.get("window_width", d["window_width"]),
                                d["window_width"], 700, 4000)
    d["window_height"] = _as_int(src.get("window_height", d["window_height"]),
                                 d["window_height"], 500, 3000)
    return d


def load(path: str | Path | None = None) -> dict:
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        return default_prefs()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default_prefs()
    return sanitize(data)


def save(path: str | Path | None, prefs: dict) -> Path:
    p = Path(path) if path else DEFAULT_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sanitize(prefs), indent=1), encoding="utf-8")
    return p
