"""Thin Qt entrypoint / compatibility facade for the long-scope harness GUI.

Widgets live in :mod:`harness.gui.widgets`; controller/service logic lives in
:mod:`harness.gui.controller` and headless config/preview helpers in
:mod:`harness.gui.config`. The legacy module-level names remain available here
for tests/scripts and monkeypatching compatibility.

Run:
    buildchain\\gui-venv\\Scripts\\python.exe tools\\harness_gui.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
for _path in (_TOOLS, _TOOLS.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from harness.gui import widgets as _widgets

for _name, _value in vars(_widgets).items():
    if not _name.startswith("__"):
        globals()[_name] = _value


if __name__ == "__main__":
    raise SystemExit(main())
