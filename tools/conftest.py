"""Test bootstrap: repository root and tools are both import roots.

The harness package lives at ``<repo>/harness`` while legacy flat service
modules still live under ``<repo>/tools``.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_TOOLS = _ROOT / "tools"
for _path in (str(_ROOT), str(_TOOLS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
