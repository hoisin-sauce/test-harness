"""Shared prompt-context helpers (human planned changes, clarifications)."""
from __future__ import annotations

from pathlib import Path


def planned_changes_block(value) -> str:
    """Format the human planned-changes text as a binding prompt block."""
    if isinstance(value, dict):
        value = value.get("planned_changes") or ""
    text = str(value or "").strip()
    if not text:
        return ""
    return ("USER PLANNED CHANGES (human guidance; follow unless tests contradict):\n"
            + text + "\n\n")


def read_planned_changes(path: str | Path | None) -> str:
    """Read a planned-changes text file, returning '' when missing/empty."""
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return ""
    try:
        return p.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
