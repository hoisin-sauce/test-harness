"""Targeted failure-location and truncation helpers for repair prompts."""
from __future__ import annotations

import re
from pathlib import Path

import workspace_guard as _wg


def phase_has_truncated_files(ws: Path, ph: dict | None, task: dict | None = None,
                              *, max_chars_each: int = 12000) -> bool:
    """True when a phase target file is large enough to be truncated in live context."""
    paths: list[str] = []
    for raw in (list((ph or {}).get("files") or [])
                + list((task or {}).get("required_files") or [])):
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if rel and rel not in paths:
            paths.append(rel)
    for rel in paths:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None or not p.is_file():
            continue
        try:
            body = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(body) > max_chars_each:
            return True
    return False


def failing_location_context(ws: Path, hint: str, *, radius: int = 8,
                              max_blocks: int = 4,
                              max_chars_each: int = 2400) -> str:
    """Numbered source excerpts around ``path.py:line`` locations in a failure hint."""
    text = str(hint or "").replace("\\", "/")
    locations: list[tuple[str, int]] = []
    seen_locs: set[tuple[str, int]] = set()
    for m in re.finditer(r"([A-Za-z0-9_./-]+\.py):(\d+)", text):
        rel = m.group(1).lstrip("/")
        try:
            line = int(m.group(2))
        except ValueError:
            continue
        if not rel or rel.startswith("tests/") or line <= 0:
            continue
        key = (rel, line)
        if key in seen_locs:
            continue
        seen_locs.add(key)
        locations.append(key)
        if len(locations) >= max_blocks:
            break
    blocks: list[str] = []
    for rel, line in locations:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None or not p.is_file():
            continue
        try:
            src_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        if not src_lines:
            continue
        lo = max(0, line - radius - 1)
        hi = min(len(src_lines), line + radius)
        numbered: list[str] = []
        for idx in range(lo, hi):
            lno = idx + 1
            marker = ">>" if lno == line else "  "
            numbered.append(f"{marker}{lno:4d}: {src_lines[idx]}")
        body = "\n".join(numbered)
        if len(body) > max_chars_each:
            body = body[:max_chars_each] + "\n# ... excerpt truncated ..."
        blocks.append(
            f"\n\n===== FAILING LOCATION {rel}:{line} "
            "(authoritative excerpt; use these exact lines for edits) =====\n"
            + body)
    return "".join(blocks)
