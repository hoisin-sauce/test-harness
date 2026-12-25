"""Contract repair fixers: storage."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import workspace_guard as _wg


def fix_reused_cursor_fetch(ws: Path, text: str = "",
                            on_before_write=None) -> list[dict]:
    """Cache cursor.fetchall() when the same cursor is fetched multiple times.

    A common cursor-handling bug consumes a result set in a comprehension and
    then calls fetchall() again on the same cursor.  When a function assigns a
    cursor from an execute() call and calls fetchall() on it two or more times
    before reassignment, materialise the rows once and reuse them.
    """
    SKIP = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
            "tests", ".hypothesis", "cache", "node_modules"}
    cand_rels = {m.group(1).replace("\\", "/").lstrip("/")
                 for m in re.finditer(
                     r"([A-Za-z0-9_./\\-]+\.py):\d*", str(text or ""))
                 if not m.group(1).replace("\\", "/").startswith("tests/")}
    if not cand_rels:
        return []
    fixed: list[dict] = []
    for p in sorted(ws.rglob("*.py")):
        try:
            rel = p.relative_to(ws)
        except ValueError:
            continue
        if any(part in SKIP for part in rel.parts):
            continue
        if rel.as_posix() not in cand_rels:
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        lines = src.splitlines(keepends=True)
        edits: list[tuple[int, int, str]] = []
        used = set(re.findall(r"[A-Za-z_]\w*", src))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            assigns = []
            for node in ast.walk(fn):
                if not isinstance(node, ast.Assign):
                    continue
                val = node.value
                if not (isinstance(val, ast.Call)
                        and isinstance(val.func, ast.Attribute)
                        and val.func.attr in {"execute", "executemany"}):
                    continue
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        assigns.append((t.id, node.lineno,
                                        getattr(node, "end_lineno", node.lineno)))
            assigns.sort(key=lambda x: x[1])
            for idx, (var, aline, aend) in enumerate(assigns):
                next_line = (assigns[idx + 1][1]
                             if idx + 1 < len(assigns)
                             and assigns[idx + 1][0] == var else
                             getattr(fn, "end_lineno", len(lines)) + 1)
                span_start = aend
                span_end = min(next_line - 1,
                               getattr(fn, "end_lineno", len(lines)))
                if span_end < span_start:
                    continue
                pat = re.compile(rf"\b{re.escape(var)}\.fetchall\(\)")
                occurrences = []
                for ln in range(span_start, span_end + 1):
                    if ln - 1 < len(lines) and pat.search(lines[ln - 1]):
                        occurrences.append(ln)
                if len(occurrences) < 2:
                    continue
                tmp = f"_{var}_rows"
                while tmp in used:
                    tmp += "_m"
                used.add(tmp)
                assignment_line = lines[aline - 1]
                indent = assignment_line[:len(assignment_line)
                                          - len(assignment_line.lstrip())]
                insert_idx = span_start
                edits.append((insert_idx, insert_idx,
                              f"{indent}{tmp} = {var}.fetchall()\n"))
                for ln in occurrences:
                    li = ln - 1
                    old = lines[li]
                    new = pat.sub(tmp, old)
                    if new != old:
                        edits.append((li, li + 1, new))
        if not edits:
            continue
        edits.sort(key=lambda e: (e[0], e[1]), reverse=True)
        new_lines = list(lines)
        last_start = None
        for s0, e0, repl in edits:
            if last_start is not None and e0 > last_start:
                continue
            if not repl.endswith("\n"):
                repl += "\n"
            new_lines[s0:e0] = [repl] if e0 > s0 else [repl]
            last_start = s0
        new_src = "".join(new_lines)
        try:
            compile(new_src, str(p), "exec")
        except SyntaxError:
            continue
        if new_src == src:
            continue
        if on_before_write is not None:
            on_before_write()
        try:
            p.write_text(new_src, encoding="utf-8")
        except OSError:
            continue
        try:
            from longscope_twoagent import _journal_change
            _journal_change(ws, rel.as_posix(), actor="deterministic",
                            reason="fix_reused_cursor_fetch", old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel.as_posix(),
                      "action": "cache_reused_cursor_fetch",
                      "edits": len(edits)})
    return fixed
