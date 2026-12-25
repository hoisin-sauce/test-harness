"""Contract repair fixers: patterns."""
from __future__ import annotations

import ast
import builtins
import copy
import difflib
import json
import re
from pathlib import Path

import workspace_guard as _wg


def fix_nonpositive_id_validation(ws: Path, paths: list[str] | None = None,
                                  on_before_write=None) -> list[dict]:
    """Add ``id <= 0`` rejection to integer-ID validation raising ValueError.

    Targets guards of the form::

        nid = entry.get("id")   # or raw["id"]
        if not isinstance(nid, int) or isinstance(nid, bool):
            raise ValueError(...)

    If the function never checks ``nid <= 0``/``nid < 1``, appends
    ``or nid <= 0`` to the guard condition.  Scoped to supplied paths (or all
    non-test workspace Python files), compile-checked, journaled, idempotent.
    """
    SKIP = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
            "tests", ".hypothesis", "cache", "node_modules"}
    if paths is not None:
        rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
                if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
        targets = []
        for rel in dict.fromkeys(rels):
            p = ws / rel
            if p.is_file():
                targets.append((rel, p))
    else:
        targets = []
        for p in sorted(ws.rglob("*.py")):
            try:
                rel = p.relative_to(ws)
            except ValueError:
                continue
            if any(part in SKIP for part in rel.parts):
                continue
            targets.append((rel.as_posix(), p))
    fixed: list[dict] = []
    for rel, p in targets:
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        lines = src.splitlines(keepends=True)
        edits: list[tuple[int, int, str]] = []
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            id_vars: set[str] = set()
            own_nodes: list[ast.AST] = []

            def collect(node, fn=fn, own_nodes=own_nodes):
                if node is not fn and isinstance(
                        node, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.Lambda, ast.ClassDef)):
                    return
                own_nodes.append(node)
                for ch in ast.iter_child_nodes(node):
                    collect(ch)
            collect(fn)
            for node in own_nodes:
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets_ = (list(node.targets) if isinstance(node, ast.Assign)
                            else [node.target])
                val = node.value
                is_id = False
                if isinstance(val, ast.Subscript):
                    sl = val.slice
                    if isinstance(sl, ast.Constant) and sl.value == "id":
                        is_id = True
                elif isinstance(val, ast.Call):
                    f = val.func
                    if (isinstance(f, ast.Attribute) and f.attr == "get"
                            and val.args and isinstance(val.args[0], ast.Constant)
                            and val.args[0].value == "id"):
                        is_id = True
                if not is_id:
                    continue
                for t in targets_:
                    if isinstance(t, ast.Name):
                        id_vars.add(t.id)
            if not id_vars:
                continue
            # variables already checked for positivity anywhere in function
            already_checked: set[str] = set()
            for node in own_nodes:
                if isinstance(node, ast.Compare) and isinstance(node.left,
                                                                ast.Name):
                    for op, comp in zip(node.ops, node.comparators):
                        if (isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
                                and isinstance(comp, ast.Constant)
                                and isinstance(comp.value, (int, float))
                                and not isinstance(comp.value, bool)):
                            if isinstance(op, (ast.LtE, ast.Lt)) and comp.value <= 1:
                                already_checked.add(node.left.id)
                            elif isinstance(op, (ast.GtE, ast.Gt)) and comp.value >= 0:
                                already_checked.add(node.left.id)
            for node in own_nodes:
                if not isinstance(node, ast.If):
                    continue
                test = node.test
                guarded: set[str] = set()
                for sub in ast.walk(test):
                    if (isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Name)
                            and sub.func.id == "isinstance"
                            and len(sub.args) >= 2
                            and isinstance(sub.args[0], ast.Name)
                            and isinstance(sub.args[1], ast.Name)
                            and sub.args[1].id in {"int", "bool"}):
                        guarded.add(sub.args[0].id)
                if not (guarded & id_vars):
                    continue
                var = sorted(guarded & id_vars)[0]
                if var in already_checked:
                    continue
                raises_value = any(
                    isinstance(sub, ast.Raise) and sub.exc is not None
                    and (
                        (isinstance(sub.exc, ast.Call)
                         and isinstance(sub.exc.func, ast.Name)
                         and sub.exc.func.id == "ValueError")
                        or (isinstance(sub.exc, ast.Name)
                            and sub.exc.id == "ValueError"))
                    for sub in ast.walk(node))
                if not raises_value:
                    continue
                if test.lineno != getattr(test, "end_lineno", test.lineno):
                    continue
                li = test.lineno - 1
                if li < 0 or li >= len(lines):
                    continue
                line = lines[li]
                colon = line.find(":", test.end_col_offset)
                if colon < 0:
                    continue
                insertion = f" or {var} <= 0"
                if insertion.strip() in line:
                    continue
                edits.append((li, colon, line[:colon] + insertion + line[colon:]))
        if not edits:
            continue
        new_lines = list(lines)
        # edits tuple currently stores full replacement line; dedupe by line
        seen_lines: set[int] = set()
        for li, _colon, repl in sorted(edits, reverse=True):
            if li in seen_lines:
                continue
            seen_lines.add(li)
            new_lines[li] = repl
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
            _journal_change(ws, rel, actor="deterministic",
                            reason="fix_nonpositive_id_validation",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_nonpositive_id_validation",
                      "edits": len(edits)})
    return fixed


def fix_prefix_rewrite_uses_old_prefix(ws: Path, paths: list[str] | None = None,
                                       on_before_write=None) -> list[dict]:
    """Fix branch rewrites that concatenate the old prefix instead of new.

    When a function derives two normalized names (old_norm, new_norm) and a
    branch guarded by ``startswith(old_norm + '/')`` builds the replacement
    with ``old_norm + '/' + suffix``, swap the concatenated prefix to the
    second normalized variable.  Scoped to applied phase files; compiled.
    """
    if not paths:
        return []
    rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    fixed: list[dict] = []
    for rel in dict.fromkeys(rels):
        p = ws / rel
        if not p.is_file():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        lines = src.splitlines(keepends=True)
        edits: list[tuple[int, str]] = []
        for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
            start = fn.lineno - 1
            end = fn.end_lineno
            seg_lines = lines[start:end]
            norm_pairs: list[tuple[int, str]] = []
            for node in ast.walk(fn):
                if (isinstance(node, ast.Assign)
                        and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Name)
                        and isinstance(node.value, ast.Call)):
                    call_src = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
                    if "lower" in call_src or "normalize" in call_src:
                        nm = node.targets[0].id
                        if all(nm != x[1] for x in norm_pairs):
                            norm_pairs.append((node.lineno, nm))
            norm_vars = [nm for _ln, nm in sorted(norm_pairs)]
            if len(norm_vars) < 2:
                continue
            old_v, new_v = norm_vars[0], norm_vars[1]
            cond_rx = re.compile(
                rf"\bstartswith\(\s*{re.escape(old_v)}\s*(?:\+\s*['\"]/['\"])?\s*\)")
            repl_rx = re.compile(
                rf"({re.escape(old_v)}\s*\+\s*['\"]/['\"])")
            for idx, ln in enumerate(seg_lines):
                if not cond_rx.search(ln):
                    continue
                cond_indent = len(ln) - len(ln.lstrip())
                for j in range(idx + 1, len(seg_lines)):
                    sub = seg_lines[j]
                    if sub.strip() == "":
                        continue
                    indent = len(sub) - len(sub.lstrip())
                    if indent <= cond_indent:
                        break
                    new_sub = repl_rx.sub(f"{new_v} + \"/\"", sub)
                    if new_sub != sub:
                        edits.append((start + j, new_sub))
                    elif (f"{old_v} + " in sub or f"{old_v}+" in sub):
                        # e.g. new_norm + t[len(old_norm)+1:] uses slice bound
                        # not concatenated; only concatenation is wrong here.
                        pass
        if not edits:
            continue
        new_lines = list(lines)
        for li, repl in edits:
            new_lines[li] = repl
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
            _journal_change(ws, rel, actor="deterministic",
                            reason="fix_prefix_rewrite_uses_old_prefix",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_prefix_rewrite_uses_old_prefix",
                      "edits": len(edits)})
    return fixed


def fix_prefix_rewrite_missing_separator(ws: Path, paths: list[str] | None = None,
                                         on_before_write=None) -> list[dict]:
    """Fix prefix rewrites that drop the separator when replacing a prefix.

    When a function defines ``old_prefix = old + sep`` (sep ending in '/') and
    rewrites ``new + item[len(old_prefix):]`` without reinserting ``sep``, the
    result collapses the slash (e.g. ``archivebacklog``).  Rewrites the
    expression to ``new + sep + item[len(old_prefix):]`` unless ``new`` itself
    is already a prefix variable carrying that trailing separator.
    """
    if not paths:
        return []
    rels = [str(x).replace("\\", "/").lstrip("/") for x in paths
            if str(x).replace("\\", "/").lstrip("/").endswith(".py")]
    fixed: list[dict] = []
    for rel in dict.fromkeys(rels):
        p = ws / rel
        if not p.is_file():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        lines_all = src.splitlines(keepends=True)
        changed_any = False
        edits: list[tuple[int, str]] = []
        for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
            fn_lines = lines_all[fn.lineno - 1:fn.end_lineno]
            seg_text = "".join(fn_lines)
            prefix_vars: dict[str, str] = {}
            for node in ast.walk(fn):
                if (isinstance(node, ast.Assign)
                        and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Name)
                        and isinstance(node.value, ast.BinOp)
                        and isinstance(node.value.op, ast.Add)
                        and isinstance(node.value.right, ast.Constant)
                        and isinstance(node.value.right.value, str)
                        and node.value.right.value.endswith("/")):
                    prefix_vars[node.targets[0].id] = node.value.right.value
            if not prefix_vars:
                continue
            new_seg = seg_text
            for pvar, sep in sorted(prefix_vars.items(), key=lambda kv: -len(kv[0])):
                rx = re.compile(
                    rf"(\b[A-Za-z_]\w*\b)\s*\+\s*([A-Za-z_]\w*)"
                    rf"\s*\[\s*len\(\s*{re.escape(pvar)}\s*\)\s*:\s*\]")

                def repl(m, sep=sep):
                    new_var, item = m.group(1), m.group(2)
                    if new_var in prefix_vars:
                        return m.group(0)
                    if f"+ {sep!r}" in m.group(0) or f'+ {sep!r}' in m.group(0):
                        return m.group(0)
                    return f"{new_var} + {sep!r} + {item}[len({pvar}):]"
                new_seg = rx.sub(repl, new_seg)
            if new_seg != seg_text:
                edits.append((fn.lineno - 1, new_seg))
        if not edits:
            continue
        # apply function line-range replacements bottom-up
        lines = src.splitlines(keepends=True)
        for start_idx, new_seg in sorted(edits, key=lambda x: x[0], reverse=True):
            # find matching old function line count from tree? replace by lineno range
            # locate function by start index
            fn_end = None
            cur = 0
            for fn in sorted([n for n in tree.body
                              if isinstance(n, ast.FunctionDef)],
                             key=lambda n: n.lineno):
                if fn.lineno - 1 == start_idx:
                    fn_end = fn.end_lineno
                    break
            if fn_end is None:
                continue
            lines[start_idx:fn_end] = [new_seg]
        new_src = "".join(lines)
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
            _journal_change(ws, rel, actor="deterministic",
                            reason="fix_prefix_rewrite_missing_separator",
                            old_src=src)
        except Exception:
            pass
        fixed.append({"path": rel,
                      "action": "fix_prefix_rewrite_missing_separator",
                      "edits": len(edits)})
    return fixed
