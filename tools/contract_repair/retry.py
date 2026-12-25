"""Contract repair fixers: retry."""
from __future__ import annotations

import ast
import builtins
import copy
import difflib
import json
import re
from pathlib import Path

import workspace_guard as _wg


def _counter_provider_candidates(pkg: Path):
    """Find sibling modules exposing a dict counter + record/copy helpers."""
    for p in sorted(pkg.glob("*.py")):
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        module_dicts: set[str] = set()
        for n in tree.body:
            targets = []
            if isinstance(n, ast.Assign):
                targets = list(n.targets)
            elif isinstance(n, ast.AnnAssign):
                targets = [n.target]
            val = getattr(n, "value", None)
            if isinstance(val, ast.Dict) or (
                    isinstance(val, ast.Call) and isinstance(val.func, ast.Name)
                    and val.func.id in {"dict", "defaultdict"}):
                for t in targets:
                    if isinstance(t, ast.Name):
                        module_dicts.add(t.id)
        if not module_dicts:
            continue
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            args = [a.arg for a in (fn.args.posonlyargs + fn.args.args
                                    + fn.args.kwonlyargs)]
            if len(fn.args.args) < 2:
                continue
            source_arg = fn.args.args[0].arg
            for sub in ast.walk(fn):
                if not isinstance(sub, ast.Assign):
                    continue
                for t in sub.targets:
                    if not (isinstance(t, ast.Subscript)
                            and isinstance(t.value, ast.Name)
                            and t.value.id in module_dicts):
                        continue
                    dname = t.value.id
                    rhs_get = any(
                        isinstance(x, ast.Call)
                        and isinstance(x.func, ast.Attribute)
                        and x.func.attr == "get"
                        and isinstance(x.func.value, ast.Name)
                        and x.func.value.id == dname
                        for x in ast.walk(sub.value))
                    if not rhs_get:
                        continue
                    # Require a sibling helper that returns a mapping copy.
                    copy_fn = None
                    for other in tree.body:
                        if not isinstance(other, ast.FunctionDef) or other is fn:
                            continue
                        texts = [ast.unparse(r.value) for r in ast.walk(other)
                                 if isinstance(r, ast.Return)
                                 and getattr(r, "value", None) is not None]
                        if any(dname in t and ("dict(" in t or "{" in t)
                               for t in texts):
                            copy_fn = other.name
                    if copy_fn is None:
                        continue
                    yield {
                        "path": p, "module": p.stem, "dict": dname,
                        "record_fn": fn.name, "copy_fn": copy_fn,
                        "source_arg": source_arg,
                    }
                    break
            else:
                continue
            break


_DELAY_TOKENS = ("sleep", "delay", "wait", "backoff", "pause")
_RECORDING_EVIDENCE_RX = re.compile(
    r"count|record|metric|stat|tally|track|increment|observ|histogram|telemetry",
    re.I)


def _is_delay_param(name: str) -> bool:
    low = str(name or "").lower()
    return any(tok in low for tok in _DELAY_TOKENS)


def _sleep_call_lines(fn: ast.FunctionDef, sleep_params: set[str]) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(fn):
        if not isinstance(node, (ast.For, ast.AsyncFor)):
            continue
        if not any(isinstance(x, ast.Continue) for x in ast.walk(node)):
            continue
        for x in ast.walk(node):
            if not isinstance(x, ast.Call):
                continue
            f = x.func
            fname = (f.id if isinstance(f, ast.Name)
                     else f.attr if isinstance(f, ast.Attribute) else "")
            if fname in sleep_params or _is_delay_param(fname):
                lines.append(x.lineno)
    return sorted(set(lines))


def fix_counter_recording(ws: Path, evidence_text: str = "",
                          on_before_write=None) -> list[dict]:
    """Wire a sibling counter recorder into retry-loop functions generically.

    Evidence-driven: requires failure evidence mentioning a counter/recording
    concept, a module exposing a module-level dict tally updated by a recorder
    function with a copy accessor, and a sibling loop (For + Continue + delay
    call) that takes the same source argument name and does not already call
    the recorder.  Injects one recorder call before each delay call and adds
    the sibling import, validated by compiling the file.
    """
    if evidence_text and not _RECORDING_EVIDENCE_RX.search(str(evidence_text)):
        return []
    SKIP = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
            "tests", ".hypothesis", "cache", "node_modules"}
    fixed: list[dict] = []
    for p in sorted(ws.rglob("*.py")):
        try:
            rel = p.relative_to(ws)
        except ValueError:
            continue
        if any(part in SKIP for part in rel.parts):
            continue
        providers = list(_counter_provider_candidates(p.parent))
        if not providers:
            continue
        for prov in providers:
            if prov["path"] == p:
                continue
            try:
                src = p.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(src)
            except (OSError, SyntaxError):
                continue
            source_arg = prov["source_arg"]
            record_fn = prov["record_fn"]
            for fn in tree.body:
                if not isinstance(fn, ast.FunctionDef):
                    continue
                args = [a.arg for a in (fn.args.posonlyargs + fn.args.args
                                        + fn.args.kwonlyargs)]
                if source_arg not in args:
                    continue
                sleep_params = {a for a in args if _is_delay_param(a)}
                if not sleep_params:
                    continue
                if any(
                    isinstance(x, ast.Call) and (
                        (isinstance(x.func, ast.Name) and x.func.id == record_fn)
                        or (isinstance(x.func, ast.Attribute)
                            and x.func.attr == record_fn))
                    for x in ast.walk(fn)):
                    continue
                call_lines = _sleep_call_lines(fn, sleep_params)
                if not call_lines:
                    continue
                lines = src.splitlines(keepends=True)
                used_names = set(re.findall(r"[A-Za-z_]\w*", src))
                alias = f"_counter_{prov['module']}"
                while alias in used_names:
                    alias += "_m"
                import_line = f"from . import {prov['module']} as {alias}\n"
                insert_at: dict[int, list[str]] = {}
                for ln in call_lines:
                    if ln - 1 >= len(lines):
                        continue
                    line = lines[ln - 1]
                    indent = line[:len(line) - len(line.lstrip())]
                    insert_at.setdefault(ln - 1, []).append(
                        f"{indent}{alias}.{record_fn}({source_arg})\n")
                # Lazy import inside the function avoids circular imports when
                # the counter module imports from the target module.
                doc_stmt = (fn.body and isinstance(fn.body[0], ast.Expr)
                            and isinstance(getattr(fn.body[0], "value", None),
                                           ast.Constant)
                            and isinstance(fn.body[0].value.value, str))
                if doc_stmt:
                    import_after = getattr(fn.body[0], "end_lineno",
                                           fn.body[0].lineno)
                    body_for_indent = fn.body[1] if len(fn.body) > 1 else fn.body[0]
                else:
                    import_after = (fn.body[0].lineno - 1) if fn.body else fn.lineno
                    body_for_indent = fn.body[0] if fn.body else fn
                indent = " " * int(getattr(body_for_indent, "col_offset", 4) or 4)
                insert_at.setdefault(import_after, []).insert(
                    0, f"{indent}{import_line}")
                out_lines: list[str] = []
                for i, line in enumerate(lines):
                    if i in insert_at:
                        out_lines.extend(insert_at[i])
                    out_lines.append(line)
                if len(lines) in insert_at:
                    out_lines.extend(insert_at[len(lines)])
                new_src = "".join(out_lines)
                try:
                    compile(new_src, str(p), "exec")
                except SyntaxError:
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
                                    reason="fix_counter_recording", old_src=src)
                except Exception:
                    pass
                fixed.append({"path": rel.as_posix(),
                              "action": "wire_counter_recording",
                              "provider": prov["module"],
                              "function": fn.name,
                              "recorder": record_fn,
                              "calls": len(call_lines)})
                break
    return fixed
