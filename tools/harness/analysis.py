"""Static analysis, preflight contracts, import/name analysis and local fixers.

Extracted from longscope_twoagent.py (HARNESS_REFACTOR_PLAN.md Phase 4c).
The legacy module re-exports thin wrappers for backward compatibility.
"""
from __future__ import annotations

import ast
import builtins
import difflib
import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import symtable
import sys
import tempfile
import textwrap
import threading
import time
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import agent_log as _agent_log
import contract_repair as _contract
import events as _events
import failure_replay as _failure_replay
import generated_tests as _gtests
import harness_paths as _hp
import repo_index as _repo_index
import workspace_guard as _wg
from prompt_context import planned_changes_block
from harness.config import HarnessConfig, default_harness_root
from harness.editing import _dup_defs, _dup_top_assignments

ROOT = default_harness_root()

def typecheck_mode() -> str:
    return HarnessConfig.from_env().execution.typecheck


def require_typed_enabled() -> bool:
    return HarnessConfig.from_env().execution.require_typed


def _workspace_symbol_index(ws: Path) -> dict:
    """AST index of classes/functions/methods across repository .py files."""
    classes: dict[str, list[dict]] = {}
    funcs: dict[str, list[dict]] = {}
    for p in sorted(ws.glob("**/*.py")):
        rel = p.relative_to(ws).as_posix()
        if rel.startswith("tests/") or any(part in (".venv", "__pycache__", ".git",
                                                    ".harness", ".pytest_cache")
                                            for part in rel.split("/")):
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        lines = src.splitlines()
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                methods: dict[str, ast.AST] = {}
                members: set[str] = set()
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        methods[sub.name] = sub
                        members.add(sub.name)
                    elif isinstance(sub, (ast.Assign, ast.AnnAssign)):
                        targets = (sub.targets if isinstance(sub, ast.Assign)
                                   else [sub.target])
                        for t in targets:
                            if isinstance(t, ast.Name):
                                members.add(t.id)
                classes.setdefault(node.name, []).append({
                    "path": rel, "node": node, "methods": methods,
                    "members": members, "line": node.lineno,
                    "end_line": getattr(node, "end_lineno", node.lineno)})
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs.setdefault(node.name, []).append({
                    "path": rel, "node": node, "line": node.lineno})
    return {"classes": classes, "funcs": funcs}


def _class_accepts_kwarg(entries: list[dict], kwarg: str) -> bool:
    """Whether a class constructor explicitly accepts ``kwarg=`` (or **kwargs)."""
    for ent in entries or []:
        init = ent["methods"].get("__init__")
        if init is not None:
            a = init.args
            names = {x.arg for x in list(a.posonlyargs) + list(a.args)
                     + list(a.kwonlyargs)}
            if kwarg in names or a.kwarg is not None:
                return True
        else:
            # No explicit __init__ in this class: if it has a local base class
            # defined in the same module, consult that (shallow inheritance).
            base_names = [b.id for b in ent["node"].bases if isinstance(b, ast.Name)]
            if base_names:
                # caller handles inheritance separately via _resolve_kwarg_accept
                continue
    return False


def _resolve_kwarg_accept(index: dict, entries: list[dict], kwarg: str,
                          seen: set[str] | None = None) -> bool:
    seen = seen or set()
    for ent in entries or []:
        init = ent["methods"].get("__init__")
        if init is not None:
            a = init.args
            names = {x.arg for x in list(a.posonlyargs) + list(a.args)
                     + list(a.kwonlyargs)}
            if kwarg in names or a.kwarg is not None:
                return True
            continue
        for base in ent["node"].bases:
            if isinstance(base, ast.Name) and base.id not in seen:
                seen.add(base.id)
                if _resolve_kwarg_accept(index, index["classes"].get(base.id, []),
                                         kwarg, seen):
                    return True
    return False


_PHASE_SPEC_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "when",
    "only", "also", "must", "should", "have", "has", "are", "not", "all",
    "any", "each", "then", "than", "keep", "make", "add", "new", "use",
    "using", "same", "other", "every", "never", "value", "values", "returns",
    "return", "raises", "raise", "path", "module", "function", "class",
})


def _phase_line_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for raw in re.findall(r"[A-Za-z][A-Za-z0-9_]*", str(text or "")):
        for tok in _symbol_tokens(raw):
            if len(tok) > 1 and tok not in _PHASE_SPEC_STOPWORDS:
                out.add(tok)
    return out


def _phase_tokens_match(a: str, b: str) -> bool:
    if a == b:
        return True
    if min(len(a), len(b)) < 4:
        return False
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n >= max(4, min(len(a), len(b)) - 2)


def _phase_spec_assignments(task: dict, ph: dict | None, spec_lines: list[str],
                            classes: set[str] | None = None
                            ) -> list[tuple[str, str | None]]:
    """Assign each spec line to the current phase, a deferred phase, or all.

    Explicit ``Phase N:`` prefixes take precedence. For unphased specs, lines
    are matched to phase goals/file stems by semantic token overlap so a task
    without phase-tagged spec lines does not demand later-phase symbols in an
    earlier phase. Ties or zero-signal lines apply to all phases.
    """
    active_raw = (ph or {}).get("id") if isinstance(ph, dict) else None
    active = str(active_raw) if active_raw is not None else None
    phases = [p for p in (task.get("phases") or [])
              if isinstance(p, dict) and p.get("id") is not None] \
        if isinstance(task.get("phases"), list) else []
    if active is None:
        return [(ln, None) for ln in spec_lines]
    if not phases:
        out: list[tuple[str, str | None]] = []
        for line in spec_lines:
            m = re.match(r"^\s*(?:[-*]\s*)?Phase\s+([A-Za-z0-9_]+)\s*:",
                         line, re.I)
            out.append((line, m.group(1) if m else None))
        return out
    profiles: dict[str, set[str]] = {}
    phase_files: dict[str, list[str]] = {}
    for p in phases:
        pid = str(p.get("id"))
        toks = _phase_line_tokens(str(p.get("goal") or ""))
        pf = [str(f or "").replace("\\", "/") for f in (p.get("files") or [])
              if str(f or "").strip()]
        phase_files[pid] = pf
        for f in pf:
            toks |= _phase_line_tokens(f)
        profiles[pid] = toks
    out: list[tuple[str, str | None]] = []
    for line in spec_lines:
        m = re.match(r"^\s*(?:[-*]\s*)?Phase\s+([A-Za-z0-9_]+)\s*:",
                     line, re.I)
        if m:
            out.append((line, m.group(1)))
            continue
        ltoks = _phase_line_tokens(line)
        # Do not assign a spec line to a phase solely because it names the
        # same class as that phase; require a goal/file/member signal beyond
        # the class name itself (otherwise shared/task classes match every
        # phase that touches their module).
        for cls_name in (classes or set()):
            if re.search(rf"\b{re.escape(cls_name)}\b", line):
                ltoks -= set(_symbol_tokens(cls_name))
        line_low = line.lower()
        scores: dict[str, float] = {}
        for pid, ptoks in profiles.items():
            score = 0.0
            for f in phase_files.get(pid) or []:
                stem = Path(f).stem.lower()
                if (f.lower() in line_low
                        or (len(stem) >= 4
                            and re.search(rf"\b{re.escape(stem)}\b", line_low))):
                    score += 3.0
                    break
            for a in ltoks:
                if a in ptoks:
                    score += 1.0
                elif any(_phase_tokens_match(a, b) for b in ptoks):
                    score += 0.7
            scores[pid] = score
        best = max(scores.values()) if scores else 0.0
        if best <= 0.0:
            out.append((line, None))
            continue
        top = [pid for pid, val in scores.items() if val == best]
        if active in top:
            out.append((line, active))
        elif len(top) > 1:
            out.append((line, None))
        else:
            out.append((line, top[0]))
    return out


def required_symbol_inventory(ws: Path, task: dict | None,
                              ph: dict | None = None) -> dict:
    """Deterministic required-symbol inventory from task spec + visible tests.

    Conservative: only qualified ``Class.member`` names on classes that exist
    in the workspace, explicit ``def name(`` in the spec, constructor kwargs
    mentioned next to a known class (``constructor takes schema=``) and calls
    on known task classes in visible tests are considered required.
    """
    task = task or {}
    index = _workspace_symbol_index(ws)
    classes = index["classes"]
    items: dict[str, dict] = {}
    active_phase_raw = (ph or {}).get("id") if isinstance(ph, dict) else None
    active_phase = str(active_phase_raw) if active_phase_raw is not None else None
    deferred_keys: set[str] = set()
    active_spec_keys: set[str] = set()

    def add(symbol: str, kind: str, evidence: str, *, from_test: bool = False,
            **extra) -> None:
        key = f"{kind}:{symbol}"
        if from_test and key in deferred_keys and key not in active_spec_keys:
            return
        ent = items.get(key)
        if ent is None:
            ent = {"symbol": symbol, "kind": kind, "evidence": []}
            ent.update(extra)
            items[key] = ent
        ev = str(evidence or "").strip()
        if ev and ev not in ent["evidence"]:
            ent["evidence"].append(ev[:240])

    def _line_spec_keys(line: str) -> list[tuple[str, str, dict]]:
        entries: list[tuple[str, str, dict]] = []
        for m in re.finditer(r"\b([A-Z][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b",
                             line):
            cls, member = m.group(1), m.group(2)
            if cls not in classes:
                continue
            if member.startswith("__") or member == cls:
                continue
            entries.append((f"{cls}.{member}", "method",
                            {"class": cls, "member": member}))
        for m in re.finditer(r"\bdef\s+([a-z_][A-Za-z0-9_]*)\s*\(", line):
            name = m.group(1)
            if not name.startswith("__"):
                entries.append((name, "function", {"member": name}))
        line_classes = [c for c in classes
                        if re.search(rf"\b{re.escape(c)}\b", line)]
        if line_classes:
            for m in re.finditer(
                    r"(?:constructor|__init__|\binit\b|\btakes\b|\baccepts\b)"
                    r"[^.;\n]*?\b([a-z_][A-Za-z0-9_]*)\s*=", line, re.I):
                kw = m.group(1)
                for cls in line_classes:
                    entries.append((f"{cls}.{kw}", "kwarg",
                                    {"class": cls, "kwarg": kw,
                                     "display": f"{cls}({kw}=)"}))
        return entries

    spec_raw = task.get("spec") or []
    if isinstance(spec_raw, str):
        all_spec_lines = spec_raw.splitlines()
    else:
        all_spec_lines = [str(x) for x in spec_raw]
    spec_lines: list[str] = []
    for line, line_phase in _phase_spec_assignments(
            task, ph, all_spec_lines, set(classes.keys())):
        entries = _line_spec_keys(line)
        if (line_phase is not None and active_phase is not None
                and str(line_phase) != active_phase):
            for symbol, kind, _extra in entries:
                deferred_keys.add(f"{kind}:{symbol}")
            continue
        spec_lines.append(line)
        for symbol, kind, extra in entries:
            add(symbol, kind, f"spec: {line.strip()}", **extra)
            active_spec_keys.add(f"{kind}:{symbol}")
    spec = "\n".join(spec_lines)

    # 2) Visible tests: calls/constructors on known task classes.
    test_paths: list[str] = []
    test_list = list(task.get("phase_tests") or [])
    ptbp = task.get("phase_tests_by_phase")
    if (active_phase is not None and isinstance(ptbp, dict)
            and isinstance(ptbp.get(active_phase), list)):
        test_list = list(ptbp.get(active_phase) or [])
    for t in test_list + list(task.get("visible_test_paths") or []):
        rel = str(t or "").replace("\\", "/").lstrip("/")
        if rel and rel.endswith(".py") and rel not in test_paths:
            test_paths.append(rel)
    for rel in test_paths:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=True, must_exist=True)
        if p is None:
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue

        def _class_of_call(call: ast.Call) -> str | None:
            f = call.func
            if isinstance(f, ast.Name) and f.id in classes:
                return f.id
            if isinstance(f, ast.Attribute) and f.attr in classes:
                return f.attr
            return None

        def _add_call_kwargs(call: ast.Call, cls: str, lineno: int) -> None:
            for kw in call.keywords:
                if kw.arg and not kw.arg.startswith("_"):
                    add(f"{cls}.{kw.arg}", "kwarg",
                        f"{rel}:{lineno} passes {cls}({kw.arg}=...)",
                        from_test=True,
                        **{"class": cls, "kwarg": kw.arg,
                           "display": f"{cls}({kw.arg}=)"})

        for node in ast.walk(tree):
            # assignments binding a class instance: a = pkg.Thing(...)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                cls = _class_of_call(node.value)
                if cls:
                    _add_call_kwargs(node.value, cls, node.lineno)
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            node._harness_var_class = cls  # type: ignore[attr-defined]
            if isinstance(node, ast.With):
                for item in node.items:
                    if (isinstance(item.optional_vars, ast.Name)
                            and isinstance(item.context_expr, ast.Call)):
                        cls = _class_of_call(item.context_expr)
                        if cls:
                            _add_call_kwargs(item.context_expr, cls, node.lineno)
                            item.optional_vars_class = cls  # type: ignore[attr-defined]

        # map instance variable names to classes (simple, per file)
        var_class: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                cls = _class_of_call(node.value)
                if cls:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            var_class[tgt.id] = cls
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Attribute):
                    if isinstance(f.value, ast.Name) and f.value.id in var_class:
                        cls, member = var_class[f.value.id], f.attr
                        if not member.startswith("__"):
                            add(f"{cls}.{member}", "method",
                                f"{rel}:{node.lineno} calls {cls}.{member}()",
                                from_test=True,
                                **{"class": cls, "member": member})
                    elif (isinstance(f.value, ast.Name)
                          and f.value.id in classes):
                        cls, member = f.value.id, f.attr
                        if not member.startswith("__") and member != cls:
                            add(f"{cls}.{member}", "method",
                                f"{rel}:{node.lineno} calls {cls}.{member}()",
                                from_test=True,
                                **{"class": cls, "member": member})
                # hasattr(obj, "member")
                if isinstance(f, ast.Name) and f.id == "hasattr" and len(node.args) >= 2:
                    obj, attr = node.args[0], node.args[1]
                    cls = None
                    if isinstance(obj, ast.Name):
                        cls = var_class.get(obj.id) or (obj.id if obj.id in classes else None)
                    if cls and isinstance(attr, ast.Constant) and isinstance(attr.value, str):
                        member = attr.value
                        if member and not member.startswith("_") and member != cls:
                            add(f"{cls}.{member}", "method",
                                f"{rel}:{node.lineno} hasattr({cls}, {member!r})",
                                from_test=True,
                                **{"class": cls, "member": member})
                # capture `with Class(...) as x`
            if isinstance(node, ast.With):
                for item in node.items:
                    if isinstance(item.context_expr, ast.Call):
                        cls = _class_of_call(item.context_expr)
                        if cls and isinstance(item.optional_vars, ast.Name):
                            var_class[item.optional_vars.id] = cls

    # Resolve existence + attach evidence-based extra hints (e.g. signature).
    preferred_paths = {str(f).replace("\\", "/").lstrip("/")
                       for f in list((task.get("required_files") or [])
                                     + list((ph or {}).get("files") or []))}
    final_items = []
    for ent in sorted(items.values(), key=lambda e: (
            e.get("class") or "", e.get("member") or e.get("kwarg") or "")):
        kind = ent["kind"]
        cls = ent.get("class")
        member = ent.get("member") or ent.get("kwarg") or ""
        exists = False
        path = None
        detail = ""
        ordered_entries = []
        if cls:
            raw_entries = classes.get(cls, [])
            ordered_entries = sorted(
                raw_entries,
                key=lambda e: (0 if e["path"] in preferred_paths else 1,
                               e["path"]))
        if kind == "kwarg":
            entries = ordered_entries
            if entries:
                path = entries[0]["path"]
                exists = _resolve_kwarg_accept(index, entries, member)
                detail = "accepted" if exists else f"not accepted by {cls}.__init__"
            else:
                detail = f"class {cls} not found"
        elif cls:
            entries = ordered_entries
            if entries:
                path = entries[0]["path"]
                exists = any(member in e["members"] for e in entries)
                if not exists:
                    # statically present as an assignment/attribute?
                    detail = "missing member"
                else:
                    detail = "exists"
            else:
                detail = f"class {cls} not found"
        else:
            entries = index["funcs"].get(member, [])
            if entries:
                exists = True
                path = entries[0]["path"]
                detail = "exists"
            else:
                detail = "missing function"
        ent = dict(ent)
        ent["exists"] = bool(exists)
        ent["path"] = path
        ent["detail"] = detail
        ent["missing"] = not exists
        final_items.append(ent)

    missing = [e for e in final_items if not e["exists"]]
    return {"items": final_items, "symbols": [e for e in final_items if e["kind"] != "kwarg"],
            "kwargs": [e for e in final_items if e["kind"] == "kwarg"],
            "missing": missing, "index": index}


def extract_required_symbols(ws: Path, task: dict | None,
                             ph: dict | None = None) -> list[dict]:
    """Return required symbols/kwargs with evidence and existence status."""
    return required_symbol_inventory(ws, task, ph).get("items") or []


def required_symbols_text(ws: Path, task: dict | None, ph: dict | None = None,
                          inventory: dict | None = None) -> str:
    """Render the required-symbol inventory as a phase-contract block."""
    inv = inventory if inventory is not None else required_symbol_inventory(ws, task, ph)
    items = inv.get("items") or []
    if not items:
        return ""
    missing = [e for e in items if not e["exists"]]
    present = [e for e in items if e["exists"]]

    def _label(e: dict) -> str:
        if e["kind"] == "kwarg":
            label = e.get("display") or f"{e.get('class')}({e.get('kwarg')}=)"
            if not e["exists"]:
                label += " (MISSING - add constructor kwarg)"
            return label
        label = e["symbol"]
        if not e["exists"]:
            label += " (MISSING - create it)"
        return label

    lines = []
    if missing:
        lines.append("- Required symbols: " + ", ".join(_label(e) for e in missing))
        if present:
            lines.append("- Existing required symbols: "
                         + ", ".join(_label(e) for e in present[:12]))
    else:
        lines.append("- Required symbols: " + ", ".join(_label(e) for e in present))
    # existing class members when helpful
    idx = inv.get("index") or _workspace_symbol_index(ws)
    seen_cls = []
    for e in items:
        c = e.get("class")
        if c and c not in seen_cls and c in idx.get("classes", {}):
            seen_cls.append(c)
    for c in seen_cls[:3]:
        entries = idx["classes"].get(c) or []
        members = sorted({m for ent in entries for m in ent["members"]
                          if not m.startswith("_")})
        if members:
            lines.append(f"- Existing {c} members: " + ", ".join(members[:20]))
    return "\n".join(lines)


_PREFLIGHT_BUILTINS = set(dir(__builtins__)) if isinstance(__builtins__, dict) else set(dir(__builtins__))


def _undefined_default_uses(src: str) -> list[tuple[str, str]]:
    """(constant, parameter) pairs referenced in defaults/bases/decorators.

    Example: `def __init__(self, schema: str = DEFAULT_SCHEMA)` raises
    NameError at import time when DEFAULT_SCHEMA is not defined at module
    level.  Catching that in AST preflight avoids wasting a gate/repair turn.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    bound: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for sub in ast.walk(t):
                    if isinstance(sub, ast.Name):
                        bound.add(sub.id)
        elif isinstance(node, (ast.For, ast.With, ast.Try)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    bound.add(sub.id)
    missing: list[tuple[str, str]] = []
    seen: set[str] = set()

    def scan(expr: ast.AST | None, param: str = "") -> None:
        if expr is None:
            return
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                n = sub.id
                if (n.isupper() and len(n) > 2 and n not in bound
                        and n not in _PREFLIGHT_BUILTINS and n not in seen):
                    seen.add(n)
                    missing.append((n, param))

    def scan_args(args: ast.arguments) -> None:
        pos = list(args.posonlyargs) + list(args.args)
        for i, d in enumerate(args.defaults):
            idx = len(pos) - len(args.defaults) + i
            scan(d, pos[idx].arg if 0 <= idx < len(pos) else "")
        for a, d in zip(args.kwonlyargs, args.kw_defaults):
            scan(d, a.arg)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scan_args(node.args)
        elif isinstance(node, ast.ClassDef):
            for b in node.bases:
                scan(b)
            for kw in node.keywords:
                scan(kw.value)
            for d in node.decorator_list:
                scan(d)
    return missing


def _undefined_default_constants(src: str) -> list[str]:
    out: list[str] = []
    for name, _param in _undefined_default_uses(src):
        if name not in out:
            out.append(name)
    return out


_RUNTIME_BUILTINS = set(dir(builtins)) | {
    "__name__", "__file__", "__doc__", "__package__", "__loader__",
    "__spec__", "__builtins__", "__annotations__", "__path__", "__all__",
    "__conditional_annotations__", "__classdict__", "__classcell__",
    "__static_attributes__",
}


def _collect_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _collect_target_names(target.value, out)


def _collect_module_bindings(stmts, out: set[str]) -> None:
    """Collect names bound in module scope, including inside if/try/for/with."""
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                out.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name != "*":
                    out.add(a.asname or a.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                _collect_target_names(t, out)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            _collect_target_names(node.target, out)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _collect_target_names(node.target, out)
            _collect_module_bindings(node.body, out)
            _collect_module_bindings(node.orelse, out)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _collect_target_names(item.optional_vars, out)
            _collect_module_bindings(node.body, out)
        elif isinstance(node, ast.If):
            _collect_module_bindings(node.body, out)
            _collect_module_bindings(node.orelse, out)
        elif isinstance(node, ast.While):
            _collect_module_bindings(node.body, out)
            _collect_module_bindings(node.orelse, out)
        elif isinstance(node, ast.Try):
            _collect_module_bindings(node.body, out)
            for h in node.handlers:
                if h.name:
                    out.add(h.name)
                _collect_module_bindings(h.body, out)
            _collect_module_bindings(node.orelse, out)
            _collect_module_bindings(node.finalbody, out)
        elif hasattr(ast, "Match") and isinstance(node, ast.Match):
            for case in node.cases:
                _collect_module_bindings(case.body, out)


def _undefined_runtime_names(src: str) -> list[str]:
    """Static undefined global names referenced at runtime (would NameError).

    Uses ``symtable`` so local/parameter/comprehension scopes are handled
    correctly; names bound at module scope (including imports, functions,
    classes and assignments in control-flow blocks) and builtins are allowed.
    Files with ``from ... import *`` are skipped because their names cannot be
    resolved statically.
    """
    try:
        tree = ast.parse(src)
        st = symtable.symtable(src, "<file>", "exec")
    except (SyntaxError, ValueError):
        return []
    for node in ast.walk(tree):
        if (isinstance(node, ast.ImportFrom)
                and any(a.name == "*" for a in node.names)):
            return []
    module_defined: set[str] = set()
    _collect_module_bindings(tree.body, module_defined)
    undefined: set[str] = set()

    def walk(table) -> None:
        for sym in table.get_symbols():
            if (sym.is_referenced() and sym.is_global()
                    and not sym.is_assigned()):
                nm = sym.get_name()
                if nm not in module_defined and nm not in _RUNTIME_BUILTINS:
                    undefined.add(nm)
        for child in table.get_children():
            walk(child)

    walk(st)
    return sorted(undefined)


def _parse_defined_symbols(src: str) -> set[str] | None:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if (isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and not (sub.name.startswith("__") and sub.name.endswith("__"))):
                        out.add(f"{node.name}.{sub.name}")
    return out


def _public_lost_symbols(old_src: str, new_src: str) -> list[str]:
    """Public top-level/class symbols present before an edit but missing after."""
    old = _parse_defined_symbols(old_src)
    new = _parse_defined_symbols(new_src)
    if old is None or new is None:
        return []
    return sorted(s for s in (old - new)
                  if not s.rsplit(".", 1)[-1].startswith("_"))


def _func_header(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        args = ast.unparse(node.args)
    except Exception:
        args = ast.dump(node.args, include_attributes=False)
    ret = ""
    if node.returns is not None:
        try:
            ret = " -> " + ast.unparse(node.returns)
        except Exception:
            ret = " -> ?"
    kind = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    return f"{kind} {node.name}({args}){ret}"


def _public_symbol_headers(src: str) -> dict[str, str] | None:
    """Public symbol headers/signatures used to catch header-only regressions."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                out[node.name] = _func_header(node)
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("_"):
                continue
            try:
                bases = ",".join(ast.unparse(b) for b in node.bases)
            except Exception:
                bases = "?"
            out[node.name] = f"class {node.name}({bases})"
            for sub in node.body:
                if (isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and not sub.name.startswith("_")
                        and not (sub.name.startswith("__")
                                 and sub.name.endswith("__"))):
                    out[f"{node.name}.{sub.name}"] = _func_header(sub)
    return out


def _public_header_changes(old_src: str, new_src: str) -> list[str]:
    """Existing public symbols whose signature/class header changed."""
    old = _public_symbol_headers(old_src)
    new = _public_symbol_headers(new_src)
    if old is None or new is None:
        return []
    return sorted(k for k in old if k in new and old[k] != new[k])


def lost_symbols_against_baseline(ws: Path, repo_root: Path | str,
                                  max_files: int = 40) -> list[dict]:
    """Compare workspace Python files to the pristine repo for lost public symbols."""
    root = Path(repo_root)
    out: list[dict] = []
    for p in sorted(ws.rglob("*.py")):
        rel = p.relative_to(ws).as_posix()
        if rel.startswith("tests/") or any(
                part in (".venv", "__pycache__", ".git", ".pytest_cache",
                         ".hypothesis", ".harness")
                for part in rel.split("/")):
            continue
        base = root / rel
        if not base.exists():
            continue
        try:
            old = base.read_text(encoding="utf-8", errors="replace")
            new = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lost = _public_lost_symbols(old, new)
        if lost:
            out.append({"path": rel, "lost": lost})
            if len(out) >= max_files:
                break
    return out


def _annotation_kind(ann: ast.AST | None) -> str | None:
    if ann is None:
        return None
    try:
        text = ast.unparse(ann)
    except Exception:
        return None
    low = text.strip().strip("'\"").lower()
    for prefix in ("typing.", "builtins.", "collections.abc."):
        low = low.replace(prefix, "")
    for k in ("frozenset", "tuple", "list", "dict", "set", "str", "bytes",
              "int", "float", "bool"):
        if low == k or low.startswith(k + "[") or low.startswith(k + "."):
            return "set" if k == "frozenset" else k
    return None


def _collect_return_kinds(ws: Path, rel: str, tree: ast.AST) -> dict[str, str]:
    kinds: dict[str, str] = {}
    p = ws / rel
    files = [p]
    try:
        files += [q for q in sorted(p.parent.glob("*.py"))
                  if q != p and q.name != "__init__.py"]
    except OSError:
        pass
    for f in files:
        try:
            t = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for node in t.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                k = _annotation_kind(node.returns)
                if k and node.name not in kinds:
                    kinds[node.name] = k
            elif isinstance(node, ast.ClassDef):
                for m in node.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        k = _annotation_kind(m.returns)
                        if k and m.name not in kinds:
                            kinds[m.name] = k
    return kinds


def _static_type_errors(ws: Path, rel: str, src: str) -> list[str]:
    """Lightweight annotated container type check (catches tuple - set etc.).

    This is deliberately conservative: it only reports operations where both
    operand kinds are known from local annotations/assignments or sibling
    function return annotations, so it never guesses about unknown values.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    return_kinds = _collect_return_kinds(ws, rel, tree)
    errors: list[str] = []
    seen: set[tuple[int, str]] = set()

    def infer(node, env: dict[str, str]) -> str | None:
        if node is None:
            return None
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                return "bool"
            if isinstance(v, int):
                return "int"
            if isinstance(v, float):
                return "float"
            if isinstance(v, str):
                return "str"
            if isinstance(v, bytes):
                return "bytes"
            return None
        if isinstance(node, ast.Tuple):
            return "tuple"
        if isinstance(node, ast.List):
            return "list"
        if isinstance(node, ast.Set):
            return "set"
        if isinstance(node, ast.Dict):
            return "dict"
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                nm = node.func.id
                if nm in return_kinds:
                    return return_kinds[nm]
                if nm in ("tuple", "list", "set", "frozenset", "dict", "str",
                          "int", "float", "bool"):
                    return "set" if nm == "frozenset" else nm
        return None

    def add_err(node, msg: str) -> None:
        ln = int(getattr(node, "lineno", 0) or 0)
        key = (ln, msg)
        if key not in seen:
            seen.add(key)
            errors.append(f"static type error line {ln}: {msg}")

    def check_expr(node, env: dict[str, str]) -> None:
        if node is None:
            return
        if isinstance(node, ast.BinOp):
            lk = infer(node.left, env)
            rk = infer(node.right, env)
            op = node.op
            if isinstance(op, ast.Sub):
                valid = {"set", "int", "float", "bool"}
                if lk is not None and lk not in valid:
                    add_err(node, f"unsupported operand type(s) for -: "
                                  f"'{lk}' and '{rk or 'unknown'}'")
                elif rk is not None and lk in ("set",) and rk not in valid:
                    add_err(node, f"unsupported operand type(s) for -: "
                                  f"'{lk}' and '{rk}'")
            elif isinstance(op, ast.BitOr):
                valid = {"set", "dict", "int", "bool"}
                if lk is not None and lk not in valid:
                    add_err(node, f"unsupported operand type(s) for |: "
                                  f"'{lk}' and '{rk or 'unknown'}'")
                elif rk is not None and lk in ("set", "dict") and rk not in valid:
                    add_err(node, f"unsupported operand type(s) for |: "
                                  f"'{lk}' and '{rk}'")
            elif isinstance(op, (ast.BitAnd, ast.BitXor)):
                valid = {"set", "int", "bool"}
                if lk is not None and lk not in valid:
                    add_err(node, f"unsupported operand type(s) for "
                                  f"{'&' if isinstance(op, ast.BitAnd) else '^'}: "
                                  f"'{lk}' and '{rk or 'unknown'}'")
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                check_expr(child, env)

    def walk_stmt(node, env: dict[str, str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                check_expr(d, env)
            env2 = dict(env)
            all_args = (list(getattr(node.args, "posonlyargs", []))
                        + list(node.args.args)
                        + list(node.args.kwonlyargs))
            for a in all_args:
                k = _annotation_kind(a.annotation)
                if k:
                    env2[a.arg] = k
            for st in node.body:
                walk_stmt(st, env2)
            return
        if isinstance(node, ast.ClassDef):
            for st in node.body:
                walk_stmt(st, env)
            return
        if isinstance(node, ast.Assign):
            check_expr(node.value, env)
            k = infer(node.value, env)
            if k:
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        env[t.id] = k
            return
        if isinstance(node, ast.AnnAssign):
            check_expr(node.value, env)
            k = _annotation_kind(node.annotation)
            if k is None and node.value is not None:
                k = infer(node.value, env)
            if k and isinstance(node.target, ast.Name):
                env[node.target.id] = k
            return
        if isinstance(node, ast.AugAssign):
            check_expr(node.value, env)
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                walk_stmt(child, env)
            elif isinstance(child, ast.expr):
                check_expr(child, env)

    env: dict[str, str] = {}
    for st in tree.body:
        walk_stmt(st, env)
    return errors


MYPY_LIBS = ROOT / "buildchain" / "typecheck_libs"


MYPY_CACHE = Path(tempfile.gettempdir()) / "harness_mypy_cache"


_MYPY_RESULT_CACHE: dict[str, list[str]] = {}


def _changed_line_numbers(old_src: str, new_src: str) -> set[int]:
    old_lines = old_src.splitlines()
    new_lines = new_src.splitlines()
    changed: set[int] = set()
    sm = difflib.SequenceMatcher(None, old_lines, new_lines)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "insert"):
            changed.update(range(j1 + 1, j2 + 1))
    return changed


def _mypy_python() -> str:
    """Pick a Python interpreter compatible with the bundled mypy build.

    The bundled mypy/`librt` binaries are compiled for cp312. Running them
    under a newer venv Python fails with ModuleNotFoundError('librt.internal'),
    so prefer an explicit override, then the current interpreter if cp312,
    then the project venv Python 3.12.
    """
    override = os.environ.get("HARNESS_MYPY_PY", "").strip()
    if override and Path(override).is_file():
        return override
    if sys.version_info[:2] == (3, 12):
        return sys.executable
    bundled_mypy = MYPY_LIBS / "mypy"
    if any(bundled_mypy.glob("*.cp312-*.pyd")):
        for cand in (
            _hp.default_repo_root() / ".venv" / "Scripts" / "python.exe",
            Path(os.environ.get("HARNESS_FALLBACK_PY312", "")).expanduser(),
            Path(r"C:\Users\Clancy\AppData\Local\Programs\Python\Python312\python.exe"),
        ):
            if cand.is_file():
                return str(cand)
    return sys.executable


def _mypy_type_errors(ws: Path, rels: list[str],
                      before_sources: dict[str, str] | None = None,
                      timeout: float = 25.0) -> list[str]:
    """Run bundled mypy on edited files, reporting only errors on changed lines."""
    if typecheck_mode() != "mypy" or not rels:
        return []
    if not (MYPY_LIBS / "mypy").exists():
        return []
    paths: list[str] = []
    for rel in rels:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is not None:
            paths.append(str(p))
    if not paths:
        return []
    cache_key_parts = [str(ws), ",".join(rels)]
    for rel in rels:
        p = ws / rel
        try:
            cache_key_parts.append(hashlib.sha256(p.read_bytes()).hexdigest())
        except OSError:
            pass
        old = (before_sources or {}).get(rel)
        if old is not None:
            cache_key_parts.append(hashlib.sha256(old.encode("utf-8")).hexdigest())
    key = hashlib.sha256("|".join(cache_key_parts).encode("utf-8")).hexdigest()
    if key in _MYPY_RESULT_CACHE:
        return list(_MYPY_RESULT_CACHE[key])
    ws_hash = hashlib.sha256(str(ws.resolve()).encode("utf-8")).hexdigest()[:16]
    cache_dir = MYPY_CACHE / ws_hash
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = (str(MYPY_LIBS)
                         + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""))
    cmd = [_mypy_python(), "-m", "mypy", "--no-error-summary",
           "--show-error-codes", "--no-color-output", "--ignore-missing-imports",
           "--follow-imports=silent", "--cache-dir", str(cache_dir),
           *paths]
    try:
        r = subprocess.run(cmd, cwd=str(ws), env=env, capture_output=True,
                           text=True, timeout=timeout)
    except Exception:
        _MYPY_RESULT_CACHE[key] = []
        return []
    wanted = {str(x).replace("\\", "/").lstrip("/"): x for x in rels}
    out: list[str] = []
    ws_norm = str(ws.resolve()).replace("\\", "/").lower()
    for line in (r.stdout or "").splitlines():
        m = re.match(r"^(.+?):(\d+): error: (.+?)(?:\s+\[([A-Za-z0-9_-]+)\])?$", line)
        if not m:
            continue
        path_s, lineno_s, msg, code = m.group(1), m.group(2), m.group(3), m.group(4)
        path_norm = path_s.replace("\\", "/")
        if path_norm.lower().startswith(ws_norm + "/"):
            rel_norm = path_norm[len(ws_norm) + 1:]
        else:
            rel_norm = path_norm
        if rel_norm not in wanted:
            continue
        ln = int(lineno_s)
        old = (before_sources or {}).get(rel_norm)
        if old is not None:
            try:
                new_src = (ws / rel_norm).read_text(encoding="utf-8", errors="replace")
            except OSError:
                new_src = ""
            changed = _changed_line_numbers(old, new_src)
            if ln not in changed:
                continue
        tag = f" [{code}]" if code else ""
        out.append(f"{rel_norm}: mypy line {ln}: {msg}{tag}")
    _MYPY_RESULT_CACHE[key] = list(out)
    return out


def _function_annotations_missing(fn) -> list[str]:
    missing: list[str] = []
    args = (list(getattr(fn.args, "posonlyargs", []))
            + list(fn.args.args) + list(fn.args.kwonlyargs))
    for a in args:
        if a.arg in ("self", "cls"):
            continue
        if a.annotation is None:
            missing.append(a.arg)
    if fn.args.vararg is not None and fn.args.vararg.annotation is None:
        missing.append("*" + fn.args.vararg.arg)
    if fn.args.kwarg is not None and fn.args.kwarg.annotation is None:
        missing.append("**" + fn.args.kwarg.arg)
    if fn.returns is None:
        missing.append("return")
    return missing


def _defs_by_key(src: str) -> dict[str, tuple[str, ast.AST]]:
    out: dict[str, tuple[str, ast.AST]] = {}
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = (ast.get_source_segment(src, node) or "", node)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[f"{node.name}.{sub.name}"] = (
                        ast.get_source_segment(src, sub) or "", sub)
    return out


def _untyped_new_or_changed_defs(old_src: str | None, new_src: str) -> list[str]:
    """New or signature-changed defs that lack parameter/return annotations."""
    new_defs = _defs_by_key(new_src)
    old_defs = _defs_by_key(old_src) if old_src is not None else {}
    out: list[str] = []
    for key, (seg, node) in new_defs.items():
        old = old_defs.get(key)
        is_new = old is None
        sig_changed = False
        if old is not None:
            try:
                old_sig = ast.unparse(old[1].args) + "->" + ast.unparse(old[1].returns) \
                    if old[1].returns is not None else ast.unparse(old[1].args)
                new_sig = ast.unparse(node.args) + "->" + ast.unparse(node.returns) \
                    if node.returns is not None else ast.unparse(node.args)
                sig_changed = old_sig != new_sig
            except Exception:
                sig_changed = old[0] != seg
        if not is_new and not sig_changed:
            continue
        missing = _function_annotations_missing(node)
        if missing:
            out.append(f"{key} (missing: {', '.join(missing)})")
    return out


def _infer_default_literal(ws: Path, task: dict | None, param: str) -> str | None:
    """Infer a default literal for `param` from visible test call sites."""
    if not param:
        return None
    paths: list[str] = []
    for key in ("phase_tests", "visible_test_paths"):
        for p in (task or {}).get(key) or []:
            s = str(p).replace("\\", "/")
            if s and s not in paths:
                paths.append(s)
    for t in sorted(ws.glob("tests/test_*.py")):
        rel = t.relative_to(ws).as_posix()
        if rel not in paths:
            paths.append(rel)
    pat = re.compile(rf"""\b{re.escape(param)}\s*=\s*('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?|True|False)""")
    for rel in paths:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=True, must_exist=True)
        if p is None:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        m = pat.search(txt)
        if m:
            return m.group(1)
    return None


def deterministic_fixers_enabled(task: dict | None) -> bool:
    """Task-agnostic default: optional aggressive fixers require explicit opt-in."""
    task = task or {}
    if task.get("allow_deterministic_fixers") or task.get("harness_fixers"):
        return True
    raw = os.environ.get("HARNESS_DETERMINISTIC_FIXERS", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def fix_undefined_default_constants(ws: Path, applied: list[str] | None,
                                    task: dict | None = None,
                                    ph: dict | None = None) -> list[dict]:
    """Define missing uppercase constants used as defaults from visible-test literals."""
    results: list[dict] = []
    for rel_raw in (applied or []):
        rel = str(rel_raw or "").replace("\\", "/").lstrip("/")
        if not rel.endswith(".py"):
            continue
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None:
            continue
        src = p.read_text(encoding="utf-8", errors="replace")
        uses = _undefined_default_uses(src)
        if not uses:
            continue
        tree = ast.parse(src)
        lines = src.splitlines()
        insert_after = 0
        for idx, node in enumerate(tree.body):
            is_doc = (idx == 0 and isinstance(node, ast.Expr)
                      and isinstance(node.value, ast.Constant)
                      and isinstance(node.value.value, str))
            if is_doc or isinstance(node, (ast.Import, ast.ImportFrom)):
                insert_after = max(insert_after, getattr(node, "end_lineno", node.lineno))
        for name, param in uses:
            literal = _infer_default_literal(ws, task, param)
            if literal is None:
                continue
            line = f"{name} = {literal}"
            lines.insert(insert_after, line)
            insert_after += 1
            new_src = "\n".join(lines) + ("\n" if src.endswith("\n") else "")
            try:
                compile(new_src, rel, "exec")
            except SyntaxError:
                continue
            p.write_text(new_src, encoding="utf-8")
            _journal_change(ws, rel, actor="deterministic",
                            reason="fix_undefined_default_constants", old_src=src)
            src = new_src
            results.append({"ok": True, "path": rel, "constant": name,
                            "literal": literal, "param": param})
    return results


def _journal_change(ws: Path, rel, *, actor: str = "model",
                    reason: str = "", old_src: str | None = None,
                    phase=None, extra: dict | None = None) -> None:
    try:
        import run_journal as _rj
        old_sources = None
        if old_src is not None:
            key = str(rel or "").replace("\\", "/").lstrip("/")
            old_sources = {key: old_src}
        _rj.record_file_action(ws, [str(rel)], actor=actor, reason=reason,
                               phase=phase, old_sources=old_sources,
                               extra=extra)
    except Exception:
        pass


def _journal_delete(ws: Path, rel, *, actor: str = "harness",
                    reason: str = "", phase=None) -> None:
    try:
        import run_journal as _rj
        _rj.record_delete(ws, str(rel), actor=actor, reason=reason, phase=phase)
    except Exception:
        pass


def _missing_self_calls(src: str) -> list[dict]:
    """Find private ``self.<name>(...)`` calls with no method/attribute on the class."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    out: list[dict] = []
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        if any(not (isinstance(b, ast.Name) and b.id == "object") for b in cls.bases):
            continue
        members: set[str] = set()
        for sub in cls.body:
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                members.add(sub.name)
                for node in ast.walk(sub):
                    if (isinstance(node, (ast.Assign, ast.AnnAssign))
                            and isinstance(getattr(node, "targets", [None])[0] if isinstance(node, ast.Assign) else node.target, ast.Attribute)
                            and isinstance((node.targets[0] if isinstance(node, ast.Assign) else node.target).value, ast.Name)
                            and (node.targets[0] if isinstance(node, ast.Assign) else node.target).value.id == "self"):
                        tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
                        members.add(tgt.attr)
            elif isinstance(sub, ast.Assign):
                for t in sub.targets:
                    if isinstance(t, ast.Name):
                        members.add(t.id)
            elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                members.add(sub.target.id)
        seen: set[str] = set()
        for fn in cls.body:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "self"
                        and node.func.attr not in members
                        and node.func.attr not in seen):
                    seen.add(node.func.attr)
                    out.append({"class": cls.name, "method": node.func.attr,
                                "line": getattr(node, "lineno", 0),
                                "args": [a.arg for a in fn.args.args
                                         if a.arg not in ("self", "cls")][:3]})
    return out


def _top_level_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for n in getattr(tree, "body", []) or []:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            names.add(n.target.id)
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                names.add(a.asname or a.name)
        elif isinstance(n, ast.Import):
            for a in n.names:
                names.add((a.asname or a.name).split(".")[0])
    return names


def _add_import_name(src: str, nm: str, mod: str) -> str | None:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    lines = src.splitlines()
    top_from = [n for n in tree.body
                if isinstance(n, ast.ImportFrom) and n.level == 1
                and n.module == mod]
    for n in top_from:
        if any((a.asname or a.name) == nm for a in n.names):
            return None
    for n in top_from:
        if n.lineno == getattr(n, "end_lineno", n.lineno):
            line = lines[n.lineno - 1]
            if ("(" not in line and ")" not in line and "#" not in line
                    and all(a.asname is None for a in n.names)):
                lines[n.lineno - 1] = line.rstrip() + f", {nm}"
                new_src = "\n".join(lines) + ("\n" if src.endswith("\n") else "")
                try:
                    compile(new_src, "<import-fix>", "exec")
                except SyntaxError:
                    lines[n.lineno - 1] = line
                else:
                    return new_src
    last_imp = 0
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            last_imp = max(last_imp, getattr(n, "end_lineno", n.lineno))
    if last_imp <= 0 and tree.body and isinstance(tree.body[0], ast.Expr):
        v = getattr(tree.body[0], "value", None)
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            last_imp = getattr(tree.body[0], "end_lineno", 0)
    lines.insert(last_imp, f"from .{mod} import {nm}")
    new_src = "\n".join(lines) + ("\n" if src.endswith("\n") else "")
    try:
        compile(new_src, "<import-fix>", "exec")
    except SyntaxError:
        return None
    return new_src


def _sibling_defining(p: Path, nm: str, target_src: str = "") -> list[str]:
    mods: list[str] = []
    for sib in sorted(p.parent.glob("*.py")):
        if sib == p or sib.name == "__init__.py":
            continue
        try:
            st = ast.parse(sib.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        if nm in _top_level_names(st):
            mods.append(sib.stem)
    if len(mods) > 1 and target_src:
        imported = re.findall(r"from\s+\.([A-Za-z_]\w*)\s+import", target_src)
        preferred = [m for m in mods if m in imported]
        if len(preferred) == 1:
            return preferred
    return mods


def _import_module_names(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return set()
    out: set[str] = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out.add(t.id)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out.add(n.target.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                out.add(a.asname or a.name.split(".")[0])
    return out


def _closest_import_name(bad: str, valid: set[str]) -> str | None:
    """Map an unresolved imported name to a uniquely plausible sibling symbol."""
    if bad in valid:
        return bad
    words = _symbol_tokens(bad)
    if "_" in bad:
        prefix = bad.split("_", 1)[0] + "_"
        cands = sorted(n for n in valid if n.startswith(prefix))
        if len(cands) == 1:
            return cands[0]
    if words:
        suffix = words[-1]
        matching = sorted(
            n for n in valid
            if _symbol_tokens(n) and _symbol_tokens(n)[-1] == suffix)
        if len(matching) == 1:
            return matching[0]
        # Ambiguous role suffix (e.g. several classes ending in a common role):
        # prefer a conventional abstract/base declaration when unique.
        base_markers = {"base", "abstract", "default", "generic"}
        marked = [n for n in matching
                  if base_markers & set(_symbol_tokens(n))]
        if len(marked) == 1:
            return marked[0]
    scored = sorted(
        ((difflib.SequenceMatcher(None, bad, n).ratio(), n)
         for n in valid if n and not n.startswith("_")),
        reverse=True)
    if (scored and scored[0][0] >= 0.78
            and (len(scored) == 1
                 or scored[0][0] - scored[1][0] >= 0.10)):
        return scored[0][1]
    return None


def _symbol_tokens(name: str) -> list[str]:
    """Split a Python identifier into lowercase semantic tokens."""
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name or ""))
    return [p.lower() for p in re.split(r"[^A-Za-z0-9]+", parts) if p]


def _symbol_match_score(bad: str, cand: str) -> float:
    """Score how plausibly *cand* is the intended spelling of *bad*."""
    if not bad or not cand or bad == cand:
        return 0.0
    bt = _symbol_tokens(bad)
    ct = _symbol_tokens(cand)
    if not bt or not ct:
        return 0.0
    shared = 0.0
    for b in bt:
        if len(b) < 3:
            continue
        for c in ct:
            if len(c) < 3:
                continue
            if b == c:
                shared += 1.0
            elif (b.startswith(c) or c.startswith(b)) and min(len(b), len(c)) >= 4:
                shared += 0.6
    seq = difflib.SequenceMatcher(None, bad.lower(), cand.lower()).ratio()
    if shared <= 0.0 and seq < 0.78:
        return 0.0
    lead = bool(bt and ct and bt[0] == ct[0] and len(bt[0]) >= 3)
    if not lead and seq < 0.78 and shared < 2.0:
        return 0.0
    score = shared + seq
    # Sharing the leading semantic token is a strong signal for renaming drift
    # such as ALPHA_POLICY -> ALPHA_RETRY or helper_impl -> helper.
    if lead:
        score += 1.5
    return score


def _best_local_symbol_alias(bad: str, candidates: set[str],
                              *, margin: float = 0.20,
                              kinds: dict[str, set[str]] | None = None,
                              allowed_kinds: set[str] | None = None) -> str | None:
    scored = sorted(
        ((_symbol_match_score(bad, c), c) for c in candidates
         if c and c != bad and not c.startswith("__")
         and (not allowed_kinds or not kinds
              or (kinds.get(c, set()) & allowed_kinds))),
        reverse=True)
    if not scored or scored[0][0] <= 0.0:
        return None
    if len(scored) > 1 and scored[0][0] - scored[1][0] < margin:
        return None
    return scored[0][1]


def _module_own_symbol_kinds(tree: ast.AST) -> dict[str, set[str]]:
    """Classify module-level own definitions as callable/dict/constant."""
    out: dict[str, set[str]] = {}

    def mark(name: str, kind: str) -> None:
        out.setdefault(name, set()).add(kind)

    def walk_body(stmts) -> None:
        for n in stmts or []:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                mark(n.name, "callable")
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                targets = (list(n.targets) if isinstance(n, ast.Assign)
                           else [n.target])
                value = getattr(n, "value", None)
                kind = "constant"
                if isinstance(value, ast.Dict):
                    kind = "dict"
                elif isinstance(value, ast.Lambda):
                    kind = "callable"
                elif (isinstance(value, ast.Call)
                      and isinstance(value.func, ast.Name)
                      and value.func.id in {"dict", "defaultdict", "OrderedDict"}):
                    kind = "dict"
                for t in targets:
                    if isinstance(t, ast.Name):
                        mark(t.id, kind)
            elif isinstance(n, (ast.If, ast.Try)):
                walk_body(getattr(n, "body", []))
                walk_body(getattr(n, "orelse", []))
                walk_body(getattr(n, "finalbody", []))
    walk_body(getattr(tree, "body", []))
    return out


def _module_own_symbols(tree: ast.AST) -> set[str]:
    """Names defined by assignments/defs at module level (excludes imports)."""
    out: set[str] = set()
    for n in getattr(tree, "body", []) or []:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out.add(t.id)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out.add(n.target.id)
        elif isinstance(n, (ast.If, ast.Try)):
            sub = ast.Module(body=list(getattr(n, "body", []) or [])
                             + list(getattr(n, "orelse", []) or []),
                             type_ignores=[])
            out |= _module_own_symbols(sub)
    return out


def _format_from_import(node: ast.ImportFrom, items: list[str],
                        nl: str) -> str:
    prefix = f"from {'.' * int(node.level)}{node.module or ''} import "
    if not items:
        return ""
    indent = " " * int(node.col_offset or 0)
    if node.end_lineno and node.end_lineno > node.lineno:
        inner = indent + "    "
        body = "".join(f"{inner}{item},{nl}" for item in items)
        return f"{prefix}({nl}{body}{indent}){nl}"
    return f"{prefix}{', '.join(items)}{nl}"


def fix_bad_import_names(ws: Path, text: str = "") -> list[dict]:
    """Repair nonexistent names imported from sibling modules.

    Handles gate failures like ``ImportError: cannot import name
    'missing_name' from 'pkg.sibling'`` by renaming to the uniquely matching
    sibling symbol or dropping an unused bad alias. Scans all workspace
    modules so one pass clears the whole batch of hallucinated imports.
    """
    skip_dirs = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
                 "tests", ".hypothesis", "cache"}
    fixed: list[dict] = []
    try:
        files = sorted(ws.rglob("*.py"))
    except OSError:
        return []
    for p in files:
        try:
            rel = p.relative_to(ws).as_posix()
        except ValueError:
            continue
        if any(part in skip_dirs for part in rel.split("/")):
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        mods: list[tuple[ast.ImportFrom, list[str], dict]] = []
        renamed: list[dict] = []
        removed: list[str] = []
        rename_usages: dict[str, str] = {}
        local_uses: set[str] = set()
        for sub in ast.walk(tree):
            if isinstance(sub, ast.Name):
                local_uses.add(sub.id)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.level:
                continue
            base = p.parent
            for _ in range(int(node.level) - 1):
                base = base.parent
            if node.module:
                cand = base / (node.module.replace(".", "/") + ".py")
                if not cand.is_file():
                    cand = base / node.module.replace(".", "/") / "__init__.py"
            else:
                cand = base / "__init__.py"
            if not cand.is_file():
                continue
            valid = _import_module_names(cand)
            if not valid:
                continue
            new_items: list[str] = []
            item_changed = False
            seen_local: set[str] = set()
            for a in node.names:
                if a.name == "*":
                    new_items.append("*")
                    continue
                imported = a.name
                local = a.asname or a.name
                if imported not in valid:
                    repl = _closest_import_name(imported, valid)
                    if (local not in local_uses
                            or (a.asname is None and repl is None)):
                        # Unused bogus alias: drop it. Used but no confident
                        # mapping: leave it for the model.
                        if local not in local_uses:
                            removed.append(a.name)
                            item_changed = True
                            continue
                    elif repl is not None:
                        imported = repl
                        if a.asname:
                            local = a.asname
                        else:
                            local = repl
                            rename_usages[a.name] = repl
                        renamed.append({"from": a.name, "to": repl})
                        item_changed = True
                formatted = (f"{imported} as {a.asname}"
                             if a.asname else imported)
                if local in seen_local:
                    item_changed = True
                    continue
                seen_local.add(local)
                if formatted not in new_items:
                    new_items.append(formatted)
            if item_changed:
                mods.append((node, new_items, {"renamed": renamed,
                                               "removed": removed}))
        if not mods:
            continue
        nl = "\r\n" if "\r\n" in src else "\n"
        lines = src.splitlines(keepends=True)
        all_renamed: list[dict] = []
        all_removed: list[str] = []
        for node, items, info in sorted(
                mods, key=lambda x: x[0].lineno, reverse=True):
            rep = _format_from_import(node, items, nl)
            lines[node.lineno - 1:node.end_lineno] = rep.splitlines(
                keepends=True) if rep else []
            all_renamed.extend(info["renamed"])
            all_removed.extend(info["removed"])
        new_src = "".join(lines)
        if rename_usages:
            import io
            import tokenize
            try:
                toks = []
                for tok in tokenize.generate_tokens(io.StringIO(new_src).readline):
                    if (tok.type == tokenize.NAME
                            and tok.string in rename_usages):
                        tok = tokenize.TokenInfo(
                            tok.type, rename_usages[tok.string],
                            tok.start, tok.end, tok.line)
                    toks.append(tok)
                new_src = tokenize.untokenize(toks)
            except (tokenize.TokenError, IndentationError):
                continue
        try:
            compile(new_src, rel, "exec")
        except SyntaxError:
            continue
        try:
            p.write_text(new_src, encoding="utf-8")
        except OSError:
            continue
        _journal_change(ws, rel, actor="deterministic",
                        reason="fix_bad_import_names", old_src=src)
        fixed.append({"path": rel, "renamed": all_renamed,
                      "removed": all_removed})
    return fixed


def _visible_module_api_contract(ws: Path, text: str):
    """Extract (module, name, expected_kind) contract from test evidence.

    Generic declarations recognised: importlib alias imports, alias attribute
    / getattr / hasattr checks, ``isinstance(..., dict)``, ``callable(...)``,
    call results asserted as dict, and ``for name in (...): hasattr(alias,
    name)`` loops.  When the evidence names a concrete test file that exists in
    the workspace, the whole file is scanned so all API checks in that test are
    handled in one deterministic pass.
    """
    contract_text = str(text or "")
    for m in re.finditer(r"([A-Za-z0-9_./\\-]*tests[A-Za-z0-9_./\\-]*\.py)", contract_text):
        rel = m.group(1).replace("\\", "/").lstrip("/")
        try:
            p = (ws / rel).resolve()
            if p.is_file() and ws.resolve() in p.parents:
                contract_text += "\n" + p.read_text(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue
    alias_mods: dict[str, str] = {}
    for m in re.finditer(
            r"(?m)^\s*([A-Za-z_]\w*)\s*=\s*importlib\.import_module\(\s*"
            r"['\"]([A-Za-z_][\w.]*)['\"]\s*\)", contract_text):
        alias_mods[m.group(1)] = m.group(2)
    pairs: list[tuple[str, str]] = []
    for m in re.finditer(
            r"module\s+['\"]([A-Za-z_][A-Za-z0-9_.]*)['\"]\s+has no attribute\s+['\"]?([A-Za-z_]\w*)",
            contract_text):
        pairs.append((m.group(1), m.group(2)))
    for m in re.finditer(
            r"(?:^|\n)\s*-?\s*(?:module\s+)?['\"]?([A-Za-z_][A-Za-z0-9_.]*)"
            r"['\"]?\s+is missing module-level name\(s\)[^:]*:\s*([^\n]+)",
            contract_text):
        mod = m.group(1)
        for nm in re.findall(r"[A-Za-z_]\w*", m.group(2)):
            pairs.append((mod, nm))
    expected: dict[tuple[str, str], set[str]] = {}

    def note(mod: str, nm: str, kind: str) -> None:
        pairs.append((mod, nm))
        expected.setdefault((mod, nm), set()).add(kind)

    for alias, mod in alias_mods.items():
        for m in re.finditer(
                rf"getattr\(\s*{re.escape(alias)}\s*,\s*['\"]([A-Za-z_]\w*)['\"]",
                contract_text):
            note(mod, m.group(1), "present")
        for m in re.finditer(
                rf"(?<![\w.]){re.escape(alias)}\.([A-Za-z_]\w*)",
                contract_text):
            note(mod, m.group(1), "present")
        for m in re.finditer(
                rf"isinstance\(\s*getattr\(\s*{re.escape(alias)}\s*,\s*"
                rf"['\"]([A-Za-z_]\w*)['\"]\s*,[^)]*\)\s*,\s*dict\s*\)",
                contract_text):
            note(mod, m.group(1), "dict")
        for m in re.finditer(
                rf"isinstance\(\s*{re.escape(alias)}\.([A-Za-z_]\w*)\s*,\s*dict\s*\)",
                contract_text):
            note(mod, m.group(1), "dict")
        for m in re.finditer(
                rf"callable\(\s*getattr\(\s*{re.escape(alias)}\s*,\s*"
                rf"['\"]([A-Za-z_]\w*)['\"]", contract_text):
            note(mod, m.group(1), "callable")
        for m in re.finditer(
                rf"callable\(\s*{re.escape(alias)}\.([A-Za-z_]\w*)\s*\)",
                contract_text):
            note(mod, m.group(1), "callable")
        for m in re.finditer(
                rf"(?m)^\s*([A-Za-z_]\w*)\s*=\s*{re.escape(alias)}\.([A-Za-z_]\w*)\s*\(",
                contract_text):
            var, nm = m.group(1), m.group(2)
            kind = ("callable_dict"
                    if re.search(rf"isinstance\(\s*{re.escape(var)}\s*,\s*dict\s*\)",
                                 contract_text) else "callable")
            note(mod, nm, kind)
        for m in re.finditer(
                r"for\s+([A-Za-z_]\w*)\s+in\s*[\(\[]([^\)\]]*)[\)\]]\s*:",
                contract_text):
            var = m.group(1)
            literals = re.findall(r"['\"]([A-Za-z_]\w*)['\"]", m.group(2))
            window = contract_text[m.end():m.end() + 900]
            if re.search(
                    rf"(?:hasattr|getattr)\(\s*{re.escape(alias)}\s*,\s*"
                    rf"{re.escape(var)}\b", window):
                for lit in literals:
                    note(mod, lit, "present")
    return pairs, expected


def _append_module_definition(src: str, addition: str) -> str:
    body = src
    if body and not body.endswith("\n"):
        body += "\n"
    if body and not body.endswith("\n\n"):
        body += "\n"
    return body + addition.rstrip("\n") + "\n"


def _top_assign_names(node: ast.stmt) -> list[str]:
    """Names assigned by one top-level Assign/AnnAssign statement."""
    names: list[str] = []
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                names.append(target.id)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for elt in target.elts:
                    if isinstance(elt, ast.Name):
                        names.append(elt.id)
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        names.append(node.target.id)
    return names


def fix_duplicate_top_assignments(ws: Path, text: str = "", *,
                                  on_before_write=None) -> list[dict]:
    """Remove earlier duplicate module-level assignments.

    An insert-style edit can repeat a top-level constants block (or ``__all__``)
    verbatim before the existing one.  Python silently keeps the last
    assignment, but the AST preflight rejects duplicate unconditional
    assignments.  Drop the earlier duplicate statements so runtime semantics
    are unchanged and exactly one top-level definition remains.
    """
    fixed: list[dict] = []
    skip_dirs = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
                 "tests", ".hypothesis", "cache"}
    for p in sorted(ws.rglob("*.py")):
        try:
            rel = p.relative_to(ws).as_posix()
        except ValueError:
            continue
        if any(part in skip_dirs for part in rel.split("/")):
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        nodes: list[tuple[ast.stmt, list[str]]] = []
        for node in tree.body:
            names = _top_assign_names(node)
            if names:
                nodes.append((node, names))
        last_idx: dict[str, int] = {}
        for idx, (_node, names) in enumerate(nodes):
            for nm in names:
                last_idx[nm] = idx
        doomed: list[tuple[ast.stmt, list[str]]] = []
        for idx, (node, names) in enumerate(nodes):
            if names and all(last_idx.get(nm, -1) > idx for nm in names):
                doomed.append((node, names))
        if not doomed:
            continue
        lines = src.splitlines(keepends=True)
        removed_names: list[str] = []
        for node, names in sorted(doomed, key=lambda x: x[0].lineno,
                                  reverse=True):
            start = node.lineno - 1
            end = getattr(node, "end_lineno", node.lineno)
            del lines[start:end]
            removed_names.extend(names)
        new_src = "".join(lines)
        try:
            compile(new_src, rel, "exec")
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
        _journal_change(ws, rel, actor="deterministic",
                        reason="fix_duplicate_top_assignments", old_src=src)
        fixed.append({"path": rel, "names": removed_names,
                      "kind": "duplicate_top_assignments"})
    return fixed


def _oracle_source_contract(ws: Path, oracle: dict | None
                            ) -> tuple[dict[str, str], dict[str, set[str]], str]:
    """Extract member->category and member->attribute-tag sets from an oracle file."""
    if not isinstance(oracle, dict) or not oracle.get("file"):
        return {}, {}, ""
    try:
        src = Path(oracle["file"]).read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return {}, {}, ""
    best: dict[str, str] = {}
    best_score = -1
    for node in tree.body:
        val = None
        if isinstance(node, ast.Assign):
            val = node.value
        elif isinstance(node, ast.AnnAssign):
            val = node.value
        if not isinstance(val, ast.Dict):
            continue
        pairs: dict[str, str] = {}
        ok = True
        for k, v in zip(val.keys, val.values):
            if (isinstance(k, ast.Constant) and isinstance(k.value, str)
                    and isinstance(v, ast.Constant) and isinstance(v.value, str)):
                pairs[k.value] = v.value
            else:
                ok = False
                break
        if not ok or len(pairs) < 2:
            continue
        # Prefer the mapping whose keys correspond to actual workspace modules
        # (SOURCE_KIND) over relation-id metadata tables (EXPECTED_KIND).
        score = 0
        for key in pairs:
            if key and any(True for c in ws.glob(f"**/{key}.py")
                           if not any(part in ("tests", "__pycache__", ".venv", ".git")
                                      for part in c.relative_to(ws).parts)):
                score += 1
        if score > best_score:
            best, best_score = pairs, score
    tag_entries: list[tuple[str, str, list[str]]] = []
    attr_counts: dict[str, int] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.For) or not isinstance(node.iter, (ast.Tuple, ast.List)):
            continue
        names = [e.value for e in node.iter.elts
                 if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        if not names:
            continue
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Compare)
                    and len(sub.ops) == 1 and isinstance(sub.ops[0], ast.In)
                    and len(sub.comparators) == 1
                    and isinstance(sub.left, ast.Constant)
                    and isinstance(sub.left.value, str)
                    and isinstance(sub.comparators[0], ast.Attribute)):
                attr = sub.comparators[0].attr
                tag_entries.append((attr, sub.left.value, names))
                attr_counts[attr] = attr_counts.get(attr, 0) + 1
    caps: dict[str, set[str]] = {}
    if attr_counts:
        target_attr = max(sorted(attr_counts), key=lambda a: attr_counts[a])
        for attr, tag, names in tag_entries:
            if attr != target_attr:
                continue
            for nm in names:
                caps.setdefault(nm, set()).add(tag)
    prefix = ""
    m = re.search(r"""import_module\(\s*f["']([A-Za-z_][\w.]*)\.\{""", src)
    if m:
        prefix = m.group(1)
    return best, caps, prefix


def fix_provenance(fix: dict, phase=None) -> dict:
    """Provenance record for one deterministic gate fixer result."""
    fix = dict(fix or {})
    kind = str(fix.get("kind") or "")
    action = str(fix.get("action") or "")
    if kind.startswith("stub_") or action.startswith("synth_"):
        prov_kind = "contract_stub"
    else:
        prov_kind = "deterministic_fix"
    return {
        "kind": prov_kind,
        "phase": phase,
        "path": fix.get("path"),
        "name": fix.get("name"),
        "action": action or kind,
        "fix_kind": kind,
        "detail": json.dumps(fix, sort_keys=True, default=str),
    }


def _name_bound_locally(tree: ast.AST, name: str) -> bool:
    """True when *name* is bound as a local/module variable or parameter."""
    for node in ast.walk(tree):
        if isinstance(node, ast.arg) and node.arg == name:
            return True
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) \
                and node.id == name:
            return True
        if isinstance(node, ast.ExceptHandler) and node.name == name:
            return True
        if isinstance(node, ast.alias):
            local = node.asname or node.name.split(".")[0]
            if local == name:
                return True
    return False


def _name_is_attribute_or_keyword(tree: ast.AST, name: str) -> bool:
    """True when *name* is used as an attribute or keyword-argument label."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == name:
            return True
        if isinstance(node, ast.keyword) and node.arg == name:
            return True
    return False


def fix_undefined_local_references(ws: Path, text: str) -> list[dict]:
    """Rename module-local undefined references to their intended definition.

    Model edits often define a module-level symbol and then reference a drifted
    spelling of it (``ALPHA_RETRY`` defined but ``ALPHA_POLICY`` used, or
    ``helper`` defined but ``helper_impl`` called).  When preflight
    reports an undefined global name in the same file and exactly one local
    module-level symbol is an unambiguous semantic match, rename the references
    via tokenize and accept only if the file still compiles and the undefined
    name disappears.
    """
    if not text:
        return []
    per_file: dict[str, list[str]] = {}
    for m in re.finditer(
            r"([A-Za-z0-9_./\\-]+\.py):\d*:?[^\n]*?undefined name\(s\)\s+"
            r"([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)", str(text)):
        rel = m.group(1).replace("\\", "/")
        if rel.startswith("tests/"):
            continue
        for nm in [x.strip() for x in m.group(2).split(",") if x.strip()]:
            if re.fullmatch(r"[A-Za-z_]\w*", nm):
                bucket = per_file.setdefault(rel, [])
                if nm not in bucket:
                    bucket.append(nm)
    if not per_file:
        return []

    def resolve(rel: str) -> Path | None:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None and "/" not in rel:
            cands = [c for c in ws.rglob(rel)
                     if c.is_file() and not any(
                         part in (".venv", "__pycache__", ".git", "tests")
                         for part in c.relative_to(ws).parts)]
            if len(cands) == 1:
                p = cands[0]
        return p

    fixed: list[dict] = []
    for rel, names in per_file.items():
        p = resolve(rel)
        if p is None:
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        rel_p = str(_wg.relative_to_workspace(p, ws) or p.name).replace("\\", "/")
        own = _module_own_symbols(tree)
        defined = _top_level_names(tree)
        for bad in names:
            if bad in defined or bad in _RUNTIME_BUILTINS:
                continue
            # A locally bound name is a broken edit, not a drifted module-level
            # symbol: do not rewrite call sites or introduce invented aliases.
            if _name_bound_locally(tree, bad):
                continue
            if _name_is_attribute_or_keyword(tree, bad):
                continue
            cand = _best_local_symbol_alias(bad, own)
            if not cand:
                continue
            try:
                import io
                import tokenize
                toks = []
                for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                    if tok.type == tokenize.NAME and tok.string == bad:
                        tok = tokenize.TokenInfo(
                            tok.type, cand, tok.start, tok.end, tok.line)
                    toks.append(tok)
                new_src = tokenize.untokenize(toks)
                compile(new_src, rel_p, "exec")
                if bad in _undefined_runtime_names(new_src):
                    continue
                if bad in _undefined_default_constants(new_src):
                    continue
            except (tokenize.TokenError, IndentationError, SyntaxError):
                continue
            if new_src == src:
                continue
            try:
                p.write_text(new_src, encoding="utf-8")
            except OSError:
                continue
            _journal_change(ws, rel_p, actor="deterministic",
                            reason="fix_undefined_local_references",
                            old_src=src)
            fixed.append({"path": rel_p, "name": bad, "to": cand,
                          "kind": "local_reference"})
            src = new_src
            own = _module_own_symbols(ast.parse(src))
            defined = _top_level_names(ast.parse(src))
    return fixed


def fix_decorator_imports_static(ws: Path, paths: list[str] | None,
                                 *, on_before_write=None) -> list[dict]:
    """Proactively import sibling symbols used in decorators/class bases."""
    import builtins
    builtin_names = set(dir(builtins))
    fixed: list[dict] = []
    notified = False
    for raw in paths or []:
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if not rel.endswith(".py"):
            continue
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None:
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        old_src = src
        defined = _top_level_names(tree) | builtin_names
        needed: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for dec in node.decorator_list:
                    for sub in ast.walk(dec):
                        if (isinstance(sub, ast.Name) and sub.id not in defined
                                and sub.id not in needed):
                            needed.append(sub.id)
                if isinstance(node, ast.ClassDef):
                    for base in node.bases:
                        for sub in ast.walk(base):
                            if (isinstance(sub, ast.Name) and sub.id not in defined
                                    and sub.id not in needed):
                                needed.append(sub.id)
        changed = False
        for nm in needed[:4]:
            mods = _sibling_defining(p, nm, src)
            if len(mods) != 1:
                continue
            new_src = _add_import_name(src, nm, mods[0])
            if new_src is None:
                continue
            src = new_src
            changed = True
            fixed.append({"path": _wg.relative_to_workspace(p, ws) or p.name,
                          "name": nm, "module": mods[0], "kind": "decorator"})
        if changed:
            if on_before_write is not None and not notified:
                on_before_write()
                notified = True
            try:
                p.write_text(src, encoding="utf-8")
            except OSError:
                continue
            _journal_change(ws, _wg.relative_to_workspace(p, ws) or p.name,
                            actor="deterministic", reason="fix_decorator_imports_static",
                            old_src=old_src)
    return fixed


def fix_wrong_sibling_package_imports(ws: Path, paths: list[str] | None,
                                      *, on_before_write=None) -> list[dict]:
    """Rewrite ``from <package-dir>.<sibling> import ...`` to a relative import.

    Models often write ``from subpkg.sibling import name`` inside
    ``pkg/subpkg/*.py`` even though no top-level ``subpkg`` package exists.
    When the file's parent directory contains the sibling module, rewrite to
    a relative import and compile-check before writing.
    """
    fixed: list[dict] = []
    seen: set[str] = set()
    notified = False
    for raw in paths or []:
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if not rel.endswith(".py") or rel in seen:
            continue
        seen.add(rel)
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None:
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        parent = p.parent
        parent_parts = set(parent.relative_to(ws).parts)
        lines = src.splitlines(keepends=True)
        changed = False
        hits: list[str] = []
        for i, line in enumerate(lines):
            m = re.match(
                r"^(\s*)from\s+([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_.]*)\s+import\s+(.+)$",
                line.rstrip("\r\n"))
            if not m:
                continue
            indent, top, rest, names = m.groups()
            if not top or top not in parent_parts:
                continue
            if (ws / top).exists():
                continue
            cand = parent / rest.replace(".", "/")
            if not (cand.with_suffix(".py").is_file() or (cand / "__init__.py").is_file()):
                continue
            ending = line[len(line.rstrip("\r\n")):]
            new_line = f"{indent}from .{rest} import {names}{ending}"
            if new_line != line:
                lines[i] = new_line
                changed = True
                hits.append(f"{top}.{rest}->.{rest}")
        if not changed:
            continue
        new_src = "".join(lines)
        try:
            compile(new_src, rel, "exec")
        except SyntaxError:
            continue
        if on_before_write is not None and not notified:
            on_before_write()
            notified = True
        old_src = src
        try:
            p.write_text(new_src, encoding="utf-8")
        except OSError:
            continue
        _journal_change(ws, rel, actor="deterministic",
                        reason="fix_wrong_sibling_package_imports",
                        old_src=old_src)
        fixed.append({"path": rel, "imports": hits})
    return fixed


def applied_preflight_paths(ws: Path, phase_paths: list[str],
                            touched_paths, current_files) -> list[str]:
    """Paths to preflight after edits/rollback without future missing files.

    ``phase_paths`` spans all required files for context, but files belonging
    to later phases do not exist yet and must not be treated as applied edits.
    Current-phase files are always checked (even if missing), previously
    existing phase files are checked, and any touched path is checked.
    """
    out: list[str] = []
    current = {
        str(x or "").replace("\\", "/").lstrip("/")
        for x in (current_files or [])
    }
    for x in list(phase_paths or []):
        rel = str(x or "").replace("\\", "/").lstrip("/")
        if not rel or rel in out:
            continue
        if rel in current or _wg.resolve_workspace_path(
                ws, rel, allow_tests=False, must_exist=True) is not None:
            out.append(rel)
    for x in sorted(touched_paths or ()):
        rel = str(x or "").replace("\\", "/").lstrip("/")
        if rel and rel not in out:
            out.append(rel)
    return out


def ast_contract_preflight(ws: Path, task: dict | None, ph: dict | None = None,
                           applied: list[str] | None = None,
                           inventory: dict | None = None,
                           before_sources: dict[str, str] | None = None,
                           run_mypy: bool = True) -> dict:
    """Post-edit AST/compile preflight + required-symbol contract check."""
    errors: list[str] = []
    warnings: list[str] = []
    checked: list[str] = []
    lost_symbols: list[dict] = []
    type_errors_all: list[str] = []
    mypy_errors: list[str] = []
    untyped_defs: list[str] = []
    for rel_raw in (applied or []):
        rel = str(rel_raw or "").replace("\\", "/").lstrip("/")
        if not rel.endswith(".py") or rel in checked:
            continue
        checked.append(rel)
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None:
            errors.append(f"{rel}: applied file is missing or unsafe")
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            compile(src, rel, "exec")
        except SyntaxError as exc:
            errors.append(f"{rel}: syntax error line {exc.lineno}: {exc.msg}")
            continue
        except Exception as exc:
            errors.append(f"{rel}: compile failed: {exc}")
            continue
        dup = _dup_defs(src)
        if dup:
            errors.append(f"{rel}: duplicate def {dup}: replace the existing definition")
        dup_assigns = _dup_top_assignments(src)
        if dup_assigns:
            dname, dline1, dline2 = dup_assigns[0]
            errors.append(
                f"{rel}: duplicate top-level assignment {dname} at lines "
                f"{dline1} and {dline2}; remove the stale definition")
        undef = _undefined_default_constants(src)
        if undef:
            errors.append(
                f"{rel}: undefined name(s) {', '.join(undef)} used in a default/base"
                " (would raise NameError at import); define them at module level")
        undef_rt = [n for n in _undefined_runtime_names(src)
                    if n not in set(undef or [])]
        if undef_rt:
            errors.append(
                f"{rel}: undefined name(s) {', '.join(undef_rt)} referenced at runtime"
                " (would raise NameError); import or define them at module level")
        for miss in _missing_self_calls(src):
            if miss["method"].startswith("_"):
                errors.append(
                    f"{rel}: class {miss['class']} calls undefined helper "
                    f"self.{miss['method']}(); define {miss['class']}.{miss['method']}")
        old_src = (before_sources or {}).get(rel)
        if old_src is None and before_sources:
            old_src = before_sources.get(rel.replace("/", "\\"))
        if old_src is not None:
            lost = _public_lost_symbols(old_src, src)
            if lost:
                lost_symbols.append({"path": rel, "lost": lost})
                errors.append(
                    f"{rel}: lost existing symbol(s) {', '.join(lost)}; restore them "
                    "(regression from an earlier edit)")
        for te in _static_type_errors(ws, rel, src):
            type_errors_all.append(f"{rel}: {te}")
            errors.append(f"{rel}: {te}")
        if require_typed_enabled():
            old_typed_src = (before_sources or {}).get(rel)
            if old_typed_src is None and before_sources:
                old_typed_src = before_sources.get(rel.replace("/", "\\"))
            for uf in _untyped_new_or_changed_defs(old_typed_src, src):
                untyped_defs.append(f"{rel}: {uf}")
                errors.append(
                    f"{rel}: untyped new/changed function {uf}; add parameter and "
                    "return annotations")
    if run_mypy and typecheck_mode() == "mypy" and checked:
        mypy_errors = _mypy_type_errors(ws, checked, before_sources)
        for me in mypy_errors:
            errors.append(me)
    inv = inventory if inventory is not None else required_symbol_inventory(ws, task, ph)
    missing = []
    missing_kwargs = []
    declared_symbols = {str(x) for x in ((task or {}).get("required_symbols") or [])}
    for e in inv.get("items") or []:
        if e.get("exists"):
            continue
        evidence = e.get("evidence") or [""]
        explicit = (e.get("symbol") in declared_symbols
                    or any(str(ev).startswith("spec:") for ev in evidence))
        if e.get("kind") == "kwarg":
            missing_kwargs.append(e)
            msg = (f"AST contract: {e.get('class')}.__init__ does not accept required "
                   f"constructor kwarg {e.get('kwarg')}= (evidence: {evidence[0]})")
        else:
            missing.append(e)
            msg = (f"AST contract: missing required symbol {e.get('symbol')} "
                   f"(evidence: {evidence[0]})")
        (errors if explicit else warnings).append(msg)
    return {"ok": not errors, "errors": errors, "warnings": warnings,
            "checked": checked, "inventory": inv,
            "missing_symbols": missing, "missing_kwargs": missing_kwargs,
            "lost_symbols": lost_symbols, "type_errors": type_errors_all,
            "mypy_errors": mypy_errors, "untyped_defs": untyped_defs}


def phase_contract_text(ws: Path, task: dict | None, ph: dict | None,
                        oracle: dict | None = None) -> str:
    """Compact phase contract: target files, visible tests/assertions, oracle relations."""
    task = task or {}
    ph = ph or {}
    files = [str(f).replace("\\", "/") for f in (ph.get("files") or [])]
    tests = []
    for t in list(task.get("phase_tests") or []) + list(task.get("visible_test_paths") or []):
        t = str(t).replace("\\", "/")
        if t not in tests:
            tests.append(t)
    assertions = []
    test_names = []
    for t in tests:
        p = _wg.resolve_workspace_path(ws, t, allow_tests=True, must_exist=True)
        if p is None:
            continue
        try:
            body = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for ln in body:
            s = ln.strip()
            if s.startswith("def test_"):
                test_names.append(s.split("(", 1)[0][4:])
            elif s.startswith("assert ") and len(assertions) < 16:
                assertions.append(s[:180])
    lines = ["PHASE CONTRACT (must hold before the phase is done):"]
    if files:
        lines.append("- Target files: " + ", ".join(files))
    if tests:
        lines.append("- Visible test files: " + ", ".join(tests))
    if test_names:
        lines.append("- Test functions: " + ", ".join(test_names[:24]))
    if assertions:
        lines.append("- Key assertions:")
        lines.extend("  - " + a for a in assertions)
    if oracle and oracle.get("file"):
        try:
            rel_src = Path(oracle["file"]).read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(rel_src)
            rel_nodes = [n for n in tree.body
                         if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and n.name.startswith("relation_")]
            rels = [n.name for n in rel_nodes]
            if rels:
                lines.append("- Oracle relations: " + ", ".join(rels))
                reqs = []
                for n in rel_nodes:
                    for sub in ast.walk(n):
                        if isinstance(sub, ast.Assert) and len(reqs) < 28:
                            msg = ast.unparse(sub.msg) if sub.msg is not None else ""
                            reqs.append(f"  - {n.name}: {ast.unparse(sub.test)[:220]}"
                                        + (f"  # {msg[:100]}" if msg else ""))
                if reqs:
                    lines.append("- Oracle assertions (must hold):")
                    lines.extend(reqs)
                excerpts = []
                for n in rel_nodes:
                    seg = ast.get_source_segment(rel_src, n) or ""
                    if seg:
                        excerpts.append(seg)
                joined = "\n\n".join(excerpts)
                if joined:
                    if len(joined) > 6000:
                        joined = joined[:6000] + "\n# ... oracle source truncated ..."
                    lines.append("- Oracle relation contract source (must hold):")
                    lines.append(joined)
                    lines.append("- If an oracle relation imports one module and checks its module-level constants, those constants must already be correct without depending on other modules being imported first.")
        except Exception:
            pass
    req_txt = required_symbols_text(ws, task, ph)
    if req_txt:
        lines.extend(req_txt.splitlines())
    lines.append("- If a required method/function does not exist yet, ADD it with the "
                 "class/new_method fields or with symbol + create:true + replace; "
                 "do not use symbol-replace on a missing symbol.")
    return "\n".join(lines)
