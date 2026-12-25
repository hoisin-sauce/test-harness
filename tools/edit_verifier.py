"""Unified edit verifier: syntax, AST/duplicate/decorator, doc audit, versions.

``verify_source`` is the canonical pre-write validator used by apply_edits.
``verify_batch`` is a dry-run verifier on a temp copy for probes/benchmarks.
"""
from __future__ import annotations

import ast
import shutil
import tempfile
import time
from pathlib import Path


def _dup_decorated_defs(tree: ast.AST) -> str:
    """First duplicate def name in a scope where decorators are involved.

    ``longscope_twoagent._dup_defs`` deliberately exempts decorated defs to
    allow property setters and ``@overload`` stubs.  This helper catches the
    remaining accidental duplicate definitions (for example the same decorated
    function pasted twice) while still exempting those legitimate patterns.
    """
    scopes: list[list[ast.stmt]] = []
    stack: list[list[ast.stmt]] = [list(getattr(tree, "body", []) or [])]
    while stack:
        body = stack.pop()
        scopes.append(body)
        for node in body:
            if isinstance(node, ast.ClassDef):
                stack.append(list(node.body))
    exempt_suffixes = {"overload", "setter", "deleter", "getter"}
    for body in scopes:
        groups: dict[str, list[ast.AST]] = {}
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                groups.setdefault(node.name, []).append(node)
        for name, nodes in groups.items():
            if len(nodes) < 2:
                continue
            decs = [ast.unparse(d) for n in nodes
                    for d in getattr(n, "decorator_list", [])]
            if any(d.split(".")[-1] in exempt_suffixes for d in decs):
                continue
            if decs:
                return name
    return ""


def verify_source(rel: str, old_src: str, new_src: str,
                  doc_warn_list: list[str] | None = None) -> dict:
    t0 = time.perf_counter()
    errors: list[str] = []
    warnings: list[str] = []
    checks = {"syntax": True, "duplicate_def": True, "decorators": True,
              "doc_audit": True, "noop": True}
    if old_src == new_src:
        checks["noop"] = False
        errors.append("no-op edit: new content is identical to current text")
    if not str(rel).endswith(".py"):
        return {"ok": not errors, "errors": errors, "warnings": warnings,
                "checks": checks, "ms": round((time.perf_counter() - t0) * 1000, 3)}
    try:
        compile(new_src, rel, "exec")
    except (SyntaxError, ValueError) as exc:
        checks["syntax"] = False
        msg = getattr(exc, "msg", None) or str(exc)
        errors.append(f"syntax: {msg}")
        return {"ok": False, "errors": errors, "warnings": warnings,
                "checks": checks, "ms": round((time.perf_counter() - t0) * 1000, 3)}
    # Lazy import avoids a module cycle; these helpers have no server side effects.
    import longscope_twoagent as ta
    dup = ta._dup_defs(new_src)
    if dup:
        checks["duplicate_def"] = False
        errors.append(f"would create a duplicate def {dup}: replace the existing one")
    try:
        tree = ast.parse(new_src)
    except (SyntaxError, ValueError):
        tree = None
    if tree is not None:
        dup_dec = _dup_decorated_defs(tree)
        if dup_dec and not dup:
            checks["duplicate_def"] = False
            errors.append(
                f"would create a duplicate def {dup_dec}: replace the existing one")
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                decs = [ast.unparse(d) for d in getattr(node, "decorator_list", [])]
                if len(decs) != len(set(decs)):
                    seen: set[str] = set()
                    dup_dec_name = next(d for d in decs if d in seen or seen.add(d))
                    checks["decorators"] = False
                    errors.append(
                        f"would create a duplicate decorator @{dup_dec_name} on "
                        f"{node.name}: remove the repeated decorator")
    problems, warns = ta.doc_audit(old_src, new_src)
    if problems:
        checks["doc_audit"] = False
        errors.append(problems[0])
    if warns:
        warnings.extend(warns)
        if doc_warn_list is not None:
            doc_warn_list.extend(warns)
    return {"ok": not errors, "errors": errors, "warnings": warnings,
            "checks": checks, "ms": round((time.perf_counter() - t0) * 1000, 3)}


def verify_batch(ws: Path, edits: list[dict], *, expected_versions=None,
                 forbid_find_paths=None) -> dict:
    """Dry-run verify an edit batch on a temp copy without touching *ws*."""
    t0 = time.perf_counter()

    def _ms() -> float:
        return round((time.perf_counter() - t0) * 1000, 3)

    tmp: Path | None = None
    try:
        ws = Path(ws)
        if not ws.is_dir():
            return {"ok": False, "applied": [], "rejected": [],
                    "error": f"workspace not found: {ws}", "ms": _ms()}
        import longscope_twoagent as ta
        tmp = Path(tempfile.mkdtemp(prefix="edit-verify-"))
        tws = tmp / "ws"
        shutil.copytree(ws, tws, ignore=shutil.ignore_patterns(
            "__pycache__", ".pytest_cache", ".hypothesis", ".harness",
            ".venv", ".git", ".hg", ".svn"))
        applied, rejected = ta.apply_edits(
            tws, edits or [], stop_on_reject=False, log=False,
            expected_versions=expected_versions,
            forbid_find_paths=forbid_find_paths)
        return {"ok": bool(applied and not rejected), "applied": applied,
                "rejected": rejected, "ms": _ms()}
    except Exception as exc:
        return {"ok": False, "applied": [], "rejected": [],
                "error": f"{type(exc).__name__}: {exc}", "ms": _ms()}
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
