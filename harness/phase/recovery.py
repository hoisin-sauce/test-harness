"""Recovery helpers for rollback targeting, find0 policy and safe preflight repair."""
from __future__ import annotations

import re
from pathlib import Path

import workspace_guard as _wg


def is_find_policy_rejection(why: str) -> bool:
    """True when find/replace was refused by policy, not by an anchor miss."""
    return "find/replace disabled" in str(why or "").strip().lower()


def existing_workspace_paths(ws: Path, paths) -> list[str]:
    """Return normalized workspace-relative files that exist after a revert."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in paths or []:
        rel = _wg.normalize_rel_path(str(raw or ""))
        if not rel or rel in seen:
            continue
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=True, must_exist=True)
        if p is not None and p.is_file():
            seen.add(rel)
            out.append(rel)
    return out


def fatal_error_files(errors) -> list[str]:
    """Normalized production paths named by fatal preflight/gate errors."""
    out: list[str] = []
    for err in errors or []:
        m = re.match(r"\s*([A-Za-z0-9_./\\-]+\.py):", str(err))
        if not m:
            continue
        rel = _wg.normalize_rel_path(m.group(1))
        if rel and rel not in out and not _wg.is_locked_path(rel):
            out.append(rel)
    return out


def gate_failure_files(gate_result, allowed_paths=None) -> list[str]:
    """Production source files referenced by failing gate lines."""
    lines = list((gate_result or {}).get("tail") or [])
    lines.append(str((gate_result or {}).get("last") or ""))
    allowed = None
    if allowed_paths is not None:
        allowed = {_wg.normalize_rel_path(x)
                   for x in allowed_paths or [] if str(x or "").strip()}
    out: list[str] = []
    for line in lines:
        s = str(line or "").replace("\\", "/")
        for m in re.finditer(r"([A-Za-z0-9_./-]+\.py):\d+", s):
            rel = _wg.normalize_rel_path(m.group(1))
            if (not rel or rel.startswith("tests/") or rel in out
                    or _wg.is_locked_path(rel)):
                continue
            if allowed is not None and rel not in allowed:
                continue
            out.append(rel)
    return out


def targeted_rollback_files(new_fatal_errors, gate_result,
                            applied_paths) -> list[str]:
    """Files to restore for a targeted rollback of one repair attempt."""
    applied = {_wg.normalize_rel_path(x)
               for x in applied_paths or [] if str(x or "").strip()}
    if not applied:
        return []
    files = fatal_error_files(new_fatal_errors)
    if not files:
        files = gate_failure_files(gate_result, allowed_paths=applied)
    return [f for f in files if f in applied]


def apply_safe_undefined_repairs(ws: Path, errors, *, phase=None,
                                 apply_import_fixes=None,
                                 fix_bad_imports=None) -> list[dict]:
    """Run conservative undefined-name/import repairs before rollback decisions."""
    errs = [str(e) for e in (errors or [])]
    if not errs:
        return []
    text = "\n".join(errs)
    fixed: list[dict] = []
    if any("undefined name" in e for e in errs):
        if apply_import_fixes is not None:
            fixed.extend(list(apply_import_fixes(ws, errs, phase=phase) or []))
        if fix_bad_imports is not None:
            fixed.extend(list(fix_bad_imports(ws, text) or []))
    elif any(("cannot import name" in e or "ImportError" in e) for e in errs):
        if fix_bad_imports is not None:
            fixed.extend(list(fix_bad_imports(ws, text) or []))
    return fixed


def small_batch_limit(validation_failure_streak, *, threshold: int = 2,
                      limit: int = 2) -> int | None:
    try:
        n = int(validation_failure_streak or 0)
    except (TypeError, ValueError):
        n = 0
    return max(1, int(limit)) if n >= max(1, int(threshold)) else None


def small_batch_guidance(validation_failure_streak, *, threshold: int = 2,
                         limit: int = 2) -> str:
    lim = small_batch_limit(validation_failure_streak,
                            threshold=threshold, limit=limit)
    if lim is None:
        return ""
    return (
        "Previous repair turns had repeated edit validation failures: emit at "
        f"most {lim} edits in this batch, each changing one file with a minimal "
        "replacement body; split larger rewrites across turns.")
