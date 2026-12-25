"""Per-run manifest of harness/model-generated self-tests.

Generated tests are useful coverage helpers but must not be confused with the
locked evaluator tests (visible/hidden).  The manifest records provenance,
hashes and the latest advisory run so final gates can:
  * exclude generated tests from authoritative pass/fail gates,
  * detect missing/modified generated files (manifest integrity), and
  * run them separately as advisory self-tests ("double check everything").
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

try:
    from . import workspace_guard as _wg
except ImportError:  # loaded as a top-level module from tools/
    import workspace_guard as _wg

MANIFEST_REL = ".harness/generated_tests.json"
SCHEMA_VERSION = 1


def manifest_path(ws: Path) -> Path:
    return Path(ws) / MANIFEST_REL


def _sha256_file(p: Path) -> str:
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return ""


def _default() -> dict:
    return {"schema_version": SCHEMA_VERSION, "tests": {}, "updated_at": None}


def load(ws: Path) -> dict:
    p = manifest_path(ws)
    if not p.exists():
        return _default()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("tests"), dict):
            return data
    except (OSError, ValueError):
        pass
    return _default()


def save(ws: Path, data: dict) -> None:
    p = manifest_path(ws)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass


def _rel(rel: str) -> str:
    return _wg.normalize_rel_path(str(rel or ""))


def _resolve_rel(ws: Path, rel) -> tuple[str, Path] | None:
    """Validate a manifest path stays inside *ws*; return (norm_rel, path)."""
    if not isinstance(rel, str) or not rel.strip():
        return None
    p = _wg.resolve_workspace_path(ws, rel, allow_tests=True)
    if p is None:
        return None
    norm = _rel(rel)
    if not norm:
        return None
    return norm, p


def record(ws: Path, rel: str, *, phase=None, status: str = "active",
           result: dict | None = None) -> dict:
    resolved = _resolve_rel(Path(ws), rel)
    if resolved is None:
        return {}
    rel, p = resolved
    data = load(ws)
    ent = data["tests"].get(rel)
    if not isinstance(ent, dict):
        ent = {}
    ent.update({"path": rel, "origin": "harness_generated",
                "status": status, "phase": phase})
    if isinstance(result, dict):
        ent["last_result"] = {
            k: result.get(k) for k in
            ("written", "reused", "generated", "passed_now",
             "failed_on_baseline", "vacuous", "note")
            if k in result
        }
    if p.is_file():
        ent["sha256"] = _sha256_file(p)
        ent["size"] = p.stat().st_size
    else:
        ent.pop("sha256", None)
        ent.pop("size", None)
    ent["updated_at"] = round(time.time(), 3)
    data["tests"][rel] = ent
    data["updated_at"] = round(time.time(), 3)
    save(ws, data)
    return ent


def mark_discarded(ws: Path, rel: str, *, note: str = "") -> None:
    resolved = _resolve_rel(Path(ws), rel)
    if resolved is None:
        return
    rel, _p = resolved
    data = load(ws)
    ent = data["tests"].get(rel)
    if not isinstance(ent, dict):
        return
    ent["status"] = "discarded"
    if note:
        ent["discarded_note"] = str(note)[:240]
    ent["updated_at"] = round(time.time(), 3)
    data["updated_at"] = round(time.time(), 3)
    save(ws, data)


def active_paths(ws: Path, *, existing_only: bool = True) -> list[str]:
    ws = Path(ws)
    data = load(ws)
    out = []
    for rel, ent in sorted(data.get("tests", {}).items()):
        if not isinstance(ent, dict) or ent.get("status") != "active":
            continue
        resolved = _resolve_rel(ws, rel)
        if resolved is None:
            continue
        norm, p = resolved
        if existing_only and not p.is_file():
            continue
        if norm not in out:
            out.append(norm)
    return out


def verify(ws: Path) -> dict:
    ws = Path(ws)
    data = load(ws)
    issues: list[dict] = []
    active: list[str] = []
    for raw_rel, ent in sorted((data.get("tests") or {}).items()):
        if not isinstance(ent, dict) or ent.get("status") != "active":
            continue
        resolved = _resolve_rel(ws, raw_rel)
        if resolved is None:
            issues.append({"path": raw_rel, "why": "invalid_path"})
            continue
        rel, p = resolved
        if rel not in active:
            active.append(rel)
        if not p.is_file():
            issues.append({"path": rel, "why": "missing"})
            continue
        actual = _sha256_file(p)
        expected = ent.get("sha256")
        if not isinstance(expected, str) or not expected:
            issues.append({"path": rel, "why": "missing_hash"})
            continue
        if actual != expected:
            issues.append({"path": rel, "why": "hash_mismatch",
                           "expected": expected, "actual": actual})
    return {"ok": not issues, "issues": issues, "active": active,
            "manifest": MANIFEST_REL, "tests": len(active)}


def record_run(ws: Path, exit_code, *, tail=None, elapsed_s=None) -> None:
    ws = Path(ws)
    try:
        code = int(exit_code)
    except (TypeError, ValueError):
        code = 1
    try:
        elapsed = None if elapsed_s is None else float(elapsed_s)
    except (TypeError, ValueError):
        elapsed = None
    if isinstance(tail, str):
        tail_lines = tail.splitlines()
    elif tail is None:
        tail_lines = []
    else:
        try:
            tail_lines = [str(x) for x in tail]
        except TypeError:
            tail_lines = []
    data = load(ws)
    for raw_rel, ent in list((data.get("tests") or {}).items()):
        if not isinstance(ent, dict) or ent.get("status") != "active":
            continue
        if _resolve_rel(ws, raw_rel) is None:
            continue
        ent["last_advisory_run"] = {
            "exit": code,
            "passed": code == 0,
            "elapsed_s": elapsed,
            "tail": tail_lines[-4:],
            "ts": round(time.time(), 3),
        }
    data["updated_at"] = round(time.time(), 3)
    save(ws, data)


def refresh_after_restore(ws: Path, *, reason: str = "revert") -> None:
    """Reconcile manifest hashes/status after the workspace was reverted."""
    ws = Path(ws)
    data = load(ws)
    changed = False
    tests = data.get("tests") or {}
    for raw_rel, ent in list(tests.items()):
        if not isinstance(ent, dict):
            continue
        status = ent.get("status")
        if status not in ("active", "discarded"):
            continue
        resolved = _resolve_rel(ws, raw_rel)
        if resolved is None:
            continue
        rel, p = resolved
        if status == "active":
            if p.is_file():
                sha = _sha256_file(p)
                size = p.stat().st_size
                if ent.get("sha256") != sha or ent.get("size") != size:
                    ent["sha256"] = sha
                    ent["size"] = size
                    changed = True
            else:
                ent["status"] = "discarded"
                ent["discarded_note"] = f"missing after {reason}"
                changed = True
        elif status == "discarded" and p.is_file():
            # A restore/revert can bring back a previously discarded test.
            # Remove the stale generated file so manifest and disk agree;
            # if removal is impossible, reactivate it consistently instead.
            logical = ws / rel
            removed = False
            try:
                if _wg.is_workspace_relative(logical, ws) and not logical.is_dir():
                    logical.unlink()
                    removed = True
            except OSError:
                removed = False
            if not removed:
                sha = _sha256_file(p)
                try:
                    size = p.stat().st_size
                except OSError:
                    size = 0
                ent["status"] = "active"
                ent["sha256"] = sha
                ent["size"] = size
                ent.pop("discarded_note", None)
            changed = True
    if changed:
        data["updated_at"] = round(time.time(), 3)
        save(ws, data)


def summary(ws: Path) -> dict:
    ws = Path(ws)
    data = load(ws)
    tests = data.get("tests") or {}
    active = [r for r, e in sorted(tests.items())
              if isinstance(e, dict) and e.get("status") == "active"
              and _resolve_rel(ws, r) is not None]
    return {
        "manifest": MANIFEST_REL,
        "schema_version": data.get("schema_version", SCHEMA_VERSION),
        "generated_total": len(tests),
        "active": active,
        "verify": verify(ws),
    }
