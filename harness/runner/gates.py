"""Task-runner gate selection, fingerprints and visible/hidden gates (Phase 6)."""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

from harness.compat import CallProxy

LEGACY_MODULE = "longscope_task"
_GATE_OPTIONS_LOCAL = threading.local()


@contextmanager
def phase_gate_full_results(enabled: bool = True):
    """Collect the full failed-test node set while this thread runs a gate."""
    prev = bool(getattr(_GATE_OPTIONS_LOCAL, "full_results", False))
    _GATE_OPTIONS_LOCAL.full_results = bool(enabled)
    try:
        yield
    finally:
        _GATE_OPTIONS_LOCAL.full_results = prev


def _phase_gate_full_results() -> bool:
    return bool(getattr(_GATE_OPTIONS_LOCAL, "full_results", False))


def _parse_failed_node_ids(lines) -> list[str]:
    out: list[str] = []
    for raw in lines or []:
        s = str(raw).strip()
        m = re.match(
            r"^(?:FAILED|ERROR)\s+([A-Za-z0-9_./\\-]+\.py(?:::[^\s]+)?)", s)
        if not m:
            continue
        node = m.group(1).replace("\\", "/")
        if node not in out:
            out.append(node)
    return out


def _sync_lt_globals() -> None:
    """Refresh module globals from tools/longscope_task (monkeypatch compat)."""
    legacy = sys.modules.get("longscope_task")
    if legacy is None:
        return
    g = globals()
    for k, v in vars(legacy).items():
        if k.startswith("__") or k == "_sync_lt_globals":
            continue
        g[k] = v


def check_plan(plan: dict, task: dict, ws: Path) -> list[str]:
    _sync_lt_globals()
    if not isinstance(plan, dict):
        return ["plan must be a JSON object"]
    if not isinstance(task, dict):
        task = {}
    errs: list[str] = []
    raw_phases = plan.get("phases")
    if raw_phases is None:
        phases = []
    elif isinstance(raw_phases, list):
        phases = raw_phases
    else:
        errs.append("plan phases must be a list")
        phases = []
    raw_task_phases = task.get("phases")
    min_phases = (len(raw_task_phases)
                  if isinstance(raw_task_phases, list) and raw_task_phases
                  else 3)
    if len(phases) < min_phases:
        errs.append(f"plan has {len(phases)} phases, need >= {min_phases}")
    ids = set()
    id_types = set()
    for p in phases:
        if not isinstance(p, dict):
            errs.append("phase entry must be an object")
            continue
        pid = p.get("id")
        if pid is None or isinstance(pid, bool) or not isinstance(pid, (int, str)):
            errs.append(f"phase id must be int or string: {pid!r}")
        elif pid in ids:
            errs.append(f"duplicate phase id: {pid}")
        else:
            ids.add(pid)
            id_types.add(type(pid).__name__)
    if len(id_types) > 1:
        errs.append("phase ids must all be int or all be string")
    for p in phases:
        if not isinstance(p, dict):
            continue
        raw_files = p.get("files")
        if raw_files is None:
            files = []
        elif isinstance(raw_files, list) and all(isinstance(f, str) for f in raw_files):
            files = raw_files
        else:
            errs.append(f"phase {p.get('id')}: files must be a list of strings")
            files = []
        for f in files:
            if _wg.resolve_workspace_path(ws, str(f), allow_tests=True) is None:
                errs.append(f"phase {p.get('id')}: unsafe file path: {f}")
            elif not (ws / f).exists() and f not in task.get("required_files", []):
                errs.append(f"phase {p.get('id')}: file does not exist: {f}")
        raw_deps = p.get("depends_on")
        if raw_deps is None:
            deps = []
        elif isinstance(raw_deps, list):
            deps = raw_deps
        else:
            errs.append(f"phase {p.get('id')}: depends_on must be a list")
            deps = []
        for dep in deps:
            if isinstance(dep, bool) or not isinstance(dep, (int, str)):
                errs.append(f"phase {p.get('id')}: invalid dependency {dep!r}")
            elif dep not in ids:
                errs.append(f"phase {p.get('id')}: unknown dependency {dep}")
    # acyclic + coverage
    seen, stack = set(), set()

    def visit(i, path):
        if i in path:
            errs.append(f"dependency cycle: {path + [i]}")
            return
        if i in seen:
            return
        for p in phases:
            if not isinstance(p, dict) or p.get("id") != i:
                continue
            raw_deps = p.get("depends_on")
            if not isinstance(raw_deps, list):
                continue
            for d in raw_deps:
                if isinstance(d, bool) or not isinstance(d, (int, str)):
                    continue
                visit(d, path + [i])
        seen.add(i)

    for i in ids:
        visit(i, [])
    raw_required = task.get("required_files", [])
    required_files = ([f for f in raw_required if isinstance(f, str)]
                      if isinstance(raw_required, list) else [])
    declared: set = set()
    for p in phases:
        if not isinstance(p, dict):
            continue
        raw_files = p.get("files")
        if isinstance(raw_files, list) and all(isinstance(f, str) for f in raw_files):
            declared.update(raw_files)
    for f in required_files:
        if f not in declared:
            errs.append(f"plan does not touch required file: {f}")
    if not plan.get("invariants"):
        errs.append("plan has no invariants")
    return errs


def oracle_failed_relation_sources(oracle: dict | None, verdict: dict | None,
                                   max_chars: int = 3000) -> str:
    """Return source excerpts of failed oracle relations (production contract)."""
    _sync_lt_globals()
    if not isinstance(oracle, dict) or not oracle.get("file") or not isinstance(verdict, dict):
        return ""
    failed_ids = []
    for key in ("invariant_failures", "delta_failures"):
        for f in verdict.get(key) or []:
            if isinstance(f, dict) and f.get("id"):
                failed_ids.append(str(f["id"]))
    if not failed_ids:
        return ""
    try:
        src = Path(oracle["file"]).read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except Exception:
        return ""
    chunks = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in failed_ids:
            seg = ast.get_source_segment(src, node) or ""
            if seg:
                chunks.append(seg)
    if not chunks:
        return ""
    joined = "\n\n".join(chunks)
    if len(joined) > max_chars:
        joined = joined[:max_chars] + "\n# ... truncated ..."
    return "\n\nFAILED ORACLE RELATION SOURCE (must pass):\n" + joined


def hidden_failure_summary(gate: dict | None) -> str:
    """Non-leaking summary of a hidden gate failure for repair prompts."""
    _sync_lt_globals()
    if not isinstance(gate, dict):
        return ""
    tail = gate.get("tail") or []
    failures = sum(1 for line in tail if str(line).strip().startswith("FAILED "))
    state = gate.get("state") or "fail"
    return (f"hidden gate {state} (exit={gate.get('exit')}; "
            f"{failures} failure line(s) reported)")


def visible_gate_failure_text(ws: Path, gates: dict | None) -> str:
    """Visible/repository gate failure details safe to quote in final repair."""
    _sync_lt_globals()
    vg = (gates or {}).get("visible") or {}
    if not isinstance(vg, dict) or vg.get("exit", 0) == 0:
        return ""
    tail = [str(x) for x in (vg.get("tail") or [])]
    parts: list[str] = []
    if tail:
        parts.append("\n\nVISIBLE GATE FAILURE:\n" + "\n".join(tail[-16:]))
    src = failing_test_source(ws, tail, allow_repo_tests=True)
    if src:
        parts.append(src)
    return "".join(parts)


def failing_test_source(ws: Path, tail: list[str] | str, max_lines: int = 80,
                        *, allow_repo_tests: bool = False) -> str:
    """Return the source of the first FAILED test named in the tail.

    Visible tests and (when ``allow_repo_tests`` is set, for gates that run in
    the main workspace) ordinary repository tests may be quoted; hidden tests
    are never quoted (allowlist/prefix check).
    """
    _sync_lt_globals()
    text = tail if isinstance(tail, str) else "\n".join(tail or [])
    for m in re.finditer(r"(tests/[A-Za-z0-9_./-]+\.py)::([A-Za-z0-9_]+)", text):
        rel, name = m.group(1), m.group(2)
        fname = Path(rel).name
        if (fname.startswith("test_ls_hidden_") or fname.startswith("test_agent_")
                or fname in HIDDEN_TESTS):
            continue
        is_visible = fname in VISIBLE_TESTS
        if not is_visible and not allow_repo_tests:
            continue
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=True, must_exist=True)
        if p is None:
            continue
        try:
            src_text = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src_text)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                src = ast.get_source_segment(src_text, node) or ""
                lines = src.splitlines()
                if len(lines) > max_lines:
                    lines = lines[:max_lines] + ["# ... truncated ..."]
                label = ("the failing visible test" if is_visible
                         else "the failing repository test")
                return f"\n\n{rel}::{name} ({label}):\n" + "\n".join(lines) + "\n"
    return ""


def _ws_fingerprint(ws: Path) -> str:
    """Content hash of files a gate can observe (all file types, bounded cache)."""
    _sync_lt_globals()
    h = hashlib.sha256()
    for p in sorted(ws.rglob("*")):
        try:
            rel = p.relative_to(ws)
        except ValueError:
            continue
        parts = rel.parts
        if any(part in _FINGERPRINT_SKIP_DIRS for part in parts):
            continue
        if parts and parts[0] == "cache":
            continue
        if not p.is_file():
            continue
        name = p.name
        if (name.endswith((".pyc", ".pyo", ".log")) or name.startswith(".gate")
                or name in (".coverage",)):
            continue
        try:
            st = p.stat()
            if st.st_size > 5 * 1024 * 1024:
                digest = f"size:{st.st_size}:mtime:{st.st_mtime_ns}"
            else:
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            continue
        h.update(f"{rel.as_posix()}:{st.st_size}:{digest}\n".encode())
    return h.hexdigest()


def _is_generated_test_rel(rel: str) -> bool:
    """True for harness/model-generated tests under ``tests/``."""
    _sync_lt_globals()
    norm = _wg.normalize_rel_path(str(rel or ""))
    parts = norm.split("/")
    if len(parts) < 2 or not parts[0].casefold() == "tests":
        return False
    return parts[-1].casefold().startswith("test_agent_")


def _generated_test_paths(ws: Path) -> list[str]:
    """All existing generated test files (active, discarded or untracked)."""
    _sync_lt_globals()
    ws = Path(ws)
    out: set[str] = set()
    tests_dir = ws / "tests"
    try:
        if tests_dir.is_dir():
            for p in tests_dir.rglob("test_agent_*.py"):
                if p.is_file():
                    rel = _wg.relative_to_workspace(p, ws)
                    if rel and _is_generated_test_rel(rel):
                        out.add(rel)
    except OSError:
        pass
    return sorted(out)


def auto_targets(ws: Path, task: dict) -> list[str]:
    """Test files likely to cover the task's modules, for tasks without phase_tests.

    A module imported by almost everything (e.g. base) is skipped: running the
    whole suite for it defeats the purpose. The final gate still runs everything.
    Generated ``tests/test_agent_*.py`` files are never authoritative targets.
    """
    _sync_lt_globals()
    if not isinstance(task, dict):
        task = {}
    picked: list[str] = []
    raw_visible = task.get("visible_test_paths")
    for f in (raw_visible if isinstance(raw_visible, (list, tuple)) else []):
        if not isinstance(f, str) or _is_generated_test_rel(f):
            continue
        if _wg.resolve_workspace_path(ws, f, allow_tests=True,
                                      must_exist=True) is not None:
            picked.append(f)
    raw_required = task.get("required_files")
    for f in (raw_required if isinstance(raw_required, (list, tuple)) else []):
        if not isinstance(f, str) or not f.strip():
            continue
        m = Path(f).stem
        hits = []
        direct = []
        for t in sorted((ws / "tests").glob("test_*.py")):
            rel = "tests/" + t.name
            if _is_generated_test_rel(rel):
                continue
            if rel in picked:
                continue
            if m in set(t.stem.split("_")):
                direct.append(rel)
            try:
                src = t.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if re.search(rf"\b{re.escape(m)}\b", src):
                hits.append(rel)
        if 0 < len(hits) <= 8:
            picked.extend(h for h in hits if h not in picked)
        elif 0 < len(direct) <= 8:
            # Common module names (e.g. adapter, core) match many test bodies;
            # still include the test files named after the module so their
            # module-level imports run during the phase gate.
            picked.extend(h for h in direct if h not in picked)
    picked = [p for p in picked if not _is_generated_test_rel(p)]
    return picked or ["tests/"]


def _phase_gate_targets(ws: Path, task: dict,
                        active_phase=None) -> list[str]:
    """Targets for a phase gate: explicit per-phase/phase_tests, else auto.

    ``phase_tests_by_phase`` (keyed by declared phase id) lets task metadata
    supply phase-specific visible acceptance tests; fall back to global
    ``phase_tests`` then auto targets.
    """
    _sync_lt_globals()
    if not isinstance(task, dict):
        task = {}
    mapping = task.get("phase_tests_by_phase")
    if isinstance(mapping, dict) and active_phase is not None:
        pt = None
        found = False
        for key, val in mapping.items():
            if str(key) == str(active_phase):
                pt = val
                found = True
                break
        if not found:
            pt = task.get("phase_tests")
    else:
        pt = task.get("phase_tests")
    candidates: list[str] = []
    if isinstance(pt, str):
        s = pt.strip()
        if s:
            candidates = [s]
    elif isinstance(pt, (list, tuple)):
        candidates = [x.strip() for x in pt
                      if isinstance(x, str) and x.strip()]
    candidates = [c for c in candidates if not _is_generated_test_rel(c)]
    if candidates:
        return candidates
    return auto_targets(ws, task)


def _focus_node_valid(ws: Path, node: str) -> bool:
    """Validate a pytest node id: safe workspace path + AST-defined names."""
    _sync_lt_globals()
    node = str(node).strip()
    if not node:
        return False
    rel = node.split("::", 1)[0].strip()
    if not rel:
        return False
    p = _wg.resolve_workspace_path(ws, rel, allow_tests=True,
                                   allow_hidden=True, must_exist=True)
    if p is None or not p.is_file():
        return False
    norm_rel = _wg.relative_to_workspace(p, ws) or rel
    if _is_generated_test_rel(norm_rel):
        return False
    if "::" not in node:
        return True
    raw_parts = node.split("::")[1:]
    names: list[str] = []
    for raw in raw_parts:
        name = raw.split("[", 1)[0].strip()
        if not name:
            return False
        names.append(name)
    try:
        src = p.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError, ValueError):
        return False
    body: list[ast.stmt] = list(tree.body)
    for idx, name in enumerate(names):
        matches = [n for n in body
                   if isinstance(n, (ast.ClassDef, ast.FunctionDef,
                                     ast.AsyncFunctionDef))
                   and n.name == name]
        if not matches:
            return False
        found = matches[-1]
        if idx < len(names) - 1:
            if not isinstance(found, ast.ClassDef):
                return False
            body = list(found.body)
    return True


def run_phase_gate(ws: Path, targets: list[str] | None = None,
                   focus: list[str] | None = None) -> dict:
    """Per-phase gate: the task's visible tests plus the existing tests that the
    task's files can plausibly break, so a regression is caught in the phase that
    caused it rather than only at the end.

    ``focus`` narrows the run to explicit pytest node ids when those node ids
    exist in the workspace; otherwise the regular ``targets`` selection is used.
    """
    _sync_lt_globals()
    targets_list = [str(t).strip() for t in (targets or [])
                    if isinstance(t, str) and str(t).strip()
                    and not _is_generated_test_rel(str(t))]
    if isinstance(focus, str):
        focus = [focus]
    focus_list = [str(f).strip() for f in (focus or []) if str(f).strip()]
    focus_ids = [f for f in focus_list if _focus_node_valid(ws, f)]
    full_mode = _phase_gate_full_results()
    full_suffix = "|full" if full_mode else ""
    if focus_ids:
        selected = focus_ids
        key = (str(ws), ",".join(targets_list) + "|focus:"
               + ",".join(focus_ids) + full_suffix)
    else:
        selected = []
        for p in (targets_list or ["tests/"]):
            if _is_generated_test_rel(p):
                continue
            if _wg.resolve_workspace_path(ws, p, allow_tests=True,
                                          allow_hidden=True) is None:
                continue
            if (ws / p).exists():
                selected.append(p)
        if not selected:
            selected = ["tests/"]
        key = (str(ws), ",".join(targets_list) + full_suffix)
    fp = _GATE_CACHE_VERSION + ":" + _ws_fingerprint(ws)
    with _GATE_CACHE_LOCK:
        hit = _GATE_CACHE.get(key)
    if hit and hit[0] == fp:
        return {**hit[1], "cached": True}
    timeout = _env_timeout("HARNESS_GATE_TIMEOUT_S", 600)
    args = [str(PY), "-m", "pytest", "-q"]
    args += ["-rf"] if full_mode else ["-x"]
    args += ["--no-header"] + selected
    ignores = _generated_test_paths(ws)
    directories = [p for p in selected
                   if (ws / p).is_dir() or p.replace("\\", "/").rstrip("/")
                   in ("tests", "tests/")]
    if ignores and (directories or any(_is_generated_test_rel(p)
                                       for p in selected)):
        args += [f"--ignore={g}" for g in ignores]
    try:
        rc, lines, dt = _run_to_file(args, ws, timeout, ws / ".gate-phase.log")
        run_error = False
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
        rc, lines, dt = 1, [f"phase gate execution error: {type(exc).__name__}: {exc}"], 0.0
        run_error = True
    # keep the assertion and the traceback location so the executor can act on them
    keep = [l for l in lines
            if l.startswith(("E ", ">", "FAILED", "assert"))
            or re.match(r"^[A-Za-z0-9_./\\-]+\.py:\d+:", l)
            or re.match(r"^_{3,}.*_{3,}$", l)]
    timed_out = rc == -9
    if timed_out:
        tail = _format_timeout_tail(timeout, lines, keep=keep, limit=24)
    else:
        tail = (keep[-24:] if keep else lines[-6:])
    out = {"exit": rc, "s": round(dt, 2), "tail": tail,
           "last": lines[-1] if lines else "", "timed_out": timed_out}
    if full_mode:
        out["failed_tests"] = _parse_failed_node_ids(lines)
    if rc != 0 and not run_error:
        out["failed_test_src"] = failing_test_source(ws, lines, allow_repo_tests=True)
    if run_error:
        out["state"] = "error"
    with _GATE_CACHE_LOCK:
        _GATE_CACHE[key] = (fp, out)
        _GATE_CACHE.move_to_end(key)
        while len(_GATE_CACHE) > _GATE_CACHE_MAX:
            _GATE_CACHE.popitem(last=False)
    return out


def _gate_with_state(res: dict, *, required: int = 0, copied: int = 0) -> dict:
    _sync_lt_globals()
    out = dict(res or {})
    if out.get("state") not in ("missing", "error"):
        if out.get("timed_out"):
            out["state"] = "error"
        else:
            out["state"] = "pass" if out.get("exit") == 0 else "fail"
    out["required_files"] = int(out.get("required_files", required))
    out["copied_files"] = int(out.get("copied_files", copied))
    return out


def run_phase_hidden_gate(ws: Path, task: dict | None,
                          phase_id) -> dict | None:
    """Run held-out tests declared for one fixed phase in an isolated copy."""
    _sync_lt_globals()
    if not isinstance(task, dict) or phase_id is None:
        return None
    mapping = task.get("phase_hidden_tests")
    if not isinstance(mapping, dict):
        return None
    rels = mapping.get(str(phase_id))
    if rels is None:
        rels = mapping.get(phase_id)
    if not rels:
        return None
    if isinstance(rels, str):
        rels = [rels]
    tid = str(task.get("id") or "")
    task_dir = TASKS / tid if tid else None
    if task_dir is None or not task_dir.is_dir():
        return None
    chosen = []
    for rel in rels:
        if not isinstance(rel, str) or not rel.strip():
            continue
        p = task_dir / rel.strip()
        try:
            if p.resolve().relative_to(task_dir.resolve()) is None:
                continue
        except ValueError:
            continue
        if p.is_file() and p.suffix == ".py":
            chosen.append(p)
    if not chosen:
        return {"exit": 1, "s": 0.0, "state": "error", "timed_out": False,
                "tail": ["phase hidden tests missing or unreadable"]}
    root = None
    try:
        root = Path(tempfile.mkdtemp(prefix=ws.name + f"-ph{phase_id}-hidden-",
                                     dir=str(ws.parent)))
        snap = root / "ws"
        shutil.copytree(ws, snap,
                        ignore=shutil.ignore_patterns("__pycache__",
                                                      ".pytest_cache"))
        tdir = snap / "tests"
        tdir.mkdir(parents=True, exist_ok=True)
        targets = []
        for i, src in enumerate(chosen):
            name = f"test_ls_hidden_phase{phase_id}_{i}_{src.name}"
            shutil.copy2(src, tdir / name)
            targets.append(f"tests/{name}")
        res = run_phase_gate(snap, targets)
    except Exception as exc:
        return {"exit": 1, "s": 0.0, "state": "error", "timed_out": False,
                "tail": [f"phase hidden gate error: {type(exc).__name__}: {exc}"]}
    finally:
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)
    if not isinstance(res, dict):
        return {"exit": 1, "s": 0.0, "state": "error", "timed_out": False,
                "tail": ["phase hidden gate returned non-object"]}
    if res.get("exit", 0) != 0:
        fails = sum(1 for l in (res.get("tail") or [])
                    if str(l).strip().startswith("FAILED "))
        return {"exit": 1, "s": res.get("s", 0.0), "state": "fail",
                "timed_out": bool(res.get("timed_out")),
                "tail": [f"phase {phase_id} held-out gate failed "
                         f"(exit={res.get('exit')}; {fails} failure line(s))"],
                "last": "phase held-out gate failed"}
    return {"exit": 0, "s": res.get("s", 0.0), "state": "pass",
            "timed_out": False, "tail": [], "last": ""}


def set_active_phase(phase_id) -> None:
    """Record the active phase for the current thread (parallel phases)."""
    _sync_lt_globals()
    _ACTIVE_PHASE.phase_id = phase_id


def get_active_phase() -> object:
    _sync_lt_globals()
    return getattr(_ACTIVE_PHASE, "phase_id", None)


def run_task_phase_gate(ws: Path, task: dict | None) -> dict:
    """Visible/repo phase gate plus any held-out tests for the active phase."""
    _sync_lt_globals()
    task = task if isinstance(task, dict) else {}
    active_phase = get_active_phase()
    if active_phase is None:
        active_phase = task.get("_active_phase")
    with phase_gate_full_results():
        res = run_phase_gate(ws, _phase_gate_targets(ws, task, active_phase))
        hidden = run_phase_hidden_gate(ws, task, active_phase)
    if isinstance(hidden, dict) and hidden.get("exit", 0) != 0:
        merged = dict(res)
        merged["exit"] = 1
        merged["state"] = hidden.get("state", "fail")
        merged["timed_out"] = bool(res.get("timed_out")
                                   or hidden.get("timed_out"))
        merged["s"] = round(float(res.get("s") or 0.0)
                            + float(hidden.get("s") or 0.0), 2)
        merged["tail"] = (list(res.get("tail") or [])
                          + list(hidden.get("tail") or []))[-24:]
        merged["last"] = "phase held-out gate failed"
        return merged
    return res


def run_gates(ws: Path, task: dict, tag: str, integrity=None) -> dict:
    _sync_lt_globals()
    out: dict = {"tag": tag, "hidden_files": 0, "complete": True, "errors": []}
    try:
        g_verify = _gtests.verify(ws)
    except Exception as exc:
        g_verify = {"ok": False, "tests": 0,
                    "issues": [{"why": f"manifest verify failed: {exc}"}]}
    gen_active = _gtests.active_paths(ws, existing_only=True)
    if integrity is not None:
        try:
            chk = integrity.verify_and_restore(ws)
        except Exception as exc:
            msg = f"integrity check failed: {type(exc).__name__}: {exc}"
            out["integrity_error"] = msg
            out["complete"] = False
            out["errors"].append(msg)
            chk = {"tampered": []}
        if chk.get("tampered"):
            out["integrity_tampered"] = chk["tampered"]

    tid = str(task.get("id") or "")
    task_dir = TASKS / tid if tid else None

    # --- visible gate completeness -------------------------------------
    visible_declared = bool(task.get("visible"))
    vis_src = (task_dir / "visible") if task_dir is not None else None
    vis_required = (len(list(vis_src.rglob("*.py")))
                    if visible_declared and vis_src is not None and vis_src.exists() else 0)
    vis_copied = 0
    if visible_declared:
        for rel in task.get("visible_test_paths") or []:
            if _wg.resolve_workspace_path(ws, rel, allow_tests=True, must_exist=True) is not None:
                vis_copied += 1
    visible_ready = True
    if visible_declared and (vis_required == 0 or vis_copied == 0 or vis_copied < vis_required):
        state = "error" if vis_required == 0 else "missing"
        msg = f"visible tests {state}: copied {vis_copied}/{vis_required}"
        out["visible"] = {"state": state, "exit": 1, "s": 0.0,
                          "tail": [msg], "timed_out": False,
                          "required_files": vis_required, "copied_files": vis_copied}
        out["complete"] = False
        out["errors"].append(msg)
        visible_ready = False

    # --- hidden gate completeness + isolated snapshot ------------------
    hidden_declared = bool(task.get("hidden"))
    hidden_required = 0
    hidden_ws = None
    hidden_snapshot_root = None
    hid = 0
    hidden_ready = False
    if hidden_declared:
        hid_src = (task_dir / "hidden") if task_dir is not None else None
        hidden_required = (len(list(hid_src.rglob("*.py")))
                           if hid_src is not None and hid_src.exists() else 0)
        if hidden_required == 0:
            msg = "hidden tests error: 0 files declared"
            out["hidden"] = {"state": "error", "exit": 1, "s": 0.0,
                             "tail": [msg], "timed_out": False,
                             "required_files": 0, "copied_files": 0}
            out["complete"] = False
            out["errors"].append(msg)
        else:
            try:
                hidden_snapshot_root = Path(tempfile.mkdtemp(
                    prefix=ws.name + "-hidden-", dir=str(ws.parent)))
                hidden_ws = hidden_snapshot_root / "ws"
                shutil.copytree(
                    ws, hidden_ws,
                    ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
                hid = copy_tests(hid_src, hidden_ws)
            except Exception as exc:
                if hidden_snapshot_root is not None:
                    shutil.rmtree(hidden_snapshot_root, ignore_errors=True)
                hidden_snapshot_root = None
                hidden_ws = None
                hid = 0
                msg = f"hidden snapshot failed: {exc}"
                out["hidden"] = {"state": "error", "exit": 1, "s": 0.0,
                                 "tail": [msg], "timed_out": False,
                                 "required_files": hidden_required, "copied_files": 0}
                out["complete"] = False
                out["errors"].append(msg)
            else:
                out["hidden_files"] = hid
                if hid < hidden_required:
                    msg = f"hidden tests missing: copied {hid}/{hidden_required}"
                    out["hidden"] = {"state": "missing", "exit": 1, "s": 0.0,
                                     "tail": [msg], "timed_out": False,
                                     "required_files": hidden_required, "copied_files": hid}
                    out["complete"] = False
                    out["errors"].append(msg)
                    shutil.rmtree(hidden_snapshot_root, ignore_errors=True)
                    hidden_snapshot_root = None
                    hidden_ws = None
                else:
                    if integrity is not None:
                        try:
                            hchk = integrity.verify_hidden(hidden_ws)
                        except Exception as exc:
                            msg = f"hidden verification failed: {type(exc).__name__}: {exc}"
                            shutil.rmtree(hidden_snapshot_root, ignore_errors=True)
                            hidden_snapshot_root = None
                            hidden_ws = None
                            out["hidden"] = {
                                "state": "error", "exit": 1, "s": 0.0,
                                "tail": [msg], "timed_out": False,
                                "required_files": hidden_required,
                                "copied_files": hid}
                            out["complete"] = False
                            out["errors"].append(msg)
                        else:
                            hidden_ready = True
                            if hchk.get("tampered"):
                                out["integrity_tampered"] = (
                                    (out.get("integrity_tampered") or [])
                                    + hchk["tampered"])
                    else:
                        hidden_ready = True

    def _run_gate_pytest(path):
        try:
            p_ignores = _generated_test_paths(Path(path))
            if p_ignores:
                res = run_pytest(path, "tests/", ignore=p_ignores)
            else:
                res = run_pytest(path, "tests/")
            if not isinstance(res, dict):
                raise TypeError("gate runner returned a non-object result")
            return res
        except Exception as exc:
            return {"exit": 1, "s": 0.0,
                    "tail": [f"gate execution error: {type(exc).__name__}: {exc}"],
                    "timed_out": False, "state": "error"}

    def _run_hidden(path):
        _GATE_LOCAL.no_xdist = True
        try:
            return _run_gate_pytest(path)
        finally:
            _GATE_LOCAL.no_xdist = False

    try:
        if visible_ready and hidden_ready and hidden_ws is not None:
            with ThreadPoolExecutor(max_workers=2) as ex:
                fv = ex.submit(_run_gate_pytest, ws)
                fh = ex.submit(_run_hidden, hidden_ws)
                try:
                    v_res = fv.result()
                except Exception as exc:
                    v_res = {"exit": 1, "s": 0.0,
                             "tail": [f"visible gate error: {exc}"],
                             "timed_out": False, "state": "error"}
                try:
                    h_res = fh.result()
                except Exception as exc:
                    h_res = {"exit": 1, "s": 0.0,
                             "tail": [f"hidden gate error: {exc}"],
                             "timed_out": False, "state": "error"}
                out["visible"] = _gate_with_state(v_res, required=vis_required,
                                                   copied=vis_copied)
                out["hidden"] = _gate_with_state(h_res, required=hidden_required,
                                                  copied=hid)
        else:
            if visible_ready:
                out["visible"] = _gate_with_state(
                    _run_gate_pytest(ws),
                    required=vis_required, copied=vis_copied)
            if hidden_ready and hidden_ws is not None:
                out["hidden"] = _gate_with_state(
                    _run_hidden(hidden_ws), required=hidden_required, copied=hid)
    finally:
        if hidden_snapshot_root is not None:
            shutil.rmtree(hidden_snapshot_root, ignore_errors=True)

    # Advisory self-tests from the per-run manifest: run them separately so
    # stale model-authored tests are visible ("double check everything") but
    # never decide the authoritative visible/hidden gate result.
    if gen_active or g_verify.get("tests") or g_verify.get("issues"):
        st = None
        if gen_active:
            try:
                st = run_pytest(ws, gen_active, timeout=_env_timeout(
                    "HARNESS_SELF_TEST_TIMEOUT_S", 180))
                if not isinstance(st, dict):
                    raise TypeError("self-test runner returned a non-object result")
            except Exception as exc:
                st = {"exit": 1, "s": 0.0,
                      "tail": [f"self-test execution error: {exc}"],
                      "timed_out": False}
            _gtests.record_run(ws, st.get("exit", 1), tail=st.get("tail"),
                               elapsed_s=st.get("s"))
        out["self_tests"] = {
            "advisory": True,
            "files": gen_active,
            "exit": None if st is None else st.get("exit"),
            "state": ("none" if st is None else
                      ("pass" if st.get("exit") == 0 else "fail")),
            "s": None if st is None else st.get("s"),
            "tail": [] if st is None else st.get("tail"),
            "manifest_ok": g_verify.get("ok", True),
            "manifest_issues": g_verify.get("issues") or [],
            "note": ("model-authored tests are advisory and excluded from "
                     "authoritative visible/hidden gates"),
        }

    for name in ("visible", "hidden"):
        g = out.get(name)
        if isinstance(g, dict) and (g.get("state") in ("error", "missing")
                                    or g.get("timed_out")):
            out["complete"] = False
            if not out["errors"]:
                out["errors"].append(f"{name} gate {g.get('state')}")
    return out

# --- late-bound compatibility proxies (honour lt.* monkeypatches) ---
_check_plan_impl = check_plan
check_plan = CallProxy('check_plan', _check_plan_impl, legacy_name=LEGACY_MODULE)
_oracle_failed_relation_sources_impl = oracle_failed_relation_sources
oracle_failed_relation_sources = CallProxy('oracle_failed_relation_sources', _oracle_failed_relation_sources_impl, legacy_name=LEGACY_MODULE)
_hidden_failure_summary_impl = hidden_failure_summary
hidden_failure_summary = CallProxy('hidden_failure_summary', _hidden_failure_summary_impl, legacy_name=LEGACY_MODULE)
_visible_gate_failure_text_impl = visible_gate_failure_text
visible_gate_failure_text = CallProxy('visible_gate_failure_text', _visible_gate_failure_text_impl, legacy_name=LEGACY_MODULE)
_failing_test_source_impl = failing_test_source
failing_test_source = CallProxy('failing_test_source', _failing_test_source_impl, legacy_name=LEGACY_MODULE)
__ws_fingerprint_impl = _ws_fingerprint
_ws_fingerprint = CallProxy('_ws_fingerprint', __ws_fingerprint_impl, legacy_name=LEGACY_MODULE)
__is_generated_test_rel_impl = _is_generated_test_rel
_is_generated_test_rel = CallProxy('_is_generated_test_rel', __is_generated_test_rel_impl, legacy_name=LEGACY_MODULE)
__generated_test_paths_impl = _generated_test_paths
_generated_test_paths = CallProxy('_generated_test_paths', __generated_test_paths_impl, legacy_name=LEGACY_MODULE)
_auto_targets_impl = auto_targets
auto_targets = CallProxy('auto_targets', _auto_targets_impl, legacy_name=LEGACY_MODULE)
__phase_gate_targets_impl = _phase_gate_targets
_phase_gate_targets = CallProxy('_phase_gate_targets', __phase_gate_targets_impl, legacy_name=LEGACY_MODULE)
__focus_node_valid_impl = _focus_node_valid
_focus_node_valid = CallProxy('_focus_node_valid', __focus_node_valid_impl, legacy_name=LEGACY_MODULE)
_run_phase_gate_impl = run_phase_gate
run_phase_gate = CallProxy('run_phase_gate', _run_phase_gate_impl, legacy_name=LEGACY_MODULE)
__gate_with_state_impl = _gate_with_state
_gate_with_state = CallProxy('_gate_with_state', __gate_with_state_impl, legacy_name=LEGACY_MODULE)
_run_phase_hidden_gate_impl = run_phase_hidden_gate
run_phase_hidden_gate = CallProxy('run_phase_hidden_gate', _run_phase_hidden_gate_impl, legacy_name=LEGACY_MODULE)
_set_active_phase_impl = set_active_phase
set_active_phase = CallProxy('set_active_phase', _set_active_phase_impl, legacy_name=LEGACY_MODULE)
_get_active_phase_impl = get_active_phase
get_active_phase = CallProxy('get_active_phase', _get_active_phase_impl, legacy_name=LEGACY_MODULE)
_run_task_phase_gate_impl = run_task_phase_gate
run_task_phase_gate = CallProxy('run_task_phase_gate', _run_task_phase_gate_impl, legacy_name=LEGACY_MODULE)
_run_gates_impl = run_gates
run_gates = CallProxy('run_gates', _run_gates_impl, legacy_name=LEGACY_MODULE)
