"""Prompting context builders, skeleton context and agent test generation."""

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
from harness import compat as _compat
from harness.compat import CallProxy, ExternalProxy, legacy_value as _legacy_value, legacy_callable as _legacy_callable
from harness.config import HarnessConfig, default_harness_root

EXEC_PORT = HarnessConfig.from_env().server.exec_port
from .parsing import _edits_from_reply, _safe_reply
from .files import (pack, api_index, module_manifest, pack_list,
                    declared_targets_manifest)
from .protocol import chat_with_reads
from .prompts import PY_GATE, EXECUTOR_SYS
from harness.runtime.concurrency import RequestCancelled
apply_edits = ExternalProxy("apply_edits")
_journal_delete = ExternalProxy("_journal_delete")


def _api_args(fn) -> str:
    try:
        args = [a.arg for a in (list(getattr(fn.args, "posonlyargs", []))
                                + list(fn.args.args))
                if a.arg not in ("self", "cls")]
        return ", ".join(args)
    except Exception:
        return ""


def existing_api_hints(ws: Path, ph: dict | None, task: dict | None = None,
                       max_files: int = 6, max_chars: int = 1800) -> str:
    """Compact list of existing classes/methods/helpers to steer repairs to reuse."""
    files: list[str] = []
    for raw in (list((ph or {}).get("files") or [])
                + list((task or {}).get("required_files") or [])):
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if rel and rel not in files:
            files.append(rel)
    dirs = set()
    for rel in list(files):
        p = ws / rel
        if p.parent.exists():
            dirs.add(p.parent)
    for d in sorted(dirs):
        try:
            siblings = sorted(d.glob("*.py"))
        except OSError:
            siblings = []
        for p in siblings:
            if p.name == "__init__.py":
                continue
            rel = p.relative_to(ws).as_posix()
            if rel not in files:
                files.append(rel)
    lines: list[str] = []
    total = 0
    for rel in files[:max_files]:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None:
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        segs: list[str] = []
        for node in tree.body:
            if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and not node.name.startswith("__")):
                segs.append(f"{node.name}({_api_args(node)})")
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                meths = [f"{m.name}({_api_args(m)})"
                         for m in node.body
                         if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and not m.name.startswith("__")]
                segs.append(f"class {node.name}: "
                            + (", ".join(meths[:12]) if meths else "no methods"))
            if len(segs) >= 12:
                break
        if not segs:
            continue
        line = f"- {rel}: " + "; ".join(segs)
        if len(line) > 400:
            line = line[:397] + "..."
        if total + len(line) + 1 > max_chars:
            break
        lines.append(line)
        total += len(line) + 1
    if not lines:
        return ""
    return ("EXISTING API (prefer these existing service/repository methods and "
            "helpers over duplicated logic or bypassing established abstractions; "
            "reuse existing imports):\n"
            + "\n".join(lines))


def write_agent_tests(ws: Path, base_snap: Path | None, base: str, ph: dict, dirs_txt: str,
                      n_test: int = 1200, design_tests: list[dict] | None = None,
                      port: int = _legacy_value("EXEC_PORT", EXEC_PORT), slot: int | None = None) -> dict:
    """Ask the executor for pytest tests covering the phase, then prove they are not vacuous.

    The tests must pass on the current workspace and fail on the pre-run snapshot;
    a file that passes on both is deleted and reported as vacuous.
    """
    rel = f"tests/test_agent_phase{ph.get('id')}.py"
    design_txt = ""
    if design_tests:
        lines = ["", "Implement EXACTLY these designed tests, one function per entry, "
                 "named test_<id lower> (for example test_w1):"]
        for d in design_tests:
            lines.append(f"- {d.get('id')} [{d.get('kind')}] requirement {d.get('requirement')} "
                         f"target {d.get('target')}: {d.get('assertion')}")
        design_txt = "\n".join(lines) + "\n"
    msg = (base + "\nDIRECTIVES:\n" + dirs_txt + "\n" + design_txt + "\n"
           f"Write regression tests for what PHASE {ph.get('id')} changed. Reply with ONE JSON edits object "
           f"creating {rel} (use 'find': '' and the whole file in 'replace'). 1-3 plain pytest tests, "
           "no fixtures except tmp_path, that FAIL on the original code and PASS on the current code. "
           "Every test must assert a concrete observed value from a real call (never `assert True` or a "
           "placeholder constant: such tests are rejected as tautological). If designed tests are listed, "
           "implement their assertion text directly. JSON:")
    try:
        reply = chat_with_reads(ws, port, _legacy_value("EXECUTOR_SYS", EXECUTOR_SYS), msg, n_test,
                                stage=f"Phase {ph.get('id')} agent tests", phase=ph.get("id"),
                                slot=slot)
    except RequestCancelled:
        raise
    except Exception as exc:
        reply = {"content": "", "reasoning": "", "timings": {},
                 "error": str(exc)[:200]}
    reply = _safe_reply(reply)
    raw = reply.get("content") or ""
    res = {"file": rel, "written": False, "passed_now": None, "failed_on_baseline": None,
           "vacuous": False, "note": ""}
    if reply.get("error"):
        res["note"] = f"model error: {reply['error']}"[:200]
    edits = [e for e in _edits_from_reply(raw)
             if isinstance(e, dict)
             and str(e.get("path", "")).replace("\\", "/").lstrip("/") == rel]
    if not edits:
        res["note"] = res.get("note") or "no test edit produced"
        _agent_log.log_action("executor", f"Phase {ph.get('id')} agent test result",
                              text=res["note"], phase=ph.get("id"), data=res)
        return res
    applied, rejected = apply_edits(ws, edits)
    res["written"] = bool(applied)
    if rejected and not applied:
        res["note"] = str(rejected[0].get("why"))[:120]
        return res
    if res["written"] and (ws / rel).exists():
        _gtests.record(ws, rel, phase=ph.get("id"), result=res)
    res["passed_now"] = _pytest_file(ws, rel) == 0
    if not res["passed_now"]:
        # a test file that does not pass must not stay and poison the final gate
        try:
            (ws / rel).unlink()
            _journal_delete(ws, rel, reason="discard_agent_test")
        except OSError:
            pass
        _gtests.mark_discarded(ws, rel, note="tests do not pass on current workspace")
        res["discarded"] = True
        res["note"] = "tests do not pass on the current workspace; file removed"
        return res
    # a test whose expectation is computed by the unit under test proves nothing;
    # reject it before it can be counted as coverage.
    try:
        import oracle as _oracle
        issues = _oracle.tautology_check((ws / rel).read_text(encoding="utf-8"))
        errors = [i for i in issues if i["level"] == "error"]
        if errors:
            (ws / rel).unlink()
            _journal_delete(ws, rel, reason="discard_tautological_test")
            _gtests.mark_discarded(ws, rel, note="tautological test")
            res["discarded"] = True
            res["tautology"] = errors
            res["note"] = "tautological test: " + errors[0]["why"]
            return res
    except Exception:
        pass
    if base_snap is not None and (base_snap / "tests").exists():
        dst = base_snap / "tests" / Path(rel).name
        try:
            shutil.copy2(ws / rel, dst)
            res["failed_on_baseline"] = _pytest_file(base_snap, f"tests/{Path(rel).name}") != 0
        except OSError as exc:
            res["note"] = f"baseline copy failed: {exc}"
    if res["passed_now"] and res["failed_on_baseline"] is False:
        res["vacuous"] = True
        try:
            (ws / rel).unlink()
            _journal_delete(ws, rel, reason="discard_vacuous_test")
        except OSError:
            pass
        _gtests.mark_discarded(ws, rel, note="vacuous test (passed on baseline too)")
    if (ws / rel).exists():
        _gtests.record(ws, rel, phase=ph.get("id"), result=res)
    if design_tests:
        try:
            tree = ast.parse((ws / rel).read_text(encoding="utf-8", errors="replace"))
            fns = {n.name.lower() for n in tree.body
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        except (OSError, SyntaxError):
            fns = set()
        res["designed"] = [
            {"id": d.get("id"),
             "present": any(str(d.get("id") or "").lower() in fn for fn in fns)}
            for d in design_tests]
    return res


def _pytest_file_detail(ws: Path, rel: str, timeout: int = 120) -> dict:
    """Run one test file and return exit code plus a compact failure tail."""
    try:
        r = subprocess.run([str(_legacy_value("PY_GATE", PY_GATE)), "-m", "pytest", "-q", "-x", "--no-header", rel],
                           cwd=str(ws), capture_output=True, text=True, timeout=timeout)
        lines = [ln for ln in ((r.stdout or "") + "\n" + (r.stderr or "")).splitlines()
                 if ln.strip()]
        keep = [ln for ln in lines if ln.strip().startswith(("FAILED", "E ", ">"))
                or "assert" in ln.lower() or ".py:" in ln]
        tail = (keep[-12:] if keep else lines[-6:])
        return {"exit": int(r.returncode), "tail": tail,
                "last": lines[-1] if lines else ""}
    except Exception as exc:
        return {"exit": 99, "tail": [f"pytest error: {exc}"], "last": str(exc)}


def _pytest_file(ws: Path, rel: str, timeout: int = 120) -> int:
    return _pytest_file_detail(ws, rel, timeout=timeout).get("exit", 99)


_DEFAULT_PYTEST_FILE = _pytest_file


def reuse_or_generate_agent_tests(ws: Path, base_snap: Path | None, base: str,
                                  ph: dict, dirs_txt: str,
                                  design_tests: list[dict] | None = None,
                                  port: int = _legacy_value("EXEC_PORT", EXEC_PORT), slot: int | None = None,
                                  cache: dict | None = None,
                                  generate: bool = True) -> dict:
    """Cache/reuse the phase's agent test file across repair attempts.

    If ``tests/test_agent_phase<id>.py`` already exists it is rerun with pytest
    instead of asking the model to regenerate it.  If cached tests fail after a
    repair, the result is returned with ``passed_now=False`` and a pytest tail
    (the caller puts that failure in the repair hint) rather than deleting the
    file silently.
    """
    rel = f"tests/test_agent_phase{ph.get('id')}.py"
    cache = cache if cache is not None else {}
    p = ws / rel
    if p.exists():
        rc = _pytest_file(ws, rel)
        tail: list[str] = []
        if rc != 0:
            if _compat.is_original("_pytest_file"):
                tail = _pytest_file_detail(ws, rel).get("tail") or []
            else:
                tail = [f"{rel}: cached agent tests exited {rc}"]
        res = dict(cache.get("result") or {})
        res.update({
            "file": rel, "written": False, "reused": True, "generated": False,
            "passed_now": rc == 0,
            "pytest_tail": tail,
            "failed_on_baseline": res.get("failed_on_baseline"),
            "vacuous": bool(res.get("vacuous", False)),
            "note": ("reused existing agent tests and they pass"
                     if rc == 0
                     else "reused existing agent tests but they FAIL"),
        })
        cache["result"] = res
        cache["attempted"] = True
        if (ws / rel).exists():
            _gtests.record(ws, rel, phase=ph.get("id"), result=res)
        _agent_log.log_action(
            "validator", f"Phase {ph.get('id')} agent test reuse",
            text=(f"reused {rel}: passed_now={res['passed_now']} "
                  f"(no regeneration turn)"),
            phase=ph.get("id"),
            data={"reused": True, "file": rel, "passed_now": res["passed_now"],
                  "tail": res["pytest_tail"]})
        return res
    if not generate:
        res = {"file": rel, "written": False, "passed_now": None,
               "failed_on_baseline": None, "vacuous": False,
               "reused": False, "generated": False,
               "note": "skipped: phase gate failed; repairing first"}
        cache["skipped_result"] = res
        return res
    if cache.get("attempted") and cache.get("result") is not None and not cache.get("generated_file"):
        # generation was already attempted in this phase and discarded; do not
        # silently regenerate on every repair attempt.
        res = dict(cache["result"])
        res["reused"] = False
        res["note"] = res.get("note") or "agent tests previously discarded"
        return res
    res = write_agent_tests(ws, base_snap, base, ph, dirs_txt,
                            design_tests=design_tests, port=port, slot=slot)
    res["reused"] = False
    res["generated"] = True
    cache["attempted"] = True
    cache["result"] = res
    cache["generated_file"] = bool((ws / rel).exists())
    if (ws / rel).exists():
        _gtests.record(ws, rel, phase=ph.get("id"), result=res)
    _agent_log.log_action(
        "validator", f"Phase {ph.get('id')} agent test generated",
        text=(f"generated {rel}: written={res.get('written')} "
              f"passed_now={res.get('passed_now')} note={res.get('note')}"),
        phase=ph.get("id"), data={"reused": False, "generated": True, **res})
    return res


def skeleton_mode() -> str:
    """Return 'off', 'force' or 'auto' for HARNESS_SKELETON.

    ``auto`` builds both context variants and keeps the shorter one, so the
    skeleton never inflates narrow tasks whose legacy pack is already small.
    ``force``/``1`` always uses skeleton mode for tests/probes.
    """
    raw = os.environ.get("HARNESS_SKELETON", "0").strip().lower()
    if raw in ("auto", "2"):
        return "auto"
    if raw in ("1", "true", "yes", "force"):
        return "force"
    return "off"


def skeleton_enabled() -> bool:
    """HARNESS_SKELETON=1|auto enables the skeleton + retrieval path."""
    return skeleton_mode() != "off"


def repo_index_safe(ws: Path, out_dir: Path | None = None) -> dict:
    """Run repo_index.generate_index without letting an index failure abort a run."""
    try:
        return _repo_index.generate_index(ws, out_dir=out_dir)
    except Exception as exc:
        return {
            "fingerprint": "",
            "workspace": {"fingerprint": "", "files": [], "file_count": 0},
            "stats": {},
            "modules": [],
            "tests": [],
            "skeleton_md": "",
            "symbol_index": {"schema_version": 1, "modules": [], "tests": []},
            "out_dir": str(out_dir) if out_dir is not None else None,
            "files_written": [],
            "error": str(exc)[:300],
        }


def skeleton_selected_files(ws: Path, task: dict, phase: dict | None = None,
                            phases: list[dict] | None = None) -> list[str]:
    """Existing files whose full source goes into the cached prefix in skeleton mode.

    Selected = current phase file(s) (or every file in the current parallel
    batch) + extra_context + visible tests.  Other task required_files stay
    skeleton-only and are fetched on demand via find_symbol / read /
    read_range / grep (saving duplicate full source on narrow tasks); auto
    mode falls back to the legacy pack if the combined context is still larger.
    """
    out: list[str] = []
    seen: set[str] = set()

    def add(rel) -> None:
        r = str(rel or "").replace("\\", "/").lstrip("/")
        if not r or r in seen:
            return
        if not (ws / r).is_file():
            return
        seen.add(r)
        out.append(r)

    phase_list: list[dict] = []
    if phases:
        phase_list = sorted(phases, key=lambda p: int(p.get("id", 0) or 0))
    elif phase is not None:
        phase_list = [phase]
    for p in phase_list:
        for f in p.get("files") or []:
            add(f)
    # Non-phase task required_files stay skeleton-only in skeleton mode and
    # are fetched through the retrieval loop when needed.
    for f in task.get("extra_context") or []:
        add(f)
    for f in task.get("visible_test_paths") or []:
        add(f)
    return out


def build_skeleton_common(ws: Path, task: dict, *, phase: dict | None = None,
                          phases: list[dict] | None = None,
                          planned: str | dict | None = None,
                          spec: str | None = None,
                          index: dict | None = None,
                          out_dir: Path | None = None,
                          max_skeleton_chars: int | None = None,
                          source_cap: int | None = None) -> str:
    """Compact cached common base: skeleton + symbol index + selected full source.

    Only the selected files (phase + required_files + extra_context + visible
    tests) are packed as full source; unrelated modules appear in the skeleton
    only and are fetched on demand through chat_with_reads().
    """
    selected = skeleton_selected_files(ws, task, phase=phase, phases=phases)
    idx = index if index is not None else repo_index_safe(ws, out_dir=out_dir)
    index_obj = idx.get("symbol_index") if isinstance(idx, dict) else None
    if max_skeleton_chars is None:
        try:
            max_skeleton_chars = int(os.environ.get(
                "HARNESS_SKELETON_MAX_CHARS", "48000"))
        except ValueError:
            max_skeleton_chars = 48000
    skeleton_md = str(idx.get("skeleton_md") or "")
    if index_obj and hasattr(_repo_index, "render_skeleton"):
        priority = list(selected)
        for f in task.get("required_files") or []:
            r = str(f or "").replace("\\", "/").lstrip("/")
            if r and r not in priority:
                priority.append(r)
        skeleton_md = _repo_index.render_skeleton(
            index_obj, max_chars=max_skeleton_chars or None,
            priority_paths=priority, exclude_paths=selected)
    elif max_skeleton_chars and len(skeleton_md) > max_skeleton_chars:
        skeleton_md = (skeleton_md[:max_skeleton_chars]
                       + "\n# ... skeleton truncated ...\n")
    if source_cap is None:
        try:
            source_cap = int(os.environ.get("HARNESS_SKELETON_SOURCE_CAP", "90000"))
        except ValueError:
            source_cap = 90000
    prefix = pack(ws, selected, cap=source_cap) if selected else ""
    fallback = ""
    if not skeleton_md and idx.get("error"):
        fallback = (f"REPO SKELETON UNAVAILABLE ({idx.get('error')}); "
                    "use find_symbol/read/read_range/grep tools.\n")
    spec_txt = (spec if spec is not None
                else "\n".join(str(x) for x in (task.get("spec") or [])))
    if planned is None:
        planned_txt = ""
    elif isinstance(planned, str):
        planned_txt = planned
    else:
        try:
            planned_txt = json.dumps(planned, sort_keys=True, ensure_ascii=False)
        except Exception:
            planned_txt = str(planned)
    fp = idx.get("fingerprint") or (idx.get("workspace") or {}).get("fingerprint", "")
    selected_txt = ", ".join(selected) if selected else "(none)"
    return (
        "You are working in a Python repository. The context below is a SNAPSHOT "
        "from the start of the phase.\n"
        f"REPO SKELETON + SYMBOL INDEX (fingerprint {fp}; signatures, docstring "
        "contracts and line ranges only - NOT source):\n"
        f"{fallback}{skeleton_md}\n"
        f"{declared_targets_manifest(ws, task, phase)}"
        "EXACT SOURCE RETRIEVAL (live workspace, authoritative): the skeleton is NOT "
        "source and may be stale after edits. Before editing a file or symbol, reply "
        "with a JSON tool request instead of guessing:\n"
        '  {"find_symbol": "name"} or {"find_symbol": ["name", ...]} -> live source '
        "of matching symbols\n"
        '  {"read": ["path.py"]}\n'
        '  {"read_range": [["path.py", 10, 40]]} or '
        '{"read_range": [{"path": "path.py", "start": 10, "end": 40}]}\n'
        '  {"grep": "pattern"} or {"docs": ["path.py"]}\n'
        "Treat returned CURRENT blocks as authoritative: copy edit anchors ONLY from "
        "live retrieved text, never from the skeleton or memory. Files whose full "
        "source is not listed below are fetched on demand.\n"
        f"FULL SOURCE - SELECTED FILES ONLY ({selected_txt}):"
        f"{prefix}\n"
        f"TASK:\n{spec_txt}\n\n{planned_txt}"
    )


def _build_legacy_common(ws: Path, task: dict, spec: str, planned) -> str:
    prefix = pack(ws, pack_list(task))
    manifest = module_manifest(ws)
    declared = declared_targets_manifest(ws, task)
    api_idx = api_index(ws, pack_list(task))
    return (f"You are working in a Python repository. The context below is the current source.\n"
            f"{declared}{manifest}{prefix}\n{api_idx}\nTASK:\n{spec}\n\n{planned}")


def build_common_context(ws: Path, task: dict, spec: str, planned,
                         phase: dict | None = None, phases: list[dict] | None = None,
                         use_skeleton: bool | None = None) -> str:
    """Build the cached common base.

    HARNESS_SKELETON=1/force always uses the skeleton + selected-source base;
    ``auto`` (or ``2``) builds both and returns the shorter one so narrow tasks
    keep the compact legacy pack; unset/0 preserves the legacy path.
    """
    mode = skeleton_mode()
    if use_skeleton is True:
        mode = "force"
    elif use_skeleton is False:
        mode = "off"
    if mode == "force":
        return build_skeleton_common(ws, task, phase=phase, phases=phases,
                                     planned=planned, spec=spec)
    legacy = _build_legacy_common(ws, task, spec, planned)
    if mode == "auto":
        skel = build_skeleton_common(ws, task, phase=phase, phases=phases,
                                     planned=planned, spec=spec)
        return skel if len(skel) < len(legacy) else legacy
    return legacy


def task_phases_text(task: dict | None) -> str:
    """Render hardcoded task phases for planner alignment prompts."""
    phases = (task or {}).get("phases") or []
    if not isinstance(phases, list) or not phases:
        return ""
    lines = ["TASK PHASES (hardcoded task structure; preserve this implementation order "
             "and file ownership; do not insert a pure-inspection phase before implementation):"]
    for p in phases:
        if not isinstance(p, dict):
            continue
        lines.append(
            f"- phase {p.get('id')}: {p.get('goal')} "
            f"files={p.get('files') or []} depends_on={p.get('depends_on') or []}")
    return "\n".join(lines)

# --- late-bound compatibility proxies (honour ta.* monkeypatches) ---
_write_agent_tests_impl = write_agent_tests
write_agent_tests = CallProxy('write_agent_tests', _write_agent_tests_impl)
__pytest_file_detail_impl = _pytest_file_detail
_pytest_file_detail = CallProxy('_pytest_file_detail', __pytest_file_detail_impl)
__pytest_file_impl = _pytest_file
_pytest_file = CallProxy('_pytest_file', __pytest_file_impl)
_reuse_or_generate_agent_tests_impl = reuse_or_generate_agent_tests
reuse_or_generate_agent_tests = CallProxy('reuse_or_generate_agent_tests', _reuse_or_generate_agent_tests_impl)
_skeleton_mode_impl = skeleton_mode
skeleton_mode = CallProxy('skeleton_mode', _skeleton_mode_impl)
_skeleton_enabled_impl = skeleton_enabled
skeleton_enabled = CallProxy('skeleton_enabled', _skeleton_enabled_impl)
_repo_index_safe_impl = repo_index_safe
repo_index_safe = CallProxy('repo_index_safe', _repo_index_safe_impl)
_skeleton_selected_files_impl = skeleton_selected_files
skeleton_selected_files = CallProxy('skeleton_selected_files', _skeleton_selected_files_impl)
_build_skeleton_common_impl = build_skeleton_common
build_skeleton_common = CallProxy('build_skeleton_common', _build_skeleton_common_impl)
__build_legacy_common_impl = _build_legacy_common
_build_legacy_common = CallProxy('_build_legacy_common', __build_legacy_common_impl)
_build_common_context_impl = build_common_context
build_common_context = CallProxy('build_common_context', _build_common_context_impl)
_task_phases_text_impl = task_phases_text
task_phases_text = CallProxy('task_phases_text', _task_phases_text_impl)
__api_args_impl = _api_args
_api_args = CallProxy('_api_args', __api_args_impl)
_existing_api_hints_impl = existing_api_hints
existing_api_hints = CallProxy('existing_api_hints', _existing_api_hints_impl)
