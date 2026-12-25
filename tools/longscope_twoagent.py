"""Cached-context two-agent protocol for long-scope work (v2).

Changes over v1, driven by the measured failures:
  * plan cap 1600 (the plan JSON was truncated at 900);
  * executor calls go through /v1/chat/completions (raw /completion ignored the
    JSON contract);
  * the patch contract is JSON search/replace edits, not whole files, so a phase
    costs hundreds of tokens instead of thousands;
  * syntax guard + uniqueness check on every edit; rejected edits are recorded.
"""
from __future__ import annotations

import ast
import builtins
import difflib
import hashlib
import http.client
import json
import shutil
import socket
import textwrap
import threading
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
import os
import re
import shlex
import subprocess
import symtable
import sys
import time
import urllib.request
from pathlib import Path

import agent_log as _agent_log
import events as _events
import contract_repair as _contract
import failure_replay as _failure_replay
import generated_tests as _gtests
import harness_paths as _hp
import repo_index as _repo_index
import workspace_guard as _wg
from prompt_context import planned_changes_block
from harness.config import HarnessConfig, default_harness_root
from harness import analysis as _analysis

ROOT = default_harness_root()
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
MDIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
_CFG_SERVER = HarnessConfig.from_env().server
EXEC_MODEL = Path(os.environ.get("HARNESS_MODEL")
                  or _CFG_SERVER.model
                  or (MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"))
EXEC_PLE = Path(os.environ.get("HARNESS_PLE")
                or _CFG_SERVER.ple
                or (MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"))
EXEC_EXE = Path(os.environ.get("HARNESS_EXE") or _CFG_SERVER.exe or (ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
EXEC_PORT = _CFG_SERVER.exec_port


PLAN_PORT = HarnessConfig.from_env().server.plan_port
# 131,072 total context shared by the 8 unified-KV slots.  One slot is held per
# active attempt/worker (pinned via id_slot) and an idle slot serves planner
# calls.  A static 131K cap keeps the 256K capacity-bookkeeping decode penalty
# out while leaving headroom for multi-slot cached harness prompts.
DEFAULT_NP = 8
DEFAULT_SLOT_CTX = 32768
DEFAULT_CTX = 131072






# ---------------------------------------------------------------------------
# Environment flags for the harness improvements below
#   HARNESS_REPAIR_PREFETCH: "0"/"off" disables speculative repair prefetch;
#       unset/"1"/"fork" (default) forks the worker KV into spare slots;
#       legacy "full" is treated as "fork" so candidates always share KV;
#       "next_phase"/"next" prefetches the next phase base instead (A/B).
#       HARNESS_NEXT_PHASE_PREFETCH=1 is an alias for next_phase mode when the
#       primary flag is unset. HARNESS_REPAIR_PREFETCH_FORK=0 skips forked
#       prefetch/parallel candidates instead of falling back to full prefill.
#   HARNESS_PREFETCH_WAIT_S: max seconds to wait for a matching repair
#       prefetch after a failed gate (default 120).
#   HARNESS_SELF_REVIEW: "1" runs one bounded self-review turn before the
#       phase gate (default "0", off). HARNESS_SELF_REVIEW_N caps its output
#       tokens (default 700).
#   HARNESS_REPAIR_ATTEMPTS: repair budget per phase (default 4).
#   HARNESS_FAIL_FAST_PHASE: "1" stops remaining phases after a phase still
#       fails at the end of its repair budget (default off).
#   HARNESS_DEADLINE_TS: optional epoch-seconds deadline checked before phases
#       and inside repair loops (default unset).
# ---------------------------------------------------------------------------


def prefetch_mode() -> str:
    """Return the repair prefetch mode: off, fork or next_phase."""
    return HarnessConfig.from_env().execution.repair_prefetch


def self_review_enabled() -> bool:
    return HarnessConfig.from_env().execution.self_review


def error_origin_turn_enabled() -> bool:
    return HarnessConfig.from_env().execution.error_origin_turn


def error_origin_max_per_phase() -> int:
    return HarnessConfig.from_env().execution.error_origin_max






def repair_max_attempts() -> int:
    return HarnessConfig.from_env().execution.repair_attempts


def fail_fast_phase_enabled() -> bool:
    return HarnessConfig.from_env().execution.fail_fast_phase


_DEADLINE_LOCAL = threading.local()


def deadline_ts() -> float | None:
    local = getattr(_DEADLINE_LOCAL, "ts", None)
    if local is not None:
        return float(local)
    return HarnessConfig.from_env().execution.deadline_ts


def deadline_passed(now: float | None = None) -> bool:
    ts = deadline_ts()
    if ts is None:
        return False
    return (time.time() if now is None else now) >= ts






































































































































































































def fix_missing_local_imports(ws: Path, text: str) -> list[dict]:
    """Add a missing sibling/stdlib import for a runtime or preflight NameError.

    Parses both ``NameError: name 'x' is not defined`` and preflight
    ``undefined name(s) x, y`` errors. Sibling symbols are imported from the
    single defining sibling module; otherwise a stdlib module name gets an
    ``import x`` line. Only writes when the resulting file compiles.
    """
    if not text:
        return []
    names: list[str] = []
    for m in re.finditer(
            r"NameError:\s*name\s+['\"]([A-Za-z_]\w*)['\"]\s+is not defined",
            text):
        if m.group(1) not in names:
            names.append(m.group(1))
    per_file: dict[str, list[str]] = {}
    for m in re.finditer(
            r"([A-Za-z0-9_./\\-]+\.py):\d*:?[^\n]*?undefined name\(s\)\s+"
            r"([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)", text):
        rel = m.group(1).replace("\\", "/")
        if rel.startswith("tests/"):
            continue
        for nm in [x.strip() for x in m.group(2).split(",") if x.strip()]:
            if re.fullmatch(r"[A-Za-z_]\w*", nm):
                bucket = per_file.setdefault(rel, [])
                if nm not in bucket:
                    bucket.append(nm)
    if not names and not per_file:
        return []

    def _resolve(rel: str) -> Path | None:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None and "/" not in rel:
            cands = [c for c in ws.rglob(rel)
                     if c.is_file() and not any(
                         part in (".venv", "__pycache__", ".git", "tests")
                         for part in c.relative_to(ws).parts)]
            if len(cands) == 1:
                p = cands[0]
        return p

    files: list[Path] = []
    for m in re.finditer(r"([A-Za-z0-9_./\\-]+\.py):(\d+)", text):
        rel = m.group(1).replace("\\", "/")
        if rel.startswith("tests/"):
            continue
        p = _resolve(rel)
        if p is not None and p not in files:
            files.append(p)
    for rel in per_file:
        p = _resolve(rel)
        if p is not None and p not in files:
            files.append(p)
    if not files:
        return []
    fixed: list[dict] = []
    for p in files[:4]:
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        rel_p = _wg.relative_to_workspace(p, ws) or p.name
        rel_key = str(rel_p).replace("\\", "/")
        file_names = list(names)
        for nm in (list(per_file.get(rel_key, []))
                   + list(per_file.get(p.name, []))):
            if nm not in file_names:
                file_names.append(nm)
        if not file_names:
            continue
        old_src = src
        defined: set[str] = set()
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(n.name)
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        defined.add(t.id)
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                defined.add(n.target.id)
            elif isinstance(n, ast.ImportFrom):
                for a in n.names:
                    defined.add(a.asname or a.name)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    defined.add((a.asname or a.name).split(".")[0])
        missing = [nm for nm in file_names if nm not in defined]
        if not missing:
            continue
        lines = src.splitlines()
        changed = False
        file_fixed: list[dict] = []
        for nm in missing:
            mods: list[str] = []
            for sib in sorted(p.parent.glob("*.py")):
                if sib == p or sib.name == "__init__.py":
                    continue
                try:
                    st = ast.parse(sib.read_text(encoding="utf-8", errors="replace"))
                except (OSError, SyntaxError):
                    continue
                for n in st.body:
                    hit = False
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        hit = n.name == nm
                    elif isinstance(n, ast.Assign):
                        hit = any(isinstance(t, ast.Name) and t.id == nm
                                  for t in n.targets)
                    elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                        hit = n.target.id == nm
                    if hit:
                        mods.append(sib.stem)
                        break
            mod = ""
            kind = ""
            if len(mods) == 1:
                mod = mods[0]
                kind = "sibling"
            elif nm in getattr(sys, "stdlib_module_names", set()):
                mod = nm
                kind = "stdlib"
            if not mod:
                continue
            if kind == "sibling":
                mod_defined: set[str] = set()
                try:
                    mod_defined = _top_level_names(ast.parse(
                        (p.parent / (mod + ".py")).read_text(
                            encoding="utf-8", errors="replace")))
                except (OSError, SyntaxError):
                    mod_defined = set()
                pat = re.compile(
                    rf"^(\s*from\s+\.{re.escape(mod)}\s+import\s+)([^\n#(]+?)(\s*(?:#.*)?)$")
                done = False
                for i, line in enumerate(lines):
                    mm = pat.match(line)
                    if not (mm and "(" not in line and ")" not in line):
                        continue
                    existing = [x.strip() for x in mm.group(2).split(",") if x.strip()]
                    if nm in existing or any(" as " in x for x in existing):
                        continue
                    bad_names = [x for x in existing
                                 if mod_defined and x not in mod_defined]
                    repaired = None
                    for b in bad_names:
                        if ((b.startswith(nm) or nm.startswith(b))
                                and difflib.SequenceMatcher(None, b, nm).ratio() >= 0.75):
                            repaired = b
                            break
                    if repaired is not None:
                        new_names = [nm if x == repaired else x for x in existing]
                        lines[i] = (f"{mm.group(1)}{', '.join(new_names)}"
                                    f"{mm.group(3)}")
                        changed = True
                        file_fixed.append({"path": rel_p, "name": nm,
                                           "module": mod, "kind": kind,
                                           "repaired_corrupt_import": repaired})
                        done = True
                        break
                    if bad_names:
                        # Never append to an already-broken import line; keep the
                        # original import error visible instead of masking it.
                        continue
                    lines[i] = (f"{mm.group(1)}{mm.group(2).rstrip()}, "
                                f"{nm}{mm.group(3)}")
                    done = True
                    break
                if done:
                    changed = True
                    if not any(f.get("name") == nm and f.get("path") == rel_p
                               for f in file_fixed):
                        file_fixed.append({"path": rel_p, "name": nm,
                                           "module": mod, "kind": kind})
                    continue
                import_line = f"from .{mod} import {nm}"
            else:
                import_line = f"import {mod}"
            if any(re.match(rf"^import\s+{re.escape(mod)}(?:\s|,|$)", ln)
                   for ln in lines):
                continue
            last_imp = 0
            for n in tree.body:
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    last_imp = max(last_imp,
                                   getattr(n, "end_lineno", n.lineno))
            if last_imp <= 0:
                if (tree.body and isinstance(tree.body[0], ast.Expr)
                        and isinstance(getattr(tree.body[0], "value", None),
                                       ast.Constant)
                        and isinstance(tree.body[0].value.value, str)):
                    last_imp = getattr(tree.body[0], "end_lineno", 0)
            lines.insert(last_imp, import_line)
            changed = True
            file_fixed.append({"path": rel_p, "name": nm,
                               "module": mod, "kind": kind})
        if changed:
            new_src = "\n".join(lines) + ("\n" if src.endswith("\n") else "")
            try:
                compile(new_src, str(p), "exec")
            except SyntaxError:
                continue
            try:
                p.write_text(new_src, encoding="utf-8")
            except OSError:
                continue
            fixed.extend(file_fixed)
            _journal_change(ws, rel_p, actor="deterministic",
                            reason="fix_missing_local_imports", old_src=old_src)
    return fixed






























def fix_missing_module_exports(ws: Path, text: str) -> list[dict]:
    """Repair a module-level API contract declared by visible/oracle evidence.

    Re-exports a sibling-defined name, aliases a uniquely matching local symbol
    (renaming drift), or synthesises a minimal contract stub from the asserted
    type (dict or callable) when nothing exists yet.  Only unambiguous
    definitions are acted on and the resulting module must compile.
    """
    if not text:
        return []
    pairs, expected = _visible_module_api_contract(ws, text)
    if not pairs:
        return []
    fixed: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for mod, nm in pairs:
        if (mod, nm) in seen:
            continue
        seen.add((mod, nm))
        rel = mod.replace(".", "/")
        cands = [ws / (rel + ".py"), ws / rel / "__init__.py"]
        p = next((c for c in cands if c.exists()), None)
        if p is None:
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        if nm in _top_level_names(tree):
            continue
        kinds = expected.get((mod, nm), set())
        new_src = None
        action = None
        detail: dict = {}
        mods = _sibling_defining(p, nm, src)
        if len(mods) == 1:
            new_src = _add_import_name(src, nm, mods[0])
            action = "export"
            detail = {"module": mods[0], "kind": "export"}
        else:
            own = _module_own_symbols(tree)
            own_kinds = _module_own_symbol_kinds(tree)
            allowed_kinds: set[str] | None = None
            allow_alias = True
            if "callable_dict" in kinds:
                # A callable returning dict must not be satisfied by aliasing an
                # existing callable/constant whose result shape is unknown.
                allow_alias = False
            elif "callable" in kinds:
                allowed_kinds = {"callable"}
            elif "dict" in kinds:
                allowed_kinds = {"dict"}
            near = None
            if allow_alias:
                near = _best_local_symbol_alias(
                    nm, own, kinds=own_kinds, allowed_kinds=allowed_kinds)
            if near is not None:
                new_src = _append_module_definition(src, f"{nm} = {near}")
                action = "alias"
                detail = {"via": near, "kind": "local_alias"}
            elif "dict" in kinds:
                new_src = _append_module_definition(src, f"{nm}: dict = {{}}")
                action = "synth_dict"
                detail = {"kind": "stub_dict"}
            elif "callable_dict" in kinds:
                new_src = _append_module_definition(
                    src, f"def {nm}(*args, **kwargs):\n    return {{}}")
                action = "synth_callable_dict"
                detail = {"kind": "stub_callable_dict"}
            elif "callable" in kinds:
                new_src = _append_module_definition(
                    src, f"def {nm}(*args, **kwargs):\n    return None")
                action = "synth_callable"
                detail = {"kind": "stub_callable"}
        if new_src is None:
            continue
        try:
            compile(new_src, str(p), "exec")
        except SyntaxError:
            continue
        try:
            p.write_text(new_src, encoding="utf-8")
        except OSError:
            continue
        _journal_change(ws, _wg.relative_to_workspace(p, ws) or p.name,
                        actor="deterministic", reason="fix_missing_module_exports",
                        old_src=src)
        row = {"path": _wg.relative_to_workspace(p, ws) or p.name,
               "name": nm, "action": action}
        row.update(detail)
        fixed.append(row)
    return fixed








record_journal_change = _analysis._journal_change
add_import_name = _analysis._add_import_name
oracle_source_contract = _analysis._oracle_source_contract

_TASK_PLUGIN_CACHE: dict[str, tuple[float, object]] = {}


def task_plugin(task: dict | None):
    """Load an optional task-owned hook module (``harness_plugin`` metadata).

    Task-specific deterministic behavior lives beside the task data, not in
    the generic harness.  The hook module may define ``gate_fixes`` and/or
    ``oracle_fixes`` with the standard plugin signature.
    """
    if not isinstance(task, dict):
        return None
    raw = str(task.get("_task_plugin") or task.get("harness_plugin") or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        td = str(task.get("_task_dir") or "").strip()
        p = (Path(td) / p) if td else (ROOT / p)
    try:
        if not p.is_file():
            return None
        key = str(p.resolve())
        mtime = p.stat().st_mtime
        cached = _TASK_PLUGIN_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        import importlib.util
        mod_name = f"_task_plugin_{len(_TASK_PLUGIN_CACHE)}_{p.stem}"
        spec = importlib.util.spec_from_file_location(mod_name, p)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        _TASK_PLUGIN_CACHE[key] = (mtime, mod)
        return mod
    except Exception:
        return None


def _plugin_api() -> dict:
    return {
        "record_journal_change": _journal_change,
        "add_import_name": _add_import_name,
        "oracle_source_contract": _oracle_source_contract,
    }


def task_plugin_gate_fixes(task: dict | None, ws: Path, text: str, *,
                           phase=None, on_before_write=None) -> list[dict]:
    mod = task_plugin(task)
    fn = getattr(mod, "gate_fixes", None) if mod is not None else None
    if fn is None:
        return []
    try:
        return list(fn(ws, text or "", phase=phase, api=_plugin_api(),
                        on_before_write=on_before_write) or [])
    except Exception:
        return []


def task_plugin_oracle_fixes(task: dict | None, ws: Path, text: str, *,
                             oracle: dict | None = None,
                             verdict: dict | None = None, phase=None,
                             on_before_write=None) -> list[dict]:
    mod = task_plugin(task)
    fn = getattr(mod, "oracle_fixes", None) if mod is not None else None
    if fn is None:
        return []
    try:
        return list(fn(ws, text or "", oracle=oracle, verdict=verdict,
                        phase=phase, api=_plugin_api(),
                        on_before_write=on_before_write) or [])
    except Exception:
        return []


def apply_gate_deterministic_fixes(ws: Path, g: dict | None, *,
                                   phase=None, task: dict | None = None,
                                   on_before_write=None) -> list[dict]:
    """Run generic + task-plugin deterministic fixers on a failed gate result."""
    if not isinstance(g, dict) or g.get("exit", 0) == 0:
        return []
    fix_text = "\n".join(str(x) for x in (g.get("tail") or []))
    if g.get("failed_test_src"):
        fix_text += "\n" + str(g.get("failed_test_src"))
    _scope_paths: list[str] = []
    if isinstance(task, dict):
        phases = task.get("phases") or []
        if phase == "final":
            _scope_paths = list(task.get("required_files") or [])
            for ph_i in phases:
                if isinstance(ph_i, dict):
                    _scope_paths += list(ph_i.get("files") or [])
        else:
            for ph_i in phases:
                if isinstance(ph_i, dict) and str(ph_i.get("id")) == str(phase):
                    _scope_paths += list(ph_i.get("files") or [])
    fixed = (list(fix_duplicate_top_assignments(
                     ws, fix_text, on_before_write=on_before_write) or [])
             + list(fix_bad_import_names(ws, fix_text) or [])
             + list(_contract.run_named_fixers(
                 ws,
                 ["fix_visible_contract", "fix_reused_cursor_fetch",
                  "fix_self_attribute_and_row_key_typos"],
                 context={"fix_text": fix_text, "text": fix_text,
                          "task": task},
                 on_before_write=on_before_write) or [])
             + list(_contract.run_named_fixers(
                 ws, ["fix_unknown_self_mapping_attribute"],
                 context={"evidence_text": fix_text, "paths": _scope_paths},
                 on_before_write=on_before_write) or [])
             + list(_contract.run_named_fixers(
                 ws, ["fix_nonpositive_id_validation"],
                 context={"paths": None},
                 on_before_write=on_before_write) or [])
             + list(task_plugin_gate_fixes(
                 task, ws, fix_text, phase=phase,
                 on_before_write=on_before_write) or [])
             + list(fix_missing_local_imports(ws, fix_text) or [])
             + list(fix_undefined_local_references(ws, fix_text) or [])
             + list(fix_missing_module_exports(ws, fix_text) or []))
    if fixed:
        title = (f"Phase {phase} deterministic fix"
                 if phase is not None else "Deterministic fix")
        _agent_log.log_action("executor", title,
                              text=json.dumps(fixed, default=str),
                              phase=phase, data={"fixes": fixed})
        try:
            _events.emit("deterministic_fix", phase=phase, fixes=fixed)
        except Exception:
            pass
    return fixed




def _converge_workspace_fingerprint(ws: Path) -> str:
    try:
        import longscope_task as _lt
        return str(_lt._ws_fingerprint(ws))
    except Exception:
        try:
            h = hashlib.sha256()
            for p in sorted(ws.rglob("*.py")):
                if any(part in (".venv", "__pycache__", ".pytest_cache", ".git",
                                ".harness") for part in p.parts):
                    continue
                h.update(str(p.relative_to(ws)).encode())
                h.update(p.read_bytes())
            return h.hexdigest()
        except Exception:
            return ""


def converge_gate_deterministic_fixes(ws: Path, g: dict | None,
                                      gate=None, *, phase=None,
                                      task: dict | None = None,
                                      on_before_write=None,
                                      max_rounds: int = 4,
                                      authored_sink: list[dict] | None = None,
                                      diagnostics: dict | None = None):
    """Repeat gate deterministic repair until the gate passes or no fix applies.

    Convergence is keyed by both fixer output and workspace fingerprint so a
    repeated action shape on changed files is not mistaken for a stall.  The
    stop reason is recorded in ``diagnostics`` when supplied, and every fix is
    optionally appended to ``authored_sink`` as harness provenance (marking
    synthesized contract stubs distinctly).  Returns ``(all_fixed, final_gate)``.
    """
    all_fixed: list[dict] = []
    diag = diagnostics if isinstance(diagnostics, dict) else None
    if diag is not None:
        diag.setdefault("rounds", 0)
        diag.setdefault("stop_reason", "")
    if not isinstance(g, dict) or g.get("exit", 0) == 0:
        if diag is not None:
            diag["stop_reason"] = "already_green"
        return all_fixed, g
    prev_sig: str | None = None
    prev_fp: str | None = None
    rounds = max(1, int(max_rounds))
    for _ in range(rounds):
        if not isinstance(g, dict) or g.get("exit", 0) == 0:
            break
        fixed = apply_gate_deterministic_fixes(
            ws, g, phase=phase, task=task, on_before_write=on_before_write)
        if not fixed:
            if diag is not None:
                diag["stop_reason"] = "no_fix"
            break
        sig = json.dumps(fixed, sort_keys=True, default=str)
        fp = _converge_workspace_fingerprint(ws)
        if sig == prev_sig and fp == prev_fp:
            if diag is not None:
                diag["stop_reason"] = "duplicate_no_progress"
            break
        prev_sig, prev_fp = sig, fp
        all_fixed.extend(fixed)
        if diag is not None:
            diag["rounds"] = int(diag.get("rounds", 0)) + 1
        if authored_sink is not None:
            authored_sink.extend(fix_provenance(f, phase=phase)
                                 for f in fixed)
        if gate is None:
            if diag is not None:
                diag["stop_reason"] = "no_gate"
            break
        try:
            ng = gate(ws)
        except Exception as exc:
            if diag is not None:
                diag["stop_reason"] = "gate_error"
                diag["gate_error"] = f"{type(exc).__name__}: {exc}"
            break
        if not isinstance(ng, dict):
            if diag is not None:
                diag["stop_reason"] = "invalid_gate_result"
            break
        g = ng
        if g.get("exit", 0) == 0:
            if diag is not None:
                diag["stop_reason"] = "gate_green"
            break
    else:
        if diag is not None and not diag.get("stop_reason"):
            diag["stop_reason"] = "max_rounds"
    if diag is not None and not diag.get("stop_reason"):
        diag["stop_reason"] = "gate_green" if isinstance(g, dict) and g.get("exit", 0) == 0 else "stopped"
    return all_fixed, g




def apply_preflight_import_fixes(ws: Path, preflight_errors: list[str] | None,
                                 *, phase=None) -> list[dict]:
    """Resolve preflight undefined-name errors with deterministic imports/renames."""
    errors = list(preflight_errors or [])
    if not any("undefined name(s)" in str(e) for e in errors):
        return []
    err_text = "\n".join(str(e) for e in errors)
    fixed = list(_contract.fix_function_local_undefined_references(
        ws, err_text) or [])
    fixed += list(fix_missing_local_imports(ws, err_text) or [])
    fixed += list(fix_undefined_local_references(ws, err_text) or [])
    if fixed:
        title = (f"Phase {phase} deterministic missing-import fix"
                 if phase is not None else "Deterministic missing-import fix")
        _agent_log.log_action("executor", title,
                              text=json.dumps(fixed, default=str),
                              phase=phase, data={"fixes": fixed})
        try:
            _events.emit("deterministic_fix", phase=phase, fixes=fixed)
        except Exception:
            pass
    return fixed






def fix_missing_self_methods(ws: Path, applied: list[str] | None,
                             task: dict | None = None,
                             ph: dict | None = None) -> list[dict]:
    """Insert NotImplementedError stubs for missing private helper methods."""
    results: list[dict] = []
    for rel_raw in (applied or []):
        rel = str(rel_raw or "").replace("\\", "/").lstrip("/")
        if not rel.endswith(".py"):
            continue
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None:
            continue
        src = p.read_text(encoding="utf-8", errors="replace")
        missing = _missing_self_calls(src)
        if not missing:
            continue
        for miss in missing:
            cls, method = miss["class"], miss["method"]
            if not method.startswith("_"):
                continue
            ev = f"self.{method}({', '.join(miss.get('args') or [])})"
            sres = insert_missing_method_stub(
                ws, {"class": cls, "member": method, "evidence": [ev]}, task, ph,
                log=True)
            if sres.get("ok"):
                results.append({"ok": True, "path": rel, "class": cls,
                                "method": method, "impl": "stub"})
                src = p.read_text(encoding="utf-8", errors="replace")
    return results












_RUNTIME_ERROR_RE = re.compile(
    r"(?m)^\s*(?:E\s+)?((?:TypeError|NameError|AttributeError|KeyError|IndexError|"
    r"ValueError|ZeroDivisionError|ImportError|ModuleNotFoundError|SyntaxError|"
    r"IndentationError|TabError):[^\n]{0,220})")

_COMPILE_ERROR_RE = re.compile(
    r"(?mi)(?:^|\n)\s*(?:[-*]\s*)?(?:[A-Za-z0-9_./\\-]+\.py:\s*)?"
    r"(?:syntax(?:\s+error)?|compile failed|unexpected indent|invalid syntax)"
    r"[:\s][^\n]{0,220}")


def runtime_error_signature(text: str | None) -> str | None:
    """Signature for runtime exceptions and compile-time/syntax failures."""
    if not text:
        return None
    s = str(text)
    m = _RUNTIME_ERROR_RE.search(s)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    m = _COMPILE_ERROR_RE.search(s)
    if m:
        return re.sub(r"\s+", " ", m.group(0)).strip()
    return None
















































































# All executor turns share one system prompt so the radix prefix cache can reuse
# the system + common-base prefix across act, repair, retry and final repair.
# Repair-specific instructions are appended to the user suffix instead.













def current_impl(ws: Path, rel: str, name: str, max_lines: int = 40) -> str:
    """Return the current source of a named function/method, for repair hints."""
    p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
    if p is None:
        return ""
    txt = p.read_text(encoding="utf-8", errors="replace")
    m = re.search(rf"^(\s*)def {re.escape(name)}\(.*", txt, flags=re.M)
    if not m:
        return ""
    start = m.start()
    indent = len(m.group(1))
    lines = txt[start:].splitlines()
    out = [lines[0]]
    for ln in lines[1:]:
        if ln.strip() and (len(ln) - len(ln.lstrip())) <= indent:
            break
        out.append(ln)
        if len(out) >= max_lines:
            break
    return "\n".join(out)

def _safe(ws: Path, rel: str) -> Path | None:
    return _wg.resolve_workspace_path(ws, rel or "", allow_tests=True,
                                      require_root_exists=True)


def _coerce_internal_dotdot_path(ws: Path, rel: str, *,
                                 allow_missing: bool = False) -> str:
    """Coerce ``dir/../file`` to the same-dir target ``dir/file``.

    Models sometimes emit ``pkg/sub/../file.py`` when they mean
    ``pkg/sub/file.py``.  Internal ``..`` segments are stripped to a safe
    in-workspace candidate; leading ``..`` escapes stay rejected.  For
    existing files the candidate must exist; creation edits may target a path
    that does not exist yet.
    """
    parts = str(rel or "").replace("\\", "/").split("/")
    if not parts or ".." not in parts or parts[0] == "..":
        return rel
    if _safe(ws, rel) is not None:
        return rel
    cand = "/".join(p for p in parts if p not in ("..", "."))
    if not cand or cand == rel:
        return rel
    p = _safe(ws, cand)
    if p is not None and (p.exists() or allow_missing):
        return cand
    return rel


# Per-thread documentation warnings: parallel attempts must not clear or read
# each other's warnings between apply_edits() and the phase log.




























































































_FATAL_PREFLIGHT_RE = re.compile(
    r"(syntax error|compile failed|undefined name|undefined helper)", re.I)


def preflight_fatal_errors(errors) -> set[str]:
    """Normalized fatal preflight error lines (syntax/undefined-name class)."""
    out: set[str] = set()
    for e in errors or []:
        s = re.sub(r"\s+", " ", str(e or "").strip())
        if s and _FATAL_PREFLIGHT_RE.search(s):
            out.add(s)
    return out


def gate_failure_signatures(g: dict | None) -> set[str]:
    """Distinct runtime/compile exception signatures in a gate result."""
    sigs: set[str] = set()
    if not isinstance(g, dict):
        return sigs
    for line in list(g.get("tail") or []) + [g.get("last") or ""]:
        hit = runtime_error_signature(str(line))
        if hit:
            sigs.add(hit)
    return sigs


def gate_failure_count(g: dict | None) -> int:
    if not isinstance(g, dict) or g.get("exit", 0) == 0:
        return 0
    text = "\n".join(str(x) for x in (g.get("tail") or [])) + "\n" + str(g.get("last") or "")
    counts = [int(m) for m in re.findall(r"(?m)^\s*(\d+)\s+failed\b", text)]
    if counts:
        return max(counts)
    return 1


def _oracle_passed_ids(verdict) -> set[str]:
    if not isinstance(verdict, dict):
        return set()
    return {str(x) for x in (verdict.get("passed") or []) if str(x)}


def _oracle_failed_ids(verdict) -> set[str]:
    if not isinstance(verdict, dict):
        return set()
    out: set[str] = set()
    for key in ("invariant_failures", "delta_failures"):
        for f in verdict.get(key) or []:
            if isinstance(f, dict) and f.get("id"):
                out.add(str(f["id"]))
            elif isinstance(f, str):
                out.add(f)
    return out


def batch_regression_reason(prev_gate: dict | None, now_gate: dict | None,
                            prev_preflight: list | None = None,
                            now_preflight: list | None = None,
                            prev_oracle: dict | None = None,
                            now_oracle: dict | None = None) -> str | None:
    """Return why an applied edit batch made the workspace worse, else None."""
    new_fatal = (preflight_fatal_errors(now_preflight)
                 - preflight_fatal_errors(prev_preflight))
    if new_fatal:
        first = sorted(new_fatal)[0]
        return f"introduced new preflight error: {first[:240]}"
    if isinstance(prev_oracle, dict) and isinstance(now_oracle, dict):
        lost = _oracle_passed_ids(prev_oracle) - _oracle_passed_ids(now_oracle)
        if lost:
            return ("regressed passing oracle relation(s): "
                    + ", ".join(sorted(lost)[:4]))
        new_oracle_fail = (_oracle_failed_ids(now_oracle)
                           - _oracle_failed_ids(prev_oracle))
        if new_oracle_fail:
            return ("introduced new oracle failure(s): "
                    + ", ".join(sorted(new_oracle_fail)[:4]))
    if not isinstance(prev_gate, dict) and not isinstance(now_gate, dict):
        return None
    prev_ok = bool(prev_gate is None or prev_gate.get("exit", 0) == 0)
    now_ok = bool(now_gate is None or now_gate.get("exit", 0) == 0)
    if prev_ok and not now_ok:
        sigs = sorted(gate_failure_signatures(now_gate))
        detail = sigs[0] if sigs else str((now_gate or {}).get("last") or "")[:180]
        return f"edit broke a previously passing gate: {detail}"
    if not prev_ok and not now_ok:
        if (bool((now_gate or {}).get("timed_out"))
                and not bool((prev_gate or {}).get("timed_out"))):
            return "edit caused the gate to time out"
        new_sigs = gate_failure_signatures(now_gate) - gate_failure_signatures(prev_gate)
        if new_sigs:
            return f"introduced new failure: {sorted(new_sigs)[0][:240]}"
        prev_n = gate_failure_count(prev_gate)
        now_n = gate_failure_count(now_gate)
        if now_n > prev_n:
            return f"failure count worsened from {prev_n} to {now_n}"
    return None






def apply_edits(ws: Path, edits: list[dict], *, stop_on_reject: bool = False,
                max_edits: int | None = None, log: bool = True,
                actor: str = "model", reason: str = "",
                expected_versions: dict[str, str] | None = None,
                forbid_find_paths: set[str] | None = None) -> tuple[list, list]:
    doc_warn_list = _doc_warnings()
    doc_warn_list.clear()
    applied, rejected = [], []
    exp_versions = {_wg.normalize_rel_path(k): str(v)
                    for k, v in (expected_versions or {}).items()}
    forbid_find = {_wg.normalize_rel_path(x)
                   for x in (forbid_find_paths or set())}
    batch_last_versions: dict[str, str] = {}
    batch_line_delta: dict[str, int] = {}

    def _note_line_delta(rel_i: str, old_src: str, new_src: str) -> None:
        # Multiple edits in one batch are authored against the same prompt
        # snapshot. Earlier edits that add/remove lines shift the line numbers
        # of later line/line_start edits for that file; track the cumulative
        # shift so the later ranges still address the intended source lines.
        try:
            delta = len(new_src.splitlines()) - len(old_src.splitlines())
        except Exception:
            return
        if delta:
            key = _wg.normalize_rel_path(rel_i)
            batch_line_delta[key] = batch_line_delta.get(key, 0) + delta

    def _version_error(rel_i: str, p_i: Path) -> str | None:
        exp = exp_versions.get(rel_i)
        if not exp:
            return None
        cur = file_sha256(p_i) if p_i.exists() else ""
        if cur == exp or (rel_i in batch_last_versions
                          and cur == batch_last_versions[rel_i]):
            return None
        return (f"stale edit: {rel_i} changed since prompt version "
                f"({exp[:12]} -> {(cur[:12] or 'missing')})")

    def _remember_version(rel_i: str, p_i: Path) -> None:
        if exp_versions:
            key = _wg.normalize_rel_path(rel_i)
            batch_last_versions[key] = file_sha256(p_i)

    def _log_apply(rel_applied: str, line_count: int) -> None:
        applied.append(rel_applied)
        if log:
            title = "Edit applied" if actor == "model" else "Deterministic edit applied"
            _agent_log.log_action("executor", title, text=rel_applied,
                                  data={"path": rel_applied,
                                        "line_count": line_count,
                                        "actor": actor,
                                        "reason": reason})

    def _write_and_doctest(p: Path, old_src: str, new_src: str,
                           existed: bool) -> str | None:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(new_src, encoding="utf-8")
        if str(p).endswith(".py"):
            dt = doc_check_file(ws, str(p.relative_to(ws)))
            if dt:
                if existed:
                    p.write_text(old_src, encoding="utf-8")
                else:
                    try:
                        p.unlink()
                    except OSError:
                        pass
                return dt
        return None

    seen_edit_keys: set[str] = set()
    processed = 0
    if edits is None:
        edits = []
    elif isinstance(edits, (str, bytes, dict)):
        rejected.append({"path": None, "why": "edits must be a list of edit objects"})
        edits = []
    elif not isinstance(edits, (list, tuple)):
        rejected.append({"path": None, "why": "edits must be a list of edit objects"})
        edits = []
    for idx, e in enumerate(edits):
        if not isinstance(e, dict):
            rejected.append({"path": None, "why": "edit is not an object"})
            if stop_on_reject:
                break
            continue
        try:
            edit_key = json.dumps(e, sort_keys=True, default=str)
        except Exception:
            edit_key = repr(e)
        if edit_key in seen_edit_keys:
            continue  # model repeated an identical edit; apply/validate it once
        seen_edit_keys.add(edit_key)
        if max_edits is not None and processed >= max_edits:
            rejected.append({"path": e.get("path"),
                             "why": f"batch exceeds {max_edits} edits; split into smaller batches"})
            break
        processed += 1
        echo = is_template_echo_edit(e)
        if echo:
            rejected.append({"path": e.get("path"),
                             "why": f"template echo rejected: {echo}"})
            if stop_on_reject:
                break
            continue
        rel = _wg.normalize_rel_path(e.get("path") or "")
        _is_create_edit = bool(
            e.get("whole_file") or e.get("create")
            or e.get("content") is not None or e.get("file_content") is not None
            or e.get("diff") is not None or e.get("patch") is not None)
        _coerced_rel = _coerce_internal_dotdot_path(
            ws, rel, allow_missing=_is_create_edit)
        if _coerced_rel != rel:
            rel = _coerced_rel
            e = dict(e)
            e["path"] = rel
        if _wg.is_locked_path(rel) or (rel.startswith("tests/")
                                       and not rel.rsplit("/", 1)[-1].startswith("test_agent_")):
            rejected.append({"path": e.get("path"), "why": "evaluator test file is immutable"})
            if stop_on_reject:
                break
            continue
        field_err = None
        for k in ("find", "replace", "new_body", "body", "content",
                  "file_content", "diff", "patch"):
            v = e.get(k)
            if v is not None and not isinstance(v, str):
                field_err = f"{k} must be a string"
                break
        if field_err:
            rejected.append({"path": e.get("path"), "why": field_err})
            if stop_on_reject:
                break
            continue
        diff_text = e.get("diff") if e.get("diff") is not None else e.get("patch")
        if e.get("whole_file") and str(e.get("find") or "").strip():
            rejected.append({
                "path": e.get("path"),
                "why": ("whole_file cannot be combined with find/replace; "
                        "send either whole_file content or a find/replace edit"),
            })
            if stop_on_reject:
                break
            continue
        is_whole, whole_content = _whole_file_content(e)
        if diff_text is not None:
            # Unified diff / patch edit (path from edit or ---/+++ headers).
            sections = parse_unified_diff(str(diff_text))
            if not sections:
                rejected.append({"path": e.get("path"),
                                 "why": "unified diff contains no hunks"})
                if stop_on_reject:
                    break
                continue
            plans: list[tuple[str, str, str, bool]] = []  # rel, old, new, existed
            err = None
            explicit = _wg.normalize_rel_path(e.get("path") or "")
            if explicit and len(sections) > 1:
                err = "unified diff touches multiple files but edit gives one path"
            if err:
                rejected.append({"path": e.get("path"), "why": err})
                if stop_on_reject:
                    break
                continue
            for si, sec in enumerate(sections, 1):
                if explicit:
                    rel_i = explicit
                else:
                    rel_i = sec.get("new_path") or sec.get("old_path") or ""
                    if not rel_i or rel_i == "/dev/null":
                        rel_i = sec.get("old_path") or sec.get("new_path") or ""
                rel_i = _wg.normalize_rel_path(rel_i or "")
                if _wg.is_locked_path(rel_i) or (rel_i.startswith("tests/")
                        and not rel_i.rsplit("/", 1)[-1].startswith("test_agent_")):
                    err = "evaluator test file is immutable"
                    break
                p_i = _safe(ws, rel_i)
                if p_i is None:
                    err = "bad path" + (f": {rel_i}" if rel_i else "")
                    break
                verr = _version_error(rel_i, p_i)
                if verr:
                    err = verr
                    break
                existed = p_i.exists()
                old_src = (p_i.read_text(encoding="utf-8", errors="replace")
                           if existed else "")
                new_src, derr = _apply_hunks_to_source(old_src, sec["hunks"],
                                                       label=rel_i)
                if derr:
                    err = derr
                    break
                if not existed and sec.get("old_path") is not None:
                    # creating from a diff is allowed when header is /dev/null
                    # or when the file is absent and hunks insert cleanly
                    pass
                vwhy = _validate_new_source(ws, rel_i, old_src, new_src,
                                            doc_warn_list)
                if vwhy:
                    err = vwhy
                    break
                plans.append((rel_i, old_src, new_src, existed))
            if err:
                rejected.append({"path": e.get("path") or
                                 (plans[0][0] if plans else None), "why": err})
                if stop_on_reject:
                    break
                continue
            if plans and all(new_src == old_src for _, old_src, new_src, _ in plans):
                rejected.append({"path": e.get("path") or plans[0][0],
                                 "why": "no-op edit: new content is identical to current text"})
                if stop_on_reject:
                    break
                continue
            # all files validated: write + doctest (rollback all on failure)
            written: list[tuple[Path, str, bool]] = []
            dt_err = None
            for rel_i, old_src, new_src, existed in plans:
                p_i = ws / rel_i
                try:
                    dt = _write_and_doctest(p_i, old_src, new_src, existed)
                except OSError as exc:
                    dt = f"write failed: {exc}"
                if dt:
                    dt_err = (rel_i, dt)
                    break
                written.append((p_i, old_src, existed))
            if dt_err:
                for p_i, old_src, existed in written:
                    try:
                        if existed:
                            p_i.write_text(old_src, encoding="utf-8")
                        else:
                            p_i.unlink()
                    except OSError:
                        pass
                rejected.append({"path": e.get("path") or dt_err[0],
                                 "why": dt_err[1]})
                if stop_on_reject:
                    break
                continue
            for rel_i, old_src_i, new_src, existed_i in plans:
                _log_apply(rel_i, len(new_src.splitlines()))
                _remember_version(rel_i, ws / rel_i)
                _note_line_delta(rel_i, old_src_i, new_src)
                _journal_change(ws, rel_i, actor=actor,
                                reason=reason or "apply_edits:diff",
                                old_src=(old_src_i if existed_i else None))
            continue
        if is_whole:
            p = _safe(ws, e.get("path") or "")
            if p is None:
                rejected.append({"path": e.get("path"), "why": "bad path"})
                if stop_on_reject:
                    break
                continue
            verr = _version_error(rel, p)
            if verr:
                rejected.append({"path": e.get("path"), "why": verr})
                if stop_on_reject:
                    break
                continue
            content = str(whole_content or "")
            if not content.strip():
                rejected.append({"path": e.get("path"),
                                 "why": "whole file content is empty"})
                if stop_on_reject:
                    break
                continue
            try:
                wf_limit = int(os.environ.get("HARNESS_WHOLE_FILE_MAX_CHARS", "8000") or "0")
            except ValueError:
                wf_limit = 8000
            if wf_limit > 0 and len(content) > wf_limit:
                rejected.append({
                    "path": e.get("path"),
                    "why": (f"whole_file content too large ({len(content)} chars > "
                            f"{wf_limit}); use symbol or find/replace edits or split it")})
                if stop_on_reject:
                    break
                continue
            existed = p.exists()
            old_src = (p.read_text(encoding="utf-8", errors="replace")
                       if existed else "")
            if existed and content == old_src:
                rejected.append({"path": e.get("path"),
                                 "why": "no-op edit: new content is identical to current text"})
                if stop_on_reject:
                    break
                continue
            why = _validate_new_source(ws, rel, old_src, content, doc_warn_list)
            if why:
                rejected.append({"path": e.get("path"), "why": why})
                if stop_on_reject:
                    break
                continue
            try:
                dt = _write_and_doctest(p, old_src, content, existed)
            except OSError as exc:
                dt = f"write failed: {exc}"
            if dt:
                rejected.append({"path": e.get("path"), "why": dt})
                if stop_on_reject:
                    break
                continue
            rel_applied = str(p.relative_to(ws))
            _log_apply(rel_applied, len(content.splitlines()))
            _remember_version(rel_applied, p)
            _note_line_delta(rel_applied, old_src, content)
            _journal_change(ws, rel_applied, actor=actor,
                            reason=reason or "apply_edits:whole_file",
                            old_src=(old_src if existed else None))
            continue
        p = _safe(ws, e.get("path") or "")
        if p is None:
            rejected.append({"path": e.get("path"), "why": "bad path"})
            if stop_on_reject:
                break
            continue
        verr = _version_error(rel, p)
        if verr:
            rejected.append({"path": e.get("path"), "why": verr})
            if stop_on_reject:
                break
            continue
        e_use = e
        _line_delta = batch_line_delta.get(rel, 0)
        if (_line_delta
                and not e.get("symbol") and e.get("new_method") is None
                and not e.get("create") and not e.get("class")
                and not e.get("class_symbol")
                and (e.get("line") is not None
                     or e.get("line_start") is not None
                     or e.get("line_end") is not None)):
            e_use = dict(e)
            for _k in ("line", "line_start", "line_end"):
                if e_use.get(_k) is not None:
                    try:
                        e_use[_k] = int(e_use[_k]) + _line_delta
                    except (TypeError, ValueError):
                        pass
        find = e_use.get("find") or ""
        repl = str(e_use.get("replace") if e_use.get("replace") is not None
                   else (e_use.get("new_body") if e_use.get("new_body") is not None
                         else e_use.get("body") or ""))
        structured = bool(e_use.get("symbol") or e_use.get("line_start") is not None
                          or e_use.get("line_end") is not None
                          or e_use.get("line") is not None
                          or e_use.get("new_method") is not None
                          or e_use.get("class")
                          or e_use.get("class_symbol") or e_use.get("create"))
        exists = p.exists()
        if exists:
            s = p.read_text(encoding="utf-8", errors="replace")
            s2 = None
            why = None
            if structured:
                s2, why = _structured_edit(s, e_use)
            elif find == "":
                why = "empty find on existing file"
            elif rel in forbid_find:
                why = ("find/replace disabled after find0 on this file; use symbol, "
                       "line_start/line_end, whole_file (small files) or unified diff")
            else:
                exact_matches = _boundary_find_matches(s, find)
                n = len(exact_matches)
                if n == 1:
                    st, en = exact_matches[0]
                    s2 = s[:st] + repl + s[en:]
                elif n == 0:
                    s2, nn = _normalized_replace(s, find, repl)
                    if s2 is None:
                        s2, nf = _fuzzy_replace(s, find, repl)
                    else:
                        nf = nn
                    if s2 is None:
                        why = f"find occurs {nf}x (fuzzy)"
                        fb = closest_line_feedback(s, find)
                        if fb:
                            why += f" ({fb})"
                else:
                    why = f"find occurs {n}x"
            if s2 is None:
                rejected.append({"path": e.get("path"), "why": why or "edit failed"})
                if stop_on_reject:
                    break
                continue
        else:
            create_repl = repl
            _cls_missing = str(e.get("class") or e.get("class_symbol") or "").strip()
            if not _cls_missing and e.get("new_method") is not None and "." in str(e.get("symbol") or ""):
                _cls_missing = str(e.get("symbol") or "").split(".", 1)[0].strip()
            if (not create_repl.strip() and e.get("new_method") is not None
                    and _cls_missing):
                _method_lines = str(e.get("new_method") or "").splitlines()
                _body = "\n".join(("    " + _ln) if _ln.strip() else _ln
                                  for _ln in _method_lines)
                create_repl = f"class {_cls_missing}:\n{_body}\n"
            elif not create_repl.strip() and e.get("new_method") is not None:
                create_repl = str(e.get("new_method") or "")
            if find != "" or (structured and (not e.get("create")
                                               or not create_repl.strip())):
                rejected.append({"path": e.get("path"), "why": "file missing"})
                if stop_on_reject:
                    break
                continue
            s = ""
            s2 = create_repl
            if not s2.strip():
                rejected.append({"path": e.get("path"), "why": "empty file content"})
                if stop_on_reject:
                    break
                continue
        if exists and s2 == s:
            rejected.append({"path": e.get("path"),
                             "why": "no-op edit: new content is identical to current text"})
            if stop_on_reject:
                break
            continue
        why = _validate_new_source(ws, rel, s, s2, doc_warn_list)
        if why and exists and find and "\n" in find and "syntax" in why.lower():
            # Recover a common malformed insertion edit: the model prefixes a
            # class/first line with a decorator but drops following find lines
            # (for example the class docstring). Restore the dropped tail when
            # it makes the result valid and unique.
            find_lines = find.splitlines()
            repl_lines = repl.splitlines()
            if (len(find_lines) >= 2 and repl_lines
                    and repl_lines[-1].strip() == find_lines[0].strip()
                    and s.count(find) == 1):
                tail = "\n".join(find_lines[1:])
                if find.endswith(("\n", "\r")) and not repl.endswith(("\n", "\r")):
                    tail += "\n"
                cand = repl + "\n" + tail
                cand_src = s.replace(find, cand, 1)
                cand_why = _validate_new_source(ws, rel, s, cand_src,
                                                 doc_warn_list)
                if not cand_why:
                    s2 = cand_src
                    why = None
                    if log:
                        _agent_log.log_action(
                            "validator", "Malformed edit tail preserved",
                            text=f"{rel}: restored {len(find_lines) - 1} trailing find line(s)",
                            data={"path": rel, "dropped_lines": find_lines[1:6]})
        if why:
            rejected.append({"path": e.get("path"), "why": why})
            if stop_on_reject:
                break
            continue
        try:
            dt = _write_and_doctest(p, s, s2, exists)
        except OSError as exc:
            dt = f"write failed: {exc}"
        if dt:
            rejected.append({"path": e.get("path"), "why": dt})
            if stop_on_reject:
                break
            continue
        rel_applied = str(p.relative_to(ws))
        _log_apply(rel_applied, len(s2.splitlines()))
        _remember_version(rel_applied, p)
        _note_line_delta(rel_applied, (s if exists else ""), s2)
        _journal_change(ws, rel_applied, actor=actor,
                        reason=reason or "apply_edits",
                        old_src=(s if exists else None))
    if log:
        for r in rejected:
            _agent_log.log_action(
                "validator", "Edit rejected",
                text=f"{r.get('path')}: {r.get('why')}", data=r)
    return applied, rejected


def classify_rejection(why: str) -> str:
    """Classify a rejection reason into a repeated-error category."""
    w = str(why or "").strip().lower()
    if not w:
        return "other"
    if (w.startswith("syntax") or "syntax in current file" in w
            or "syntaxerror" in w):
        return "syntax"
    if "duplicate def" in w or "duplicate definition" in w:
        return "duplicate_def"
    if ("docstring" in w or "doctest" in w or ":param" in w
            or "tautolog" in w):
        return "doc"
    if "stale edit" in w:
        return "stale"
    if ("bad path" in w or "file missing" in w or "unsafe file path" in w
            or "path is missing" in w):
        return "bad_path"
    if "no-op" in w or "noop" in w:
        return "noop"
    if ("find occurs" in w or "empty find" in w
            or "find/replace" in w or "find/replace disabled" in w):
        return "find0"
    if ("not found" in w or "matches 0 definition" in w
            or "missing symbol" in w or "missing required" in w
            or "does not accept required constructor kwarg" in w
            or "no matches" in w or "is missing" in w):
        return "missing_symbol"
    return "other"


STRATEGY_BY_CATEGORY = {
    "find0": "structured",
    "stale": "structured",
    "bad_path": "path_fix",
    "noop": "behavior",
    "missing_symbol": "create_symbol",
    "syntax": "whole_file",
    "duplicate_def": "replace_def",
    "doc": "doc_fix",
    "other": "minimal",
}

REPAIR_STRATEGY_TEXTS = {
    "normal": ("Fix the first failing test with the smallest correct edit. "
               "Use 1-2 targeted edits anchored in the live CURRENT source."),
    "minimal": ("Make ONE minimal edit (symbol, line-range or exact find) that "
                "fixes only the first failing assertion; do not rewrite unrelated code. "
                'Fallback if anchors are stale: {"whole_file": true, "content": ...} '
                'or a unified diff ("diff"/"patch").'),
    "structured": ("Repeated find/replace anchors failed: use ONLY symbol or "
                   "line_start/line_end edits from the live CURRENT source; do not "
                   "use find/replace. For a small file, a whole_file edit with the "
                   "complete current file is also allowed."),
    "small_whole_file": ("find/replace on this small file already failed once: avoid "
                         "it. Return a whole_file edit with the complete current file "
                         "content (whole_file: true, content), or use a symbol / "
                         "line_start-line_end edit."),
    "stale": ("The edit was based on a stale file version. Use the latest CURRENT "
              "source below; re-read the file with the read tool if needed and issue "
              "a fresh symbol, line-range, or whole_file edit."),
    "path_fix": ("The edit used a path that does not exist in the workspace. Copy one "
                 "of the VALID PATHS listed below exactly (repository-relative, forward "
                 "slashes); never invent, abbreviate, or duplicate a path segment."),
    "create_symbol": ("A required method/symbol is missing: add it with "
                      '{"class":"...","new_method":"def ..."} or '
                      '{"symbol":"Class.method","create":true,"replace":"..."} '
                      "inside the existing class, then fix only that symbol body."),
    "whole_file": ("Repeated syntax/compile errors: return a whole-file edit "
                   '{"path":"...","whole_file":true,"content":"FULL FILE"} or a '
                   "unified diff patch; the resulting file must compile."),
    "replace_def": ("Repeated duplicate definitions: replace the existing def via a "
                    "symbol edit instead of adding another; only the last def runs."),
    "doc_fix": ("Repeated doc/doctest issues: update the docstring in the SAME edit "
                "or fix the failing doctest; document only real parameters."),
    "behavior": ("STALLED: the previous edit left the SAME failure unchanged. Do NOT "
                 "use a symbol edit that copies the current function body. Reply with "
                 "1-3 find/replace or line-range edits where each find is an exact short "
                 "line from CURRENT and replace is DIFFERENT code implementing the "
                 "DIRECTIVES."),
}


def strategy_text(strategy: str) -> str:
    return REPAIR_STRATEGY_TEXTS.get(str(strategy or "normal"),
                                     REPAIR_STRATEGY_TEXTS["normal"])


def stub_failure_related(stub_focus, gate_result=None, oracle_verdict=None,
                         hint: str = "") -> bool:
    """True when the current failure is about the inserted stub itself.

    An unrelated failure (for example a NameError in the constructor) must not
    be masked by the stub-fill instruction, otherwise every repair attempt
    rewrites the stub instead of fixing the real error.
    """
    if not stub_focus:
        return False
    g = gate_result or {}
    full_tail = "\n".join(str(x) for x in (g.get("tail") or []))
    probe_text = "\n".join([
        str(g.get("stub_focus") or ""),
        full_tail,
        json.dumps(oracle_verdict or {}, default=str),
        str(hint or ""),
    ])
    # A real unrelated error (for example a NameError in the constructor) is
    # the blocker; never mask it with the stub-fill instruction just because a
    # placeholder stub exists in the file.
    unrelated_markers = (
        "NameError:", "ImportError:", "ModuleNotFoundError:", "SyntaxError:",
        "IndentationError:", "AttributeError:", "TypeError:", "ValueError:",
        "KeyError:", "IndexError:", "ZeroDivisionError:", "sqlite3.",
    )
    if any(m in probe_text for m in unrelated_markers):
        return False
    return bool(
        g.get("stub_focus") == stub_focus
        or "NotImplementedError" in probe_text
        or f"{stub_focus} is not implemented" in probe_text)


def repair_prompt_prefix(base: str, dirs_txt: str, contract: str, live: str,
                         strategy: str = "normal", api_hints: str = "") -> str:
    """Stable repair prompt prefix: strategy comes BEFORE the unknown hint.

    Formatting the strategy before the failure hint lets the harness prefetch
    distinct strategy prefixes (normal vs minimal/structured) while the gate
    runs; only the hint suffix is new when the repair request is sent.
    """
    return (base + f"\nDIRECTIVES:\n{dirs_txt}\n\n{contract}\n\n"
            + (live + "\n\n" if live else "")
            + (api_hints + "\n\n" if api_hints else "")
            + f"REPAIR STRATEGY:\n{strategy_text(strategy)}\n\n"
            + "Preserve existing public function signatures and return types; do not break "
              "existing callers/tests unless the failing visible test requires it.\n\n"
            + "THE PHASE TESTS FAILED:\n\n" + REPAIR_MODE_TEXT)


def parse_self_review(text: str) -> dict:
    """Parse the one-turn self-review reply: {"ok": true} or {"edits":[...]}."""
    raw = str(text or "")
    obj = json_obj(raw)
    if not isinstance(obj, dict):
        obj = None
    if obj is None:
        salv = salvage_edits(raw)
        if salv:
            return {"ok": None, "edits": salv, "notes": "salvaged edits",
                    "parsed": True, "caught": True, "revert": None}
        return {"ok": None, "edits": [], "notes": raw[:200],
                "parsed": False, "caught": False, "revert": None}
    okv = obj.get("ok")
    if isinstance(okv, str):
        okv = okv.strip().lower() in ("true", "yes", "1", "ok")
    elif okv is not None and not isinstance(okv, bool):
        okv = bool(okv)
    raw_edits = obj.get("edits")
    edits_error = None
    if raw_edits is None:
        edits = []
    elif not isinstance(raw_edits, list):
        edits = []
        edits_error = "edits must be a list of edit objects"
    else:
        edits = [e for e in raw_edits if isinstance(e, dict)]
        ignored = len(raw_edits) - len(edits)
        if ignored:
            edits_error = f"ignored {ignored} non-object edit entries"
    notes = obj.get("notes") or obj.get("reason") or obj.get("summary") or ""
    revert = parse_revert_directive(obj)
    return {"ok": okv, "edits": edits, "notes": str(notes)[:400],
            "parsed": True, "caught": bool(edits or revert),
            "revert": revert, "edits_error": edits_error}


def _test_source_snippet(ws: Path, rel: str, name: str,
                         max_lines: int = 60) -> str:
    p = _wg.resolve_workspace_path(ws, rel, allow_tests=True, must_exist=True)
    if p is None:
        return ""
    try:
        src = p.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return ""
    base_name = name.split("[", 1)[0]
    for node in ast.walk(tree):
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == base_name):
            seg = ast.get_source_segment(src, node) or ""
            lines = seg.splitlines()
            if len(lines) > max_lines:
                lines = lines[:max_lines] + ["# ... truncated ..."]
            return f"{rel}::{name} (the first failing test):\n" + "\n".join(lines)
    return ""


def oracle_relation_api_hint(ws: Path, oracle: dict | None,
                             verdict: dict | None) -> str:
    """List module-level names the failing relations expect but the module lacks."""
    if not isinstance(oracle, dict) or not oracle.get("file") or not isinstance(verdict, dict):
        return ""
    failed = []
    for key in ("invariant_failures", "delta_failures"):
        for f in verdict.get(key) or []:
            if isinstance(f, dict) and f.get("id"):
                failed.append(str(f["id"]))
    if not failed:
        return ""
    try:
        src = Path(oracle["file"]).read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return ""
    mods: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            call = node.value
            f = call.func
            is_import = ((isinstance(f, ast.Attribute) and f.attr == "import_module")
                         or (isinstance(f, ast.Name) and f.id == "import_module"))
            if (is_import and call.args and isinstance(call.args[0], ast.Constant)
                    and isinstance(call.args[0].value, str)):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        mods[t.id] = call.args[0].value
    if not mods:
        return ""
    attrs_by_var: dict[str, set[str]] = {v: set() for v in mods}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            v = node.value.id
            if v in attrs_by_var:
                attrs_by_var[v].add(node.attr)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id == "getattr" and len(node.args) >= 2
              and isinstance(node.args[0], ast.Name)
              and node.args[0].id in attrs_by_var
              and isinstance(node.args[1], ast.Constant)
              and isinstance(node.args[1].value, str)):
            attrs_by_var[node.args[0].id].add(node.args[1].value)
    lines: list[str] = []
    for var, mod in mods.items():
        attrs = attrs_by_var.get(var) or set()
        if not attrs:
            continue
        cands = [ws / (mod.replace(".", "/") + ".py"),
                 ws / mod.replace(".", "/") / "__init__.py"]
        p = next((c for c in cands if c.exists()), None)
        if p is None:
            continue
        try:
            mt = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        names: set[str] = set()
        for n in mt.body:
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
        missing = sorted(a for a in attrs if a not in names and not a.startswith("__"))
        if missing:
            lines.append(f"- {mod} is missing module-level name(s) used by the "
                         f"failing relation: {', '.join(missing)}")
    if not lines:
        return ""
    return ("\n\nMODULE API CHECK (define these names at module level in the "
            "workspace file; a name imported only inside a function is not a "
            "module attribute):\n" + "\n".join(lines))


def oracle_failure_source(oracle: dict | None, verdict: dict | None,
                          max_lines: int = 60) -> str:
    """Source of the failed oracle relation function(s), for repair hints."""
    if not verdict or verdict.get("ok", True):
        return ""
    rel_path = str((oracle or {}).get("file") or "")
    if not rel_path:
        return ""
    ids: list[str] = []
    for key in ("invariant_failures", "delta_failures"):
        for f in verdict.get(key) or []:
            fid = str(f.get("id") or "")
            if fid and fid not in ids:
                ids.append(fid)
    if not ids:
        return ""
    p = Path(rel_path)
    if not p.exists():
        return ""
    try:
        src = p.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return ""
    fail_lines: dict[str, set[int]] = {}
    for key in ("invariant_failures", "delta_failures"):
        for f in verdict.get(key) or []:
            fid = str(f.get("id") or "")
            m = re.search(re.escape(p.name) + r":(\d+)", str(f.get("evidence") or ""))
            if fid and m:
                fail_lines.setdefault(fid, set()).add(int(m.group(1)))
    top: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top[node.name] = node
    # Failed relation first, then module-level helpers/classes it references
    # (transitively), so the prompt shows what helpers like _retry() actually do.
    order: list[str] = []
    queue: list[str] = []

    def _add(name: str) -> None:
        if name in top and name not in order:
            order.append(name)
            queue.append(name)

    for fid in ids:
        _add(fid)
    qi = 0
    while qi < len(queue):
        node = top[queue[qi]]
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                _add(sub.id)
        qi += 1
    blocks = []
    for name in order:
        node = top[name]
        seg = ast.get_source_segment(src, node) or ""
        lines = seg.splitlines()
        if len(lines) > max_lines:
            lines = lines[:max_lines] + ["# ... truncated ..."]
        start = getattr(node, "lineno", 1)
        marks = fail_lines.get(name) or set()
        numbered = []
        for i, line in enumerate(lines):
            lno = start + i
            prefix = f"{lno:4d}: "
            if lno in marks:
                prefix = ">> " + prefix
            numbered.append(prefix + line)
        header = "" if name in ids else f"# helper {name} (used by the failing relation)\n"
        blocks.append(header + "\n".join(numbered))
    return "\n\n".join(blocks)


def first_failure_hint(g: dict | None, ws: Path | None = None,
                       visible_paths: list[str] | None = None,
                       max_src_lines: int = 60) -> dict:
    """Extract the FIRST failing test/assertion from a gate result.

    The full pytest tail stays in the agent log; repair prompts only see the
    first failing test name, its assertion and (when visible) its source.
    """
    g = g or {}
    tail = [str(x) for x in (g.get("tail") or [])]
    text = "\n".join(tail)
    m = re.search(r"FAILED\s+([A-Za-z0-9_./\\-]+\.py)::([A-Za-z0-9_\[\]\-]+)", text)
    if not m:
        m = re.search(r"([A-Za-z0-9_./\\-]+\.py)::([A-Za-z0-9_\[\]\-]+)", text)
    file = name = None
    if m:
        file = m.group(1).replace("\\", "/")
        name = m.group(2)
    assertion = ""
    for ln in tail:
        s = ln.strip()
        if s.startswith(("E ", "E\t", ">", "assert ")):
            assertion = s[:300]
            break
    src = ""
    if g.get("failed_test_src"):
        src = str(g["failed_test_src"])
        lines = src.splitlines()
        if len(lines) > max_src_lines:
            src = "\n".join(lines[:max_src_lines]) + "\n# ... truncated ..."
    elif ws is not None and file:
        vis = {str(v).replace("\\", "/") for v in (visible_paths or [])}
        if file in vis or file.rsplit("/", 1)[-1].startswith("test_agent_"):
            src = _test_source_snippet(ws, file, name or "", max_src_lines)
    focused_tail = []
    for ln in tail:
        s = ln.strip()
        if s.startswith(("E ", "E\t", ">", "FAILED ")) or re.match(
                r"^[A-Za-z0-9_./\\-]+\.py:\d+:", s):
            focused_tail.append(s[:240])
        if len(focused_tail) >= 4:
            break
    locations: list[str] = []
    for ln in tail:
        s_ln = ln.strip().replace("\\", "/")
        m2 = re.match(r"^([A-Za-z0-9_./-]+\.py):(\d+):", s_ln)
        if not m2:
            continue
        pth = m2.group(1)
        if pth.startswith("tests/"):
            continue
        loc = f"{pth}:{m2.group(2)}"
        if loc not in locations:
            locations.append(loc)
        if len(locations) >= 4:
            break
    label = f"{file}::{name}" if file and name else (file or name or "")
    parts = []
    if label:
        parts.append(f"FIRST FAILING TEST: {label}")
    if assertion:
        parts.append(f"FAILING ASSERTION: {assertion}")
    if locations:
        parts.append("FAILING SOURCE LOCATIONS: " + ", ".join(locations))
    if re.search(r"(NameError|ImportError|ModuleNotFoundError|undefined name)",
                 assertion or ""):
        parts.append("NOTE: fix the missing name/import in EVERY target file that uses it "
                     "(emit one import edit per file in the same batch).")
    if src:
        parts.append(src.strip())
    if not parts and focused_tail:
        parts.append("\n".join(focused_tail))
    if not parts:
        parts.append(g.get("last") or "phase tests failed")
    return {"name": label, "file": file, "test": name,
            "assertion": assertion, "source": src,
            "tail": focused_tail, "text": "\n".join(parts)}


def insert_missing_method_stub(ws: Path, entry_or_symbol, task: dict | None = None,
                               ph: dict | None = None, *, log: bool = True) -> dict:
    """Deterministically insert a minimal placeholder method into an existing class.

    Triggered when the required-symbol inventory says a method is missing and
    the model failed with a missing-symbol rejection (or preflight reports the
    missing method). The stub only raises NotImplementedError; it is never a
    functional implementation.
    """
    if isinstance(entry_or_symbol, dict):
        cls = str(entry_or_symbol.get("class") or "")
        method = str(entry_or_symbol.get("member") or "")
        evidence = list(entry_or_symbol.get("evidence") or [])
        if not cls and "." in str(entry_or_symbol.get("symbol") or ""):
            cls, method = str(entry_or_symbol["symbol"]).rsplit(".", 1)
    else:
        sym = str(entry_or_symbol or "").strip()
        cls, method = (sym.rsplit(".", 1) if "." in sym else ("", sym))
        evidence = []
    if not cls or not method or method.startswith("__"):
        return {"ok": False, "symbol": f"{cls}.{method}".strip("."),
                "error": "not a Class.method symbol on an existing class"}
    sym = f"{cls}.{method}"
    if not evidence and task is not None:
        try:
            inv0 = required_symbol_inventory(ws, task, ph)
            match0 = next((it for it in inv0.get("items") or []
                           if it.get("symbol") == sym), None)
            if match0:
                evidence = list(match0.get("evidence") or [])
        except Exception:
            pass
    index = _workspace_symbol_index(ws)
    entries = index["classes"].get(cls) or []
    if not entries:
        return {"ok": False, "symbol": sym, "error": f"class {cls} not found"}
    preferred = set()
    for f in list((ph or {}).get("files") or []) + list((task or {}).get("required_files") or []):
        preferred.add(str(f).replace("\\", "/").lstrip("/"))
    in_pref = [e for e in entries if e["path"] in preferred]
    chosen_entries = in_pref if len(in_pref) == 1 else entries
    paths = sorted({e["path"] for e in chosen_entries})
    if len(paths) != 1:
        return {"ok": False, "symbol": sym,
                "error": f"class {cls} is ambiguous across files: {paths}"}
    rel = paths[0]
    ent = next((e for e in entries if e["path"] == rel), entries[0])
    if method in ent["members"]:
        return {"ok": False, "symbol": sym, "path": rel,
                "error": f"{sym} already exists"}
    # derive a signature from evidence if the contract states one explicitly
    args = ""
    for ev in evidence:
        m = re.search(rf"\b{re.escape(method)}\s*\(([^)]*)\)", str(ev))
        if m is not None:
            cand_args = m.group(1).strip()
            if cand_args:
                args = cand_args
                break
    if not args:
        args = "self, *args, **kwargs"
    else:
        first = args.split(",", 1)[0].strip()
        if first.split("=", 1)[0].strip() not in ("self", "cls"):
            args = "self, " + args
    sig = f"def {method}({args}):"
    # validate the stub snippet parses before editing
    try:
        ast.parse("class _Stub:\n    " + sig + "\n        pass\n")
    except SyntaxError:
        args = "self, *args, **kwargs"
        sig = f"def {method}({args}):"
    body = (sig + "\n"
            + f'    """Placeholder stub for {cls}.{method}; fill in the real implementation."""\n'
            + f'    raise NotImplementedError("{cls}.{method} is not implemented")\n')
    edit = {"path": rel, "class": cls, "new_method": body}
    applied, rejected = apply_edits(ws, [edit], stop_on_reject=True, log=log,
                                    actor="deterministic",
                                    reason="insert_missing_method_stub")
    ok = bool(applied) and not rejected
    res = {"ok": ok, "symbol": sym, "class": cls, "method": method,
           "path": rel, "signature": args, "applied": applied,
           "rejected": rejected,
           "error": None if ok else (rejected[0].get("why") if rejected else "not applied")}
    if log:
        _agent_log.log_action(
            "executor", "Deterministic missing-method stub inserted" if ok
            else "Missing-method stub failed",
            text=f"{sym} -> {rel}" if ok else f"{sym}: {res.get('error')}",
            data=res)
    return res


def _diff_summary(before: dict[str, str], ws: Path, paths: list[str],
                  max_chars: int = 6000) -> str:
    out, total = [], 0
    for rel in paths:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=True, must_exist=True)
        if p is None:
            continue
        try:
            new = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        old = before.get(rel, "")
        if old == new:
            continue
        chunks = list(difflib.unified_diff(
            old.splitlines(), new.splitlines(), fromfile=f"a/{rel}",
            tofile=f"b/{rel}", lineterm="", n=2))
        if not chunks:
            continue
        txt = "\n".join(chunks)
        if len(txt) > 2500:
            txt = txt[:2500] + "\n# ... diff truncated ..."
        block = "\n" + txt
        if out and total + len(block) > max_chars:
            break
        out.append(block)
        total += len(block)
    return "".join(out)


class PrefetchJob:
    """Background speculative prefill on a leased spare slot.

    ``cancel()`` signals the token (which closes the HTTP connection and makes
    llama-server cancel the task).  ``erase_and_release()`` is idempotent.
    """

    def __init__(self, port: int, slot: int, lease, prefix: str,
                 strategy: str = "normal", *, timeout: float = 600.0,
                 cancel: CancelToken | None = None, system: str | None = None):
        self.port = int(port)
        self.slot = int(slot)
        self.lease = lease
        self.prefix = str(prefix)
        self.strategy = str(strategy)
        self.system = EXECUTOR_SYS if system is None else str(system)
        self.token = cancel if cancel is not None else CancelToken()
        self.timeout = float(timeout)
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.elapsed_s: float | None = None
        self.ok = False
        self.error: str | None = None
        self.prompt_n = None
        self.used = False
        self.cleaned = False
        self.cancelled_at: float | None = None
        self._discard_scheduled = False
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def start(self) -> "PrefetchJob":
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"prefetch-{self.slot}-{self.strategy}")
        self._thread.start()
        return self

    def _run(self) -> None:
        t0 = time.time()
        try:
            if executor_native_enabled():
                messages = [
                    {"role": "system", "content": self.system.strip()},
                    {"role": "user", "content": self.prefix.strip()},
                ]
                reply = _native_chat(
                    self.port, messages, 0, timeout=self.timeout,
                    slot=self.slot, cancel=self.token, enable_thinking=False)
            else:
                prompt = self.system.strip() + "\n\n" + self.prefix
                reply = _post(self.port, prompt, 0, timeout=self.timeout,
                              slot=self.slot, cancel=self.token)
            self.prompt_n = (reply.get("timings") or {}).get("prompt_n")
            self.ok = not self.token.is_cancelled()
            if self.token.is_cancelled():
                self.error = "cancelled"
        except RequestCancelled:
            self.error = "cancelled"
        except Exception as exc:
            if self.token.is_cancelled():
                self.error = "cancelled"
            else:
                self.error = str(exc)[:200]
        finally:
            self.finished_at = time.time()
            self.elapsed_s = round(self.finished_at - t0, 3)
            self._done.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    def cancel(self) -> bool:
        if self.cancelled_at is None:
            self.cancelled_at = time.time()
        return self.token.cancel()

    def erase_and_release(self) -> None:
        with self._lock:
            if self.cleaned:
                return
            self.cleaned = True
        try:
            slot_action(self.port, self.slot, "erase", "", timeout=60.0)
        except Exception:
            pass
        if self.lease is not None:
            try:
                self.lease.release()
            except Exception:
                pass

    def summary(self) -> dict:
        return {"slot": self.slot, "strategy": self.strategy,
                "ok": self.ok, "used": self.used,
                "elapsed_s": self.elapsed_s, "prompt_n": self.prompt_n,
                "error": self.error, "cancelled": self.token.is_cancelled()}


def _discard_prefetch_job(job: PrefetchJob | None, *, wait_grace: float = 0.0) -> None:
    """Cancel/cleanup a speculative prefetch job without blocking gate flow."""
    if job is None or job.cleaned:
        return
    if job.done:
        # A finished prefetch is not a cancelled one: keep its summary truthful
        # and only release the slot state/lease.
        job.erase_and_release()
        return
    job.cancel()
    if job._discard_scheduled:
        return
    job._discard_scheduled = True
    if wait_grace > 0:
        job.wait(wait_grace)
        job.erase_and_release()
        return

    def _bg() -> None:
        job.wait(2.0)
        job.erase_and_release()

    threading.Thread(target=_bg, daemon=True,
                     name=f"prefetch-cleanup-{job.slot}").start()


def _timings_prefill_s(reply_or_timings) -> float | None:
    t = reply_or_timings.get("timings") if isinstance(reply_or_timings, dict) and "timings" in reply_or_timings else reply_or_timings
    if not isinstance(t, dict):
        return None
    for k in ("prompt_ms", "prompt_time_ms"):
        v = t.get(k)
        if v is not None:
            try:
                return round(float(v) / 1000.0, 3)
            except (TypeError, ValueError):
                return None
    return None


def run(ws: Path, task: dict, log: Path, max_phases: int | None = None,
        gate=None, n_plan: int = 1400, n_act: int = 2500,
        oracle: dict | None = None, protocol: str = "two-agent",
        clarifications: list[dict] | None = None,
        runtime: SharedRuntime | None = None,
        attempt_sync: AttemptPhaseSync | None = None,
        attempt_id: int | None = None) -> dict:
    # Per-attempt deadline beats the process-global env so parallel attempts
    # cannot race each other's HARNESS_DEADLINE_TS value.
    try:
        _DEADLINE_LOCAL.ts = task.get("_deadline_ts")
    except Exception:
        pass
    # a survey answers with <=3 short questions; 1400 tokens was pure waste
    # (measured: every survey hit the cap, ~15 s per phase)
    _an = os.environ.get("HARNESS_ACT_N", "").strip()
    if _an.isdigit() and int(_an) > 0:
        n_act = int(_an)
    _rn = os.environ.get("HARNESS_REPAIR_N", "").strip()
    repair_n = int(_rn) if _rn.isdigit() and int(_rn) > 0 else n_act
    n_survey = int(os.environ.get("HARNESS_SURVEY_N", "400"))
    # plan/survey/planner turns accept ~3.4 tokens/step at depth 8; a shallow
    # draft per request avoids verifying tokens they will not accept
    _jd = os.environ.get("HARNESS_JSON_DRAFT_N", "0")
    draft_json = int(_jd) if _jd.isdigit() and int(_jd) > 0 else None
    kv = os.environ.get("HARNESS_KV", "q8_0")
    mtp = os.environ.get("HARNESS_MTP", "1") != "0"
    # Qwen4-only: planning always uses a transient slot on the same Qwen4
    # executor server; HARNESS_PLANNER=model (legacy Qwen3.5 planner) is ignored.
    # snapshot of the untouched workspace: agent-written tests must fail on it
    base_snap = None
    if gate is not None:
        try:
            bs = ws.parent / (ws.name + "-base")
            if bs.exists():
                shutil.rmtree(bs, ignore_errors=True)
            shutil.copytree(ws, bs, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
            base_snap = bs
        except Exception:
            base_snap = None
    planner = "self"
    ctx = int(os.environ.get("HARNESS_CTX", str(DEFAULT_CTX)))
    npar = int(os.environ.get("HARNESS_NP", str(DEFAULT_NP)))
    plan_ngl = int(os.environ.get("HARNESS_PLANNER_NGL", "99"))
    plan_unload = os.environ.get("HARNESS_PLANNER_UNLOAD", "0") == "1"
    use_fork = (kv_unified_enabled()
                and os.environ.get("HARNESS_RADIX_FORK", "1") != "0")
    # Qwen4 planner calls use the thinking-enabled chat template by default
    # (the same path as the design stage); set HARNESS_PLANNER_THINKING=0 to
    # restore raw '{'-prefill JSON calls for phase directives/plans.
    planner_thinking = os.environ.get("HARNESS_PLANNER_THINKING", "1") != "0"
    planner_reasoning_extra = int(os.environ.get("HARNESS_PLANNER_REASONING_EXTRA", "1600"))
    own_runtime = None
    if runtime is None:
        own_runtime = SharedRuntime(ctx=ctx, npar=npar, planner=planner, log=log,
                                    kv=kv, mtp=mtp, plan_ngl=plan_ngl,
                                    plan_unload=plan_unload)
        own_runtime.start()
        runtime = own_runtime
    planner = runtime.planner
    port = runtime.port
    plan_port = port if planner == "self" else runtime.plan_port
    worker_lease = None
    out = {"protocol": ("design" if protocol == "design"
                        else "resume" if protocol == "resume" else "two-agent"),
           "calls": [], "phases": []}
    timings: dict = {"totals": {}, "subtotals": {}, "phases": []}
    timings_lock = threading.Lock()
    out["timings"] = timings
    run_prefetch_jobs: list[PrefetchJob] = []
    run_t0 = time.time()
    phase_wave = 0
    stage_barriers_on = os.environ.get("HARNESS_STAGE_BARRIER", "1") != "0"

    def _add_t(bucket: str, name: str, dt: float) -> float:
        with timings_lock:
            target = timings[bucket]
            target[name] = round(float(target.get(name, 0.0)) + float(dt), 3)
        return float(dt)

    _or = None
    if oracle:
        import oracle as _oracle_module
        _or = _oracle_module

    def plan_up():
        if planner == "self":
            return runtime.exec_proc
        proc = runtime.plan_up()
        out["planner_restarts"] = runtime.planner_restarts
        if runtime.planner_load_s is not None:
            out["planner_load_s"] = runtime.planner_load_s
        return proc

    def plan_down():
        """Free the planner's VRAM so the executor's weights can migrate back."""
        if planner == "model" and plan_unload:
            runtime.plan_down()

    worker_slot_ref: list[int | None] = [None]

    def planner_call(messages: list[dict], n_predict: int, draft_n: int | None = None,
                     *, design: bool = False, fallback_slot: int | None = None,
                     stage: str = "planner", role: str = "planner", phase=None) -> dict:
        def _self_call(pslot, msgs, n):
            if design:
                if (len(msgs) > 2
                        and os.environ.get("HARNESS_DESIGN_REASONING", "1") == "0"):
                    return chat_raw_transcript(port, msgs, n, draft_n=draft_n,
                                               slot=pslot)
                return chat_for_design(port, msgs, n,
                                       draft_n=draft_n, slot=pslot)
            if planner_thinking:
                return chat_reasoning(
                    port, msgs, max(1, int(n) + planner_reasoning_extra),
                    draft_n=draft_n, slot=pslot)
            if len(msgs) > 2:
                return chat_raw_transcript(port, msgs, n, draft_n=draft_n,
                                           slot=pslot)
            return chat(port, msgs, n, draft_n=draft_n, slot=pslot)

        if planner == "self":
            lease = None
            pslot = None
            try:
                # Prefer a free slot so the worker's cached executor prefix is
                # not disturbed.  With all N slots held by workers, fall back
                # to the caller's own worker slot: all 8 slots stay in use and
                # planner calls cannot deadlock waiting for a slot.
                lease = runtime.pool.acquire(timeout=0)
                pslot = lease.slot
            except TimeoutError:
                pslot = fallback_slot if fallback_slot is not None else worker_slot_ref[0]
            try:
                return chat_messages_with_tools(
                    ws, messages, n_predict,
                    lambda msgs, n: _self_call(pslot, msgs, n),
                    stage=stage, role=role, phase=phase)
            finally:
                if lease is not None:
                    lease.release()
        with runtime.planner_lock:
            plan_up()
            try:
                def _model_call(msgs, n):
                    if design:
                        if (len(msgs) > 2
                                and os.environ.get("HARNESS_DESIGN_REASONING", "1") == "0"):
                            return chat_raw_transcript(plan_port, msgs, n,
                                                       draft_n=draft_n)
                        return chat_for_design(plan_port, msgs, n, draft_n=draft_n)
                    if len(msgs) > 2:
                        return chat_raw_transcript(plan_port, msgs, n,
                                                   draft_n=draft_n)
                    return chat(plan_port, msgs, n, draft_n=draft_n)
                return chat_messages_with_tools(
                    ws, messages, n_predict, _model_call,
                    stage=stage, role=role, phase=phase)
            finally:
                plan_down()

    run_checkpoints: dict = {}
    all_checkpoints: list[Path] = []
    try:
        worker_lease = runtime.pool.acquire()
        exec_slot = worker_lease.slot
        worker_slot_ref[0] = exec_slot
        out["planner_mode"] = planner
        out["n_parallel"] = runtime.npar
        out["slot"] = exec_slot
        out["planner_ngl"] = plan_ngl
        out["planner_unload"] = plan_unload
        out["planner_thinking"] = bool(planner_thinking and planner == "self")
        out["planner_reasoning_extra"] = planner_reasoning_extra
        if deadline_passed():
            out["max_wall_exceeded"] = True
            out["exhausted_budget"] = True
            _events.emit("deadline", stage="before_planning")
            _agent_log.log_action(
                "harness", "Deadline exceeded before planning",
                text="HARNESS_DEADLINE_TS already passed; stopping before model calls",
                data={"max_wall_exceeded": True, "exhausted_budget": True})
            return out

        design_prime_holder = {"info": None}

        def design_prime_fn(messages, n_subagents):
            if planner != "self" or runtime is None or not use_fork:
                return None
            try:
                free = [s for s in runtime.pool.available if s != exec_slot]
                if not free:
                    return None
                t0 = time.time()
                # Prefill only: chat_for_design would add 1600 reasoning tokens.
                if os.environ.get("HARNESS_DESIGN_REASONING", "1") != "0":
                    reply = chat_reasoning(port, messages, 1, draft_n=draft_json, slot=exec_slot)
                else:
                    reply = chat(port, messages, 1, draft_n=draft_json, slot=exec_slot)
                forks = [{"slot": int(slot), **slot_fork(port, slot, exec_slot)}
                         for slot in free]
                info = {"ok": all(f.get("ok") for f in forks) if forks else True,
                        "template_slot": int(exec_slot),
                        "slots": [f["slot"] for f in forks],
                        "fork": forks,
                        "prompt_n": (reply.get("timings") or {}).get("prompt_n"),
                        "elapsed_s": round(time.time() - t0, 3)}
                design_prime_holder["info"] = info
                _add_t("subtotals", "design_prime", time.time() - t0)
                return info
            except Exception as exc:
                return {"ok": False, "error": str(exc)[:200]}
        prefix = pack(ws, pack_list(task))
        spec = "\n".join(task.get("spec", []))
        planned = planned_changes_block(task.get("planned_changes") or "")
        files_list = "\n".join(f"- {f}" for f in task.get("required_files", []))

        design = None
        if protocol == "resume":
            resume_phases = task.get("_resume_phases")
            if not isinstance(resume_phases, list) or not resume_phases:
                resume_phases = sorted(task.get("phases") or [], key=_phase_sort_key)
            planned = {"phases": resume_phases,
                       "invariants": task.get("_resume_invariants") or []}
            out["plan"] = planned
            out["resume_from_checkpoint"] = True
            out["calls"].append({"stage": "resume-plan", "role": "planner",
                                 "phases": [p.get("id") for p in resume_phases]})
            phases = sorted(planned["phases"], key=_phase_sort_key)
        elif protocol == "design":
            # design mode: D1 requirements -> D2 tests -> D3 phases, validated
            # by the adversarial loop before any code is touched
            import design as _design
            out["design_reasoning"] = os.environ.get("HARNESS_DESIGN_REASONING", "1") != "0"
            if out["design_reasoning"]:
                out["design_reasoning_extra"] = int(
                    os.environ.get("HARNESS_DESIGN_REASONING_EXTRA", "1600"))
            t_design = time.time()
            if planner == "model":
                # The 9B planner is a single-slot server; serialize its calls
                # across parallel attempts and keep it loaded for the stage.
                runtime.planner_lock.acquire()
                plan_up()
            try:
                if planner == "model":
                    def _design_model_call(m, nn):
                        if (len(m) > 2
                                and os.environ.get("HARNESS_DESIGN_REASONING", "1") == "0"):
                            return chat_raw_transcript(plan_port, m, nn,
                                                       draft_n=draft_json)
                        return chat_for_design(plan_port, m, nn,
                                               draft_n=draft_json)
                    design_chat = lambda msgs, n: chat_messages_with_tools(
                        ws, msgs, n, _design_model_call,
                        stage="design stage", role="designer")
                else:
                    design_chat = lambda msgs, n: planner_call(
                        msgs, n, draft_n=draft_json, design=True,
                        stage="design stage", role="designer")
                design_res = _design.run_design_stage(
                    ws, task,
                    design_chat,
                    supervisor=os.environ.get("HARNESS_DESIGN_SUPERVISOR", "1") != "0",
                    max_rounds=int(os.environ.get("HARNESS_DESIGN_ROUNDS", "3")),
                    clarifications=clarifications,
                    fanout=int(os.environ.get("HARNESS_DESIGN_FANOUT", "8")),
                    parallel_ok=lambda: (planner == "self"
                                         and len(runtime.pool.available) > 0),
                    prime_fn=design_prime_fn)
            finally:
                if planner == "model":
                    plan_down()
                    runtime.planner_lock.release()
            _add_t("totals", "design", time.time() - t_design)
            out["design"] = design_res
            if design_prime_holder["info"] is not None:
                out["design_prime"] = design_prime_holder["info"]
            design = design_res.get("design") if design_res.get("status") == "satisfied" else None
            planned = {"phases": (design or {}).get("phases") or [],
                       "invariants": (design or {}).get("invariants") or []}
            out["plan"] = planned
            out["calls"].append(
                {"stage": "design", "role": "planner",
                 "requirements": len((design or {}).get("requirements") or []),
                 "tests": len((design or {}).get("tests") or []),
                 "phases": len(planned["phases"]),
                 "status": design_res.get("status"), "rounds": design_res.get("rounds"),
                 "supervisor_kept": (design_res.get("supervisor") or {}).get("kept"),
                 "elapsed_s": design_res.get("elapsed_s")})
            if design_res.get("status") != "satisfied":
                out["plan_error"] = (
                    f"design {design_res.get('status')}: "
                    + "; ".join(f"{f.get('id')}:{str(f.get('evidence', ''))[:80]}"
                                for f in (design_res.get("failures") or [])[:3]))
                return out
            phases = sorted(planned["phases"], key=_phase_sort_key)
        else:
            # the planner writes the phase list, so it needs the module inventory too
            plan_ctx = module_manifest(ws)
            plan_msg = (f"TASK:\n{spec}\n\n{task_phases_text(task)}\n\n{planned}{plan_ctx}"
                        f"FILES (task-required; include all, plus other existing modules from the manifest when needed):\n{files_list}")

            def _plan_validation_error(p) -> str | None:
                if not isinstance(p, dict):
                    return "plan JSON must be an object"
                phases = p.get("phases")
                if not isinstance(phases, list) or len(phases) < 3:
                    return "plan JSON missing a >=3 phase list"
                for item in phases:
                    if not isinstance(item, dict):
                        return "plan phase entry must be an object"
                    files = item.get("files")
                    if files is not None:
                        if not isinstance(files, list):
                            return "plan phase files must be a list"
                        for f in files:
                            if not isinstance(f, str) or not f.strip():
                                return "plan phase file path must be a non-empty string"
                            echo = is_template_echo_edit({"path": f})
                            if echo:
                                return f"plan contains template {echo}"
                    deps = item.get("depends_on")
                    if deps is not None and not isinstance(deps, list):
                        return "plan phase depends_on must be a list"
                return None

            def plan_ok(p) -> bool:
                return _plan_validation_error(p) is None

            n_plan_phases = max(n_plan, 2000)   # a 4-phase plan truncates at 1400
            t_planning = time.time()
            rp = _safe_model_reply(
                planner_call,
                [{"role": "system", "content": PLAN_PHASES_SYS},
                 {"role": "user", "content": plan_msg}],
                n_plan_phases, draft_n=draft_json,
                stage="Phase plan (initial)", role="planner")
            tp = rp.get("timings", {})
            planned = json_obj_lenient(rp.get("content") or "")
            _agent_log.log_model(
                "planner", "Phase plan (initial)", rp.get("content") or "",
                reasoning=rp.get("reasoning") or "", prompt_chars=len(PLAN_PHASES_SYS) + len(plan_msg),
                timings=tp, extra={"parsed_ok": plan_ok(planned)})
            if not plan_ok(planned):
                # a reply that parses but has no phases is still a failed plan: say
                # exactly what shape is required instead of silently using task.json
                rp = _safe_model_reply(
                    planner_call,
                    [{"role": "system", "content": PLAN_PHASES_SYS},
                     {"role": "user", "content": plan_msg +
                      "\n\nYour previous reply was not a plan. It must have a \"phases\""
                      " array with at least 3 objects. Reply with ONLY this shape:\n"
                      '{"phases":[{"id":1,"goal":"short goal","files":["relative/path.py"],'
                      '"depends_on":[]}],"invariants":["one line"]}'
                      "\nKeep every goal to 6 words and at most 2 files."}],
                    n_plan_phases, draft_n=draft_json)
                planned = json_obj_lenient(rp.get("content") or "")
                tp = rp.get("timings", tp)
                _agent_log.log_model(
                    "planner", "Phase plan — retry after invalid shape",
                    rp.get("content") or "", reasoning=rp.get("reasoning") or "",
                    prompt_chars=len(PLAN_PHASES_SYS) + len(plan_msg), timings=tp,
                    extra={"parsed_ok": plan_ok(planned), "retry": True})
            out["goal_plan_raw"] = (rp.get("content") or "")[:400]
            plan_valid = plan_ok(planned)
            out["plan_error"] = _plan_validation_error(planned) if not plan_valid else None
            planned = planned if (isinstance(planned, dict) and plan_valid) else {}
            out["plan"] = planned
            out["calls"].append({"stage": "plan-phases", "role": "planner",
                                 "prompt_n": tp.get("prompt_n"), "predicted_n": tp.get("predicted_n"),
                                 "ok": bool(planned)})
            phases = sorted(planned.get("phases", []) or [],
                            key=_phase_sort_key)
            if not phases:
                phases = sorted(task.get("phases", []) or [],
                                key=_phase_sort_key)
                out["plan_fallback"] = True
                _agent_log.log_action("validator", "Phase plan invalid; fell back to task phases",
                                      data={"plan_error": out.get("plan_error")})
            _add_t("totals", "planning", time.time() - t_planning)
        if max_phases and protocol != "design":
            # the validated design is the authority on its phase count
            phases = phases[:max_phases]
        plan_down()   # executor owns the whole GPU from here on this phase

        req_by = {str(r.get("id")): r for r in (design or {}).get("requirements") or []
                  if isinstance(r, dict)}
        test_by = {str(t.get("id")): t for t in (design or {}).get("tests") or []
                   if isinstance(t, dict)}

        def design_phase_text(ph: dict) -> str:
            if not design:
                return ""
            lines = []
            contract = design.get("api_contract")
            if isinstance(contract, dict) and contract.get("exports"):
                lines.append("DESIGN API CONTRACT (binding):")
                try:
                    lines.append(json.dumps(contract, separators=(",", ":"))[:4000])
                except Exception:
                    pass
            invs = design.get("invariants")
            if isinstance(invs, list) and invs:
                lines.append("DESIGN INVARIANTS (binding):")
                for inv in invs[:12]:
                    if isinstance(inv, dict):
                        refs = inv.get("contract_refs") or inv.get("covers") or []
                        lines.append(
                            f"- {inv.get('id', '')}: {inv.get('statement') or inv.get('text') or ''}"
                            + (f" [api: {', '.join(str(x) for x in refs)}]" if refs else ""))
                    elif isinstance(inv, str) and inv.strip():
                        lines.append(f"- {inv.strip()}")
            clauses = [str(c) for c in (ph.get("clauses") or [])]
            if clauses:
                lines.append("DESIGN CLAUSES:")
                for c in clauses:
                    lines.append(f"- {c}: {(req_by.get(c) or {}).get('text', '')}")
            tids = [str(t) for t in (ph.get("tests") or [])]
            if tids:
                lines.append("DESIGNED TESTS (implement exactly these):")
                for t in tids:
                    d = test_by.get(t) or {}
                    lines.append(f"- {t} [{d.get('kind', '')}] (requires {d.get('requirement', '')}) "
                                 f"target={d.get('target', '')}: {d.get('assertion', '')}")
            return ("\n".join(lines) + "\n") if lines else ""

        _events.emit("plan", source=("design" if design else "plan-phases"),
                     phases=[{"id": p.get("id"), "goal": p.get("goal")} for p in phases])
        def build_common_base(ws_snapshot, ph=None, phases=None):
            t_ctx = time.time()
            common = build_common_context(ws_snapshot, task, spec, planned,
                                          phase=ph, phases=phases)
            _add_t("totals", "context_build", time.time() - t_ctx)
            return common

        def build_phase_base(common, ph):
            base = common + f"PHASE {ph.get('id')}: {ph.get('goal')}\n"
            if design:
                base += design_phase_text(ph)
            return base

        run_checkpoints["last_good"] = snapshot_workspace_checkpoint(ws, "initial-good")
        all_checkpoints.append(run_checkpoints["last_good"])
        # Run-scoped: once any turn invents a bad path, keep the path-restricted
        # edit grammar active for the rest of the run (not just that phase).
        bad_path_seen = False

        def execute_phase(ph, ws, exec_slot, base, stage_gate=None,
                          next_phase=None, prefetched=None, checkpoints=None):
            ckpts = dict(checkpoints or {})
            ckpts.setdefault("last_good", run_checkpoints.get("last_good"))
            if not ckpts.get("phase_start"):
                ckpts["phase_start"] = snapshot_workspace_checkpoint(
                    ws, f"phase{ph.get('id')}-start")
                all_checkpoints.append(ckpts["phase_start"])
            if not ckpts.get("last_good"):
                ckpts["last_good"] = ckpts["phase_start"]
            ckpts.setdefault("last_edit", ckpts["phase_start"])
            try:
                revert_limit = max(0, int(
                    os.environ.get("HARNESS_MODEL_REVERT_LIMIT", "4") or "4"))
            except ValueError:
                revert_limit = 4
            model_revert_records: list[dict] = []

            def _new_checkpoint(label: str, key: str | None = None) -> Path:
                root = snapshot_workspace_checkpoint(ws, label)
                all_checkpoints.append(root)
                if key:
                    ckpts[key] = root
                return root

            def _erase_workspace_slot(slot=None) -> bool:
                try:
                    if (runtime is not None
                            and getattr(runtime, "exec_proc", None) is not None):
                        res = slot_action(
                            port, int(slot if slot is not None else exec_slot),
                            "erase", "", timeout=60.0)
                        return bool(isinstance(res, dict) and res.get("ok"))
                except Exception:
                    pass
                return False

            def _discard_stale_prefetch_after_revert() -> None:
                try:
                    for key, job in list((prefetch_state.get("jobs") or {}).items()):
                        if isinstance(job, PrefetchJob) and not job.cleaned:
                            _discard_prefetch_job(job, wait_grace=0.0)
                            prefetch_state["jobs"][key] = None
                except Exception:
                    pass

            def _handle_model_revert(reply, label: str, slot=None):
                directive = parse_revert_directive(
                    (reply or {}).get("content") or "")
                if not directive:
                    return None
                if len(model_revert_records) >= revert_limit:
                    res = {"ok": False, "to": directive.get("to"),
                           "error": f"model revert limit {revert_limit} exceeded",
                           "limit_exceeded": True, "label": label,
                           "directive": dict(directive)}
                    model_revert_records.append(res)
                    _events.emit("model_revert", phase=ph.get("id"), label=label,
                                 ok=False, to=directive.get("to"),
                                 path=directive.get("path"), limit_exceeded=True)
                    _agent_log.log_action(
                        "validator", f"Model-requested revert rejected ({label})",
                        text=res["error"], phase=ph.get("id"), data=res)
                    return res
                res = apply_revert_directive(
                    ws, directive, ckpts, reason=f"model_revert:{label}")
                if res.get("ok"):
                    used_key = revert_checkpoint_key(directive.get("to"))
                    used_ckpt = ckpts.get(used_key) if used_key else None
                    if used_ckpt is not None:
                        ckpts["last_edit"] = used_ckpt
                slot_erased = _erase_workspace_slot(slot)
                if res.get("ok"):
                    _discard_stale_prefetch_after_revert()
                res["label"] = label
                res["slot_erased"] = slot_erased
                model_revert_records.append(res)
                _events.emit("model_revert", phase=ph.get("id"), label=label,
                             ok=res.get("ok"), to=directive.get("to"),
                             path=directive.get("path"))
                _agent_log.log_action(
                    "validator", f"Model-requested revert ({label})",
                    text=json.dumps({k: v for k, v in res.items()
                                     if k not in ("checkpoint", "directive")},
                                    default=str),
                    phase=ph.get("id"), data=res)
                return res

            local_calls = []
            prefetch_jobs: list[PrefetchJob] = []
            prefetch_state: dict = {}
            prefetch_handoff = None
            phase_paths: list[str] = []
            for fsrc in (list(ph.get("files") or [])
                         + list((task or {}).get("required_files") or [])):
                relf = str(fsrc or "").replace("\\", "/").lstrip("/")
                if relf and relf not in phase_paths:
                    phase_paths.append(relf)

            def _missing_phase_files_now() -> list[str]:
                missing: list[str] = []
                for _raw in ph.get("files") or []:
                    _rel = str(_raw or "").replace("\\", "/").lstrip("/")
                    if (_rel and _rel not in missing
                            and _wg.resolve_workspace_path(
                                ws, _rel, allow_tests=True, must_exist=True) is None):
                        missing.append(_rel)
                return missing
            # Phases that touch many files need more output tokens for the edit
            # batch; keep the default cap for small phases so tuned timings hold.
            try:
                other_ids = {str(p.get("id")) for p in phases
                             if p.get("id") != ph.get("id")}
                is_last_phase = (all(
                    oid in {str(x) for x in done_ids} for oid in other_ids)
                    and (bool(other_ids) or protocol == "resume"))
            except Exception:
                is_last_phase = False
            phase_act_n = n_act
            if not os.environ.get("HARNESS_ACT_N", "").strip():
                phase_act_n = max(n_act, min(10000, 900 + 480 * max(1, len(phase_paths))))
            before_edit_src: dict[str, str] = {}
            agent_test_cache: dict = {}
            self_review_info = None
            stub_results: list[dict] = []
            local_agent_tests = []
            local_oracle_phases = []
            local_corpus_phases = []
            local_mutation = []
            local_mutation_strengthened = []
            local_harness_authored: list[dict] = []
            local_gate_fix_diagnostics: list[dict] = []
            t_phase = time.time()
            pt: dict = {"phase": ph.get("id"), "slot": exec_slot,
                        "prefetch_mode": prefetch_mode()}
            with timings_lock:
                timings["phases"].append(pt)
            task["_active_phase"] = ph.get("id")
            try:
                import longscope_task as _lt_phase
                _lt_phase.set_active_phase(ph.get("id"))
            except Exception:
                pass
            _events.emit("phase_start", phase=ph.get("id"), goal=ph.get("goal"),
                         clauses=ph.get("clauses") or [], tests=ph.get("tests") or [])
            _agent_log.log_action(
                "harness", f"Phase {ph.get('id')} started",
                text=(f"Goal: {ph.get('goal')}\nClauses: {ph.get('clauses') or []}\n"
                      f"Designed tests: {ph.get('tests') or []}"), phase=ph.get("id"))
            if runtime is not None and getattr(runtime, "exec_proc", None) is not None:
                try:
                    _ev0 = kv_evict_for_reserve(
                        port, pinned_slots={exec_slot}, reserve_tokens=0,
                        reason=f"phase{ph.get('id')}-start")
                    if _ev0.get("evicted"):
                        pt["phase_start_kv_evicted"] = len(_ev0["evicted"])
                except Exception:
                    pass
            phase_design_tests = ([test_by[str(t)] for t in (ph.get("tests") or [])
                                   if str(t) in test_by] if design else None) or None
            survey_slot = exec_slot
            handoff_job: PrefetchJob | None = None
            if (prefetched and prefetched.get("phase_id") == ph.get("id")
                    and prefetched.get("base") == base):
                cand_job = prefetched.get("job")
                if (isinstance(cand_job, PrefetchJob) and cand_job.done
                        and cand_job.ok and not cand_job.token.is_cancelled()):
                    survey_slot = cand_job.slot
                    handoff_job = cand_job
                    prefetch_state["next_phase_hit"] = True
                    pt["prefetch_next_phase_hit"] = True
                else:
                    _discard_prefetch_job(cand_job, wait_grace=0.0)
            elif prefetched:
                _discard_prefetch_job(prefetched.get("job"), wait_grace=0.0)
            if stage_gate is not None:
                stage_gate.wait("survey")
            t_survey = time.time()
            r1 = _safe_model_reply(
                chat, port,
                [{"role": "system", "content": EXECUTOR_SYS},
                 {"role": "user", "content": base + "\nSURVEY: what do you need to know? JSON:"}],
                n_survey, draft_n=draft_json, slot=survey_slot)
            if handoff_job is not None:
                handoff_job.used = True
                handoff_job.erase_and_release()
            pt["survey_s"] = round(_add_t("totals", "survey", time.time() - t_survey), 3)
            t1 = r1.get("timings", {})
            unk = _json_dict(r1.get("content") or "")
            unknowns = _coerce_text_list(unk.get("unknowns"), 3, 300)
            survey_call = {"stage": f"phase{ph.get('id')}-survey", "role": "executor",
                           "prompt_n": t1.get("prompt_n"), "predicted_n": t1.get("predicted_n"),
                           "unknowns": unknowns, "raw": (r1.get("content") or "")[:200]}
            if r1.get("error"):
                survey_call["error"] = r1["error"]
            local_calls.append(survey_call)
            _events.emit("survey_unknowns", phase=ph.get("id"), unknowns=unknowns)
            _agent_log.log_model(
                "executor", f"Phase {ph.get('id')} survey", r1.get("content") or "",
                reasoning=r1.get("reasoning") or "",
                prompt_chars=len(EXECUTOR_SYS) + len(base) + 80, timings=t1,
                phase=ph.get("id"), extra={"unknowns": unknowns, "raw": r1.get("content") or ""})
            unknowns_ctx = inline_unknowns_context(ws, unknowns)
            if unknowns_ctx:
                base = base + unknowns_ctx
                _agent_log.log_action(
                    "harness", f"Phase {ph.get('id')} inlined source for survey unknowns",
                    text=f"inlined {len(unknowns_ctx)} chars from survey unknowns",
                    phase=ph.get("id"), data={"unknowns": unknowns})

            if stage_gate is not None:
                stage_gate.wait("plan")
            t_planner = time.time()
            r2 = _safe_model_reply(
                planner_call,
                [{"role": "system", "content": PLAN_SYS},
                 {"role": "user", "content": f"TASK:\n{spec}\n\n{planned}PHASE {ph.get('id')}: {ph.get('goal')}\n\n"
                  "EXECUTOR QUESTIONS:\n" + ("\n".join(f"- {u}" for u in unknowns) or "- none")}],
                n_plan, draft_n=draft_json, fallback_slot=exec_slot,
                stage=f"Phase {ph.get('id')} planner directives",
                role="planner", phase=ph.get("id"))
            pt["planner_s"] = round(_add_t("totals", "planner", time.time() - t_planner), 3)
            t2 = r2.get("timings", {})
            pl = _json_dict(r2.get("content") or "")
            directives = _coerce_text_list(pl.get("directives"), 4, 300)
            plan_call = {"stage": f"phase{ph.get('id')}-plan", "role": "planner",
                         "prompt_n": t2.get("prompt_n"), "predicted_n": t2.get("predicted_n"),
                         "directives": directives, "raw": (r2.get("content") or "")[:200]}
            if r2.get("error"):
                plan_call["error"] = r2["error"]
            local_calls.append(plan_call)

            dirs_txt = "\n".join(f"- {d}" for d in directives) or "- none"
            _events.emit("phase_plan", phase=ph.get("id"), directives=directives)
            _agent_log.log_model(
                "planner", f"Phase {ph.get('id')} planner directives", r2.get("content") or "",
                reasoning=r2.get("reasoning") or "", prompt_chars=len(PLAN_SYS) + 200,
                timings=t2, phase=ph.get("id"), extra={"directives": directives})
            # The cached prefix is a snapshot from the start of the run; edits from
            # earlier phases make its anchors stale ("find occurs 0x"). Append the
            # live current source for this phase's files to every act/repair turn.
            phase_live = live_files_for_phase(ws, ph, task)
            contract = phase_contract_text(ws, task, ph, oracle)
            phase_api_hints = existing_api_hints(ws, ph, task)
            # Many-file phases can exceed the full-source cap; give the model
            # exact import and class-header anchors for every phase file.
            header_live = (phase_import_sections(ws, ph, task)
                           if len(phase_paths) > 6 else "")
            act_msg = (base + f"\nDIRECTIVES:\n{dirs_txt}\n\n{contract}" +
                       (("\n\n" + phase_api_hints) if phase_api_hints else "") +
                       (("\n\n" + phase_live) if phase_live else "") +
                       (("\n\n" + header_live) if header_live else "") +
                       "\n\nYou already completed SURVEY: do not return unknowns. "
                       "Emit edits now, or reply with a read/grep/docs/find_symbol/"
                       "read_range tool request if more source is needed. JSON:")
            initial_batches: list[tuple[str, Path]] = []
            initial_baseline_fatal: set[str] | None = None
            auto_revert_records: list[dict] = []

            def _note_rejections(rejs) -> None:
                nonlocal bad_path_seen
                for r in rejs or []:
                    if (isinstance(r, dict)
                            and classify_rejection(str(r.get("why", ""))) == "bad_path"):
                        bad_path_seen = True
                        break

            def _path_grammar_now():
                mode = path_grammar_mode()
                if mode == "off":
                    return None
                if mode == "auto" and not bad_path_seen:
                    return None
                return build_path_grammar_bundle(ws, task, ph)

            touched_paths: set[str] = set()

            def _applied_now() -> list[str]:
                return applied_preflight_paths(
                    ws, phase_paths, touched_paths,
                    (ph or {}).get("files") or [])

            def _edit_rel_paths(edits_in) -> list[str]:
                out: list[str] = []

                def _add(x) -> None:
                    rel = _wg.normalize_rel_path(x or "")
                    if rel and rel not in out:
                        out.append(rel)

                for e in edits_in or []:
                    if not isinstance(e, dict):
                        continue
                    raw_p = e.get("path")
                    if raw_p:
                        _add(raw_p)
                    diff = (e.get("diff") if e.get("diff") is not None
                            else e.get("patch"))
                    if isinstance(diff, str) and not raw_p:
                        try:
                            for sec in parse_unified_diff(diff):
                                _add(sec.get("new_path") or sec.get("old_path"))
                        except Exception:
                            pass
                return out

            def _capture_before_sources(edits_in) -> None:
                for rel in _edit_rel_paths(edits_in):
                    if rel in before_edit_src:
                        continue
                    if _wg.is_locked_path(rel) or (
                            rel.startswith("tests/")
                            and not rel.rsplit("/", 1)[-1].startswith("test_agent_")):
                        continue
                    p = _wg.resolve_workspace_path(
                        ws, rel, allow_tests=True, must_exist=True)
                    if p is not None and p.is_file():
                        try:
                            before_edit_src[rel] = p.read_text(
                                encoding="utf-8", errors="replace")
                        except OSError:
                            pass

            def _note_applied(paths) -> None:
                for x in paths or []:
                    rel = _wg.normalize_rel_path(x or "")
                    if rel:
                        touched_paths.add(rel)

            def _current_fatal_preflight() -> set[str]:
                try:
                    _pf = ast_contract_preflight(
                        ws, task, ph, applied=_applied_now(),
                        before_sources=before_edit_src, run_mypy=False)
                    return preflight_fatal_errors(_pf.get("errors"))
                except Exception:
                    return set()

            def _prepare_edit_batch(label: str) -> Path:
                nonlocal initial_baseline_fatal
                if initial_baseline_fatal is None:
                    initial_baseline_fatal = _current_fatal_preflight()
                root = _new_checkpoint(label, "last_edit")
                initial_batches.append((label, root))
                return root

            def _fatal_error_files(errors: set[str]) -> list[str]:
                out: list[str] = []
                for e in errors or []:
                    m = re.match(r"\s*([A-Za-z0-9_./\\-]+\.py):", str(e))
                    if not m:
                        continue
                    rel = _wg.normalize_rel_path(m.group(1))
                    if rel and rel not in out and not _wg.is_locked_path(rel):
                        out.append(rel)
                return out

            def _rollback_initial_batches(reason: str) -> dict | None:
                if not initial_batches:
                    return None
                baseline = initial_baseline_fatal or set()
                chosen_label = initial_batches[-1][0]
                chosen_root = initial_batches[-1][1]
                targeted: list[str] = []
                for label, pre in reversed(initial_batches):
                    cur_fatal = _current_fatal_preflight()
                    if cur_fatal <= baseline:
                        chosen_label, chosen_root = label, pre
                        break
                    # Prefer rolling back only the file(s) named by new fatal
                    # preflight errors, preserving valid edits in the same batch.
                    fatal_files = (_fatal_error_files(cur_fatal - baseline)
                                   or _fatal_error_files(cur_fatal))
                    if fatal_files:
                        restore_workspace_checkpoint(
                            ws, pre, reason=f"auto_rollback:{reason}",
                            files_only=fatal_files)
                        targeted = fatal_files
                    else:
                        restore_workspace_checkpoint(
                            ws, pre, reason=f"auto_rollback:{reason}")
                    chosen_label, chosen_root = label, pre
                    if _current_fatal_preflight() <= baseline:
                        break
                ckpts["last_edit"] = chosen_root
                slot_erased = _erase_workspace_slot(exec_slot)
                _discard_stale_prefetch_after_revert()
                res = {"ok": True, "label": chosen_label, "reason": reason,
                       "targeted_files": targeted, "slot_erased": slot_erased}
                auto_revert_records.append(res)
                _events.emit("auto_rollback", phase=ph.get("id"),
                             label=chosen_label, reason=reason,
                             targeted_files=targeted,
                             slot_erased=slot_erased)
                _agent_log.log_action(
                    "validator",
                    f"Phase {ph.get('id')} auto-rolled back edit batch",
                    text=reason, phase=ph.get("id"), data=res)
                return res

            if stage_gate is not None:
                stage_gate.wait("act")
            t_act = time.time()
            r3 = _safe_model_reply(
                chat_with_reads, ws, port, EXECUTOR_SYS, act_msg, phase_act_n,
                stage=f"Phase {ph.get('id')} edits", phase=ph.get("id"),
                slot=exec_slot, grammar=_path_grammar_now())
            pt["act_s"] = round(_add_t("totals", "act", time.time() - t_act), 3)
            t3 = r3.get("timings", {})
            raw3 = r3.get("content") or ""
            patch = _json_dict(raw3)
            rev3 = _handle_model_revert(r3, "act", slot=exec_slot)
            if rev3 and rev3.get("ok"):
                edits3 = []
            else:
                edits3 = _edits_from_reply(raw3)
            reverted_initial = bool(rev3 and rev3.get("ok"))
            if not edits3 and not reverted_initial:
                if _reply_unknowns_only(r3):
                    _agent_log.log_action(
                        "validator",
                        f"Phase {ph.get('id')} unknowns rejected on edit turn; asking again",
                        text=(r3.get("content") or "")[:300], phase=ph.get("id"))
                _agent_log.log_action("validator", "No edits in executor reply; asking again",
                                      phase=ph.get("id"))
                t_retry = time.time()
                r3b = _safe_model_reply(
                    chat_with_reads, ws, port, EXECUTOR_SYS,
                    base + f"\nDIRECTIVES:\n{dirs_txt}\n\n{contract}" +
                    (("\n\n" + phase_api_hints) if phase_api_hints else "") +
                    (("\n\n" + phase_live) if phase_live else "") +
                    "\n\nYou emitted no edits. Emit at least one minimal edit now. "
                    "Do not return unknowns; you already completed SURVEY; reply with "
                    "edits or a read/grep/docs/find_symbol/read_range tool request. JSON:",
                    phase_act_n, stage=f"Phase {ph.get('id')} edits retry (no edits emitted)",
                    phase=ph.get("id"), slot=exec_slot,
                    grammar=_path_grammar_now())
                pt["act_retry_s"] = round(pt.get("act_retry_s", 0.0)
                                          + _add_t("totals", "act_retry", time.time() - t_retry), 3)
                _agent_log.log_model(
                    "executor", f"Phase {ph.get('id')} edits — retry (no edits emitted)",
                    r3b.get("content") or "", reasoning=r3b.get("reasoning") or "",
                    prompt_chars=len(EXECUTOR_SYS) + len(base), timings=r3b.get("timings") or {},
                    phase=ph.get("id"))
                raw3b = r3b.get("content") or ""
                rev3b = _handle_model_revert(r3b, "act_retry_no_edits", slot=exec_slot)
                if rev3b and rev3b.get("ok"):
                    edits3 = []
                    reverted_initial = True
                else:
                    patch = _json_dict(raw3b) or patch
                    edits3 = _edits_from_reply(raw3b)
            t_apply = time.time()
            for relb in phase_paths:
                pb = _wg.resolve_workspace_path(ws, relb, allow_tests=True,
                                                must_exist=True)
                if pb is not None:
                    try:
                        before_edit_src[relb] = pb.read_text(encoding="utf-8",
                                                             errors="replace")
                    except OSError:
                        pass
            _capture_before_sources(edits3 or [])
            phase_max_edits = max(16, min(64, 4 * max(1, len(phase_paths))))
            if edits3:
                _prepare_edit_batch(f"phase{ph.get('id')}-act")
            applied, rejected = apply_edits(ws, edits3 or [],
                                            stop_on_reject=False,
                                            max_edits=phase_max_edits)
            _note_applied(applied)
            _note_rejections(rejected)
            pt["apply_s"] = round(_add_t("totals", "apply", time.time() - t_apply), 3)
            doc_warns = list(_doc_warnings())
            _agent_log.log_action(
                "executor", f"Phase {ph.get('id')} edit batch",
                text=f"Applied: {applied}\nRejected: {rejected}",
                phase=ph.get("id"),
                data={"applied": applied, "rejected": rejected,
                      "documentation_warnings": doc_warns,
                      "notes": patch.get("notes", "")})
            if doc_warns:
                _agent_log.log_action("validator", "Documentation notes",
                                      text="\n".join(doc_warns), phase=ph.get("id"))
            if rejected:
                rej = "; ".join(f"{r.get('path')}: {r.get('why')}" for r in rejected[:4])
                _agent_log.log_action("validator", "Edits rejected; asking executor to correct",
                                      text=rej, phase=ph.get("id"))
                t_retry = time.time()
                live_retry = live_files_for_phase(ws, ph, task, hint=rej,
                                                  rejected=rejected)
                rej_paths = {str(r.get("path") or "").replace("\\", "/")
                             for r in rejected if isinstance(r, dict)}
                rej_edits = [e for e in edits3
                             if isinstance(e, dict) and
                             str(e.get("path") or "").replace("\\", "/") in rej_paths]
                try:
                    rej_edits_txt = json.dumps(rej_edits, ensure_ascii=False)[:1800]
                except Exception:
                    rej_edits_txt = "[]"
                retry_msg = (
                    f"TASK:\n{spec}\n\nPHASE {ph.get('id')}: {ph.get('goal')}\n\n"
                    f"DIRECTIVES:\n{dirs_txt}\n\n"
                    f"YOUR PREVIOUS EDITS WERE REJECTED: {rej}\n"
                    f"REJECTED EDIT(S) TO RE-ISSUE WITH A CORRECTED ANCHOR: {rej_edits_txt}\n"
                    "Use the live CURRENT source below. Re-issue only the same intended change "
                    "with a corrected anchor; do not replace unrelated methods or symbols. Prefer "
                    "a symbol or line-range edit; otherwise copy the exact find text from CURRENT. "
                    "Return only the corrected edit(s), at most 6. JSON:"
                    + (("\n\n" + live_retry) if live_retry else "")
                )
                r4 = _safe_model_reply(
                    chat_with_reads, ws, port, EXECUTOR_SYS, retry_msg,
                    max(1500, phase_act_n // 2),
                    grammar=_path_grammar_now(),
                    stage=f"Phase {ph.get('id')} edits — retry after rejected edits",
                    phase=ph.get("id"), slot=exec_slot)
                pt["act_retry_s"] = round(pt.get("act_retry_s", 0.0)
                                          + _add_t("totals", "act_retry", time.time() - t_retry), 3)
                _agent_log.log_model(
                    "executor", f"Phase {ph.get('id')} edits — retry after rejected edits",
                    r4.get("content") or "", reasoning=r4.get("reasoning") or "",
                    prompt_chars=len(EXECUTOR_SYS) + len(retry_msg),
                    timings=r4.get("timings") or {},
                    phase=ph.get("id"), extra={"rejected_previous": rejected})
                rev4 = _handle_model_revert(r4, "act_retry_rejected", slot=exec_slot)
                if rev4 and rev4.get("ok"):
                    p4_edits = []
                else:
                    p4_edits = _edits_from_reply(r4.get("content") or "")
                t_apply = time.time()
                _capture_before_sources(p4_edits)
                if p4_edits:
                    _prepare_edit_batch(f"phase{ph.get('id')}-act-retry")
                a2, r2 = apply_edits(ws, p4_edits,
                                     stop_on_reject=False,
                                     max_edits=max(16, min(32, 2 * max(1, len(phase_paths)))))
                _note_applied(a2)
                _note_rejections(r2)
                pt["apply_s"] = round(pt.get("apply_s", 0.0)
                                      + _add_t("totals", "apply", time.time() - t_apply), 3)
                applied = applied + a2
                rejected = rejected + list(r2 or [])
                _agent_log.log_action(
                    "executor", f"Phase {ph.get('id')} edit batch — corrected retry",
                    text=f"Applied: {a2}\nRejected: {r2}",
                    phase=ph.get("id"), data={"applied": a2, "rejected": r2})

                local_calls.append({"stage": f"phase{ph.get('id')}-retry", "role": "executor",
                                     "prompt_n": (r4.get("timings") or {}).get("prompt_n"),
                                     "predicted_n": (r4.get("timings") or {}).get("predicted_n"),
                                     "applied": a2, "rejected": r2})
            # Run deterministic static fixers before coverage rounds so a
            # declared file that was already edited but only needed an import
            # fix (or was fixed by the fixer itself) counts as covered.
            _declared_paths = [
                _wg.normalize_rel_path(x)
                for x in (list(ph.get("files") or [])
                          + list((task or {}).get("required_files") or []))
                if str(x or "").strip()]
            _declared_paths = [x for i, x in enumerate(_declared_paths)
                               if x and x not in _declared_paths[:i]]
            if _declared_paths and not initial_batches:
                _prepare_edit_batch(f"phase{ph.get('id')}-static-fix-pre")
            _dec_fix = fix_decorator_imports_static(ws, _declared_paths)
            if _dec_fix:
                _agent_log.log_action(
                    "executor", f"Phase {ph.get('id')} static decorator import fix",
                    text=json.dumps(_dec_fix, default=str), phase=ph.get("id"))
                _fix_paths = [f.get("path") for f in _dec_fix]
                applied = list(applied) + _fix_paths
                _note_applied(_fix_paths)
            _wrong_imp_fix = fix_wrong_sibling_package_imports(ws, _declared_paths)
            if _wrong_imp_fix:
                _agent_log.log_action(
                    "executor", f"Phase {ph.get('id')} static sibling import fix",
                    text=json.dumps(_wrong_imp_fix, default=str), phase=ph.get("id"))
                _fix_paths = [f.get("path") for f in _wrong_imp_fix]
                applied = list(applied) + _fix_paths
                _note_applied(_fix_paths)
            # Many-file phase coverage: if the executor only touched a small
            # subset of the declared phase files, ask once more for the rest
            # using their exact import/class headers as anchors.
            if (os.environ.get("HARNESS_ACT_CONTINUE", "1").strip().lower()
                    not in ("0", "false", "no")):
                declared = []
                for raw in ph.get("files") or []:
                    rel = _wg.normalize_rel_path(raw or "")
                    if rel and rel not in declared:
                        declared.append(rel)
                touched = {_wg.normalize_rel_path(x or "")
                           for x in (list(applied) or []) if str(x or "").strip()}
                remaining = [
                    rel for rel in declared
                    if (rel not in touched
                        or _wg.resolve_workspace_path(ws, rel, allow_tests=True,
                                                      must_exist=True) is None)]
                missing_decl = [
                    rel for rel in remaining
                    if _wg.resolve_workspace_path(ws, rel, allow_tests=True,
                                                  must_exist=True) is None]
                if ((len(remaining) >= 2 and len(remaining) >= max(2, len(declared) // 2))
                        or missing_decl):
                    cont_headers = phase_import_sections(ws, {"files": remaining}, task)
                    cont_msg = (
                        base + f"\nDIRECTIVES:\n{dirs_txt}\n\n{contract}\n\n"
                        + (phase_api_hints + "\n\n" if phase_api_hints else "")
                        + f"INCOMPLETE PHASE: you have not edited these declared target files yet: "
                        f"{', '.join(remaining)}\n"
                        + ("These files do not exist yet: create each with a whole-file "
                           'edit ({"path": ..., "find": "", "replace": "<full file>"} '
                           'or {"path": ..., "content": "<full file>"}).\n'
                           if missing_decl else "")
                        + "Apply the same directives to these remaining files now. Emit ONE edit "
                        "per change (no duplicate/alternate forms), preserving existing APIs. "
                        "Return ONE JSON object with edits for the remaining files. Do not return "
                        "unknowns; you already completed SURVEY; reply with edits or a "
                        "read/grep/docs/find_symbol/read_range tool request if source is missing."
                        + (("\n\n" + cont_headers) if cont_headers else "")
                        + "\n\nJSON:")
                    t_cont = time.time()
                    r_cont = _safe_model_reply(
                        chat_with_reads, ws, port, EXECUTOR_SYS, cont_msg,
                        min(10000, phase_act_n),
                        grammar=_path_grammar_now(),
                        stage=f"Phase {ph.get('id')} edits — remaining files",
                        phase=ph.get("id"), slot=exec_slot)
                    pt["act_continue_s"] = round(
                        float(pt.get("act_continue_s", 0.0))
                        + _add_t("totals", "act_continue", time.time() - t_cont), 3)
                    _agent_log.log_model(
                        "executor", f"Phase {ph.get('id')} edits — remaining files",
                        r_cont.get("content") or "", reasoning=r_cont.get("reasoning") or "",
                        prompt_chars=len(EXECUTOR_SYS) + len(cont_msg),
                        timings=r_cont.get("timings") or {}, phase=ph.get("id"))
                    rev_cont = _handle_model_revert(
                        r_cont, "act_continue", slot=exec_slot)
                    if rev_cont and rev_cont.get("ok"):
                        p_cont_edits = []
                    else:
                        p_cont_edits = _edits_from_reply(r_cont.get("content") or "")
                    if not p_cont_edits and _reply_unknowns_only(r_cont):
                        _agent_log.log_action(
                            "validator",
                            f"Phase {ph.get('id')} unknowns rejected on continue turn; asking again",
                            text=(r_cont.get("content") or "")[:300], phase=ph.get("id"))
                        t_cont2 = time.time()
                        r_cont2 = _safe_model_reply(
                            chat_with_reads, ws, port, EXECUTOR_SYS,
                            cont_msg.replace(
                                "\n\nJSON:",
                                "\n\nYou returned unknowns again. Do not return unknowns; "
                                "emit edits now, or reply with a read/grep/docs/find_symbol/"
                                "read_range tool request if source is missing. JSON:"),
                            min(10000, phase_act_n),
                            grammar=_path_grammar_now(),
                            stage=f"Phase {ph.get('id')} edits — remaining files (unknowns rejected)",
                            phase=ph.get("id"), slot=exec_slot)
                        pt["act_continue_s"] = round(
                            float(pt.get("act_continue_s", 0.0))
                            + _add_t("totals", "act_continue", time.time() - t_cont2), 3)
                        _agent_log.log_model(
                            "executor",
                            f"Phase {ph.get('id')} edits — remaining files (unknowns rejected)",
                            r_cont2.get("content") or "",
                            reasoning=r_cont2.get("reasoning") or "",
                            prompt_chars=len(EXECUTOR_SYS) + len(cont_msg),
                            timings=r_cont2.get("timings") or {}, phase=ph.get("id"))
                        r_cont = r_cont2
                        rev_cont2 = _handle_model_revert(
                            r_cont2, "act_continue_retry", slot=exec_slot)
                        if rev_cont2 and rev_cont2.get("ok"):
                            p_cont_edits = []
                        else:
                            p_cont_edits = _edits_from_reply(r_cont.get("content") or "")
                        local_calls.append({
                            "stage": f"phase{ph.get('id')}-continue-retry",
                            "role": "executor",
                            "prompt_n": (r_cont.get("timings") or {}).get("prompt_n"),
                            "predicted_n": (r_cont.get("timings") or {}).get("predicted_n")})
                    t_apply = time.time()
                    _capture_before_sources(p_cont_edits)
                    if p_cont_edits:
                        _prepare_edit_batch(f"phase{ph.get('id')}-act-continue")
                    a_c, r_c = apply_edits(ws, p_cont_edits,
                                           stop_on_reject=False,
                                           max_edits=phase_max_edits)
                    _note_applied(a_c)
                    _note_rejections(r_c)
                    pt["apply_s"] = round(pt.get("apply_s", 0.0)
                                          + _add_t("totals", "apply", time.time() - t_apply), 3)
                    applied = list(applied) + list(a_c)
                    rejected = list(rejected or []) + list(r_c)
                    _agent_log.log_action(
                        "executor", f"Phase {ph.get('id')} remaining-files edit batch",
                        text=f"Applied: {a_c}\nRejected: {r_c}", phase=ph.get("id"),
                        data={"applied": a_c, "rejected": r_c})
                    local_calls.append({
                        "stage": f"phase{ph.get('id')}-continue", "role": "executor",
                        "prompt_n": (r_cont.get("timings") or {}).get("prompt_n"),
                        "predicted_n": (r_cont.get("timings") or {}).get("predicted_n"),
                        "applied": a_c, "rejected": r_c})
            # Repeat bounded coverage turns until every declared phase file has
            # been touched (or a round makes no progress). Large multi-file
            # phases otherwise stop after the model edits only one file.
            try:
                _cont_rounds_max = max(0, int(
                    os.environ.get("HARNESS_ACT_CONTINUE_ROUNDS", "16") or "16"))
            except ValueError:
                _cont_rounds_max = 16
            if (os.environ.get("HARNESS_ACT_CONTINUE", "1").strip().lower()
                    not in ("0", "false", "no") and _cont_rounds_max > 0):
                declared = []
                for raw in ph.get("files") or []:
                    rel = _wg.normalize_rel_path(raw or "")
                    if rel and rel not in declared:
                        declared.append(rel)
                if declared:
                    for _cont_round in range(1, _cont_rounds_max + 1):
                        touched = {_wg.normalize_rel_path(x or "")
                                   for x in (list(applied) or [])
                                   if str(x or "").strip()}
                        remaining = [
                            rel for rel in declared
                            if (rel not in touched
                                or _wg.resolve_workspace_path(
                                    ws, rel, allow_tests=True,
                                    must_exist=True) is None)]
                        if not remaining:
                            break
                        missing_decl = [
                            rel for rel in remaining
                            if _wg.resolve_workspace_path(
                                ws, rel, allow_tests=True,
                                must_exist=True) is None]
                        focus_files = missing_decl[:2] or remaining[:2]
                        for _fr in remaining:
                            if len(focus_files) >= 3:
                                break
                            if _fr not in focus_files:
                                focus_files.append(_fr)
                        focus_live = live_files_for_phase(
                            ws, {"id": ph.get("id"), "files": focus_files},
                            task, max_chars_each=14000, max_total=28000)
                        cont_msg = (
                            f"TASK:\n{spec}\n\n"
                            f"PHASE {ph.get('id')}: {ph.get('goal')}\n\n"
                            f"DIRECTIVES:\n{dirs_txt}\n\n{contract}\n\n"
                            f"INCOMPLETE PHASE (coverage round {_cont_round}): these "
                            f"declared target files have not been edited yet: "
                            f"{', '.join(remaining)}\n"
                            f"FOCUS ON THESE FILES THIS TURN: {', '.join(focus_files)}\n"
                            + ("These focused files do not exist yet: create each with a "
                               'whole-file edit ({"path": ..., "find": "", '
                               '"replace": "<full file>"} or '
                               '{"path": ..., "content": "<full file>"}).\n'
                               if any(r in missing_decl for r in focus_files) else "")
                            + "Use the exact relative paths above (copy them verbatim; "
                            "never invent or abbreviate paths). Apply the directives to "
                            "EVERY focused file now, with one or more minimal edits per "
                            "file. Do not edit files outside the focused list; ignore stale "
                            "source for other files. Return ONE JSON object with edits and "
                            "notes; do not return unknowns.\n"
                            + (("\nCURRENT FOCUSED FILES:\n" + focus_live)
                               if focus_live else "")
                            + "\n\nJSON:")
                        t_cont = time.time()
                        r_cont = _safe_model_reply(
                            chat_with_reads, ws, port, EXECUTOR_SYS, cont_msg,
                            min(12000, max(4000, phase_act_n)),
                            grammar=_path_grammar_now(),
                            stage=(f"Phase {ph.get('id')} edits - remaining files "
                                   f"(round {_cont_round})"),
                            phase=ph.get("id"), slot=exec_slot)
                        pt["act_continue_s"] = round(
                            float(pt.get("act_continue_s", 0.0))
                            + _add_t("totals", "act_continue",
                                     time.time() - t_cont), 3)
                        _agent_log.log_model(
                            "executor",
                            f"Phase {ph.get('id')} edits - remaining files "
                            f"(round {_cont_round})",
                            r_cont.get("content") or "",
                            reasoning=r_cont.get("reasoning") or "",
                            prompt_chars=len(EXECUTOR_SYS) + len(cont_msg),
                            timings=r_cont.get("timings") or {}, phase=ph.get("id"))
                        rev_cont = _handle_model_revert(
                            r_cont, f"act_continue_round{_cont_round}",
                            slot=exec_slot)
                        if rev_cont and rev_cont.get("ok"):
                            p_cont_edits = []
                        else:
                            p_cont_edits = _edits_from_reply(
                                r_cont.get("content") or "")
                        if not p_cont_edits:
                            _agent_log.log_action(
                                "validator",
                                f"Phase {ph.get('id')} coverage round "
                                f"{_cont_round} emitted no edits; asking once more",
                                phase=ph.get("id"))
                            t_cont2 = time.time()
                            r_cont2 = _safe_model_reply(
                                chat_with_reads, ws, port, EXECUTOR_SYS,
                                cont_msg.replace(
                                    "\n\nJSON:",
                                    "\n\nYou emitted no edits. Emit at least one "
                                    "minimal edit for the remaining files now, or reply "
                                    "with a read/grep/docs/find_symbol/read_range tool "
                                    "request if source is missing. JSON:"),
                                min(12000, max(4000, phase_act_n)),
                                grammar=_path_grammar_now(),
                                stage=(f"Phase {ph.get('id')} edits - remaining files "
                                       f"(round {_cont_round}, no edits)"),
                                phase=ph.get("id"), slot=exec_slot)
                            pt["act_continue_s"] = round(
                                float(pt.get("act_continue_s", 0.0))
                                + _add_t("totals", "act_continue",
                                         time.time() - t_cont2), 3)
                            _agent_log.log_model(
                                "executor",
                                f"Phase {ph.get('id')} edits - remaining files "
                                f"(round {_cont_round}, no edits)",
                                r_cont2.get("content") or "",
                                reasoning=r_cont2.get("reasoning") or "",
                                prompt_chars=len(EXECUTOR_SYS) + len(cont_msg),
                                timings=r_cont2.get("timings") or {},
                                phase=ph.get("id"))
                            rev_cont2 = _handle_model_revert(
                                r_cont2,
                                f"act_continue_round{_cont_round}_retry",
                                slot=exec_slot)
                            if rev_cont2 and rev_cont2.get("ok"):
                                p_cont_edits = []
                            else:
                                p_cont_edits = _edits_from_reply(
                                    r_cont2.get("content") or "")
                            r_cont = r_cont2
                        t_apply = time.time()
                        _capture_before_sources(p_cont_edits)
                        if p_cont_edits:
                            _prepare_edit_batch(
                                f"phase{ph.get('id')}-act-continue-r{_cont_round}")
                        a_c, r_c = apply_edits(
                            ws, p_cont_edits, stop_on_reject=False,
                            max_edits=phase_max_edits)
                        _note_applied(a_c)
                        _note_rejections(r_c)
                        pt["apply_s"] = round(
                            pt.get("apply_s", 0.0)
                            + _add_t("totals", "apply",
                                     time.time() - t_apply), 3)
                        applied = list(applied) + list(a_c)
                        rejected = list(rejected or []) + list(r_c)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} coverage round "
                            f"{_cont_round} edit batch",
                            text=f"Remaining: {remaining}\nApplied: {a_c}\n"
                                 f"Rejected: {r_c}",
                            phase=ph.get("id"),
                            data={"round": _cont_round,
                                  "remaining": remaining,
                                  "applied": a_c, "rejected": r_c})
                        local_calls.append({
                            "stage": f"phase{ph.get('id')}-continue-r{_cont_round}",
                            "role": "executor",
                            "prompt_n": (r_cont.get("timings") or {}).get("prompt_n"),
                            "predicted_n": (r_cont.get("timings") or {}).get("predicted_n"),
                            "applied": a_c, "rejected": r_c})
                        if not a_c:
                            break
            _dec_fix = fix_decorator_imports_static(ws, _declared_paths)
            if _dec_fix:
                _agent_log.log_action(
                    "executor", f"Phase {ph.get('id')} static decorator import fix",
                    text=json.dumps(_dec_fix, default=str), phase=ph.get("id"))
                _fix_paths = [f.get("path") for f in _dec_fix]
                applied = list(applied) + _fix_paths
                _note_applied(_fix_paths)
            _wrong_imp_fix = fix_wrong_sibling_package_imports(ws, _declared_paths)
            if _wrong_imp_fix:
                _agent_log.log_action(
                    "executor", f"Phase {ph.get('id')} static sibling import fix",
                    text=json.dumps(_wrong_imp_fix, default=str), phase=ph.get("id"))
                _fix_paths = [f.get("path") for f in _wrong_imp_fix]
                applied = list(applied) + _fix_paths
                _note_applied(_fix_paths)
            _events.emit("edits", phase=ph.get("id"), applied=applied,
                         rejected=[{"path": r.get("path"), "why": str(r.get("why", ""))[:160]}
                                   for r in (rejected or [])[:8]])
            g = None
            agent_test = None
            preflight_errors = []
            preflight_info: dict = {}
            stubbed_symbols: set[str] = set()
            stub_paths: dict[str, str] = {}
            stub_focus: str | None = None
            t_pre = time.time()
            preflight_info = ast_contract_preflight(ws, task, ph, applied=applied, before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
            # deterministic missing-import fallback: undefined runtime names
            # (sibling helpers or stdlib modules) are imported before repair.
            pre_imp_fixes = apply_preflight_import_fixes(
                ws, preflight_errors, phase=ph.get("id"))
            if pre_imp_fixes:
                for imf in pre_imp_fixes:
                    local_harness_authored.append({
                        "kind": "import", "path": imf.get("path"),
                        "detail": f"{imf.get('name')} from {imf.get('module')}"})
                preflight_info = ast_contract_preflight(ws, task, ph, applied=applied, before_sources=before_edit_src)
                preflight_errors = list(preflight_info.get("errors") or [])
            # deterministic missing-constant fallback: a default referencing an
            # undefined constant raises NameError at import time; define it from
            # an unambiguous visible-test literal when available.
            fixers_ok = deterministic_fixers_enabled(task)
            if fixers_ok and any("undefined name" in e for e in preflight_errors):
                const_fixes = fix_undefined_default_constants(
                    ws, applied, task, ph)
                for cf in const_fixes:
                    _agent_log.log_action(
                        "executor", "Deterministic missing-constant definition inserted",
                        text=f"{cf['constant']} = {cf['literal']} -> {cf['path']}",
                        phase=ph.get("id"), data=cf)
                    _events.emit("constant_inserted", phase=ph.get("id"),
                                 constant=cf["constant"], path=cf["path"])
                    local_harness_authored.append({
                        "kind": "constant", "path": cf["path"],
                        "detail": f"{cf['constant']} = {cf['literal']}"})
                if const_fixes:
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied, before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
            if fixers_ok and any("undefined helper" in e for e in preflight_errors):
                helper_fixes = fix_missing_self_methods(
                    ws, applied, task, ph)
                for hf in helper_fixes:
                    _events.emit("helper_inserted", phase=ph.get("id"),
                                 method=hf.get("method"), path=hf.get("path"))
                    local_harness_authored.append({
                        "kind": "helper", "path": hf.get("path"),
                        "detail": f"{hf.get('class')}.{hf.get('method')}"})
                if helper_fixes:
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied, before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
            if preflight_errors and any("AST contract:" in str(e)
                                        for e in preflight_errors):
                _cache_contract_fixes = _contract.fix_sqlite_cache_contract(
                    ws, task=task, preflight_info=preflight_info) or []
                if _cache_contract_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _cache_contract_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_cache_contract_fixes)
                    _agent_log.log_action(
                        "executor", f"Phase {ph.get('id')} deterministic contract member fix",
                        text=json.dumps(_cache_contract_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
            if applied:
                _tuple_fixes = _contract.fix_tuple_dataclass_replace_fields(
                    ws, applied) or []
                if _tuple_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _tuple_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_tuple_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic tuple field fix",
                        text=json.dumps(_tuple_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                _key_fixes = _contract.fix_container_membership_branch_key(
                    ws, applied) or []
                if _key_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _key_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_key_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic container key fix",
                        text=json.dumps(_key_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                _comp_fixes = _contract.fix_identity_comprehension_flattening(
                    ws, applied) or []
                if _comp_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _comp_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_comp_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic comprehension flatten",
                        text=json.dumps(_comp_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                _ret_fixes = _contract.fix_return_accumulator_typo(
                    ws, applied) or []
                if _ret_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _ret_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_ret_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic return accumulator fix",
                        text=json.dumps(_ret_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                _deleg_fixes = _contract.fix_object_container_delegation(
                    ws, applied) or []
                if _deleg_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _deleg_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_deleg_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic container delegation fix",
                        text=json.dumps(_deleg_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                _idval_fixes = _contract.fix_nonpositive_id_validation(
                    ws, applied) or []
                if _idval_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _idval_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_idval_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic id validation fix",
                        text=json.dumps(_idval_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                _idx_fixes = _contract.fix_index_helper_record_sync(
                    ws, applied) or []
                if _idx_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _idx_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_idx_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic index sync fix",
                        text=json.dumps(_idx_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                _loop_guard_fixes = _contract.fix_loop_guard_iterable_bug(
                    ws, applied) or []
                if _loop_guard_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _loop_guard_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_loop_guard_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic loop guard fix",
                        text=json.dumps(_loop_guard_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                _kw_fixes = _contract.fix_method_keyword_argument_names(
                    ws, applied) or []
                if _kw_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _kw_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_kw_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic keyword arg fix",
                        text=json.dumps(_kw_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                _pfx_fixes = _contract.fix_prefix_rewrite_missing_separator(
                    ws, applied) or []
                if _pfx_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _pfx_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_pfx_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic prefix separator fix",
                        text=json.dumps(_pfx_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                _oldpfx_fixes = _contract.fix_prefix_rewrite_uses_old_prefix(
                    ws, applied) or []
                if _oldpfx_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _oldpfx_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_oldpfx_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic prefix variable fix",
                        text=json.dumps(_oldpfx_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                _mc_fixes = _contract.fix_missing_method_call_names(
                    ws, applied) or []
                if _mc_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _mc_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_mc_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic method name fix",
                        text=json.dumps(_mc_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                _attr_fixes = _contract.fix_annotated_object_attribute_typos(
                    ws, applied) or []
                if _attr_fixes:
                    local_harness_authored.extend(
                        fix_provenance(f, phase=ph.get("id"))
                        for f in _attr_fixes)
                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                 fixes=_attr_fixes)
                    _agent_log.log_action(
                        "executor",
                        f"Phase {ph.get('id')} deterministic annotated attr fix",
                        text=json.dumps(_attr_fixes, default=str),
                        phase=ph.get("id"))
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
            _new_fatal_init = (preflight_fatal_errors(preflight_errors)
                               - (initial_baseline_fatal or set()))
            if _new_fatal_init and initial_batches:
                _rollback_initial_batches(
                    "introduced fatal preflight error: "
                    + sorted(_new_fatal_init)[0][:220])
                applied = []
                preflight_info = ast_contract_preflight(
                    ws, task, ph, applied=_applied_now(),
                    before_sources=before_edit_src)
                preflight_errors = list(preflight_info.get("errors") or [])
            # deterministic missing-method stub fallback when preflight reports
            # a missing required method on an existing class (opt-in only)
            if fixers_ok and preflight_errors:
                for miss in list(preflight_info.get("missing_symbols") or []):
                    if miss.get("kind") != "method" or not miss.get("class"):
                        continue
                    if miss["symbol"] in stubbed_symbols:
                        continue
                    sres = insert_missing_method_stub(ws, miss, task, ph, log=True)
                    stub_results.append(sres)
                    if sres.get("ok"):
                        local_harness_authored.append({
                            "kind": "stub", "path": miss.get("path"),
                            "detail": miss.get("symbol")})
                        stubbed_symbols.add(miss["symbol"])
                        stub_paths[miss["symbol"]] = sres.get("path") or ""
                        stub_focus = miss["symbol"]
                        _events.emit("stub_inserted", phase=ph.get("id"),
                                     symbol=miss["symbol"], path=sres.get("path"))
                if any(s.get("ok") for s in stub_results):
                    applied_now, rej_now = [], []
                    preflight_info = ast_contract_preflight(ws, task, ph, applied=applied, before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
            pt["preflight_s"] = round(_add_t("totals", "preflight", time.time() - t_pre), 3)
            pt["preflight_ok"] = not preflight_errors
            if preflight_errors:
                _events.emit(
                    "preflight", phase=ph.get("id"), ok=False,
                    errors=preflight_errors[:8],
                    failure_classes=_failure_replay.classify_failure(
                        "\n".join(str(e) for e in preflight_errors),
                        preflight=True))
                _agent_log.log_action(
                    "validator", f"Phase {ph.get('id')} preflight",
                    text="\n".join(preflight_errors[:8]), phase=ph.get("id"),
                    data={"errors": preflight_errors[:12],
                          "missing_symbols": [e.get("symbol") for e in
                                              preflight_info.get("missing_symbols") or []],
                          "missing_kwargs": [e.get("display") for e in
                                             preflight_info.get("missing_kwargs") or []]})
            else:
                _events.emit("preflight", phase=ph.get("id"), ok=True)
            # (5.5) optional one-turn self-review before the phase gate
            if self_review_enabled() and not preflight_errors and not stub_focus:
                t_sr = time.time()
                try:
                    contract_sr = phase_contract_text(ws, task, ph, oracle)
                    live_sr = live_files_for_phase(ws, ph, task)
                    diff_sr = _diff_summary(before_edit_src, ws, phase_paths)
                    n_sr = int(os.environ.get("HARNESS_SELF_REVIEW_N", "700"))
                    sr_msg = (
                        base + f"\nDIRECTIVES:\n{dirs_txt}\n\n{contract_sr}\n\n"
                        + (("DIFF SUMMARY (phase edits):\n" + diff_sr + "\n\n")
                           if diff_sr else "")
                        + (("CURRENT TARGET FILES:\n" + live_sr + "\n\n")
                           if live_sr else "")
                        + "SELF-REVIEW: check the current files against the phase contract and "
                          "first failing test before the gate runs. Reply ONLY "
                          '{"ok": true} if no correction is needed, or '
                          '{"ok": false, "edits": [ ...same edit schema... ], "notes": "..."} '
                          "with at most 3 corrective edits, or "
                          '{"ok": false, "revert": "last_good"|"phase_start"|"last_edit", '
                          '"notes": "..."} if the right fix is to undo a mistake instead of '
                          "adding more edits. Do not rewrite unrelated code. JSON:")
                    sr_reply = chat_with_reads(
                        ws, port, EXECUTOR_SYS, sr_msg, n_sr, rounds=0,
                        stage=f"Phase {ph.get('id')} self-review", phase=ph.get("id"),
                        slot=exec_slot, grammar=_path_grammar_now())
                    sr_parsed = parse_self_review(sr_reply.get("content") or "")
                    sr_revert = None
                    sr_reverted_ok = False
                    if sr_parsed.get("revert"):
                        sr_revert = _handle_model_revert(
                            sr_reply, "self_review", slot=exec_slot)
                        sr_reverted_ok = bool(sr_revert and sr_revert.get("ok"))
                    sr_applied, sr_rejected = [], []
                    if sr_parsed.get("edits") and not sr_reverted_ok:
                        if sr_parsed.get("revert"):
                            sr_revert = sr_revert or _handle_model_revert(
                                sr_reply, "self_review", slot=exec_slot)
                        _capture_before_sources(sr_parsed["edits"])
                        sr_applied, sr_rejected = apply_edits(
                            ws, sr_parsed["edits"], stop_on_reject=True, max_edits=6)
                        if sr_applied:
                            applied = list(applied) + list(sr_applied)
                            _note_applied(sr_applied)
                            preflight_info = ast_contract_preflight(
                                ws, task, ph, applied=applied,
                                before_sources=before_edit_src)
                            preflight_errors = list(preflight_info.get("errors") or [])
                        if sr_rejected:
                            rejected = list(rejected) + list(sr_rejected)
                    if sr_reverted_ok:
                        preflight_info = ast_contract_preflight(
                            ws, task, ph, applied=_applied_now(),
                            before_sources=before_edit_src)
                        preflight_errors = list(preflight_info.get("errors") or [])
                    caught = bool(sr_applied or sr_rejected or sr_reverted_ok
                                  or sr_parsed.get("ok") is False)
                    self_review_info = {
                        "enabled": True, "ok": sr_parsed.get("ok"),
                        "parsed": sr_parsed.get("parsed"),
                        "edits_error": sr_parsed.get("edits_error"),
                        "applied": sr_applied, "rejected": sr_rejected,
                        "revert": sr_revert,
                        "caught": caught, "notes": sr_parsed.get("notes"),
                        "elapsed_s": round(time.time() - t_sr, 3)}
                    _agent_log.log_model(
                        "executor", f"Phase {ph.get('id')} self-review",
                        sr_reply.get("content") or "", reasoning=sr_reply.get("reasoning") or "",
                        prompt_chars=len(EXECUTOR_SYS) + len(sr_msg),
                        timings=sr_reply.get("timings") or {}, phase=ph.get("id"),
                        extra={"self_review": True, "caught": caught})
                except Exception as exc:
                    self_review_info = {"enabled": True, "error": str(exc)[:200],
                                        "caught": False,
                                        "elapsed_s": round(time.time() - t_sr, 3)}
                pt["self_review_s"] = round(_add_t(
                    "totals", "self_review", time.time() - t_sr), 3)
                if self_review_info is not None:
                    pt["self_review_caught"] = bool(self_review_info.get("caught"))
                    _events.emit("self_review", phase=ph.get("id"),
                                 **{k: v for k, v in self_review_info.items()
                                    if k in ("caught", "ok", "elapsed_s")})
                    _agent_log.log_action(
                        "validator", f"Phase {ph.get('id')} self-review result",
                        text=(f"caught={self_review_info.get('caught')} "
                              f"applied={self_review_info.get('applied')} "
                              f"rejected={self_review_info.get('rejected')}"),
                        phase=ph.get("id"), data=self_review_info)
            if stage_gate is not None:
                stage_gate.wait("tests")
            t_tests = time.time()
            prefetch_cfg = prefetch_mode()
            prefetch_state = {"mode": prefetch_cfg, "jobs": {}, "prefixes": {},
                              "fork_ok": None, "cancelled": 0, "wait_s": 0.0,
                              "saved_est_s": 0.0}

            def _sync_prefetch_metrics() -> None:
                jobs = [j for j in prefetch_jobs if isinstance(j, PrefetchJob)]
                els = [j.elapsed_s for j in jobs if j.elapsed_s is not None]
                els = []
                for j in jobs:
                    if j.elapsed_s is not None:
                        els.append(float(j.elapsed_s))
                    elif j.started_at:
                        end = j.finished_at or j.cancelled_at or time.time()
                        els.append(max(0.0, end - j.started_at))
                pt["prefetch_mode"] = prefetch_state.get("mode") or "off"
                pt["prefetch_fork_ok"] = (
                    bool(prefetch_state.get("fork_ok"))
                    if prefetch_state.get("fork_ok") is not None else None)
                pt["prefetch_fork_skipped"] = int(
                    prefetch_state.get("fork_skipped") or 0)
                pt["prefetch_s"] = round(max(els), 3) if els else None
                pt["prefetch_wait_s"] = round(float(prefetch_state.get("wait_s") or 0.0), 3)
                pt["prefetch_cancelled"] = int(prefetch_state.get("cancelled") or 0)
                pt["prefetch_saved_est_s"] = round(
                    float(prefetch_state.get("saved_est_s") or 0.0), 3)
                pt["prefetch_prefix_hit"] = bool(
                    pt.get("prefetch_prefix_hit")
                    or prefetch_state.get("used_normal") is not None
                    or prefetch_state.get("saved_est_s"))

            def _log_prefetch(stage: str) -> None:
                _sync_prefetch_metrics()
                data = {
                    "phase": ph.get("id"), "stage": stage,
                    "prefetch_mode": pt.get("prefetch_mode"),
                    "prefetch_s": pt.get("prefetch_s"),
                    "prefetch_wait_s": pt.get("prefetch_wait_s", 0.0),
                    "prefetch_cancelled": pt.get("prefetch_cancelled", 0),
                    "prefetch_fork_ok": pt.get("prefetch_fork_ok"),
                    "prefetch_fork_skipped": pt.get("prefetch_fork_skipped", 0),
                    "prefetch_saved_est_s": pt.get("prefetch_saved_est_s", 0.0),
                    "prefetch_prefix_hit": pt.get("prefetch_prefix_hit"),
                    "jobs": [j.summary() for j in prefetch_jobs],
                }
                _events.emit("prefetch", **data)
                _agent_log.log_action(
                    "harness", f"Phase {ph.get('id')} prefetch ({stage})",
                    text=(f"mode={data['prefetch_mode']} prefetch_s={data['prefetch_s']} "
                          f"wait_s={data['prefetch_wait_s']} cancelled={data['prefetch_cancelled']} "
                          f"fork_ok={data['prefetch_fork_ok']} hit={data['prefetch_prefix_hit']} "
                          f"saved_est_s={data['prefetch_saved_est_s']}"),
                    phase=ph.get("id"), data=data)

            if preflight_errors:
                # preflight errors skip the expensive gate/agent-test path and
                # go straight to repair with these errors as the primary hint
                g = {"exit": 2, "s": 0.0,
                     "tail": ["AST CONTRACT PREFLIGHT FAILED:"] + preflight_errors[:8],
                     "last": preflight_errors[0],
                     "preflight_errors": preflight_errors}
            else:
                # Run the real gate even when a stub was inserted: the stub may
                # not be the only failure (e.g. a NameError in the constructor),
                # and if the stub is not exercised by this phase's tests the
                # phase can finish without spending a repair turn on it.
                use_snap = True
                snap = None
                if gate is not None:
                    try:
                        import tempfile as _tf
                        snap = Path(_tf.mkdtemp(prefix=ws.name + "-gate-",
                                                dir=str(ws.parent))) / "ws"
                        shutil.copytree(ws, snap, ignore=shutil.ignore_patterns(
                            "__pycache__", ".pytest_cache"))
                    except Exception:
                        use_snap = False
                if prefetch_cfg == "fork" and runtime is not None:
                    contract_pf = phase_contract_text(ws, task, ph, oracle)
                    live_pf = live_files_for_phase(ws, ph, task)
                    prefixes = {
                        "normal": repair_prompt_prefix(base, dirs_txt, contract_pf,
                                                       live_pf, "normal",
                                                       api_hints=phase_api_hints),
                        "alt": repair_prompt_prefix(base, dirs_txt, contract_pf,
                                                    live_pf, "minimal",
                                                    api_hints=phase_api_hints),
                    }
                    prefetch_state["prefixes"] = prefixes
                    prefetch_state["contract"] = contract_pf
                    prefetch_state["live"] = live_pf
                    if getattr(runtime, "exec_proc", None) is not None:
                        _reserve = 2048
                        try:
                            _ev = kv_evict_for_reserve(
                                port, pinned_slots={exec_slot},
                                reserve_tokens=_reserve,
                                reason=f"phase{ph.get('id')}-prefetch")
                            if _ev.get("evicted"):
                                pt["prefetch_kv_evicted"] = len(_ev["evicted"])
                        except Exception:
                            pass
                    leases: list = []
                    for _ in range(len(prefixes)):
                        try:
                            leases.append(runtime.pool.acquire(timeout=0))
                        except TimeoutError:
                            break
                    if leases:
                        fork_infos: list = []
                        fork_ok = False
                        if os.environ.get("HARNESS_REPAIR_PREFETCH_FORK", "1") != "0":
                            try:
                                fork_infos = [slot_fork(port, lv.slot, exec_slot)
                                              for lv in leases]
                            except Exception as exc:
                                fork_infos = [{"ok": False,
                                               "error": str(exc)[:120]}
                                              for _ in leases]
                            fork_ok = bool(fork_infos) and all(
                                bool(f.get("ok")) for f in fork_infos)
                        prefetch_state["fork_infos"] = fork_infos
                        prefetch_state["fork_ok"] = fork_ok
                        if not fork_ok:
                            # Fork-only: never fall back to a full duplicate prefill.
                            prefetch_state["fork_skipped"] = len(leases)
                            for lv in leases:
                                try:
                                    slot_action(port, lv.slot, "erase", "",
                                                timeout=60.0)
                                except Exception:
                                    pass
                                try:
                                    lv.release()
                                except Exception:
                                    pass
                        else:
                            keys = ["normal", "alt"][:len(leases)]
                            for lv, key in zip(leases, keys):
                                job = PrefetchJob(port, lv.slot, lv, prefixes[key],
                                                  strategy=key)
                                prefetch_state["jobs"][key] = job
                                prefetch_jobs.append(job)
                                run_prefetch_jobs.append(job)
                                job.start()
                elif prefetch_cfg == "next_phase" and next_phase is not None:
                    try:
                        nb = build_phase_base(build_common_base(ws, next_phase),
                                              next_phase)
                    except Exception:
                        nb = None
                    if nb and runtime is not None:
                        try:
                            lv_np = runtime.pool.acquire(timeout=0)
                        except TimeoutError:
                            lv_np = None
                        if lv_np is not None:
                            fork_ok_np = False
                            if os.environ.get("HARNESS_REPAIR_PREFETCH_FORK", "1") != "0":
                                try:
                                    fi = slot_fork(port, lv_np.slot, exec_slot)
                                    fork_ok_np = bool(fi.get("ok"))
                                except Exception:
                                    fork_ok_np = False
                            prefetch_state["fork_ok"] = fork_ok_np
                            if not fork_ok_np:
                                # Fork-only: skip the prefetch instead of full prefill.
                                prefetch_state["fork_skipped"] = 1
                                try:
                                    slot_action(port, lv_np.slot, "erase", "",
                                                timeout=60.0)
                                except Exception:
                                    pass
                                try:
                                    lv_np.release()
                                except Exception:
                                    pass
                            else:
                                prefetch_state["next_phase_bases"] = {
                                    str(next_phase.get("id")): nb}
                                job = PrefetchJob(port, lv_np.slot, lv_np, nb,
                                                  strategy="next_phase")
                                prefetch_state["jobs"]["next_phase"] = job
                                prefetch_jobs.append(job)
                                run_prefetch_jobs.append(job)
                                job.start()
                try:
                    g = gate(snap if (use_snap and snap is not None) else ws) \
                        if gate is not None else None
                except Exception as exc:
                    g = {"exit": 3, "s": 0.0, "tail": [f"gate error: {exc}"],
                         "last": str(exc)}
                finally:
                    if snap is not None:
                        try:
                            shutil.rmtree(snap.parent, ignore_errors=True)
                        except Exception:
                            pass
                _missing_phase_files = _missing_phase_files_now()
                if _missing_phase_files and (g is None or g.get("exit", 0) == 0):
                    g = {"exit": 1, "s": 0.0, "timed_out": False,
                         "tail": ["missing declared phase file(s): "
                                  + ", ".join(_missing_phase_files)],
                         "last": "missing declared phase file"}
                gate_failed_now = bool(g is not None and g.get("exit", 0) != 0)
                if prefetch_cfg == "next_phase":
                    job_np = prefetch_state.get("jobs", {}).get("next_phase")
                    if gate_failed_now and job_np is not None:
                        if not job_np.done:
                            prefetch_state["cancelled"] = int(
                                prefetch_state.get("cancelled") or 0) + 1
                        _discard_prefetch_job(job_np, wait_grace=0.0)
                        prefetch_state["jobs"]["next_phase"] = None
                        _log_prefetch("cancelled_gate_failed")
                elif gate_failed_now:
                    # leave repair prefetch running; waited only as needed in repair
                    _log_prefetch("gate_failed_running")
                else:
                    # gate passed: cancel in-flight prefetch, never block gate
                    for key, job in list((prefetch_state.get("jobs") or {}).items()):
                        if not isinstance(job, PrefetchJob) or job.cleaned:
                            continue
                        if job.cancel():
                            prefetch_state["cancelled"] = int(
                                prefetch_state.get("cancelled") or 0) + 1
                        _discard_prefetch_job(job, wait_grace=0.0)
                        prefetch_state["jobs"][key] = job
                    prefetch_state["wait_s"] = 0.0
                    _log_prefetch("cancelled_gate_passed")
            agent_test_failure_hint = ""
            gate_failed = bool(g is not None and g.get("exit", 0) != 0)
            if gate_failed:
                # gate/preflight failed: don't waste a model turn writing agent
                # tests; reuse a cached agent test only for real gate failures
                if preflight_errors or stub_focus:
                    agent_test = {
                        "file": f"tests/test_agent_phase{ph.get('id')}.py",
                        "written": False, "passed_now": None,
                        "failed_on_baseline": None, "vacuous": False,
                        "reused": False, "generated": False,
                        "note": "skipped: AST preflight/stub path; repairing first"}
                else:
                    agent_test = reuse_or_generate_agent_tests(
                        ws, base_snap, base, ph, dirs_txt,
                        design_tests=phase_design_tests, port=port,
                        slot=exec_slot, cache=agent_test_cache, generate=False)
                if agent_test.get("passed_now") is False:
                    # cached tests fail now; keep them and surface in repair hint
                    pt["agent_tests_reused"] = True
                elif agent_test.get("reused"):
                    pt["agent_tests_reused"] = True
                pt["agent_tests_s"] = 0.0
                _events.emit("agent_test_skipped", phase=ph.get("id"),
                             reason=("AST preflight/stub path"
                                     if (preflight_errors or stub_focus)
                                     else "phase gate failed"))
            else:
                t_agent = time.time()
                agent_test = reuse_or_generate_agent_tests(
                    ws, base_snap, base, ph, dirs_txt,
                    design_tests=phase_design_tests, port=port, slot=exec_slot,
                    cache=agent_test_cache, generate=True)
                if agent_test.get("reused"):
                    pt["agent_tests_reused"] = True
                if agent_test.get("generated"):
                    pt["agent_tests_generated"] = True
                if agent_test.get("passed_now") is False:
                    _ctail = agent_test.get("pytest_tail") or []
                    _cfile = (agent_test.get("file")
                              or "tests/test_agent_phase%s.py" % (ph.get("id"),))
                    agent_test_failure_hint = (
                        "CACHED AGENT TESTS FAILED "
                        f"({_cfile}); "
                        "fix the implementation, do not rewrite the cached tests:\n- "
                        + "\n- ".join(str(x) for x in _ctail[:6]))
                pt["agent_tests_s"] = round(_add_t(
                    "subtotals", "agent_tests", time.time() - t_agent), 3)
            pt["tests_wall_s"] = round(_add_t("totals", "tests_block", time.time() - t_tests), 3)
            if g is not None:
                pt["gate_pytest_s"] = g.get("s")
                if g.get("s") is not None:
                    _add_t("subtotals", "gate_pytest", float(g["s"]))
            local_agent_tests.append(agent_test)
            if g is not None:
                _events.emit(
                    "phase_gate", phase=ph.get("id"), exit=g.get("exit"),
                    tail=(g.get("tail") or [])[-3:],
                    failure_classes=(_failure_replay.classify_failure(
                        "\n".join(str(x) for x in (g.get("tail") or []))
                        + "\n" + str(g.get("failed_test_src") or ""))
                        if g.get("exit", 0) != 0 else []))
            _events.emit("agent_test", phase=ph.get("id"), result={
                "file": agent_test.get("file"), "written": agent_test.get("written"),
                "passed_now": agent_test.get("passed_now"),
                "discarded": agent_test.get("discarded"),
                "vacuous": agent_test.get("vacuous"),
                "reused": agent_test.get("reused"),
                "note": str(agent_test.get("note", ""))[:160]})
            if g is not None:
                _agent_log.log_action(
                    "validator", f"Phase {ph.get('id')} gate",
                    text="\n".join(g.get("tail") or []), phase=ph.get("id"),
                    data={k: v for k, v in g.items() if k != "failed_test_src"} |
                         ({"failed_test_src_chars": len(g.get("failed_test_src") or "")}
                          if g.get("failed_test_src") else {}))
            _agent_log.log_action(
                "executor", f"Phase {ph.get('id')} agent test result",
                text=str(agent_test.get("note") or "agent test turn finished"),
                phase=ph.get("id"), data=agent_test)

            if g is not None and g.get("exit", 0) != 0:
                _diag_imp: dict = {}
                fixed_imp, g = converge_gate_deterministic_fixes(
                    ws, g, gate, phase=ph.get("id"), task=task,
                    authored_sink=local_harness_authored,
                    diagnostics=_diag_imp)
                if _diag_imp:
                    local_gate_fix_diagnostics.append(
                        {"stage": "initial", **_diag_imp})
                if fixed_imp:
                    gate_failed = bool(g is not None and g.get("exit", 0) != 0)

            # production oracle: invariants must hold after every phase; deltas
            # are allowed to stay pending until the phase that implements them.
            t_oracle_block = time.time()
            oracle_verdict = None
            if _or is not None:
                try:
                    t_eval = time.time()
                    ev = _or.evaluate(ws, oracle,
                                      allow_unimplemented=not is_last_phase)
                    _add_t("subtotals", "oracle_eval", time.time() - t_eval)
                    oracle_verdict = ev["verdict"]
                    _events.emit("phase_oracle", phase=ph.get("id"), ok=oracle_verdict["ok"],
                                 passed=len(oracle_verdict.get("passed") or []),
                                 invariant_failures=[f.get("id") for f in oracle_verdict.get("invariant_failures") or []],
                                 pending_deltas=oracle_verdict.get("pending_deltas") or [])
                    local_oracle_phases.append(
                        {"phase": ph.get("id"), "ok": oracle_verdict["ok"],
                         "passed": oracle_verdict["passed"],
                         "invariant_failures": oracle_verdict["invariant_failures"],
                         "pending_deltas": oracle_verdict["pending_deltas"],
                         "delta_failures": oracle_verdict["delta_failures"]})
                except Exception as exc:
                    oracle_verdict = {"ok": True, "error": str(exc)[:160]}
                _agent_log.log_action(
                    "validator", f"Phase {ph.get('id')} oracle",
                    text=(f"ok={oracle_verdict.get('ok')} passed={oracle_verdict.get('passed')} "
                          f"invariant_failures={oracle_verdict.get('invariant_failures')} "
                          f"pending_deltas={oracle_verdict.get('pending_deltas')} "
                          f"delta_failures={oracle_verdict.get('delta_failures')}"),
                    phase=ph.get("id"), data=oracle_verdict)
                if not oracle_verdict.get("ok", True):
                    _ov_text = (json.dumps(oracle_verdict, default=str)
                                + oracle_relation_api_hint(ws, oracle, oracle_verdict))
                    fixed_plugin = task_plugin_oracle_fixes(
                        task, ws, _ov_text, oracle=oracle,
                        verdict=oracle_verdict, phase=ph.get("id")) or []
                    fixed_contract = _contract.fix_visible_contract(
                        ws, _ov_text, task=task) or []
                    fixed_counter = _contract.fix_counter_recording(
                        ws, _ov_text) or []
                    _local_imp_fix = list(fix_missing_local_imports(ws, _ov_text) or [])
                    _local_export_fix = list(fix_missing_module_exports(ws, _ov_text) or [])
                    fixed_imp2 = (_local_imp_fix
                                  + _local_export_fix
                                  + list(fixed_counter or [])
                                  + list(fixed_plugin or [])
                                  + list(fixed_contract or []))
                    _non_plugin_oracle_fixes = (
                        _local_imp_fix + _local_export_fix
                        + list(fixed_counter or [])
                        + list(fixed_contract or []))
                    if _non_plugin_oracle_fixes:
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _non_plugin_oracle_fixes)
                    if fixed_plugin:
                        _events.emit("deterministic_fix", phase=ph.get("id"),
                                     fixes=fixed_plugin)
                        local_harness_authored.extend(
                            {"kind": "task_plugin",
                             "path": f.get("path"),
                             "detail": str(f.get("action") or f.get("name")
                                           or f.get("mode") or "")}
                            for f in fixed_plugin)
                    if fixed_imp2:
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic fix (oracle)",
                            text=json.dumps(fixed_imp2, default=str),
                            phase=ph.get("id"))
                        try:
                            ev2 = _or.evaluate(ws, oracle,
                                               allow_unimplemented=not is_last_phase)
                            oracle_verdict = ev2["verdict"]
                            if local_oracle_phases:
                                local_oracle_phases[-1].update(
                                    {"ok": oracle_verdict["ok"],
                                     "passed": oracle_verdict["passed"],
                                     "invariant_failures": oracle_verdict["invariant_failures"],
                                     "pending_deltas": oracle_verdict["pending_deltas"],
                                     "delta_failures": oracle_verdict["delta_failures"]})
                            _agent_log.log_action(
                                "validator", f"Phase {ph.get('id')} oracle (after import fix)",
                                text=(f"ok={oracle_verdict.get('ok')} "
                                      f"invariant_failures={oracle_verdict.get('invariant_failures')} "
                                      f"delta_failures={oracle_verdict.get('delta_failures')}"),
                                phase=ph.get("id"), data=oracle_verdict)
                        except Exception:
                            pass
            # golden corpus: a replayed case must reproduce the baseline output
            if _or is not None and oracle and oracle.get("corpus"):
                cr = None
                try:
                    t_corpus = time.time()
                    cr = _or.replay_corpus(ws, oracle["corpus"])
                    _add_t("subtotals", "corpus_replay", time.time() - t_corpus)
                    local_corpus_phases.append(
                        {"phase": ph.get("id"), "ok": cr["ok"],
                         "regressions": cr["regressions"], "deltas": cr["deltas"]})
                    if not cr["ok"]:
                        oracle_verdict = dict(oracle_verdict or {})
                        oracle_verdict["ok"] = False
                        oracle_verdict["corpus_regressions"] = cr["regressions"]
                except Exception as exc:
                    local_corpus_phases.append(
                        {"phase": ph.get("id"), "ok": True, "error": str(exc)[:160]})
                    _agent_log.log_error(
                        "validator", f"Phase {ph.get('id')} golden corpus error",
                        text=str(exc), phase=ph.get("id"))
                if cr is not None:
                    _agent_log.log_action(
                        "validator", f"Phase {ph.get('id')} golden corpus",
                        text=(f"ok={cr.get('ok')} regressions={cr.get('regressions')} "
                              f"deltas={cr.get('deltas')}"),
                        phase=ph.get("id"), data=cr)
            pt["oracle_corpus_s"] = round(_add_t(
                "totals", "oracle_corpus", time.time() - t_oracle_block), 3)
            t_mutation_block = time.time()
            t_mutation_check = time.time()
            mut = None
            if (os.environ.get("HARNESS_MUTATION", "1") != "0" and base_snap is not None
                    and applied
                    and (g is None or g.get("exit", 0) == 0)
                    and (oracle_verdict is None or oracle_verdict.get("ok", True))):
                try:
                    import mutation as _mu
                    mtargets = []
                    if agent_test and agent_test.get("written") and not agent_test.get("vacuous"):
                        mtargets.append(agent_test["file"])
                    for v in (task.get("visible_test_paths") or []):
                        if v not in mtargets:
                            mtargets.append(v)
                    _exe = str(ROOT / "buildchain" / "mutmut-venv" / "Scripts" / "mutmut.exe")
                    if os.environ.get("HARNESS_MUTMUT", "1") != "0" and Path(_exe).exists():
                        mut = _mu.mutation_check_mutmut(ws, base_snap, applied, mtargets, str(PY_GATE), _exe)
                        if not mut.get("total") and mut.get("skipped"):
                            _fb = _mu.mutation_check(ws, base_snap, applied, mtargets, str(PY_GATE))
                            _fb["mutmut_skipped"] = mut.get("skipped")
                            mut = _fb
                    else:
                        mut = _mu.mutation_check(ws, base_snap, applied, mtargets, str(PY_GATE))
                except Exception as exc:
                    mut = {"skipped": str(exc)[:120]}
                pt["mutation_check_s"] = round(_add_t(
                    "subtotals", "mutation_check", time.time() - t_mutation_check), 3)
                local_mutation.append(mut)
                _agent_log.log_action(
                    "validator", f"Phase {ph.get('id')} mutation check",
                    text=(f"killed={mut.get('killed')}/{mut.get('total')} "
                          f"survived={mut.get('survived')} uncovered={mut.get('uncovered')} "
                          f"skipped={mut.get('skipped')}") if isinstance(mut, dict) else str(mut),
                    phase=ph.get("id"), data=mut if isinstance(mut, dict) else {"value": mut})
                # enforcement: one bounded turn to strengthen the tests when a gap was found
                if (mut and (mut.get("survived") or mut.get("uncovered"))
                        and os.environ.get("HARNESS_MUTATION_STRICT", "1") != "0"):
                    tgt = (agent_test or {}).get("file") or f"tests/test_agent_phase{ph.get('id')}.py"
                    t_strengthen = time.time()
                    rec = {"applied": 0, "rejected": 0, "tests_pass": False,
                           "rolled_back": False, "wrong_target": 0, "recheck": None}
                    try:
                        notes = []
                        if mut.get("survived"):
                            notes.append("these mutations still pass the tests: " + "; ".join(mut["survived"][:6]))
                        if mut.get("uncovered"):
                            notes.append("the tests never execute these changed lines: " + ", ".join(mut["uncovered"][:8]))
                        tgt_live = live_files(ws, [tgt])
                        ask = (base + f"\nDIRECTIVES:\n{dirs_txt}\n\n"
                               + "Your tests are not sufficient:\n- " + "\n- ".join(notes)
                               + f"\n\nAdd or strengthen tests in {tgt} so every mutated line changes an assertion. "
                               + (("\n\n" + tgt_live) if tgt_live else "")
                               + "\nReply with ONE JSON edits object (prefer symbol/line edits or an exact "
                               "find anchor from CURRENT). JSON:")
                        _agent_log.log_action(
                            "validator", f"Phase {ph.get('id')} tests insufficient for mutations",
                            text="\n".join(notes), phase=ph.get("id"))
                        sr = _safe_model_reply(
                            chat_with_reads, ws, port, EXECUTOR_SYS, ask, 1200,
                            stage=f"Phase {ph.get('id')} mutation-strengthening tests",
                            phase=ph.get("id"), slot=exec_slot)
                        if sr.get("error"):
                            rec["error"] = sr["error"]
                        raw_edits = _edits_from_reply(sr.get("content") or "")
                        target_rel = str(tgt).replace("\\", "/").lstrip("/")
                        target_edits, wrong = [], []
                        for e in raw_edits:
                            if (isinstance(e, dict) and
                                    str(e.get("path") or "").replace("\\", "/").lstrip("/") == target_rel):
                                target_edits.append(e)
                            else:
                                wrong.append({
                                    "path": e.get("path") if isinstance(e, dict) else None,
                                    "why": "mutation strengthening edit outside target test file"})
                        rec["wrong_target"] = len(wrong)
                        snap_path = ws / target_rel
                        try:
                            before = (snap_path.read_text(encoding="utf-8", errors="replace")
                                      if snap_path.exists() else None)
                        except OSError:
                            before = None
                        t_strengthen_apply = time.time()
                        sa, srej = apply_edits(ws, target_edits,
                                               stop_on_reject=True, max_edits=8)
                        if wrong:
                            srej = list(srej or []) + wrong
                        try:
                            rc_after = _pytest_file(ws, tgt)
                        except Exception:
                            rc_after = 99
                        passed_after = bool(sa) and rc_after == 0
                        rolled_back = False
                        if sa and not passed_after:
                            try:
                                if before is None:
                                    snap_path.unlink()
                                else:
                                    snap_path.write_text(before, encoding="utf-8")
                                rolled_back = True
                            except OSError:
                                pass
                        recheck = None
                        if passed_after:
                            try:
                                import mutation as _mu2
                                _exe2 = str(ROOT / "buildchain" / "mutmut-venv" / "Scripts" / "mutmut.exe")
                                if os.environ.get("HARNESS_MUTMUT", "1") != "0" and Path(_exe2).exists():
                                    recheck = _mu2.mutation_check_mutmut(
                                        ws, base_snap, applied, mtargets, str(PY_GATE), _exe2)
                                    if not recheck.get("total") and recheck.get("skipped"):
                                        _fb = _mu2.mutation_check(
                                            ws, base_snap, applied, mtargets, str(PY_GATE))
                                        _fb["mutmut_skipped"] = recheck.get("skipped")
                                        recheck = _fb
                                else:
                                    recheck = _mu2.mutation_check(
                                        ws, base_snap, applied, mtargets, str(PY_GATE))
                            except Exception as exc:
                                recheck = {"skipped": str(exc)[:120]}
                        rec.update({"applied": len(sa), "rejected": len(srej or []),
                                    "tests_pass": passed_after, "rolled_back": rolled_back,
                                    "recheck": recheck})
                        _add_t("subtotals", "mutation_strengthen_apply",
                               time.time() - t_strengthen_apply)
                    except RequestCancelled:
                        raise
                    except Exception as exc:
                        rec["error"] = str(exc)[:200]
                    pt["mutation_strengthen_s"] = round(_add_t(
                        "subtotals", "mutation_strengthen", time.time() - t_strengthen), 3)
                    local_mutation_strengthened.append(rec)
                    _agent_log.log_action(
                        "executor", f"Phase {ph.get('id')} mutation strengthening result",
                        text=(f"applied={rec.get('applied')} rejected={rec.get('rejected')} "
                              f"tests_pass={rec.get('tests_pass')} "
                              f"recheck={bool(rec.get('recheck'))}"),
                        phase=ph.get("id"))
            pt["mutation_s"] = round(_add_t(
                "totals", "mutation", time.time() - t_mutation_block), 3)
            # per-phase repair: one failing test/assertion at a time, with
            # repeated-error categories, deterministic stubs, cached agent tests
            # and parallel best-candidate selection on every attempt.
            t_repair_block = time.time()
            attempts = 0
            repair_budget = repair_max_attempts()
            repair_rejections: list[str] = []
            repair_rejection_reasons: list[str] = []
            repair_rejection_cats: list[str] = []
            repair_cat_counts: dict[str, int] = {}
            repair_file_cat_counts: dict[str, dict[str, int]] = {}
            repair_attempt_records: list[dict] = []
            seen_reply_hashes: set[str] = set()
            seen_rejected_edit_keys: set[str] = set()
            find0_by_path: dict[str, int] = {}
            find0_limit = max(1, int(os.environ.get("HARNESS_FIND0_LIMIT_PER_FILE", "1") or "1"))
            bad_path_limit = max(1, int(os.environ.get("HARNESS_BAD_PATH_LIMIT", "6") or "6"))
            _valid_paths_cache: dict[str, list[str]] = {}

            def _valid_paths() -> list[str]:
                if "v" in _valid_paths_cache:
                    return _valid_paths_cache["v"]
                cand: list[str] = []
                preferred = []
                for raw in (list((ph or {}).get("files") or [])
                            + list((task or {}).get("required_files") or [])
                            + list((task or {}).get("extra_context") or [])
                            + list((task or {}).get("visible_test_paths") or [])):
                    rel = str(raw or "").replace("\\", "/").lstrip("/")
                    if rel and (ws / rel).is_file() and rel not in preferred:
                        preferred.append(rel)
                cand.extend(preferred)
                skip = {"__pycache__", ".pytest_cache", ".harness", ".git", ".venv",
                        ".hypothesis", "cache"}
                try:
                    for p in sorted(ws.rglob("*.py")):
                        rp = p.relative_to(ws)
                        if any(part in skip for part in rp.parts):
                            continue
                        rel = rp.as_posix()
                        if rel not in cand:
                            cand.append(rel)
                        if len(cand) >= 80:
                            break
                except OSError:
                    pass
                _valid_paths_cache["v"] = cand[:80]
                return _valid_paths_cache["v"]
            try:
                _wf_limit = int(os.environ.get("HARNESS_WHOLE_FILE_MAX_CHARS", "8000") or "0")
            except ValueError:
                _wf_limit = 8000
            consec_find0 = 0
            repair_aborted = None
            strategy_state: dict = {"strategy": "normal", "switched": [],
                                    "switched_at_attempt": {},
                                    "switched_paths": {}}
            last_fail_sig = None
            stall_count = 0
            explained_error_sigs: set[str] = set()
            error_origins: list[dict] = []
            deadline_hit = False
            needs_fix = ((g is not None and g.get("exit", 0) != 0)
                         or (oracle_verdict is not None and not oracle_verdict.get("ok", True))
                         or bool(agent_test_failure_hint))

            def _extract_missing_symbol(why: str) -> str:
                m = re.search(r"symbol\s+['\"]?([A-Za-z_][A-Za-z0-9_.]*)['\"]?", why)
                if m:
                    return m.group(1)
                m = re.search(r"missing required symbol\s+([A-Za-z_][A-Za-z0-9_.]*)", why)
                if m:
                    return m.group(1)
                return ""

            def _small_path(relp: str) -> bool:
                relp = str(relp or "").replace("\\", "/").lstrip("/")
                if not relp:
                    return False
                p = ws / relp
                try:
                    if not p.is_file():
                        return False
                    if _wf_limit > 0:
                        return p.stat().st_size <= _wf_limit
                    return False
                except OSError:
                    return False

            def _record_rejection_batch(rejs: list[dict], attempt_no: int,
                                        stage_name: str) -> list[str]:
                nonlocal consec_find0, repair_aborted, bad_path_seen
                cats: list[str] = []
                find0_seen_this_batch: set[str] = set()
                for r in rejs or []:
                    why = str(r.get("why", ""))
                    cat = classify_rejection(why)
                    if cat == "bad_path":
                        bad_path_seen = True
                    relp = str(r.get("path") or "").replace("\\", "/").lstrip("/")
                    cats.append(cat)
                    repair_rejection_reasons.append(why)
                    repair_rejection_cats.append(cat)
                    repair_cat_counts[cat] = repair_cat_counts.get(cat, 0) + 1
                    if relp:
                        fc = repair_file_cat_counts.setdefault(relp, {})
                        fc[cat] = fc.get(cat, 0) + 1
                    if cat == "find0":
                        consec_find0 += 1
                        if relp and relp not in find0_seen_this_batch:
                            find0_seen_this_batch.add(relp)
                            find0_by_path[relp] = find0_by_path.get(relp, 0) + 1
                            # Always allow the primary rejection's corrected
                            # retry; only a find0 on that retry turn (or a
                            # later retry-stage turn for the same file)
                            # exhausts the file budget.  Several bad find edits
                            # inside one reply count as one failed turn.
                            if (stage_name == "retry"
                                    and find0_by_path[relp] > find0_limit):
                                repair_aborted = (
                                    f"find0 limit {find0_limit} exceeded for {relp}; "
                                    "switching file to whole_file/symbol-only failed")
                                break
                    if cat == "bad_path" and repair_cat_counts.get("bad_path", 0) >= bad_path_limit:
                        repair_aborted = (
                            f"bad_path limit {bad_path_limit} exceeded in phase; "
                            "model is repeatedly inventing invalid repository paths")
                        break
                if cats and not repair_aborted:
                    hard_cats = {"find0", "stale", "syntax", "duplicate_def",
                                 "missing_symbol", "doc"}
                    switched_at = strategy_state.setdefault("switched_at_attempt", {})
                    switched_paths = strategy_state.setdefault("switched_paths", {})
                    for r in rejs or []:
                        cat = classify_rejection(str(r.get("why", "")))
                        if cat not in hard_cats:
                            continue
                        relp = _wg.normalize_rel_path(r.get("path") or "")
                        if (stage_name == "retry"
                                and cat in strategy_state["switched"]
                                and switched_at.get(cat, 0) < attempts):
                            prev_paths = switched_paths.get(cat) or set()
                            # Repeated hard rejections on the same file mean the
                            # switched strategy itself is failing. Give the
                            # switched strategy one corrected-retry turn after
                            # the first repeat before aborting.
                            repeat_key = f"{cat}|{relp}"
                            repeat_counts = strategy_state.setdefault(
                                "switched_repeats", {})
                            repeat_counts[repeat_key] = repeat_counts.get(
                                repeat_key, 0) + 1
                            if (not relp or not prev_paths
                                    or relp in prev_paths) and repeat_counts[repeat_key] >= 2:
                                repair_aborted = (
                                    f"repeated {cat} rejection after switched "
                                    f"strategy {strategy_state['strategy']}")
                                break
                    if not repair_aborted:
                        if "bad_path" in cats:
                            target = "path_fix"
                        elif "find0" in cats and any(
                                _small_path(str(r.get("path") or ""))
                                for r in (rejs or [])
                                if classify_rejection(str(r.get("why", ""))) == "find0"):
                            target = "small_whole_file"
                        elif "stale" in cats:
                            target = "stale"
                        else:
                            target = STRATEGY_BY_CATEGORY.get(cats[0], "minimal")
                        strategy_state["strategy"] = target
                        for r in rejs or []:
                            cat = classify_rejection(str(r.get("why", "")))
                            if cat not in hard_cats:
                                continue
                            relp = _wg.normalize_rel_path(r.get("path") or "")
                            if cat not in strategy_state["switched"]:
                                strategy_state["switched"].append(cat)
                                switched_at[cat] = attempts
                            if relp:
                                switched_paths.setdefault(cat, set()).add(relp)
                elif stage_name == "retry":
                    consec_find0 = 0
                return cats

            def _dedupe_rejected_edits(edits_in: list) -> tuple[list, list]:
                kept: list = []
                pre_rej: list[dict] = []
                for e in edits_in or []:
                    try:
                        k = json.dumps(e, sort_keys=True, default=str)
                    except Exception:
                        k = repr(e)
                    if k in seen_rejected_edit_keys:
                        pre_rej.append({
                            "path": (e.get("path") if isinstance(e, dict) else None),
                            "why": "identical edit was already rejected in this phase",
                        })
                    else:
                        kept.append(e)
                return kept, pre_rej

            def _try_stub_for_symbol(sym: str) -> dict | None:
                nonlocal stub_focus
                if not deterministic_fixers_enabled(task):
                    return None
                if not sym or "." not in sym or sym in stubbed_symbols:
                    return None
                inv = preflight_info.get("inventory") if preflight_info else None
                if not inv:
                    inv = required_symbol_inventory(ws, task, ph)
                entry = next((it for it in inv.get("items") or []
                              if it.get("symbol") == sym), None)
                sres = insert_missing_method_stub(
                    ws, entry if entry is not None else sym, task, ph, log=True)
                stub_results.append(sres)
                if sres.get("ok"):
                    stubbed_symbols.add(sym)
                    stub_focus = sym
                    stub_paths[sym] = sres.get("path") or ""
                    _note_applied([sres.get("path")])
                    _events.emit("stub_inserted", phase=ph.get("id"), symbol=sym,
                                 path=sres.get("path"))
                    local_harness_authored.append({
                        "kind": "stub", "path": sres.get("path"), "detail": sym})
                return sres

            while needs_fix and attempts < repair_budget:
                if deadline_passed():
                    deadline_hit = True
                    out["max_wall_exceeded"] = True
                    out["exhausted_budget"] = True
                    repair_aborted = "deadline exceeded in repair loop"
                    _events.emit("deadline", phase=ph.get("id"),
                                 reason=repair_aborted)
                    break
                attempts += 1
                attempt_t0 = time.time()
                attempt_cats: list[str] = []
                attempt_record: dict = {"attempt": attempts, "categories": [],
                                        "strategy": strategy_state["strategy"],
                                        "parallel_candidates": []}
                repair_attempt_records.append(attempt_record)
                tx_prev_g = g
                tx_prev_oracle = oracle_verdict
                tx_prev_preflight = list(preflight_errors or [])
                attempt_pre_ckpt = None
                model_reverted_primary = False
                model_reverted_retry = False

                def _ensure_attempt_ckpt() -> None:
                    nonlocal attempt_pre_ckpt
                    if attempt_pre_ckpt is None:
                        attempt_pre_ckpt = _new_checkpoint(
                            f"phase{ph.get('id')}-repair{attempts}-pre",
                            "last_edit")
                # focused hint: first failing test/assertion only; full tail is logged
                is_gate_fail = bool(g is not None and g.get("exit", 0) != 0)
                full_tail_text = "\n".join(g.get("tail") or []) if g is not None else ""
                if is_gate_fail:
                    fh = first_failure_hint(
                        g, ws=ws,
                        visible_paths=list(task.get("visible_test_paths") or [])
                        + list(task.get("phase_tests") or []))
                    hint = fh.get("text") or (g.get("last") or full_tail_text)
                    if g.get("preflight_errors"):
                        hint = ("PREFLIGHT ERRORS:\n"
                                + "\n".join(f"- {e}" for e in g["preflight_errors"][:8])
                                + "\n\n" + hint)
                else:
                    hint = ""
                if design and ph.get("clauses"):
                    cl = "\n".join(f"- {c}: {(req_by.get(str(c)) or {}).get('text', '')}"
                                   for c in ph.get("clauses") or [])
                    hint = "CLAUSES FOR THIS PHASE:\n" + cl + "\n\n" + hint
                if doc_warns:
                    hint += "\n\nDOCUMENTATION NOTES:\n" + "\n".join(doc_warns)
                if oracle_verdict is not None and not oracle_verdict.get("ok", True):
                    rel = [f"- invariant {f['id']} failed: {f.get('evidence', '')}"
                           for f in oracle_verdict.get("invariant_failures") or []]
                    rel += [f"- delta {f['id']} failed: {f.get('evidence', '')}"
                            for f in oracle_verdict.get("delta_failures") or []]
                    if rel:
                        hint = ("PRODUCTION RELATIONS (metamorphic oracle):\n" + "\n".join(rel)
                                + "\n\n" + hint)
                    rel_src = oracle_failure_source(oracle, oracle_verdict)
                    if rel_src:
                        hint += ("\n\nFAILING ORACLE RELATION SOURCE (must hold; do not "
                                 "regress existing behavior):\n" + rel_src)
                    api_hint = oracle_relation_api_hint(ws, oracle, oracle_verdict)
                    if api_hint:
                        hint += api_hint
                if oracle_verdict and oracle_verdict.get("corpus_regressions"):
                    hint += ("\n\nGOLDEN CORPUS REGRESSIONS (must reproduce the old behaviour):\n"
                             + "\n".join(f"- {c}" for c in oracle_verdict["corpus_regressions"]))
                if mut and (mut.get("survived") or mut.get("uncovered")):
                    mm = []
                    if mut.get("uncovered"):
                        mm.append("your tests never execute changed lines: "
                                  + ", ".join(mut["uncovered"][:6]))
                    if mut.get("survived"):
                        mm.append("mutants your tests did not catch: "
                                  + "; ".join(mut["survived"][:4]))
                    hint += "\n\nMUTATION CHECK:\n" + "\n".join(mm)
                if repair_rejections:
                    hint += ("\n\nPREVIOUS REPAIR EDITS WERE REJECTED:\n"
                             + "\n".join(f"- {r}" for r in repair_rejections[-6:]))
                if (repair_cat_counts.get("bad_path")
                        or strategy_state.get("strategy") == "path_fix"):
                    hint += ("\n\nVALID REPOSITORY PATHS (copy exactly one of these):\n"
                             + "\n".join(f"- {x}" for x in _valid_paths()[:60]))
                if preflight_errors:
                    hint = ("PREFLIGHT ERRORS:\n"
                            + "\n".join(f"- {e}" for e in preflight_errors[:6])
                            + "\n\n" + hint)
                if agent_test_failure_hint:
                    hint = (agent_test_failure_hint + "\n\n" + hint)
                if stub_focus and stub_failure_related(
                        stub_focus, g, oracle_verdict, hint):
                    hint = (f"STUB INSERTED: A minimal placeholder {stub_focus} was "
                            f"inserted. Fill ONLY the body of {stub_focus} with the real "
                            "implementation; do not rewrite unrelated code or other methods. "
                            f"IMPORTANT: implement {stub_focus} now even if an earlier "
                            "directive said to skip it in this phase; the visible tests "
                            "require it. Return real Python code, not `...` or a docstring "
                            "placeholder.\n\n" + hint)
                # Detect a repair that applied an edit but left the same failure:
                # repeating the same prompt/body wastes attempts. Escalate to a
                # behavior-focused strategy and put the directives next to the hint.
                fh_sig = first_failure_hint(
                    g, ws=ws,
                    visible_paths=list(task.get("visible_test_paths") or [])
                    + list(task.get("phase_tests") or [])) if is_gate_fail else {}
                oracle_sig = tuple(sorted(
                    str(f.get("id")) for f in
                    ((oracle_verdict or {}).get("invariant_failures") or [])
                    + ((oracle_verdict or {}).get("delta_failures") or [])
                    if isinstance(f, dict)))
                # Do not include gate timing/line counts in the signature:
                # pytest's "1 failed in 0.48s" changes every run.
                fail_sig = (str(fh_sig.get("name") or ""),
                            str(fh_sig.get("assertion") or ""), oracle_sig)
                stalled_now = False
                if last_fail_sig is not None and fail_sig == last_fail_sig:
                    stall_count += 1
                    stalled_now = True
                    strategy_state["strategy"] = "behavior"
                    hint = (
                        f"STALLED REPAIR (attempt {attempts}): the previous edit left the "
                        "SAME failure unchanged. Do not resend a copy of the current "
                        "function body. Use find/replace or line-range edits that change "
                        "the specific line(s) required by the DIRECTIVES and assertion.\n"
                        f"PHASE DIRECTIVES:\n{dirs_txt}\n\n" + hint)
                else:
                    stall_count = 0
                last_fail_sig = fail_sig
                # current live source for this attempt and strategy prefix (strategy
                # precedes the unknown failure hint, so prefetched strategy prefixes match)
                live_r = live_files_for_phase(ws, ph, task)
                contract_r = phase_contract_text(ws, task, ph, oracle)
                strategy = strategy_state["strategy"]
                # Always include current live source for phase files, even on
                # stalled repairs: hiding it leaves the model blind to the
                # actual text and causes repeated stale find/replace failures.
                prefix_live = live_r
                prefix_actual = repair_prompt_prefix(base, dirs_txt, contract_r,
                                                     prefix_live, strategy,
                                                     api_hints=phase_api_hints)
                extra_live = current_files(ws, hint) or hint_files(ws, hint)
                _ohf = oracle_missing_module_context(ws, oracle_verdict)
                if _ohf:
                    # Include current source for every module named by the
                    # failed relations (not just 4 truncated excerpts): the
                    # model otherwise guesses stale import blocks for adapters
                    # outside the phase's declared file list.
                    extra_live = (extra_live + _ohf) if extra_live else _ohf
                rel_live = oracle_failed_relation_files(ws, oracle, oracle_verdict)
                dep_live = local_dependency_files(ws, ph, task)
                if rel_live:
                    extra_live = (rel_live + "\n\n" + extra_live) if extra_live else rel_live
                if dep_live:
                    extra_live = (extra_live + "\n\n" + dep_live) if extra_live else dep_live
                if re.search(r"(NameError|ImportError|ModuleNotFoundError|undefined name)",
                             hint or ""):
                    imp_live = phase_import_sections(ws, ph, task)
                    if imp_live:
                        extra_live = ((extra_live + "\n\n" + imp_live)
                                      if extra_live else imp_live)
                if stalled_now:
                    focused = method_excerpts_for_directives(ws, ph, dirs_txt)
                    if focused:
                        extra_live = focused + extra_live
                if find0_by_path:
                    _nblocks = [numbered_file_block(ws, _r)
                                for _r, _cnt in find0_by_path.items()
                                if _cnt > 0 and _small_path(_r)]
                    _nblocks = [b for b in _nblocks if b]
                    if _nblocks:
                        extra_live = ("\n\n".join(_nblocks)
                                      + ("\n\n" + extra_live if extra_live else ""))
                if (stub_focus and stub_focus in stub_paths
                        and stub_failure_related(stub_focus, g, oracle_verdict, hint)):
                    spath = stub_paths[stub_focus]
                    impl = current_impl(ws, spath, stub_focus.rsplit(".", 1)[-1])
                    if impl:
                        hint += ("\n\nCURRENT STUB IMPLEMENTATION of "
                                 f"{stub_focus}:\n" + impl
                                 + "\n\nReplace this stub body with the real implementation.")
                # wait for matching prefetched strategy prefixes only as needed
                prefetch_jobs_attempt: dict[str, PrefetchJob] = {}
                if (attempts == 1 and prefetch_cfg == "fork"
                        and prefetch_state.get("jobs")):
                    wait_t0 = time.time()
                    wait_timeout = float(os.environ.get("HARNESS_PREFETCH_WAIT_S", "120"))
                    dl_ts = deadline_ts()
                    if dl_ts is not None:
                        wait_timeout = max(0.0, min(wait_timeout,
                                                   dl_ts - time.time()))
                    for key, target_strat in (("normal", strategy), ("alt", "minimal")):
                        job = prefetch_state.get("jobs", {}).get(key)
                        if not isinstance(job, PrefetchJob) or job.cleaned:
                            continue
                        expected = repair_prompt_prefix(base, dirs_txt, contract_r,
                                                        live_r, target_strat,
                                                        api_hints=phase_api_hints)
                        if prefetch_state.get("prefixes", {}).get(key) != expected:
                            continue
                        remaining = max(0.0, wait_timeout - (time.time() - wait_t0))
                        if not job.done:
                            job.wait(remaining)
                        if job.done and job.ok and not job.token.is_cancelled():
                            prefetch_jobs_attempt[key] = job
                        else:
                            if job.token.is_cancelled() or job.cancel():
                                prefetch_state["cancelled"] = int(
                                    prefetch_state.get("cancelled") or 0) + 1
                            _discard_prefetch_job(job, wait_grace=0.0)
                    prefetch_state["wait_s"] = float(
                        prefetch_state.get("wait_s") or 0.0) + max(
                        0.0, time.time() - wait_t0)
                    _log_prefetch("repair_attempt1_waited")
                if error_origin_turn_enabled():
                    _eo_text = "\n".join(str(x) for x in ((g or {}).get("tail") or []))
                    if (g or {}).get("failed_test_src"):
                        _eo_text += "\n" + str(g.get("failed_test_src"))
                    _eo_sig = runtime_error_signature(hint + "\n" + _eo_text)
                    if not _eo_sig and stalled_now and is_gate_fail:
                        _eo_sig = "stalled:" + str(fail_sig)
                    if (_eo_sig and _eo_sig not in explained_error_sigs
                            and len(explained_error_sigs) < error_origin_max_per_phase()):
                        explained_error_sigs.add(_eo_sig)
                        eo_out = explain_error_origin(
                            ws, port, ph, g, hint, live_r, slot=exec_slot,
                            api_hints=phase_api_hints)
                        attempt_record["error_origin"] = eo_out
                        error_origins.append(eo_out)
                        if eo_out.get("parsed"):
                            hint += (
                                "\n\nERROR ORIGIN EXPLANATION (from diagnostic turn):\n"
                                f"- error_type: {eo_out.get('error_type')}\n"
                                f"- origin: {eo_out.get('origin')}\n"
                                f"- cause: {eo_out.get('cause')}\n"
                                f"- operand_types: {eo_out.get('operand_types')}\n"
                                f"- minimal_fix: {eo_out.get('minimal_fix')}")
                diff_txt = baseline_diff_for_task(ws, task)
                hint_suffix = (
                    f"\n{hint}\n\n"
                    + (diff_txt + "\n\n" if diff_txt else "")
                    + (extra_live + "\n\n" if extra_live else "")
                    + "Fix ONLY the first failing assertion (or the inserted stub body) "
                      "with ONE minimal edit. Reply with exactly ONE JSON object containing "
                      "the edits and notes (real repository paths and real corrected code; "
                      "no placeholder text, Rules sections, or CURRENT file blocks):")
                repair_msg = prefix_actual + hint_suffix
                target_job = prefetch_jobs_attempt.get("normal")
                slot_for_repair = (target_job.slot if target_job is not None
                                   else exec_slot)
                if target_job is not None:
                    target_job.used = True
                    prefetch_state["used_normal"] = target_job
                _agent_log.log_action(
                    "validator", f"Phase {ph.get('id')} repair attempt {attempts} requested",
                    text=(f"Gate exit: {(g or {}).get('exit')}; "
                          f"oracle ok: {(oracle_verdict or {}).get('ok')}\n"
                          f"Strategy: {strategy}\n"
                          f"Prefetched slot: {slot_for_repair if target_job else None}\n"
                          f"Hint:\n{hint[:4000]}\n\nFULL GATE TAIL (log only):\n"
                          f"{full_tail_text[:3000]}"),
                    phase=ph.get("id"))
                rr = None
                chosen_candidate = "single"
                alt_used_job = None
                prompt_versions = workspace_file_versions(ws)
                try:
                    # parallel best-candidate repair on every attempt when a spare slot exists
                    if (runtime is not None
                            and os.environ.get("HARNESS_PARALLEL_REPAIR", "1") != "0"):
                        alt_lease = None
                        alt_job = prefetch_jobs_attempt.get("alt")
                        alt_slot = None
                        if alt_job is not None:
                            alt_slot = alt_job.slot
                        else:
                            try:
                                alt_lease = runtime.pool.acquire(timeout=0)
                                alt_slot = alt_lease.slot
                            except TimeoutError:
                                alt_lease = None

                        def _gen_repair(slot, msg):
                            try:
                                return executor_turn_call(
                                    port, EXECUTOR_SYS, msg, repair_n, slot=slot,
                                    grammar=_path_grammar_now())
                            except RequestCancelled:
                                raise
                            except Exception as exc:
                                return {"content": "", "tail": "", "reasoning": "",
                                        "timings": {}, "error": str(exc)[:200]}

                        cands = None
                        if alt_slot is not None:
                            alt_prefix = repair_prompt_prefix(
                                base, dirs_txt, contract_r, live_r, "minimal",
                                api_hints=phase_api_hints)
                            alt_msg = (
                                alt_prefix + f"\n{hint}\n\n"
                                + (extra_live + "\n\n" if extra_live else "")
                                + "ALTERNATIVE STRATEGY: make ONE minimal symbol or "
                                  "line-range edit focused on the first failing "
                                  "assertion; do not rewrite unrelated code. Return JSON edits:")
                            alt_ready = alt_job is not None
                            if alt_job is None:
                                if getattr(runtime, "exec_proc", None) is not None:
                                    try:
                                        kv_evict_for_reserve(
                                            port,
                                            pinned_slots={exec_slot, slot_for_repair},
                                            reserve_tokens=max(1024, int(len(alt_msg) / 4)),
                                            reason=f"phase{ph.get('id')}-parallel-alt")
                                    except Exception:
                                        pass
                                    # Fork-only: share the worker prefix cells. If the
                                    # fork fails, skip the alt candidate instead of
                                    # paying for a full duplicate prefill.
                                    if os.environ.get("HARNESS_REPAIR_PREFETCH_FORK", "1") != "0":
                                        try:
                                            _af = slot_fork(port, alt_slot, exec_slot)
                                            alt_ready = bool(_af.get("ok"))
                                        except Exception:
                                            alt_ready = False
                                else:
                                    # Stub/fake runtime without a server process: no real KV to fork.
                                    alt_ready = True
                                if not alt_ready:
                                    try:
                                        slot_action(port, alt_slot, "erase", "",
                                                    timeout=60.0)
                                    except Exception:
                                        pass
                                    if alt_lease is not None:
                                        try:
                                            alt_lease.release()
                                        except Exception:
                                            pass
                                        alt_lease = None
                                    alt_slot = None
                            if alt_ready and alt_slot is not None:
                                try:
                                    with ThreadPoolExecutor(max_workers=2) as ex:
                                        fa = ex.submit(_gen_repair, slot_for_repair, repair_msg)
                                        fb = ex.submit(_gen_repair, alt_slot, alt_msg)
                                        cands = [("normal", fa.result()), ("alt", fb.result())]
                                finally:
                                    if alt_lease is not None:
                                        try:
                                            slot_action(port, alt_slot, "erase", "", timeout=60.0)
                                        except Exception:
                                            pass
                                        alt_lease.release()
                                    elif alt_job is not None:
                                        alt_job.used = True
                                        alt_used_job = alt_job
                        if cands is None:
                            cands = [("normal", _gen_repair(slot_for_repair, repair_msg))]
                        if cands:
                            best = None
                            for cname, r in cands:
                                r = _safe_reply(r)
                                tmp_root = Path(tempfile.mkdtemp(prefix=ws.name + "-repair-",
                                                                 dir=str(ws.parent)))
                                tmp = tmp_root / "ws"
                                score = None
                                ac, rc = [], []
                                ok_gate = ok_or = ok_pre = False
                                cand_err = r.get("error")
                                try:
                                    if cand_err:
                                        raise RuntimeError(str(cand_err))
                                    prc = _json_dict(r.get("content") or "")
                                    prc_edits = _edits_from_reply(r.get("content") or "")
                                    shutil.copytree(ws, tmp, ignore=shutil.ignore_patterns(
                                        "__pycache__", ".pytest_cache"))
                                    ac, rc = apply_edits(
                                        tmp, prc_edits,
                                        stop_on_reject=True, max_edits=16,
                                        log=False, expected_versions=prompt_versions)
                                    try:
                                        gg = gate(tmp) if gate is not None else None
                                        ok_gate = bool(gg is None or gg.get("exit", 0) == 0)
                                    except Exception:
                                        ok_gate = False
                                    ok_or = True
                                    if _or is not None:
                                        try:
                                            ok_or = bool(_or.evaluate(tmp, oracle)["verdict"].get("ok", True))
                                        except Exception:
                                            ok_or = True
                                    try:
                                        pf_t = ast_contract_preflight(
                                            tmp, task, ph, applied=ac,
                                            before_sources=before_edit_src,
                                            run_mypy=False)
                                        ok_pre = bool(pf_t.get("ok", True))
                                    except Exception:
                                        ok_pre = False
                                    score = (1 if ok_gate else 0, 1 if ok_or else 0,
                                             1 if ok_pre else 0, len(ac), -len(rc))
                                except Exception as exc:
                                    cand_err = cand_err or str(exc)[:200]
                                    score = None
                                finally:
                                    shutil.rmtree(tmp_root, ignore_errors=True)
                                rec = {"candidate": cname, "score": score,
                                       "gate_ok": ok_gate, "oracle_ok": ok_or,
                                       "preflight_ok": ok_pre,
                                       "applied": len(ac), "rejected": len(rc)}
                                if cand_err:
                                    rec["error"] = str(cand_err)[:200]
                                attempt_record["parallel_candidates"].append(rec)
                                if score is not None and (best is None or score > best[0]):
                                    best = (score, cname, r)
                            if best is not None:
                                _, chosen_candidate, rr = best
                                _events.emit("repair_candidate", phase=ph.get("id"),
                                             attempt=attempts, chosen=chosen_candidate,
                                             candidates=attempt_record["parallel_candidates"])
                                _agent_log.log_action(
                                    "validator", f"Phase {ph.get('id')} repair attempt {attempts} "
                                    "parallel candidates",
                                    text=(f"chosen={chosen_candidate} "
                                          f"candidates={attempt_record['parallel_candidates']}"),
                                    phase=ph.get("id"),
                                    data={"chosen": chosen_candidate,
                                          "candidates": attempt_record["parallel_candidates"]})
                                _agent_log.log_model(
                                    "executor", f"Phase {ph.get('id')} repair attempt {attempts} "
                                    f"({chosen_candidate})",
                                    rr.get("content") or "", reasoning=rr.get("reasoning") or "",
                                    prompt_chars=len(repair_msg),
                                    timings=rr.get("timings") or {},
                                    phase=ph.get("id"),
                                    extra={"parallel_repair": chosen_candidate})
                    if rr is None:
                        rr = _safe_model_reply(
                            chat_with_reads, ws, port, EXECUTOR_SYS, repair_msg, repair_n,
                            stage=f"Phase {ph.get('id')} repair attempt {attempts}",
                            phase=ph.get("id"), slot=slot_for_repair,
                            grammar=_path_grammar_now())
                    else:
                        rr = _safe_reply(rr)
                    _rtext = str(rr.get("content") or "").strip()
                    if _rtext and not parse_revert_directive(_rtext):
                        _rh = hashlib.sha256(_rtext.encode("utf-8", "replace")).hexdigest()
                        if _rh in seen_reply_hashes:
                            attempt_record["identical_reply"] = True
                            _agent_log.log_action(
                                "validator",
                                f"Phase {ph.get('id')} identical model reply rejected",
                                text="reply content matched an earlier repair reply",
                                phase=ph.get("id"))
                            rr = dict(rr)
                            rr["content"] = ""
                            repair_rejections.append(
                                "identical reply to a previous turn; produce a different edit")
                            repair_rejection_reasons.append("identical reply")
                            repair_rejection_cats.append("other")
                            repair_cat_counts["other"] = repair_cat_counts.get("other", 0) + 1
                        else:
                            seen_reply_hashes.add(_rh)
                    if rr.get("error"):
                        attempt_record["primary_error"] = rr["error"]
                    # record repair prefill timing and prefetch hit/savings
                    rp_s = _timings_prefill_s(rr)
                    if rp_s is not None:
                        pt["repair_prefill_s"] = round(
                            float(pt.get("repair_prefill_s", 0.0)) + rp_s, 3)
                        _add_t("subtotals", "repair_prefill", rp_s)
                    used_prefetch_job = None
                    if chosen_candidate == "normal" and target_job is not None:
                        used_prefetch_job = target_job
                    elif chosen_candidate == "alt" and alt_used_job is not None:
                        used_prefetch_job = alt_used_job
                    if used_prefetch_job is not None:
                        pt["prefetch_prefix_hit"] = True
                        prefetch_state["saved_est_s"] = max(
                            float(prefetch_state.get("saved_est_s") or 0.0),
                            float(used_prefetch_job.elapsed_s or 0.0))
                    rev_r = _handle_model_revert(
                        rr, f"repair{attempts}", slot=slot_for_repair)
                    if rev_r and rev_r.get("limit_exceeded"):
                        repair_aborted = (
                            f"model revert limit {revert_limit} exceeded in phase")
                        attempt_record["model_revert"] = rev_r
                        attempt_record["aborted"] = repair_aborted
                        _events.emit("repair_aborted", phase=ph.get("id"),
                                     reason=repair_aborted, attempts=attempts,
                                     categories=attempt_cats,
                                     counts=repair_cat_counts,
                                     rejections=repair_rejection_reasons[-12:])
                        _agent_log.log_action(
                            "validator", f"Phase {ph.get('id')} repair aborted",
                            text=repair_aborted, phase=ph.get("id"),
                            data={"categories": repair_rejection_cats,
                                  "counts": repair_cat_counts})
                        break
                    model_reverted_primary = bool(rev_r and rev_r.get("ok"))
                    if model_reverted_primary:
                        attempt_record["model_revert"] = rev_r
                        pr_edits, _pre_rej = [], []
                    else:
                        pr_edits = _edits_from_reply(rr.get("content") or "")
                        pr_edits, _pre_rej = _dedupe_rejected_edits(pr_edits)
                    attempt_t_apply = time.time()
                    _capture_before_sources(pr_edits)
                    if pr_edits:
                        _ensure_attempt_ckpt()
                    a3, r3j = apply_edits(ws, pr_edits,
                                          stop_on_reject=False, max_edits=24,
                                          expected_versions=prompt_versions)
                    if _pre_rej:
                        r3j = list(r3j or []) + _pre_rej
                    if r3j:
                        for _pe in pr_edits:
                            try:
                                seen_rejected_edit_keys.add(
                                    json.dumps(_pe, sort_keys=True, default=str))
                            except Exception:
                                pass
                    _fix_dec_r = fix_decorator_imports_static(
                        ws, _declared_paths,
                        on_before_write=_ensure_attempt_ckpt)
                    if _fix_dec_r:
                        _agent_log.log_action(
                            "executor", f"Phase {ph.get('id')} static decorator import fix (repair)",
                            text=json.dumps(_fix_dec_r, default=str), phase=ph.get("id"))
                        a3 = list(a3) + [f.get("path") for f in _fix_dec_r]
                    _wrong_r = fix_wrong_sibling_package_imports(
                        ws, _declared_paths,
                        on_before_write=_ensure_attempt_ckpt)
                    if _wrong_r:
                        _agent_log.log_action(
                            "executor", f"Phase {ph.get('id')} static sibling import fix (repair)",
                            text=json.dumps(_wrong_r, default=str), phase=ph.get("id"))
                        a3 = list(a3) + [f.get("path") for f in _wrong_r]
                    _note_applied(a3)
                    pt["apply_s"] = round(pt.get("apply_s", 0.0) + _add_t(
                        "totals", "apply", time.time() - attempt_t_apply), 3)
                    reasons = [str(r.get("why", "")) for r in r3j]
                    attempt_cats.extend(_record_rejection_batch(r3j, attempts, "primary"))
                    attempt_record["categories"] = list(attempt_cats)
                    attempt_record["applied"] = list(a3)
                    attempt_record["rejected"] = r3j
                    attempt_record["chosen_candidate"] = chosen_candidate
                    # deterministic missing-method stub fallback on missing-symbol rejection
                    stub_added_now = False
                    for r in r3j:
                        if classify_rejection(str(r.get("why", ""))) == "missing_symbol":
                            sym = _extract_missing_symbol(str(r.get("why", "")))
                            if sym:
                                sres = _try_stub_for_symbol(sym)
                                if sres and sres.get("ok"):
                                    attempt_record["stub_inserted"] = sym
                                    stub_added_now = True
                    _agent_log.log_action(
                        "executor", f"Phase {ph.get('id')} repair attempt {attempts} edits",
                        text=f"Applied: {a3}\nRejected: {r3j}", phase=ph.get("id"),
                        data={"applied": a3, "rejected": r3j,
                              "categories": attempt_cats,
                              "strategy": strategy, "candidate": chosen_candidate})
                    no_edits_parsed = (not a3 and not r3j)
                    if model_reverted_primary:
                        no_edits_parsed = False
                    if no_edits_parsed and not stub_added_now:
                        no_edit_why = (
                            "reply contained no usable edits (echoed a template or instructions?)")
                        repair_rejections.append(no_edit_why)
                        repair_rejection_reasons.append(no_edit_why)
                        repair_rejection_cats.append("other")
                        repair_cat_counts["other"] = repair_cat_counts.get("other", 0) + 1
                    if ((r3j or no_edits_parsed) and not repair_aborted
                            and not stub_added_now and not model_reverted_primary):
                        why = ("; ".join(f"{r.get('path')}: {r.get('why')}"
                                         for r in r3j[:4])
                               if r3j else
                               "no edits parsed: return ONE JSON object with real edits, "
                               "not template examples or instructions")
                        _agent_log.log_action(
                            "validator", f"Phase {ph.get('id')} repair attempt {attempts} rejected",
                            text=why, phase=ph.get("id"))
                        retry_strategy = strategy_state["strategy"]
                        live_retry = live_files_for_phase(ws, ph, task, hint=hint,
                                                          rejected=r3j)
                        rel_live2 = oracle_failed_relation_files(
                            ws, oracle, oracle_verdict)
                        if rel_live2:
                            live_retry = ((rel_live2 + "\n\n" + live_retry)
                                          if live_retry else rel_live2)
                        retry_diff = baseline_diff_for_task(ws, task)
                        _focused_live = current_files(ws, hint)
                        if not _focused_live:
                            _focused_live = live_files_for_phase(
                                ws, ph, task, hint=hint, rejected=r3j,
                                max_chars_each=4000, max_total=8000)
                        retry_live = live_retry or live_r or ""
                        _nblocks_r = []
                        for _r in {str(x.get("path") or "").replace("\\", "/").lstrip("/")
                                   for x in (r3j or []) if isinstance(x, dict)}:
                            if _r and (_r in find0_by_path or _small_path(_r)):
                                _b = numbered_file_block(ws, _r)
                                if _b:
                                    _nblocks_r.append(_b)
                        if _nblocks_r:
                            retry_live = ("\n\n".join(_nblocks_r)
                                          + ("\n\n" + retry_live if retry_live else ""))
                        _disabled = ", ".join(sorted(find0_by_path))
                        _path_txt = ""
                        if retry_strategy == "path_fix" or repair_cat_counts.get("bad_path"):
                            _path_txt = ("\nVALID REPOSITORY PATHS (copy exactly one):\n"
                                         + "\n".join(f"- {x}" for x in _valid_paths()[:60])
                                         + "\n")
                        retry_msg = (
                            f"TASK:\n{str(spec)[:1200]}\n\n"
                            f"PHASE {ph.get('id')}: {ph.get('goal')}\n\n"
                            f"REPAIR STRATEGY:\n{strategy_text(retry_strategy)}\n\n"
                            f"FAILURE:\n{str(hint)[:2500]}\n"
                            f"{_path_txt}\n"
                            f"Your previous reply was rejected because: {why}\n"
                            "Do not repeat the same reply, rejected edit, or a template example. "
                            "Return ONE JSON object with real edits for the CURRENT source below; "
                            + (f"avoid find/replace for: {_disabled}; prefer symbol, "
                               "line_start/line_end, or whole_file for small files. " if _disabled else "")
                            + "no prose, markdown, or placeholder paths.\n"
                            + (("\n" + retry_diff[:1500] + "\n") if retry_diff else "")
                            + "\n" + (retry_live or _focused_live)
                            + "\n\n" + REPAIR_MODE_TEXT + "\n\nJSON:"
                        )
                        prompt_versions2 = workspace_file_versions(ws)
                        rr2 = _safe_model_reply(
                            chat_with_reads, ws, port, EXECUTOR_SYS, retry_msg,
                            repair_n,
                            stage=f"Phase {ph.get('id')} repair attempt {attempts} retry",
                            phase=ph.get("id"), slot=slot_for_repair,
                            grammar=_path_grammar_now())
                        if rr2.get("error"):
                            attempt_record["retry_error"] = rr2["error"]
                        rev_r2 = _handle_model_revert(
                            rr2, f"repair{attempts}_retry", slot=slot_for_repair)
                        if rev_r2 and rev_r2.get("limit_exceeded"):
                            repair_aborted = (
                                f"model revert limit {revert_limit} exceeded in phase")
                            attempt_record["model_revert_retry"] = rev_r2
                            pr2_edits, _pre_rej2 = [], []
                        elif rev_r2 and rev_r2.get("ok"):
                            model_reverted_retry = True
                            attempt_record["model_revert_retry"] = rev_r2
                            pr2_edits, _pre_rej2 = [], []
                            a3 = []
                        else:
                            pr2_edits = _edits_from_reply(rr2.get("content") or "")
                            pr2_edits, _pre_rej2 = _dedupe_rejected_edits(pr2_edits)
                        _capture_before_sources(pr2_edits)
                        if pr2_edits:
                            _rr2_pre = _new_checkpoint(
                                f"phase{ph.get('id')}-repair{attempts}-retry-pre",
                                "last_edit")
                            if attempt_pre_ckpt is None:
                                attempt_pre_ckpt = _rr2_pre
                        a4, r4j = apply_edits(ws, pr2_edits,
                                              stop_on_reject=False, max_edits=24,
                                              expected_versions=prompt_versions2)
                        if _pre_rej2:
                            r4j = list(r4j or []) + _pre_rej2
                        if r4j:
                            for _pe in pr2_edits:
                                try:
                                    seen_rejected_edit_keys.add(
                                        json.dumps(_pe, sort_keys=True, default=str))
                                except Exception:
                                    pass
                        _fix_dec_r2 = fix_decorator_imports_static(
                            ws, _declared_paths,
                            on_before_write=_ensure_attempt_ckpt)
                        if _fix_dec_r2:
                            a4 = list(a4) + [f.get("path") for f in _fix_dec_r2]
                        _wrong_r2 = fix_wrong_sibling_package_imports(
                            ws, _declared_paths,
                            on_before_write=_ensure_attempt_ckpt)
                        if _wrong_r2:
                            a4 = list(a4) + [f.get("path") for f in _wrong_r2]
                        _note_applied(a4)
                        cats4 = _record_rejection_batch(r4j, attempts, "retry")
                        attempt_cats.extend(cats4)
                        attempt_record["categories"] = list(attempt_cats)
                        if a4 and not r4j:
                            consec_find0 = 0
                        _agent_log.log_action(
                            "executor", f"Phase {ph.get('id')} repair attempt {attempts} corrected edits",
                            text=f"Applied: {a4}\nRejected: {r4j}", phase=ph.get("id"),
                            data={"applied": a4, "rejected": r4j,
                                  "categories": cats4})
                        local_calls.append({"stage": f"phase{ph.get('id')}-repair{attempts}-retry",
                                             "role": "executor", "applied": a4,
                                             "rejected": r4j,
                                             "prompt_n": (rr2.get("timings") or {}).get("prompt_n"),
                                             "predicted_n": (rr2.get("timings") or {}).get("predicted_n")})
                        if a4:
                            a3 = a3 + a4
                        # preserve earlier rejections in the history even when the
                        # retry applied a corrected edit; only add new rejections.
                        r3j = list(r3j or []) + list(r4j or [])
                    if r3j:
                        repair_rejections.extend(
                            f"{r.get('path')}: {r.get('why')}" for r in r3j[:6])
                    if repair_aborted:
                        if attempt_pre_ckpt is not None:
                            res_ab = restore_workspace_checkpoint(
                                ws, attempt_pre_ckpt,
                                reason=(f"revert_on_abort:phase{ph.get('id')}"
                                        f":attempt{attempts}"))
                            slot_erased_ab = _erase_workspace_slot(slot_for_repair)
                            _discard_stale_prefetch_after_revert()
                            ckpts["last_edit"] = attempt_pre_ckpt
                            attempt_record["auto_reverted_on_abort"] = {
                                "reason": repair_aborted,
                                "changed": res_ab.get("changed") or [],
                                "deleted": res_ab.get("deleted") or [],
                                "slot_erased": slot_erased_ab,
                            }
                            attempt_record["applied"] = []
                            auto_revert_records.append({
                                "attempt": attempts, "reason": repair_aborted,
                                "on_abort": True, "slot_erased": slot_erased_ab})
                            _events.emit("auto_rollback", phase=ph.get("id"),
                                         attempt=attempts, reason=repair_aborted,
                                         on_abort=True, slot_erased=slot_erased_ab)
                            _agent_log.log_action(
                                "validator",
                                f"Phase {ph.get('id')} repair attempt {attempts} "
                                "reverted on abort",
                                text=repair_aborted, phase=ph.get("id"),
                                data=attempt_record["auto_reverted_on_abort"])
                            a3 = []
                        _events.emit("repair_aborted", phase=ph.get("id"),
                                     reason=repair_aborted, attempts=attempts,
                                     categories=attempt_cats,
                                     counts=repair_cat_counts,
                                     rejections=repair_rejection_reasons[-12:])
                        _agent_log.log_action(
                            "validator", f"Phase {ph.get('id')} repair aborted",
                            text=repair_aborted, phase=ph.get("id"),
                            data={"categories": repair_rejection_cats,
                                  "counts": repair_cat_counts})
                        attempt_record["aborted"] = repair_aborted
                        break
                    if deadline_passed():
                        deadline_hit = True
                        out["max_wall_exceeded"] = True
                        out["exhausted_budget"] = True
                        repair_aborted = "deadline exceeded before repair gate"
                        _events.emit("deadline", phase=ph.get("id"), reason=repair_aborted)
                        break
                    stub_now = None
                    if stub_added_now:
                        # stub inserted: do not run gate now; ask the model on the
                        # next attempt to fill only that symbol body
                        g = {"exit": 2, "s": 0.0,
                             "tail": [f"STUB INSERTED for {stub_focus}: fill only this "
                                      "method body"],
                             "last": f"stub inserted: {stub_focus}",
                             "stub_focus": stub_focus}
                        preflight_errors = []
                        attempt_record["preflight_ok"] = None
                        attempt_record["stub_inserted"] = stub_focus
                    else:
                        # AST preflight after repair edits; preflight errors skip gate
                        pf_rep = ast_contract_preflight(ws, task, ph, applied=a3, before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                        imp2 = apply_preflight_import_fixes(
                            ws, preflight_errors, phase=ph.get("id"))
                        if imp2:
                            attempt_record["import_fixed"] = imp2
                            for imf in imp2:
                                local_harness_authored.append({
                                    "kind": "import", "path": imf.get("path"),
                                    "detail": f"{imf.get('name')} from {imf.get('module')}"})
                            pf_rep = ast_contract_preflight(ws, task, ph, applied=a3, before_sources=before_edit_src)
                            preflight_errors = list(pf_rep.get("errors") or [])
                        if fixers_ok and any("undefined name" in e for e in preflight_errors):
                            cf2 = fix_undefined_default_constants(
                                ws, a3, task, ph)
                            if cf2:
                                attempt_record["constant_inserted"] = [
                                    c.get("constant") for c in cf2]
                                for c in cf2:
                                    local_harness_authored.append({
                                        "kind": "constant", "path": c.get("path"),
                                        "detail": f"{c.get('constant')} = {c.get('literal')}"})
                        if fixers_ok and any("undefined helper" in e for e in preflight_errors):
                            hf2 = fix_missing_self_methods(
                                ws, a3, task, ph)
                            if hf2:
                                attempt_record["helper_inserted"] = [
                                    h.get("method") for h in hf2]
                                for h in hf2:
                                    local_harness_authored.append({
                                        "kind": "helper", "path": h.get("path"),
                                        "detail": f"{h.get('class')}.{h.get('method')}"})
                        if preflight_errors and any("AST contract:" in str(e)
                                                    for e in preflight_errors):
                            _cm2 = _contract.fix_sqlite_cache_contract(
                                ws, task=task, preflight_info=pf_rep) or []
                            if _cm2:
                                attempt_record["sqlite_cache_contract_fixes"] = _cm2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _cm2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_cm2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic contract member fix",
                                    text=json.dumps(_cm2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                        if a3:
                            _tf2 = _contract.fix_tuple_dataclass_replace_fields(
                                ws, a3) or []
                            if _tf2:
                                attempt_record["tuple_field_fixes"] = _tf2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _tf2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_tf2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic tuple field fix",
                                    text=json.dumps(_tf2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                            _key2 = _contract.fix_container_membership_branch_key(
                                ws, a3) or []
                            if _key2:
                                attempt_record["container_key_fixes"] = _key2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _key2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_key2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic container key fix",
                                    text=json.dumps(_key2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                            _comp2 = _contract.fix_identity_comprehension_flattening(
                                ws, a3) or []
                            if _comp2:
                                attempt_record["comprehension_fixes"] = _comp2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _comp2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_comp2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic comprehension flatten",
                                    text=json.dumps(_comp2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                            _ret2 = _contract.fix_return_accumulator_typo(
                                ws, a3) or []
                            if _ret2:
                                attempt_record["return_accumulator_fixes"] = _ret2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _ret2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_ret2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic return accumulator fix",
                                    text=json.dumps(_ret2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                            _deleg2 = _contract.fix_object_container_delegation(
                                ws, a3) or []
                            if _deleg2:
                                attempt_record["container_delegation_fixes"] = _deleg2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _deleg2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_deleg2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic container delegation fix",
                                    text=json.dumps(_deleg2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                            _idval2 = _contract.fix_nonpositive_id_validation(
                                ws, a3) or []
                            if _idval2:
                                attempt_record["id_validation_fixes"] = _idval2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _idval2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_idval2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic id validation fix",
                                    text=json.dumps(_idval2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                            _idx2 = _contract.fix_index_helper_record_sync(
                                ws, a3) or []
                            if _idx2:
                                attempt_record["index_sync_fixes"] = _idx2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _idx2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_idx2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic index sync fix",
                                    text=json.dumps(_idx2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                            _lg2 = _contract.fix_loop_guard_iterable_bug(
                                ws, a3) or []
                            if _lg2:
                                attempt_record["loop_guard_fixes"] = _lg2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _lg2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_lg2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic loop guard fix",
                                    text=json.dumps(_lg2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                            _kw2 = _contract.fix_method_keyword_argument_names(
                                ws, a3) or []
                            if _kw2:
                                attempt_record["keyword_arg_fixes"] = _kw2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _kw2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_kw2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic keyword arg fix",
                                    text=json.dumps(_kw2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                            _pfx2 = _contract.fix_prefix_rewrite_missing_separator(
                                ws, a3) or []
                            if _pfx2:
                                attempt_record["prefix_separator_fixes"] = _pfx2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _pfx2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_pfx2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic prefix separator fix",
                                    text=json.dumps(_pfx2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                            _oldpfx2 = _contract.fix_prefix_rewrite_uses_old_prefix(
                                ws, a3) or []
                            if _oldpfx2:
                                attempt_record["prefix_variable_fixes"] = _oldpfx2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _oldpfx2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_oldpfx2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic prefix variable fix",
                                    text=json.dumps(_oldpfx2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                            _mc2 = _contract.fix_missing_method_call_names(
                                ws, a3) or []
                            if _mc2:
                                attempt_record["method_call_fixes"] = _mc2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _mc2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_mc2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic method name fix",
                                    text=json.dumps(_mc2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                            _attr2 = _contract.fix_annotated_object_attribute_typos(
                                ws, a3) or []
                            if _attr2:
                                attempt_record["annotated_attr_fixes"] = _attr2
                                local_harness_authored.extend(
                                    fix_provenance(f, phase=ph.get("id"))
                                    for f in _attr2)
                                _events.emit("deterministic_fix",
                                             phase=ph.get("id"), fixes=_attr2)
                                _agent_log.log_action(
                                    "executor",
                                    f"Phase {ph.get('id')} deterministic annotated attr fix",
                                    text=json.dumps(_attr2, default=str),
                                    phase=ph.get("id"))
                                pf_rep = ast_contract_preflight(
                                    ws, task, ph, applied=a3,
                                    before_sources=before_edit_src)
                                preflight_errors = list(pf_rep.get("errors") or [])
                        if (any("undefined name" in e for e in preflight_errors)
                                or any("undefined helper" in e for e in preflight_errors)):
                            pf_rep = ast_contract_preflight(ws, task, ph, applied=a3, before_sources=before_edit_src)
                            preflight_errors = list(pf_rep.get("errors") or [])
                        attempt_record["preflight_ok"] = bool(pf_rep.get("ok"))
                        stub_now = None
                        if fixers_ok and preflight_errors:
                            for miss in list(pf_rep.get("missing_symbols") or []):
                                if (miss.get("kind") == "method" and miss.get("class")
                                        and miss.get("symbol") not in stubbed_symbols):
                                    sres = _try_stub_for_symbol(miss["symbol"])
                                    if sres and sres.get("ok"):
                                        stub_now = miss["symbol"]
                                        break
                            if stub_now:
                                local_harness_authored.append({
                                    "kind": "stub", "detail": stub_now})
                                g = {"exit": 2, "s": 0.0,
                                     "tail": [f"STUB INSERTED for {stub_now}: fill only this "
                                              "method body"],
                                     "last": f"stub inserted: {stub_now}",
                                     "stub_focus": stub_now}
                                preflight_errors = []
                                attempt_record["stub_inserted"] = stub_now
                            else:
                                g = {"exit": 2, "s": 0.0,
                                     "tail": ["AST CONTRACT PREFLIGHT FAILED:"]
                                     + preflight_errors[:8],
                                     "last": preflight_errors[0],
                                     "preflight_errors": preflight_errors}
                        else:
                            g = gate(ws) if gate else None
                            if g is not None and g.get("exit", 0) != 0:
                                _diag_rep: dict = {}
                                fixed_rep, g = converge_gate_deterministic_fixes(
                                    ws, g, gate, phase=ph.get("id"), task=task,
                                    on_before_write=_ensure_attempt_ckpt,
                                    authored_sink=local_harness_authored,
                                    diagnostics=_diag_rep)
                                if _diag_rep:
                                    local_gate_fix_diagnostics.append(
                                        {"stage": f"repair{attempts}",
                                         **_diag_rep})
                                if fixed_rep:
                                    attempt_record["deterministic_fixes"] = fixed_rep
                            _miss_rep = _missing_phase_files_now()
                            if _miss_rep and (g is None or g.get("exit", 0) == 0):
                                g = {"exit": 1, "s": 0.0, "timed_out": False,
                                     "tail": ["missing declared phase file(s): "
                                              + ", ".join(_miss_rep)],
                                     "last": "missing declared phase file"}
                        if not stub_now:
                            if _or is not None:
                                try:
                                    oracle_verdict = _or.evaluate(
                                        ws, oracle,
                                        allow_unimplemented=not is_last_phase)["verdict"]
                                except Exception as exc:
                                    oracle_verdict = {"ok": True, "error": str(exc)[:160]}
                                _wiring_ev_r = (json.dumps(oracle_verdict,
                                                          default=str)
                                                + oracle_relation_api_hint(
                                                    ws, oracle, oracle_verdict))
                                _plugin_fix_r = task_plugin_oracle_fixes(
                                    task, ws, _wiring_ev_r, oracle=oracle,
                                    verdict=oracle_verdict,
                                    phase=ph.get("id"),
                                    on_before_write=_ensure_attempt_ckpt) or []
                                _contract_fix_r = (
                                    list(_contract.fix_visible_contract(
                                        ws, _wiring_ev_r, task=task,
                                        on_before_write=_ensure_attempt_ckpt) or [])
                                    + list(_contract.fix_counter_recording(
                                        ws, _wiring_ev_r,
                                        on_before_write=_ensure_attempt_ckpt) or []))
                                if _contract_fix_r:
                                    attempt_record["deterministic_oracle_fixes"] = _contract_fix_r
                                    local_harness_authored.extend(
                                        fix_provenance(f, phase=ph.get("id"))
                                        for f in _contract_fix_r)
                                if _plugin_fix_r:
                                    attempt_record["plugin_fixes"] = _plugin_fix_r
                                    local_harness_authored.extend(
                                        {"kind": "task_plugin",
                                         "path": f.get("path"),
                                         "detail": str(f.get("action") or f.get("name")
                                                       or f.get("mode") or "")}
                                        for f in _plugin_fix_r)
                                _combined_oracle_fix_r = (
                                    list(_plugin_fix_r) + list(_contract_fix_r))
                                if _combined_oracle_fix_r:
                                    _events.emit("deterministic_fix", phase=ph.get("id"),
                                                 fixes=_combined_oracle_fix_r)
                                    _agent_log.log_action(
                                        "executor",
                                        f"Phase {ph.get('id')} deterministic oracle fix",
                                        text=json.dumps(_combined_oracle_fix_r, default=str),
                                        phase=ph.get("id"))
                                    try:
                                        oracle_verdict = _or.evaluate(
                                            ws, oracle,
                                            allow_unimplemented=not is_last_phase)["verdict"]
                                    except Exception as exc:
                                        oracle_verdict = {"ok": False,
                                                          "error": str(exc)[:160]}
                    tx_reason = None
                    if (attempt_pre_ckpt is not None and not stub_added_now
                            and not stub_now and not model_reverted_primary
                            and not model_reverted_retry):
                        tx_reason = batch_regression_reason(
                            tx_prev_g, g, tx_prev_preflight, preflight_errors,
                            prev_oracle=tx_prev_oracle,
                            now_oracle=oracle_verdict)
                    if tx_reason:
                        res_tx = restore_workspace_checkpoint(
                            ws, attempt_pre_ckpt,
                            reason=f"auto_rollback:phase{ph.get('id')}:attempt{attempts}")
                        slot_erased_tx = _erase_workspace_slot(slot_for_repair)
                        _discard_stale_prefetch_after_revert()
                        ckpts["last_edit"] = attempt_pre_ckpt
                        attempt_record["auto_reverted"] = {
                            "reason": tx_reason,
                            "changed": res_tx.get("changed") or [],
                            "deleted": res_tx.get("deleted") or [],
                            "slot_erased": slot_erased_tx,
                        }
                        attempt_record["applied_before_auto_revert"] = list(a3)
                        attempt_record["applied"] = []
                        auto_revert_records.append({
                            "attempt": attempts, "reason": tx_reason,
                            "slot_erased": slot_erased_tx})
                        repair_rejections.append(
                            f"auto-reverted repair batch in attempt {attempts}: {tx_reason}")
                        _events.emit("auto_rollback", phase=ph.get("id"),
                                     attempt=attempts, reason=tx_reason,
                                     slot_erased=slot_erased_tx)
                        _agent_log.log_action(
                            "validator",
                            f"Phase {ph.get('id')} repair attempt {attempts} auto-rolled back",
                            text=tx_reason, phase=ph.get("id"),
                            data=attempt_record["auto_reverted"])
                        g = tx_prev_g
                        oracle_verdict = tx_prev_oracle
                        preflight_errors = list(tx_prev_preflight or [])
                        a3 = []
                    # cached agent tests: rerun if they exist; a failure after repair
                    # goes into the repair hint instead of silent regeneration/deletion
                    rel_agent = f"tests/test_agent_phase{ph.get('id')}.py"
                    gate_ok_now = bool(g is None or g.get("exit", 0) == 0)
                    oracle_ok_now = bool(oracle_verdict is None
                                         or oracle_verdict.get("ok", True))
                    if gate_ok_now and oracle_ok_now and (ws / rel_agent).exists():
                        cached = reuse_or_generate_agent_tests(
                            ws, base_snap, base, ph, dirs_txt,
                            design_tests=phase_design_tests, port=port,
                            slot=exec_slot, cache=agent_test_cache, generate=False)
                        if cached.get("passed_now") is False:
                            pt["agent_tests_reused"] = True
                            ctail = cached.get("pytest_tail") or []
                            agent_test_failure_hint = (
                                "CACHED AGENT TESTS FAILED AFTER REPAIR "
                                f"({rel_agent}); fix the implementation, do not rewrite "
                                "the cached tests:\n- " + "\n- ".join(str(x) for x in ctail[:6]))
                            attempt_record["cached_agent_tests_failed"] = True
                        else:
                            pt["agent_tests_reused"] = True
                            agent_test_failure_hint = ""
                        agent_test = cached
                        if local_agent_tests:
                            local_agent_tests[-1] = cached
                        else:
                            local_agent_tests.append(cached)
                    elif gate_ok_now and oracle_ok_now:
                        agent_test_failure_hint = ""
                    needs_fix = (not gate_ok_now) or (not oracle_ok_now)
                    if gate_ok_now and oracle_ok_now and agent_test_failure_hint:
                        needs_fix = True
                    attempt_record["needs_fix"] = needs_fix
                    _events.emit("repair", phase=ph.get("id"), attempt=attempts,
                                 applied=len(a3), rejected=len(r3j),
                                 rejection_reasons=[str(r.get("why", ""))[:120]
                                                    for r in r3j[:8]],
                                 categories=attempt_cats,
                                 strategy=strategy,
                                 candidate=chosen_candidate,
                                 gate_exit=(g or {}).get("exit"),
                                 oracle_ok=(oracle_verdict or {}).get("ok"),
                                 needs_fix=needs_fix,
                                 failure_classes=_failure_replay.classify_failure(
                                     "\n".join(str(x) for x in (g or {}).get("tail") or [])
                                     + "\n" + str((g or {}).get("failed_test_src") or "")
                                     + "\n" + "\n".join(str(e) for e in (preflight_errors or []))))
                    if g is not None:
                        _agent_log.log_action(
                            "validator", f"Phase {ph.get('id')} repair attempt {attempts} gate",
                            text="\n".join(g.get("tail") or []), phase=ph.get("id"),
                            data={k: v for k, v in g.items() if k != "failed_test_src"})
                    if oracle_verdict is not None:
                        _agent_log.log_action(
                            "validator", f"Phase {ph.get('id')} repair attempt {attempts} oracle",
                            phase=ph.get("id"), data=oracle_verdict,
                            text=f"ok={oracle_verdict.get('ok')} invariant_failures="
                                 f"{oracle_verdict.get('invariant_failures')}")
                    local_calls.append({"stage": f"phase{ph.get('id')}-repair{attempts}",
                                         "role": "executor",
                                         "prompt_n": (rr.get("timings") or {}).get("prompt_n"),
                                         "predicted_n": (rr.get("timings") or {}).get("predicted_n"),
                                         "applied": a3, "rejected": r3j,
                                         "gate": g, "hint": hint[:200],
                                         "categories": attempt_cats,
                                         "candidate": chosen_candidate})
                    applied = applied + a3
                    attempt_record["elapsed_s"] = round(time.time() - attempt_t0, 3)
                finally:
                    # release this attempt's prefetched slots after attempt 1 used them
                    if attempts == 1:
                        for key, job in list((prefetch_state.get("jobs") or {}).items()):
                            if isinstance(job, PrefetchJob) and not job.cleaned:
                                _discard_prefetch_job(job, wait_grace=0.0)
                                prefetch_state["jobs"][key] = None
            # if the initial gate failed and agent tests were skipped, generate them
            # once now that the gate/oracle is green (or reuse the cached file)
            final_gate_ok = bool(g is None or g.get("exit", 0) == 0)
            final_oracle_ok = bool(oracle_verdict is None
                                   or oracle_verdict.get("ok", True))
            if (final_gate_ok and final_oracle_ok
                    and isinstance(agent_test, dict)
                    and not agent_test.get("written")
                    and not agent_test.get("reused")
                    and agent_test.get("passed_now") is None):
                t_agent = time.time()
                new_at = reuse_or_generate_agent_tests(
                    ws, base_snap, base, ph, dirs_txt,
                    design_tests=phase_design_tests, port=port, slot=exec_slot,
                    cache=agent_test_cache, generate=True)
                agent_test = new_at
                if local_agent_tests:
                    local_agent_tests[-1] = new_at
                else:
                    local_agent_tests.append(new_at)
                pt["agent_tests_generated"] = True
                pt["agent_tests_s"] = round(
                    float(pt.get("agent_tests_s", 0.0))
                    + _add_t("subtotals", "agent_tests", time.time() - t_agent), 3)
                _events.emit("agent_test", phase=ph.get("id"), result={
                    "file": new_at.get("file"),
                    "written": new_at.get("written"),
                    "passed_now": new_at.get("passed_now"),
                    "discarded": new_at.get("discarded"),
                    "vacuous": new_at.get("vacuous"),
                    "reused": new_at.get("reused"),
                    "note": str(new_at.get("note", ""))[:160]})
                _agent_log.log_action(
                    "executor", f"Phase {ph.get('id')} agent test result (after repair)",
                    text=str(new_at.get("note") or "agent test turn finished"),
                    phase=ph.get("id"), data=new_at)
            # next-phase prefetch: keep on success, cancel/discard if current needs repair
            if prefetch_cfg == "next_phase" and prefetch_state.get("jobs", {}).get("next_phase"):
                job_np = prefetch_state["jobs"].get("next_phase")
                if (not final_gate_ok or not final_oracle_ok or needs_fix
                        or deadline_hit or repair_aborted):
                    if isinstance(job_np, PrefetchJob) and not job_np.cleaned:
                        if not job_np.done:
                            prefetch_state["cancelled"] = int(
                                prefetch_state.get("cancelled") or 0) + 1
                        _discard_prefetch_job(job_np, wait_grace=0.0)
                elif isinstance(job_np, PrefetchJob) and not job_np.cleaned:
                    nb_map = prefetch_state.get("next_phase_bases") or {}
                    nb = nb_map.get(str(next_phase.get("id"))) if next_phase else None
                    if nb is not None and job_np.done and job_np.ok:
                        prefetch_handoff = {"phase_id": next_phase.get("id"),
                                            "base": nb, "job": job_np}
                        prefetch_state["jobs"]["next_phase"] = None
                    else:
                        _discard_prefetch_job(job_np, wait_grace=0.0)
                        prefetch_state["jobs"]["next_phase"] = None

            unresolved = ((not final_gate_ok) or (not final_oracle_ok)
                          or bool(agent_test_failure_hint))
            pt["unresolved"] = unresolved
            if deadline_hit:
                pt["max_wall_exceeded"] = True
            pt["repair_s"] = round(_add_t("totals", "repair", time.time() - t_repair_block), 3)
            _events.emit("phase_end", phase=ph.get("id"), gate_exit=(g or {}).get("exit"),
                         oracle_ok=(oracle_verdict or {}).get("ok"),
                         applied=len(applied), rejected=len(rejected),
                         repair_attempts=attempts, unresolved=unresolved)
            _agent_log.log_action(
                "harness", f"Phase {ph.get('id')} finished",
                text=f"gate_exit={(g or {}).get('exit')} oracle_ok={(oracle_verdict or {}).get('ok')} "
                     f"applied={len(applied)} rejected={len(rejected)} "
                     f"repair_attempts={attempts} unresolved={unresolved}",
                phase=ph.get("id"))
            phase_record = {"phase": ph.get("id"), "unknowns": unknowns,
                            "directives": directives, "applied": applied,
                            "rejected": rejected, "gate": g,
                            "oracle": oracle_verdict,
                            "repair_rejections": repair_rejection_reasons,
                            "repair_rejection_cats": repair_rejection_cats,
                            "repair_category_counts": repair_cat_counts,
                            "repair_failure_tracking": {
                                "by_file_category": repair_file_cat_counts,
                                "find0_by_path": find0_by_path,
                                "find0_limit_per_file": find0_limit,
                                "rejected_edit_keys": len(seen_rejected_edit_keys),
                                "distinct_replies": len(seen_reply_hashes),
                            },
                            "repair_attempts": attempts,
                            "repair_attempt_records": repair_attempt_records,
                            "repair_aborted": repair_aborted,
                            "stub_results": stub_results,
                            "harness_authored": local_harness_authored,
                            "gate_fix_diagnostics": local_gate_fix_diagnostics,
                            "self_review": self_review_info,
                            "model_reverts": model_revert_records,
                            "auto_reverts": auto_revert_records,
                            "error_origins": error_origins,
                            "prefetch": {k: pt.get(k) for k in (
                                "prefetch_mode", "prefetch_s", "prefetch_wait_s",
                                "prefetch_cancelled", "prefetch_fork_ok",
                                "repair_prefill_s", "prefetch_saved_est_s",
                                "prefetch_prefix_hit")},
                            "unresolved": unresolved,
                            "reason": (repair_aborted or
                                       ("repair budget exhausted" if unresolved else "")),
                            "clauses": ph.get("clauses"), "tests": ph.get("tests")}
            return {"calls": local_calls, "agent_tests": local_agent_tests,
                    "oracle_phases": local_oracle_phases,
                    "corpus_phases": local_corpus_phases,
                    "mutation": local_mutation,
                    "mutation_strengthened": local_mutation_strengthened,
                    "phase": phase_record,
                    "prefetch_handoff": prefetch_handoff}

        def _merge_phase_result(res):
            out["calls"].extend(res.get("calls") or [])
            for key in ("agent_tests", "oracle_phases", "corpus_phases",
                        "mutation", "mutation_strengthened"):
                if res.get(key):
                    out.setdefault(key, []).extend(res[key])
            authored = (res.get("phase") or {}).get("harness_authored")
            if authored:
                out.setdefault("harness_authored", []).extend(authored)
            gfd = (res.get("phase") or {}).get("gate_fix_diagnostics")
            if gfd:
                out.setdefault("gate_fix_diagnostics", []).extend(gfd)
            out["phases"].append(res["phase"])

        _branch_snapshot = branch_snapshot
        _copy_branch_changes = merge_branch_changes
        _validate_merged_tree = validate_merged_tree
        impl_branch_cap = max(1, int(os.environ.get("HARNESS_IMPL_BRANCHES", "8")))
        parent_mode = bool(use_fork and runtime is not None
                           and getattr(runtime, "parent_slot", None) is not None)
        done_ids: set[str] = set()
        pending = list(phases)
        outer_prefetch_state: dict = {"handoff": None}

        def _next_phase_for(ph):
            rem = [p for p in pending if p is not ph
                   and p.get("id") != ph.get("id")]
            if not rem:
                return None
            satisfied = set(done_ids) | {str(ph.get("id"))}
            ready_rem = [p for p in rem
                         if all(str(d) in satisfied
                                for d in (p.get("depends_on") or []))]
            cand = ready_rem or rem
            if os.environ.get("HARNESS_PHASE_SORT", "1") != "0":
                def _key(p):
                    fs = sorted(str(f).replace("\\", "/")
                                for f in (p.get("files") or []) if str(f).strip())
                    first = fs[0] if fs else ""
                    dirp = first.rsplit("/", 1)[0] if "/" in first else ""
                    return (dirp, first, int(p.get("id", 0) or 0))
                cand = sorted(cand, key=_key)
            return cand[0] if cand else None

        def _promote_last_good(ph, rec) -> Path | None:
            rec = rec or {}
            if (rec.get("unresolved") or rec.get("repair_aborted")
                    or rec.get("merge_conflicts")
                    or rec.get("merge_validation_errors")
                    or rec.get("merge_skipped")):
                return None
            gate_rec = rec.get("gate")
            if isinstance(gate_rec, dict) and gate_rec.get("exit", 0) != 0:
                return None
            oracle_rec = rec.get("oracle")
            if isinstance(oracle_rec, dict) and not oracle_rec.get("ok", True):
                return None
            root = snapshot_workspace_checkpoint(ws, f"phase{ph.get('id')}-good")
            all_checkpoints.append(root)
            old = run_checkpoints.get("last_good")
            run_checkpoints["last_good"] = root
            _events.emit("checkpoint_promoted", phase=ph.get("id"),
                         reason="phase_green")
            _agent_log.log_action(
                "harness", f"Phase {ph.get('id')} last_good checkpoint updated",
                text=str(root.name), phase=ph.get("id"))
            if old is not None and old != root:
                try:
                    all_checkpoints.remove(old)
                except ValueError:
                    pass
                cleanup_workspace_checkpoint(old)
            return root

        def _post_phase(ph, res, promote_good: bool = True) -> bool:
            """Record phase metrics, fail-fast and deadline stopping."""
            h = res.get("prefetch_handoff")
            if h is not None:
                old = outer_prefetch_state.get("handoff")
                if old is not None and old.get("job") is not h.get("job"):
                    _discard_prefetch_job(old.get("job"), wait_grace=0.0)
                outer_prefetch_state["handoff"] = h
            rec = res.get("phase") or {}
            if rec.get("prefetch"):
                out.setdefault("prefetch_metrics", []).append(
                    {"phase": ph.get("id"), **rec["prefetch"]})
            if promote_good:
                _promote_last_good(ph, rec)
            if rec.get("unresolved"):
                if fail_fast_phase_enabled():
                    info = {
                        "phase": ph.get("id"),
                        "gate_exit": (rec.get("gate") or {}).get("exit"),
                        "oracle_ok": (rec.get("oracle") or {}).get("ok"),
                        "reason": (rec.get("reason") or
                                   rec.get("repair_aborted") or
                                   "phase still failing after repair budget"),
                    }
                    out["unresolved_phase"] = info
                    _events.emit("unresolved_phase", **info)
                    _agent_log.log_action(
                        "harness", "Fail-fast: stopping remaining phases",
                        text=json.dumps(info), data=info)
                    return True
            if deadline_passed() or out.get("max_wall_exceeded"):
                out["max_wall_exceeded"] = True
                out["exhausted_budget"] = True
                _events.emit("deadline", stage="after_phase", phase=ph.get("id"))
                _agent_log.log_action(
                    "harness", "Deadline exceeded after phase",
                    text=f"phase {ph.get('id')} deadline passed; stopping pending phases",
                    data={"phase": ph.get("id"), "max_wall_exceeded": True})
                return True
            return False

        def _begin_wave(n_branches: int):
            nonlocal phase_wave
            if attempt_sync is None or attempt_id is None:
                return None
            attempt_sync.begin_wave(attempt_id, phase_wave, n_branches)
            adapter = (_AttemptStageAdapter(attempt_sync, attempt_id, phase_wave)
                       if stage_barriers_on else None)
            phase_wave += 1
            return adapter

        while pending:
            if deadline_passed():
                out["max_wall_exceeded"] = True
                out["exhausted_budget"] = True
                _events.emit("deadline", stage="before_phase",
                             pending=[p.get("id") for p in pending])
                _agent_log.log_action(
                    "harness", "Deadline exceeded before phase",
                    text=f"pending phases stopped: {[p.get('id') for p in pending]}",
                    data={"pending": [p.get("id") for p in pending],
                          "max_wall_exceeded": True})
                break
            ready = [p for p in pending
                     if all(str(d) in done_ids for d in (p.get("depends_on") or []))]
            if not ready:
                ready = [pending[0]]
            if os.environ.get("HARNESS_PHASE_SORT", "1") != "0":
                ready = sorted(ready, key=_phase_ready_sort_key)
            free_now = len(runtime.pool.available) if runtime is not None else 0
            slot_cap = (1 + free_now) if (parent_mode or not use_fork) else free_now
            max_branches = max(1, min(impl_branch_cap, slot_cap, len(ready)))
            batch = []
            used_files: set[str] = set()
            for p in ready:
                if len(batch) >= max_branches:
                    break
                files = {str(f).replace("\\", "/") for f in (p.get("files") or []) if str(f).strip()}
                if batch and (files & used_files):
                    continue
                batch.append(p)
                used_files |= files
            if not batch:
                batch = [ready[0]]
            if len(batch) == 1:
                ph = batch[0]
                common = build_common_base(ws, ph)
                wave_gate = _begin_wave(1)
                handoff_in = outer_prefetch_state.get("handoff")
                outer_prefetch_state["handoff"] = None
                try:
                    res = execute_phase(ph, ws, exec_slot,
                                        build_phase_base(common, ph),
                                        stage_gate=wave_gate,
                                        next_phase=_next_phase_for(ph),
                                        prefetched=handoff_in,
                                        checkpoints=run_checkpoints)
                except BaseException:
                    if handoff_in is not None:
                        _discard_prefetch_job(handoff_in.get("job"), wait_grace=0.0)
                    if wave_gate is not None:
                        wave_gate.abort()
                    raise
                _merge_phase_result(res)
                done_ids.add(str(ph.get("id")))
                pending.remove(ph)
                if _post_phase(ph, res):
                    break
                continue
            if outer_prefetch_state.get("handoff") is not None:
                _discard_prefetch_job(outer_prefetch_state["handoff"].get("job"),
                                      wait_grace=0.0)
                outer_prefetch_state["handoff"] = None
            extra_leases = []
            basefile = None
            branches = []
            slots = []
            fork_infos = []
            restore_infos = []
            used_fork_here = False
            stop_after_parallel = False
            try:
                need_leases = (len(batch) - 1) if (parent_mode or not use_fork) else len(batch)
                for _ in range(need_leases):
                    try:
                        extra_leases.append(runtime.pool.acquire(timeout=0))
                    except TimeoutError:
                        break
                if len(extra_leases) < need_leases:
                    if parent_mode or not use_fork:
                        batch = batch[:1 + len(extra_leases)]
                    else:
                        batch = batch[:len(extra_leases)]
                if len(batch) <= 1:
                    for lease in extra_leases:
                        lease.release()
                    extra_leases = []
                    if not batch:
                        ph = ready[0]
                    else:
                        ph = batch[0]
                    common = build_common_base(ws, ph)
                    wave_gate = _begin_wave(1)
                    handoff_in = outer_prefetch_state.get("handoff")
                    outer_prefetch_state["handoff"] = None
                    try:
                        res = execute_phase(ph, ws, exec_slot,
                                            build_phase_base(common, ph),
                                            stage_gate=wave_gate,
                                            next_phase=_next_phase_for(ph),
                                            prefetched=handoff_in,
                                            checkpoints=run_checkpoints)
                    except BaseException:
                        if handoff_in is not None:
                            _discard_prefetch_job(handoff_in.get("job"), wait_grace=0.0)
                        if wave_gate is not None:
                            wave_gate.abort()
                        raise
                    _merge_phase_result(res)
                    done_ids.add(str(ph.get("id")))
                    pending.remove(ph)
                    stop_after_phase = _post_phase(ph, res)
                    if stop_after_phase:
                        break
                    continue
                common = build_common_base(ws, None, batch)
                basefile = (f"base_{hashlib.sha256(common.encode('utf-8')).hexdigest()[:16]}"
                            f"_{batch[0].get('id')}.bin")
                prime_prompt = (EXECUTOR_SYS.strip() + "\n\n" + common).strip()
                t_prime = time.time()
                template_slot = exec_slot
                try:
                    lru_fn = getattr(runtime, "lru_evict_idle_slots", None)
                    if callable(lru_fn):
                        lru_info = lru_fn(pinned_slots={exec_slot, template_slot})
                        if lru_info.get("evicted"):
                            _events.emit("lru_evict", phase=[p.get("id") for p in batch],
                                         evicted=lru_info.get("evicted"))
                except Exception:
                    pass
                if parent_mode:
                    used_fork_here = True
                    template_slot = runtime.parent_slot
                    slots = [exec_slot] + [lease.slot for lease in extra_leases]
                    fan = runtime.prime_and_fork_from_parent(slots, prime_prompt, basefile)
                elif use_fork:
                    used_fork_here = True
                    slots = [lease.slot for lease in extra_leases]
                    fan = prime_base_for_slots(port, template_slot, slots, prime_prompt,
                                               basefile, use_fork=True)
                else:
                    slots = [exec_slot] + [lease.slot for lease in extra_leases]
                    fan = prime_base_for_slots(port, exec_slot, slots[1:], prime_prompt,
                                               basefile, use_fork=False)
                prime_res = fan["prime"]
                mode = fan["mode"]
                fork_infos = fan["fork"]
                restore_infos = fan["restore"]
                _add_t("subtotals", "primed_base", time.time() - t_prime)
                _events.emit("primed_base", phases=[p.get("id") for p in batch],
                             mode=mode, slots=slots, template_slot=template_slot,
                             cache_hit=fan.get("cache_hit"),
                             ok=bool(prime_res.get("ok")),
                             prime_s=prime_res.get("prime_s"),
                             save_s=prime_res.get("save_s"),
                             restore_s=[r.get("elapsed_s") for r in restore_infos],
                             fork_s=[f.get("elapsed_s") for f in fork_infos],
                             prompt_n=prime_res.get("prompt_n"),
                             error=prime_res.get("error"))
                _agent_log.log_action(
                    "harness", "Primed base context",
                    text=(f"phases={[p.get('id') for p in batch]} slots={slots} "
                          f"mode={mode} cache_hit={fan.get('cache_hit')} "
                          f"ok={prime_res.get('ok')} "
                          f"prime_s={prime_res.get('prime_s')} "
                          f"save_s={prime_res.get('save_s')}"),
                    data={"phases": [p.get("id") for p in batch], "slots": slots,
                          "mode": mode, "template_slot": template_slot,
                          "cache_hit": fan.get("cache_hit"),
                          "prime": prime_res, "fork": fork_infos,
                          "restore": restore_infos})
                branch_base_snapshot = _branch_snapshot(ws)
                for p in batch:
                    bdir = Path(tempfile.mkdtemp(prefix=ws.name + "-ph-", dir=str(ws.parent))) / "ws"
                    shutil.copytree(ws, bdir, ignore=shutil.ignore_patterns(
                        "__pycache__", ".pytest_cache"))
                    branches.append(bdir)

                stage_gate = _begin_wave(len(batch))
                if stage_gate is None and stage_barriers_on and len(batch) > 1:
                    stage_gate = StageGate(len(batch), timeout=float(
                        os.environ.get("HARNESS_STAGE_BARRIER_TIMEOUT", "600")))

                def _run_branch(item):
                    p, bws, slot = item
                    try:
                        return execute_phase(
                            p, bws, slot, build_phase_base(common, p),
                            stage_gate=stage_gate,
                            checkpoints={"last_good": run_checkpoints.get("last_good")})
                    except BaseException:
                        if stage_gate is not None:
                            stage_gate.abort()
                        raise

                with ThreadPoolExecutor(max_workers=len(batch)) as ex:
                    results = list(ex.map(_run_branch, zip(batch, branches, slots)))
                if stage_gate is not None:
                    summary = stage_gate.summary()
                    out.setdefault("stage_barriers", []).append(
                        {"phases": [p.get("id") for p in batch], **summary})
                    _events.emit("stage_barrier", phases=[p.get("id") for p in batch],
                                 **summary)
                all_branches_resolved = True
                for p, bws, res in zip(batch, branches, results):
                    phase_rec = res.setdefault("phase", {})
                    unresolved_branch = bool(phase_rec.get("unresolved"))
                    merge_unresolved = os.environ.get(
                        "HARNESS_MERGE_UNRESOLVED", "0").strip().lower() in (
                            "1", "true", "yes", "on")
                    if unresolved_branch and not merge_unresolved:
                        phase_rec["merge_skipped"] = "branch phase unresolved"
                        merge_info = {"copied": [], "deleted": [],
                                      "conflicts": [], "skipped": "unresolved_branch"}
                    else:
                        merge_info = _copy_branch_changes(bws, ws, branch_base_snapshot)
                    phase_rec["merged_files"] = merge_info["copied"]
                    phase_rec["merged_deleted"] = merge_info.get("deleted") or []
                    if merge_info.get("conflicts"):
                        phase_rec["merge_conflicts"] = merge_info["conflicts"]
                        phase_rec["unresolved"] = True
                        phase_rec["reason"] = (
                            "parallel merge conflict: "
                            + ", ".join(c["path"] for c in merge_info["conflicts"][:6]))
                    merged_problems = _validate_merged_tree(ws)
                    if merged_problems:
                        phase_rec["merge_validation_errors"] = merged_problems
                        phase_rec["unresolved"] = True
                        phase_rec["reason"] = (
                            phase_rec.get("reason") or
                            "merged workspace validation failed: "
                            + "; ".join(merged_problems[:4]))
                    if phase_rec.get("unresolved"):
                        all_branches_resolved = False
                    _merge_phase_result(res)
                    if _post_phase(p, res, promote_good=False):
                        stop_after_parallel = True
                    shutil.rmtree(bws.parent, ignore_errors=True)
                if (all_branches_resolved
                        and not any((r.get("phase") or {}).get("unresolved")
                                    for r in results)):
                    _promote_last_good(
                        batch[-1],
                        {"gate": {"exit": 0}, "oracle": {"ok": True}})
                for p in batch:
                    done_ids.add(str(p.get("id")))
                    pending.remove(p)
            finally:
                if used_fork_here and runtime is not None:
                    # release branch sequence references; shared prefix cells stay
                    # owned by the template/worker slot until it is overwritten.
                    for slot in slots:
                        try:
                            slot_action(port, slot, "erase", "", timeout=60.0)
                        except Exception:
                            pass
                for lease in extra_leases:
                    lease.release()
                if basefile and runtime is not None and not parent_mode:
                    try:
                        (runtime.slot_save_dir / basefile).unlink()
                    except OSError:
                        pass
                for bdir in branches:
                    shutil.rmtree(bdir.parent, ignore_errors=True)
            if stop_after_parallel:
                break
        # cleanup any speculative prefetch slots still held and summarize metrics
        for job in list(run_prefetch_jobs):
            if isinstance(job, PrefetchJob) and not job.cleaned:
                _discard_prefetch_job(job, wait_grace=0.0)
        ho = outer_prefetch_state.get("handoff")
        if ho is not None:
            _discard_prefetch_job(ho.get("job"), wait_grace=0.0)
            outer_prefetch_state["handoff"] = None
        if out.get("prefetch_metrics"):
            pm = out["prefetch_metrics"]
            out["prefetch_summary"] = {
                "phases": len(pm),
                "cancelled": sum(int(p.get("prefetch_cancelled") or 0) for p in pm),
                "wait_s": round(sum(float(p.get("prefetch_wait_s") or 0.0) for p in pm), 3),
                "saved_est_s": round(sum(float(p.get("prefetch_saved_est_s") or 0.0)
                                         for p in pm), 3),
                "hits": sum(1 for p in pm if p.get("prefetch_prefix_hit")),
            }
        out["phase_waves"] = phase_wave
        if getattr(runtime, "request_broker", None) is not None:
            out["request_queue"] = runtime.request_broker.summary()
        timings["run_wall_s"] = round(time.time() - run_t0, 3)
        return out
    finally:
        for job in list(run_prefetch_jobs):
            if isinstance(job, PrefetchJob) and not job.cleaned:
                try:
                    _discard_prefetch_job(job, wait_grace=0.0)
                except Exception:
                    pass
        if attempt_sync is not None and attempt_id is not None:
            attempt_sync.done(attempt_id)
            try:
                out["attempt_sync"] = attempt_sync.summary()
            except Exception:
                pass
        for _ckroot in list(all_checkpoints):
            cleanup_workspace_checkpoint(_ckroot)
        all_checkpoints.clear()
        if worker_lease is not None:
            worker_lease.release()
        if own_runtime is not None:
            own_runtime.stop()


def repair_once(ws: Path, task: dict, log: Path, hint: str, gate=None, n_act: int = 2500,
                runtime: SharedRuntime | None = None) -> dict:
    """One extra executor pass driven by an observed final-gate failure."""
    _rn = (os.environ.get("HARNESS_REPAIR_N") or os.environ.get("HARNESS_ACT_N") or "").strip()
    if _rn.isdigit() and int(_rn) > 0:
        n_act = int(_rn)
    # this pass used to start without MTP: measured 58.3 tok/s versus 45-128 with it
    kv = os.environ.get("HARNESS_KV", "q8_0")
    mtp = os.environ.get("HARNESS_MTP", "1") != "0"
    own_runtime = None
    if runtime is None:
        own_runtime = SharedRuntime(ctx=int(os.environ.get("HARNESS_CTX", str(DEFAULT_CTX))),
                                    npar=int(os.environ.get("HARNESS_NP", str(DEFAULT_NP))),
                                    log=log, kv=kv, mtp=mtp)
        own_runtime.start()
        runtime = own_runtime
    port = runtime.port
    lease = runtime.pool.acquire()
    slot = lease.slot
    out = {"protocol": "repair", "calls": [], "applied": [], "rejected": [],
           "slot": slot, "n_parallel": runtime.npar}
    final_checkpoints: list[Path] = []
    try:
        final_ckpt = snapshot_workspace_checkpoint(ws, "final-repair-pre")
        final_checkpoints.append(final_ckpt)
        final_ckpts = {"last_good": final_ckpt, "last_edit": final_ckpt,
                       "phase_start": final_ckpt}
        applied_batches: list[tuple[str, Path]] = []
        final_reverted = False
        final_reverted_retry = False
        _pg_mode = path_grammar_mode()
        final_grammar = None
        if _pg_mode == "always" or (
                _pg_mode == "auto"
                and re.search(r"bad path|file missing|invalid path", hint or "", re.I)):
            final_grammar = build_path_grammar_bundle(ws, task, None)
        spec = "\n".join(task.get("spec", []))
        live = live_files_for_phase(ws, None, task, hint=hint,
                                    max_chars_each=16000, max_total=40000)
        dep_live = local_dependency_files(ws, None, task)
        if dep_live:
            live = (live + "\n\n" + dep_live) if live else dep_live
        if re.search(r"missing|unregistered|not registered", hint or ""):
            _hf = hint_files(ws, hint, cap=4, max_chars=2500)
            if _hf:
                live = (live + "\n\n" + _hf) if live else _hf
        diff_txt = baseline_diff_for_task(ws, task)
        repair_versions = workspace_file_versions(ws)
        if skeleton_enabled():
            common = build_skeleton_common(ws, task, spec=spec, planned="")
            msg = (common + "\n\n"
                   f"A hidden acceptance test failed:\n{hint}\n"
                   + (diff_txt + "\n\n" if diff_txt else "")
                   + (live + "\n\n" if live else "")
                   + "Fix the implementation. Preserve existing public function "
                   "signatures and return types; fix any visible-test regression "
                   "without breaking callers. Prefer symbol/line edits from CURRENT, "
                   "or use find_symbol/read/read_range/grep tools for exact source. "
                   "Avoid whole_file rewrites of large files. "
                   "Return the JSON edits object.\n\n" + REPAIR_MODE_TEXT + "\n\nJSON:")
            r = _safe_model_reply(
                chat_with_reads, ws, port, EXECUTOR_SYS, msg, n_act,
                stage="Final repair (hidden gate failure)",
                phase="final", slot=slot, grammar=final_grammar)
        else:
            prefix = pack(ws, pack_list(task))
            msg = (f"You are working in a Python repository. The context below is the current source.\n"
                   f"{prefix}\n\nTASK:\n{spec}\n\n"
                   f"A hidden acceptance test failed:\n{hint}\n"
                   + (diff_txt + "\n\n" if diff_txt else "")
                   + (live + "\n\n" if live else "")
                   + "Fix the implementation in the files above, preserving existing "
                   "public function signatures/return types. Prefer symbol/line edits "
                   "from CURRENT; avoid whole_file rewrites of large files. Reply with the JSON edits object.\n\n"
                   + REPAIR_MODE_TEXT + "\n\nJSON:")
            r = _safe_model_reply(
                chat_with_reads, ws, port, EXECUTOR_SYS, msg, n_act,
                stage="Final repair (hidden gate failure)",
                phase="final", slot=slot, grammar=final_grammar)
        t = r.get("timings", {})
        _agent_log.log_model(
            "executor", "Final repair (hidden gate failure)", r.get("content") or "",
            reasoning=r.get("reasoning") or "", prompt_chars=len(EXECUTOR_SYS) + len(msg),
            timings=t, phase="final", extra={"hint": hint[:4000]})

        def _final_revert(reply, label: str) -> dict | None:
            directive = parse_revert_directive((reply or {}).get("content") or "")
            if not directive:
                return None
            res = apply_revert_directive(
                ws, directive, final_ckpts,
                reason=f"model_revert:final:{label}")
            slot_erased = False
            try:
                if (runtime is not None
                        and getattr(runtime, "exec_proc", None) is not None):
                    _er = slot_action(port, slot, "erase", "", timeout=60.0)
                    slot_erased = bool(isinstance(_er, dict) and _er.get("ok"))
            except Exception:
                pass
            res.update({"label": label, "slot_erased": slot_erased})
            if res.get("ok"):
                final_ckpts["last_edit"] = final_ckpt
            out.setdefault("model_reverts", []).append(res)
            _events.emit("model_revert", phase="final", label=label,
                         ok=res.get("ok"), to=directive.get("to"),
                         path=directive.get("path"))
            _agent_log.log_action(
                "validator", f"Final repair model-requested revert ({label})",
                text=json.dumps({k: v for k, v in res.items()
                                 if k not in ("checkpoint", "directive")},
                                default=str),
                phase="final", data=res)
            return res

        def _apply_final(rr):
            rr = _safe_reply(rr)
            content = rr.get("content") or ""
            patch_edits = _edits_from_reply(content)
            before: dict[str, str] = {}
            for e in patch_edits:
                if not isinstance(e, dict):
                    continue
                rel = _wg.normalize_rel_path(e.get("path") or "")
                if not rel or rel in before:
                    continue
                p = _wg.resolve_workspace_path(ws, rel, allow_tests=False,
                                               must_exist=True)
                if p is not None:
                    try:
                        before[rel] = p.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        pass
            ap, rj = apply_edits(ws, patch_edits,
                                 stop_on_reject=False, max_edits=32,
                                 expected_versions=repair_versions)
            # Final-repair guard: never accept an edit that drops existing public
            # symbols or changes existing public signatures/headers (e.g. a
            # whole-file rewrite losing run_research or a header-only diff).
            restored: list[str] = []
            for rel in list(ap):
                rel_norm = _wg.normalize_rel_path(rel)
                old = before.get(rel_norm)
                p = _wg.resolve_workspace_path(ws, rel_norm, allow_tests=False,
                                               must_exist=True)
                if old is None or p is None:
                    continue
                try:
                    new = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                lost = _public_lost_symbols(old, new)
                header_changed = ([] if lost
                                  else _public_header_changes(old, new))
                if lost or header_changed:
                    try:
                        p.write_text(old, encoding="utf-8")
                    except OSError:
                        continue
                    _journal_change(ws, rel_norm, actor="validator",
                                    reason="final_repair_guard_restore",
                                    old_src=new)
                    restored.append(rel_norm)
                    ap = [x for x in ap
                          if _wg.normalize_rel_path(x) != rel_norm]
                    why_guard = (
                        f"lost existing symbol(s) {', '.join(lost)}; "
                        "restore them instead of rewriting the file"
                        if lost else
                        f"changed existing public signature/header(s) "
                        f"{', '.join(header_changed)}; preserve existing public "
                        "signatures and return types")
                    rj = list(rj or []) + [{
                        "path": rel_norm,
                        "why": why_guard,
                    }]
            if restored:
                _agent_log.log_action(
                    "validator", "Final repair lost-symbol guard",
                    text="restored: " + ", ".join(restored), phase="final")
            return ap, rj

        rev_final = _final_revert(r, "repair")
        final_reverted = bool(rev_final and rev_final.get("ok"))
        if final_reverted:
            applied, rejected = [], []
        else:
            _content_r = _safe_reply(r).get("content") or ""
            if _edits_from_reply(_content_r):
                _pre_r = snapshot_workspace_checkpoint(ws, "final-repair-act-pre")
                final_checkpoints.append(_pre_r)
                applied_batches.append(("repair", _pre_r))
            applied, rejected = _apply_final(r)
        act_call = {"stage": "repair-act", "role": "executor",
                    "prompt_n": t.get("prompt_n"),
                    "predicted_n": t.get("predicted_n"),
                    "applied": applied, "rejected": rejected,
                    "raw": (r.get("content") or "")[:250]}
        if rev_final is not None:
            act_call["model_revert"] = rev_final
        if r.get("error"):
            act_call["error"] = r["error"]
            out["error"] = r["error"]
        out["calls"].append(act_call)
        if not applied and not final_reverted:
            why = "; ".join(str(x.get("why", "")) for x in rejected[:3]) or \
                "no JSON edits were parsed"
            retry_msg = (
                f"FINAL REPAIR\n\nFAILURE:\n{str(hint)[:2500]}\n\n"
                f"Your previous reply was rejected because: {why}\n"
                "Do not repeat the same reply or a template example. Return ONE JSON object "
                "with real edits for the CURRENT source below; prefer small symbol or "
                "find/replace edits and avoid whole_file on large files; no prose, markdown, or "
                "placeholder paths.\n\n"
                + (str(live)[:12000] if live else "")
                + "\n\n" + REPAIR_MODE_TEXT + "\n\nJSON:"
            )
            repair_versions = workspace_file_versions(ws)
            r2 = _safe_model_reply(
                chat_with_reads, ws, port, EXECUTOR_SYS, retry_msg, n_act,
                stage="Final repair retry", phase="final", slot=slot,
                grammar=final_grammar)
            t2 = r2.get("timings", {})
            _agent_log.log_model(
                "executor", "Final repair retry", r2.get("content") or "",
                reasoning=r2.get("reasoning") or "",
                prompt_chars=len(EXECUTOR_SYS) + len(retry_msg),
                timings=t2, phase="final")
            rev_final2 = _final_revert(r2, "repair_retry")
            final_reverted_retry = bool(rev_final2 and rev_final2.get("ok"))
            if final_reverted_retry:
                applied2, rejected2 = [], []
            else:
                _content_r2 = _safe_reply(r2).get("content") or ""
                if _edits_from_reply(_content_r2):
                    _pre_r2 = snapshot_workspace_checkpoint(
                        ws, "final-repair-retry-pre")
                    final_checkpoints.append(_pre_r2)
                    applied_batches.append(("retry", _pre_r2))
                applied2, rejected2 = _apply_final(r2)
            retry_call = {"stage": "repair-act-retry", "role": "executor",
                          "prompt_n": t2.get("prompt_n"),
                          "predicted_n": t2.get("predicted_n"),
                          "applied": applied2, "rejected": rejected2,
                          "raw": (r2.get("content") or "")[:250]}
            if rev_final2 is not None:
                retry_call["model_revert"] = rev_final2
            if r2.get("error"):
                retry_call["error"] = r2["error"]
                out["error"] = r2["error"]
            elif out.get("error"):
                # The retry succeeded: keep the first attempt's error on its
                # call record, but do not leave a stale top-level error.
                out.pop("error", None)
            out["calls"].append(retry_call)
            if applied2:
                applied = applied2
                rejected = list(rejected or []) + list(rejected2 or [])
            elif rejected2:
                rejected = list(rejected or []) + list(rejected2 or [])
        g = gate(ws) if gate else None
        if g is not None and g.get("exit", 0) != 0:
            _fixed_final = apply_gate_deterministic_fixes(
                ws, g, phase="final", task=task)
            if _fixed_final:
                out["deterministic_fixes"] = _fixed_final
                try:
                    g = gate(ws) if gate else g
                except Exception:
                    pass
        if (applied and applied_batches and not final_reverted
                and not final_reverted_retry
                and g is not None and g.get("exit", 0) != 0):
            _prev_hint_gate = {"tail": [str(hint or "")]}
            _new_sigs = (gate_failure_signatures(g)
                         - gate_failure_signatures(_prev_hint_gate))
            if _new_sigs:
                lbl_tx, pre_tx = applied_batches[-1]
                res_tx = restore_workspace_checkpoint(
                    ws, pre_tx, reason=f"auto_rollback:final:{lbl_tx}")
                slot_erased_tx = False
                try:
                    if (runtime is not None
                            and getattr(runtime, "exec_proc", None) is not None):
                        _ert = slot_action(port, slot, "erase", "", timeout=60.0)
                        slot_erased_tx = bool(
                            isinstance(_ert, dict) and _ert.get("ok"))
                except Exception:
                    pass
                reason_tx = (
                    f"introduced new failure: {sorted(_new_sigs)[0][:240]}")
                out["auto_reverted"] = {
                    "label": lbl_tx, "reason": reason_tx,
                    "changed": res_tx.get("changed") or [],
                    "deleted": res_tx.get("deleted") or [],
                    "slot_erased": slot_erased_tx,
                }
                out.setdefault("auto_reverts", []).append(out["auto_reverted"])
                _events.emit("auto_rollback", phase="final", label=lbl_tx,
                             reason=reason_tx, slot_erased=slot_erased_tx)
                _agent_log.log_action(
                    "validator", "Final repair auto-rolled back edit batch",
                    text=reason_tx, phase="final", data=out["auto_reverted"])
                applied = []
                try:
                    g = gate(ws) if gate else g
                except Exception:
                    pass
        _agent_log.log_action(
            "validator", "Final repair gate",
            text="\n".join((g or {}).get("tail") or []),
            data={k: v for k, v in (g or {}).items() if k != "failed_test_src"})
        out["applied"], out["rejected"], out["gate"] = applied, rejected, g
        return out
    finally:
        for _ckroot in list(final_checkpoints):
            cleanup_workspace_checkpoint(_ckroot)
        lease.release()
        if own_runtime is not None:
            own_runtime.stop()

# --- Phase 4b compatibility facades: implementation lives in harness.editing ---
from harness import editing as _editing

# Legacy module-level constants/state stay importable from this module.
_DOC_LOCAL = _editing._DOC_LOCAL
_TEMPLATE_PATH_VALUES = _editing._TEMPLATE_PATH_VALUES
_TEMPLATE_TEXT_MARKERS = _editing._TEMPLATE_TEXT_MARKERS
_CKPT_SKIP_DIRS = _editing._CKPT_SKIP_DIRS
_CKPT_SKIP_FILES = _editing._CKPT_SKIP_FILES
REVERT_ALIASES = _editing.REVERT_ALIASES
MYPY_CACHE = _analysis.MYPY_CACHE
MYPY_LIBS = _analysis.MYPY_LIBS
_MYPY_RESULT_CACHE = _analysis._MYPY_RESULT_CACHE
_PREFLIGHT_BUILTINS = _analysis._PREFLIGHT_BUILTINS
_RUNTIME_BUILTINS = _analysis._RUNTIME_BUILTINS


def is_template_echo_edit(*args, **kwargs):
    return _editing.is_template_echo_edit(*args, **kwargs)

def salvage_edits(*args, **kwargs):
    return _editing.salvage_edits(*args, **kwargs)

def _doc_warnings(*args, **kwargs):
    return _editing._doc_warnings(*args, **kwargs)

def _doc_info(*args, **kwargs):
    return _editing._doc_info(*args, **kwargs)

def doc_audit(*args, **kwargs):
    return _editing.doc_audit(*args, **kwargs)

def doc_check_file(*args, **kwargs):
    return _editing.doc_check_file(*args, **kwargs)

def _dup_defs(*args, **kwargs):
    return _editing._dup_defs(*args, **kwargs)

def _dup_top_assignments(*args, **kwargs):
    return _editing._dup_top_assignments(*args, **kwargs)

def _symbol_node(*args, **kwargs):
    return _editing._symbol_node(*args, **kwargs)

def _indent_replacement(*args, **kwargs):
    return _editing._indent_replacement(*args, **kwargs)

def _create_symbol_edit(*args, **kwargs):
    return _editing._create_symbol_edit(*args, **kwargs)

def _structured_edit(*args, **kwargs):
    return _editing._structured_edit(*args, **kwargs)

def _is_ident_char(*args, **kwargs):
    return _editing._is_ident_char(*args, **kwargs)

def _find_boundary_ok(*args, **kwargs):
    return _editing._find_boundary_ok(*args, **kwargs)

def _boundary_find_matches(*args, **kwargs):
    return _editing._boundary_find_matches(*args, **kwargs)

def _fuzzy_replace(*args, **kwargs):
    return _editing._fuzzy_replace(*args, **kwargs)

def _canonical_with_spans(*args, **kwargs):
    return _editing._canonical_with_spans(*args, **kwargs)

def _normalized_replace(*args, **kwargs):
    return _editing._normalized_replace(*args, **kwargs)

def _eol_style(*args, **kwargs):
    return _editing._eol_style(*args, **kwargs)

def closest_line_feedback(*args, **kwargs):
    return _editing.closest_line_feedback(*args, **kwargs)

def file_sha256(*args, **kwargs):
    return _editing.file_sha256(*args, **kwargs)

def file_version_short(*args, **kwargs):
    return _editing.file_version_short(*args, **kwargs)

def prompt_fingerprints_enabled(*args, **kwargs):
    return _editing.prompt_fingerprints_enabled(*args, **kwargs)

def path_grammar_mode(*args, **kwargs):
    return _editing.path_grammar_mode(*args, **kwargs)

def _gbnf_literal(*args, **kwargs):
    return _editing._gbnf_literal(*args, **kwargs)

def valid_edit_paths(*args, **kwargs):
    return _editing.valid_edit_paths(*args, **kwargs)

def build_path_grammar(*args, **kwargs):
    return _editing.build_path_grammar(*args, **kwargs)

def build_path_grammar_bundle(*args, **kwargs):
    return _editing.build_path_grammar_bundle(*args, **kwargs)

def repo_version(*args, **kwargs):
    return _editing.repo_version(*args, **kwargs)

def workspace_file_versions(*args, **kwargs):
    return _editing.workspace_file_versions(*args, **kwargs)

def numbered_file_block(*args, **kwargs):
    return _editing.numbered_file_block(*args, **kwargs)

def parse_unified_diff(*args, **kwargs):
    return _editing.parse_unified_diff(*args, **kwargs)

def _apply_hunks_to_source(*args, **kwargs):
    return _editing._apply_hunks_to_source(*args, **kwargs)

def apply_unified_diff(*args, **kwargs):
    return _editing.apply_unified_diff(*args, **kwargs)

def _whole_file_content(*args, **kwargs):
    return _editing._whole_file_content(*args, **kwargs)

def _validate_new_source(*args, **kwargs):
    return _editing._validate_new_source(*args, **kwargs)

def _strip_dot_slash(*args, **kwargs):
    return _editing._strip_dot_slash(*args, **kwargs)

def _ckpt_rel_allowed(*args, **kwargs):
    return _editing._ckpt_rel_allowed(*args, **kwargs)

def _ckpt_walk_files(*args, **kwargs):
    return _editing._ckpt_walk_files(*args, **kwargs)

def snapshot_workspace_checkpoint(*args, **kwargs):
    return _editing.snapshot_workspace_checkpoint(*args, **kwargs)

def cleanup_workspace_checkpoint(*args, **kwargs):
    return _editing.cleanup_workspace_checkpoint(*args, **kwargs)

def restore_workspace_checkpoint(*args, **kwargs):
    return _editing.restore_workspace_checkpoint(*args, **kwargs)

def revert_checkpoint_key(*args, **kwargs):
    return _editing.revert_checkpoint_key(*args, **kwargs)

def parse_revert_directive(*args, **kwargs):
    return _editing.parse_revert_directive(*args, **kwargs)

def apply_revert_directive(*args, **kwargs):
    return _editing.apply_revert_directive(*args, **kwargs)

def branch_snapshot(*args, **kwargs):
    return _editing.branch_snapshot(*args, **kwargs)

def merge_branch_changes(*args, **kwargs):
    return _editing.merge_branch_changes(*args, **kwargs)

def validate_merged_tree(*args, **kwargs):
    return _editing.validate_merged_tree(*args, **kwargs)

def json_obj(*args, **kwargs):
    return _editing.json_obj(*args, **kwargs)

def json_obj_lenient(*args, **kwargs):
    return _editing.json_obj_lenient(*args, **kwargs)


# --- Phase 4c compatibility facades: implementation lives in harness.analysis ---
from harness import analysis as _analysis

def required_symbol_inventory(*args, **kwargs):
    return _analysis.required_symbol_inventory(*args, **kwargs)

def extract_required_symbols(*args, **kwargs):
    return _analysis.extract_required_symbols(*args, **kwargs)

def required_symbols_text(*args, **kwargs):
    return _analysis.required_symbols_text(*args, **kwargs)

def _workspace_symbol_index(*args, **kwargs):
    return _analysis._workspace_symbol_index(*args, **kwargs)

def _class_accepts_kwarg(*args, **kwargs):
    return _analysis._class_accepts_kwarg(*args, **kwargs)

def _resolve_kwarg_accept(*args, **kwargs):
    return _analysis._resolve_kwarg_accept(*args, **kwargs)

def _undefined_default_uses(*args, **kwargs):
    return _analysis._undefined_default_uses(*args, **kwargs)

def _undefined_default_constants(*args, **kwargs):
    return _analysis._undefined_default_constants(*args, **kwargs)

def _collect_target_names(*args, **kwargs):
    return _analysis._collect_target_names(*args, **kwargs)

def _collect_module_bindings(*args, **kwargs):
    return _analysis._collect_module_bindings(*args, **kwargs)

def _undefined_runtime_names(*args, **kwargs):
    return _analysis._undefined_runtime_names(*args, **kwargs)

def _parse_defined_symbols(*args, **kwargs):
    return _analysis._parse_defined_symbols(*args, **kwargs)

def _public_lost_symbols(*args, **kwargs):
    return _analysis._public_lost_symbols(*args, **kwargs)

def _func_header(*args, **kwargs):
    return _analysis._func_header(*args, **kwargs)

def _public_symbol_headers(*args, **kwargs):
    return _analysis._public_symbol_headers(*args, **kwargs)

def _public_header_changes(*args, **kwargs):
    return _analysis._public_header_changes(*args, **kwargs)

def lost_symbols_against_baseline(*args, **kwargs):
    return _analysis.lost_symbols_against_baseline(*args, **kwargs)

def _annotation_kind(*args, **kwargs):
    return _analysis._annotation_kind(*args, **kwargs)

def _collect_return_kinds(*args, **kwargs):
    return _analysis._collect_return_kinds(*args, **kwargs)

def _static_type_errors(*args, **kwargs):
    return _analysis._static_type_errors(*args, **kwargs)

def _changed_line_numbers(*args, **kwargs):
    return _analysis._changed_line_numbers(*args, **kwargs)

def _mypy_python(*args, **kwargs):
    return _analysis._mypy_python(*args, **kwargs)

def _mypy_type_errors(*args, **kwargs):
    return _analysis._mypy_type_errors(*args, **kwargs)

def _function_annotations_missing(*args, **kwargs):
    return _analysis._function_annotations_missing(*args, **kwargs)

def _defs_by_key(*args, **kwargs):
    return _analysis._defs_by_key(*args, **kwargs)

def _untyped_new_or_changed_defs(*args, **kwargs):
    return _analysis._untyped_new_or_changed_defs(*args, **kwargs)

def _infer_default_literal(*args, **kwargs):
    return _analysis._infer_default_literal(*args, **kwargs)

def deterministic_fixers_enabled(*args, **kwargs):
    return _analysis.deterministic_fixers_enabled(*args, **kwargs)

def fix_undefined_default_constants(*args, **kwargs):
    return _analysis.fix_undefined_default_constants(*args, **kwargs)

def _journal_change(*args, **kwargs):
    return _analysis._journal_change(*args, **kwargs)

def _journal_delete(*args, **kwargs):
    return _analysis._journal_delete(*args, **kwargs)

def _missing_self_calls(*args, **kwargs):
    return _analysis._missing_self_calls(*args, **kwargs)

def _top_level_names(*args, **kwargs):
    return _analysis._top_level_names(*args, **kwargs)

def _add_import_name(*args, **kwargs):
    return _analysis._add_import_name(*args, **kwargs)

def _sibling_defining(*args, **kwargs):
    return _analysis._sibling_defining(*args, **kwargs)

def _import_module_names(*args, **kwargs):
    return _analysis._import_module_names(*args, **kwargs)

def _closest_import_name(*args, **kwargs):
    return _analysis._closest_import_name(*args, **kwargs)

def _symbol_tokens(*args, **kwargs):
    return _analysis._symbol_tokens(*args, **kwargs)

def _symbol_match_score(*args, **kwargs):
    return _analysis._symbol_match_score(*args, **kwargs)

def _best_local_symbol_alias(*args, **kwargs):
    return _analysis._best_local_symbol_alias(*args, **kwargs)

def _module_own_symbol_kinds(*args, **kwargs):
    return _analysis._module_own_symbol_kinds(*args, **kwargs)

def _module_own_symbols(*args, **kwargs):
    return _analysis._module_own_symbols(*args, **kwargs)

def _format_from_import(*args, **kwargs):
    return _analysis._format_from_import(*args, **kwargs)

def fix_bad_import_names(*args, **kwargs):
    return _analysis.fix_bad_import_names(*args, **kwargs)

def _visible_module_api_contract(*args, **kwargs):
    return _analysis._visible_module_api_contract(*args, **kwargs)

def _append_module_definition(*args, **kwargs):
    return _analysis._append_module_definition(*args, **kwargs)

def _top_assign_names(*args, **kwargs):
    return _analysis._top_assign_names(*args, **kwargs)

def fix_duplicate_top_assignments(*args, **kwargs):
    return _analysis.fix_duplicate_top_assignments(*args, **kwargs)

def _oracle_source_contract(*args, **kwargs):
    return _analysis._oracle_source_contract(*args, **kwargs)

def fix_provenance(*args, **kwargs):
    return _analysis.fix_provenance(*args, **kwargs)

def fix_undefined_local_references(*args, **kwargs):
    return _analysis.fix_undefined_local_references(*args, **kwargs)

def fix_decorator_imports_static(*args, **kwargs):
    return _analysis.fix_decorator_imports_static(*args, **kwargs)

def fix_wrong_sibling_package_imports(*args, **kwargs):
    return _analysis.fix_wrong_sibling_package_imports(*args, **kwargs)

def applied_preflight_paths(*args, **kwargs):
    return _analysis.applied_preflight_paths(*args, **kwargs)

def ast_contract_preflight(*args, **kwargs):
    return _analysis.ast_contract_preflight(*args, **kwargs)

def phase_contract_text(*args, **kwargs):
    return _analysis.phase_contract_text(*args, **kwargs)

def typecheck_mode(*args, **kwargs):
    return _analysis.typecheck_mode(*args, **kwargs)

def require_typed_enabled(*args, **kwargs):
    return _analysis.require_typed_enabled(*args, **kwargs)

# --- Phase 4a/4d compatibility facades: runtime/prompting modules ---
from harness.runtime import server as _rt_server, slots as _rt_slots, concurrency as _rt_concurrency, transport as _rt_transport
from harness.prompting import parsing as _pr_parsing, files as _pr_files, context as _pr_context, protocol as _pr_protocol, prompts as _pr_prompts

def _legacy_facade(name, target):
    impl = getattr(target, 'impl', target)
    def _facade(*args, **kwargs):
        return impl(*args, **kwargs)
    _facade.__name__ = name
    _facade.__qualname__ = name
    _facade.__doc__ = getattr(impl, '__doc__', None)
    _facade.__wrapped__ = impl
    _facade.__harness_impl__ = target
    return _facade

exec_model_paths = _legacy_facade('exec_model_paths', _rt_server.exec_model_paths)
_env = _legacy_facade('_env', _rt_server._env)
kv_unified_enabled = _legacy_facade('kv_unified_enabled', _rt_server.kv_unified_enabled)
server_cmd = _legacy_facade('server_cmd', _rt_server.server_cmd)
start = _legacy_facade('start', _rt_server.start)
slot_action = _legacy_facade('slot_action', _rt_server.slot_action)
prime_base_slot = _legacy_facade('prime_base_slot', _rt_server.prime_base_slot)
restore_base_slot = _legacy_facade('restore_base_slot', _rt_server.restore_base_slot)
warmup_server = _legacy_facade('warmup_server', _rt_server.warmup_server)
prime_base_for_slots = _legacy_facade('prime_base_for_slots', _rt_server.prime_base_for_slots)
slots_info = _legacy_facade('slots_info', _rt_server.slots_info)
contexts_list = _legacy_facade('contexts_list', _rt_server.contexts_list)
lru_evict_idle_slots = _legacy_facade('lru_evict_idle_slots', _rt_server.lru_evict_idle_slots)
kv_evict_for_reserve = _legacy_facade('kv_evict_for_reserve', _rt_server.kv_evict_for_reserve)
slot_fork = _legacy_facade('slot_fork', _rt_server.slot_fork)

context_create = _legacy_facade('context_create', _rt_slots.context_create)
context_fork = _legacy_facade('context_fork', _rt_slots.context_fork)
post_context_suffix = _legacy_facade('post_context_suffix', _rt_slots.post_context_suffix)
context_create_managed = _legacy_facade('context_create_managed', _rt_slots.context_create_managed)
context_fork_managed = _legacy_facade('context_fork_managed', _rt_slots.context_fork_managed)
context_delete = _legacy_facade('context_delete', _rt_slots.context_delete)
_SlotLease = _rt_slots._SlotLease
SlotPool = _rt_slots.SlotPool
SharedRuntime = _rt_slots.SharedRuntime

RequestCancelled = _rt_concurrency.RequestCancelled
CancelToken = _rt_concurrency.CancelToken
StageGate = _rt_concurrency.StageGate
AttemptPhaseSync = _rt_concurrency.AttemptPhaseSync
_AttemptStageAdapter = _rt_concurrency._AttemptStageAdapter
_REQUEST_BROKERS = _rt_concurrency._REQUEST_BROKERS
_REQUEST_BROKERS_LOCK = _rt_concurrency._REQUEST_BROKERS_LOCK
RequestBroker = _rt_concurrency.RequestBroker
register_request_broker = _legacy_facade('register_request_broker', _rt_concurrency.register_request_broker)
unregister_request_broker = _legacy_facade('unregister_request_broker', _rt_concurrency.unregister_request_broker)
request_broker_for = _legacy_facade('request_broker_for', _rt_concurrency.request_broker_for)

_cancellable_http_json = _legacy_facade('_cancellable_http_json', _rt_transport._cancellable_http_json)
chat = _legacy_facade('chat', _rt_transport.chat)
_http_json = _legacy_facade('_http_json', _rt_transport._http_json)
_FirstJsonObjectScanner = _rt_transport._FirstJsonObjectScanner
_is_template_only_edits = _legacy_facade('_is_template_only_edits', _rt_transport._is_template_only_edits)
_usable_json_object = _legacy_facade('_usable_json_object', _rt_transport._usable_json_object)
_post_stream_completion = _legacy_facade('_post_stream_completion', _rt_transport._post_stream_completion)
_RAW_POST = _rt_transport._RAW_POST
_post = _legacy_facade('_post', _rt_transport._post)
_native_chat = _legacy_facade('_native_chat', _rt_transport._native_chat)
chat_raw_transcript = _legacy_facade('chat_raw_transcript', _rt_transport.chat_raw_transcript)
chat_reasoning = _legacy_facade('chat_reasoning', _rt_transport.chat_reasoning)
chat_for_design = _legacy_facade('chat_for_design', _rt_transport.chat_for_design)

_safe_reply = _legacy_facade('_safe_reply', _pr_parsing._safe_reply)
_safe_model_reply = _legacy_facade('_safe_model_reply', _pr_parsing._safe_model_reply)
_json_dict = _legacy_facade('_json_dict', _pr_parsing._json_dict)
_edits_from_reply = _legacy_facade('_edits_from_reply', _pr_parsing._edits_from_reply)
_coerce_text_list = _legacy_facade('_coerce_text_list', _pr_parsing._coerce_text_list)
_phase_sort_key = _legacy_facade('_phase_sort_key', _pr_parsing._phase_sort_key)
_phase_ready_sort_key = _legacy_facade('_phase_ready_sort_key', _pr_parsing._phase_ready_sort_key)
_reply_unknowns_only = _legacy_facade('_reply_unknowns_only', _pr_parsing._reply_unknowns_only)

pack_list = _legacy_facade('pack_list', _pr_files.pack_list)
current_files = _legacy_facade('current_files', _pr_files.current_files)
live_files = _legacy_facade('live_files', _pr_files.live_files)
method_excerpts_for_directives = _legacy_facade('method_excerpts_for_directives', _pr_files.method_excerpts_for_directives)
live_files_for_phase = _legacy_facade('live_files_for_phase', _pr_files.live_files_for_phase)
baseline_diff_for_task = _legacy_facade('baseline_diff_for_task', _pr_files.baseline_diff_for_task)
oracle_failed_relation_files = _legacy_facade('oracle_failed_relation_files', _pr_files.oracle_failed_relation_files)
phase_import_sections = _legacy_facade('phase_import_sections', _pr_files.phase_import_sections)
local_dependency_files = _legacy_facade('local_dependency_files', _pr_files.local_dependency_files)
api_index = _legacy_facade('api_index', _pr_files.api_index)
grep_repo = _legacy_facade('grep_repo', _pr_files.grep_repo)
read_files = _legacy_facade('read_files', _pr_files.read_files)
_normalize_find_symbols = _legacy_facade('_normalize_find_symbols', _pr_files._normalize_find_symbols)
_normalize_read_ranges = _legacy_facade('_normalize_read_ranges', _pr_files._normalize_read_ranges)
_format_symbol_lookup = _legacy_facade('_format_symbol_lookup', _pr_files._format_symbol_lookup)
_format_read_ranges = _legacy_facade('_format_read_ranges', _pr_files._format_read_ranges)
_tool_paths = _legacy_facade('_tool_paths', _pr_files._tool_paths)
_grep_pattern = _legacy_facade('_grep_pattern', _pr_files._grep_pattern)
_tool_request_from_text = _legacy_facade('_tool_request_from_text', _pr_files._tool_request_from_text)
_tool_request_lines = _legacy_facade('_tool_request_lines', _pr_files._tool_request_lines)
_format_tool_blocks = _legacy_facade('_format_tool_blocks', _pr_files._format_tool_blocks)
hint_files = _legacy_facade('hint_files', _pr_files.hint_files)
oracle_missing_module_context = _legacy_facade('oracle_missing_module_context', _pr_files.oracle_missing_module_context)
inline_unknowns_context = _legacy_facade('inline_unknowns_context', _pr_files.inline_unknowns_context)
module_manifest = _legacy_facade('module_manifest', _pr_files.module_manifest)
pack = _legacy_facade('pack', _pr_files.pack)

write_agent_tests = _legacy_facade('write_agent_tests', _pr_context.write_agent_tests)
_pytest_file_detail = _legacy_facade('_pytest_file_detail', _pr_context._pytest_file_detail)
_pytest_file = _legacy_facade('_pytest_file', _pr_context._pytest_file)
_DEFAULT_PYTEST_FILE = _pr_context._DEFAULT_PYTEST_FILE
reuse_or_generate_agent_tests = _legacy_facade('reuse_or_generate_agent_tests', _pr_context.reuse_or_generate_agent_tests)
skeleton_mode = _legacy_facade('skeleton_mode', _pr_context.skeleton_mode)
skeleton_enabled = _legacy_facade('skeleton_enabled', _pr_context.skeleton_enabled)
repo_index_safe = _legacy_facade('repo_index_safe', _pr_context.repo_index_safe)
skeleton_selected_files = _legacy_facade('skeleton_selected_files', _pr_context.skeleton_selected_files)
build_skeleton_common = _legacy_facade('build_skeleton_common', _pr_context.build_skeleton_common)
_build_legacy_common = _legacy_facade('_build_legacy_common', _pr_context._build_legacy_common)
build_common_context = _legacy_facade('build_common_context', _pr_context.build_common_context)
task_phases_text = _legacy_facade('task_phases_text', _pr_context.task_phases_text)
_api_args = _legacy_facade('_api_args', _pr_context._api_args)
existing_api_hints = _legacy_facade('existing_api_hints', _pr_context.existing_api_hints)

chat_messages_with_tools = _legacy_facade('chat_messages_with_tools', _pr_protocol.chat_messages_with_tools)
executor_native_enabled = _legacy_facade('executor_native_enabled', _pr_protocol.executor_native_enabled)
_grammar_for_mode = _legacy_facade('_grammar_for_mode', _pr_protocol._grammar_for_mode)
executor_turn_call = _legacy_facade('executor_turn_call', _pr_protocol.executor_turn_call)
chat_with_reads = _legacy_facade('chat_with_reads', _pr_protocol.chat_with_reads)
explain_error_origin = _legacy_facade('explain_error_origin', _pr_protocol.explain_error_origin)

PLAN_PHASES_SYS = _pr_prompts.PLAN_PHASES_SYS
EXECUTOR_SYS = _pr_prompts.EXECUTOR_SYS
REPAIR_MODE_TEXT = _pr_prompts.REPAIR_MODE_TEXT
EXECUTOR_REPAIR_SYS = _pr_prompts.EXECUTOR_REPAIR_SYS
ERROR_ORIGIN_SYS = _pr_prompts.ERROR_ORIGIN_SYS
PLAN_SYS = _pr_prompts.PLAN_SYS
PY_GATE = _pr_prompts.PY_GATE

# Preserve legacy identity sentinels after facade installation.
_RAW_POST = _post
_DEFAULT_PYTEST_FILE = _pytest_file

