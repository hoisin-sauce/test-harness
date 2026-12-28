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
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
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
from harness.prompting.failures import failing_location_context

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
        # Do not mask a broken local edit (undefined variable/parameter typo)
        # by inventing an import for a name that is bound locally somewhere in
        # the same module; also skip stdlib imports for look-alike variable names.
        locally_bound: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.arg):
                locally_bound.add(node.arg)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                locally_bound.add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node is not tree:
                    pass
            elif isinstance(node, ast.ExceptHandler) and node.name:
                locally_bound.add(node.name)
        missing = [nm for nm in missing if nm not in locally_bound]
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
                        if (_analysis._canonical_symbol_name(b)
                                == _analysis._canonical_symbol_name(nm)):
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









def apply_gate_deterministic_fixes(ws: Path, g: dict | None, *,
                                   phase=None, task: dict | None = None,
                                   on_before_write=None) -> list[dict]:
    """Run generic deterministic fixers on a failed gate result."""
    if not isinstance(g, dict) or g.get("exit", 0) == 0:
        return []
    fix_text = "\n".join(str(x) for x in (g.get("tail") or []))
    if g.get("failed_test_src"):
        fix_text += "\n" + str(g.get("failed_test_src"))
    _scope_paths: list[str] = []
    if isinstance(task, dict):
        for _rf in task.get("required_files") or []:
            _rel = str(_rf or "").replace("\\", "/").lstrip("/")
            if _rel and _rel not in _scope_paths:
                _scope_paths.append(_rel)
        phases = task.get("phases") or []
        if phase == "final":
            for ph_i in phases:
                if isinstance(ph_i, dict):
                    for _pf in ph_i.get("files") or []:
                        _rel = str(_pf or "").replace("\\", "/").lstrip("/")
                        if _rel and _rel not in _scope_paths:
                            _scope_paths.append(_rel)
        else:
            for ph_i in phases:
                if isinstance(ph_i, dict) and str(ph_i.get("id")) == str(phase):
                    for _pf in ph_i.get("files") or []:
                        _rel = str(_pf or "").replace("\\", "/").lstrip("/")
                        if _rel and _rel not in _scope_paths:
                            _scope_paths.append(_rel)
    fixers_ok = _analysis.deterministic_fixers_enabled(task)
    fixers_agg = fixers_ok and _contract.aggressive_fixers_enabled(task)
    # Always-safe evidence-local repairs (existing compatibility contract).
    fixed = (list(fix_duplicate_top_assignments(
                     ws, fix_text, on_before_write=on_before_write) or [])
             + list(fix_bad_import_names(ws, fix_text) or [])
             + list(fix_missing_local_imports(ws, fix_text) or [])
             + list(fix_undefined_local_references(ws, fix_text) or []))
    if fixers_ok:
        fixed += list(_contract.run_named_fixers(
            ws, [s.id for s in _contract.gate_fixers(opt_in=fixers_agg)],
            context={"fix_text": fix_text, "text": fix_text,
                     "evidence_text": fix_text, "task": task,
                     "paths": _scope_paths},
            on_before_write=on_before_write) or [])
        if fixers_agg:
            fixed += list(fix_missing_module_exports(ws, fix_text) or [])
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

def _safe(ws: Path, rel: str, *, allow_create: bool = False) -> Path | None:
    return _wg.resolve_workspace_path(
        ws, rel or "", allow_tests=True,
        require_root_exists=not allow_create)


def _coerce_internal_dotdot_path(ws: Path, rel: str, *,
                                 allow_missing: bool = False,
                                 authorized_create: set[str] | None = None) -> str:
    """Coerce ``dir/../file`` to the same-dir target ``dir/file``.

    Models sometimes emit ``pkg/sub/../file.py`` when they mean
    ``pkg/sub/file.py``.  Internal ``..`` segments are stripped to a safe
    in-workspace candidate; leading ``..`` escapes stay rejected.  For
    existing files the candidate must exist; creation edits may target a path
    that does not exist yet (declared targets may create a new top-level dir).
    """
    parts = str(rel or "").replace("\\", "/").split("/")
    if not parts or ".." not in parts or parts[0] == "..":
        return rel
    if _safe(ws, rel) is not None:
        return rel
    cand = "/".join(p for p in parts if p not in ("..", "."))
    if not cand or cand == rel:
        return rel
    authorized = bool(
        allow_missing and authorized_create
        and _wg.normalize_rel_path(cand) in authorized_create)
    p = _safe(ws, cand, allow_create=authorized)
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


def _gate_explicit_failed_tests(g: dict | None) -> set[str] | None:
    """Explicit failed node ids stored by a full-results gate, else None."""
    if not isinstance(g, dict):
        return None
    raw = g.get("failed_tests")
    if not isinstance(raw, list):
        return None
    out: set[str] = set()
    for item in raw:
        s = str(item or "").strip().replace("\\", "/")
        if s:
            out.add(s)
    return out


def _gate_failed_tests(g: dict | None) -> set[str]:
    """FAILED test node ids reported by a gate tail (``file::test``)."""
    if not isinstance(g, dict):
        return set()
    explicit = _gate_explicit_failed_tests(g)
    if explicit is not None:
        return explicit
    text = "\n".join(str(x) for x in (g.get("tail") or [])) + "\n" + str(g.get("last") or "")
    out: set[str] = set()
    for m in re.finditer(
            r"\b([A-Za-z0-9_./\\-]+\.py)::([A-Za-z0-9_\[\]\-]+)", text):
        rel = m.group(1).replace("\\", "/")
        out.add(f"{rel}::{m.group(2)}")
    return out


def _gate_failure_locations(g: dict | None) -> dict[str, int]:
    """Map normalized test file path -> deepest failing source line in tail."""
    if not isinstance(g, dict):
        return {}
    out: dict[str, int] = {}
    for line in list(g.get("tail") or []) + [g.get("last") or ""]:
        s = str(line).strip().replace("\\", "/")
        m = re.match(r"^([A-Za-z0-9_./-]+\.py):(\d+):", s)
        if not m:
            continue
        pth, lno = m.group(1), int(m.group(2))
        if not pth.startswith("tests/"):
            continue
        if lno > out.get(pth, 0):
            out[pth] = lno
    return out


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
        prev_failed = _gate_failed_tests(prev_gate)
        now_failed = _gate_failed_tests(now_gate)
        prev_explicit = _gate_explicit_failed_tests(prev_gate)
        now_explicit = _gate_explicit_failed_tests(now_gate)
        if prev_explicit is not None and now_explicit is not None:
            new_nodes = now_explicit - prev_explicit
            if new_nodes:
                return ("introduced new failing test(s): "
                        + ", ".join(sorted(new_nodes)[:4]))
            if prev_explicit - now_explicit:
                return None
        # With ``pytest -x`` only the first failing test is reported: if the
        # previous first failure was fixed and a different test now fails,
        # that is progress (a latent failure surfaced), not a regression.
        # When both gates provided full failed-node sets, a different node is
        # instead an explicit new failure handled above.
        if ((prev_explicit is None or now_explicit is None)
                and prev_failed and now_failed
                and prev_failed.isdisjoint(now_failed)):
            return None
        # Same test still reports failure but at a deeper source line: the
        # earlier failing assertion passed, so keep the edit.
        if prev_failed and now_failed and (prev_failed & now_failed):
            prev_lines = _gate_failure_locations(prev_gate)
            now_lines = _gate_failure_locations(now_gate)
            for node in prev_failed & now_failed:
                test_file = node.split("::", 1)[0]
                if (test_file in prev_lines and test_file in now_lines
                        and now_lines[test_file] > prev_lines[test_file]):
                    return None
        new_sigs = gate_failure_signatures(now_gate) - gate_failure_signatures(prev_gate)
        if new_sigs:
            return f"introduced new failure: {sorted(new_sigs)[0][:240]}"
        prev_n = gate_failure_count(prev_gate)
        now_n = gate_failure_count(now_gate)
        if now_n > prev_n:
            return f"failure count worsened from {prev_n} to {now_n}"
    return None






def _edit_rejection_hint(r: dict) -> str:
    """Actionable recovery guidance appended to an apply_edits rejection."""
    why = str(r.get("why") or "").strip().lower()
    if "evaluator test file is immutable" in why:
        return ("tests and test infrastructure are locked; edit production code "
                "under the repository package instead")
    if why.startswith("bad path") or "unsafe file path" in why:
        return ("copy a valid repository path verbatim from the manifest or "
                "DECLARED TARGET FILES; create missing declared files with "
                "whole_file/content or find:\"\" + replace")
    if why.startswith("empty find on existing file"):
        return ('use {"whole_file": true, "content": "<full file>"} for a full '
                "rewrite or provide a non-empty exact find/replace")
    if why.startswith("file missing"):
        return ('create the missing file with {"whole_file": true, "content": '
                '"<full file>"} or {"find": "", "replace": "<full file>"}')
    if ("find occurs" in why or "find/replace disabled" in why
            or "find/replace anchors failed" in why):
        return ("copy the exact find text verbatim from the CURRENT block, or use "
                "a symbol/line_start/line_end/whole_file edit")
    if "not found" in why or "matches 0 definition" in why:
        return ("edit the file that owns the symbol; add missing methods with "
                '{"class":"<ExistingClass>","new_method":"def ..."}; do not '
                "create duplicate symbols in another file")
    if "template echo" in why:
        return "replace placeholder paths/text with real repository paths and code"
    if "no-op" in why:
        return "make an actual change or omit the identical edit"
    return ""


def apply_edits(ws: Path, edits: list[dict], *, stop_on_reject: bool = False,
                max_edits: int | None = None, log: bool = True,
                actor: str = "model", reason: str = "",
                expected_versions: dict[str, str] | None = None,
                forbid_find_paths: set[str] | None = None,
                allow_create_paths: set[str] | None = None) -> tuple[list, list]:
    doc_warn_list = _doc_warnings()
    doc_warn_list.clear()
    applied, rejected = [], []
    exp_versions = {_wg.normalize_rel_path(k): str(v)
                    for k, v in (expected_versions or {}).items()}
    forbid_find = {_wg.normalize_rel_path(x)
                   for x in (forbid_find_paths or set())}
    create_paths = {_wg.normalize_rel_path(x)
                    for x in (allow_create_paths or set()) if str(x or "").strip()}
    tracked_generated: set[str] = set()
    try:
        tracked_generated = {
            _wg.normalize_rel_path(k)
            for k in (_gtests.load(ws).get("tests") or {}).keys()}
    except (OSError, ValueError, TypeError):
        tracked_generated = set()

    def _edit_safe(rel_i: str, *, creation: bool = False) -> Path | None:
        authorized = bool(
            creation and _wg.normalize_rel_path(rel_i) in create_paths)
        return _safe(ws, rel_i, allow_create=authorized)

    def _locked_edit_rel(rel_i: str) -> bool:
        _resolved = _wg.resolve_workspace_path(ws, rel_i, allow_tests=True)
        _exists = None if _resolved is None else _resolved.is_file()
        return _wg.is_locked_for_edit(
            rel_i, tracked_generated, exists=_exists)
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
            ws, rel, allow_missing=_is_create_edit,
            authorized_create=create_paths)
        if _coerced_rel != rel:
            rel = _coerced_rel
            e = dict(e)
            e["path"] = rel
        if _locked_edit_rel(rel):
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
                if _locked_edit_rel(rel_i):
                    err = "evaluator test file is immutable"
                    break
                p_i = _edit_safe(rel_i, creation=True)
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
            p = _edit_safe(e.get("path") or "", creation=True)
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
        _find_pre = str(e.get("find") or "")
        p = _edit_safe(e.get("path") or "", creation=(_find_pre == ""))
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
                if why and why.startswith(("symbol ", "class ")):
                    _sym = str(e_use.get("symbol") or "").strip()
                    if not _sym:
                        _m = re.match(r"(?:symbol|class)\s+'?([^'\s]+)'?", why)
                        _sym = _m.group(1) if _m else ""
                    _owners = _editing.symbol_owner_files(ws, _sym, exclude=rel)
                    if _owners:
                        why = (f"{why} (wrong target file: {_sym} is defined "
                               f"in {_owners[0]}; edit that file instead)")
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
    for r in rejected:
        if isinstance(r, dict) and not r.get("hint"):
            _h = _edit_rejection_hint(r)
            if _h:
                r["hint"] = _h
    if log:
        for r in rejected:
            _agent_log.log_action(
                "validator", "Edit rejected",
                text=f"{r.get('path')}: {r.get('why')}",
                data=r)
    return applied, rejected



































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
        _floc_final = failing_location_context(ws, hint)
        if _floc_final:
            live = (live + _floc_final) if live else _floc_final
        diff_txt = baseline_diff_for_task(ws, task)
        repair_versions = workspace_file_versions(ws)
        final_common = ""
        if skeleton_enabled():
            common = build_skeleton_common(ws, task, spec=spec, planned="")
            final_common = common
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
            final_common = (f"You are working in a Python repository. "
                            f"The context below is the current source.\n{prefix}")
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
            why = "; ".join(format_rejection(x) for x in rejected[:4]) or \
                "no JSON edits were parsed"
            retry_live = str(live or "")
            if _floc_final and _floc_final not in retry_live:
                retry_live = (retry_live + _floc_final) if retry_live else _floc_final
            retry_msg = (
                f"FINAL REPAIR\n\n{final_common}\n\n"
                f"TASK:\n{spec}\n\n"
                f"FAILURE:\n{hint}\n\n"
                f"Your previous reply was rejected because: {why}\n"
                "Do not repeat the same reply or a template example. Return ONE JSON object "
                "with real edits for the CURRENT source below; prefer small symbol or "
                "find/replace edits and avoid whole_file on large files; no prose, markdown, or "
                "placeholder paths.\n\n"
                + (diff_txt + "\n\n" if diff_txt else "")
                + retry_live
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
_looks_truncated_json = _legacy_facade('_looks_truncated_json', _pr_parsing._looks_truncated_json)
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


# --- Phase 4e compatibility facades: harness.repair helpers ---
from harness.repair import prompts as _rp_prompts, prefetch as _rp_prefetch, stubs as _rp_stubs

classify_rejection = _legacy_facade('classify_rejection', _rp_prompts.classify_rejection)
STRATEGY_BY_CATEGORY = _rp_prompts.STRATEGY_BY_CATEGORY
REPAIR_STRATEGY_TEXTS = _rp_prompts.REPAIR_STRATEGY_TEXTS
strategy_text = _legacy_facade('strategy_text', _rp_prompts.strategy_text)
format_rejection = _legacy_facade('format_rejection', _rp_prompts.format_rejection)
stub_failure_related = _legacy_facade('stub_failure_related', _rp_prompts.stub_failure_related)
repair_prompt_prefix = _legacy_facade('repair_prompt_prefix', _rp_prompts.repair_prompt_prefix)
parse_self_review = _legacy_facade('parse_self_review', _rp_prompts.parse_self_review)
_test_source_snippet = _legacy_facade('_test_source_snippet', _rp_prompts._test_source_snippet)
oracle_relation_api_hint = _legacy_facade('oracle_relation_api_hint', _rp_prompts.oracle_relation_api_hint)
oracle_failure_source = _legacy_facade('oracle_failure_source', _rp_prompts.oracle_failure_source)
first_failure_hint = _legacy_facade('first_failure_hint', _rp_prompts.first_failure_hint)
_diff_summary = _legacy_facade('_diff_summary', _rp_prompts._diff_summary)

PrefetchJob = _rp_prefetch.PrefetchJob
_discard_prefetch_job = _legacy_facade('_discard_prefetch_job', _rp_prefetch._discard_prefetch_job)
_timings_prefill_s = _legacy_facade('_timings_prefill_s', _rp_prefetch._timings_prefill_s)

insert_missing_method_stub = _legacy_facade('insert_missing_method_stub', _rp_stubs.insert_missing_method_stub)

# --- Phase 5 compatibility facade: run() lives in harness.phase.runner ---
from harness.phase import runner as _ph_runner
run = _legacy_facade('run', _ph_runner.run)