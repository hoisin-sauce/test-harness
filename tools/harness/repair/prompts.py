"""Repair classification, strategies, failure-hint and self-review helpers."""

from __future__ import annotations

import ast
import builtins
import difflib
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import agent_log as _agent_log
import events as _events
import harness_paths as _hp
import workspace_guard as _wg
from harness import compat as _compat
from harness.compat import CallProxy, ExternalProxy, legacy_value as _legacy_value, legacy_callable as _legacy_callable
from harness.config import HarnessConfig, default_harness_root
from harness import compat as _compat
from harness.prompting.prompts import REPAIR_MODE_TEXT, EXECUTOR_SYS
json_obj = ExternalProxy("json_obj")
parse_revert_directive = ExternalProxy("parse_revert_directive")
salvage_edits = ExternalProxy("salvage_edits")
apply_edits = ExternalProxy("apply_edits")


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
    if "evaluator test file is immutable" in w:
        return "locked_path"
    if ("wrong target" in w or "wrong_target" in w
            or "defined in " in w and "this file" in w):
        return "wrong_target"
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
    "wrong_target": "wrong_target",
    "locked_path": "locked_path",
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
    "wrong_target": ("That symbol belongs to a DIFFERENT repository file than the "
                     "path you edited. Use the owning file named in the rejection "
                     "message and the CURRENT source shown for it; do not create a "
                     "duplicate class/function in an unrelated module. If the real "
                     "missing method is on a class in THAT file, edit that file."),
    "locked_path": ("That path is an evaluator/repository test that cannot be edited. "
                    "Change production code under the repository package instead; "
                    "never modify tests/ files or test infrastructure."),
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


def format_rejection(rej) -> str:
    """Render one rejection dict with its actionable hint when available."""
    if not isinstance(rej, dict):
        return str(rej or "")
    path = str(rej.get("path") or "").replace("\\", "/").lstrip("/")
    why = str(rej.get("why") or "")
    hint = str(rej.get("hint") or "").strip()
    base = f"{path}: {why}" if path else why
    if hint:
        base += f" (fix: {hint})"
    return base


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
            + "THE PHASE TESTS FAILED:\n\n" + _legacy_value("REPAIR_MODE_TEXT", REPAIR_MODE_TEXT))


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
        m_mod = re.search(
            r"ModuleNotFoundError:\s*No module named ['\"]?([A-Za-z_][\w]*)",
            assertion or text)
        if m_mod:
            parts.append(
                f"NOTE: module '{m_mod.group(1)}' is missing or misnamed; "
                "create the declared module/package file (or fix the import) "
                "instead of editing unrelated files.")
        else:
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

# --- late-bound compatibility proxies (honour ta.* monkeypatches) ---
_classify_rejection_impl = classify_rejection
classify_rejection = CallProxy('classify_rejection', _classify_rejection_impl)
_strategy_text_impl = strategy_text
strategy_text = CallProxy('strategy_text', _strategy_text_impl)
_format_rejection_impl = format_rejection
format_rejection = CallProxy('format_rejection', _format_rejection_impl)
_stub_failure_related_impl = stub_failure_related
stub_failure_related = CallProxy('stub_failure_related', _stub_failure_related_impl)
_repair_prompt_prefix_impl = repair_prompt_prefix
repair_prompt_prefix = CallProxy('repair_prompt_prefix', _repair_prompt_prefix_impl)
_parse_self_review_impl = parse_self_review
parse_self_review = CallProxy('parse_self_review', _parse_self_review_impl)
__test_source_snippet_impl = _test_source_snippet
_test_source_snippet = CallProxy('_test_source_snippet', __test_source_snippet_impl)
_oracle_relation_api_hint_impl = oracle_relation_api_hint
oracle_relation_api_hint = CallProxy('oracle_relation_api_hint', _oracle_relation_api_hint_impl)
_oracle_failure_source_impl = oracle_failure_source
oracle_failure_source = CallProxy('oracle_failure_source', _oracle_failure_source_impl)
_first_failure_hint_impl = first_failure_hint
first_failure_hint = CallProxy('first_failure_hint', _first_failure_hint_impl)
__diff_summary_impl = _diff_summary
_diff_summary = CallProxy('_diff_summary', __diff_summary_impl)
