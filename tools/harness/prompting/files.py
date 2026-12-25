"""Prompting file context: live files, API index, read/grep/tool formatting."""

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
prompt_fingerprints_enabled = ExternalProxy("prompt_fingerprints_enabled")
from .parsing import _json_dict, _edits_from_reply, _reply_unknowns_only


def pack_list(task: dict) -> list[str]:
    """Files that go into the cached prefix: the task's source plus the visible
    tests, so the executor sees the acceptance criteria it is coding against."""
    files = list(task.get("required_files") or [])
    for f in task.get("extra_context") or []:
        if f not in files:
            files.append(f)
    for f in task.get("visible_test_paths") or []:
        if f not in files:
            files.append(f)
    return files


def current_files(ws: Path, text: str, cap: int = 2, max_chars: int = 4000) -> str:
    """Live contents around the files a failure hint points at.

    The cached prefix is a snapshot from the phase start, so edits made after it
    make the model's `find` anchors stale. The hint carries `path.py:line`, so
    the window around that line is what the model needs, not the file head.
    """
    seen, out = set(), []
    for m in re.finditer(r"([A-Za-z0-9_./\\-]+\.py):(\d+)", text or ""):
        rel = m.group(1).replace("\\", "/")
        if rel.startswith("tests/") or rel in seen:
            continue
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None:
            continue
        seen.add(rel)
        try:
            raw = p.read_bytes()
            body = raw.decode("utf-8", "replace").splitlines()
        except OSError:
            continue
        ln = max(1, int(m.group(2)))
        lo, hi = max(0, ln - 1 - 45), min(len(body), ln - 1 + 65)
        chunk = "\n".join(body[lo:hi])
        if len(chunk) > max_chars:
            chunk = chunk[:max_chars] + "\n# ... truncated ..."
        ver = hashlib.sha256(raw).hexdigest()[:16]
        fp_line = f"# file-sha256: {ver}\n" if prompt_fingerprints_enabled() else ""
        out.append(f"\n\n===== CURRENT {rel} lines {lo+1}-{hi} (authoritative; use this text for find) =====\n"
                   f"{fp_line}{chunk}")
        if len(out) >= cap:
            break
    return "".join(out)


def live_files(ws: Path, paths, *, max_chars_each: int = 12000,
               max_total: int = 28000) -> str:
    """Render authoritative current source for the given repository paths."""
    out, seen, total = [], set(), 0
    repo_ver = None
    for raw in paths or []:
        p = _wg.resolve_workspace_path(ws, str(raw or ""), allow_tests=False,
                                       must_exist=True)
        if p is None:
            continue
        rel = _wg.relative_to_workspace(p, ws) or str(raw or "")
        if rel in seen:
            continue
        if rel.startswith("tests/") and not rel.rsplit("/", 1)[-1].startswith("test_agent_"):
            continue
        try:
            raw = p.read_bytes()
            body = raw.decode("utf-8", "replace")
        except OSError:
            continue
        seen.add(rel)
        ver = hashlib.sha256(raw).hexdigest()[:16]
        if len(body) > max_chars_each:
            if max_chars_each >= 400:
                marker = "\n# ... truncated; use read/read_range for the rest ...\n"
                head_n = int(max_chars_each * 0.6)
                tail_n = max(0, max_chars_each - head_n - len(marker))
                body = body[:head_n] + marker + (body[-tail_n:] if tail_n else "")
            else:
                body = body[:max_chars_each] + "\n# ... truncated; use read/read_range for the rest ..."
        fp_lines = ""
        if prompt_fingerprints_enabled():
            fp_lines = f"# file-sha256: {ver}\n"
        block = (f"\n\n===== CURRENT {rel} (authoritative; use this text for find) =====\n"
                 f"{fp_lines}{body}")
        if out and total + len(block) > max_total:
            break
        out.append(block)
        total += len(block)
    return "".join(out)


def method_excerpts_for_directives(ws: Path, ph: dict | None, dirs_txt: str,
                                   max_methods: int = 6, *, task: dict | None = None,
                                   hint: str = "") -> str:
    """Current source of methods/functions named in the phase directives or hint.

    Works for both class methods and top-level functions, and is used whenever
    live source had to be truncated (or on stalled repairs) so the model sees
    the relevant definitions even when the full file was too large.
    """
    names = set(re.findall(r"\b([a-z_][a-z0-9_]{2,})\b",
                           (dirs_txt or "") + " " + (hint or "")))
    out: list[str] = []
    seen: set[str] = set()
    rels: list[str] = []
    for raw in (list((ph or {}).get("files") or [])
                + list((task or {}).get("required_files") or [])):
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if rel and rel.endswith(".py") and rel not in rels:
            rels.append(rel)
    for rel in rels:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None:
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name in names and node.name not in seen):
                seg = ast.get_source_segment(src, node) or ""
                if seg:
                    seen.add(node.name)
                    out.append(f"\n\n===== CURRENT {rel} {node.name} "
                               "(authoritative; use this text for find) =====\n" + seg)
                if len(out) >= max_methods:
                    return "".join(out)
            if not isinstance(node, ast.ClassDef):
                continue
            for fn in node.body:
                if (isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and fn.name in names and fn.name not in seen):
                    seg = ast.get_source_segment(src, fn) or ""
                    if seg:
                        seen.add(fn.name)
                        out.append(f"\n\n===== CURRENT {rel} {node.name}.{fn.name} "
                                   "(authoritative; use this text for find) =====\n" + seg)
                    if len(out) >= max_methods:
                        return "".join(out)
    return "".join(out)


def live_files_for_phase(ws: Path, ph: dict | None, task: dict | None = None,
                         hint: str = "", rejected=None, *,
                         max_chars_each: int = 12000,
                         max_total: int = 28000) -> str:
    paths: list[str] = []
    # Put paths/modules named by the failure hint/rejected edits first so a
    # truncated live context still includes the file that actually failed.
    paths.extend(re.findall(r"(?:[A-Za-z0-9_.-]+[/\\])+[A-Za-z0-9_.-]+\.py", hint or ""))
    for mod in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b",
                          hint or ""):
        cand = ws / (mod.replace(".", "/") + ".py")
        if cand.exists():
            paths.append(cand.relative_to(ws).as_posix())
        else:
            cand2 = ws / mod.replace(".", "/") / "__init__.py"
            if cand2.exists():
                paths.append(cand2.relative_to(ws).as_posix())
    for r in rejected or []:
        if isinstance(r, dict) and r.get("path"):
            paths.append(r.get("path"))
    for p in (ph or {}).get("files") or []:
        paths.append(p)
    for p in (task or {}).get("required_files") or []:
        paths.append(p)
    deduped: list[str] = []
    for p in paths:
        rel = str(p or "").replace("\\", "/").lstrip("/")
        if rel and rel not in deduped:
            deduped.append(rel)
    return live_files(ws, deduped, max_chars_each=max_chars_each,
                      max_total=max_total)


def baseline_diff_for_task(ws: Path, task: dict | None, *,
                           max_chars: int = 4000) -> str:
    """Unified diff of required files from the pristine repo to the workspace.

    Shown to repair prompts so an accidental regression introduced by an
    earlier edit is visible against the baseline implementation.
    """
    repo = str((task or {}).get("_repo_root") or "").strip()
    if not repo:
        return ""
    root = Path(repo)
    out: list[str] = []
    total = 0
    rels: list[str] = []
    for raw in (task or {}).get("required_files") or []:
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if rel and rel not in rels:
            rels.append(rel)
    try:
        for pth in sorted(ws.rglob("*.py")):
            rel_p = pth.relative_to(ws).as_posix()
            if rel_p.startswith("tests/") or any(
                    part in (".venv", "__pycache__", ".git", ".pytest_cache",
                             ".hypothesis", ".harness")
                    for part in rel_p.split("/")):
                continue
            if rel_p not in rels and (root / rel_p).exists():
                rels.append(rel_p)
    except OSError:
        pass
    for rel in rels:
        a = root / rel
        b = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if b is None or not a.exists():
            continue
        try:
            aa = a.read_text(encoding="utf-8", errors="replace").splitlines()
            bb = b.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        if aa == bb:
            continue
        diff = list(difflib.unified_diff(
            aa, bb, fromfile=f"baseline/{rel}", tofile=f"current/{rel}",
            lineterm="", n=2))
        text = "\n".join(diff)
        if not text:
            continue
        block = (f"\n\n===== BASELINE DIFF {rel} (baseline -> current; "
                 f"restore any unintended regression) =====\n{text}")
        remain = max_chars - total
        if remain < 500:
            break
        if len(block) > remain:
            block = block[:remain] + "\n# ... diff truncated ..."
        out.append(block)
        total += len(block)
        if total >= max_chars:
            break
    return "".join(out)


def oracle_failed_relation_files(ws: Path, oracle: dict | None,
                                  verdict: dict | None, *,
                                  max_chars_each: int = 3500,
                                  max_total: int = 11000) -> str:
    """Live source of repo modules referenced by failed oracle relations."""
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
    except OSError:
        return ""
    mods = []
    for m in re.finditer(r"""import_module\(\s*["']([A-Za-z_][A-Za-z0-9_.]*)["']""",
                         src):
        name = m.group(1)
        if name not in mods:
            mods.append(name)
    files: list[str] = []
    for mod in mods:
        for cand in (ws / (mod.replace(".", "/") + ".py"),
                     ws / mod.replace(".", "/") / "__init__.py"):
            if cand.exists():
                rel = cand.relative_to(ws).as_posix()
                if rel not in files:
                    files.append(rel)
                break
    if not files:
        return ""
    return live_files(ws, files[:6], max_chars_each=max_chars_each,
                      max_total=max_total)


def phase_import_sections(ws: Path, ph: dict | None, task: dict | None = None,
                          *, max_lines: int = 36, max_chars_each: int = 1600,
                          max_total: int = 14000) -> str:
    """Compact import-header excerpts for every phase file (NameError repairs)."""
    paths: list[str] = []
    for raw in list((ph or {}).get("files") or []) + list((task or {}).get("required_files") or []):
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if rel and rel not in paths:
            paths.append(rel)
    out: list[str] = []
    total = 0
    for rel in paths:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None or p.suffix != ".py":
            continue
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        excerpt_lines = lines[:max_lines]
        class_lines = [ln for ln in lines
                       if ln.startswith(("class ", "@")) or ln.startswith("def ")][:16]
        if class_lines:
            excerpt_lines = excerpt_lines + ["# ... key definitions ..."] + class_lines
        excerpt = "\n".join(excerpt_lines)[:max_chars_each]
        block = f"\n\n===== IMPORTS/HEADERS {rel} =====\n{excerpt}"
        if out and total + len(block) > max_total:
            break
        out.append(block)
        total += len(block)
    return "".join(out)


def local_dependency_files(ws: Path, ph: dict | None, task: dict | None = None,
                           *, max_files: int = 4, max_chars_each: int = 3500) -> str:
    """Current source of local modules imported by the phase's target files.

    Repair prompts often fail on a contract defined in an imported sibling
    module (for example a shared data model); include those small local
    dependencies so the model can see the actual class/field definition.
    """
    base_paths = []
    for raw in list((ph or {}).get("files") or []) + list((task or {}).get("required_files") or []):
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if rel and rel not in base_paths:
            base_paths.append(rel)
    deps: list[str] = []
    for rel in base_paths:
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is None or p.suffix != ".py":
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        pkg_parts = list(Path(rel).parent.parts)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level:
                    base = pkg_parts[: max(0, len(pkg_parts) - (node.level - 1))]
                    parts = base + ([x for x in mod.split(".") if x] if mod else [])
                else:
                    parts = [x for x in mod.split(".") if x]
                if not parts:
                    continue
                cands = [Path(*parts).with_suffix(".py"),
                         Path(*parts) / "__init__.py"]
                for cand in cands:
                    crel = cand.as_posix()
                    if crel in base_paths or crel in deps:
                        continue
                    cp = _wg.resolve_workspace_path(ws, crel, allow_tests=False, must_exist=True)
                    if cp is not None:
                        deps.append(crel)
                        break
            if len(deps) >= max_files:
                break
        if len(deps) >= max_files:
            break
    if not deps:
        return ""
    return live_files(ws, deps[:max_files], max_chars_each=max_chars_each,
                      max_total=max_chars_each * max_files)


def api_index(ws: Path, files: list[str], max_defs: int = 60) -> str:
    """Signatures of the packed files, with duplicate definitions flagged.

    A repair that appends instead of replacing leaves several defs of the same
    name; Python runs only the last, which is invisible in the raw text. The
    index makes that explicit.
    """
    out = []
    for rel in files:
        p = _wg.resolve_workspace_path(ws, str(rel or ""), allow_tests=True,
                                       must_exist=True)
        if p is None or p.suffix != ".py":
            continue
        rel = _wg.relative_to_workspace(p, ws) or str(rel)
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        lines = [f"  {rel}:"]
        n = 0

        def sig_of(fn):
            try:
                return ast.unparse(fn.args)
            except Exception:
                return "..."

        def doc_of(node):
            d = (ast.get_docstring(node) or "").strip().splitlines()
            return ("  # " + d[0][:70]) if d else ""

        top = [x for x in tree.body if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))]
        top_names = [x.name for x in top if not x.decorator_list]
        for node in tree.body:
            if n >= max_defs:
                break
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                dup = top_names.count(node.name)
                nodoc = "  # NO DOCSTRING" if (not doc_of(node) and not node.name.startswith("_")) else ""
                lines.append(f"    def {node.name}({sig_of(node)}){doc_of(node)}" + nodoc
                             + (f"  # DUPLICATE x{dup}: only the last one runs" if dup > 1 else ""))
                n += 1
            elif isinstance(node, ast.ClassDef):
                lines.append(f"    class {node.name}{doc_of(node)}")
                n += 1
                meths = [x for x in node.body if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))]
                names = [x.name for x in meths if not x.decorator_list]
                for sub in meths:
                    if n >= max_defs:
                        break
                    dup = names.count(sub.name)
                    lines.append(f"      def {sub.name}({sig_of(sub)}){doc_of(sub)}"
                                 + (f"  # DUPLICATE x{dup}: only the last one runs" if dup > 1 else ""))
                    n += 1
        if len(lines) > 1:
            out.append("\n".join(lines))
    if not out:
        return ""
    return "API INDEX (signatures from the current files):\n" + "\n".join(out) + "\n\n"


def grep_repo(ws: Path, pattern: str, max_hits: int = 24) -> str:
    """Search the repo for a name or regex; the executor's second lookup tool."""
    try:
        rx = re.compile(str(pattern), re.I)
    except re.error:
        rx = re.compile(re.escape(str(pattern)), re.I)
    hits = []
    for p in sorted(ws.glob("**/*.py")):
        parts = p.relative_to(ws).parts
        if any(part in (".venv", "__pycache__", ".git", ".harness",
                        ".pytest_cache") for part in parts):
            continue
        if "test_ls_hidden_" in p.name:
            continue
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        rel = p.relative_to(ws).as_posix()
        for i, line in enumerate(lines, 1):
            if rx.search(line):
                hits.append(f"{rel}:{i}: {line.strip()[:120]}")
                if len(hits) >= max_hits:
                    break
        if len(hits) >= max_hits:
            break
    return "\n".join(hits)


def read_files(ws: Path, paths: list[str], cap: int = 3, max_chars: int = 5000) -> str:
    """Whole-file contents for files the executor explicitly asked to read."""
    out, seen = [], set()
    for rel in paths:
        rel_raw = str(rel or "").replace("\\", "/")
        if rel_raw.startswith("tests/"):
            continue
        p = _wg.resolve_workspace_path(ws, rel_raw, allow_tests=False,
                                       must_exist=True)
        if p is None or p.suffix != ".py":
            continue
        rel = _wg.relative_to_workspace(p, ws) or rel_raw
        if rel in seen:
            continue
        seen.add(rel)
        try:
            body = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(body) > max_chars:
            body = body[:max_chars] + "\n# ... truncated ..."
        out.append(f"\n\n===== FILE {rel} =====\n{body}")
        if len(out) >= cap:
            break
    return "".join(out)


def _normalize_find_symbols(value) -> list[str]:
    """Accept find_symbol as a string, list of strings/dicts or single dict."""
    if value is None:
        return []
    if isinstance(value, str):
        vals = [value]
    elif isinstance(value, dict):
        vals = [value.get("name") or value.get("symbol") or ""]
    elif isinstance(value, (list, tuple)):
        vals = []
        for item in value:
            if isinstance(item, dict):
                vals.append(item.get("name") or item.get("symbol") or "")
            else:
                vals.append(str(item))
    else:
        vals = [str(value)]
    out: list[str] = []
    for v in vals:
        s = str(v or "").strip()
        if s and s not in out:
            out.append(s)
    return out[:3]


def _normalize_read_ranges(value) -> list[tuple[str, int, int]]:
    """Accept read_range as [path, start, end] or a list of lists/dicts."""
    if value is None:
        return []
    items: list = []
    if isinstance(value, dict):
        items = [value]
    elif isinstance(value, (list, tuple)):
        if (len(value) >= 3 and isinstance(value[0], str)
                and not isinstance(value[1], (list, tuple, dict))):
            items = [value]
        else:
            items = list(value)
    else:
        return []
    out: list[tuple[str, int, int]] = []
    for item in items:
        path = start = end = None
        if isinstance(item, dict):
            path = item.get("path")
            start = item.get("start", item.get("start_line", item.get("from")))
            end = item.get("end", item.get("end_line", item.get("to")))
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            path, start, end = item[0], item[1], item[2]
        if not path:
            continue
        try:
            s, e = int(start), int(end)
        except (TypeError, ValueError):
            continue
        p = str(path).replace("\\", "/").lstrip("/")
        if not p.endswith(".py") or ".." in p.split("/"):
            continue
        tup = (p, s, e)
        if tup not in out:
            out.append(tup)
    return out[:3]


def _format_symbol_lookup(ws: Path, index: dict, queries: list[str],
                          max_matches: int = 3, max_chars_each: int = 1200,
                          max_total: int = 9000) -> str:
    """Live source blocks for symbol matches (authoritative current text)."""
    parts: list[str] = []
    total = 0
    for q in queries:
        try:
            hits = _repo_index.find_symbol(index, q, include_tests=True,
                                           limit=max_matches)
        except Exception as exc:
            parts.append(f"\n\nSYMBOL {q}: lookup failed ({str(exc)[:120]})")
            continue
        if not hits:
            parts.append(f"\n\nSYMBOL {q}: no matches (try grep or read)")
            continue
        for sym in hits:
            sym_path = str(sym.get("path") or "")
            if _wg.resolve_workspace_path(ws, sym_path, allow_tests=False,
                                          must_exist=True) is None:
                continue
            s = int(sym.get("start_line") or 1)
            e = int(sym.get("end_line") or s)
            header = (f"\n\nSYMBOL {sym.get('path')}:{s}-{e} {sym.get('kind')} "
                      f"{sym.get('qualname')}")
            if sym.get("contract"):
                header += f"  # {sym.get('contract')}"
            if sym.get("duplicate"):
                header += f"  !! DUPLICATE x{sym.get('duplicate_count')}"
            block = header + _repo_index.format_range(
                ws, str(sym.get("path")), s, e, max_lines=80,
                max_chars=max_chars_each)
            if parts and total + len(block) > max_total:
                parts.append("\n\n# ... find_symbol output truncated; "
                             "narrow the query or use read_range ...")
                return "".join(parts)
            parts.append(block)
            total += len(block)
    return "".join(parts)


def _format_read_ranges(ws: Path, ranges: list[tuple[str, int, int]],
                        max_total: int = 9000) -> str:
    """Formatted live line-range blocks with path/line headers."""
    parts: list[str] = []
    total = 0
    for path, start, end in ranges:
        p = _wg.resolve_workspace_path(ws, str(path or ""), allow_tests=False,
                                       must_exist=True)
        if p is None:
            continue
        rel = _wg.relative_to_workspace(p, ws) or str(path)
        block = _repo_index.format_range(ws, rel, start, end,
                                         max_lines=120, max_chars=4000)
        if parts and total + len(block) > max_total:
            parts.append("\n\n# ... read_range output truncated; "
                         "request a narrower range ...")
            break
        parts.append(block)
        total += len(block)
    return "".join(parts)


def _tool_paths(value) -> list[str]:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return []
    out: list[str] = []
    for item in items:
        if item is None or isinstance(item, (dict, list, tuple)):
            continue
        s = str(item)
        if s.endswith(".py") and s not in out:
            out.append(s)
        if len(out) >= 3:
            break
    return out


def _grep_pattern(value) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (list, tuple)):
        s = " ".join(str(x) for x in value if x is not None).strip()
        return s or None
    return None


def _tool_request_from_text(text: str) -> dict:
    """Parse a read/grep/docs/find_symbol/read_range tool request JSON reply."""
    obj = _json_dict(text)
    if not isinstance(obj, dict):
        return {}
    want_read = _tool_paths(obj.get("read"))
    want_docs = _tool_paths(obj.get("docs"))
    want_grep = _grep_pattern(obj.get("grep"))
    want_symbols = _normalize_find_symbols(obj.get("find_symbol"))
    want_ranges = _normalize_read_ranges(obj.get("read_range"))
    if (not want_read and not want_docs and not want_grep
            and not want_symbols and not want_ranges):
        return {}
    req = {"read": want_read, "docs": want_docs, "grep": want_grep}
    if want_symbols:
        req["find_symbol"] = want_symbols
    if want_ranges:
        req["read_range"] = [[p, s, e] for p, s, e in want_ranges]
    return req


def _tool_request_lines(req: dict) -> list[str]:
    lines = []
    if req.get("find_symbol"):
        lines.append("find_symbol: " + ", ".join(req["find_symbol"]))
    if req.get("read_range"):
        lines.append("read_range: "
                     + ", ".join(f"{p}:{s}-{e}"
                                 for p, s, e in req["read_range"]))
    if req.get("read"):
        lines.append("read: " + ", ".join(req["read"]))
    if req.get("docs"):
        lines.append("docs: " + ", ".join(req["docs"]))
    if req.get("grep"):
        lines.append("grep: " + str(req["grep"]))
    return lines


def _format_tool_blocks(ws: Path, req: dict, live_index_holder: dict) -> str:
    blocks = []
    if req.get("find_symbol"):
        if live_index_holder.get("index") is None:
            try:
                live_index_holder["index"] = _repo_index.generate_index(ws)
            except Exception:
                live_index_holder["index"] = {
                    "symbol_index": {"schema_version": 1, "modules": [], "tests": []}}
        blocks.append(_format_symbol_lookup(ws, live_index_holder["index"],
                                            req["find_symbol"]))
    if req.get("read_range"):
        blocks.append(_format_read_ranges(
            ws, [(p, s, e) for p, s, e in req["read_range"]]))
    if req.get("read"):
        blocks.append(read_files(ws, req["read"]))
    if req.get("docs"):
        blocks.append(api_index(ws, req["docs"]))
    if req.get("grep"):
        pat = req["grep"]
        g = grep_repo(ws, pat)
        blocks.append((f"GREP {pat}:\n" + g) if g else f"GREP {pat}: no matches")
    return "\n".join(b for b in blocks if b)


def hint_files(ws: Path, text: str, cap: int = 2, max_chars: int = 4000) -> str:
    """Find the source files a failure hint implicitly names.

    A traceback names files explicitly, but an assertion often names only an
    entity: ``assert 'name' in frozenset()`` means ``name.py``, and
    ``assert CONSTANT_NAME`` means the file that defines it. Both get paged in
    so the model has a valid anchor for ``find``.
    """
    out, seen = [], set()

    def add(p: Path) -> None:
        rel = p.relative_to(ws).as_posix()
        if rel in seen or len(out) >= cap:
            return
        try:
            body = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        seen.add(rel)
        if len(body) > max_chars:
            body = body[:max_chars] + "\n# ... truncated ..."
        out.append(f"\n\n===== CURRENT {rel} (authoritative; use this text for find) =====\n{body}")

    for name in re.findall(r"['\"]([a-z][a-z0-9_]{2,})['\"]", text or ""):
        for p in ws.glob(f"**/{name}.py"):
            if not any(part in (".venv", "__pycache__", ".git")
                       for part in p.relative_to(ws).parts):
                add(p)
                break

    for sym in re.findall(r"\b([A-Z][A-Z0-9_]{3,})\b", text or ""):
        for p in sorted(ws.glob("**/*.py")):
            if any(part in (".venv", "__pycache__", ".git")
                   for part in p.relative_to(ws).parts):
                continue
            try:
                src = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if re.search(rf"^(def |class |{sym}\s*[:=])", src, re.M) and sym in src:
                add(p)
                break
    return "".join(out)


def oracle_missing_module_context(ws: Path, oracle_verdict: dict | None,
                                  *, cap: int = 14,
                                  max_chars: int = 8000) -> str:
    """Full current source for modules named by failed oracle relations."""
    if not isinstance(oracle_verdict, dict) or oracle_verdict.get("ok", True):
        return ""
    evidence_parts: list[str] = []
    for key in ("invariant_failures", "delta_failures"):
        for f in oracle_verdict.get(key) or []:
            if isinstance(f, dict):
                ev = str(f.get("evidence") or "")
                if ev:
                    evidence_parts.append(ev)
    ev_txt = "\n".join(evidence_parts)
    if not re.search(r"missing|unregistered|not registered", ev_txt):
        return ""
    skip_dirs = {".venv", "__pycache__", ".git", ".pytest_cache", "tests"}
    out: list[str] = []
    seen: set[str] = set()
    for name in re.findall(r"['\"]([a-z][a-z0-9_]{2,})['\"]", ev_txt):
        if len(out) >= cap:
            break
        if name in seen:
            continue
        seen.add(name)
        matches: list[Path] = []
        try:
            for cand in sorted(ws.glob(f"**/{name}.py")):
                parts = cand.relative_to(ws).parts
                if any(part in skip_dirs for part in parts):
                    continue
                matches.append(cand)
        except OSError:
            pass
        if not matches:
            continue
        p = matches[0]
        rel = p.relative_to(ws).as_posix()
        try:
            body = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(body) > max_chars:
            body = body[:max_chars] + "\n# ... truncated ..."
        out.append(
            f"\n\n===== CURRENT {rel} (authoritative; use this text for find) "
            f"=====\n{body}")
    return "".join(out)


def inline_unknowns_context(ws: Path, unknowns, max_files: int = 2,
                            max_chars: int = 4000) -> str:
    """Inline source files/symbols named by survey unknowns before edit turns."""
    texts = [str(u or "").strip() for u in (unknowns or []) if str(u or "").strip()]
    if not texts:
        return ""
    joined = "\n".join(texts)
    cands: list[Path] = []
    for m in re.finditer(r"([A-Za-z0-9_./\\-]+\.py)", joined):
        rel = m.group(1).replace("\\", "/").lstrip("/")
        p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
        if p is not None and p not in cands:
            cands.append(p)
    idents: list[str] = []
    stop = {"what", "where", "how", "does", "the", "and", "for", "from", "with",
            "that", "this", "into", "when", "exact", "which", "should", "would",
            "could", "about", "between", "after", "before", "while", "there",
            "these", "those", "their", "then", "than", "also", "only", "must",
            "have", "has", "had", "been", "being", "will", "shall", "can", "may",
            "not", "but", "all", "any", "each", "some", "same", "other", "more",
            "most", "less", "least", "used", "uses", "using", "make", "makes",
            "made", "given", "take", "takes", "taken", "return", "returns",
            "returned", "call", "calls", "called", "value", "values", "field",
            "fields", "record", "records", "entry", "entries", "item", "items"}
    for m in re.finditer(r"\b([A-Za-z_]\w{2,})\b", joined):
        nm = m.group(1)
        if nm.lower() in stop or nm in idents:
            continue
        idents.append(nm)
    if idents and len(cands) < max_files:
        for p in sorted(ws.rglob("*.py")):
            if len(cands) >= max_files:
                break
            if any(part in (".venv", "__pycache__", ".git", "tests")
                   for part in p.relative_to(ws).parts):
                continue
            try:
                src = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for nm in idents:
                if (re.search(rf"^(?:async\s+def|def|class)\s+{re.escape(nm)}\b",
                              src, re.M)
                        or re.search(rf"^{re.escape(nm)}\s*[:=]", src, re.M)):
                    if p not in cands:
                        cands.append(p)
                    break
    parts: list[str] = []
    for p in cands[:max_files]:
        rel = _wg.relative_to_workspace(p, ws) or p.name
        try:
            body = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(body) > max_chars:
            body = body[:max_chars] + "\n# ... truncated ..."
        parts.append(f"\n\n===== RELEVANT SOURCE FROM SURVEY UNKNOWNS {rel} "
                     f"(authoritative) =====\n{body}")
    return "".join(parts)


def module_manifest(ws: Path, cap: int = 400) -> str:
    """Names of the repository modules, so a plan can see sibling files that are
    not packed. Names only, grouped by directory, to keep the prefix small."""
    try:
        files = [p for p in sorted(ws.glob("**/*.py"))
                 if not p.relative_to(ws).parts[0] in ("tests", ".venv", "__pycache__")]
    except OSError:
        return ""
    if not files:
        return ""
    groups: dict[str, list[str]] = {}
    for p in files[:cap]:
        groups.setdefault(p.parent.relative_to(ws).as_posix(), []).append(p.name)
    lines = ["MODULES IN THE REPOSITORY (names only):"]
    for d, names in sorted(groups.items()):
        lines.append(f"  {d}/: " + ", ".join(names))
    return "\n".join(lines) + "\n\n"


def declared_target_paths(ws: Path, task: dict | None = None,
                          ph: dict | None = None, max_paths: int = 80) -> list[str]:
    """Declared task/phase/context target paths (existing or to be created)."""
    out: list[str] = []
    for raw in (list((task or {}).get("required_files") or [])
                + list((ph or {}).get("files") or [])
                + list((task or {}).get("extra_context") or [])):
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if not rel or rel in out:
            continue
        if _wg.is_locked_for_edit(rel):
            continue
        if _wg.resolve_workspace_path(ws, rel, allow_tests=True) is None:
            continue
        out.append(rel)
        if len(out) >= max_paths:
            break
    return out


def declared_targets_manifest(ws: Path, task: dict | None = None,
                              ph: dict | None = None) -> str:
    """Compact block of declared edit targets, marking files to create."""
    paths = declared_target_paths(ws, task, ph)
    if not paths:
        return ""
    existing: list[str] = []
    missing: list[str] = []
    for rel in paths:
        try:
            is_file = (Path(ws) / rel).is_file()
        except OSError:
            is_file = False
        (existing if is_file else missing).append(rel)
    lines = ["DECLARED TARGET FILES (valid edit paths; copy them verbatim):"]
    if existing:
        lines.append("  existing: " + ", ".join(existing))
    if missing:
        lines.append("  NEW FILES (authorized; create with whole_file/content "
                     'or {"find":"","replace":"<full file>"}): ' + ", ".join(missing))
    return "\n".join(lines) + "\n\n"


def pack(ws: Path, files: list[str], cap: int = 160000) -> str:
    cap = int(os.environ.get("HARNESS_PACK_CAP", str(cap)))
    out, total = [], 0
    repo_ver = None
    for rel in files:
        p = _wg.resolve_workspace_path(ws, str(rel or ""), allow_tests=True,
                                       must_exist=True)
        if p is None:
            continue
        rel = _wg.relative_to_workspace(p, ws) or str(rel)
        try:
            raw = p.read_bytes()
            s = raw.decode("utf-8", "replace")
            ver = hashlib.sha256(raw).hexdigest()[:16]
        except OSError:
            continue
        if len(s) > 24000:
            s = s[:24000] + "\n# ... truncated ...\n"
        fp_lines = ""
        if prompt_fingerprints_enabled():
            fp_lines = f"# file-sha256: {ver}\n"
        chunk = f"\n\n===== FILE: {rel} =====\n{fp_lines}{s}"
        if total + len(chunk) > cap:
            break
        out.append(chunk)
        total += len(chunk)
    return "".join(out)

# --- late-bound compatibility proxies (honour ta.* monkeypatches) ---
_pack_list_impl = pack_list
pack_list = CallProxy('pack_list', _pack_list_impl)
_current_files_impl = current_files
current_files = CallProxy('current_files', _current_files_impl)
_live_files_impl = live_files
live_files = CallProxy('live_files', _live_files_impl)
_method_excerpts_for_directives_impl = method_excerpts_for_directives
method_excerpts_for_directives = CallProxy('method_excerpts_for_directives', _method_excerpts_for_directives_impl)
_live_files_for_phase_impl = live_files_for_phase
live_files_for_phase = CallProxy('live_files_for_phase', _live_files_for_phase_impl)
_baseline_diff_for_task_impl = baseline_diff_for_task
baseline_diff_for_task = CallProxy('baseline_diff_for_task', _baseline_diff_for_task_impl)
_oracle_failed_relation_files_impl = oracle_failed_relation_files
oracle_failed_relation_files = CallProxy('oracle_failed_relation_files', _oracle_failed_relation_files_impl)
_phase_import_sections_impl = phase_import_sections
phase_import_sections = CallProxy('phase_import_sections', _phase_import_sections_impl)
_local_dependency_files_impl = local_dependency_files
local_dependency_files = CallProxy('local_dependency_files', _local_dependency_files_impl)
_api_index_impl = api_index
api_index = CallProxy('api_index', _api_index_impl)
_grep_repo_impl = grep_repo
grep_repo = CallProxy('grep_repo', _grep_repo_impl)
_read_files_impl = read_files
read_files = CallProxy('read_files', _read_files_impl)
__normalize_find_symbols_impl = _normalize_find_symbols
_normalize_find_symbols = CallProxy('_normalize_find_symbols', __normalize_find_symbols_impl)
__normalize_read_ranges_impl = _normalize_read_ranges
_normalize_read_ranges = CallProxy('_normalize_read_ranges', __normalize_read_ranges_impl)
__format_symbol_lookup_impl = _format_symbol_lookup
_format_symbol_lookup = CallProxy('_format_symbol_lookup', __format_symbol_lookup_impl)
__format_read_ranges_impl = _format_read_ranges
_format_read_ranges = CallProxy('_format_read_ranges', __format_read_ranges_impl)
__tool_paths_impl = _tool_paths
_tool_paths = CallProxy('_tool_paths', __tool_paths_impl)
__grep_pattern_impl = _grep_pattern
_grep_pattern = CallProxy('_grep_pattern', __grep_pattern_impl)
__tool_request_from_text_impl = _tool_request_from_text
_tool_request_from_text = CallProxy('_tool_request_from_text', __tool_request_from_text_impl)
__tool_request_lines_impl = _tool_request_lines
_tool_request_lines = CallProxy('_tool_request_lines', __tool_request_lines_impl)
__format_tool_blocks_impl = _format_tool_blocks
_format_tool_blocks = CallProxy('_format_tool_blocks', __format_tool_blocks_impl)
_hint_files_impl = hint_files
hint_files = CallProxy('hint_files', _hint_files_impl)
_oracle_missing_module_context_impl = oracle_missing_module_context
oracle_missing_module_context = CallProxy('oracle_missing_module_context', _oracle_missing_module_context_impl)
_inline_unknowns_context_impl = inline_unknowns_context
inline_unknowns_context = CallProxy('inline_unknowns_context', _inline_unknowns_context_impl)
_module_manifest_impl = module_manifest
module_manifest = CallProxy('module_manifest', _module_manifest_impl)
_pack_impl = pack
pack = CallProxy('pack', _pack_impl)
