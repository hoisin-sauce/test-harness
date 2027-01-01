"""Editing, diff, checkpoint, revert and branch-merge helpers.

Extracted from longscope_twoagent.py (docs/plans/HARNESS_REFACTOR_PLAN.md Phase 4b).
The legacy module re-exports thin wrappers for backward compatibility.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
from pathlib import Path

import generated_tests as _gtests
import workspace_guard as _wg


def json_obj(text: str):
    raw = text if isinstance(text, str) else ("" if text is None else str(text))
    t = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    frag = t[i:j + 1]
    try:
        return json.loads(frag)
    except Exception:
        return None


def json_obj_lenient(text: str):
    """Parse a JSON object from model output, repairing truncation.

    A plan or patch cut off at the token cap is still mostly usable, so close the
    open arrays/objects at the last complete value instead of dropping the turn.
    """
    obj = json_obj(text)
    if obj is not None:
        return obj
    t = text if isinstance(text, str) else ("" if text is None else str(text))
    i = t.find("{")
    if i < 0:
        return None
    t = t[i:]
    for cut in range(len(t), 0, -1):
        if t[cut - 1] not in "}]":
            continue
        frag = t[:cut]
        try:
            return json.loads(frag + "]" * max(0, frag.count("[") - frag.count("]"))
                                + "}" * max(0, frag.count("{") - frag.count("}")))
        except Exception:
            continue
    return None


_TEMPLATE_PATH_VALUES = {
    "...", "path.py", "path", "relative/path.py", "relative\\path.py",
    "path/to/file.py", ".../...", "<path>", "file.py", "src/module.py",
}


_TEMPLATE_TEXT_MARKERS = (
    "full new function/class definition",
    "new function/class definition with its original indentation",
    "full new file",
    "exact current text",
    "entire new file",
    "classname.method",
    "def ...",
    "relative/path.py",
    "<real ",
    "<full ",
    "<existingclass",
    "placeholder edit",
)


def is_template_echo_edit(e: dict) -> str | None:
    """Detect prompt-template placeholder echoes that must never become edits."""
    if not isinstance(e, dict):
        return "edit is not an object"
    raw_path = str(e.get("path") or "").strip().replace("\\", "/")
    low_path = raw_path.lower()
    if (low_path in _TEMPLATE_PATH_VALUES or low_path.startswith("<")
            or low_path.endswith("...") or "relative/path" in low_path
            or low_path in (".../...", "path/to")):
        return f"placeholder path {e.get('path')!r}"
    fields = []
    for k in ("find", "replace", "new_body", "body", "new_method",
              "content", "file_content", "diff", "patch"):
        v = e.get(k)
        if isinstance(v, str) and v.strip():
            fields.append((k, v))
    for k, v in fields:
        low = v.strip().lower()
        for marker in _TEMPLATE_TEXT_MARKERS:
            if marker in low:
                return f"placeholder text in {k}: {marker!r}"
        # one-line or docstring+ellipsis placeholder bodies like
        # "def method(self, arg=None): ..." / """doc"""\n    ...
        stripped = v.strip()
        if (re.match(r"^(?:def|class)\s+[A-Za-z_<>][\w<>. ]*\([^)]*\)\s*:\s*\.\.\.\s*$",
                     stripped)
                or stripped in ("...", "<...>")
                or re.match(r"^(?:def|class)\s+\w+\([^)]*\)\s*:\s*(?:\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|#[^\n]*\n)?\s*\.\.\.\s*$",
                             stripped)):
            return f"placeholder body in {k}"
    for k in ("symbol", "class", "class_symbol"):
        v = str(e.get(k) or "").strip()
        if v.lower() in ("classname", "classname.method", "class.method",
                         "path.py", "relative/path.py") or v.startswith("<"):
            return f"placeholder {k} {v!r}"
    return None


def salvage_edits(text: str) -> list[dict]:
    """Recover complete edits from a truncated JSON response.

    The model emits whole method bodies inside "find"/"replace", so the JSON is
    often cut off at the token cap. Each edit object is complete before the
    truncation point, so decode the string fields individually. ``create``,
    ``class``, ``new_method``, ``whole_file``/``content`` and ``diff``/``patch``
    fields are preserved; prompt-template echoes are dropped.
    """
    out: list[dict] = []
    for m in re.finditer(r'"path"\s*:\s*("(?:[^"\\]|\\.)*")', text or ""):
        start = m.end()
        nxt = re.search(r'"path"\s*:', text[start:])
        end = start + (nxt.start() if nxt else len(text) - start)
        seg = text[start:end]
        fm = re.search(r'"find"\s*:\s*("(?:[^"\\]|\\.)*")', seg)
        rm = re.search(r'"(?:replace|new_body|body|new_method)"\s*:\s*("(?:[^"\\]|\\.)*")', seg)
        ctm = re.search(r'"(?:content|file_content)"\s*:\s*("(?:[^"\\]|\\.)*")', seg)
        dfm = re.search(r'"(?:diff|patch)"\s*:\s*("(?:[^"\\]|\\.)*")', seg)
        sm = re.search(r'"symbol"\s*:\s*("(?:[^"\\]|\\.)*")', seg)
        cm = re.search(r'"(?:class|class_symbol)"\s*:\s*("(?:[^"\\]|\\.)*")', seg)
        nm = re.search(r'"new_method"\s*:\s*("(?:[^"\\]|\\.)*")', seg)
        ls = re.search(r'"line_start"\s*:\s*(\d+)', seg)
        le = re.search(r'"line_end"\s*:\s*(\d+)', seg)
        lm = re.search(r'"line"\s*:\s*(\d+)', seg)
        create = bool(re.search(r'"create"\s*:\s*true', seg, re.I))
        wf_true = bool(re.search(r'"whole_file"\s*:\s*true', seg, re.I))
        wf_str = re.search(r'"whole_file"\s*:\s*("(?:[^"\\]|\\.)*")', seg)
        try:
            path = json.loads(m.group(1))
        except Exception:
            continue
        edit: dict | None = None
        try:
            if dfm:
                edit = {"path": path, "diff": json.loads(dfm.group(1))}
            elif ctm is not None:
                edit = {"path": path, "whole_file": True,
                        "content": json.loads(ctm.group(1))}
            elif wf_true or wf_str:
                content = (json.loads(wf_str.group(1)) if wf_str else
                           (json.loads(rm.group(1)) if rm else ""))
                edit = {"path": path, "whole_file": True, "content": content}
            elif rm is not None:
                repl = json.loads(rm.group(1))
                sym = json.loads(sm.group(1)) if sm else ""
                cls = json.loads(cm.group(1)) if cm else ""
                newm = json.loads(nm.group(1)) if nm else None
                if newm is not None or cls or (sym and create):
                    edit = {"path": path}
                    if cls:
                        edit["class"] = cls
                    if sym:
                        edit["symbol"] = sym
                    if newm is not None:
                        edit["new_method"] = newm
                    else:
                        edit["replace"] = repl
                    if create:
                        edit["create"] = True
                elif fm is not None:
                    edit = {"path": path, "find": json.loads(fm.group(1)),
                            "replace": repl}
                elif sym:
                    edit = {"path": path, "symbol": sym, "replace": repl}
                    if create:
                        edit["create"] = True
                elif ls and le:
                    edit = {"path": path, "line_start": int(ls.group(1)),
                            "line_end": int(le.group(1)), "replace": repl}
                elif lm:
                    edit = {"path": path, "line": int(lm.group(1)),
                            "replace": repl}
            elif create and sm:
                edit = {"path": path, "symbol": json.loads(sm.group(1)),
                        "create": True}
        except Exception:
            edit = None
        if edit is None:
            continue
        if is_template_echo_edit(edit):
            continue
        out.append(edit)
    return out


_DOC_LOCAL = threading.local()


def _doc_warnings() -> list[str]:
    warns = getattr(_DOC_LOCAL, "warnings", None)
    if warns is None:
        warns = []
        _DOC_LOCAL.warnings = warns
    return warns


def _doc_info(src: str) -> dict:
    """Map "Class.method" -> {args, doc, decorated} for one module source."""
    out = {}
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out

    def visit(nodes, prefix=""):
        for n in nodes:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in list(n.args.args) + list(n.args.kwonlyargs)]
                out[prefix + n.name] = {"args": args, "doc": ast.get_docstring(n) or "",
                                        "decorated": bool(n.decorator_list)}
            elif isinstance(n, ast.ClassDef):
                visit(n.body, prefix + n.name + ".")

    visit(tree.body)
    return out


def doc_audit(before_src: str, after_src: str) -> tuple[list, list]:
    """Check that documentation still describes the code.

    Hard problems (rejected): a docstring documenting a parameter that no longer
    exists. Soft warnings (reported): a signature changed while its docstring did
    not, and a new public definition with no docstring at all.

    Signature changes were previously hard-rejected; live runs (v28, design v2)
    showed that repeatedly rejected the correct constructor edit because the
    model did not update the class docstring in the same patch, stalling every
    phase.  A warning still surfaces in DOCUMENTATION NOTES without blocking.
    """
    before = _doc_info(before_src)
    after = _doc_info(after_src)
    problems, warnings = [], []
    for name, info in after.items():
        old = before.get(name)
        if old is None:
            if not info["doc"].strip() and not name.rsplit(".", 1)[-1].startswith("_"):
                warnings.append(f"{name}: new public definition has no docstring")
            continue
        if info["args"] != old["args"] and info["doc"].strip() == old["doc"].strip():
            warnings.append(f"{name}: signature changed ({', '.join(old['args'])} -> "
                            f"{', '.join(info['args'])}) but its docstring was not updated")
        for pname in re.findall(r":param\s+(\w+):", info["doc"]):
            if pname not in info["args"]:
                problems.append(f"{name}: docstring documents :param {pname}: which is not an argument")
    return problems, warnings


def doc_check_file(ws: Path, rel: str) -> str:
    """Run doctests embedded in a file, if it has any. Empty string means ok.

    The source is compiled and exec'd in a fresh module rather than imported: an
    import by path reuses a cached .pyc when the new file has the same size and
    mtime second, which silently validates the previous version.
    """
    p = _wg.resolve_workspace_path(ws, rel, allow_tests=False, must_exist=True)
    if p is None:
        return ""
    try:
        src = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if ">>>" not in src:
        return ""
    script = (
        "import sys, types, doctest\n"
        "src = open(sys.argv[1], encoding='utf-8', errors='replace').read()\n"
        "mod = types.ModuleType('doctest_target')\n"
        "exec(compile(src, sys.argv[1], 'exec'), mod.__dict__)\n"
        "r = doctest.testmod(mod, verbose=False)\n"
        "sys.exit(0 if r.failed == 0 else 1)\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", script, str(p)], cwd=str(ws),
                              capture_output=True, text=True, timeout=60)
    except Exception as exc:
        return f"doctest could not run: {exc}"
    if proc.returncode != 0:
        tail = [l for l in (proc.stdout or proc.stderr or "").splitlines() if l.strip()][-4:]
        return "doctest failed: " + " | ".join(tail)
    return ""


def _dup_defs(src: str) -> str:
    """First name defined twice in the same scope; decorated defs are exempt
    (property setters and @overload legitimately repeat a name)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""

    def first_dup(nodes) -> str:
        names = [n.name for n in nodes
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.decorator_list]
        for nm in names:
            if names.count(nm) > 1:
                return nm
        cls_names = [n.name for n in nodes if isinstance(n, ast.ClassDef)]
        for nm in cls_names:
            if cls_names.count(nm) > 1:
                return f"class {nm}"
        return ""

    d = first_dup(tree.body)
    if d:
        return d
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            d = first_dup(node.body)
            if d:
                return d
    return ""


def _dup_top_assignments(src: str) -> list[tuple[str, int, int]]:
    """Duplicate unconditional module-level assignments of the same name."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    seen: dict[str, int] = {}
    out: list[tuple[str, int, int]] = []
    for node in tree.body:
        pairs: list[tuple[str, int]] = []
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    pairs.append((target.id, node.lineno))
                elif isinstance(target, (ast.Tuple, ast.List)):
                    for elt in target.elts:
                        if isinstance(elt, ast.Name):
                            pairs.append((elt.id, node.lineno))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            pairs.append((node.target.id, node.lineno))
        for name, line in pairs:
            if name in seen:
                out.append((name, seen[name], line))
            else:
                seen[name] = line
    return out


def _symbol_node(tree: ast.AST, symbol: str):
    parts = [p for p in str(symbol or "").strip().split(".") if p]
    if not parts:
        return None, "empty symbol"
    nodes = list(getattr(tree, "body", []))
    found = None
    for part in parts:
        matches = [n for n in nodes
                   if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                   and n.name == part]
        if not matches and len(parts) == 1:
            # module-level constants/assignments can be replaced by symbol name
            for n in nodes:
                if isinstance(n, ast.Assign):
                    names = [t.id for t in n.targets if isinstance(t, ast.Name)]
                elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                    names = [n.target.id]
                else:
                    names = []
                if part in names:
                    matches.append(n)
        if len(matches) != 1:
            return None, f"symbol {symbol!r} matches {len(matches)} definitions"
        found = matches[0]
        nodes = list(getattr(found, "body", []))
    return found, None


def _indent_replacement(repl: str, col_offset: int) -> str:
    lines = repl.splitlines(keepends=True)
    first = next((ln for ln in lines if ln.strip()), "")
    if col_offset > 0 and first and not first.startswith((" ", "\t")):
        pad = " " * col_offset
        return "".join(pad + ln if ln.strip() else ln for ln in lines)
    return repl


def _create_symbol_edit(s: str, e: dict) -> tuple[str | None, str | None]:
    """Insert a new method into an existing class (or a new top-level symbol)."""
    text = e.get("new_method")
    if text is None:
        text = e.get("replace")
    if text is None:
        text = e.get("new_body")
    if text is None:
        text = e.get("body")
    text = str(text or "")
    if not text.strip():
        return None, "new_method/create content is empty"
    symbol = str(e.get("symbol") or "").strip()
    cls_name = str(e.get("class") or e.get("class_symbol") or "").strip()
    if not cls_name and "." in symbol:
        cls_name = symbol.rsplit(".", 1)[0]
    try:
        tree = ast.parse(s)
    except SyntaxError as exc:
        return None, f"syntax in current file: {exc.msg}"
    lines = s.splitlines(keepends=True)
    if not cls_name:
        # top-level function/class insertion at end of module
        ins = text.splitlines(keepends=True)
        if ins and not ins[-1].endswith("\n"):
            ins[-1] += "\n"
        return s + ("" if not s or s.endswith("\n") else "\n") + "".join(ins), None
    node, err = _symbol_node(tree, cls_name)
    if err or node is None or not isinstance(node, ast.ClassDef):
        return None, f"class {cls_name!r} not found"
    indent = " " * (node.col_offset + 4)
    lines_new = text.splitlines(keepends=True)
    first = next((ln for ln in lines_new if ln.strip()), "")
    if first and not first.startswith((" ", "\t")):
        lines_new = [indent + ln if ln.strip() else ln for ln in lines_new]
    if lines_new and not lines_new[-1].endswith("\n"):
        lines_new[-1] += "\n"
    at = getattr(node, "end_lineno", node.lineno)
    prefix = "\n" if at > 0 and lines[at - 1].strip() else ""
    return "".join(lines[:at]) + prefix + "".join(lines_new) + "".join(lines[at:]), None


def symbol_owner_files(ws: Path, symbol: str, *,
                       exclude: str | None = None) -> list[str]:
    """Workspace files defining the first component of ``Class.member``/name."""
    first = str(symbol or "").strip().strip("'\"").split(".", 1)[0]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", first):
        return []
    ex = str(exclude or "").replace("\\", "/").lstrip("/")
    skip_dirs = {"__pycache__", ".venv", ".harness", ".git", ".pytest_cache",
                 ".hypothesis", "cache", "tests"}
    owners: list[str] = []
    try:
        files = sorted(ws.rglob("*.py"))
    except OSError:
        return []
    for p in files:
        try:
            rel = p.relative_to(ws).as_posix()
        except ValueError:
            continue
        if rel == ex or any(part in skip_dirs for part in rel.split("/")):
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        found = False
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == first:
                    found = True
                    break
            elif isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == first
                       for t in node.targets):
                    found = True
                    break
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id == first:
                    found = True
                    break
        if found:
            owners.append(rel)
    return owners


def _structured_edit(s: str, e: dict) -> tuple[str | None, str | None]:
    """Apply a symbol-, create-, or line-range edit against current source."""
    repl = e.get("replace")
    if repl is None:
        repl = e.get("new_body")
    if repl is None:
        repl = e.get("body")
    repl = str(repl or "")
    symbol = str(e.get("symbol") or "").strip()
    class_hint = e.get("class") or e.get("class_symbol")
    if (e.get("new_method") is not None or e.get("create")
            or (class_hint and not symbol)):
        return _create_symbol_edit(s, e)
    if symbol:
        try:
            tree = ast.parse(s)
        except SyntaxError as exc:
            return None, f"syntax in current file: {exc.msg}"
        node, err = _symbol_node(tree, symbol)
        if err or node is None:
            return None, err or f"symbol {symbol!r} not found"
        start = node.lineno
        if getattr(node, "decorator_list", None):
            start = min([start] + [d.lineno for d in node.decorator_list])
        if isinstance(node, ast.ClassDef):
            orig_members = [sub for sub in node.body
                            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                ast.Assign, ast.AnnAssign))]
            try:
                repl_tree = ast.parse(textwrap.dedent(repl))
                repl_cls = next((n for n in repl_tree.body
                                 if isinstance(n, ast.ClassDef)), None)
            except SyntaxError:
                repl_cls = None
            if orig_members:
                if repl_cls is None:
                    return None, (f"replacement for class {node.name} must keep a "
                                  "class definition; include the full class body")
                if repl_cls.name != node.name:
                    return None, (f"replacement for class {node.name} cannot rename it "
                                  f"to {repl_cls.name}; keep the original class name")
                new_members = [sub for sub in repl_cls.body
                               if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                   ast.Assign, ast.AnnAssign))]
                if not new_members:
                    return None, (f"replacement for class {node.name} would remove all "
                                  "methods/attributes; include the full class body or use a "
                                  "smaller find/replace edit")
        end = getattr(node, "end_lineno", node.lineno)
        repl = _indent_replacement(repl, getattr(node, "col_offset", 0))
        lines = s.splitlines(keepends=True)
        repl_lines = repl.splitlines(keepends=True)
        if repl and not repl.endswith("\n") and end < len(lines):
            repl_lines[-1] += "\n"
        # Preserve existing decorators when the replacement text omits them
        # (e.g. replacing a @dataclass class body with "class X: ...").
        decorators = getattr(node, "decorator_list", None)
        if decorators and isinstance(node, ast.ClassDef):
            deco_start = min(d.lineno for d in decorators)
            deco_lines = lines[deco_start - 1:node.lineno - 1]
            first_repl = next((ln.strip() for ln in repl_lines if ln.strip()), "")
            if deco_lines and first_repl and not first_repl.startswith("@"):
                repl_lines = deco_lines + repl_lines
        return "".join(lines[:start - 1] + repl_lines + lines[end:]), None
    if (e.get("line_start") is not None or e.get("line_end") is not None
            or e.get("line") is not None):
        try:
            if e.get("line") is not None:
                start = end = int(e.get("line"))
            else:
                start = int(e.get("line_start"))
                end = int(e.get("line_end"))
        except (TypeError, ValueError):
            return None, "invalid line_start/line_end"
        lines = s.splitlines(keepends=True)
        if start < 1 or end < start or end > len(lines):
            return None, f"line range {start}-{end} out of bounds (1-{len(lines)})"
        repl_lines = repl.splitlines(keepends=True)
        if repl and not repl.endswith("\n") and end < len(lines):
            repl_lines[-1] += "\n"
        return "".join(lines[:start - 1] + repl_lines + lines[end:]), None
    return None, None


def _is_ident_char(ch: str) -> bool:
    return bool(ch) and (ch.isalnum() or ch == "_")


def _find_boundary_ok(s: str, start: int, end: int, find: str) -> bool:
    """Reject matches that cut through a longer identifier (key vs key_id)."""
    if not find:
        return False
    if (_is_ident_char(find[0]) and start > 0
            and _is_ident_char(s[start - 1])):
        return False
    if (_is_ident_char(find[-1]) and end < len(s)
            and _is_ident_char(s[end])):
        return False
    return True


def _boundary_find_matches(s: str, find: str) -> list[tuple[int, int]]:
    if not find:
        return []
    out = []
    for m in re.finditer(re.escape(find), s):
        if _find_boundary_ok(s, m.start(), m.end(), find):
            out.append((m.start(), m.end()))
    return out


def _fuzzy_replace(s: str, find: str, repl: str) -> tuple[str | None, int]:
    """Whitespace-normalised single-match fallback for stale find anchors."""
    if "\n" in find or "\r" in find:
        # Multi-line fuzzy matching can consume leading indentation/newlines
        # and silently change block nesting; require exact/normalized matches.
        return None, 0
    parts = re.split(r"(\s+)", find)
    if not any(p.strip() for p in parts):
        return None, 0
    pat = "".join(r"\s+" if p.isspace() else re.escape(p) for p in parts if p)
    try:
        matches = [m for m in re.finditer(pat, s)
                   if _find_boundary_ok(s, m.start(), m.end(), find)]
    except re.error:
        return None, 0
    if len(matches) != 1:
        return None, len(matches)
    m = matches[0]
    return s[:m.start()] + repl + s[m.end():], 1


def _canonical_with_spans(s: str) -> tuple[str, list[int], list[int]]:
    """Normalize EOL and trailing spaces while mapping chars to original offsets."""
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    pos = 0
    for line in str(s or "").splitlines(keepends=True):
        has_eol = line.endswith(("\n", "\r"))
        if line.endswith("\r\n"):
            body, nl = line[:-2], "\r\n"
        elif line.endswith(("\n", "\r")):
            body, nl = line[:-1], line[-1]
        else:
            body, nl = line, ""
        core = body.rstrip(" \t")
        for j, ch in enumerate(core):
            out.append(ch)
            starts.append(pos + j)
            ends.append(pos + j + 1)
        if has_eol:
            nl_start = pos + len(body)
            nl_end = pos + len(line)
            out.append("\n")
            starts.append(nl_start)
            ends.append(nl_end)
        pos += len(line)
    return "".join(out), starts, ends


def _normalized_replace(s: str, find: str, repl: str) -> tuple[str | None, int]:
    """Single-match fallback tolerant of CRLF/LF and trailing-space differences.

    Replacement text is written with the file's dominant line ending style so
    matching does not rewrite line endings across the rest of the file.
    """
    canon_s, starts, ends = _canonical_with_spans(s)
    canon_f, _, _ = _canonical_with_spans(find)
    if not canon_f.strip():
        return None, 0
    matches = [m for m in re.finditer(re.escape(canon_f), canon_s)
               if _find_boundary_ok(canon_s, m.start(), m.end(), canon_f)]
    if len(matches) != 1:
        return None, len(matches)
    idx = matches[0].start()
    orig_start = starts[idx]
    orig_end = ends[idx + len(canon_f) - 1]
    crlf = s.count("\r\n")
    lf = s.count("\n") - crlf
    eol = "\r\n" if crlf > lf else "\n"
    repl_norm = str(repl or "").replace("\r\n", "\n").replace("\r", "\n")
    if eol == "\r\n":
        repl_norm = repl_norm.replace("\n", "\r\n")
    return s[:orig_start] + repl_norm + s[orig_end:], 1


def _eol_style(s: str) -> str:
    crlf = str(s or "").count("\r\n")
    lf = str(s or "").count("\n") - crlf
    return "CRLF" if crlf > lf else "LF"


def closest_line_feedback(s: str, find: str) -> str:
    """Compact, line-numbered hint for a failed find anchor."""
    first = next((ln.strip() for ln in str(find or "").splitlines() if ln.strip()), "")
    if not first:
        return ""
    lines = str(s or "").splitlines()
    stripped = [ln.strip() for ln in lines]
    best = difflib.get_close_matches(first, stripped, n=1, cutoff=0.5)
    if best:
        idx = stripped.index(best[0])
        return (f"closest current line {idx + 1}: {lines[idx][:140]!r} "
                f"(file eol={_eol_style(s)})")
    return f"file eol={_eol_style(s)}"


def file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return ""


def file_version_short(path: Path) -> str:
    return file_sha256(path)[:16]


def prompt_fingerprints_enabled() -> bool:
    return os.environ.get("HARNESS_PROMPT_FINGERPRINTS", "1").strip().lower() not in (
        "0", "off", "false", "no")


def path_grammar_mode() -> str:
    """Return off, auto (after a bad-path rejection) or always."""
    raw = os.environ.get("HARNESS_PATH_GRAMMAR", "always").strip().lower()
    if raw in ("0", "off", "false", "no", "none"):
        return "off"
    if raw in ("1", "true", "yes", "on", "always"):
        return "always"
    return "auto"


def _gbnf_literal(text: str) -> str:
    """Return a GBNF literal that matches a quoted JSON string value."""
    s = str(text or "")
    s = (s.replace("\\", "\\\\").replace('"', '\\"')
          .replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t"))
    # GBNF's outer quotes delimit the literal; \" is a matched quote character.
    return f'"\\"{s}\\""'


def valid_edit_paths(ws: Path, task: dict | None = None, ph: dict | None = None,
                     max_paths: int = 400) -> list[str]:
    """Paths the model is allowed to name in an edit/revert directive.

    Declared phase/task targets are emitted first so large repos or many
    pre-existing files can never push an authoritative target out of the cap.
    """
    paths: list[str] = []
    tracked_generated: set[str] = set()
    try:
        tracked_generated = {
            _wg.normalize_rel_path(k)
            for k in (_gtests.load(ws).get("tests") or {}).keys()}
    except (OSError, ValueError, TypeError):
        tracked_generated = set()

    def add(raw) -> None:
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if not rel or rel in paths:
            return
        if _wg.is_locked_for_edit(rel, tracked_generated):
            return
        if not re.fullmatch(r"[A-Za-z0-9_./-]+", rel):
            return
        paths.append(rel)

    for raw in (list((ph or {}).get("files") or [])
                + list((task or {}).get("required_files") or [])
                + list((task or {}).get("extra_context") or [])):
        add(raw)
    if len(paths) >= max_paths:
        return paths
    skip = {"__pycache__", ".pytest_cache", ".harness", ".git", ".venv",
            ".hypothesis", "cache"}
    try:
        for p in sorted(ws.rglob("*")):
            if not p.is_file():
                continue
            rp = p.relative_to(ws)
            if any(part in skip for part in rp.parts):
                continue
            add(rp.as_posix())
            if len(paths) >= max_paths:
                break
    except OSError:
        pass
    return paths


def build_path_grammar(ws: Path, task: dict | None = None, ph: dict | None = None,
                       *, raw_tail: bool = False) -> str | None:
    """GBNF grammar restricting edit/revert paths to valid repository paths.

    ``raw_tail`` builds the continuation grammar for raw /completion prompts
    that already end with the opening ``{`` prefill.
    """
    paths = valid_edit_paths(ws, task, ph)
    if not paths:
        return None
    path_rule = " | ".join(_gbnf_literal(p) for p in paths)
    root = ('root ::= ws (edit-body | revert-body | tool-body) ws'
            if raw_tail else
            'root ::= ws "{" ws (edit-body | revert-body | tool-body) ws')
    grammar = r'''__ROOT__
edit-body ::= "\"edits\"" ws ":" ws "[" ws (edit (ws "," ws edit)*)? ws "]" ws ("," ws "\"notes\"" ws ":" ws json-string ws)? ws "}"
edit ::= "{" ws "\"path\"" ws ":" ws path ws ("," ws edit-field)* ws "}"
edit-field ::= "\"symbol\"" ws ":" ws json-string | "\"replace\"" ws ":" ws json-string | "\"find\"" ws ":" ws json-string | "\"content\"" ws ":" ws json-string | "\"whole_file\"" ws ":" ws json-bool | "\"line_start\"" ws ":" ws integer | "\"line_end\"" ws ":" ws integer | "\"line\"" ws ":" ws integer | "\"class\"" ws ":" ws json-string | "\"new_method\"" ws ":" ws json-string | "\"create\"" ws ":" ws json-bool | "\"diff\"" ws ":" ws json-string | "\"patch\"" ws ":" ws json-string | "\"new_body\"" ws ":" ws json-string | "\"body\"" ws ":" ws json-string | "\"file_content\"" ws ":" ws json-string | "\"notes\"" ws ":" ws json-string
revert-body ::= "\"revert\"" ws ":" ws revert-value ("," ws revert-extra)* ws "}" | "\"undo_last\"" ws ":" ws "true" ("," ws revert-extra)* ws "}"
revert-value ::= "\"last_good\"" | "\"last_green\"" | "\"phase_start\"" | "\"last_edit\"" | "\"undo_last\"" | "true" | "{" ws "\"to\"" ws ":" ws revert-to ("," ws revert-extra)* ws "}"
revert-to ::= "\"last_good\"" | "\"last_green\"" | "\"phase_start\"" | "\"last_edit\"" | "\"undo_last\""
revert-extra ::= "\"path\"" ws ":" ws path | "\"files\"" ws ":" ws "[" ws (path (ws "," ws path)*)? ws "]" | "\"notes\"" ws ":" ws json-string
tool-body ::= tool-field (ws "," ws tool-field)* ws "}"
tool-field ::= "\"read\"" ws ":" ws string-array | "\"grep\"" ws ":" ws json-string | "\"docs\"" ws ":" ws string-array | "\"find_symbol\"" ws ":" ws (json-string | string-array) | "\"read_range\"" ws ":" ws read-range-value
string-array ::= "[" ws (json-string (ws "," ws json-string)*)? ws "]"
read-range-value ::= "[" ws (read-range-item (ws "," ws read-range-item)*)? ws "]" | range-item
read-range-item ::= json-string | range-item
range-item ::= "{" ws "\"path\"" ws ":" ws path ws "," ws "\"start\"" ws ":" ws integer ws "," ws "\"end\"" ws ":" ws integer ws "}" | "[" ws path ws "," ws integer ws "," ws integer ws "]"
path ::= __PATH_RULE__
json-string ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}))* "\""
json-bool ::= "true" | "false"
integer ::= "-"? ([0-9] | [1-9] [0-9]{0,15})
ws ::= | " " | "\n" [ \t]{0,20}
'''
    return grammar.replace("__ROOT__", root).replace("__PATH_RULE__", path_rule)


def build_path_grammar_bundle(ws: Path, task: dict | None = None,
                              ph: dict | None = None) -> dict | None:
    full = build_path_grammar(ws, task, ph, raw_tail=False)
    if not full:
        return None
    tail = build_path_grammar(ws, task, ph, raw_tail=True)
    return {"full": full, "tail": tail or full}


def repo_version(ws: Path) -> str:
    """Short deterministic fingerprint of the editable workspace tree."""
    h = hashlib.sha256()
    for rel, digest in sorted(workspace_file_versions(ws).items()):
        h.update(rel.encode("utf-8", "replace"))
        h.update(b"\0")
        h.update(digest.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def workspace_file_versions(ws: Path, paths=None) -> dict[str, str]:
    """Full sha256 map of editable workspace files for stale-edit detection."""
    out: dict[str, str] = {}
    skip = {"__pycache__", ".pytest_cache", ".harness", "cache", ".git", ".venv",
            ".hypothesis"}

    def add(rel: str) -> None:
        rel = str(rel or "").replace("\\", "/").lstrip("/")
        if not rel or rel in out:
            return
        p = ws / rel
        if p.is_file():
            out[rel] = file_sha256(p)

    if paths is not None:
        for rel in paths:
            add(rel)
        return out
    for root, dirs, files in os.walk(ws):
        dirs[:] = [d for d in dirs if d not in skip]
        rel_root = Path(root).relative_to(ws)
        for fn in files:
            if fn.endswith((".pyc", ".pyo", ".log")) or fn.startswith(".gate"):
                continue
            if rel_root == Path(".") and fn.startswith(".gate"):
                continue
            add(_strip_dot_slash((rel_root / fn).as_posix()))
    return out


def numbered_file_block(ws: Path, rel: str, max_chars: int = 8000) -> str:
    """Full source with 1-based line numbers for small-file whole-file repair."""
    p = _wg.resolve_workspace_path(ws, rel, allow_tests=True, must_exist=True)
    if p is None:
        return ""
    try:
        raw = p.read_bytes()
        src = raw.decode("utf-8", "replace")
    except OSError:
        return ""
    if len(src) > max_chars:
        return ""
    lines = src.splitlines()
    body = "\n".join(f"{i:4d}: {ln}" for i, ln in enumerate(lines, 1))
    return (f"===== CURRENT {rel} (1-based line numbers; sha256 {hashlib.sha256(raw).hexdigest()[:16]}) =====\n"
            f"{body}")


def parse_unified_diff(diff_text: str) -> list[dict]:
    """Parse unified-diff text into sections/hunks (pure stdlib).

    Each section: {"old_path", "new_path", "hunks": [...]}.
    Each hunk: {"old_start", "old_count", "new_start", "new_count",
                "lines": [(tag, text, no_newline), ...]}.
    """
    text = str(diff_text or "").replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = text.split("\n")
    sections: list[dict] = []
    cur: dict | None = None
    hunk: dict | None = None
    in_hunk = False

    def _path_of(s: str) -> str | None:
        p = s.strip().split("\t", 1)[0].strip()
        if not p or p == "/dev/null":
            return None
        if " " in p and not p.startswith(("a/", "b/")):
            # tolerate timestamps separated by spaces
            first = p.split(" ", 1)[0]
            if first:
                p = first
        if p.startswith(("a/", "b/")):
            p = p[2:]
        if p.startswith("./"):
            p = p[2:]
        return p.replace("\\", "/")

    for ln in raw_lines:
        if ln.startswith("--- "):
            in_hunk = False
            hunk = None
            newp = ln[4:].strip()
            # Start a new section only if the current one already has hunks or
            # already saw a +++ header.
            if cur is None or cur.get("hunks") or cur.get("new_path") is not None:
                cur = {"old_path": _path_of(newp), "new_path": None, "hunks": []}
                sections.append(cur)
            else:
                cur["old_path"] = _path_of(newp)
            continue
        if ln.startswith("+++ "):
            in_hunk = False
            hunk = None
            newp = _path_of(ln[4:].strip())
            if cur is None:
                cur = {"old_path": None, "new_path": newp, "hunks": []}
                sections.append(cur)
            else:
                cur["new_path"] = newp
            continue
        m = re.match(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@", ln)
        if m:
            if cur is None:
                cur = {"old_path": None, "new_path": None, "hunks": []}
                sections.append(cur)
            hunk = {"old_start": int(m.group(1)),
                    "old_count": int(m.group(2) if m.group(2) is not None else 1),
                    "new_start": int(m.group(3)),
                    "new_count": int(m.group(4) if m.group(4) is not None else 1),
                    "lines": [], "_old_seen": 0, "_new_seen": 0}
            cur["hunks"].append(hunk)
            in_hunk = True
            continue
        if not in_hunk or hunk is None:
            continue
        if (not ln.startswith("\\")
                and hunk["_old_seen"] >= hunk["old_count"]
                and hunk["_new_seen"] >= hunk["new_count"]):
            in_hunk = False
            continue
        if ln.startswith("\\"):
            if hunk["lines"]:
                tag, txt, _ = hunk["lines"][-1]
                hunk["lines"][-1] = (tag, txt, True)
            continue
        if ln.startswith(" "):
            hunk["lines"].append((" ", ln[1:], False))
            hunk["_old_seen"] += 1
            hunk["_new_seen"] += 1
        elif ln.startswith("+"):
            hunk["lines"].append(("+", ln[1:], False))
            hunk["_new_seen"] += 1
        elif ln.startswith("-"):
            hunk["lines"].append(("-", ln[1:], False))
            hunk["_old_seen"] += 1
        elif ln == "":
            # tolerate a stripped trailing space on a blank context line
            hunk["lines"].append((" ", "", False))
            hunk["_old_seen"] += 1
            hunk["_new_seen"] += 1
        # anything else ends the hunk silently
    for s in sections:
        for h in s.get("hunks", []):
            h.pop("_old_seen", None)
            h.pop("_new_seen", None)
    return [s for s in sections if s.get("hunks")]


def _apply_hunks_to_source(src: str, hunks: list[dict],
                           label: str = "") -> tuple[str | None, str | None]:
    """Apply parsed hunks with validation; return (new_src, error)."""
    src_lines = str(src or "").splitlines(keepends=True)
    src_plain = [ln.rstrip("\r\n") for ln in src_lines]
    placements: list[tuple[int, int, list[str]]] = []
    prev_end = 0
    for hi, h in enumerate(hunks, 1):
        old_items = [(tag, txt, nl) for tag, txt, nl in h["lines"]
                     if tag in (" ", "-")]
        new_items = [(tag, txt, nl) for tag, txt, nl in h["lines"]
                     if tag in (" ", "+")]
        if len(old_items) != h["old_count"] or len(new_items) != h["new_count"]:
            return None, (f"diff hunk {hi} line count mismatch: header says "
                          f"-{h['old_count']}/+{h['new_count']}, body has "
                          f"-{len(old_items)}/+{len(new_items)}")
        old_plain = [txt for _, txt, _ in old_items]
        start = h["old_start"] - 1 if h["old_count"] > 0 else h["old_start"]
        if start < 0:
            start = 0
        pos = None
        if old_plain:
            if (start + len(old_plain) <= len(src_plain)
                    and src_plain[start:start + len(old_plain)] == old_plain):
                pos = start
            else:
                matches = []
                for cand in range(0, len(src_plain) - len(old_plain) + 1):
                    if src_plain[cand:cand + len(old_plain)] == old_plain:
                        matches.append(cand)
                if len(matches) == 1:
                    pos = matches[0]
                elif not matches:
                    actual = (src_plain[start] if start < len(src_plain)
                              else "<end of file>")
                    expected = old_plain[0]
                    return None, (
                        f"diff hunk {hi} mismatch at line {h['old_start']}"
                        f"{' of ' + label if label else ''}: expected "
                        f"{expected!r}, file has {actual!r}")
                else:
                    return None, (f"diff hunk {hi} is ambiguous: context matches "
                                  f"{len(matches)} places")
        else:
            pos = min(max(0, start), len(src_plain))
        if pos < prev_end:
            return None, (f"diff hunk {hi} overlaps or is out of order at line "
                          f"{h['old_start']}")
        # Build replacement slice, preserving source endings for context lines.
        new_chunk: list[str] = []
        old_idx = 0
        for tag, txt, no_nl in h["lines"]:
            if tag == " ":
                orig = src_lines[pos + old_idx] if pos + old_idx < len(src_lines) else txt + "\n"
                new_chunk.append(orig)
                old_idx += 1
            elif tag == "-":
                old_idx += 1
            elif tag == "+":
                ending = "" if no_nl else "\n"
                new_chunk.append(txt + ending)
        placements.append((pos, len(old_plain), new_chunk))
        prev_end = pos + len(old_plain)
    out: list[str] = []
    cursor = 0
    for pos, old_len, chunk in placements:
        out.extend(src_lines[cursor:pos])
        out.extend(chunk)
        cursor = pos + old_len
    out.extend(src_lines[cursor:])
    return "".join(out), None


def apply_unified_diff(src: str, diff_text: str) -> tuple[str | None, str | None]:
    """Apply a single-file unified diff to ``src``; return (new_src, error)."""
    sections = parse_unified_diff(diff_text)
    if not sections:
        return None, "unified diff contains no hunks"
    if len(sections) > 1:
        return None, "unified diff touches multiple files; pass separate edits per path"
    hunks = sections[0]["hunks"]
    return _apply_hunks_to_source(src, hunks)


def _whole_file_content(e: dict) -> tuple[bool, str | None]:
    """Detect whole-file/content edit forms and return (is_whole, content)."""
    has_content = e.get("content") is not None or e.get("file_content") is not None
    wf = e.get("whole_file")
    wf_token = (wf.strip().strip('"').lower() if isinstance(wf, str) else None)
    if isinstance(wf, bool):
        whole_flag = wf
    elif wf_token in ("true", "1", "yes", "on"):
        whole_flag = True
    elif wf_token in ("false", "0", "no", "off", ""):
        whole_flag = False
    else:
        whole_flag = (wf is not None and wf is not False and wf != 0
                      and wf != "")
    if not has_content and not whole_flag:
        return False, None
    if isinstance(e.get("content"), str):
        return True, e["content"]
    if isinstance(e.get("file_content"), str):
        return True, e["file_content"]
    if isinstance(wf, str) and wf_token not in ("true", "1", "yes", "on",
                                                "false", "0", "no", "off", ""):
        return True, wf
    for k in ("replace", "new_body", "body"):
        if isinstance(e.get(k), str):
            return True, e[k]
    return True, ""


def _validate_new_source(ws: Path, rel: str, old_src: str, new_src: str,
                         doc_warn_list: list[str]) -> str | None:
    import edit_verifier as _ev
    res = _ev.verify_source(rel, old_src, new_src, doc_warn_list=doc_warn_list)
    return (res.get("errors") or [None])[0] if not res.get("ok") else None


_CKPT_SKIP_DIRS = frozenset({"__pycache__", ".pytest_cache", ".harness", ".git",
                             ".hg", ".svn", ".venv", ".hypothesis", "cache"})


_CKPT_SKIP_FILES = frozenset({".gate-phase.log", ".gate-final.log", ".coverage"})


def _strip_dot_slash(rel: str) -> str:
    """Strip only a leading ``./`` prefix; preserve root dotfiles like .env."""
    s = str(rel or "").replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s.lstrip("/") if s.startswith("/") else s


def _ckpt_rel_allowed(rel: str) -> bool:
    rel = str(rel or "").replace("\\", "/").lstrip("/")
    if not rel:
        return False
    parts = rel.split("/")
    if any(p in _CKPT_SKIP_DIRS for p in parts):
        return False
    if parts[-1] in _CKPT_SKIP_FILES or parts[-1].endswith((".pyc", ".pyo")):
        return False
    if _wg.is_locked_path(rel):
        return False  # evaluator tests / test infra are never reverted
    return True


def _ckpt_walk_files(root: Path) -> list[str]:
    out: list[str] = []
    if not root.is_dir():
        return out
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in _CKPT_SKIP_DIRS]
        rel_root = Path(dirpath).relative_to(root)
        for fn in files:
            rel = _strip_dot_slash((rel_root / fn).as_posix())
            if _ckpt_rel_allowed(rel):
                out.append(rel)
    return sorted(out)


def snapshot_workspace_checkpoint(ws: Path, label: str = "ckpt") -> Path:
    """Snapshot editable workspace files (never locked tests/.harness)."""
    root = Path(tempfile.mkdtemp(prefix=f"{ws.name}-{label}-", dir=str(ws.parent)))
    snap = root / "ws"
    snap.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for rel in _ckpt_walk_files(ws):
        src = ws / rel
        dst = snap / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(src, dst)
        except OSError:
            failed.append(rel)
            try:
                if dst.exists():
                    dst.unlink()
            except OSError:
                pass
    if failed:
        try:
            (root / ".ckpt_failed.json").write_text(
                json.dumps(sorted(set(failed))), encoding="utf-8")
        except OSError:
            pass
    return root


def cleanup_workspace_checkpoint(root: Path | None) -> None:
    if root is None:
        return
    try:
        shutil.rmtree(Path(root), ignore_errors=True)
    except Exception:
        pass


def restore_workspace_checkpoint(ws: Path, checkpoint_root: Path,
                                 *, reason: str = "model_revert",
                                 files_only=None) -> dict:
    """Restore editable files from a checkpoint; preserve locked evaluator files."""
    snap = Path(checkpoint_root) / "ws"
    if not snap.is_dir():
        return {"ok": False, "error": f"checkpoint missing: {checkpoint_root}"}
    import run_journal as _rj
    try:
        before_manifest = _rj.workspace_manifest(ws)
    except Exception:
        before_manifest = {}
    snap_set = set(_ckpt_walk_files(snap))
    cur_set = set(_ckpt_walk_files(ws))
    failed_snapshot: set[str] = set()
    try:
        failed_path = Path(checkpoint_root) / ".ckpt_failed.json"
        if failed_path.is_file():
            failed_snapshot = {_wg.normalize_rel_path(x)
                               for x in json.loads(failed_path.read_text(
                                   encoding="utf-8")) if str(x).strip()}
    except Exception:
        failed_snapshot = set()
    only = None
    if files_only is not None:
        if isinstance(files_only, str):
            files_only = [files_only]
        only = [_wg.normalize_rel_path(x) for x in files_only if str(x).strip()]
        if not only:
            return {"ok": False, "error": "file-scoped revert requires at least one path",
                    "checkpoint": str(checkpoint_root), "files_only": []}
    changed: list[str] = []
    deleted: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []
    if only is None:
        targets = sorted(snap_set)
    else:
        # File-scoped revert: restore files present in the snapshot and delete
        # files that did not exist at checkpoint time (e.g. a mistaken new file).
        targets = sorted(r for r in only if r in snap_set)
    for rel in targets:
        if not _ckpt_rel_allowed(rel):
            skipped.append(rel)
            continue
        src = snap / rel
        dst = ws / rel
        try:
            data = src.read_bytes()
            old = dst.read_bytes() if dst.is_file() else None
            if old == data:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            changed.append(rel)
        except OSError as exc:
            skipped.append(rel)
            errors.append(f"restore {rel}: {exc}")
    if only is None:
        delete_set = cur_set - snap_set - failed_snapshot
    else:
        delete_set = {r for r in only if r in cur_set and r not in snap_set}
    for rel in sorted(delete_set):
        if not _ckpt_rel_allowed(rel):
            skipped.append(rel)
            continue
        try:
            (ws / rel).unlink()
            deleted.append(rel)
        except OSError as exc:
            skipped.append(rel)
            errors.append(f"delete {rel}: {exc}")
    if failed_snapshot:
        errors.append("incomplete snapshot: " + ", ".join(
            sorted(failed_snapshot)[:6]))
    # Keep generated-test manifest consistent with the restored workspace.
    try:
        _gtests.refresh_after_restore(ws, reason=reason)
    except Exception:
        pass
    try:
        if before_manifest:
            _rj.record_tree_sync(ws, before_manifest, actor="harness",
                                 reason=reason)
    except Exception:
        pass
    return {"ok": not errors, "checkpoint": str(checkpoint_root),
            "changed": changed, "deleted": deleted, "skipped": skipped,
            "files_only": only, "errors": errors}


REVERT_ALIASES = {
    "last_good": "last_good", "last_green": "last_good",
    "last_phase": "last_good", "good": "last_good",
    "phase_start": "phase_start", "phase": "phase_start", "start": "phase_start",
    "last_edit": "last_edit", "undo_last": "last_edit",
    "batch_start": "last_edit", "pre_edit": "last_edit",
    "last_batch": "last_edit", "last_attempt": "last_edit",
}


def revert_checkpoint_key(to: str | None) -> str | None:
    return REVERT_ALIASES.get(str(to or "last_good").strip().lower())


def parse_revert_directive(text_or_obj) -> dict | None:
    """Parse a model-requested revert: {"revert": "last_good"} / {"undo_last": true}."""
    obj = text_or_obj if isinstance(text_or_obj, dict) else json_obj_lenient(text_or_obj)
    if not isinstance(obj, dict):
        return None
    raw = obj.get("revert")
    undo = obj.get("undo_last") is True
    if raw is None and not undo:
        return None
    if raw is None:
        d = {"to": "last_edit"}
    elif raw is True:
        d = {"to": "last_good"}
    elif raw is False:
        return None
    elif isinstance(raw, str):
        d = {"to": raw.strip() or "last_good"}
    elif isinstance(raw, dict):
        d = dict(raw)
    else:
        return None
    if undo and not d.get("to"):
        d["to"] = "last_edit"
    for k in ("path", "files", "scope"):
        if obj.get(k) is not None and k not in d:
            d[k] = obj.get(k)
    return d


def apply_revert_directive(ws: Path, directive: dict, checkpoints: dict | None, *,
                           reason: str = "model_revert") -> dict:
    to = str((directive or {}).get("to") or "last_good").strip().lower()
    key = revert_checkpoint_key(to)
    ckpt = (checkpoints or {}).get(key) if key else None
    if ckpt is None:
        return {"ok": False, "to": to,
                "error": f"checkpoint {key or to!r} is not available"}
    files_only = directive.get("path") or directive.get("files")
    if files_only is None and str(directive.get("scope") or "").strip().lower() in (
            "files", "file"):
        files_only = directive.get("files") or directive.get("path")
        if files_only is None or (
                isinstance(files_only, (list, tuple)) and not files_only):
            return {"ok": False, "to": to,
                    "error": "file-scoped revert requires a non-empty path/files list"}
    res = restore_workspace_checkpoint(
        ws, ckpt, reason=f"{reason}:{to}", files_only=files_only)
    res.update({"to": to, "directive": dict(directive or {})})
    return res


def branch_snapshot(main_ws):
    """Content hashes of the shared base before forking parallel branches."""
    snap = {}
    for root, dirs, files in os.walk(main_ws):
        dirs[:] = [d for d in dirs if d not in (
            "__pycache__", ".pytest_cache", ".harness", "cache", ".git", ".venv")]
        rel_root = Path(root).relative_to(main_ws)
        for fn in files:
            if fn.endswith((".pyc", ".pyo")) or fn.startswith(".gate") or fn.endswith(".log"):
                continue
            rel = _strip_dot_slash((rel_root / fn).as_posix())
            if rel.startswith("tests/") and not fn.startswith("test_agent_"):
                continue
            try:
                snap[rel] = hashlib.sha256((Path(root) / fn).read_bytes()).hexdigest()
            except OSError:
                pass
    return snap


def merge_branch_changes(branch_ws, main_ws, snapshot=None):
    """Merge one branch's changes with conflict detection and deletions.

    Returns ``{copied, deleted, conflicts}``.  A file is a conflict when
    both the branch and main changed it since the fork snapshot and the
    bytes differ; conflicts are never overwritten silently.
    """
    copied: list[str] = []
    deleted: list[str] = []
    conflicts: list[dict] = []
    snap = snapshot or {}
    branch_seen: set[str] = set()
    for root, dirs, files in os.walk(branch_ws):
        dirs[:] = [d for d in dirs if d not in (
            "__pycache__", ".pytest_cache", ".harness", "cache", ".git", ".venv")]
        rel_root = Path(root).relative_to(branch_ws)
        for fn in files:
            if fn.endswith((".pyc", ".pyo")) or fn.startswith(".gate") or fn.endswith(".log"):
                continue
            rel = _strip_dot_slash((rel_root / fn).as_posix())
            if rel.startswith("tests/") and not fn.startswith("test_agent_"):
                continue
            src = Path(root) / fn
            dst = main_ws / rel
            try:
                data = src.read_bytes()
            except OSError:
                continue
            branch_seen.add(rel)
            branch_hash = hashlib.sha256(data).hexdigest()
            base_hash = snap.get(rel)
            if snapshot is not None and base_hash == branch_hash:
                continue  # unchanged in this branch; never copy stale base over main
            try:
                main_hash = (hashlib.sha256(dst.read_bytes()).hexdigest()
                             if dst.exists() else None)
            except OSError:
                main_hash = None
            if main_hash == branch_hash:
                continue
            if snapshot is not None and main_hash != base_hash:
                conflicts.append({"path": rel, "branch_hash": branch_hash,
                                  "main_hash": main_hash,
                                  "base_hash": base_hash})
                continue
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied.append(rel)
            except OSError:
                pass
    # Deletions: a file present at fork, absent from the branch.
    for rel, base_hash in snap.items():
        if rel in branch_seen:
            continue
        dst = main_ws / rel
        try:
            main_hash = (hashlib.sha256(dst.read_bytes()).hexdigest()
                         if dst.exists() else None)
        except OSError:
            main_hash = None
        if main_hash is None:
            continue
        if main_hash != base_hash:
            conflicts.append({"path": rel, "branch_hash": None,
                              "main_hash": main_hash, "base_hash": base_hash})
            continue
        try:
            dst.unlink()
            deleted.append(rel)
        except OSError:
            pass
    return {"copied": copied, "deleted": deleted, "conflicts": conflicts}


def validate_merged_tree(tree: Path) -> list[str]:
    """Lightweight syntax/preflight validation of the merged workspace."""
    problems: list[str] = []
    for p in sorted(tree.glob("**/*.py")):
        if any(part in (".venv", "__pycache__", ".git", ".harness",
                        ".pytest_cache") for part in p.relative_to(tree).parts):
            continue
        try:
            compile(p.read_text(encoding="utf-8", errors="replace"),
                    str(p), "exec")
        except SyntaxError as exc:
            problems.append(f"{p.relative_to(tree).as_posix()}: {exc.msg}")
    return problems
