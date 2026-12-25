"""Deterministic Python repository skeleton and symbol index.

Pure-stdlib AST extractor: no network, no LLM, no embeddings, no GPU.  The
output is byte-for-byte deterministic for a given workspace (no timestamps, no
absolute paths, sorted JSON keys and stable file ordering), so it can live in
a cached shared prefix and be compared across runs.

Artifacts written by ``generate_index(ws, out_dir)``:

    repo_skeleton.md    compact human/model-readable skeleton (signatures,
                        docstring contracts, line ranges, duplicate flags,
                        env/flag references, related tests)
    symbol_index.json   machine-readable index with the same information

Query helpers (also usable from a harness or skill):

    load_index(out_dir)                 load symbol_index.json
    find_symbol(index, query, ...)      find symbol entries by name/qualname
    read_range(ws, path, start, end)    exact live line range (1-based incl.)
    format_range(ws, path, start, end)  formatted authoritative text block
    grep_matches(ws, pattern, ...)      bounded repo grep -> structured matches
    grep_repo(ws, pattern, ...)         bounded repo grep -> formatted text
    workspace_hash(ws)                  stable sha256 over indexed .py files
    workspace_fingerprint(ws)           hash + per-file sha256/line counts

CLI:

    python tools/repo_index.py --ws <dir> --out-dir <dir>
    python tools/repo_index.py --ws <dir> --find-symbol <symbol-name>
    python tools/repo_index.py --ws <dir> --read-range path.py:10-40
    python tools/repo_index.py --ws <dir> --grep "env var"
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1

# Noisy/vendor directories that never belong in a Python symbol index.
DEFAULT_SKIP_DIRS = (
    "__pycache__", ".git", ".venv", "venv", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".tox", ".nox", "node_modules", ".harness", "build",
    "dist", "mutants", ".idea", ".vscode",
)

MAX_DOCSTRING_CHARS = 2000
MAX_SYMBOL_DOCSTRING_CHARS = 400
MAX_CONTRACT_CHARS = 200
MAX_SIGNATURE_CHARS = 400
MAX_ENV_REFS = 40
MAX_FLAG_REFS = 40
MAX_RELATED_TESTS = 12
MAX_SKELETON_EXPORTS = 12
MAX_SKELETON_RELATED_TESTS = 5
MAX_SKELETON_TEST_NAMES = 10
MAX_SKELETON_SIGNATURE_CHARS = 160
MAX_SKELETON_CONTRACT_CHARS = 120
GREP_MAX_HITS = 24
GREP_MAX_LINE_CHARS = 160

# Env var names require at least one underscore so single ALLCAPS words
# (GET, POST, SQL keywords, ...) are not mistaken for environment variables.
_ENV_RE = re.compile(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b")
_FLAG_RE = re.compile(r"(?<![\w-])--[A-Za-z][A-Za-z0-9_-]*")


# ---------------------------------------------------------------------------
# workspace discovery / fingerprint
# ---------------------------------------------------------------------------

def _skip_dir_set(skip_dirs: Iterable[str] | None = None) -> set[str]:
    skip = set(DEFAULT_SKIP_DIRS)
    if skip_dirs:
        skip.update(str(x) for x in skip_dirs)
    return skip


def iter_python_files(ws: Path, *, include_tests: bool = True,
                      skip_dirs: Iterable[str] | None = None
                      ) -> tuple[list[Path], list[Path]]:
    """Return ``(module_paths, test_paths)`` sorted by POSIX relative path.

    Top-level ``tests/`` files are returned separately so they can be excluded
    or summarised independently.  Noisy and hidden directories are pruned.
    """
    ws = Path(ws)
    skip = _skip_dir_set(skip_dirs)
    modules: list[Path] = []
    tests: list[Path] = []
    if not ws.is_dir():
        return modules, tests
    for root, dirs, files in os.walk(ws):
        root_p = Path(root)
        rel_root = root_p.relative_to(ws)
        parts = rel_root.parts
        dirs[:] = sorted(
            d for d in dirs
            if d not in skip and not d.startswith("."))
        if parts and parts[0] == "tests" and not include_tests:
            dirs[:] = []
            continue
        for fn in sorted(files):
            if not fn.endswith(".py"):
                continue
            p = root_p / fn
            if parts and parts[0] == "tests":
                tests.append(p)
            else:
                modules.append(p)
    modules.sort(key=lambda p: p.relative_to(ws).as_posix())
    tests.sort(key=lambda p: p.relative_to(ws).as_posix())
    return modules, tests


def _read_all(ws: Path, paths: list[Path]) -> dict[str, bytes]:
    data: dict[str, bytes] = {}
    for p in paths:
        rel = p.relative_to(ws).as_posix()
        try:
            data[rel] = p.read_bytes()
        except OSError:
            continue
    return data


def _fingerprint_from_data(data: dict[str, bytes]) -> dict:
    h = hashlib.sha256()
    files = []
    for rel in sorted(data):
        raw = data[rel]
        sha = hashlib.sha256(raw).hexdigest()
        h.update(f"{rel}\0{sha}\n".encode("utf-8"))
        files.append({
            "path": rel,
            "sha256": sha,
            "line_count": len(raw.decode("utf-8", errors="replace").splitlines()),
        })
    return {"hash": h.hexdigest(), "files": files, "file_count": len(files)}


def workspace_hash(ws: Path, *, include_tests: bool = True,
                   skip_dirs: Iterable[str] | None = None) -> str:
    """Stable sha256 over all indexed Python files (path + content hash)."""
    ws = Path(ws)
    modules, tests = iter_python_files(ws, include_tests=include_tests,
                                       skip_dirs=skip_dirs)
    paths = modules + (tests if include_tests else [])
    return _fingerprint_from_data(_read_all(ws, paths))["hash"]


def workspace_fingerprint(ws: Path, *, include_tests: bool = True,
                          skip_dirs: Iterable[str] | None = None) -> dict:
    """Workspace hash plus per-file sha256 and line counts (deterministic)."""
    ws = Path(ws)
    modules, tests = iter_python_files(ws, include_tests=include_tests,
                                       skip_dirs=skip_dirs)
    paths = modules + (tests if include_tests else [])
    fp = _fingerprint_from_data(_read_all(ws, paths))
    fp["module_count"] = len(modules)
    fp["test_count"] = len(tests) if include_tests else 0
    return fp


# ---------------------------------------------------------------------------
# AST extraction
# ---------------------------------------------------------------------------

def _module_name(rel: str) -> str:
    if rel.endswith(".py"):
        rel = rel[:-3]
    parts = [p for p in rel.replace("\\", "/").split("/") if p]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _node_start(node: ast.AST) -> int:
    starts = [int(getattr(node, "lineno", 1) or 1)]
    for d in getattr(node, "decorator_list", None) or []:
        starts.append(int(getattr(d, "lineno", starts[0]) or starts[0]))
    return max(1, min(starts))


def _node_end(node: ast.AST) -> int:
    end = getattr(node, "end_lineno", None)
    if end is None:
        end = getattr(node, "lineno", 1)
    return max(1, int(end or 1))


def _signature_of_fn(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    try:
        args = ast.unparse(node.args)
    except Exception:
        args = "..."
    try:
        ret = ast.unparse(node.returns) if node.returns is not None else ""
    except Exception:
        ret = ""
    sig = f"{prefix} {node.name}({args})"
    if ret:
        sig += f" -> {ret}"
    return sig[:MAX_SIGNATURE_CHARS]


def _signature_of_class(node: ast.ClassDef) -> str:
    parts: list[str] = []
    for b in node.bases:
        try:
            parts.append(ast.unparse(b))
        except Exception:
            pass
    for kw in node.keywords:
        try:
            val = ast.unparse(kw.value)
        except Exception:
            continue
        parts.append(f"{kw.arg}={val}" if kw.arg else f"**{val}")
    if parts:
        return f"class {node.name}({', '.join(parts)})"[:MAX_SIGNATURE_CHARS]
    return f"class {node.name}"


def _doc_parts(node: ast.AST, max_chars: int = MAX_SYMBOL_DOCSTRING_CHARS) -> tuple[str, str]:
    doc = ast.get_docstring(node, clean=True) or ""
    doc = doc.strip()
    contract = next((ln.strip() for ln in doc.splitlines() if ln.strip()), "")
    return contract[:MAX_CONTRACT_CHARS], doc[:max_chars]


def _decorator_names(node: ast.AST) -> list[str]:
    out = []
    for d in getattr(node, "decorator_list", None) or []:
        try:
            out.append(ast.unparse(d))
        except Exception:
            out.append("...")
    return out


def _literal_string_list(node: ast.AST | None) -> list[str] | None:
    if not isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return None
    vals: list[str] = []
    for el in node.elts:
        if isinstance(el, ast.Constant) and isinstance(el.value, str):
            vals.append(el.value)
        else:
            return None
    return vals


def _public_exports(tree: ast.Module) -> list[str]:
    # honour an explicit literal __all__ when present
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "__all__":
                    vals = _literal_string_list(node.value)
                    if vals is not None:
                        return vals
        elif (isinstance(node, ast.AnnAssign)
              and isinstance(node.target, ast.Name)
              and node.target.id == "__all__"
              and node.value is not None):
            vals = _literal_string_list(node.value)
            if vals is not None:
                return vals
    names: list[str] = []
    seen: set[str] = set()

    def add(name: str) -> None:
        if name and not name.startswith("_") and name not in seen:
            seen.add(name)
            names.append(name)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    add(t.id)
                elif isinstance(t, (ast.Tuple, ast.List)):
                    for el in t.elts:
                        if isinstance(el, ast.Name):
                            add(el.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            add(node.target.id)
    return names


def _is_duplicate_candidate(node: ast.AST) -> bool:
    if isinstance(node, ast.ClassDef):
        return True
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        # property setters and @overload legitimately repeat a name
        return not bool(node.decorator_list)
    return False


def _collect_symbols(tree: ast.Module, rel: str) -> list[dict]:
    module = _module_name(rel)
    symbols: list[dict] = []

    def visit_scope(nodes: list[ast.stmt], parent: str | None) -> None:
        raw = [n for n in nodes
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        groups: dict[str, list[ast.AST]] = {}
        for node in raw:
            if _is_duplicate_candidate(node):
                groups.setdefault(node.name, []).append(node)
        dup_counts = {name: len(lst) for name, lst in groups.items() if len(lst) > 1}

        for node in raw:
            qualname = f"{parent}.{node.name}" if parent else node.name
            if isinstance(node, ast.ClassDef):
                kind = "class"
                sig = _signature_of_class(node)
            elif isinstance(node, ast.AsyncFunctionDef):
                kind = "async_method" if parent else "async_function"
                sig = _signature_of_fn(node)
            else:
                kind = "method" if parent else "function"
                sig = _signature_of_fn(node)
            start, end = _node_start(node), _node_end(node)
            contract, docstring = _doc_parts(node)
            dup_count = dup_counts.get(node.name, 1) if _is_duplicate_candidate(node) else 1
            dup = dup_count > 1
            symbols.append({
                "name": node.name,
                "qualname": qualname,
                "parent": parent,
                "kind": kind,
                "signature": sig,
                "contract": contract,
                "docstring": docstring,
                "start_line": start,
                "end_line": end,
                "line_range": [start, end],
                "decorators": _decorator_names(node),
                "public": not node.name.startswith("_"),
                "duplicate": dup,
                "duplicate_count": dup_count,
                "path": rel,
                "module": module,
            })
            if isinstance(node, ast.ClassDef):
                visit_scope(node.body, qualname)

    visit_scope(tree.body, None)
    return symbols


def _string_literals(tree: ast.AST) -> list[str]:
    out: list[str] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            out.append(n.value)
    return out


def extract_refs(texts: Iterable[str]) -> tuple[list[str], list[str]]:
    """Extract env-var and CLI-flag references from docstrings/string literals."""
    env: set[str] = set()
    flags: set[str] = set()
    for text in texts:
        if not text:
            continue
        env.update(_ENV_RE.findall(text))
        flags.update(_FLAG_RE.findall(text))
    return sorted(env)[:MAX_ENV_REFS], sorted(flags)[:MAX_FLAG_REFS]


def _index_entry(rel: str, raw: bytes, *, is_test: bool) -> dict:
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    line_count = len(lines)
    sha = hashlib.sha256(raw).hexdigest()
    entry: dict[str, Any] = {
        "path": rel,
        "module": _module_name(rel),
        "is_test": bool(is_test),
        "sha256": sha,
        "line_count": line_count,
        "line_range": [1, line_count] if line_count else None,
        "purpose": "",
        "docstring": "",
        "public_exports": [],
        "symbols": [],
        "duplicates": [],
        "env_vars": [],
        "flags": [],
        "related_tests": [],
    }
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        entry["error"] = f"SyntaxError: {exc.msg} (line {exc.lineno})"
        return entry
    doc = ast.get_docstring(tree, clean=True) or ""
    doc = doc.strip()
    entry["docstring"] = doc[:MAX_DOCSTRING_CHARS]
    entry["purpose"] = next((ln.strip() for ln in doc.splitlines() if ln.strip()),
                            "")[:MAX_CONTRACT_CHARS]
    entry["public_exports"] = _public_exports(tree)
    symbols = _collect_symbols(tree, rel)
    entry["symbols"] = symbols

    dup_map: dict[tuple[str, str], list[int]] = {}
    for sym in symbols:
        if sym.get("duplicate"):
            key = (sym.get("parent") or "module", sym["name"])
            dup_map.setdefault(key, []).append(int(sym["start_line"]))
    entry["duplicates"] = [
        {"scope": scope, "name": name, "count": len(starts), "lines": sorted(starts)}
        for (scope, name), starts in sorted(dup_map.items())
    ]
    env, flags = extract_refs(_string_literals(tree))
    entry["env_vars"] = env
    entry["flags"] = flags
    if is_test:
        entry["test_functions"] = [
            s["name"] for s in symbols
            if s["kind"] in ("function", "async_function")
            and s["name"].startswith("test_")
        ]
    return entry


# ---------------------------------------------------------------------------
# skeleton markdown rendering
# ---------------------------------------------------------------------------

def _skeleton_symbol_line(sym: dict) -> str:
    depth = str(sym.get("qualname") or "").count(".")
    indent = "  " * depth
    deco = "".join(f"@{d} " for d in sym.get("decorators") or [])
    sig = str(sym.get("signature") or "")[:MAX_SKELETON_SIGNATURE_CHARS]
    line = (f"{indent}- {deco}{sig} "
            f"[{sym.get('start_line')}-{sym.get('end_line')}]")
    contract = str(sym.get("contract") or "").strip()[:MAX_SKELETON_CONTRACT_CHARS]
    if contract:
        line += f"  # {contract}"
    if sym.get("duplicate"):
        line += (f"  !! DUPLICATE x{sym.get('duplicate_count')}: "
                 "only the last one runs")
    return line


def render_skeleton(index: dict, *, max_chars: int | None = None,
                    priority_paths: Iterable[str] | None = None,
                    exclude_paths: Iterable[str] | None = None) -> str:
    """Render the compact deterministic markdown skeleton for an index.

    ``priority_paths`` (optional) moves matching modules to the front while
    preserving their relative sorted order, so a length-capped context keeps
    task-relevant modules.  ``exclude_paths`` drops modules/tests whose full
    source is already embedded in the same cached context.  ``max_chars``
    truncates deterministically with a note; the JSON index remains complete.
    """
    ws = index.get("workspace") or {}
    stats = index.get("stats") or {}
    lines = [
        "# Repository skeleton and symbol index",
        "",
        f"Fingerprint: {ws.get('fingerprint', '')}",
        (f"Files: {stats.get('modules', len(index.get('modules') or []))} modules, "
         f"{stats.get('tests', len(index.get('tests') or []))} tests "
         f"(symbols: {stats.get('symbols', 0)}; "
         f"duplicate definitions: {stats.get('duplicate_defs', 0)})"),
        "",
        "Skeleton only: signatures, docstring contracts and line ranges - NOT source.",
        "Never copy edit anchors from this file. Use find_symbol / read / read_range",
        "against the live workspace and copy anchors from the returned CURRENT text.",
        "",
    ]
    modules = list(index.get("modules") or [])
    tests = list(index.get("tests") or [])
    if exclude_paths:
        excl = {str(p).replace("\\", "/") for p in exclude_paths}
        modules = [m for m in modules if str(m.get("path") or "") not in excl]
        tests = [t for t in tests if str(t.get("path") or "") not in excl]
    if priority_paths:
        prio = {str(p).replace("\\", "/") for p in priority_paths}

        def _prio_key(mod: dict):
            path = str(mod.get("path") or "")
            return (0 if path in prio else 1, path)
        modules.sort(key=_prio_key)
    if modules:
        lines.append("# Modules")
        lines.append("")
    for mod in modules:
        lr = mod.get("line_range")
        lr_txt = f"{lr[0]}-{lr[1]}" if lr else "empty"
        lines.append(f"## {mod.get('path')} [lines {lr_txt}]")
        if mod.get("error"):
            lines.append(f"ERROR: {mod.get('error')}")
            lines.append("")
            continue
        if mod.get("purpose"):
            lines.append(f"purpose: {mod.get('purpose')}")
        exports = mod.get("public_exports") or []
        if exports:
            shown = exports[:MAX_SKELETON_EXPORTS]
            extra = len(exports) - len(shown)
            lines.append("exports: " + ", ".join(shown)
                         + (f", ... (+{extra} more)" if extra > 0 else ""))
        related = mod.get("related_tests") or []
        if related:
            shown = related[:MAX_SKELETON_RELATED_TESTS]
            extra = len(related) - len(shown)
            lines.append("tests: " + ", ".join(shown)
                         + (f", ... (+{extra} more)" if extra > 0 else ""))
        if mod.get("env_vars"):
            lines.append("env: " + ", ".join(mod["env_vars"]))
        if mod.get("flags"):
            lines.append("flags: " + ", ".join(mod["flags"]))
        syms = [s for s in (mod.get("symbols") or [])
                if not str(s.get("name", "")).startswith("_")]
        for sym in syms:
            lines.append(_skeleton_symbol_line(sym))
        for dup in mod.get("duplicates") or []:
            lines.append(
                f"! DUPLICATE {dup.get('name')} ({dup.get('scope')}, "
                f"x{dup.get('count')}) at lines "
                + ", ".join(str(x) for x in dup.get("lines") or [])
                + " - only the last one runs")
        lines.append("")
    if tests:
        lines.append("# Tests")
        lines.append("")
        for tmod in tests:
            lr = tmod.get("line_range")
            lr_txt = f"{lr[0]}-{lr[1]}" if lr else "empty"
            line = f"- {tmod.get('path')} [lines {lr_txt}]"
            if tmod.get("error"):
                line += f" ERROR: {tmod.get('error')}"
            else:
                names = tmod.get("test_functions") or []
                if names:
                    line += f" ({len(names)} tests"
                    if len(names) <= 3:
                        line += ": " + ", ".join(names)
                    line += ")"
                if tmod.get("purpose"):
                    line += f" # {tmod.get('purpose')}"
            lines.append(line)
        lines.append("")
    text = "\n".join(lines).rstrip() + "\n"
    if max_chars is not None and max_chars > 0 and len(text) > max_chars:
        note = ("\n# ... skeleton truncated to fit the context budget; "
                "use find_symbol / read / read_range for anything missing ...\n")
        keep = max(0, int(max_chars) - len(note))
        # cut on a line boundary when possible
        cut = text.rfind("\n", 0, keep)
        if cut <= 0:
            cut = keep
        text = text[:cut].rstrip() + "\n" + note
    return text


# ---------------------------------------------------------------------------
# index generation
# ---------------------------------------------------------------------------

def generate_index(ws: Path, out_dir: Path | None = None, *,
                   include_tests: bool = True,
                   skip_dirs: Iterable[str] | None = None,
                   write: bool = True) -> dict:
    """Build the deterministic skeleton + symbol index for ``ws``.

    Returns a dict with ``fingerprint``, ``workspace``, ``stats``, ``modules``,
    ``tests``, ``skeleton_md``, ``symbol_index`` (the clean JSON object written
    to symbol_index.json), ``out_dir`` and ``files_written``.  When ``out_dir``
    is given, writes ``repo_skeleton.md`` and ``symbol_index.json`` there.
    """
    ws = Path(ws)
    module_paths, test_paths = iter_python_files(
        ws, include_tests=include_tests, skip_dirs=skip_dirs)
    data = _read_all(ws, module_paths + test_paths)
    module_rels = sorted(p.relative_to(ws).as_posix() for p in module_paths
                         if p.relative_to(ws).as_posix() in data)
    test_rels = sorted(p.relative_to(ws).as_posix() for p in test_paths
                       if p.relative_to(ws).as_posix() in data)

    modules = [_index_entry(rel, data[rel], is_test=False) for rel in module_rels]
    tests = [_index_entry(rel, data[rel], is_test=True) for rel in test_rels]

    test_texts = {rel: data[rel].decode("utf-8", errors="replace") for rel in test_rels}
    for entry in modules:
        stem = Path(entry["path"]).stem
        if stem and stem != "__init__":
            rx = re.compile(rf"\b{re.escape(stem)}\b")
            entry["related_tests"] = sorted(
                rel for rel, txt in test_texts.items() if rx.search(txt)
            )[:MAX_RELATED_TESTS]

    fp = _fingerprint_from_data(data)
    stats = {
        "files": fp["file_count"],
        "modules": len(modules),
        "tests": len(tests),
        "symbols": (sum(len(m["symbols"]) for m in modules)
                    + sum(len(t["symbols"]) for t in tests)),
        "duplicate_defs": (sum(len(m["duplicates"]) for m in modules)
                           + sum(len(t["duplicates"]) for t in tests)),
        "env_refs": sum(len(m["env_vars"]) for m in modules),
        "flag_refs": sum(len(m["flags"]) for m in modules),
    }
    index = {
        "schema_version": SCHEMA_VERSION,
        "workspace": {
            "fingerprint": fp["hash"],
            "file_count": fp["file_count"],
            "module_count": len(modules),
            "test_count": len(tests),
            "files": fp["files"],
        },
        "stats": stats,
        "modules": modules,
        "tests": tests,
    }
    skeleton_md = render_skeleton(index)
    result = {
        "fingerprint": fp["hash"],
        "workspace": index["workspace"],
        "stats": stats,
        "modules": modules,
        "tests": tests,
        "skeleton_md": skeleton_md,
        "symbol_index": index,
        "out_dir": str(Path(out_dir)) if out_dir is not None else None,
        "files_written": [],
    }
    if out_dir is not None and write:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        skeleton_path = out / "repo_skeleton.md"
        index_path = out / "symbol_index.json"
        skeleton_path.write_text(skeleton_md, encoding="utf-8", newline="\n")
        index_path.write_text(
            json.dumps(index, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8", newline="\n")
        result["files_written"] = ["repo_skeleton.md", "symbol_index.json"]
    return result


# ---------------------------------------------------------------------------
# query helpers
# ---------------------------------------------------------------------------

def load_index(path_or_dir: Path | str) -> dict:
    """Load ``symbol_index.json`` from a file or output directory."""
    p = Path(path_or_dir)
    if p.is_dir():
        p = p / "symbol_index.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "symbol_index" in data and "modules" not in data:
        return data["symbol_index"]
    return data


def _as_index(index: Any) -> dict:
    if isinstance(index, (str, Path)):
        return load_index(index)
    if isinstance(index, dict) and "symbol_index" in index and "modules" not in index:
        return index["symbol_index"]
    if isinstance(index, dict):
        return index
    return {}


def _iter_symbol_entries(index: Any, include_tests: bool = True):
    idx = _as_index(index)
    for mod in idx.get("modules") or []:
        if not isinstance(mod, dict):
            continue
        for sym in mod.get("symbols") or []:
            yield {**sym, "path": sym.get("path") or mod.get("path"), "is_test": False}
    if include_tests:
        for mod in idx.get("tests") or []:
            if not isinstance(mod, dict):
                continue
            for sym in mod.get("symbols") or []:
                yield {**sym, "path": sym.get("path") or mod.get("path"), "is_test": True}


def find_symbol(index: Any, query: str, *, exact: bool = False,
                kind: str | None = None, path: str | None = None,
                include_tests: bool = True, limit: int = 20) -> list[dict]:
    """Find symbol entries by name/qualname substring (exact matches first).

    Deterministic ordering: match quality, path, start line, qualname.
    """
    q = str(query or "").strip().lower()
    if not q:
        return []
    want_path = str(path).replace("\\", "/") if path else None
    ranked: list[tuple[int, str, int, str, dict]] = []
    for sym in _iter_symbol_entries(index, include_tests=include_tests):
        sym_path = str(sym.get("path") or "").replace("\\", "/")
        if want_path and want_path not in sym_path:
            continue
        if kind and sym.get("kind") != kind:
            continue
        name = str(sym.get("name") or "").lower()
        qual = str(sym.get("qualname") or "").lower()
        if exact:
            if q not in (name, qual):
                continue
            score = 0 if q == name else 1
        else:
            if q not in name and q not in qual:
                continue
            if q == name:
                score = 0
            elif name.startswith(q):
                score = 1
            elif q in name:
                score = 2
            else:
                score = 3
        ranked.append((score, sym_path, int(sym.get("start_line") or 0),
                       str(sym.get("qualname") or ""), sym))
    ranked.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    return [r[4] for r in ranked[:max(0, int(limit))]]


def _resolve_ws_path(ws: Path, rel: str) -> Path:
    ws_res = Path(ws).resolve()
    rel_norm = str(rel or "").replace("\\", "/").lstrip("/")
    parts = [p for p in rel_norm.split("/") if p]
    if not rel_norm or ".." in parts:
        raise ValueError(f"bad path: {rel!r}")
    p = (ws_res / rel_norm).resolve()
    try:
        p.relative_to(ws_res)
    except ValueError:
        raise ValueError(f"path escapes workspace: {rel!r}")
    return p


def read_range(ws: Path, path: str, start: int, end: int, *,
               max_lines: int = 200, max_chars: int = 8000) -> dict:
    """Read an exact 1-based inclusive line range from the live workspace.

    ``start``/``end`` are clamped to the file; ranges over ``max_lines`` or
    ``max_chars`` are truncated with ``truncated=True``.  Raises ValueError on
    path traversal and FileNotFoundError when the file is missing.
    """
    p = _resolve_ws_path(ws, path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}")
    lines = text.splitlines()
    total = len(lines)
    try:
        s_req = int(start)
        e_req = int(end)
    except (TypeError, ValueError):
        raise ValueError("start and end must be integers")
    if total == 0:
        return {"path": str(path).replace("\\", "/").lstrip("/"),
                "start": 1, "end": 0, "total_lines": 0, "text": "",
                "truncated": False, "requested": [s_req, e_req]}
    s = max(1, min(s_req, total))
    e = max(s, min(e_req, total))
    truncated = False
    if max_lines and (e - s + 1) > int(max_lines):
        e = s + int(max_lines) - 1
        truncated = True
    body = "\n".join(lines[s - 1:e])
    if max_chars and len(body) > int(max_chars):
        body = body[:int(max_chars)] + "\n# ... truncated ..."
        truncated = True
    return {"path": str(path).replace("\\", "/").lstrip("/"),
            "start": s, "end": e, "total_lines": total, "text": body,
            "truncated": truncated, "requested": [s_req, e_req]}


def format_range(ws: Path, path: str, start: int, end: int, *,
                 max_lines: int = 200, max_chars: int = 8000) -> str:
    """Format a live range read as an authoritative text block."""
    try:
        r = read_range(ws, path, start, end, max_lines=max_lines, max_chars=max_chars)
    except Exception as exc:
        return f"\n\n===== READ RANGE ERROR {path}: {exc} ====="
    rel = r["path"]
    if r["total_lines"] == 0:
        return f"\n\n===== CURRENT {rel} lines 1-0 (empty file) ====="
    note = " (truncated)" if r.get("truncated") else ""
    return (f"\n\n===== CURRENT {rel} lines {r['start']}-{r['end']} "
            f"(authoritative; use this text for find){note} =====\n{r['text']}")


def grep_matches(ws: Path, pattern: str, *, max_hits: int = GREP_MAX_HITS,
                 include_tests: bool = True, case_sensitive: bool = False,
                 regex: bool = True, skip_dirs: Iterable[str] | None = None) -> dict:
    """Bounded repo grep over indexed Python files; never scans noisy dirs."""
    flags = 0 if case_sensitive else re.I
    try:
        rx = (re.compile(str(pattern), flags) if regex
              else re.compile(re.escape(str(pattern)), flags))
    except re.error:
        rx = re.compile(re.escape(str(pattern)), flags)
    ws = Path(ws)
    modules, tests = iter_python_files(ws, include_tests=include_tests,
                                       skip_dirs=skip_dirs)
    files = list(modules) + (list(tests) if include_tests else [])
    files.sort(key=lambda p: p.relative_to(ws).as_posix())
    limit = max(1, int(max_hits))
    matches: list[dict] = []
    scanned = 0
    truncated = False
    for p in files:
        rel = p.relative_to(ws).as_posix()
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned += 1
        for i, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                if len(matches) >= limit:
                    truncated = True
                    break
                matches.append({"path": rel, "line": i,
                                "text": line.strip()[:GREP_MAX_LINE_CHARS]})
        if truncated:
            break
    return {"matches": matches, "truncated": truncated,
            "scanned_files": scanned, "pattern": str(pattern)}


def grep_repo(ws: Path, pattern: str, *, max_hits: int = GREP_MAX_HITS,
              include_tests: bool = True, case_sensitive: bool = False,
              regex: bool = True, skip_dirs: Iterable[str] | None = None) -> str:
    """Bounded repo grep formatted as ``path:line: text`` lines."""
    res = grep_matches(ws, pattern, max_hits=max_hits,
                       include_tests=include_tests,
                       case_sensitive=case_sensitive, regex=regex,
                       skip_dirs=skip_dirs)
    lines = [f"{m['path']}:{m['line']}: {m['text']}" for m in res["matches"]]
    if res["truncated"]:
        lines.append(f"# ... truncated at {max_hits} hits; narrow the query")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_range_spec(spec: str) -> tuple[str, int, int]:
    # path:start-end  (Windows drive letters are tolerated because the split is
    # on the LAST two colons / dash in the numeric suffix)
    m = re.match(r"^(.*):(\d+)-(\d+)$", str(spec).strip())
    if not m:
        raise ValueError(f"expected path:start-end, got {spec!r}")
    return m.group(1), int(m.group(2)), int(m.group(3))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Deterministic Python repo skeleton + symbol index")
    ap.add_argument("--ws", required=True, help="workspace / repository root")
    ap.add_argument("--out-dir", help="write repo_skeleton.md and symbol_index.json here")
    ap.add_argument("--no-tests", action="store_true", help="exclude top-level tests/")
    ap.add_argument("--skip-dir", action="append", default=[],
                    help="extra directory name to skip (repeatable)")
    ap.add_argument("--find-symbol", help="query the index for a symbol name")
    ap.add_argument("--read-range", help="print exact live range path:start-end")
    ap.add_argument("--grep", help="print bounded repo grep matches")
    ap.add_argument("--max-hits", type=int, default=GREP_MAX_HITS)
    ap.add_argument("--fingerprint", action="store_true", help="print workspace hash")
    args = ap.parse_args(argv)

    ws = Path(args.ws)
    if not ws.is_dir():
        print(f"error: workspace not found: {ws}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir) if args.out_dir else None
    res = generate_index(ws, out_dir, include_tests=not args.no_tests,
                         skip_dirs=args.skip_dir or None)
    st = res["stats"]
    print(f"fingerprint {res['fingerprint']}")
    print(f"indexed {st['modules']} modules, {st['tests']} tests, "
          f"{st['symbols']} symbols, {st['duplicate_defs']} duplicate defs")
    if res["files_written"] and out_dir is not None:
        for fn in res["files_written"]:
            print(f"wrote {out_dir / fn}")
    if args.fingerprint:
        print(json.dumps(res["workspace"], sort_keys=True, ensure_ascii=False))
    if args.find_symbol:
        hits = find_symbol(res, args.find_symbol)
        if not hits:
            print(f"no symbol matches {args.find_symbol!r}")
        for sym in hits:
            contract = f"  # {sym['contract']}" if sym.get("contract") else ""
            print(f"{sym['path']}:{sym['start_line']}-{sym['end_line']} "
                  f"{sym['kind']} {sym['qualname']}{contract}")
    if args.read_range:
        try:
            path, start, end = _parse_range_spec(args.read_range)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        r = read_range(ws, path, start, end)
        print(f"# {r['path']} {r['start']}-{r['end']} of {r['total_lines']}")
        print(r["text"])
    if args.grep:
        g = grep_repo(ws, args.grep, max_hits=args.max_hits,
                      include_tests=not args.no_tests,
                      skip_dirs=args.skip_dir or None)
        print(g if g else f"GREP {args.grep}: no matches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
