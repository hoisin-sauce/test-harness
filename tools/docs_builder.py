"""Automatic codebase documentation generator.

Scans a Python package with ``ast`` (no model/network required), combines real
docstrings with clearly-labelled auto-generated summaries derived from
signatures, dataclass fields, bases and method names, and writes three
user-accessible artifacts:

    docs_index.json     structured index used by the Qt Documentation tab
    API_REFERENCE.md    complete Markdown API reference
    index.html          self-contained searchable documentation website

CLI:
    python tools/docs_builder.py
    python tools/docs_builder.py --repo <repo-dir> --package <package> \\
        --out buildchain\\codebase_docs
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import html
import json
import re
import time
from pathlib import Path

import gui_highlight as gh

import harness_paths as _hp

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
DEFAULT_REPO = _hp.default_repo_root()
DEFAULT_OUT = ROOT / "buildchain" / "codebase_docs"
DEFAULT_PACKAGE = _hp.default_package()

PREFIX_VERBS = [
    ("get_", "Gets "), ("set_", "Sets "), ("put_", "Stores "), ("is_", "Checks whether "),
    ("has_", "Checks whether "), ("can_", "Checks whether "), ("should_", "Checks whether "),
    ("to_", "Converts to "), ("from_", "Builds from "), ("build_", "Builds "),
    ("make_", "Creates "), ("create_", "Creates "), ("parse_", "Parses "),
    ("load_", "Loads "), ("loads_", "Parses "), ("save_", "Saves "),
    ("dump_", "Serializes "), ("dumps_", "Serializes "), ("read_", "Reads "),
    ("write_", "Writes "), ("run_", "Runs "), ("compute_", "Computes "),
    ("calculate_", "Computes "), ("normalize_", "Normalizes "),
    ("validate_", "Validates "), ("check_", "Checks "), ("fetch_", "Fetches "),
    ("find_", "Finds "), ("resolve_", "Resolves "), ("render_", "Renders "),
    ("format_", "Formats "), ("filter_", "Filters "), ("collect_", "Collects "),
    ("extract_", "Extracts "), ("select_", "Selects "), ("rank_", "Ranks "),
    ("score_", "Scores "), ("map_", "Maps "), ("apply_", "Applies "),
    ("ensure_", "Ensures "), ("register_", "Registers "), ("detect_", "Detects "),
    ("classify_", "Classifies "), ("generate_", "Generates "),
    ("summarize_", "Summarizes "), ("search_", "Searches "), ("query_", "Queries "),
    ("open_", "Opens "), ("init_", "Initializes "), ("close_", "Closes "),
    ("update_", "Updates "), ("add_", "Adds "), ("remove_", "Removes "),
    ("delete_", "Deletes "), ("merge_", "Merges "), ("copy_", "Copies "),
    ("convert_", "Converts "), ("encode_", "Encodes "), ("decode_", "Decodes "),
    ("coerce_", "Coerces "), ("infer_", "Infers "), ("estimate_", "Estimates "),
]
SPECIAL_NAMES = {
    "__init__": "Initializes the instance.",
    "__repr__": "Returns a developer-readable representation.",
    "__str__": "Returns a human-readable string.",
    "__len__": "Returns the number of items.",
    "__iter__": "Iterates over the contained items.",
    "__enter__": "Enters the context manager.",
    "__exit__": "Exits the context manager and cleans up resources.",
    "__eq__": "Compares this value with another for equality.",
    "__hash__": "Returns a hash value for this object.",
    "__call__": "Calls the object as a function.",
    "__getitem__": "Reads an item by key or index.",
    "__setitem__": "Stores an item by key or index.",
    "main": "Runs the command-line entry point.",
}


# ---------------------------------------------------------------------------
# AST extraction + heuristic summaries
# ---------------------------------------------------------------------------

def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-") or "item"


def _ann(node) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _decorator_names(node) -> list[str]:
    out = []
    for d in getattr(node, "decorator_list", []) or []:
        try:
            out.append(ast.unparse(d))
        except Exception:
            pass
    return out


def _base_names(node) -> list[str]:
    out = []
    for b in getattr(node, "bases", []) or []:
        try:
            out.append(ast.unparse(b))
        except Exception:
            pass
    return out


def _humanize(name: str) -> str:
    if name in SPECIAL_NAMES:
        return SPECIAL_NAMES[name]
    clean = name.strip("_")
    for prefix, verb in PREFIX_VERBS:
        if clean.startswith(prefix):
            rest = clean[len(prefix):].replace("_", " ").strip()
            if rest:
                text = verb + rest + "."
                return text[0].upper() + text[1:]
            return verb.rstrip() + "."
    if clean in ("get", "fetch"):
        return "Gets a value."
    if clean in ("set", "update"):
        return "Sets a value."
    if clean in ("put", "store"):
        return "Stores a value."
    if clean in ("close", "shutdown"):
        return "Closes the resource."
    if clean in ("run", "execute"):
        return "Runs the operation."
    if clean in ("build", "create", "make"):
        return "Creates a value."
    if clean in ("parse", "load", "loads"):
        return "Parses input into a structured value."
    if clean in ("dump", "dumps", "serialize"):
        return "Serializes the value."
    if clean in ("validate", "verify"):
        return "Validates the value."
    if clean in ("reset", "clear"):
        return "Clears the state."
    if clean in ("start", "begin"):
        return "Starts the operation."
    if clean in ("stop", "end"):
        return "Stops the operation."
    words = clean.replace("_", " ").strip()
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", words).lower()
    if not words:
        return "Implements the operation."
    return f"Implements {words}."


def _params_of(node) -> list[dict]:
    a = node.args
    out: list[dict] = []
    pos = list(a.posonlyargs) + list(a.args)
    defaults = list(a.defaults)
    pad = len(pos) - len(defaults)
    for i, arg in enumerate(pos):
        default = defaults[i - pad] if i >= pad else None
        out.append({
            "name": arg.arg,
            "annotation": _ann(arg.annotation),
            "default": _ann(default) if default is not None else "",
            "kind": "positional",
        })
    if a.vararg is not None:
        out.append({"name": "*" + a.vararg.arg, "annotation": _ann(a.vararg.annotation),
                    "default": "", "kind": "vararg"})
    kw_defaults = list(a.kw_defaults)
    for arg, default in zip(a.kwonlyargs, kw_defaults):
        out.append({
            "name": arg.arg,
            "annotation": _ann(arg.annotation),
            "default": _ann(default) if default is not None else "",
            "kind": "keyword-only",
        })
    if a.kwarg is not None:
        out.append({"name": "**" + a.kwarg.arg, "annotation": _ann(a.kwarg.annotation),
                    "default": "", "kind": "kwarg"})
    return out


def _param_text(params: list[dict]) -> str:
    parts = []
    for p in params:
        s = p["name"]
        if p.get("annotation"):
            s += f": {p['annotation']}"
        if p.get("default"):
            s += f" = {p['default']}"
        parts.append(s)
    return ", ".join(parts)


def infer_function_summary(node, kind: str = "function") -> str:
    name = node.name
    params = _params_of(node)
    returns = _ann(getattr(node, "returns", None))
    decos = _decorator_names(node)
    base = _humanize(name)
    if "property" in decos:
        base = f"Property: {base[0].lower() + base[1:]}" if base else "Property."
    elif "staticmethod" in decos:
        base = "Static method: " + base
    elif "classmethod" in decos:
        base = "Class method: " + base
    parts = [base]
    display = [p["name"] for p in params if p["name"] not in ("self", "cls")]
    typed = []
    for p in params:
        if p["name"] in ("self", "cls"):
            continue
        item = p["name"]
        if p.get("annotation"):
            item += f" ({p['annotation']})"
        if p.get("default"):
            item += f" = {p['default']}"
        typed.append(item)
    if typed:
        parts.append("Parameters: " + ", ".join(typed) + ".")
    if returns:
        parts.append(f"Returns {returns}.")
    if not typed and not returns:
        parts = [base]
    return " ".join(parts)


def _class_fields(node) -> tuple[list[dict], list[dict]]:
    fields: list[dict] = []
    attrs: list[dict] = []
    for stmt in node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            fields.append({
                "name": stmt.target.id,
                "type": _ann(stmt.annotation),
                "default": _ann(stmt.value) if stmt.value is not None else "",
                "lineno": stmt.lineno,
            })
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("__"):
                    attrs.append({
                        "name": target.id,
                        "type": "",
                        "default": _ann(stmt.value),
                        "lineno": stmt.lineno,
                    })
        elif isinstance(stmt, ast.ClassDef) and not stmt.name.startswith("_"):
            pass
    return fields, attrs


def infer_class_summary(node, bases: list[str], fields: list[dict],
                        attrs: list[dict], methods: list[dict]) -> str:
    decos = _decorator_names(node)
    base_names = [b for b in bases if b not in ("object",)]
    is_enum = bool(
        any("enum" in d.lower() for d in decos)
        or any("enum" in b.lower() for b in base_names))
    if fields:
        shown = [f"{f['name']}" + (f" ({f['type']})" if f.get("type") else "") +
                 (f" = {f['default']}" if f.get("default") else "")
                 for f in fields[:10]]
        more = f" and {len(fields) - 10} more" if len(fields) > 10 else ""
        base = f"Data container with {len(fields)} field(s): " + ", ".join(shown) + more + "."
    elif attrs and is_enum:
        names = [a["name"] for a in attrs[:12]]
        base = "Enumeration with members: " + ", ".join(names) + "."
    elif any(b.split(".")[-1].endswith(("Error", "Exception", "Warning"))
             for b in base_names):
        base = ("Exception type derived from " + ", ".join(base_names) + ".")
    else:
        base = f"Class {node.name}"
        if base_names:
            base += " extending " + ", ".join(base_names)
        pub_methods = [m["name"] for m in methods
                       if not m["name"].startswith("_") or m["name"] == "__init__"]
        if pub_methods:
            shown = ", ".join(pub_methods[:10])
            if len(pub_methods) > 10:
                shown += f", and {len(pub_methods) - 10} more"
            base += f"; defines {len(methods)} method(s): {shown}"
        base += "."
    if attrs and not (is_enum and not fields):
        names = [a["name"] for a in attrs[:6] if not a["name"].startswith("_")]
        if names:
            base += " Also defines class attribute(s): " + ", ".join(names) + "."
    return base


def _function_entry(node, parent_id: str, kind: str) -> dict:
    name = node.name
    params = _params_of(node)
    returns = _ann(getattr(node, "returns", None))
    doc = (ast.get_docstring(node) or "").strip()
    summary = doc.splitlines()[0].strip() if doc else infer_function_summary(node, kind)
    decos = _decorator_names(node)
    sig_args = _param_text(params)
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    sig = f"{prefix} {name}({sig_args})" + (f" -> {returns}" if returns else "")
    return {
        "kind": kind,
        "name": name,
        "id": f"{parent_id}.{name}" if parent_id else name,
        "qualname": f"{parent_id}.{name}" if parent_id else name,
        "signature": sig,
        "parameters": params,
        "returns": returns,
        "doc": doc,
        "summary": summary,
        "generated": not bool(doc),
        "decorators": decos,
        "async": isinstance(node, ast.AsyncFunctionDef),
        "lineno": getattr(node, "lineno", 0),
        "end_lineno": getattr(node, "end_lineno", getattr(node, "lineno", 0)),
        "public": (not name.startswith("_")) or name == "__init__",
    }


def _class_entry(node, module_name: str) -> dict:
    bases = _base_names(node)
    fields, attrs = _class_fields(node)
    methods: list[dict] = []
    for stmt in node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods.append(_function_entry(stmt, f"{module_name}.{node.name}", "method"))
    doc = (ast.get_docstring(node) or "").strip()
    summary = doc.splitlines()[0].strip() if doc else infer_class_summary(
        node, bases, fields, attrs, methods)
    decos = _decorator_names(node)
    bases_txt = f"({', '.join(bases)})" if bases else ""
    return {
        "kind": "class",
        "name": node.name,
        "id": f"{module_name}.{node.name}",
        "qualname": f"{module_name}.{node.name}",
        "signature": f"class {node.name}{bases_txt}",
        "bases": bases,
        "decorators": decos,
        "doc": doc,
        "summary": summary,
        "generated": not bool(doc),
        "fields": fields,
        "attributes": attrs,
        "methods": methods,
        "lineno": getattr(node, "lineno", 0),
        "end_lineno": getattr(node, "end_lineno", getattr(node, "lineno", 0)),
        "public": not node.name.startswith("_"),
    }


def parse_module(repo: Path, path: Path, package: str = DEFAULT_PACKAGE) -> dict:
    rel = path.relative_to(repo).as_posix()
    source = path.read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines()
    module_name = rel[:-3].replace("/", ".") if rel.endswith(".py") else rel
    entry = {
        "path": rel,
        "module": module_name,
        "name": path.name,
        "package": path.parent.relative_to(repo).as_posix(),
        "lines": len(lines),
        "chars": len(source),
        "doc": "",
        "summary": "",
        "generated": True,
        "classes": [],
        "functions": [],
        "constants": [],
        "parse_error": "",
        "imports": [],
        "source": source,
        "module_id": "mod-" + slugify(rel),
    }
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        entry["parse_error"] = f"SyntaxError: {exc.msg} (line {exc.lineno})"
        entry["summary"] = f"Module {rel} could not be parsed: {exc.msg}."
        return entry
    mod_doc = (ast.get_docstring(tree) or "").strip()
    entry["doc"] = mod_doc
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            try:
                entry["imports"].append(ast.unparse(stmt))
            except Exception:
                pass
        elif isinstance(stmt, ast.ClassDef):
            entry["classes"].append(_class_entry(stmt, module_name))
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            entry["functions"].append(_function_entry(stmt, module_name, "function"))
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            value = stmt.value
            for target in targets:
                if isinstance(target, ast.Name):
                    nm = target.id
                    if nm.isupper() or (not nm.startswith("_") and isinstance(
                            value, (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set))):
                        text = _ann(value)
                        if len(text) > 160:
                            text = text[:157] + "..."
                        entry["constants"].append({
                            "name": nm, "value": text, "lineno": stmt.lineno,
                            "annotation": _ann(getattr(stmt, "annotation", None)),
                        })
    if not mod_doc:
        cls_names = [c["name"] for c in entry["classes"] if c["public"]]
        fn_names = [f["name"] for f in entry["functions"] if f["public"]]
        parts = []
        if cls_names:
            shown = ", ".join(cls_names[:8]) + ("..." if len(cls_names) > 8 else "")
            parts.append(f"{len(cls_names)} class(es): {shown}")
        if fn_names:
            shown = ", ".join(fn_names[:8]) + ("..." if len(fn_names) > 8 else "")
            parts.append(f"{len(fn_names)} function(s): {shown}")
        suffix = ("; ".join(parts)) if parts else "no public definitions"
        entry["summary"] = f"Module {module_name} ({len(lines)} lines) exposes {suffix}."
        entry["generated"] = True
    else:
        entry["summary"] = mod_doc.splitlines()[0].strip()
        entry["generated"] = False
    return entry


def analyze_repo(repo: Path | str = DEFAULT_REPO, package: str = DEFAULT_PACKAGE,
                 title: str = "Codebase Documentation") -> dict:
    repo = Path(repo)
    t0 = time.time()
    pkg_dir = repo / package
    if not pkg_dir.exists():
        # allow passing a package directory directly
        if (repo / "__init__.py").exists() or any(repo.glob("*.py")):
            pkg_dir = repo
            package = repo.name
        else:
            raise FileNotFoundError(f"package directory not found: {pkg_dir}")
    files = sorted(p for p in pkg_dir.rglob("*.py") if "__pycache__" not in p.parts)
    modules = [parse_module(repo, p, package) for p in files]
    all_classes = sum(len(m["classes"]) for m in modules)
    all_functions = sum(len(m["functions"]) + sum(len(c["methods"]) for c in m["classes"])
                        for m in modules)
    total_methods = sum(len(c["methods"]) for m in modules for c in m["classes"])
    total_functions = all_functions - total_methods
    items = []
    for m in modules:
        items.append(m)
        items.extend(m["classes"])
        items.extend(m["functions"])
        for c in m["classes"]:
            items.extend(c["methods"])
    documented = sum(1 for it in items if not it.get("generated"))
    generated = sum(1 for it in items if it.get("generated"))
    lines = sum(m["lines"] for m in modules)
    stats = {
        "modules": len(modules),
        "classes": all_classes,
        "functions": total_functions,
        "methods": total_methods,
        "total_items": len(items),
        "documented": documented,
        "generated": generated,
        "coverage_pct": round(100.0 * documented / max(1, len(items)), 1),
        "lines": lines,
        "elapsed_s": round(time.time() - t0, 3),
    }
    search_index = []
    for m in modules:
        search_index.append({
            "module": m["path"], "module_id": m["module_id"], "anchor": "",
            "kind": "module", "name": m["name"], "text": (m["summary"] + " " + m["doc"])[:400],
        })
        for c in m["classes"]:
            search_index.append({
                "module": m["path"], "module_id": m["module_id"],
                "anchor": "sym-" + slugify(c["id"]), "kind": "class", "name": c["name"],
                "text": (c["summary"] + " " + c["doc"])[:400],
            })
            for meth in c["methods"]:
                if not meth["public"]:
                    continue
                search_index.append({
                    "module": m["path"], "module_id": m["module_id"],
                    "anchor": "sym-" + slugify(meth["id"]), "kind": "method",
                    "name": f"{c['name']}.{meth['name']}",
                    "text": (meth["summary"] + " " + meth["doc"])[:400],
                })
        for fn in m["functions"]:
            if not fn["public"]:
                continue
            search_index.append({
                "module": m["path"], "module_id": m["module_id"],
                "anchor": "sym-" + slugify(fn["id"]), "kind": "function", "name": fn["name"],
                "text": (fn["summary"] + " " + fn["doc"])[:400],
            })
    stats["elapsed_s"] = round(time.time() - t0, 3)
    return {
        "meta": {
            "title": title,
            "package": package,
            "repo": str(repo),
            "package_dir": str(pkg_dir),
            "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "generator": "tools/docs_builder.py",
            "version": 1,
        },
        "stats": stats,
        "modules": modules,
        "search_index": search_index,
    }


# ---------------------------------------------------------------------------
# Syntax-highlighted source renderers
# ---------------------------------------------------------------------------

def _highlight_lines(source: str) -> list[list[tuple[str | None, str]]]:
    lines = source.splitlines()
    if not lines:
        return []
    kinds: list[list[str | None]] = [[None] * len(line) for line in lines]
    for ln, col, length, kind in gh.python_spans(source):
        if 0 <= ln < len(lines):
            for i in range(col, min(len(lines[ln]), col + length)):
                kinds[ln][i] = kind
    out: list[list[tuple[str | None, str]]] = []
    for line, kline in zip(lines, kinds):
        segs: list[tuple[str | None, str]] = []
        if not line:
            out.append([(None, "")])
            continue
        cur_kind = kline[0]
        buf = [line[0]]
        for ch, k in zip(line[1:], kline[1:]):
            if k != cur_kind:
                segs.append((cur_kind, "".join(buf)))
                cur_kind = k
                buf = [ch]
            else:
                buf.append(ch)
        segs.append((cur_kind, "".join(buf)))
        out.append(segs)
    return out


_TOK_COLORS = {
    "keyword": "#569cd6", "string": "#ce9178", "comment": "#6a9955",
    "number": "#b5cea8", "defname": "#dcdcaa", "classname": "#4ec9b0",
    "builtin": "#4ec9b0", "decorator": "#dcdcaa", "self": "#9cdcfe",
}


def source_html_html(source: str, start_line: int = 1) -> str:
    """HTML (static site) source listing with line numbers and token spans."""
    rows = []
    for idx, segs in enumerate(_highlight_lines(source)):
        ln = start_line + idx
        parts = []
        for kind, text in segs:
            esc = html.escape(text) if text else "&nbsp;"
            if kind:
                parts.append(f'<span class="tok-{kind}">{esc}</span>')
            else:
                parts.append(esc)
        rows.append(f'<span class="line"><span class="ln">{ln}</span>'
                    f'<span class="lc">{"".join(parts)}</span></span>')
    return '<pre class="code"><span class="code-lines">' + "\n".join(rows) + "</span></pre>"


def source_html_qt(source: str, start_line: int = 1, max_lines: int | None = None,
                   palette: dict | None = None) -> str:
    """HTML fragment for QTextBrowser (inline colours, line numbers)."""
    pal = palette or _qt_palette("dark")
    tok = pal["tok"]
    rows = []
    highlighted = _highlight_lines(source)
    for idx, segs in enumerate(highlighted):
        if max_lines is not None and idx >= max_lines:
            rows.append(f'<span style="color:{pal["line"]};font-family:Consolas;">'
                        f'... {len(highlighted) - max_lines} more line(s)</span>')
            break
        ln = start_line + idx
        parts = []
        for kind, text in segs:
            esc = html.escape(text) if text else "&nbsp;"
            color = tok.get(kind or "")
            if color:
                parts.append(f'<span style="color:{color};">{esc}</span>')
            else:
                parts.append(esc)
        rows.append(f'<span style="color:{pal["line"]};">{ln:>4}  </span>{"".join(parts)}')
    return (f'<pre style="font-family:Consolas,monospace; font-size:9pt; color:{pal["text"]}; '
            f'background-color:{pal["codebg"]}; padding:8px;">' + "\n".join(rows) + "</pre>")


# ---------------------------------------------------------------------------
# Static website (self-contained index.html)
# ---------------------------------------------------------------------------

def _symbol_anchor(sym_id: str) -> str:
    return "sym-" + slugify(sym_id)


def _doc_paragraphs_html(text: str) -> str:
    if not text:
        return ""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return "".join(f"<p>{html.escape(p).replace(chr(10), '<br>')}</p>" for p in paras)


def _badge(gen: bool) -> str:
    if gen:
        return '<span class="badge badge-auto">AUTO-GENERATED</span>'
    return '<span class="badge badge-src">DOCSTRING</span>'


def _params_table_html(params: list[dict]) -> str:
    if not params:
        return ""
    rows = []
    for p in params:
        rows.append(
            "<tr><td><code>{}</code></td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                html.escape(p["name"]), html.escape(p.get("annotation") or "—"),
                html.escape(p.get("default") or "—"), html.escape(p.get("kind") or "")))
    return ("<table class=\"params\"><thead><tr><th>Parameter</th><th>Type</th>"
            "<th>Default</th><th>Kind</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def _fields_table_html(fields: list[dict], attrs: list[dict] | None = None) -> str:
    rows = []
    for f in fields:
        rows.append("<tr><td><code>{}</code></td><td><code>{}</code></td><td><code>{}</code></td></tr>".format(
            html.escape(f["name"]), html.escape(f.get("type") or "—"),
            html.escape(f.get("default") or "—")))
    for a in attrs or []:
        if a["name"].startswith("_"):
            continue
        rows.append("<tr><td><code>{}</code></td><td><code>—</code></td><td><code>{}</code></td></tr>".format(
            html.escape(a["name"]), html.escape((a.get("default") or "")[:80])))
    if not rows:
        return ""
    return ("<table class=\"params\"><thead><tr><th>Field / attribute</th><th>Type</th>"
            "<th>Default</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def _function_fragment_html(fn: dict, lines: list[str], level: int = 3) -> str:
    src = "\n".join(lines[max(0, fn["lineno"] - 1): fn["end_lineno"]]) if lines else ""
    htag = f"h{level}"
    frag = [
        f'<div class="symbol" id="{_symbol_anchor(fn["id"])}" data-line="{fn["lineno"]}">',
        f'<div class="sym-head"><{htag}><code class="sig">{html.escape(fn["signature"])}</code>'
        f'</{htag}> {_badge(fn["generated"])} <span class="line-ref">line {fn["lineno"]}</span></div>',
        f'<div class="doc">{_doc_paragraphs_html(fn.get("doc") or fn["summary"])}</div>',
    ]
    if fn.get("generated"):
        frag.append(f'<p class="inferred">{html.escape(fn["summary"])}</p>')
    if fn.get("parameters"):
        frag.append(_params_table_html(fn["parameters"]))
    if fn.get("returns"):
        frag.append(f'<p class="returns"><strong>Returns:</strong> <code>{html.escape(fn["returns"])}</code></p>')
    if src.strip():
        frag.append('<details class="src"><summary>Source excerpt</summary>' +
                    source_html_html(src, fn["lineno"]) + "</details>")
    frag.append("</div>")
    return "".join(frag)


def module_fragment_html(mod: dict) -> str:
    lines = mod["source"].splitlines()
    out = [
        f'<section class="doc-module" id="{mod["module_id"]}" data-path="{html.escape(mod["path"])}">',
        f'<div class="crumb">{html.escape(mod["path"])}</div>',
        f'<h1>{html.escape(mod["name"])}</h1>',
        f'<div class="module-path">{html.escape(mod["module"])}</div>',
        '<div class="module-meta">'
        f'<span class="pill">{mod["lines"]} lines</span>'
        f'<span class="pill">{len(mod["classes"])} classes</span>'
        f'<span class="pill">{len(mod["functions"])} functions</span>'
        f'{_badge(mod["generated"])}</div>',
        f'<p class="summary">{html.escape(mod["summary"])}</p>',
    ]
    if mod["doc"] and mod["doc"].strip() != mod["summary"]:
        out.append(f'<div class="doc">{_doc_paragraphs_html(mod["doc"])}</div>')
    if mod["parse_error"]:
        out.append(f'<p class="inferred">Parse problem: {html.escape(mod["parse_error"])}</p>')
    if mod["constants"]:
        out.append('<h2>Constants</h2><table class="params"><thead><tr><th>Name</th>'
                   '<th>Value</th><th>Line</th></tr></thead><tbody>' + "".join(
                       f'<tr><td><code>{html.escape(c["name"])}</code></td>'
                       f'<td><code>{html.escape(c["value"])}</code></td>'
                       f'<td>{c["lineno"]}</td></tr>' for c in mod["constants"]) +
                   "</tbody></table>")
    for cls in mod["classes"]:
        out.append(f'<div class="symbol class-card" id="{_symbol_anchor(cls["id"])}" '
                   f'data-line="{cls["lineno"]}">')
        out.append(f'<div class="sym-head"><h2><code class="sig">{html.escape(cls["signature"])}</code></h2> '
                   f'{_badge(cls["generated"])} <span class="line-ref">line {cls["lineno"]}</span></div>')
        out.append(f'<div class="doc">{_doc_paragraphs_html(cls.get("doc") or cls["summary"])}</div>')
        if cls.get("generated"):
            out.append(f'<p class="inferred">{html.escape(cls["summary"])}</p>')
        if cls.get("decorators"):
            out.append('<p class="small">Decorators: ' + ", ".join(
                f'<code>{html.escape(d)}</code>' for d in cls["decorators"]) + "</p>")
        if cls.get("fields") or cls.get("attributes"):
            out.append(_fields_table_html(cls.get("fields") or [], cls.get("attributes")))
        for meth in cls.get("methods", []):
            out.append(_function_fragment_html(meth, lines, level=4))
        out.append("</div>")
    if mod["functions"]:
        out.append('<h2>Functions</h2>')
        for fn in mod["functions"]:
            out.append(_function_fragment_html(fn, lines, level=3))
    out.append('<details class="src module-src" open><summary>Module source · '
               f'{html.escape(mod["path"])}</summary>{source_html_html(mod["source"])}</details>')
    out.append("</section>")
    return "\n".join(out)


_STATIC_CSS = """
:root { --bg:#1e1e1e; --panel:#252526; --panel2:#181818; --border:#2d2d2d;
  --text:#d4d4d4; --muted:#9d9d9d; --accent:#007acc; --accent2:#3794ff;
  --keyword:#569cd6; --string:#ce9178; --comment:#6a9955; --num:#b5cea8;
  --defname:#dcdcaa; --classname:#4ec9b0; --self:#9cdcfe; }
* { box-sizing: border-box; }
html, body { margin:0; padding:0; background:var(--bg); color:var(--text);
  font-family:"Segoe UI",system-ui,-apple-system,sans-serif; font-size:14px; }
a { color:var(--accent2); text-decoration:none; }
a:hover { text-decoration:underline; }
.layout { display:flex; min-height:100vh; }
aside { width:310px; flex:0 0 310px; background:var(--panel2);
  border-right:1px solid var(--border); position:sticky; top:0; height:100vh;
  display:flex; flex-direction:column; }
.side-head { padding:16px 16px 10px; border-bottom:1px solid var(--border); }
.side-title { font-size:15px; font-weight:600; color:#fff; letter-spacing:.2px; }
.side-sub { color:var(--muted); font-size:12px; margin-top:3px; }
.search-wrap { padding:12px 14px; border-bottom:1px solid var(--border); }
#search { width:100%; background:#3c3c3c; color:#fff; border:1px solid #3c3c3c;
  border-radius:5px; padding:7px 10px; font-size:13px; outline:none; }
#search:focus { border-color:var(--accent); }
.nav { overflow:auto; padding:8px 8px 24px; flex:1; }
.nav details { margin:2px 0; }
.nav summary { cursor:pointer; color:#c8c8c8; padding:4px 6px; font-weight:600;
  font-size:12.5px; list-style:none; }
.nav summary::before { content:"▸ "; color:#7a7a7a; }
.nav details[open] > summary::before { content:"▾ "; }
.nav a.item { display:block; padding:4px 10px 4px 20px; color:#c5c5c5; font-size:12.5px;
  border-radius:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.nav a.item:hover { background:#2a2d2e; color:#fff; text-decoration:none; }
.nav a.item.active { background:#094771; color:#fff; }
main { flex:1; min-width:0; height:100vh; overflow:auto; padding:32px 42px 80px; }
.home-hero { max-width:960px; }
.home-hero h1 { font-size:34px; font-weight:600; margin:4px 0 8px; color:#fff; }
.home-hero .lead { color:#c9c9c9; font-size:15px; max-width:760px; line-height:1.55; }
.stats { display:flex; flex-wrap:wrap; gap:10px; margin:22px 0 26px; }
.stat { background:var(--panel); border:1px solid var(--border); border-radius:8px;
  padding:12px 16px; min-width:130px; }
.stat b { display:block; font-size:22px; color:#fff; font-weight:600; }
.stat span { color:var(--muted); font-size:12px; }
.cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(280px,1fr)); gap:12px; }
.card { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:14px; }
.card a { color:#fff; font-weight:600; }
.card .p { color:var(--muted); font-family:Consolas,monospace; font-size:11.5px; margin-top:4px; }
.card p { color:#bdbdbd; font-size:12.5px; margin:8px 0 0; line-height:1.4; }
.doc-module { display:none; max-width:1040px; }
.doc-module.active { display:block; }
#home.active { display:block; }
#results { display:none; max-width:1040px; }
#results.active { display:block; }
.crumb { font-family:Consolas,monospace; color:#569cd6; font-size:12.5px; margin-bottom:6px; }
.doc-module h1 { font-size:30px; color:#fff; margin:0 0 4px; font-weight:600; }
.module-path { font-family:Consolas,monospace; color:var(--muted); font-size:13px; }
.module-meta { display:flex; flex-wrap:wrap; gap:8px; margin:14px 0; }
.pill { background:var(--panel); border:1px solid var(--border); border-radius:12px;
  padding:3px 10px; font-size:11.5px; color:#c5c5c5; }
.badge { border-radius:10px; padding:2px 8px; font-size:10.5px; font-weight:700;
  letter-spacing:.3px; vertical-align:middle; }
.badge-auto { background:#3a341d; color:#e2c56b; border:1px solid #665425; }
.badge-src { background:#173a2d; color:#7fd6b0; border:1px solid #285c49; }
.summary { font-size:15px; color:#e3e3e3; line-height:1.55; margin:14px 0; }
.doc p { color:#c9c9c9; line-height:1.55; margin:8px 0; }
.inferred { color:#d7c27a; background:#2b2718; border-left:3px solid #8a7430;
  padding:7px 10px; margin:8px 0; border-radius:0 4px 4px 0; font-size:13px; }
.doc-module h2, .doc-module h3, .doc-module h4 { color:#fff; font-weight:600; }
.doc-module > h2 { font-size:20px; margin-top:32px; border-bottom:1px solid var(--border);
  padding-bottom:6px; }
.symbol { background:var(--panel); border:1px solid var(--border); border-radius:8px;
  padding:14px 16px; margin:12px 0; }
.symbol .symbol { background:#202020; margin:10px 0; }
.sym-head { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:8px; }
.sym-head h2, .sym-head h3, .sym-head h4 { margin:0; font-size:16px; }
.sig { font-family:Consolas,monospace; font-size:13px; color:#dcdcaa; word-break:break-word; }
.line-ref { color:#858585; font-size:11.5px; font-family:Consolas,monospace; margin-left:auto; }
code { font-family:Consolas,monospace; color:#ce9178; }
table.params { width:100%; border-collapse:collapse; margin:10px 0; font-size:12.5px; }
table.params th { text-align:left; color:#9d9d9d; font-weight:600; border-bottom:1px solid var(--border);
  padding:5px 8px; }
table.params td { border-bottom:1px solid #2a2a2a; padding:5px 8px; vertical-align:top; }
details.src { margin-top:10px; }
details.src > summary { cursor:pointer; color:#9d9d9d; font-size:12.5px; padding:4px 0; }
pre.code { background:#1b1b1b; border:1px solid var(--border); border-radius:6px;
  overflow:auto; padding:10px 0; margin:10px 0; font-family:Consolas,monospace;
  font-size:12.5px; line-height:1.45; color:#d4d4d4; }
.code-lines { display:block; min-width:max-content; }
.line { display:block; padding:0 14px; }
.line:hover { background:#232323; }
.ln { color:#6e7681; display:inline-block; width:3.6em; text-align:right;
  padding-right:1.2em; user-select:none; }
.lc { white-space:pre; }
.tok-keyword { color:var(--keyword); } .tok-string { color:var(--string); }
.tok-comment { color:var(--comment); font-style:italic; } .tok-number { color:var(--num); }
.tok-defname { color:var(--defname); } .tok-classname { color:var(--classname); }
.tok-builtin { color:var(--classname); } .tok-decorator { color:var(--defname); }
.tok-self { color:var(--self); font-style:italic; }
.results-head { font-size:20px; color:#fff; margin:0 0 14px; font-weight:600; }
.result { display:block; background:var(--panel); border:1px solid var(--border);
  border-radius:8px; padding:11px 14px; margin:8px 0; }
.result .kind { font-size:10.5px; text-transform:uppercase; color:#7dd3fc; margin-right:8px; }
.result .name { color:#fff; font-weight:600; }
.result .path { color:var(--muted); font-family:Consolas,monospace; font-size:11.5px; }
.result .snip { color:#bdbdbd; font-size:12.5px; margin-top:4px; }
.empty { color:var(--muted); padding:20px 0; }
@media (max-width: 900px) {
  aside { width:220px; flex-basis:220px; } main { padding:22px 20px 60px; }
}
"""

_STATIC_JS = """
const HOME = document.getElementById('home');
const RESULTS = document.getElementById('results');
const MODULES = Array.from(document.querySelectorAll('.doc-module'));
function clearActive() {
  HOME.classList.remove('active'); RESULTS.classList.remove('active');
  MODULES.forEach(m => m.classList.remove('active'));
  document.querySelectorAll('.nav a.item').forEach(a => a.classList.remove('active'));
}
function showHome() {
  clearActive(); HOME.classList.add('active');
  document.getElementById('search').value = ''; window.scrollTo(0,0);
}
function showModule(id, anchor) {
  clearActive();
  const el = document.getElementById(id);
  if (!el) { showHome(); return; }
  el.classList.add('active');
  const link = document.querySelector('.nav a.item[data-target="' + id + '"]');
  if (link) link.classList.add('active');
  document.querySelector('main').scrollTop = 0;
  if (anchor) {
    const target = document.getElementById(anchor);
    if (target) target.scrollIntoView({block:'start'});
  }
  history.replaceState(null, '', '#' + id + (anchor ? '|' + anchor : ''));
}
function runSearch(q) {
  q = (q || '').trim().toLowerCase();
  if (!q) { showHome(); return; }
  clearActive(); RESULTS.classList.add('active');
  const words = q.split(/\\s+/);
  const hits = (window.DOC_SEARCH || []).filter(item => {
    const hay = (item.name + ' ' + item.module + ' ' + item.kind + ' ' + item.text).toLowerCase();
    return words.every(w => hay.includes(w));
  }).slice(0, 120);
  const head = document.getElementById('results-head');
  head.textContent = hits.length + ' result(s) for "' + q + '"';
  const list = document.getElementById('results-list');
  list.innerHTML = '';
  if (!hits.length) {
    list.innerHTML = '<div class="empty">No matching modules, classes, or functions.</div>';
    return;
  }
  hits.forEach(h => {
    const a = document.createElement('a');
    a.className = 'result'; a.href = '#' + h.module_id + (h.anchor ? '|' + h.anchor : '');
    a.innerHTML = '<span class="kind">' + h.kind + '</span><span class="name">' +
      h.name.replace(/</g,'&lt;') + '</span> <span class="path">' + h.module + '</span>' +
      '<div class="snip">' + h.text.replace(/</g,'&lt;') + '</div>';
    a.addEventListener('click', ev => { ev.preventDefault(); showModule(h.module_id, h.anchor); });
    list.appendChild(a);
  });
}
document.getElementById('search').addEventListener('input', ev => runSearch(ev.target.value));
document.getElementById('home-link').addEventListener('click', ev => { ev.preventDefault(); showHome(); });
document.querySelectorAll('.nav a.item').forEach(a => {
  a.addEventListener('click', ev => { ev.preventDefault(); showModule(a.dataset.target); });
});
window.addEventListener('hashchange', () => { routeHash(); });
function routeHash() {
  const h = decodeURIComponent(location.hash.replace(/^#/, ''));
  if (!h) { showHome(); return; }
  const [id, anchor] = h.split('|');
  showModule(id, anchor);
}
routeHash();
"""


def render_site_html(data: dict) -> str:
    stats = data["stats"]
    meta = data["meta"]
    modules = data["modules"]
    # sidebar grouped by package folder
    groups: dict[str, list[dict]] = {}
    for mod in modules:
        groups.setdefault(mod["package"], []).append(mod)
    nav_parts = ['<a class="item" href="#" id="home-link">Overview</a>']
    for pkg in sorted(groups):
        label = pkg if pkg else "."
        nav_parts.append(f'<details open><summary>{html.escape(label)}</summary>')
        for mod in groups[pkg]:
            nav_parts.append(
                f'<a class="item" data-target="{mod["module_id"]}" href="#{mod["module_id"]}">'
                f'{html.escape(mod["name"])}</a>')
        nav_parts.append("</details>")
    cards = []
    for mod in modules:
        cards.append(
            f'<div class="card"><a href="#{mod["module_id"]}" data-target="{mod["module_id"]}">'
            f'{html.escape(mod["name"])}</a><div class="p">{html.escape(mod["module"])}</div>'
            f'<p>{html.escape(mod["summary"])}</p></div>')
    home = [
        '<section id="home" class="active">',
        '<div class="home-hero">',
        f'<h1>{html.escape(meta["title"])}</h1>',
        f'<p class="lead">Automatically generated from <code>{html.escape(meta["package"])}</code> '
        f'with <code>tools/docs_builder.py</code>. Source docstrings are preserved; missing '
        f'descriptions are synthesised from signatures, dataclass fields and method names and '
        f'marked <span class="badge badge-auto">AUTO-GENERATED</span>.</p>',
        '<div class="stats">',
        f'<div class="stat"><b>{stats["modules"]}</b><span>modules</span></div>',
        f'<div class="stat"><b>{stats["classes"]}</b><span>classes</span></div>',
        f'<div class="stat"><b>{stats["functions"] + stats["methods"]}</b><span>functions &amp; methods</span></div>',
        f'<div class="stat"><b>{stats["documented"]}</b><span>source docstrings</span></div>',
        f'<div class="stat"><b>{stats["generated"]}</b><span>auto-generated notes</span></div>',
        f'<div class="stat"><b>{stats["lines"]:,}</b><span>lines documented</span></div>',
        '</div></div>',
        '<h2 style="font-size:19px;color:#fff;margin:26px 0 10px;">Modules</h2>',
        '<div class="cards">' + "".join(cards) + '</div></section>',
    ]
    # clickable card links: the nav script only wires .nav a.item, so wire cards too
    sections = "\n".join(module_fragment_html(m) for m in modules)
    search_json = json.dumps(data["search_index"], ensure_ascii=False).replace("</", "<\\/")
    html_doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(meta["title"])}</title>
<style>{_STATIC_CSS}</style></head>
<body>
<div class="layout">
<aside>
 <div class="side-head"><div class="side-title">{html.escape(meta["title"])}</div>
  <div class="side-sub">{html.escape(meta["package"])} · generated {html.escape(meta["generated_at"])}</div></div>
 <div class="search-wrap"><input id="search" placeholder="Search modules, classes, functions…"
   autocomplete="off" spellcheck="false"></div>
 <nav class="nav">{''.join(nav_parts)}</nav>
</aside>
<main>
{''.join(home)}
<section id="results"><div class="results-head" id="results-head"></div>
 <div id="results-list"></div></section>
{sections}
</main>
</div>
<script>window.DOC_SEARCH = {search_json};</script>
<script>{_STATIC_JS}
document.querySelectorAll('.card a').forEach(a => {{
  a.addEventListener('click', ev => {{ ev.preventDefault(); showModule(a.dataset.target); }});
}});
</script>
</body></html>
"""
    return html_doc


# ---------------------------------------------------------------------------
# Markdown reference
# ---------------------------------------------------------------------------

def _md_escape(text: str) -> str:
    return text.replace("|", "\\|")


def _md_symbol(fn: dict, level: int = 4) -> list[str]:
    hashes = "#" * level
    out = [f"{hashes} `{fn['signature']}`", ""]
    out.append(f"*{ 'auto-generated' if fn['generated'] else 'source docstring' } · line {fn['lineno']}*")
    out.append("")
    doc = fn.get("doc") or ""
    if doc:
        out.append(doc)
        if fn.get("generated") and fn["summary"] not in doc:
            out.append("")
            out.append(f"> Auto-generated: {fn['summary']}")
    else:
        out.append(f"> Auto-generated: {fn['summary']}")
    out.append("")
    if fn.get("parameters"):
        out.append("| Parameter | Type | Default | Kind |")
        out.append("| --- | --- | --- | --- |")
        for p in fn["parameters"]:
            out.append(f"| `{_md_escape(p['name'])}` | `{_md_escape(p.get('annotation') or '—')}` | "
                       f"`{_md_escape(p.get('default') or '—')}` | {p.get('kind', '')} |")
        out.append("")
    if fn.get("returns"):
        out.append(f"**Returns:** `{fn['returns']}`")
        out.append("")
    return out


def render_api_markdown(data: dict) -> str:
    meta = data["meta"]
    stats = data["stats"]
    out = [
        f"# {meta['title']}",
        "",
        f"Generated **{meta['generated_at']}** by `{meta['generator']}` from "
        f"`{meta['package_dir']}`.",
        "",
        "## Summary",
        "",
        f"- Modules: **{stats['modules']}**",
        f"- Classes: **{stats['classes']}**",
        f"- Functions & methods: **{stats['functions'] + stats['methods']}** "
        f"({stats['functions']} functions, {stats['methods']} methods)",
        f"- Source docstrings: **{stats['documented']}** · auto-generated descriptions: **{stats['generated']}**",
        f"- Documented lines: **{stats['lines']:,}**",
        "",
        "Auto-generated descriptions are derived from signatures, dataclass fields, base classes "
        "and method names. Source docstrings are reproduced verbatim where present.",
        "",
        "## Table of contents",
        "",
    ]
    for mod in data["modules"]:
        anchor = re.sub(r"[^a-z0-9 _-]", "", mod["module"].lower()).strip().replace(" ", "-")
        out.append(f"- [`{mod['module']}`](#{anchor}) — {mod['summary']}")
    out.append("")
    for mod in data["modules"]:
        out += [
            "---",
            "",
            f"## `{mod['module']}`",
            "",
            f"`{mod['path']}` · {mod['lines']} lines · {len(mod['classes'])} classes · "
            f"{len(mod['functions'])} functions · "
            f"{'auto-generated' if mod['generated'] else 'source docstring'}",
            "",
            mod["doc"] if mod["doc"] else f"> Auto-generated: {mod['summary']}",
            "",
        ]
        if mod["doc"] and mod["summary"] not in mod["doc"]:
            out += [f"> Summary: {mod['summary']}", ""]
        if mod["parse_error"]:
            out += [f"> Parse error: {mod['parse_error']}", ""]
        if mod["constants"]:
            out += ["### Constants", "", "| Name | Value | Line |", "| --- | --- | --- |"]
            for c in mod["constants"]:
                out.append(f"| `{_md_escape(c['name'])}` | `{_md_escape(c['value'])}` | {c['lineno']} |")
            out.append("")
        for cls in mod["classes"]:
            out += [
                f"### `{cls['signature']}`",
                "",
                f"*{'auto-generated' if cls['generated'] else 'source docstring'} · line {cls['lineno']}*",
                "",
            ]
            if cls["doc"]:
                out.append(cls["doc"])
                if cls["generated"] and cls["summary"] not in cls["doc"]:
                    out += ["", f"> Auto-generated: {cls['summary']}"]
            else:
                out.append(f"> Auto-generated: {cls['summary']}")
            out.append("")
            if cls.get("fields") or cls.get("attributes"):
                out += ["| Field / attribute | Type | Default |", "| --- | --- | --- |"]
                for f in cls.get("fields") or []:
                    out.append(f"| `{_md_escape(f['name'])}` | `{_md_escape(f.get('type') or '—')}` | "
                               f"`{_md_escape(f.get('default') or '—')}` |")
                for a in cls.get("attributes") or []:
                    if a["name"].startswith("_"):
                        continue
                    out.append(f"| `{_md_escape(a['name'])}` | — | "
                               f"`{_md_escape((a.get('default') or '')[:80])}` |")
                out.append("")
            for meth in cls.get("methods", []):
                out += _md_symbol(meth, level=4)
        for fn in mod["functions"]:
            out += _md_symbol(fn, level=3)
    return "\n".join(out).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Qt Documentation tab fragments
# ---------------------------------------------------------------------------

_QT_PALETTES = {
    "dark": {
        "bg": "#1e1e1e", "text": "#d4d4d4", "muted": "#9d9d9d", "accent": "#569cd6",
        "head": "#ffffff", "card": "#252526", "border": "#2d2d2d", "codebg": "#1b1b1b",
        "sig": "#dcdcaa", "auto": "#e2c56b", "src": "#7fd6b0", "doc": "#c9c9c9",
        "summary": "#e3e3e3", "line": "#6e7681", "error": "#f48771", "string": "#ce9178",
        "type": "#4ec9b0", "number": "#b5cea8", "pname": "#9cdcfe",
        "tok": {"keyword": "#569cd6", "string": "#ce9178", "comment": "#6a9955",
                "number": "#b5cea8", "defname": "#dcdcaa", "classname": "#4ec9b0",
                "builtin": "#4ec9b0", "decorator": "#dcdcaa", "self": "#9cdcfe"},
    },
    "light": {
        "bg": "#ffffff", "text": "#24292f", "muted": "#57606a", "accent": "#0550ae",
        "head": "#1f2328", "card": "#f6f8fa", "border": "#d0d7de", "codebg": "#f6f8fa",
        "sig": "#8250df", "auto": "#9a6700", "src": "#116329", "doc": "#24292f",
        "summary": "#24292f", "line": "#6e7781", "error": "#cf222e", "string": "#0a3069",
        "type": "#953800", "number": "#0550ae", "pname": "#0550ae",
        "tok": {"keyword": "#cf222e", "string": "#0a3069", "comment": "#6e7781",
                "number": "#0550ae", "defname": "#8250df", "classname": "#953800",
                "builtin": "#953800", "decorator": "#8250df", "self": "#0550ae"},
    },
    "contrast": {
        "bg": "#000000", "text": "#ffffff", "muted": "#e0e0e0", "accent": "#ffff00",
        "head": "#ffffff", "card": "#0a0a0a", "border": "#ffffff", "codebg": "#000000",
        "sig": "#ffff66", "auto": "#ffff00", "src": "#66ff99", "doc": "#ffffff",
        "summary": "#ffffff", "line": "#d0d0d0", "error": "#ff6600", "string": "#ffff66",
        "type": "#66ffff", "number": "#66ff99", "pname": "#66ffff",
        "tok": {"keyword": "#ffff00", "string": "#ffff66", "comment": "#c0c0c0",
                "number": "#66ff99", "defname": "#ffff66", "classname": "#66ffff",
                "builtin": "#66ffff", "decorator": "#ffff66", "self": "#66ffff"},
    },
}
_T = _QT_PALETTES["dark"]


def _qt_palette(theme: str | None = "dark") -> dict:
    return _QT_PALETTES.get(str(theme or "dark").lower(), _QT_PALETTES["dark"])


def _qt_pre(source: str, start_line: int = 1, max_lines: int | None = None,
            pal: dict | None = None) -> str:
    return source_html_qt(source, start_line=start_line, max_lines=max_lines, palette=pal)


def _qt_badge(gen: bool, pal: dict | None = None) -> str:
    pal = pal or _T
    if gen:
        return f'<span style="color:{pal["auto"]}; font-size:8pt; font-weight:600;">[AUTO-GENERATED]</span>'
    return f'<span style="color:{pal["src"]}; font-size:8pt; font-weight:600;">[DOCSTRING]</span>'


def _qt_doc(text: str, pal: dict | None = None) -> str:
    pal = pal or _T
    if not text:
        return ""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return "".join(
        f'<p style="color:{pal["doc"]}; line-height:140%; margin:6px 0;">'
        f'{html.escape(p).replace(chr(10), "<br>")}</p>' for p in paras)


def _qt_symbol_block(sym: dict, lines: list[str], level: int = 2, is_class: bool = False,
                     pal: dict | None = None) -> str:
    pal = pal or _T
    parts = [f'<div style="background:{pal["card"]}; border:1px solid {pal["border"]}; '
             f'border-radius:6px; padding:10px; margin:8px 0;">']
    title_size = "13pt" if level == 2 else "11pt"
    parts.append(
        f'<p style="margin:0 0 4px 0;"><span style="font-family:Consolas; color:{pal["sig"]}; '
        f'font-size:{title_size}; font-weight:600;">{html.escape(sym["signature"])}</span> '
        f'&nbsp;{_qt_badge(sym["generated"], pal)} '
        f'<span style="color:{pal["muted"]}; font-family:Consolas; font-size:8.5pt;">'
        f'line {sym["lineno"]}</span></p>')
    doc = sym.get("doc") or ""
    if doc:
        parts.append(_qt_doc(doc, pal))
        if sym.get("generated") and sym["summary"] not in doc:
            parts.append(f'<p style="color:{pal["auto"]}; margin:4px 0;">Auto-generated: '
                         f'{html.escape(sym["summary"])}</p>')
    else:
        parts.append(f'<p style="color:{pal["auto"]}; margin:4px 0;">Auto-generated: '
                     f'{html.escape(sym["summary"])}</p>')
    if is_class and (sym.get("fields") or sym.get("attributes")):
        rows = []
        for f in sym.get("fields") or []:
            rows.append(f'<tr><td><code style="color:{pal["string"]};">{html.escape(f["name"])}</code></td>'
                        f'<td><code style="color:{pal["type"]};">{html.escape(f.get("type") or "\u2014")}</code></td>'
                        f'<td><code style="color:{pal["number"]};">{html.escape(f.get("default") or "\u2014")}</code></td></tr>')
        for a in sym.get("attributes") or []:
            if a["name"].startswith("_"):
                continue
            rows.append(f'<tr><td><code style="color:{pal["string"]};">{html.escape(a["name"])}</code></td>'
                        f'<td>\u2014</td><td><code>{html.escape((a.get("default") or "")[:60])}</code></td></tr>')
        parts.append('<table cellspacing="4" cellpadding="2" style="margin:6px 0;">'
                     f'<tr><th align="left"><span style="color:{pal["muted"]};">Field</span></th>'
                     f'<th align="left"><span style="color:{pal["muted"]};">Type</span></th>'
                     f'<th align="left"><span style="color:{pal["muted"]};">Default</span></th></tr>'
                     + "".join(rows) + "</table>")
    if sym.get("parameters"):
        parts.append(f'<p style="color:{pal["muted"]}; margin:4px 0 0 0; font-size:9pt;">Parameters: '
                     + ", ".join(
                         f'<span style="font-family:Consolas; color:{pal["pname"]};">{html.escape(p["name"])}</span>'
                         + (f' <span style="color:{pal["type"]};">{html.escape(p["annotation"])}</span>' if p.get("annotation") else "")
                         + (f' <span style="color:{pal["number"]};">= {html.escape(p["default"])}</span>' if p.get("default") else "")
                         for p in sym["parameters"]) + "</p>")
    if sym.get("returns"):
        parts.append(f'<p style="color:{pal["muted"]}; margin:4px 0 0 0; font-size:9pt;">Returns: '
                     f'<span style="color:{pal["type"]}; font-family:Consolas;">{html.escape(sym["returns"])}</span></p>')
    if is_class:
        for meth in sym.get("methods", []):
            parts.append(_qt_symbol_block(meth, lines, level=3, pal=pal))
    else:
        src = "\n".join(lines[max(0, sym["lineno"] - 1): sym["end_lineno"]]) if lines else ""
        if src.strip():
            parts.append(f'<p style="color:{pal["muted"]}; margin:8px 0 2px 0; font-size:8.5pt;">Source excerpt</p>')
            parts.append(_qt_pre(src, sym["lineno"], max_lines=60, pal=pal))
    parts.append("</div>")
    return "".join(parts)


def render_qt_module_html(mod: dict, theme: str = "dark") -> str:
    pal = _qt_palette(theme)
    lines = mod["source"].splitlines()
    parts = [
        f'<div style="font-family:Segoe UI; color:{pal["text"]}; background:{pal["bg"]};">',
        f'<p style="font-family:Consolas; color:{pal["accent"]}; font-size:9pt; margin:0;">'
        f'{html.escape(mod["path"])}</p>',
        f'<h1 style="color:{pal["head"]}; font-size:17pt; margin:2px 0 0 0;">{html.escape(mod["name"])}</h1>',
        f'<p style="font-family:Consolas; color:{pal["muted"]}; font-size:9pt; margin:0 0 8px 0;">'
        f'{html.escape(mod["module"])}</p>',
        f'<p style="color:{pal["muted"]}; font-size:9pt; margin:0 0 8px 0;">'
        f'{mod["lines"]} lines &nbsp;·&nbsp; {len(mod["classes"])} classes &nbsp;·&nbsp; '
        f'{len(mod["functions"])} functions &nbsp;·&nbsp; {_qt_badge(mod["generated"], pal)}</p>',
        f'<p style="color:{pal["summary"]}; font-size:10.5pt; margin:6px 0;">{html.escape(mod["summary"])}</p>',
    ]
    if mod["doc"] and mod["doc"].strip() != mod["summary"]:
        parts.append(_qt_doc(mod["doc"], pal))
    if mod["parse_error"]:
        parts.append(f'<p style="color:{pal["error"]};">Parse problem: {html.escape(mod["parse_error"])}</p>')
    if mod["constants"]:
        parts.append(f'<h2 style="color:{pal["head"]}; font-size:12pt; margin:12px 0 4px 0;">Constants</h2>')
        parts.append(f'<p style="font-family:Consolas; font-size:9pt; color:{pal["doc"]};">' + "<br>".join(
            f'{html.escape(c["name"])} = {html.escape(c["value"])}'
            f' <span style="color:{pal["line"]};">(line {c["lineno"]})</span>'
            for c in mod["constants"]) + "</p>")
    if mod["classes"]:
        parts.append(f'<h2 style="color:{pal["head"]}; font-size:12pt; margin:14px 0 4px 0;">Classes</h2>')
        for cls in mod["classes"]:
            parts.append(_qt_symbol_block(cls, lines, level=2, is_class=True, pal=pal))
    if mod["functions"]:
        parts.append(f'<h2 style="color:{pal["head"]}; font-size:12pt; margin:14px 0 4px 0;">Functions</h2>')
        for fn in mod["functions"]:
            parts.append(_qt_symbol_block(fn, lines, level=2, pal=pal))
    parts.append(f'<h2 style="color:{pal["head"]}; font-size:12pt; margin:14px 0 4px 0;">Module source</h2>')
    parts.append(_qt_pre(mod["source"], pal=pal))
    parts.append("</div>")
    return "".join(parts)


def _find_symbol(mod: dict, symbol_id: str) -> tuple[dict | None, dict | None]:
    """Return (class_or_none, symbol) for a symbol id in a module."""
    for cls in mod["classes"]:
        if cls["id"] == symbol_id:
            return None, cls
        for meth in cls["methods"]:
            if meth["id"] == symbol_id:
                return cls, meth
    for fn in mod["functions"]:
        if fn["id"] == symbol_id:
            return None, fn
    return None, None


def render_qt_symbol_html(mod: dict, symbol_id: str, theme: str = "dark") -> str:
    pal = _qt_palette(theme)
    parent, sym = _find_symbol(mod, symbol_id)
    if sym is None:
        return render_qt_module_html(mod, theme=theme)
    lines = mod["source"].splitlines()
    parts = [
        f'<div style="font-family:Segoe UI; color:{pal["text"]}; background:{pal["bg"]};">',
        f'<p style="font-family:Consolas; color:{pal["accent"]}; font-size:9pt; margin:0;">'
        f'{html.escape(mod["path"])}'
        + (f' &nbsp;›&nbsp; {html.escape(parent["name"])}' if parent else "") + "</p>",
        f'<h1 style="color:{pal["head"]}; font-size:16pt; margin:2px 0 8px 0;">'
        f'{html.escape(parent["name"] + "." if parent else "")}{html.escape(sym["name"])}</h1>',
        _qt_symbol_block(sym, lines, level=2, is_class=sym["kind"] == "class", pal=pal),
    ]
    if parent is not None and sym["kind"] == "method" and parent.get("methods"):
        others = [m for m in parent["methods"] if m["id"] != symbol_id]
        if others:
            parts.append(f'<h2 style="color:{pal["head"]}; font-size:11pt; margin:12px 0 4px 0;">'
                         f'Other methods on {html.escape(parent["name"])}</h2>')
            parts.append(f'<p style="font-family:Consolas; font-size:9pt; line-height:150%;">' + "<br>".join(
                f'<span style="color:{pal["sig"]};">{html.escape(m["signature"])}</span> '
                f'<span style="color:{pal["muted"]};">{html.escape(m["summary"][:120])}</span>'
                for m in others) + "</p>")
    parts.append("</div>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

def build_docs(repo: Path | str = DEFAULT_REPO, out_dir: Path | str = DEFAULT_OUT,
               package: str = DEFAULT_PACKAGE, title: str | None = None,
               write_source: bool = True) -> dict:
    """Analyze ``repo`` and write docs_index.json, API_REFERENCE.md, index.html."""
    repo = Path(repo)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    title = title or f"{package} Codebase Documentation"
    t0 = time.time()
    data = analyze_repo(repo, package=package, title=title)
    # JSON keeps raw source so the GUI tab can show docs offline from any workspace
    json_data = json.loads(json.dumps(data))
    if not write_source:
        for m in json_data["modules"]:
            m["source"] = ""
    index_path = out / "docs_index.json"
    index_path.write_text(json.dumps(json_data, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "API_REFERENCE.md").write_text(render_api_markdown(data), encoding="utf-8")
    (out / "index.html").write_text(render_site_html(data), encoding="utf-8")
    summary = {
        "out_dir": str(out),
        "index_html": str(out / "index.html"),
        "api_reference": str(out / "API_REFERENCE.md"),
        "docs_index": str(index_path),
        "stats": data["stats"],
        "elapsed_s": round(time.time() - t0, 3),
    }
    return summary


def load_docs_index(out_dir: Path | str = DEFAULT_OUT) -> dict | None:
    p = Path(out_dir) / "docs_index.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def docs_need_refresh(repo: Path | str = DEFAULT_REPO, out_dir: Path | str = DEFAULT_OUT,
                      package: str = DEFAULT_PACKAGE) -> bool:
    """True if docs_index.json is missing or older than the package sources."""
    idx = Path(out_dir) / "docs_index.json"
    if not idx.exists():
        return True
    try:
        idx_m = idx.stat().st_mtime
    except OSError:
        return True
    pkg = Path(repo) / package
    if not pkg.exists():
        return False
    for p in pkg.rglob("*.py"):
        try:
            if p.stat().st_mtime > idx_m:
                return True
        except OSError:
            continue
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=str(DEFAULT_REPO), help="repository root (contains the package)")
    ap.add_argument("--package", default=DEFAULT_PACKAGE, help="package directory to document")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output directory")
    ap.add_argument("--title", default=None)
    ap.add_argument("--no-source", action="store_true", help="omit raw source from docs_index.json")
    args = ap.parse_args(argv)
    summary = build_docs(args.repo, args.out, package=args.package, title=args.title,
                         write_source=not args.no_source)
    s = summary["stats"]
    print(f"documented {s['modules']} modules, {s['classes']} classes, "
          f"{s['functions'] + s['methods']} functions/methods "
          f"({s['documented']} source docstrings, {s['generated']} auto-generated) "
          f"in {summary['elapsed_s']}s")
    print(f"  docs site : {summary['index_html']}")
    print(f"  markdown  : {summary['api_reference']}")
    print(f"  json index: {summary['docs_index']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
