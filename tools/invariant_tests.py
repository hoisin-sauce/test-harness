"""Derive executable tests from model-authored invariants and validate them.

Standalone stage: it does not touch the design/execution paths yet.  Given a
workspace and a list of invariants (plain strings or structured dicts), it

  1. asks the model for several pytest functions per invariant (positive,
     negative and property-style where the invariant quantifies over inputs),
     plus counterexample mutations that the tests must catch
     (counterexample-first generation);
  2. validates every generated test:
       - syntax / single test function / real assertions (tautology guard)
       - no network imports
       - passes on the untouched workspace (baseline)
  3. builds an invariant-level mutation matrix: only import-preserving,
     locally-applied mutants count (a mutant that breaks collection does not),
     and computes mutation_score = caught / valid mutants;
  4. optionally measures target coverage with the stdlib trace module
     (coverage.py is not required);
  5. writes a JSON report with a verdict per invariant:
       enforced  baseline passes AND mutation_score >= threshold
       weak      baseline passes but the mutation score is too low
       invalid   baseline fails / guard rejected
       no_test   the model returned nothing parseable

All model calls and all validation jobs run concurrently (ThreadPoolExecutor)
so a batch of invariants is generated and checked in one wall-clock wave.

Usage (dry run - no model needed):
  python tools/invariant_tests.py --workspace <repo-dir> --invariants-file inv.json --dry-run

Usage (real model on a running llama-server):
  python tools/invariant_tests.py --workspace <repo-dir> --invariants-file inv.json \\
      --port 8094 --out report.json

The chat function contract used by the library API:
  chat_fn(messages: list[dict], n_predict: int) -> {"content": str, "timings": dict}
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

N_PREDICT = 2000
DEFAULT_FANOUT = int(os.environ.get("INVARIANT_FANOUT", "8"))
DEFAULT_TESTS_PER_INVARIANT = int(os.environ.get("INVARIANT_TESTS", "2"))
DEFAULT_MIN_MUTATION_SCORE = float(os.environ.get("INVARIANT_MIN_MUTATION_SCORE", "0.5"))
DEFAULT_MIN_COVERAGE = float(os.environ.get("INVARIANT_MIN_COVERAGE", "0.0"))
COVERAGE_TIMEOUT_S = float(os.environ.get("INVARIANT_COVERAGE_TIMEOUT", "300"))
PYTEST_TIMEOUT_S = float(os.environ.get("INVARIANT_PYTEST_TIMEOUT", "180"))
COPY_IGNORE = shutil.ignore_patterns(
    ".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules",
    "*.pyc", "models", "buildchain")

GENERATOR_SYS = (
    "You encode ONE invariant as executable pytest functions for a Python "
    "repository. Rules: import only from the target package and the standard "
    "library; never use the network; use tmp_path or tempfile for any state; "
    "assert real behavior with concrete values (no tautologies, no assert "
    "True); every test must FAIL if the invariant is violated. Use exactly the "
    "module, class, function, field/key, exception, parameter and keyword "
    "names shown in the TARGET, SOURCE and API card; never invent placeholder "
    "module names (like your_module), alternate field names, or "
    "private/internal attributes; import only "
    "from the exact target package names. Never test an attribute or method "
    "that is not shown in the source/API card; test immutability or other "
    "properties behaviourally through public operations instead of assigning "
    "attributes the source does not define. Prefer plain fake objects over "
    "unittest.mock, and never patch attributes that do "
    "not exist. A read or lookup may mutate state (e.g. cache hit promotes "
    "recency); do not use a state-mutating read merely to snapshot order "
    "before an order-sensitive assertion - use non-mutating accessors or "
    "fresh objects. Returned snapshots are copies, not live aliases. Any call "
    "expected to raise must be wrapped in try/except SpecificError or "
    "pytest.raises(SpecificError). Cover every public callable in the source "
    "at least once; do not spend all tests on one method while another is "
    "untested. Write several tests: at least one positive test, one negative "
    "test (the violation must raise/return the documented failure), and a "
    "property-style test looping over an input matrix when the invariant "
    "quantifies over inputs (never, always, only, exactly once). Also propose "
    "3-6 counterexample mutations (small local source edits that violate THIS "
    "invariant), covering distinct misreadings: wrong state update, wrong "
    "return value, boundary/off-by-one, ordering, case/whitespace, "
    "default/None handling; the tests must catch them. Reply with ONLY JSON: "
    '{"tests": [{"name": "test_...", "kind": "positive|negative|property", '
    '"code": "def test_...(): ..."}], '
    '"mutations": [{"description": "...", "edits": [{"path": "relative/path.py", '
    '"find": "exact existing text", "replace": "replacement text"}]}]}'
)

BANNED_IMPORTS = {"requests", "httpx", "urllib", "socket", "aiohttp", "http",
                  "websocket", "websockets", "ftplib", "smtplib"}
IMPORT_ERROR_MARKERS = (
    "errors during collection", "ERROR collecting", "ModuleNotFoundError",
    "ImportError", "SyntaxError", "IndentationError",
)


# --------------------------------------------------------------------------
# Invariant normalization
# --------------------------------------------------------------------------
def normalize_invariants(invariants: object) -> list[dict]:
    """Accept list[str] or list[dict] and return uniform invariant dicts."""
    out: list[dict] = []
    if not isinstance(invariants, list):
        return out
    for i, inv in enumerate(invariants):
        if isinstance(inv, str):
            stmt = inv.strip()
            if not stmt:
                continue
            out.append({"id": f"I{i + 1}", "statement": stmt, "target": "",
                        "covers": [], "oracle": "relation"})
        elif isinstance(inv, dict):
            stmt = str(inv.get("statement") or inv.get("text") or "").strip()
            if not stmt:
                continue
            covers = inv.get("covers")
            out.append({
                "id": str(inv.get("id") or f"I{i + 1}"),
                "statement": stmt,
                "target": str(inv.get("target") or ""),
                "covers": [str(x) for x in covers] if isinstance(covers, list) else [],
                "oracle": str(inv.get("oracle") or "relation"),
            })
    seen: set[str] = set()
    for inv in out:
        base = inv["id"]
        k = 1
        while inv["id"] in seen:
            k += 1
            inv["id"] = f"{base}_{k}"
        seen.add(inv["id"])
    return out


# --------------------------------------------------------------------------
# Prompt + parsing
# --------------------------------------------------------------------------
def _module_index(ws: Path, cap: int = 120) -> list[str]:
    try:
        files = sorted(p.relative_to(ws).as_posix() for p in ws.glob("**/*.py")
                       if not set(p.relative_to(ws).parts) & {"tests", ".venv", "__pycache__"})
    except OSError:
        return []
    return files[:cap]


def api_card(inv: dict, ws: Path, *, include_metadata: bool = True) -> str:
    """Exact public signatures of the invariant target files (AST-derived)."""
    lines: list[str] = []
    for p in target_files(inv, ws):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        rel = p.relative_to(ws).as_posix()
        body: list[str] = []
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_"):
                body.append(f"  {n.name}({ast.unparse(n.args)})")
            elif isinstance(n, ast.ClassDef) and not n.name.startswith("_"):
                init = next((m for m in n.body
                             if isinstance(m, ast.FunctionDef) and m.name == "__init__"),
                            None)
                if init is not None:
                    params = [a.arg for a in init.args.args if a.arg != "self"]
                    params += [a.arg for a in init.args.kwonlyargs]
                    body.append(f"  class {n.name}({', '.join(params)})")
                else:
                    body.append(f"  class {n.name}:")
                for m in n.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                            and not m.name.startswith("_"):
                        body.append(f"    {m.name}({ast.unparse(m.args)})")
        if body:
            consts: list[str] = []
            fields: list[str] = []
            raised: list[str] = []
            for node in tree.body:
                targets: list[ast.AST] = []
                val = None
                if isinstance(node, ast.Assign):
                    targets, val = node.targets, node.value
                elif isinstance(node, ast.AnnAssign) and node.value is not None:
                    targets, val = [node.target], node.value
                for t in targets:
                    if isinstance(t, ast.Name) and not t.id.startswith("_"):
                        try:
                            lit = ast.literal_eval(val) if val is not None else None
                            shown = repr(lit)
                        except Exception:
                            try:
                                shown = ast.unparse(val) if val is not None else "?"
                            except Exception:
                                shown = "?"
                        if len(shown) > 120:
                            shown = shown[:117] + "..."
                        entry = f"{t.id}={shown}"
                        if entry not in consts:
                            consts.append(entry)
            for node in ast.walk(tree):
                if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) \
                        and isinstance(node.slice.value, str):
                    if node.slice.value not in fields:
                        fields.append(node.slice.value)
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                        and node.func.attr == "get" and node.args:
                    a0 = node.args[0]
                    if isinstance(a0, ast.Constant) and isinstance(a0.value, str) \
                            and a0.value not in fields:
                        fields.append(a0.value)
                elif isinstance(node, ast.Dict):
                    for k in node.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, str) \
                                and k.value not in fields:
                            fields.append(k.value)
                elif isinstance(node, ast.Raise) and node.exc is not None:
                    try:
                        nm = ast.unparse(node.exc)
                    except Exception:
                        nm = ""
                    nm = nm.split("(")[0].strip()
                    if nm and nm not in raised:
                        raised.append(nm)
            if include_metadata:
                if consts:
                    body.append("  module constants: " + ", ".join(consts[:8]))
                if fields:
                    body.append("  data keys/fields referenced: "
                                + ", ".join(repr(f) for f in fields[:24]))
                if raised:
                    body.append("  raises: " + ", ".join(raised[:10]))
            lines.append(f"PUBLIC API of {rel}:")
            lines.extend(body)
    if not lines:
        return ""
    return ("MINIMAL CORRECT API USAGE (exact signatures from the source; use only "
            "these names and arguments):\n" + "\n".join(lines) + "\n")


def _public_target_symbols(target: Path) -> set[str]:
    try:
        t = ast.parse(target.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return set()
    out: set[str] = set()
    for n in t.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not n.name.startswith("_"):
                out.add(n.name)
        elif isinstance(n, ast.Assign):
            for tg in n.targets:
                if isinstance(tg, ast.Name) and not tg.id.startswith("_"):
                    out.add(tg.id)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) \
                and not n.target.id.startswith("_"):
            out.add(n.target.id)
        elif isinstance(n, ast.ImportFrom):
            for al in n.names:
                if al.name != "*" and not al.name.startswith("_"):
                    out.add(al.asname or al.name)
    return out


def normalize_test_imports(code: str, inv: dict, ws: Path) -> str:
    """Repair missing/placeholder imports mechanically from the target module.

    - rewrites `from your_module import ...` (or a non-existent module whose
      imported names are all public target symbols) to the exact target module;
    - injects missing imports of public target symbols referenced as bare names;
    - injects `import pytest` if `pytest` is referenced without import.
    Returns the original code when no change is needed.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    targets = target_files(inv, ws)
    if not targets:
        return code
    try:
        rel = targets[0].relative_to(ws).as_posix()
    except ValueError:
        return code
    if rel.endswith("/__init__.py"):
        mod_name = rel[:-len("/__init__.py")].replace("/", ".")
    elif rel == "__init__.py":
        mod_name = ws.name
    else:
        mod_name = rel[:-3].replace("/", ".") if rel.endswith(".py") else rel.replace("/", ".")
    public = _public_target_symbols(targets[0])
    if not public:
        return code
    import builtins
    import importlib.util

    def module_exists(name: str) -> bool:
        base = ws / name.replace(".", "/")
        if (base.with_suffix(".py")).is_file() or (base / "__init__.py").is_file():
            return True
        try:
            return importlib.util.find_spec(name.split(".")[0]) is not None
        except Exception:
            return False

    bound: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for al in n.names:
                bound.add(al.asname or al.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            for al in n.names:
                bound.add(al.asname or al.name)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            bound.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and isinstance(n.name, str):
            bound.add(n.name)
    changed = False
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            names = [al.name for al in n.names if al.name != "*"]
            if not module_exists(n.module) and names and all(x in public for x in names):
                n.module = mod_name
                changed = True
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)
            and isinstance(n.ctx, ast.Load)}
    builtin_names = set(dir(builtins))
    needed = sorted(x for x in public
                    if x in used and x not in bound and x not in builtin_names)
    new_nodes: list[ast.stmt] = []
    add_pytest = False
    if needed:
        public_aliases = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module == mod_name:
                for al in n.names:
                    public_aliases.add(al.asname or al.name)
                if any(al.name == "*" for al in n.names):
                    needed = []
                    break
        missing = [x for x in needed if x not in public_aliases]
        if missing:
            new_nodes.append(ast.ImportFrom(
                module=mod_name,
                names=[ast.alias(name=x) for x in missing], level=0))
            changed = True
    if "pytest" in used and "pytest" not in bound:
        add_pytest = True
        changed = True
    if not changed:
        return code
    if add_pytest:
        new_nodes.append(ast.Import(names=[ast.alias(name="pytest")]))
    if new_nodes:
        idx = 0
        if (tree.body and isinstance(tree.body[0], ast.Expr)
                and isinstance(tree.body[0].value, ast.Constant)
                and isinstance(tree.body[0].value.value, str)):
            idx = 1
        while (idx < len(tree.body) and isinstance(tree.body[idx], ast.ImportFrom)
               and tree.body[idx].module == "__future__"):
            idx += 1
        tree.body[idx:idx] = new_nodes
    try:
        new_code = ast.unparse(tree)
    except Exception:
        return code
    return new_code


GOLD_EXEMPLAR = '''
EXAMPLE (a similar invariant, written to the expected standard - positive,
negative, boundary, idempotence and a reference-based property matrix - plus
mutants, each a plausible misreading):

INVARIANT: clamp_label(text, max_len) returns a stripped string with runs of
internal whitespace collapsed to one space; max_len must be an int >= 1 else
ValueError; lengths above max_len are truncated to max_len; results are
idempotent under repeated calls.

TEST CODE:
from textpkg.labels import clamp_label


def test_basic_normalization():
    assert clamp_label("  hello   world  ", 20) == "hello world"


def test_boundary_truncation():
    assert clamp_label("abcdef", 3) == "abc"
    assert clamp_label("abc", 3) == "abc"


def test_invalid_max_len_and_immutability():
    try:
        clamp_label("x", 0)
        assert False, "max_len 0 must raise ValueError"
    except ValueError:
        pass
    assert clamp_label(clamp_label("  A   B ", 10), 10) == "A B"

MUTANTS:
- do not strip surrounding whitespace
- collapse internal whitespace wrongly
- accept max_len <= 0
- off-by-one truncation length
- mutate or mis-handle non-positive max_len input

Write tests of THIS depth and shape for the invariant above: small independent
tests, fresh objects per test, no shared mutable state, plain fake objects
instead of unittest.mock, and every clause covered by at least one test.
'''


BLIND_SOURCE_CAVEAT = (
    "\n\nBLIND-MODE CAVEAT: The SOURCE shown here is a model-synthesized "
    "reference implementation, NOT the authoritative target implementation. "
    "The target module under test will expose the module path and public API "
    "required by the INVARIANT, TARGET and COVERS, but may implement optional "
    "helper methods, private attributes or unspecified behavior differently. "
    "Therefore assert ONLY behavior explicitly required by the invariant/"
    "target/covers; use synthetic-source details for setup/imports only when "
    "needed to run a test, and NEVER assert synthetic-only helper names, "
    "private fields, arbitrary return formats, extra APIs, or incidental "
    "details not stated in the invariant. Do not hardcode synthetic-only "
    "literals, default counts, or constant values unless the invariant states "
    "them; prefer relational assertions or values derived dynamically from "
    "public constants explicitly named by the invariant/target/covers. Do not "
    "reference constant/attribute/method names not explicitly named by the "
    "invariant/target/covers. Use only record/dict/field names explicitly "
    "written in the invariant/target/covers as lowercase nouns; do not assert "
    "or construct synthetic-only fields or suffix aliases not named by the "
    "invariant. NEVER call underscore-prefixed/private helpers or internal "
    "attributes of the synthetic module from tests; use only public API or "
    "public attributes named by the invariant/target/covers for setup and "
    "observation. When the invariant names a mapping/collection constant, derive "
    "record inputs and expected outcomes dynamically at runtime from that "
    "constant's keys/values instead of hardcoding literal names/values seen in "
    "synthetic source. When the invariant describes merged sets, assert set "
    "equality/union membership rather than list ordering; when it describes "
    "merged text, assert component membership rather than separator/order. "
    "When the invariant only says ordering is deterministic without naming a "
    "specific order, assert repeated-call stability rather than a particular "
    "synthetic ordering; assert exact order only when the invariant states it. "
    "If the invariant does not state that a call "
    "returns a value, never assert its return value, not even None; verify "
    "effects through documented state/accessors. Only test rejection inputs "
    "explicitly described by the invariant; do not assert unstated type/format "
    "rejections. Cover the public callables required by the invariant/target/"
    "covers, not synthetic-only helpers."
)


def build_generation_prompt(inv: dict, ws: Path,
                            tests_per_invariant: int = DEFAULT_TESTS_PER_INVARIANT,
                            include_source: bool = True,
                            include_api_card: bool = True,
                            include_exemplar: bool = False,
                            synthetic_source: bool = False) -> list[dict]:
    modules = "\n".join(f"- {m}" for m in _module_index(ws))
    covers = ", ".join(inv.get("covers") or []) or "(none)"
    user = (
        f"INVARIANT {inv['id']}: {inv['statement']}\n"
        f"TARGET: {inv.get('target') or '(derive from the invariant)'}\n"
        f"COVERS: {covers}\n"
        f"Write {max(1, int(tests_per_invariant))} test function(s) "
        "(positive, negative, property-style when applicable).\n"
        f"REPOSITORY MODULES:\n{modules}\n"
    )
    if include_source:
        targets = target_files(inv, ws)
        src = "\n\n".join(
            f"FILE {p.relative_to(ws).as_posix()}:\n"
            f"{p.read_text(encoding='utf-8', errors='replace')}"
            for p in targets)
        if src:
            if synthetic_source:
                user += (
                    "\nSYNTHETIC REFERENCE MODULE SOURCE (model-synthesized, "
                    "NOT authoritative; the target module under test may differ "
                    "in optional helpers/internal representation/unspecified "
                    "behavior; assert only behavior mandated by the invariant/"
                    "target/covers):\n" + src + "\n")
            else:
                user += ("\nSOURCE OF THE TARGET MODULE (use the exact APIs "
                         "and text):\n" + src + "\n")
    if include_api_card:
        card = api_card(inv, ws, include_metadata=include_source)
        if card:
            user += "\n" + card
    if include_exemplar:
        user += "\n" + GOLD_EXEMPLAR
    user += "\nReply with the tests and counterexample mutations as JSON now."
    system = GENERATOR_SYS + (BLIND_SOURCE_CAVEAT if synthetic_source else "")
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def json_obj_lenient(text: object) -> dict | None:
    """Parse a JSON object, repairing a truncated tail."""
    t = text if isinstance(text, str) else ("" if text is None else str(text))
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    i = t.find("{")
    if i < 0:
        return None
    t = t[i:]
    for cut in range(len(t), 0, -1):
        if t[cut - 1] not in "}]":
            continue
        frag = t[:cut]
        try:
            obj = json.loads(frag + "]" * max(0, frag.count("[") - frag.count("]"))
                              + "}" * max(0, frag.count("{") - frag.count("}")))
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def parse_generation(text: object) -> dict | None:
    """Normalize the reply to {"tests":[{name, kind, code}], "mutations":[...]}."""
    obj = json_obj_lenient(text)
    if not isinstance(obj, dict):
        return None
    tests: list[dict] = []
    raw_tests = obj.get("tests")
    if isinstance(raw_tests, list):
        for t in raw_tests:
            if isinstance(t, dict) and isinstance(t.get("code"), str) and t["code"].strip():
                tests.append({"name": str(t.get("name") or f"test_{len(tests) + 1}"),
                              "kind": str(t.get("kind") or "positive"),
                              "code": t["code"]})
    if not tests and isinstance(obj.get("code"), str) and obj["code"].strip():
        tests.append({"name": str(obj.get("test_name") or "test_from_invariant"),
                      "kind": "positive", "code": obj["code"]})
    if not tests:
        return None
    muts = obj.get("mutations")
    mutations = [m for m in muts if isinstance(m, dict)] if isinstance(muts, list) else []
    return {"tests": tests, "mutations": mutations}


# --------------------------------------------------------------------------
# Static guards
# --------------------------------------------------------------------------
def ast_problems(code: str) -> list[str]:
    """Reject non-tests: syntax errors, no assertions, tautologies, network."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax: {exc}"]
    probs: list[str] = []
    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not any(f.name.startswith("test_") for f in funcs):
        probs.append("must define at least one test_ function at module level")
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    has_check = bool(asserts)
    if not has_check:
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    try:
                        src = ast.unparse(item.context_expr)
                    except Exception:
                        src = ""
                    if re.search(r"\b(raises|warns)\b", src):
                        has_check = True
            elif isinstance(node, ast.Raise) and node.exc is not None:
                exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
                name = (exc.id if isinstance(exc, ast.Name)
                        else exc.attr if isinstance(exc, ast.Attribute)
                        else "")
                if name in ("AssertionError", "fail"):
                    has_check = True
            elif isinstance(node, ast.Call):
                fn = node.func
                name = (fn.id if isinstance(fn, ast.Name)
                        else fn.attr if isinstance(fn, ast.Attribute)
                        else "")
                if name in ("fail",):
                    has_check = True
    if not has_check:
        probs.append("no assert statements")
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def _handler_names(typ: ast.AST | None) -> list[str]:
        if typ is None:
            return ["<bare>"]
        if isinstance(typ, ast.Name):
            return [typ.id]
        if isinstance(typ, ast.Attribute):
            return [typ.attr]
        if isinstance(typ, ast.Tuple):
            out = []
            for elt in typ.elts:
                if isinstance(elt, ast.Name):
                    out.append(elt.id)
                elif isinstance(elt, ast.Attribute):
                    out.append(elt.attr)
            return out
        return []

    def _is_broad_handler(handler: ast.ExceptHandler) -> bool:
        names = _handler_names(handler.type)
        if not names:
            return True
        return any(n in ("<bare>", "Exception", "BaseException",
                         "AssertionError") for n in names)

    def _handler_checks_exception_type(handler: ast.ExceptHandler) -> bool:
        var = handler.name
        if not var:
            return False
        pat = re.compile(r"\b" + re.escape(var) + r"\b")
        for n in ast.walk(handler):
            if not isinstance(n, ast.Assert):
                continue
            try:
                src = ast.unparse(n.test)
            except Exception:
                continue
            if not pat.search(src):
                continue
            if ("isinstance" in src or "__name__" in src
                    or "__class__" in src or "type(" in src):
                return True
        return False

    def _guarded_fallback_assert(node: ast.Assert) -> bool:
        """Allow reachable sentinel asserts in a guarded try/except idiom.

        Accepts a sentinel in a try body guarded by specific exception
        handlers (or a broad handler that asserts the caught exception's
        type), and in a wrong-exception handler ``except WrongError: assert
        False`` (a real failure branch, not a tautology).
        """
        if not (isinstance(node.test, ast.Constant) and node.test.value is False):
            return False
        cur: ast.AST = node
        try_parent: ast.Try | None = None
        location = ""
        handler_node: ast.ExceptHandler | None = None
        while cur in parents:
            parent = parents[cur]
            if isinstance(parent, ast.Try):
                if any(cur is b for b in parent.body):
                    location = "body"
                elif isinstance(cur, ast.ExceptHandler) and any(
                        cur is h for h in parent.handlers):
                    location = "handler"
                    handler_node = cur
                elif any(cur is b for b in getattr(parent, "orelse", [])):
                    location = "orelse"
                elif any(cur is b for b in getattr(parent, "finalbody", [])):
                    location = "final"
                else:
                    return False
                try_parent = parent
                break
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef,
                                   ast.ClassDef, ast.Module)):
                return False
            if isinstance(parent, ast.If):
                # definitely-dead branches (e.g. `if False: try: assert False`)
                if isinstance(parent.test, ast.Constant) and not parent.test.value:
                    return False
            # allow wrapping in loops/with/non-dead conditionals inside a test
            cur = parent
        if try_parent is None:
            return False
        anc = parents.get(try_parent)
        while anc is not None and not isinstance(
                anc, (ast.FunctionDef, ast.AsyncFunctionDef)):
            anc = parents.get(anc)
        if anc is None:
            return False
        if len(try_parent.body) < 2:
            return False
        if not try_parent.handlers:
            return False
        if location == "handler":
            return handler_node is not None and not _is_broad_handler(handler_node)
        if location in ("orelse", "final"):
            return True
        for h in try_parent.handlers:
            if _is_broad_handler(h) and not _handler_checks_exception_type(h):
                return False
        return True

    for a in asserts:
        if isinstance(a.test, ast.Constant):
            if _guarded_fallback_assert(a):
                continue
            probs.append("assert on a constant (tautology)")
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [al.name.split(".")[0] for al in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [(node.module or "").split(".")[0]]
        for nm in names:
            if nm in BANNED_IMPORTS:
                probs.append(f"network import: {nm}")
    return probs


# --------------------------------------------------------------------------
# Workspace scratch + pytest
# --------------------------------------------------------------------------
def _copy_workspace(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=COPY_IGNORE, dirs_exist_ok=True)


def _pytest_env() -> dict:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_pytest(scratch: Path, test_file: Path, timeout: float = PYTEST_TIMEOUT_S) -> dict:
    try:
        rel = test_file.relative_to(scratch).as_posix()
    except ValueError:
        rel = str(test_file)
    try:
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", rel, "-p", "no:cacheprovider"],
            cwd=str(scratch), capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, env=_pytest_env())
        tail = ((r.stdout or "") + "\n" + (r.stderr or ""))[-1200:]
        return {"ok": r.returncode == 0, "rc": r.returncode, "tail": tail}
    except subprocess.TimeoutExpired:
        return {"ok": False, "rc": None, "tail": f"timeout after {timeout}s"}
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "rc": None, "tail": f"error: {exc}"[:400]}


def is_import_error(tail: str) -> bool:
    return any(m in (tail or "") for m in IMPORT_ERROR_MARKERS)


COVERAGE_RUNNER = r'''
import json, sys, trace
import pytest
test_rel, out_json = sys.argv[1], sys.argv[2]
tracer = trace.Trace(count=1, trace=0, ignoredirs=[sys.prefix, sys.exec_prefix])
rc = tracer.runfunc(pytest.main, ["-q", test_rel, "-p", "no:cacheprovider"])
data = {}
for (fname, lineno), count in tracer.results().counts.items():
    if count:
        data.setdefault(fname, []).append(lineno)
with open(out_json, "w", encoding="utf-8") as fh:
    json.dump({k: sorted(set(v)) for k, v in data.items()}, fh)
sys.exit(rc)
'''


def run_pytest_with_coverage(scratch: Path, test_file: Path,
                             timeout: float = COVERAGE_TIMEOUT_S) -> dict:
    """Run one test under stdlib trace; return executed lines per file."""
    try:
        rel = test_file.relative_to(scratch).as_posix()
    except ValueError:
        rel = str(test_file)
    runner = scratch / "_inv_coverage_runner.py"
    out_json = scratch / "_inv_coverage.json"
    runner.write_text(COVERAGE_RUNNER, encoding="utf-8")
    try:
        if out_json.exists():
            out_json.unlink()
        r = subprocess.run(
            [sys.executable, str(runner), rel, str(out_json)],
            cwd=str(scratch), capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, env=_pytest_env())
        data = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
        return {"ok": r.returncode == 0, "executed": data,
                "tail": ((r.stdout or "") + "\n" + (r.stderr or ""))[-600:]}
    except subprocess.TimeoutExpired:
        return {"ok": False, "executed": {}, "tail": f"coverage timeout after {timeout}s"}
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "executed": {}, "tail": f"coverage error: {exc}"[:300]}
    finally:
        for p in (runner, out_json):
            try:
                p.unlink()
            except OSError:
                pass


def _executable_lines(path: Path) -> set[int]:
    try:
        code = compile(path.read_text(encoding="utf-8", errors="replace"), str(path), "exec")
    except Exception:
        return set()
    lines: set[int] = set()
    stack = [code]
    while stack:
        c = stack.pop()
        try:
            for _, _, ln in c.co_lines():
                if ln:
                    lines.add(ln)
        except AttributeError:  # pragma: no cover - old python
            pass
        for const in c.co_consts:
            if hasattr(const, "co_lines"):
                stack.append(const)
    return lines


def target_files(inv: dict, ws: Path) -> list[Path]:
    """Map an invariant target ('pkg.module:symbol' or 'pkg/mod.py') to files."""
    target = str(inv.get("target") or "").strip()
    if not target:
        return []
    mod = target.split(":")[0].strip()
    if mod.endswith(".py"):
        p = ws / mod.replace("\\", "/")
        return [p] if p.is_file() else []
    rel = mod.replace(".", "/") + ".py"
    p = ws / rel
    if p.is_file():
        return [p]
    pkg = ws / mod.replace(".", "/") / "__init__.py"
    return [pkg] if pkg.is_file() else []


def coverage_of(executed: dict[str, list[int]], ws: Path,
                targets: list[Path]) -> dict:
    exec_norm: dict[Path, set[int]] = {}
    for k, v in executed.items():
        p = Path(k)
        if not p.is_absolute():
            p = ws / p
        exec_norm[p.resolve()] = set(v)
    files: dict[str, dict] = {}
    covered_total = 0
    exec_total = 0
    for t in targets:
        tp = t.resolve()
        hit = exec_norm.get(tp, set())
        executable = _executable_lines(tp)
        if not executable:
            continue
        covered = len(hit & executable)
        files[t.relative_to(ws).as_posix()] = {
            "covered": covered, "executable": len(executable),
            "ratio": round(covered / len(executable), 3)}
        covered_total += covered
        exec_total += len(executable)
    return {
        "files": files,
        "ratio": round(covered_total / exec_total, 3) if exec_total else None,
        "target_reached": any(v["covered"] > 0 for v in files.values()),
    }


# --------------------------------------------------------------------------
# Mutation editing
# --------------------------------------------------------------------------
def apply_edits(root: Path, edits: list) -> dict[Path, str] | None:
    """Apply edits, returning saved originals (path -> text) or None on failure."""
    originals: dict[Path, str] = {}
    try:
        for ed in edits:
            if not isinstance(ed, dict):
                raise ValueError("edit is not an object")
            rel = str(ed.get("path") or "").replace("\\", "/").lstrip("/")
            find = str(ed.get("find") or "")
            repl = str(ed.get("replace") or "")
            if not rel or not find:
                raise ValueError("edit needs path and find")
            p = (root / rel).resolve()
            if root.resolve() not in p.parents and p != root.resolve():
                raise ValueError(f"edit escapes the workspace: {rel}")
            if not p.is_file():
                raise ValueError(f"no such file: {rel}")
            txt = p.read_text(encoding="utf-8", errors="replace")
            if find not in txt:
                raise ValueError(f"find text not present in {rel}")
            if p not in originals:
                originals[p] = txt
            p.write_text(txt.replace(find, repl, 1), encoding="utf-8")
        return originals
    except Exception:
        restore_edits(originals)
        return None


def restore_edits(originals: dict[Path, str]) -> None:
    for p, txt in originals.items():
        try:
            p.write_text(txt, encoding="utf-8")
        except Exception:
            pass


# --------------------------------------------------------------------------
# Generate (parallel)
# --------------------------------------------------------------------------
def generate_tests(chat_fn, invariants: list[dict], ws: Path, *,
                   fanout: int = DEFAULT_FANOUT, n_predict: int = N_PREDICT,
                   tests_per_invariant: int = DEFAULT_TESTS_PER_INVARIANT,
                   include_source: bool = True,
                   include_api_card: bool = True,
                   include_exemplar: bool = False,
                   prompt_fn=None,
                   max_n_predict: int | None = None,
                   extend_step: int = 1600, retries: int = 1) -> dict[str, dict]:
    """One model call per invariant, all in flight at once (bounded by fanout).

    A reply cut off by the output cap (finish_reason == "length") is retried
    with a larger cap up to max_n_predict before it is judged.
    """
    out: dict[str, dict] = {}
    cap_ceiling = max(int(n_predict), int(max_n_predict or n_predict))

    def work(inv: dict) -> tuple[dict, dict]:
        msgs = (prompt_fn(inv, ws, tests_per_invariant) if prompt_fn
                else build_generation_prompt(inv, ws, tests_per_invariant,
                                             include_source, include_api_card,
                                             include_exemplar))
        last: dict = {}
        for attempt in range(retries + 1):
            t0 = time.time()
            cap = int(n_predict)
            extensions: list[dict] = []
            while True:
                try:
                    res = chat_fn(msgs, cap)
                except Exception as exc:
                    res = {"content": "", "error": str(exc)[:240]}
                if (res.get("finish_reason") == "length" and not res.get("error")
                        and cap < cap_ceiling):
                    new_cap = min(cap_ceiling, cap + int(extend_step))
                    extensions.append({"from": cap, "to": new_cap})
                    cap = new_cap
                    continue
                break
            gen = parse_generation(res.get("content") or "")
            tm = res.get("timings") or {}
            last = {
                "invariant": inv,
                "generation": gen,
                "raw": (res.get("content") or "")[:6000],
                "error": res.get("error"),
                "attempt": attempt,
                "max_tokens": cap,
                "budget_extensions": extensions,
                "wall_s": round(time.time() - t0, 3),
                "predicted_n": int(tm.get("predicted_n") or 0),
                "prompt_n": int(tm.get("prompt_n") or 0),
            }
            if gen is not None:
                break
        return inv, last

    with ThreadPoolExecutor(max_workers=max(1, int(fanout))) as ex:
        for inv, rec in ex.map(work, invariants):
            out[inv["id"]] = rec
    return out


# --------------------------------------------------------------------------
# Repair (validation-driven retry)
# --------------------------------------------------------------------------
def repair_messages(msgs: list[dict], prev_reply: str, failure_tail: str) -> list[dict]:
    """Back-compat single-failure form of repair_messages_multi."""
    return repair_messages_multi(
        msgs, prev_reply, [{"name": "test", "tail": failure_tail}])


MAX_REPAIR_FAILURES = 4


def failing_tests(chk: dict, tests: list[dict],
                  max_failures: int = MAX_REPAIR_FAILURES) -> list[dict]:
    """Pair baseline results with test names, keeping only the failures."""
    out = []
    for t, ok, tail in zip(tests, chk.get("ok") or [], chk.get("tails") or []):
        if not ok:
            out.append({"name": str(t.get("name") or "test"), "tail": tail or ""})
    return out[:max_failures]


def repair_messages_multi(msgs: list[dict], prev_reply: str,
                          failures: list[dict]) -> list[dict]:
    """Follow-up turn listing EVERY failing test and its pytest tail."""
    block = "\n\n".join(
        f"TEST {f.get('name')} FAILED:\n{f.get('tail') or '(no output)'}"
        for f in failures)
    return list(msgs) + [
        {"role": "assistant", "content": (prev_reply or "")[:4000]},
        {"role": "user", "content": (
            "Several tests failed on the untouched workspace. Fix ALL of them - "
            "each test must pass independently - while keeping them sensitive to "
            "the invariant. Reply with ONLY the same JSON shape (tests + "
            "mutations).\n\nPYTEST OUTPUT:\n" + block[:3000])},
    ]


def _baseline_pass(ws: Path, inv: dict, tests: list[dict], work_root: Path,
                   timeout: float = PYTEST_TIMEOUT_S) -> dict:
    """Cheap baseline-only check: one scratch copy, one pytest run per test."""
    scratch = work_root / f"repair_{inv['id']}"
    out: dict = {"any_ok": False, "ok": [], "tails": []}
    try:
        _copy_workspace(ws, scratch)
        tests_dir = scratch / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        for k, t in enumerate(tests):
            probs = ast_problems(t["code"])
            if probs:
                out["ok"].append(False)
                out["tails"].append("guard rejected: " + "; ".join(probs))
                continue
            tf = tests_dir / f"test_repair_{k}.py"
            tf.write_text(t["code"], encoding="utf-8")
            r = run_pytest(scratch, tf, timeout)
            out["ok"].append(bool(r["ok"]))
            out["tails"].append("" if r["ok"] else r["tail"])
            out["any_ok"] = out["any_ok"] or bool(r["ok"])
        return out
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def generate_validated(chat_fn, invariants: list[dict], ws: Path, *,
                       fanout: int = DEFAULT_FANOUT, n_predict: int = N_PREDICT,
                       tests_per_invariant: int = DEFAULT_TESTS_PER_INVARIANT,
                       include_source: bool = True,
                       include_api_card: bool = True,
                       include_exemplar: bool = False,
                       prompt_fn=None,
                       repair_fn=None,
                       max_n_predict: int | None = None, extend_step: int = 1600,
                       repair_rounds: int = 1, work_root: Path | None = None,
                       pytest_timeout: float = PYTEST_TIMEOUT_S,
                       repair_partial: bool = False) -> dict[str, dict]:
    """Generate, baseline-check, and repair tests in parallel across invariants."""
    generated = generate_tests(chat_fn, invariants, ws, fanout=fanout,
                               n_predict=n_predict,
                               tests_per_invariant=tests_per_invariant,
                               include_source=include_source,
                               include_api_card=include_api_card,
                               include_exemplar=include_exemplar,
                               prompt_fn=prompt_fn,
                               max_n_predict=max_n_predict,
                               extend_step=extend_step)
    root = work_root or Path(tempfile.mkdtemp(prefix="inv_repair_"))
    cap_ceiling = max(int(n_predict), int(max_n_predict or n_predict))

    def work(inv: dict) -> tuple[str, dict]:
        rec = generated[inv["id"]]
        rec.setdefault("repairs", [])
        gen = rec.get("generation")
        if not gen:
            return inv["id"], rec
        msgs = (prompt_fn(inv, ws, tests_per_invariant) if prompt_fn
                else build_generation_prompt(inv, ws, tests_per_invariant,
                                             include_source, include_api_card,
                                             include_exemplar))
        for t in gen.get("tests") or []:
            t["code"] = normalize_test_imports(str(t.get("code") or ""), inv, ws)
        best: tuple | None = None  # (score, gen, raw, chk)

        def score_of(chk: dict) -> tuple:
            oks = [bool(x) for x in (chk.get("ok") or [])]
            return (1 if oks and all(oks) else 0,
                    1 if any(oks) else 0, sum(1 for x in oks if x))

        def consider(cur_gen: dict, cur_raw: str, chk: dict) -> tuple:
            nonlocal best
            sc = score_of(chk)
            if best is None or sc > best[0]:
                best = (sc, cur_gen, cur_raw, chk)
            return sc

        for k in range(max(0, int(repair_rounds))):
            chk = _baseline_pass(ws, inv, gen["tests"], root, pytest_timeout)
            consider(gen, rec.get("raw") or "", chk)
            all_ok = bool(chk["ok"]) and all(chk["ok"])
            if all_ok or (chk["any_ok"] and not repair_partial):
                rec["repairs"].append({"round": k, "status": "ok"})
                break
            failures = failing_tests(chk, gen["tests"])
            if not failures:
                rec["repairs"].append({"round": k, "status": "ok"})
                break
            if repair_fn is not None:
                try:
                    rr = repair_fn(msgs, rec.get("raw") or "", failures)
                    gen2 = rr.get("generation")
                    raw2 = (rr.get("raw") or "")[:6000]
                except Exception as exc:  # pragma: no cover - defensive
                    rec["repairs"].append({"round": k, "status": "error",
                                           "error": str(exc)[:200]})
                    break
            else:
                new_msgs = repair_messages_multi(msgs, rec.get("raw") or "", failures)
                cap = int(n_predict)
                try:
                    while True:
                        res = chat_fn(new_msgs, cap)
                        if res.get("finish_reason") == "length" and cap < cap_ceiling:
                            cap = min(cap_ceiling, cap + int(extend_step))
                            continue
                        break
                    gen2 = parse_generation(res.get("content") or "")
                    raw2 = (res.get("content") or "")[:6000]
                except Exception as exc:  # pragma: no cover - defensive
                    rec["repairs"].append({"round": k, "status": "error",
                                           "error": str(exc)[:200]})
                    break
            rec["repairs"].append({
                "round": k, "status": "repaired" if gen2 else "unparsed",
                "tail": failures[0]["tail"][-400:] if failures else ""})
            if gen2:
                for t in gen2.get("tests") or []:
                    t["code"] = normalize_test_imports(str(t.get("code") or ""), inv, ws)
                chk2 = _baseline_pass(ws, inv, gen2["tests"], root, pytest_timeout)
                consider(gen2, raw2, chk2)
                gen = gen2
            else:
                break
        if best is not None:
            chosen_gen, chosen_raw, chosen_chk = best[1], best[2], best[3]
            # A test that fails on the untouched workspace cannot be evidence
            # for an invariant. When partial repair is enabled, salvage the
            # baseline-passing tests instead of returning a poisoned suite.
            if repair_partial:
                oks = list(chosen_chk.get("ok") or [])
                tests = list(chosen_gen.get("tests") or [])
                kept = [t for t, ok in zip(tests, oks) if ok]
                if len(kept) != len(tests):
                    rec["salvaged_tests"] = len(tests) - len(kept)
                    chosen_gen = dict(chosen_gen, tests=kept)
            rec["generation"] = chosen_gen
            rec["raw"] = chosen_raw
        return inv["id"], rec

    try:
        with ThreadPoolExecutor(max_workers=max(1, int(fanout))) as ex:
            for iid, rec in ex.map(work, invariants):
                generated[iid] = rec
    finally:
        if work_root is None:
            shutil.rmtree(root, ignore_errors=True)
    return generated


# --------------------------------------------------------------------------
# Validate (parallel)
# --------------------------------------------------------------------------
def validate_one(rec: dict, ws_src: Path, work_root: Path, *,
                 min_mutation_score: float = DEFAULT_MIN_MUTATION_SCORE,
                 min_valid_mutants: int = 1,
                 coverage: bool = False,
                 min_coverage: float = DEFAULT_MIN_COVERAGE,
                 pytest_timeout: float = PYTEST_TIMEOUT_S,
                 coverage_timeout: float = COVERAGE_TIMEOUT_S,
                 mutation_timeout: float | None = None) -> dict:
    if mutation_timeout is None:
        mutation_timeout = min(pytest_timeout,
                               float(os.environ.get("INVARIANT_MUTATION_TIMEOUT", "45")))
    inv = rec["invariant"]
    gen = rec.get("generation") or {}
    res = {
        "id": inv["id"], "statement": inv["statement"], "target": inv.get("target"),
        "oracle": inv.get("oracle"), "covers": inv.get("covers") or [],
        "verdict": "invalid", "problems": [],
        "tests": [], "mutations": [],
        "mutation_score": None, "valid_mutants": 0, "caught_mutants": 0,
        "has_negative": False, "coverage": None, "wall_s": None,
    }
    tests = gen.get("tests") or []
    if not tests:
        res["verdict"] = "no_test"
        res["problems"] = ["no parseable test JSON"]
        return res
    t0 = time.time()
    scratch = work_root / f"inv_{inv['id']}"
    try:
        _copy_workspace(ws_src, scratch)
        tests_dir = scratch / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        good: list[dict] = []
        for k, t in enumerate(tests):
            entry = {"name": t["name"], "kind": t.get("kind"), "guards": [],
                     "baseline": None, "path": None}
            code = normalize_test_imports(str(t.get("code") or ""), inv, ws_src)
            probs = ast_problems(code)
            entry["guards"] = probs
            entry["normalized_imports"] = code != str(t.get("code") or "")
            res["tests"].append(entry)
            if probs:
                continue
            safe = re.sub(r"[^A-Za-z0-9_]+", "_", f"{inv['id']}_{t['name']}_{k}")
            test_file = tests_dir / f"test_inv_{safe}.py"
            test_file.write_text(code, encoding="utf-8")
            baseline = run_pytest(scratch, test_file, pytest_timeout)
            entry["baseline"] = baseline
            entry["path"] = test_file.relative_to(scratch).as_posix()
            if baseline["ok"]:
                # a test that passes once but leaks state is not a valid test:
                # rerun it before trusting it for the mutation matrix
                rerun = run_pytest(scratch, test_file, pytest_timeout)
                entry["rerun"] = rerun
                if rerun["ok"]:
                    good.append({"entry": entry, "file": test_file,
                                 "kind": t.get("kind")})
                else:
                    entry["flaky"] = True
            if str(t.get("kind") or "").lower() == "negative" and baseline["ok"]:
                res["has_negative"] = True
        if not good:
            res["verdict"] = "invalid"
            res["problems"] = ["no test passes the baseline"]
            return res
        for mut in gen.get("mutations") or []:
            m = {"description": str(mut.get("description") or "")[:200],
                 "applied": False, "valid": False, "caught": False, "runs": []}
            originals = apply_edits(scratch, mut.get("edits") or [])
            if originals is None:
                m["runs"].append({"test": None, "result": "mutation not applicable"})
                res["mutations"].append(m)
                continue
            m["applied"] = True
            try:
                for g in good:
                    r = run_pytest(scratch, g["file"], mutation_timeout)
                    kind = ("pass" if r["ok"]
                            else "invalid" if is_import_error(r["tail"]) else "fail")
                    m["runs"].append({"test": g["entry"]["name"], "result": kind})
                    if kind in ("pass", "fail"):
                        m["valid"] = True
                    if kind == "fail":
                        m["caught"] = True
            finally:
                restore_edits(originals)
            res["mutations"].append(m)
        valid = [m for m in res["mutations"] if m["valid"]]
        caught = [m for m in valid if m["caught"]]
        res["valid_mutants"] = len(valid)
        res["caught_mutants"] = len(caught)
        score = (len(caught) / len(valid)) if valid else 0.0
        res["mutation_score"] = round(score, 3)
        if not valid:
            res["problems"].append("no valid mutants")
        if coverage:
            targets = target_files(inv, scratch)
            if targets:
                union: dict[str, set[int]] = {}
                for g in good:
                    cr = run_pytest_with_coverage(scratch, g["file"], coverage_timeout)
                    if not cr.get("ok") and not cr.get("executed"):
                        res["problems"].append(
                            f"coverage run failed for {g['entry']['name']}: "
                            f"{str(cr.get('tail'))[-160:]}")
                        continue
                    for fname, lines in (cr.get("executed") or {}).items():
                        union.setdefault(fname, set()).update(lines)
                cov = coverage_of({k: sorted(v) for k, v in union.items()}, scratch, targets)
                cov["targets"] = [t.relative_to(scratch).as_posix() for t in targets]
                res["coverage"] = cov
        weak_reasons = []
        if res["mutation_score"] < min_mutation_score:
            weak_reasons.append(
                f"mutation score {res['mutation_score']:.2f} < {min_mutation_score:.2f}")
        if len(valid) < int(min_valid_mutants):
            weak_reasons.append(
                f"only {len(valid)} valid mutants < {int(min_valid_mutants)}")
        if (coverage and res["coverage"] is not None
                and min_coverage > 0
                and (res["coverage"].get("ratio") or 0.0) < min_coverage):
            weak_reasons.append(
                f"coverage {res['coverage'].get('ratio')} < {min_coverage}")
        if weak_reasons:
            res["verdict"] = "weak"
            res["problems"].extend(weak_reasons)
        else:
            res["verdict"] = "enforced"
        return res
    except Exception as exc:
        res["problems"].append(f"validation error: {exc}"[:300])
        return res
    finally:
        res["wall_s"] = round(time.time() - t0, 2)
        shutil.rmtree(scratch, ignore_errors=True)


def validate_generated(generated: dict[str, dict], ws: Path,
                       work_root: Path | None = None,
                       fanout: int = DEFAULT_FANOUT,
                       min_mutation_score: float = DEFAULT_MIN_MUTATION_SCORE,
                       min_valid_mutants: int = 1,
                       coverage: bool = False,
                       min_coverage: float = DEFAULT_MIN_COVERAGE,
                       pytest_timeout: float = PYTEST_TIMEOUT_S) -> list[dict]:
    recs = list(generated.values())
    if not recs:
        return []
    keep = work_root is not None
    root = work_root or Path(tempfile.mkdtemp(prefix="inv_tests_"))
    root.mkdir(parents=True, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=max(1, int(fanout))) as ex:
            results = list(ex.map(
                lambda r: validate_one(
                    r, ws, root, min_mutation_score=min_mutation_score,
                    min_valid_mutants=min_valid_mutants,
                    coverage=coverage, min_coverage=min_coverage,
                    pytest_timeout=pytest_timeout), recs))
    finally:
        if not keep:
            shutil.rmtree(root, ignore_errors=True)
    return results


# --------------------------------------------------------------------------
# Full report
# --------------------------------------------------------------------------
def summarize(results: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    scores = [r["mutation_score"] for r in results
              if isinstance(r.get("mutation_score"), (int, float))]
    covs = [r["coverage"]["ratio"] for r in results
            if isinstance(r.get("coverage"), dict)
            and isinstance(r["coverage"].get("ratio"), (int, float))]
    neg = sum(1 for r in results if r.get("has_negative"))
    flaky = sum(1 for r in results for t in r.get("tests") or [] if t.get("flaky"))
    return {
        "n": len(results), **counts,
        "with_negative_test": neg,
        "flaky_tests_excluded": flaky,
        "mean_mutation_score": round(sum(scores) / len(scores), 3) if scores else None,
        "mean_target_coverage": round(sum(covs) / len(covs), 3) if covs else None,
    }


def build_report(chat_fn, invariants: object, ws: Path, *,
                 fanout: int = DEFAULT_FANOUT, n_predict: int = N_PREDICT,
                 tests_per_invariant: int = DEFAULT_TESTS_PER_INVARIANT,
                 min_mutation_score: float = DEFAULT_MIN_MUTATION_SCORE,
                 min_valid_mutants: int = 1,
                 coverage: bool = False,
                 min_coverage: float = DEFAULT_MIN_COVERAGE) -> dict:
    invs = normalize_invariants(invariants)
    t0 = time.time()
    generated = generate_tests(chat_fn, invs, ws, fanout=fanout,
                               n_predict=n_predict,
                               tests_per_invariant=tests_per_invariant)
    gen_s = round(time.time() - t0, 2)
    t1 = time.time()
    results = validate_generated(generated, ws, fanout=fanout,
                                 min_mutation_score=min_mutation_score,
                                 min_valid_mutants=min_valid_mutants,
                                 coverage=coverage, min_coverage=min_coverage)
    val_s = round(time.time() - t1, 2)
    total_prompt = sum(int(r.get("prompt_n") or 0) for r in generated.values())
    total_pred = sum(int(r.get("predicted_n") or 0) for r in generated.values())
    return {
        "workspace": str(ws),
        "fanout": fanout,
        "tests_per_invariant": tests_per_invariant,
        "min_mutation_score": min_mutation_score,
        "min_valid_mutants": min_valid_mutants,
        "coverage_enabled": coverage,
        "generation_wall_s": gen_s,
        "validation_wall_s": val_s,
        "aggregate_prompt_tokens": total_prompt,
        "aggregate_predicted_tokens": total_pred,
        "aggregate_pred_tok_s": round(total_pred / gen_s, 2) if gen_s > 0 else None,
        "summary": summarize(results),
        "invariants": results,
        "raw_generations": {k: {"raw": v.get("raw"), "wall_s": v.get("wall_s"),
                               "predicted_n": v.get("predicted_n")}
                            for k, v in generated.items()},
    }


# --------------------------------------------------------------------------
# HTTP chat (only used by the CLI; keeps this module importable without the harness)
# --------------------------------------------------------------------------
def http_chat(port: int, messages: list[dict], n_predict: int,
              timeout: float = 600.0, *, temperature: float | None = None,
              top_k: int | None = None, seed: int | None = None,
              thinking: bool | None = None, grammar: str | None = None) -> dict:
    if thinking is None:
        thinking = os.environ.get("INVARIANT_THINKING", "1") != "0"
    body = {
        "model": os.environ.get("HARNESS_CHAT_MODEL", "local-model"),
        "messages": messages,
        "max_tokens": int(n_predict),
        "temperature": float(temperature if temperature is not None
                             else os.environ.get("INVARIANT_TEMP", "0.3")),
        "top_k": int(top_k if top_k is not None else 20),
        "seed": int(seed if seed is not None else os.environ.get("INVARIANT_SEED", "0")),
        "stream": False,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    if grammar:
        body["grammar"] = grammar
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    choice = (d.get("choices") or [{}])[0] if isinstance(d, dict) else {}
    msg = choice.get("message") or {}
    return {"content": msg.get("content") or "",
            "timings": d.get("timings") or {},
            "finish_reason": choice.get("finish_reason"),
            "wall_s": round(time.time() - t0, 3)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--invariants-file", required=True,
                    help="JSON list of invariant strings/objects, or a design JSON with an 'invariants' list")
    ap.add_argument("--out", default="")
    ap.add_argument("--port", type=int, default=0,
                    help="llama-server port; omit with --dry-run")
    ap.add_argument("--fanout", type=int, default=DEFAULT_FANOUT)
    ap.add_argument("--n-predict", type=int, default=N_PREDICT)
    ap.add_argument("--tests-per-invariant", type=int, default=DEFAULT_TESTS_PER_INVARIANT)
    ap.add_argument("--min-mutation-score", type=float, default=DEFAULT_MIN_MUTATION_SCORE)
    ap.add_argument("--min-valid-mutants", type=int, default=3,
                    help="minimum number of applicable mutants before an invariant "
                         "can be judged enforced")
    ap.add_argument("--coverage", type=int, default=0,
                    help="measure target line coverage with stdlib trace")
    ap.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
    ap.add_argument("--dry-run", action="store_true",
                    help="normalize and print prompts without calling a model")
    args = ap.parse_args(argv)

    ws = Path(args.workspace).resolve()
    if not ws.exists():
        raise SystemExit(f"workspace missing: {ws}")
    invs = json.loads(Path(args.invariants_file).read_text(encoding="utf-8"))
    if isinstance(invs, dict):
        invs = invs.get("invariants") or []
    norm = normalize_invariants(invs)
    if args.dry_run:
        print(json.dumps({"n": len(norm), "invariants": norm}, indent=1))
        for inv in norm:
            msgs = build_generation_prompt(inv, ws, args.tests_per_invariant)
            print(f"\n==== {inv['id']} prompt chars: {sum(len(m['content']) for m in msgs)}")
            print(msgs[1]["content"][:600])
        return 0
    if not args.port:
        raise SystemExit("--port is required unless --dry-run")
    report = build_report(
        lambda msgs, n: http_chat(args.port, msgs, n), invs, ws,
        fanout=args.fanout, n_predict=args.n_predict,
        tests_per_invariant=args.tests_per_invariant,
        min_mutation_score=args.min_mutation_score,
        min_valid_mutants=args.min_valid_mutants,
        coverage=bool(args.coverage), min_coverage=args.min_coverage)
    text = json.dumps(report, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print("WROTE", args.out)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
