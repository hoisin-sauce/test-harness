"""Prompt construction, parsing and static guards for invariant tests."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from .config import (
    DEFAULT_FANOUT,
    DEFAULT_MIN_COVERAGE,
    DEFAULT_MIN_MUTATION_SCORE,
    DEFAULT_TESTS_PER_INVARIANT,
    N_PREDICT,
    PYTEST_TIMEOUT_S,
)

_AST_PARSE_ERRORS = (ValueError, TypeError, SyntaxError, AttributeError,
                     RecursionError, MemoryError)
_JSON_ERRORS = (ValueError, TypeError)
_IMPORT_LOOKUP_ERRORS = (ImportError, AttributeError, ValueError)
_PROMPT_ERRORS = _AST_PARSE_ERRORS + (OSError, ImportError)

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
    "not exist. Do not assume accessors are side-effect free: if the contract "
    "states a read mutates state, avoid using that mutating call to record "
    "order before an order-sensitive assertion; use fresh objects or "
    "documented non-mutating accessors. Test copy/alias independence only "
    "when the contract states returned collections are fresh copies. Any call "
    "expected to raise must be wrapped in try/except SpecificError or "
    "pytest.raises(SpecificError). Cover every public callable in the source "
    "at least once; do not spend all tests on one method while another is "
    "untested. Write several tests: at least one positive test, one negative "
    "test (the violation must raise/return the documented failure), and a "
    "property-style test looping over an input matrix when the invariant "
    "quantifies over inputs (never, always, only, exactly once). Also propose "
    "3-6 counterexample mutations (small local source edits that violate THIS "
    "invariant), covering distinct misreadings: wrong state update, wrong "
    "return value, boundary/off-by-one, ordering, normalization, "
    "default/optional handling; the tests must catch them. Reply with ONLY JSON: "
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
                        except _AST_PARSE_ERRORS:
                            try:
                                shown = ast.unparse(val) if val is not None else "?"
                            except _AST_PARSE_ERRORS:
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
                    except _PROMPT_ERRORS:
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
    except (OSError, SyntaxError, ValueError):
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
        except _IMPORT_LOOKUP_ERRORS:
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
    except _AST_PARSE_ERRORS:
        return code
    return new_code


GOLD_EXEMPLAR = '''
EXAMPLE (a similar invariant, written as a neutral synthetic example to the
expected standard - positive, negative, boundary, fresh-object and
reference-free property matrix - plus mutants, each a plausible misreading):

INVARIANT: indent_block(lines, *, width=4) returns a new list where each input
line is prefixed by width spaces; lines must be a list of strings and width
must be an int >= 1 otherwise ValueError; the input list is not mutated; an
empty list returns [].

TEST CODE:
from demolib.textwrap import indent_block


def test_default_and_positive():
    assert indent_block(["a", "b"]) == ["    a", "    b"]
    assert indent_block(["x"], width=2) == ["  x"]


def test_invalid_width_and_no_mutation():
    lines = ["a"]
    try:
        indent_block(lines, width=0)
        assert False, "width 0 must raise ValueError"
    except ValueError:
        pass
    try:
        indent_block(lines, width=True)
        assert False, "bool width must raise ValueError"
    except ValueError:
        pass
    assert lines == ["a"]


def test_property_matrix():
    for width in (1, 2, 4):
        src = ["a", "b"]
        out = indent_block(src, width=width)
        assert out == [" " * width + line for line in src]
        assert out is not src
        assert src == ["a", "b"]
    assert indent_block([]) == []

MUTANTS:
- return the input list without indenting
- mutate the input list in place
- use width - 1 spaces
- accept width 0
- reject an empty list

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
    "written in the invariant/target/covers; do not assert or construct "
    "synthetic-only fields or derived aliases not named by the invariant. "
    "NEVER call underscore-prefixed/private helpers or internal attributes of "
    "the synthetic module from tests; use only public API or public attributes "
    "named by the invariant/target/covers for setup and observation. When the "
    "invariant states collection comparison semantics (set-like, multiset, "
    "sequence, ordered or unordered), assert those stated semantics rather "
    "than assuming a different order or representation. When only determinism "
    "or stability is required without an explicit order, assert repeated-call "
    "stability rather than a particular synthetic ordering; assert exact order "
    "only when explicitly stated. If the invariant does not state that a call "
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


def _first_complete_json_object(t: str) -> dict | None:
    """Extract the first balanced JSON object from prose/fenced text.

    Uses string/escape-aware brace scanning so braces inside JSON string values
    (for example generated Python code) do not corrupt depth accounting.
    """
    start = t.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(t)):
        ch = t[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                frag = t[start:idx + 1]
                try:
                    obj = json.loads(frag)
                except (ValueError, TypeError):
                    return None
                return obj if isinstance(obj, dict) else None
    return None


def json_obj_lenient(text: object) -> dict | None:
    """Parse a JSON object, tolerating fences/prose and repairing a truncated tail."""
    t = text if isinstance(text, str) else ("" if text is None else str(text))
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except _JSON_ERRORS:
        pass
    complete = _first_complete_json_object(t)
    if isinstance(complete, dict):
        return complete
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
        except _JSON_ERRORS:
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
                    except _AST_PARSE_ERRORS:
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
            except _AST_PARSE_ERRORS:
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

