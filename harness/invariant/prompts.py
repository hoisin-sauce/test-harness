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
                     RecursionError, MemoryError, OverflowError)
_JSON_ERRORS = (ValueError, TypeError)
_IMPORT_LOOKUP_ERRORS = (ImportError, AttributeError, ValueError)
_PROMPT_ERRORS = _AST_PARSE_ERRORS + (OSError, ImportError)

GENERATOR_SYS = (
    "You encode ONE invariant as executable pytest functions for a Python "
    "repository. Rules: import only from the target package and the standard "
    "library; never use the network; use tmp_path or tempfile for any state; "
    "assert real behavior with concrete values (no tautologies, no assert "
    "True); every test must FAIL if the invariant is violated. Use typed "
    "Python: annotate generated test function parameters and return values "
    "(`-> None`), helper functions and fake classes with Python 3 type hints "
    "(`list[str]`, `dict[str, int]`, etc.), importing only standard-library "
    "`typing`/`collections.abc` when needed; annotations must be valid at "
    "runtime and reference no undeclared symbols. Use exactly the "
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
    "pytest.raises(SpecificError). Case completeness: for every stated "
    "constraint in the public contract, include at least one representative "
    "of each disallowed class and one valid boundary value; for a defaulted "
    "parameter include an omitted-default call with an input where the "
    "default affects the result; for every stated exception or classification "
    "include one case per distinct class; branch isolation: for every stated validation, rejection, transition or selection rule construct a case where that rule is the sole deciding condition with all other stated preconditions satisfied or non-triggering; never rely on a state that already triggers a different rejection branch (no masking); assert both the documented outcome and any documented state or unchanged state; for stated membership, identity, ordering or position behavior cover representative positions/states (first/middle/last or present/absent as applicable) instead of only one default setup; include one row per distinct decision branch, parameterize repetitive rows into parametrized "
    "tests. Partition coverage: every negative case must violate exactly the targeted condition while all other stated preconditions, types, ranges and membership requirements are satisfied and non-masking (one-fault negative); for OR/AND condition groups (contradictory branch combinations) isolate each disjunct so the others are inert; test boundary neighborhoods (below/exact/above, immediate neighbors, and interior/far extremes when public rules imply a range); cover quantifier/class partitions (zero/one/two occurrences plus each stated allowed and excluded class); test transformation boundaries (clipping, trimming, normalization, or mapping at input edges and the resulting transformed value); repeat rejected/invalid/repeated operations in equivalent states and interleave operations to catch state reset; derive a partition grid (valid/invalid, present/absent, empty/non-empty, boundary classes) and cover at least one row per relevant cell with parametrization. When a test defines a pure reference helper or reference expectation for a result, derive every assertion about that result from that same helper or public rule; never add independent hand-written secondary assertions that can contradict it or overgeneralize a boundary clause into a broader property. Do not infer or assert uniqueness/deduplication, dictionary key iteration order, or exact concrete types unless the public contract text explicitly requires them; every added constraint must trace to a verbatim public clause. Derive expected callback, side-effect and call sequences from the scripted response sequence and documented control flow, not from configured limit or attempt parameters. For symmetry, permutation or derived-input assertions, bind arguments explicitly to the public signature's parameter names/positions and ensure transformed inputs remain in the documented input domain; never reorder arguments ad hoc. Test-local authoring: for builtin-type fake subclasses use a pass-through subclass (for example `class MyStr(str): pass`) or define `__new__` returning the base constructor result; do not implement `__init__` calling `super().__init__(value)` for immutable builtins. When checking input non-mutation or shallow-copy behavior, snapshot every nested input before the call with `copy.deepcopy` or an independent copy preserving each container's exact type, and compare against that snapshot rather than a rebuilt list/tuples. Derive exact expected values (including arithmetic or time conversions) from the stated public rule instead of guessing. Cover every public "
    "callable in the source "
    "at least once; do not spend all tests on one method while another is "
    "untested. Write several tests: at least one positive test, one negative "
    "test (the violation must raise/return the documented failure), and a "
    "property-style test looping over an input matrix when the invariant "
    "quantifies over inputs (never, always, only, exactly once). Also propose "
    "3-6 counterexample mutations (small local source edits that violate THIS "
    "invariant), covering distinct misreadings: wrong state update, wrong "
    "return value, boundary/off-by-one, ordering, normalization, "
    "default/optional handling; the tests must catch them. Each entry in "
    "tests must contain exactly ONE top-level test_ function (shared imports "
    "and helpers may accompany it); never pack multiple test functions into "
    "one code string. Reply with ONLY JSON: "
    '{"tests": [{"name": "test_...", "kind": "positive|negative|property", '
    '"code": "def test_...(): ..."}], '
    '"mutations": [{"description": "...", "edits": [{"path": "relative/path.py", '
    '"find": "exact existing text", "replace": "replacement text"}]}]}'
)

BLIND_GENERATOR_SYS = (
    "You encode ONE invariant as executable pytest functions for a Python "
    "package using ONLY the supplied public contract and invariant. Rules: "
    "import only from the exact contract package/modules and the standard "
    "library; never use the network; use tmp_path or tempfile for any state; "
    "assert real behavior with concrete checks (no tautologies, no assert "
    "True); every test must FAIL if the invariant is violated. Use typed "
    "Python: annotate generated test function parameters and return values "
    "(`-> None`), helper functions and fake classes with Python 3 type hints "
    "(`list[str]`, `dict[str, int]`, etc.), importing only standard-library "
    "`typing`/`collections.abc` when needed; annotations must be valid at "
    "runtime and reference no undeclared symbols. Assertion "
    "priority: (1) prefer relational/invariant assertions derived from a "
    "public contract formula/rule or a stated relation (equivalence, "
    "idempotence, round-trip, ordering, membership, length, state transition, "
    "unchanged state, or copy isolation); compute expected values from the "
    "inputs when a formula/rule is provided; (2) use exact literal expected "
    "values only when the contract or invariant explicitly states that exact "
    "value/example, or when no documented relation can express it; never "
    "hardcode an output derivable from a public formula. Case completeness: "
    "for every stated constraint in the public contract, include at least one "
    "representative of each disallowed class and one valid boundary value; "
    "for a defaulted parameter include an omitted-default call with an input "
    "where the default affects the result; for every documented exception or "
    "classification include one case per distinct class; branch isolation: for every stated validation, rejection, transition or selection rule construct a case where that rule is the sole deciding condition with all other stated preconditions satisfied or non-triggering; never rely on a state that already triggers a different rejection branch (no masking); assert both the documented outcome and any documented state or unchanged state; for stated membership, identity, ordering or position behavior cover representative positions/states (first/middle/last or present/absent as applicable) instead of only one default setup; include one row per distinct decision branch, parameterize repetitive rows into parametrized "
    "tests. Partition coverage: every negative case must violate exactly the targeted condition while all other stated preconditions, types, ranges and membership requirements are satisfied and non-masking (one-fault negative); for OR/AND condition groups (contradictory branch combinations) isolate each disjunct so the others are inert; test boundary neighborhoods (below/exact/above, immediate neighbors, and interior/far extremes when public rules imply a range); cover quantifier/class partitions (zero/one/two occurrences plus each stated allowed and excluded class); test transformation boundaries (clipping, trimming, normalization, or mapping at input edges and the resulting transformed value); repeat rejected/invalid/repeated operations in equivalent states and interleave operations to catch state reset; derive a partition grid (valid/invalid, present/absent, empty/non-empty, boundary classes) and cover at least one row per relevant cell with parametrization. When a test defines a pure reference helper or reference expectation for a result, derive every assertion about that result from that same helper or public rule; never add independent hand-written secondary assertions that can contradict it or overgeneralize a boundary clause into a broader property. Do not infer or assert uniqueness/deduplication, dictionary key iteration order, or exact concrete types unless the public contract text explicitly requires them; every added constraint must trace to a verbatim public clause. Derive expected callback, side-effect and call sequences from the scripted response sequence and documented control flow, not from configured limit or attempt parameters. For symmetry, permutation or derived-input assertions, bind arguments explicitly to the public signature's parameter names/positions and ensure transformed inputs remain in the documented input domain; never reorder arguments ad hoc. Test-local authoring: for builtin-type fake subclasses use a pass-through subclass (for example `class MyStr(str): pass`) or define `__new__` returning the base constructor result; do not implement `__init__` calling `super().__init__(value)` for immutable builtins. When checking input non-mutation or shallow-copy behavior, snapshot every nested input before the call with `copy.deepcopy` or an independent copy preserving each container's exact type, and compare against that snapshot rather than a rebuilt list/tuples. Derive exact expected values (including arithmetic or time conversions) from the stated public rule instead of guessing. Use only the "
    "module, class, function, method, parameter, keyword-only, default, "
    "exception, constant, protocol, attribute and field names present in the "
    "public contract, invariant, target and covers. Never invent placeholder "
    "modules, alternate field names, extra helper methods, validation branches, "
    "exception classes, return values, or private/underscore attributes. Assert "
    "ONLY behavior explicitly required by the invariant or the binding public "
    "contract; do not assert unstated return values, validation, copy/alias or "
    "purity semantics, ordering, or exceptions. Require a negative/expected-"
    "failure test ONLY when the contract or invariant explicitly states failure "
    "behavior, and use the exact named exception class. Test copy/alias "
    "independence only when explicitly stated. Any call expected to raise must "
    "be wrapped in try/except SpecificError or pytest.raises(SpecificError). "
    "Cover only the symbols required by the invariant/target/covers, not "
    "unrelated exports. Write the minimum number of test functions needed to "
    "cover every REQUIRED clause obligation at least once (the requested count "
    "is not a target to pad to); one function may cover multiple required "
    "clauses when they share setup and observation. Do not write standalone "
    "tests for OPTIONAL hint obligations or speculative edge cases. Add more "
    "functions only when distinct stated clauses or incompatible "
    "setup/observation modes require them. When several inputs exercise the "
    "same target, obligation and assertion path, consolidate them into ONE "
    "test function using @pytest.mark.parametrize or a loop over case tuples "
    "with fresh objects/state per row and readable row ids; do not emit one "
    "test function per literal input. For table-driven tests you may also "
    "provide a structured parametrize object {\"params\":[\"a\",\"b\"], "
    "\"rows\":[{\"args\":[1,2],\"id\":\"case1\"}]} instead of writing the "
    "decorator by hand; the harness renders valid pytest parametrize code. "
    "Before replying, self-check: every literal parametrize row has exactly "
    "the declared number of tuple/list values, every test argument is "
    "parametrized or a known pytest fixture, imports come only from the public "
    "contract, metadata ids exist, and each row creates fresh state. Also "
    "verify every test-local arithmetic, slicing, parsing, or helper "
    "expression succeeds for every parametrized row without raising before "
    "the target call. Each "
    "entry in tests must contain exactly ONE top-level test_ function (shared "
    "imports and helpers may accompany it); never pack multiple test functions "
    "into one code string. "
    "Give every test these JSON fields: "
    "name, kind (positive|negative|property), intent (stable obligation id from "
    "the obligation card), covers (list of obligation ids it covers), group "
    "(consolidation group id), and code. Also propose 3-6 counterexample "
    "mutations only when useful: small local source edits that violate THIS "
    "invariant; the tests must catch them. Reply with ONLY JSON: "
    '{"tests": [{"name": "test_...", '
    '"kind": "positive|negative|property", '
    '"intent": "I1:clause:1", "covers": ["I1:clause:1"], '
    '"group": "validation", "code": "def test_...(): ..."}], '
    '"mutations": [{"description": "...", "edits": [{"path": "relative/path.py", '
    '"find": "exact existing text", "replace": "replacement text"}]}]}'
)

# Network-capable modules/submodules. Pure-stdlib data modules such as
# urllib.parse or http.HTTPStatus are allowed under the general rule that
# tests may import pure standard-library utilities.
BANNED_IMPORTS = {
    "requests", "httpx", "socket", "aiohttp", "websocket", "websockets",
    "ftplib", "smtplib", "urllib.request", "urllib.error", "http.client",
    "http.server",
}
_NETWORK_ROOTS = {"requests", "httpx", "socket", "aiohttp", "websocket",
                  "websockets", "ftplib", "smtplib"}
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
    """Repair missing/placeholder imports mechanically from target modules.

    Handles all declared target files, injects imports only when the symbol is
    not bound at module scope (local shadowing does not suppress imports for
    other functions), and is workspace/stdlib based rather than host-env
    dependent.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    targets = target_files(inv, ws)
    if not targets:
        return code
    specs: list[tuple[str, set[str], Path]] = []
    for target in targets:
        try:
            rel = target.relative_to(ws).as_posix()
        except ValueError:
            continue
        if rel.endswith("/__init__.py"):
            mod_name = rel[:-len("/__init__.py")].replace("/", ".")
        elif rel == "__init__.py":
            mod_name = ws.name
        else:
            mod_name = (rel[:-3].replace("/", ".") if rel.endswith(".py")
                        else rel.replace("/", "."))
        public = _public_target_symbols(target)
        if public:
            specs.append((mod_name, set(public), target))
    if not specs:
        return code
    all_public = set().union(*(pub for _mod, pub, _path in specs))
    import builtins
    import sys

    def module_exists(name: str) -> bool:
        base = ws / name.replace(".", "/")
        if base.with_suffix(".py").is_file() or (base / "__init__.py").is_file():
            return True
        root = name.split(".", 1)[0]
        return root in getattr(sys, "stdlib_module_names", set())

    def target_names(target: ast.AST) -> list[str]:
        if isinstance(target, ast.Name):
            return [target.id]
        if isinstance(target, (ast.Tuple, ast.List)):
            out: list[str] = []
            for elt in target.elts:
                out.extend(target_names(elt))
            return out
        if isinstance(target, ast.Starred):
            return target_names(target.value)
        return []

    module_bound: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for al in stmt.names:
                module_bound.add(al.asname or al.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom):
            for al in stmt.names:
                module_bound.add(al.asname or al.name)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef)):
            module_bound.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                module_bound.update(target_names(target))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            module_bound.add(stmt.target.id)
    changed = False
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            names = [al.name for al in n.names if al.name != "*"]
            if not module_exists(n.module) and names                     and all(x in all_public for x in names):
                for mod_name, pub, _path in specs:
                    if all(x in pub for x in names):
                        n.module = mod_name
                        changed = True
                        break
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)
            and isinstance(n.ctx, ast.Load)}
    builtin_names = set(dir(builtins))
    new_nodes: list[ast.stmt] = []
    add_pytest = False
    for mod_name, pub, _path in specs:
        needed = sorted(x for x in pub
                        if x in used and x not in module_bound
                        and x not in builtin_names)
        if not needed:
            continue
        public_aliases: set[str] = set()
        star_import = False
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level == 0 \
                    and n.module == mod_name:
                for al in n.names:
                    if al.name == "*":
                        star_import = True
                    public_aliases.add(al.asname or al.name)
        if star_import:
            continue
        missing = [x for x in needed if x not in public_aliases]
        if missing:
            new_nodes.append(ast.ImportFrom(
                module=mod_name,
                names=[ast.alias(name=x) for x in missing], level=0))
            changed = True
    if "pytest" in used and "pytest" not in module_bound:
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
        while (idx < len(tree.body) and isinstance(tree.body[idx],
                                                   ast.ImportFrom)
               and tree.body[idx].module == "__future__"):
            idx += 1
        tree.body[idx:idx] = new_nodes
    try:
        new_code = ast.unparse(tree)
    except _AST_PARSE_ERRORS:
        return code
    return new_code


GOLD_EXEMPLAR = '''
EXAMPLE (a similar invariant, written in schema-only form to the expected
standard - positive, negative, boundary, fresh-object and reference-free
property matrix - plus mutants, each a plausible misreading):

INVARIANT: <API symbol and signature from the public contract> returns a value
whose observable relation is stated by the public formula/rules; inputs outside
the documented constraint domain raise or return the documented failure; any
documented state/immutability rule holds for fresh objects.

TEST CODE (derive every identifier from the public contract; these are
placeholders only, never literal names to import):

from <contract-package>.<contract-module> import <contract-symbol>

def test_<positive_behavior>() -> None:
    # Call <contract-symbol> with documented valid inputs and assert the
    # exact relation/formula or contract-stated value, not a guessed constant.
    ...

def test_<negative_behavior>() -> None:
    # For each stated constraint class, construct a fresh invalid input and
    # assert the documented exception with pytest.raises(<DocumentedError>)
    # or try/except <DocumentedError>, and verify documented state is unchanged.
    ...

def test_<property_matrix>() -> None:
    # Loop/parametrize over a small matrix covering stated boundary classes;
    # assert only relations derived from the public contract and use fresh
    # inputs/objects per row.
    ...

MUTANTS:
- <one plausible local source edit violating a stated return/value relation>
- <one plausible edit violating a stated validation/boundary class>
- <one plausible edit violating a stated state, ordering or default rule>

Write tests of THIS depth and shape for the invariant above: small independent
tests, fresh objects per test, no shared mutable state, plain fake objects
instead of unittest.mock, and every clause covered by at least one test. Use
only the public contract's exact names; do not copy placeholder names.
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


def build_blind_generation_prompt(
        inv: dict,
        tests_per_invariant: int = DEFAULT_TESTS_PER_INVARIANT,
        *,
        contract_card: str = "",
        contract_json: str = "",
        obligation_card: str = "") -> list[dict]:
    """Build a source-blind prompt from public contract/invariant metadata only."""
    covers = ", ".join(str(x) for x in (inv.get("covers") or [])) or "(none)"
    target = inv.get("target") or "(derive only from the public contract and invariant)"
    count = max(1, int(tests_per_invariant))
    user = (
        f"INVARIANT {inv.get('id', 'I1')}: {inv.get('statement', '')}\n"
        f"TARGET: {target}\n"
        f"COVERS: {covers}\n"
        f"Write at least {count} test function(s) only when at least {count} "
        "distinct REQUIRED clause obligations need separate setup or "
        "observation; otherwise write the minimum number needed to cover every "
        "REQUIRED clause obligation at least once (never pad to the count). "
        "Cover every public symbol named by INVARIANT/TARGET/COVERS; include at least one concrete test per exported symbol and keep each test compact and non-duplicative, respecting omitted defaults. Derive every expected value from the stated rules. For rules with formulas, ordering, iteration, or transformation semantics, implement a small pure reference helper in the test from the stated rule and compare the function result to that helper instead of hand-coding guessed values; if public examples exist, verify the helper against them. For each stated validation or constraint rule, include a distinguishing negative case that violates exactly that rule while satisfying every other stated rule; never place a valid input in a raises/negative test. Branch isolation: for every stated validation, rejection, transition or selection rule construct a case where that rule is the sole deciding condition with all other stated preconditions satisfied or non-triggering (no masking); assert both the documented outcome and any documented state or unchanged state when public text states it; for stated membership, identity, ordering or position behavior cover representative positions/states instead of only the default/first setup; include one row per distinct decision branch and parameterize repetitive rows. Partition coverage: every negative case must violate exactly the targeted condition while all other stated preconditions, types, ranges and membership requirements are satisfied and non-masking (one-fault negative); for OR/AND condition groups (contradictory branch combinations) isolate each disjunct with the other disjuncts inert; test boundary neighborhoods (below/exact/above, immediate neighbors, interior/far extremes when public rules imply a range); cover quantifier/class partitions (zero/one/two occurrences and each stated allowed or excluded class); test transformation boundaries (clipping, trimming, normalization, or mapping at input edges and the resulting transformed value); repeat rejected/invalid/repeated operations in equivalent states and interleave operations to catch state reset; derive a partition grid and cover at least one row per relevant cell using parametrization. Cover each stated boundary, transition, and observable state or return property with concrete assertions. Use `_` for loop variables that are not otherwise referenced. Do not write standalone tests for OPTIONAL hint obligations. "
        "Add more test functions only when distinct stated clauses or incompatible setup/observation modes require them; consolidate repetitive input matrices into @pytest.mark.parametrize or a looped case table inside one test function. "
        "Prefer relational/invariant assertions derived from public contract formulas or stated relations over hardcoded literal expected values.\n"
    )
    if contract_card.strip():
        user += "\n" + contract_card.strip() + "\n"
    if contract_json.strip():
        user += (
            "\nPUBLIC API CONTRACT JSON (binding public contract data; the "
            "rendered public API card above is the readable reference):\n"
            + contract_json.strip() + "\n")
    if obligation_card.strip():
        user += "\n" + obligation_card.strip() + "\n"
    user += ("\nReply with ONLY the JSON tests+mutations object now. Include "
             "intent, covers and group metadata on every test.")
    return [{"role": "system", "content": BLIND_GENERATOR_SYS},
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
                entry = {
                    "name": str(t.get("name") or f"test_{len(tests) + 1}"),
                    "kind": str(t.get("kind") or "positive"),
                    "code": t["code"],
                }
                intent = t.get("intent") or t.get("obligation")
                if isinstance(intent, str) and intent.strip():
                    entry["intent"] = intent.strip()
                group = t.get("group")
                if isinstance(group, str) and group.strip():
                    entry["group"] = group.strip()
                parametrize_spec = t.get("parametrize")
                if isinstance(parametrize_spec, dict):
                    entry["parametrize"] = parametrize_spec
                covers = t.get("covers")
                if isinstance(covers, str) and covers.strip():
                    covers = [covers.strip()]
                if isinstance(covers, (list, tuple)):
                    vals = [str(x).strip() for x in covers if str(x).strip()]
                    if vals:
                        entry["covers"] = vals
                tests.append(entry)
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
    except _AST_PARSE_ERRORS as exc:
        return [f"syntax: {type(exc).__name__}: {str(exc)[:160]}"]
    probs: list[str] = []
    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    has_test_func = any(f.name.startswith("test_") for f in funcs)
    if not has_test_func:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                if any(isinstance(item, (ast.FunctionDef,
                                         ast.AsyncFunctionDef))
                       and item.name.startswith("test_")
                       for item in node.body):
                    has_test_func = True
                    break
    if not has_test_func:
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
                    if re.search(r"\b(raises|warns|assertRaises|"
                                 r"assertWarns|expect_raises|expect_error)\b",
                                 src, re.I):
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
    from .support.local_attribute_guards import local_attribute_problems
    for item in local_attribute_problems(code).get("blocking") or []:
        probs.append(str(item.get("message") or "undefined attribute access"))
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
        if not (isinstance(node.test, ast.Constant)
                and not node.test.value):
            return False
        cur: ast.AST = node
        try_parent: ast.Try | None = None
        location = ""
        handler_node: ast.ExceptHandler | None = None
        conditional_ok = False
        with_raises = False
        dead_branch = False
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
            if isinstance(parent, ast.With):
                for item in parent.items:
                    try:
                        src = ast.unparse(item.context_expr)
                    except _AST_PARSE_ERRORS:
                        src = ""
                    if re.search(r"\b(raises|warns|assertRaises|"
                                 r"assertWarns)\b", src):
                        with_raises = True
            if isinstance(parent, ast.If):
                # definitely-dead branches (e.g. `if False: ... assert False`)
                if isinstance(parent.test, ast.Constant):
                    if not parent.test.value:
                        dead_branch = True
                else:
                    # Reachable conditional failure sentinel only when the
                    # condition itself depends on an exercised call or a
                    # value derived from one (e.g. ``if not accepts(x)`` or
                    # ``ok = accepts(x); if not ok``).
                    cond_text = ""
                    try:
                        cond_text = ast.unparse(parent.test)
                    except _AST_PARSE_ERRORS:
                        cond_text = ""
                    if any(isinstance(sub, ast.Call)
                           for sub in ast.walk(parent.test)):
                        conditional_ok = True
                    else:
                        cond_names = {
                            sub.id for sub in ast.walk(parent.test)
                            if isinstance(sub, ast.Name)}
                        for sub in ast.walk(parent):
                            if isinstance(sub, ast.Assign) \
                                    and any(isinstance(t, ast.Name)
                                            for t in sub.targets) \
                                    and any(isinstance(c, ast.Call)
                                            for c in ast.walk(sub.value)):
                                assigned = {
                                    t.id for t in sub.targets
                                    if isinstance(t, ast.Name)}
                                if assigned & cond_names:
                                    conditional_ok = True
                                    break
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef,
                                   ast.ClassDef)):
                break
            # allow wrapping in loops/with/non-dead conditionals inside a test
            cur = parent
        if dead_branch:
            return False
        if try_parent is None:
            if with_raises:
                return True
            if conditional_ok:
                return True
            return False
        anc = parents.get(try_parent)
        while anc is not None and not isinstance(
                anc, (ast.FunctionDef, ast.AsyncFunctionDef)):
            anc = parents.get(anc)
        if anc is None:
            return False
        if not try_parent.handlers:
            return False
        if location == "handler":
            # A wrong-exception handler asserting failure is a real branch,
            # even when the handler is broad or the try body is a single call.
            return handler_node is not None
        if location == "orelse":
            # try succeeded: failure sentinel is valid when the try body
            # actually exercises a call and handlers are specific.
            if not any(isinstance(sub, ast.Call)
                       for stmt in try_parent.body
                       for sub in ast.walk(stmt)):
                return False
        elif location == "final":
            # finally always executes; an unconditional sentinel there is a
            # tautology regardless of try outcome.
            return False
        body_calls = any(
            isinstance(sub, ast.Call)
            for stmt in try_parent.body for sub in ast.walk(stmt))
        if len(try_parent.body) < 2:
            if not body_calls:
                return False
        for h in try_parent.handlers:
            if _is_broad_handler(h) and not _handler_checks_exception_type(h):
                return False
        return True

    for a in asserts:
        if isinstance(a.test, ast.Constant):
            if _guarded_fallback_assert(a):
                continue
            probs.append("assert on a constant (tautology)")
    def _banned_import_name(full: str) -> bool:
        root = full.split(".", 1)[0]
        if root in _NETWORK_ROOTS or root in BANNED_IMPORTS:
            return True
        return any(full == item or full.startswith(item + ".")
                   for item in BANNED_IMPORTS)

    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            for al in node.names:
                nm = al.name
                if _banned_import_name(nm):
                    names.append(nm)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for al in node.names:
                if al.name == "*":
                    full = module
                else:
                    full = f"{module}.{al.name}" if module else al.name
                # From-importing a pure submodule/name is allowed unless the
                # imported capability itself is network-capable.
                if _banned_import_name(full):
                    names.append(full)
        for nm in names:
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

