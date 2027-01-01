"""Obligation-driven test sizing, deduplication and consolidation guards.

No fixed per-invariant test cap is used.  Suites are accepted when generated
tests map to public invariant obligations without redundant duplicate intents,
and repetitive literal-variation tests must be represented as parameterized
or looped cases.  All checks use only public invariants and generated tests.
"""
from __future__ import annotations

import ast
import copy
import re
from collections import Counter

from . import branch_audit as _ba
from . import branch_isolation as _bi
from . import case_obligations as _co
from . import invariant_contract as ic

_MUTATING_HINTS = ("append", "extend", "insert", "remove", "pop", "clear",
                   "update", "add", "discard")
_CONCRETE_HINT_KINDS = frozenset({
    "type_validation", "falsy_defaults", "order_discriminator",
    "normalization", "copy_alias", "idempotence", "boundary",
    "validation_failure", "state_sequence", "precedence",
    "default_values", "deterministic_order",
})
_BOUNDARY_HINT_RE = re.compile(
    r"(?:>=|<=|>|<|\b(?:boundary|limit|bounds?|range|at least|at most)\b)")
_VALIDATION_HINT_RE = re.compile(
    r"\b(?:raise|raises|error|reject|rejects|invalid|must be|otherwise|"
    r"exception)\b")
_STRUCTURED_HINT_FIELDS = ("condition", "condition_text", "expected",
                           "clauses", "families")


def _hint_suffix(oid: str) -> str:
    return _text(oid).rsplit(":", 1)[-1]


def _hint_structured_concrete(ob: dict) -> bool:
    if ob.get("required") is True:
        return True
    if ob.get("concrete") is True or ob.get("derivable") is True:
        return True
    if _text(ob.get("severity")).lower() in ("blocking", "coverage"):
        return True
    return any(ob.get(field) for field in _STRUCTURED_HINT_FIELDS)


def _hint_is_concrete(ob: dict, statement: str) -> bool:
    """Conservative derivability check for structured hint obligations."""
    if _hint_structured_concrete(ob):
        return True
    suffix = _hint_suffix(str(ob.get("id") or ""))
    if suffix not in _CONCRETE_HINT_KINDS:
        return False
    low = str(statement or "").lower()
    if suffix == "boundary":
        return bool(_BOUNDARY_HINT_RE.search(low))
    if suffix == "type_validation":
        return bool(_VALIDATION_HINT_RE.search(low)) and bool(re.search(
            r"\b(?:int|float|str|bool|bytes|dict|list|set|tuple|none|type)\b",
            low))
    return True


def _text(value: object) -> str:
    return str(value or "").strip()


def _covers_of(test: dict) -> list[str]:
    raw = test.get("covers")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    for item in raw:
        value = _text(item)
        if value and value not in out:
            out.append(value)
    return out


def _strip_docstring(node: ast.AST) -> None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                         ast.Module)):
        body = getattr(node, "body", None)
        if body and isinstance(body[0], ast.Expr) \
                and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            del body[0]


def _drop_assert_messages(node: ast.AST) -> None:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assert):
            sub.msg = None


class _Canonicalizer(ast.NodeTransformer):
    """Normalize formatting/names/constants for duplicate-template detection."""

    def __init__(self, *, alpha: bool = False,
                 normalize_constants: bool = False) -> None:
        self.alpha = alpha
        self.normalize_constants = normalize_constants
        self.mapping: dict[str, str] = {}
        self._next = 0
        self._test_idx = 0

    def _bind(self, name: str) -> str:
        if not self.alpha or not name:
            return name
        if name in self.mapping:
            return self.mapping[name]
        self.mapping[name] = f"_v{self._next}"
        self._next += 1
        return self.mapping[name]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        _strip_docstring(node)
        if node.name.startswith("test_"):
            node.name = f"_test_{self._test_idx}"
            self._test_idx += 1
        if self.alpha:
            old_mapping = self.mapping
            self.mapping = {}
            for args in (node.args.posonlyargs, node.args.args,
                         node.args.kwonlyargs):
                for arg in args:
                    arg.arg = self._bind(arg.arg)
            if node.args.vararg is not None:
                node.args.vararg.arg = self._bind(node.args.vararg.arg)
            if node.args.kwarg is not None:
                node.args.kwarg.arg = self._bind(node.args.kwarg.arg)
            node.body = [self.visit(stmt) for stmt in node.body]
            node.decorator_list = [self.visit(d) for d in node.decorator_list]
            node.returns = self.visit(node.returns) if node.returns else None
            self.mapping = old_mapping
            return node
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self.visit_FunctionDef(node)  # type: ignore[arg-type]

    def _rename_target(self, target: ast.AST) -> ast.AST:
        if isinstance(target, ast.Name):
            target.id = self._bind(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            target.elts = [self._rename_target(e) for e in target.elts]
        elif isinstance(target, ast.Starred):
            target.value = self._rename_target(target.value)
        return target

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if self.alpha and isinstance(node.ctx, ast.Load) \
                and node.id in self.mapping:
            node.id = self.mapping[node.id]
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        node.value = self.visit(node.value)
        node.targets = [self._rename_target(t) for t in node.targets]
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        if node.value is not None:
            node.value = self.visit(node.value)
        node.target = self._rename_target(node.target)
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        node.iter = self.visit(node.iter)
        node.target = self._rename_target(node.target)
        node.body = [self.visit(s) for s in node.body]
        node.orelse = [self.visit(s) for s in node.orelse]
        return node

    def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AST:
        return self.visit_For(node)  # type: ignore[arg-type]

    def visit_With(self, node: ast.With) -> ast.AST:
        for item in node.items:
            item.context_expr = self.visit(item.context_expr)
            if item.optional_vars is not None:
                item.optional_vars = self._rename_target(item.optional_vars)
        node.body = [self.visit(s) for s in node.body]
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if self.normalize_constants:
            return ast.Constant(value="<const>")
        return node


def _parsed_tree(code: str) -> ast.Module | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    _strip_docstring(tree)
    return tree


def _canonical_dump(code: str, *, alpha: bool = False,
                    normalize_constants: bool = False) -> str:
    tree = _parsed_tree(code)
    if tree is None:
        return ""
    try:
        transformed = copy.deepcopy(tree)
        _drop_assert_messages(transformed)
        transformed = _Canonicalizer(
            alpha=alpha, normalize_constants=normalize_constants).visit(
                transformed)
        ast.fix_missing_locations(transformed)
        return ast.dump(transformed, include_attributes=False)
    except (ValueError, TypeError, AttributeError, RecursionError):
        return ""


def _test_functions(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [n for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name.startswith("test_")]


def _target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts:
            out.extend(_target_names(elt))
        return out
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return []


def _raises_context(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.With):
            for item in sub.items:
                src = ast.unparse(item.context_expr) if hasattr(ast, "unparse") else ""
                if "raises" in src or "warns" in src:
                    return True
    return False


def _has_check(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assert):
            return True
        if isinstance(sub, ast.Raise) and sub.exc is not None:
            name = sub.exc.id if isinstance(sub.exc, ast.Name) else (
                sub.exc.attr if isinstance(sub.exc, ast.Attribute) else "")
            if name == "AssertionError":
                return True
        if isinstance(sub, ast.Call):
            fn = sub.func
            fname = fn.id if isinstance(fn, ast.Name) else (
                fn.attr if isinstance(fn, ast.Attribute) else "")
            if fname == "fail":
                return True
    return False


def _param_decorator_info(fn) -> tuple[bool, list[str], int | None,
                                        set[str], list[str]]:
    for dec in fn.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        func = dec.func
        name = func.attr if isinstance(func, ast.Attribute) else (
            func.id if isinstance(func, ast.Name) else "")
        if name != "parametrize":
            continue
        names: list[str] = []
        names_known = True
        if dec.args:
            first = dec.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                names = [n.strip() for n in first.value.split(",") if n.strip()]
            elif isinstance(first, (ast.Tuple, ast.List)):
                for elt in first.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        names.append(elt.value.strip())
            else:
                names_known = False
        rows: int | None = None
        row_values: list[list[ast.AST]] = []
        row_exprs: list[ast.AST] = []
        if len(dec.args) > 1 and isinstance(dec.args[1], (ast.List, ast.Tuple)):
            rows = len(dec.args[1].elts)
            row_exprs = list(dec.args[1].elts)
            for elt in row_exprs:
                if isinstance(elt, (ast.Tuple, ast.List)):
                    row_values.append(list(elt.elts))
                else:
                    row_values.append([elt])
        elif len(dec.args) > 1 and isinstance(dec.args[1], ast.Call):
            # e.g. list(zip(...)) -- row count is not statically literal.
            rows = None
        shape_issues: list[str] = []
        if names and row_exprs and len(names) > 1:
            for ridx, elt in enumerate(row_exprs, 1):
                if isinstance(elt, ast.Starred):
                    continue
                if isinstance(elt, ast.Call):
                    f = elt.func
                    is_pytest_param = (
                        isinstance(f, ast.Attribute) and f.attr == "param"
                        and isinstance(f.value, ast.Name)
                        and f.value.id == "pytest")
                    if is_pytest_param:
                        if any(isinstance(a, ast.Starred)
                               for a in elt.args):
                            continue
                        if len(elt.args) != len(names):
                            shape_issues.append(
                                f"parametrize row {ridx} declares "
                                f"{len(names)} parameter(s) but supplies "
                                f"{len(elt.args)} value(s)")
                    # Arbitrary helper calls (including custom param()) are
                    # runtime row factories; leave validation to execution.
                    continue
                if isinstance(elt, (ast.Tuple, ast.List)):
                    if any(isinstance(x, ast.Starred) for x in elt.elts):
                        continue
                    if len(elt.elts) != len(names):
                        shape_issues.append(
                            f"parametrize row {ridx} declares {len(names)} "
                            f"parameter(s) but supplies {len(elt.elts)} value(s)")
                elif isinstance(elt, (ast.Dict, ast.Set, ast.Constant)):
                    # Statically a single non-sequence value for multiple
                    # parameters cannot unpack.
                    shape_issues.append(
                        f"parametrize row {ridx} declares {len(names)} "
                        f"parameter(s) but supplies a non-sequence value")
                # Other expressions (Name, Attribute, Subscript, IfExp, ...)
                # are valid runtime row values; do not guess their shape.
        # A trailing string column consumed only by ids=... or an indirect
        # fixture parameter is metadata/setup, not a body reference.
        label_names: set[str] = set()
        has_ids = any(kw.arg == "ids" for kw in dec.keywords)
        if has_ids and row_values and names:
            for idx, pname in enumerate(names):
                if all(idx < len(row) and isinstance(row[idx], ast.Constant)
                       and isinstance(row[idx].value, str)
                       for row in row_values):
                    label_names.add(pname)
        for kw in dec.keywords:
            if kw.arg != "indirect":
                continue
            if isinstance(kw.value, ast.Constant) and kw.value.value is True:
                label_names.update(names)
            elif isinstance(kw.value, ast.Constant) \
                    and isinstance(kw.value.value, str):
                label_names.add(kw.value.value.strip())
            elif isinstance(kw.value, (ast.List, ast.Tuple)):
                for elt in kw.value.elts:
                    if isinstance(elt, ast.Constant) \
                            and isinstance(elt.value, str):
                        label_names.add(elt.value.strip())
        if not names_known:
            # Variable argnames cannot be resolved statically; still count the
            # decorator and rows, but skip arity/usage assertions.
            return True, [], rows, set(), []
        return True, names, rows, label_names, shape_issues
    return False, [], None, set(), []


def _loop_info(node: ast.For | ast.AsyncFor) -> tuple[list[str], int | None]:
    names = _target_names(node.target)
    rows: int | None = None
    if isinstance(node.iter, (ast.List, ast.Tuple)):
        rows = len(node.iter.elts)
    return names, rows


def _names_used(node: ast.AST) -> set[str]:
    return {sub.id for sub in ast.walk(node)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)}


def _function_structure_problems(test_name: str, fn, issues: list[dict],
                                 warnings: list[dict]) -> tuple[bool, int]:
    """Return (parameterized, row_count) and append structural diagnostics."""
    parameterized = False
    rows_total = 0
    param_ok, param_names, param_rows, label_names, shape_issues = \
        _param_decorator_info(fn)
    if param_ok:
        parameterized = True
        rows_total += max(1, int(param_rows or 1))
        for shape_problem in shape_issues:
            issues.append({
                "test": test_name, "rule": "parametrize_row_shape",
                "message": shape_problem})
        if param_rows is not None and param_rows < 2:
            warnings.append({
                "test": test_name, "rule": "single_row_parametrize",
                "message": "parametrize decorator has fewer than two case rows"})
        body_names = _names_used(ast.Module(body=fn.body, type_ignores=[]))
        checked_names = [
            p for p in param_names
            if p not in label_names and p != "_" and not p.startswith("_")
        ]
        unused_names = [p for p in checked_names if p not in body_names]
        if unused_names and len(unused_names) == len(checked_names):
            for pname in unused_names:
                issues.append({
                    "test": test_name, "rule": "parametrize_arg_unused",
                    "message": f"parametrize argument {pname!r} is not used in "
                               f"the test body"})
        elif unused_names:
            # A trailing/auxiliary label column alongside a used input column
            # is harmless metadata; warn without blocking the suite.
            warnings.append({
                "test": test_name, "rule": "parametrize_auxiliary_unused",
                "message": f"auxiliary parametrize argument(s) "
                           f"{', '.join(unused_names)!r} are unused in the "
                           f"test body"})
    loops = [n for n in ast.walk(fn)
             if isinstance(n, (ast.For, ast.AsyncFor))]
    for loop in loops:
        names, lrows = _loop_info(loop)
        if lrows is not None:
            rows_total += max(1, lrows)
            if lrows < 2:
                warnings.append({
                    "test": test_name, "rule": "single_row_loop",
                    "message": "loop has fewer than two explicit iterations"})
        else:
            rows_total += 1
        body_tree = ast.Module(body=loop.body, type_ignores=[])
        loop_has_check = _has_check(body_tree) or _raises_context(body_tree)
        if loop_has_check and names:
            parameterized = True
        # Only test-driving loops that contain a check are required to use their
        # row variables in a call/assertion; helper computation loops such as
        # calculating an expected prefix are allowed to be internal.
        if not loop_has_check:
            continue
        used_in_check: set[str] = _names_used(ast.Module(
            body=list(loop.body) + list(loop.orelse), type_ignores=[]))
        effective = [n for n in names if n != "_" and not n.startswith("_")]
        if effective and not used_in_check.intersection(effective):
            issues.append({
                "test": test_name, "rule": "loop_variable_unused",
                "message": f"loop variable(s) {', '.join(effective)!r} are not "
                           f"used in the loop body's call, state update, or "
                           f"assertion"})
        # Conservative warning for objects created before a loop and mutated
        # inside the loop (shared cross-row state risk).
        for sub in ast.walk(body_tree):
            if isinstance(sub, ast.Attribute) \
                    and isinstance(sub.value, ast.Name) \
                    and sub.attr in _MUTATING_HINTS:
                warnings.append({
                    "test": test_name,
                    "rule": "loop_mutates_outer_object",
                    "message": f"loop mutates outer object {sub.value.id!r}; "
                               f"prefer fresh state per row unless sequential "
                               f"state is the stated invariant"})
                break
    return parameterized, rows_total


def _obligation_info(invariants: object, contract: object = None) -> dict:
    invs = invariants if isinstance(invariants, (list, tuple)) else []
    all_ids: list[str] = []
    clause_ids: list[str] = []
    hint_ids: list[str] = []
    branch_ids: list[str] = []
    branches: dict[str, str] = {}
    concrete_hints: dict[str, str] = {}
    advisory_hints: dict[str, str] = {}
    branch_alias: dict[str, str] = {}
    case_inv: dict[str, str] = {}
    case_clauses: dict[str, set[str]] = {}
    clauses_by_inv: dict[str, set[str]] = {}
    inv_ids: set[str] = set()
    for inv in invs:
        if not isinstance(inv, dict):
            continue
        inv_id = _text(inv.get("id")) or "I"
        inv_ids.add(inv_id)
        statement = _text(inv.get("statement"))
        try:
            branch_exps = _bi.extract_branch_expectations(
                None, inv, max_items=4)
        except (ValueError, TypeError, KeyError, AttributeError):
            branch_exps = []
        try:
            obs = ic.statement_obligations(inv)
        except (ValueError, TypeError, KeyError):
            obs = []
        clause_owner: dict[str, str] = {}
        branch_seq: list[str] = []
        current_owner = ""
        for idx, ob in enumerate(obs):
            oid = _text(ob.get("id")) or f"{inv_id}:{idx + 1}"
            if oid not in all_ids:
                all_ids.append(oid)
            kind = _text(ob.get("kind"))
            if kind == "clause":
                clause_ids.append(oid)
                clauses_by_inv.setdefault(inv_id, set()).add(oid)
                match = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(",
                                  _text(ob.get("text")))
                if match and match.group(1) not in (
                        "if", "for", "while", "return", "when", "with"):
                    current_owner = match.group(1).lower()
                clause_owner[oid] = current_owner
            elif kind == "branch":
                branch_ids.append(oid)
                branches[oid] = _text(ob.get("text"))
                branch_seq.append(oid)
            elif kind == "hint":
                hint_ids.append(oid)
                if _hint_is_concrete(ob, statement):
                    concrete_hints[oid] = _text(ob.get("text"))
                else:
                    advisory_hints[oid] = _text(ob.get("text"))
        raw_hints = inv.get("hints")
        if isinstance(raw_hints, (list, tuple)):
            for raw in raw_hints:
                if not isinstance(raw, dict):
                    continue
                hid = _text(raw.get("id"))
                if not hid:
                    key = _text(raw.get("key") or raw.get("kind"))
                    hid = f"{inv_id}:hint:{key}" if key else ""
                if not hid or hid in concrete_hints or hid in advisory_hints:
                    continue
                if hid not in all_ids:
                    all_ids.append(hid)
                if hid not in hint_ids:
                    hint_ids.append(hid)
                text = _text(raw.get("text") or raw.get("condition") or "")
                if _hint_structured_concrete(raw):
                    concrete_hints[hid] = text
                else:
                    advisory_hints[hid] = text
        if isinstance(contract, dict):
            try:
                case_obs = _co.derive_case_obligations(contract, inv)
            except (ValueError, TypeError, KeyError, AttributeError):
                case_obs = []
            for ob in case_obs:
                oid = _text(ob.get("id"))
                if not oid:
                    continue
                symbol = _text(ob.get("symbol"))
                leaf = symbol.rsplit(":", 1)[-1].rsplit(".", 1)[-1].lower()
                mapped = {
                    cid for cid, owner in clause_owner.items()
                    if owner and leaf and owner == leaf}
                if not mapped:
                    mapped = set(clauses_by_inv.get(inv_id) or set())
                aliases = [oid]
                if oid.startswith("case:"):
                    aliases.append(oid[len("case:"):])
                for alias in aliases:
                    if alias not in all_ids:
                        all_ids.append(alias)
                    case_inv[alias] = inv_id
                    case_clauses[alias] = set(mapped)
                if _text(ob.get("kind")) == "branch" and branch_seq:
                    bi_data = ob.get("branch_isolation")
                    bi_data = bi_data if isinstance(bi_data, dict) else {}
                    cond = _text(bi_data.get("condition_text")).casefold()
                    outcome = _text(bi_data.get("outcome_text")).casefold()
                    target = None
                    for bidx, exp in enumerate(branch_exps, 1):
                        sid = f"{inv_id}:branch:{bidx}"
                        if sid not in branches:
                            continue
                        if _text(exp.condition_text).casefold() == cond \
                                and _text(exp.outcome_text).casefold() == outcome:
                            target = sid
                            break
                    if target is None and len(branch_seq) == 1:
                        target = branch_seq[0]
                    if target:
                        for alias in aliases:
                            branch_alias[alias] = target
    return {
        "all": all_ids,
        "clauses": clause_ids,
        "hints": hint_ids,
        "branches": branches,
        "all_set": set(all_ids),
        "clause_set": set(clause_ids),
        "hint_set": set(hint_ids),
        "branch_set": set(branch_ids),
        "concrete_hints": concrete_hints,
        "concrete_hint_set": set(concrete_hints),
        "advisory_hints": advisory_hints,
        "advisory_hint_set": set(advisory_hints),
        "branch_alias": branch_alias,
        "case_inv": case_inv,
        "case_clauses": case_clauses,
        "clauses_by_inv": clauses_by_inv,
        "inv_ids": inv_ids,
    }


_CASE_COVER_KINDS = ("constraint", "raises", "default", "branch", "state",
                     "partition")


def _case_cover_inv(cover: str, ob_info: dict) -> str | None:
    """Resolve a case-family obligation ID to its invariant id.

    Generated metadata sometimes omits the leading ``case:`` prefix; accept
    both forms when the invariant id and family kind are valid.
    """
    direct = ob_info.get("case_inv", {}).get(cover)
    if direct:
        return direct
    text = cover[5:] if cover.startswith("case:") else cover
    for kind in _CASE_COVER_KINDS:
        marker = f":{kind}:"
        if marker in text:
            inv_id = text.split(marker, 1)[0]
            if inv_id in ob_info.get("inv_ids", set()):
                return inv_id
            return None
    return None


def deduplicate_tests(tests: list[dict]) -> dict:
    """Remove exact AST-duplicate tests explicitly and merge their metadata."""
    kept: list[dict] = []
    by_key: dict[str, dict] = {}
    deduped: list[dict] = []
    merged_intents = 0
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        code = str(entry.get("code") or "")
        key = _canonical_dump(code, alpha=False, normalize_constants=False)
        if not key:
            kept.append(dict(entry))
            continue
        if key not in by_key:
            copy_entry = dict(entry)
            covers = _covers_of(copy_entry)
            if covers:
                copy_entry["covers"] = covers
            by_key[key] = copy_entry
            kept.append(copy_entry)
            continue
        target = by_key[key]
        merged = False
        old_covers = _covers_of(target)
        new_covers = list(old_covers)
        for cover in _covers_of(entry):
            if cover not in new_covers:
                new_covers.append(cover)
                merged = True
        if new_covers:
            target["covers"] = new_covers
        if not _text(target.get("intent")) and _text(entry.get("intent")):
            target["intent"] = _text(entry.get("intent"))
            merged = True
        if not _text(target.get("group")) and _text(entry.get("group")):
            target["group"] = _text(entry.get("group"))
            merged = True
        if merged:
            merged_intents += 1
        deduped.append({
            "kept": _text(target.get("name")),
            "dropped": _text(entry.get("name")),
            "merged_covers": new_covers,
        })
    return {
        "tests": kept,
        "deduped": deduped,
        "deduped_count": len(deduped),
        "merged_intents": merged_intents,
    }


def check_test_structure(tests: list[dict], invariants: object = None,
                         *, require_metadata: bool = False,
                         contract: object = None) -> dict:
    """Validate test structure, obligation mapping and non-duplicate intents."""
    issues: list[dict] = []
    warnings: list[dict] = []
    stats: Counter = Counter()
    parsed: list[tuple[dict, ast.Module | None, bool, int]] = []
    ob_info = _obligation_info(invariants, contract)
    required_clauses = ob_info["clause_set"]
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        name = _text(entry.get("name")) or "test"
        stats["tests"] += 1
        code = str(entry.get("code") or "")
        tree = _parsed_tree(code)
        param = False
        rows = 0
        if tree is None:
            issues.append({
                "test": name, "rule": "syntax_error",
                "message": "test code is not parseable Python"})
            parsed.append((entry, None, False, 0))
            continue
        funcs = _test_functions(tree)
        stats["test_functions"] += max(1, len(funcs))
        for fn in funcs:
            fparam, frows = _function_structure_problems(name, fn, issues, warnings)
            param = param or fparam
            rows += frows
        if param:
            stats["parameterized_functions"] += 1
        stats["parameter_rows"] += rows if rows else 1
        parsed.append((entry, tree, param, rows))

    # Metadata and obligation coverage.
    metadata_tests = 0
    for entry, tree, _param, _rows in parsed:
        name = _text(entry.get("name")) or "test"
        covers = _covers_of(entry)
        intent = _text(entry.get("intent"))
        if covers or intent:
            metadata_tests += 1
        if require_metadata:
            if not intent:
                issues.append({
                    "test": name, "rule": "missing_test_metadata",
                    "severity": "coverage",
                    "message": "blind generated tests require an intent id"})
            if not covers:
                issues.append({
                    "test": name, "rule": "missing_test_metadata",
                    "severity": "coverage",
                    "message": "blind generated tests require a non-empty covers list"})
        if covers and invariants is not None and ob_info["all_set"]:
            unknown = [
                c for c in covers
                if c not in ob_info["all_set"]
                and _case_cover_inv(c, ob_info) is None]
            if unknown:
                issues.append({
                    "test": name, "rule": "unknown_obligation",
                    "message": f"covers references unknown obligation id(s): "
                               f"{', '.join(unknown)}"})
    if require_metadata and required_clauses:
        covered: set[str] = set()
        per_clause: Counter = Counter()
        hint_only_tests = 0
        unmapped_tests = 0
        multi_clause_tests = 0
        for entry, _tree, _param, _rows in parsed:
            covers = _covers_of(entry)
            required_hits: list[str] = []
            for c in covers:
                if c in ob_info["clause_set"]:
                    required_hits.append(c)
                else:
                    c_inv = _case_cover_inv(c, ob_info)
                    if c_inv:
                        mapped = ob_info.get("case_clauses", {}).get(c)
                        if not mapped:
                            mapped = ob_info["clauses_by_inv"].get(c_inv, set())
                        required_hits.extend(sorted(mapped))
            required_hits = list(dict.fromkeys(required_hits))
            covered.update(
                c for c in covers
                if c in ob_info["all_set"]
                or _case_cover_inv(c, ob_info) is not None)
            covered.update(required_hits)
            for c in covers:
                alias = ob_info["branch_alias"].get(c)
                if alias:
                    covered.add(alias)
            for cid in required_hits:
                per_clause[cid] += 1
            if len(required_hits) >= 2:
                multi_clause_tests += 1
            if not required_hits:
                name = _text(entry.get("name")) or "test"
                if covers and all(c in ob_info["hint_set"] for c in covers):
                    hint_only_tests += 1
                    warnings.append({
                        "test": name, "rule": "hint_only_test",
                        "message": "test covers only optional hint obligation(s) "
                                   "and no required invariant clause; optional "
                                   "hints must not be standalone tests"})
                elif covers:
                    unmapped_tests += 1
                    warnings.append({
                        "test": name, "rule": "unmapped_test",
                        "message": "test covers no required invariant clause; "
                                   "map it to a REQUIRED clause or remove it"})
        uncovered = sorted(required_clauses - covered)
        if uncovered:
            issues.append({
                "test": "", "rule": "uncovered_obligation",
                "severity": "coverage",
                "message": f"applicable clause obligation(s) have no test: "
                           f"{', '.join(uncovered)}"})
        stats["covered_clauses"] = len(required_clauses & covered)
        stats["uncovered_clauses"] = len(uncovered)
        stats["covered_hints"] = len(ob_info["hint_set"] & covered)
        stats["uncovered_hints"] = len(ob_info["hint_set"] - covered)
        stats["required_clause_count"] = len(required_clauses)
        stats["covered_required_clause_count"] = len(required_clauses & covered)
        stats["hint_only_tests"] = hint_only_tests
        stats["unmapped_tests"] = unmapped_tests
        stats["multi_clause_tests"] = multi_clause_tests
        stats["tests_per_required_clause"] = round(
            sum(per_clause.values()) / max(1, len(required_clauses)), 3)
        evidence_hints: set[str] = set()
        for entry, _tree, _param, _rows in parsed:
            for hid in ob_info["concrete_hint_set"] - covered:
                if _ba.hint_evidence_in_code(entry.get("code"), hid):
                    evidence_hints.add(hid)
        covered_effective = covered | evidence_hints
        stats["covered_hints"] = len(ob_info["hint_set"] & covered_effective)
        stats["uncovered_hints"] = len(ob_info["hint_set"] - covered_effective)
        missing_branch = sorted(ob_info["branch_set"] - covered)
        missing_concrete = sorted(
            ob_info["concrete_hint_set"] - covered_effective)
        for kind, missing in (("branch", missing_branch),
                              ("concrete_hint", missing_concrete)):
            if not missing:
                continue
            issues.append({
                "test": "", "rule": "uncovered_obligation",
                "severity": "coverage", "obligation_kind": kind,
                "obligation_ids": missing,
                "message": f"derivable {kind} obligation(s) have no "
                           f"explicit test row/covers: {', '.join(missing)}"})
        for hid in sorted(ob_info["advisory_hint_set"] - covered):
            warnings.append({
                "test": "", "rule": "uncovered_advisory_hint",
                "severity": "advisory", "obligation_id": hid,
                "message": "optional/ambiguous hint has no explicit coverage; "
                           "advisory only"})
        stats["concrete_hint_count"] = len(ob_info["concrete_hint_set"])
        stats["covered_concrete_hints"] = len(
            ob_info["concrete_hint_set"] & covered_effective)
        stats["uncovered_concrete_hints"] = len(missing_concrete)
        stats["branch_obligation_count"] = len(ob_info["branch_set"])
        stats["covered_branch_obligations"] = len(
            ob_info["branch_set"] & covered)
        stats["uncovered_branch_obligations"] = len(missing_branch)

    # Group metadata-bearing tests to require consolidation of literal variants.
    groups: dict[tuple, list[tuple[dict, bool, str]]] = {}
    for entry, _tree, param, _rows in parsed:
        covers = tuple(_covers_of(entry))
        intent = _text(entry.get("intent"))
        group = _text(entry.get("group"))
        kind = _text(entry.get("kind")).lower()
        if intent:
            key = ("intent", intent, kind, covers)
        elif group:
            key = ("group", group, kind, covers)
        elif covers:
            key = ("covers", covers, kind, covers)
        else:
            key = None
        if key is None:
            continue
        template = _canonical_dump(str(entry.get("code") or ""), alpha=True,
                                   normalize_constants=True)
        groups.setdefault(key, []).append((entry, param, template))

    duplicate_intents = 0
    for key, items in groups.items():
        if len(items) <= 1:
            continue
        by_template: dict[str, list[tuple[dict, bool]]] = {}
        for entry, param, template in items:
            by_template.setdefault(template, []).append((entry, param))
        if key[0] == "intent":
            any_param = any(param for _entry, param, _tmpl in items)
            if not any_param:
                # Only warn when non-parameterized tests share a normalized
                # template (literal variants); genuinely distinct test bodies
                # with the same obligation intent are allowed.
                identical = False
                for template, bucket in by_template.items():
                    if len(bucket) <= 1:
                        continue
                    identical = True
                    duplicate_intents += len(bucket) - 1
                    for entry, _param in bucket[1:]:
                        warnings.append({
                            "test": _text(entry.get("name")) or "test",
                            "rule": "duplicate_test_intent",
                            "message": f"multiple non-parameterized test "
                                       f"functions share intent {key[1]!r}; "
                                       f"consolidate literal-variant tests into "
                                       f"one @pytest.mark.parametrize or looped "
                                       f"test (optional quality warning)"})
                if identical:
                    continue
                continue
            if len(by_template) < len(items):
                # Even alongside a parameterized test, duplicate literal-only
                # templates are redundant.
                for template, bucket in by_template.items():
                    if len(bucket) <= 1:
                        continue
                    duplicate_intents += len(bucket) - 1
                    for entry, _param in bucket[1:]:
                        warnings.append({
                            "test": _text(entry.get("name")) or "test",
                            "rule": "consolidate_parameterized",
                            "message": "near-identical test bodies differ only "
                                       "in literal inputs/expected values; "
                                       "combine them into one "
                                       "@pytest.mark.parametrize or looped test "
                                       "(optional quality warning)"})
            else:
                duplicate_intents += len(items) - 1
                warnings.append({
                    "test": "", "rule": "repeated_intent_group",
                    "message": f"multiple parameterized tests share intent "
                               f"{key[1]!r}; give distinct intents unless they "
                               f"cover distinct obligations"})
            continue
        for template, bucket in by_template.items():
            if len(bucket) <= 1:
                continue
            duplicate_intents += len(bucket) - 1
            for entry, _param in bucket[1:]:
                warnings.append({
                    "test": _text(entry.get("name")) or "test",
                    "rule": "consolidate_parameterized",
                    "message": "near-identical test bodies differ only in "
                               "literal inputs/expected values; combine them "
                               "into one @pytest.mark.parametrize or looped test "
                               "(optional quality warning)"})
        if key[0] == "group" and len(by_template) > 1:
            warnings.append({
                "test": "", "rule": "repeated_group_distinct_intents",
                "message": f"group {key[1]!r} contains multiple test templates; "
                           f"give distinct intents if they cover distinct obligations"})

    stats["duplicate_intents"] = duplicate_intents
    stats["groups"] = len(groups)
    stats["obligation_count"] = len(ob_info["all"])
    stats["clause_count"] = len(ob_info["clauses"])
    stats["hint_count"] = len(ob_info["hints"])
    stats["metadata_tests"] = metadata_tests
    stats["total_tests"] = len([t for t in (tests or []) if isinstance(t, dict)])
    stats["distinct_intent_count"] = len(
        {(_text(e.get("intent")) or _text(e.get("group")) or
          ",".join(_covers_of(e)))
         for e, _t, _p, _r in parsed
         if _text(e.get("intent")) or _text(e.get("group")) or _covers_of(e)})
    return {
        "ok": not issues,
        "blocking": issues,
        "warnings": warnings,
        "stats": dict(stats),
    }


def check_test_sizing(tests: list[dict], invariants: object = None,
                       *, require_metadata: bool = False,
                       contract: object = None) -> dict:
    """Deduplicate exact duplicates then run obligation/structure checks."""
    dedup = deduplicate_tests(tests)
    structure = check_test_structure(
        dedup["tests"], invariants, require_metadata=require_metadata,
        contract=contract)
    structure["tests"] = dedup["tests"]
    structure["deduped"] = dedup["deduped"]
    structure["deduped_count"] = dedup["deduped_count"]
    structure["merged_intents"] = dedup["merged_intents"]
    structure["stats"] = dict(structure.get("stats") or {})
    structure["stats"]["deduped_tests"] = dedup["deduped_count"]
    structure["stats"]["merged_intents"] = dedup["merged_intents"]
    return structure
