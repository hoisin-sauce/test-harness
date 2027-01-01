"""Public-only assertion-quality diagnostics for generated invariant tests.

Classifies generated assertions as relational / literal-expected / exception /
weak, and emits warnings when a test uses a hardcoded literal for an export
that has a public contract formula, or when relational invariant language has
no relational assertion in the suite. Diagnostics are intentionally warnings:
no held-out evaluation data or implementation source is inspected.
"""
from __future__ import annotations

import ast
import re

_RELATION_HINT_RE = re.compile(
    r"\b(?:idempot\w*|equival\w*|same|equal\w*|unchanged|unmodified|"
    r"preserv\w*|round[- ]?trip|inverse|monoton\w*|order\w*|sort\w*|"
    r"ascending|descending|subset|membership|contains?|duplicate\w*|"
    r"sum|sums|summed|summing|total|totals|length|len\b|identical|"
    r"not mutate\w*|without mutat\w*|"
    r"invariant|symmetr\w*|commut\w*|associat\w*)\b",
    re.IGNORECASE,
)
_WEAK_NAMES = {"True", "False", "None", "result", "out", "value"}
_EXCEPTIONS = (ValueError, TypeError, SyntaxError, AttributeError,
                MemoryError, RecursionError)


def _issue(test: str, rule: str, message: str) -> dict:
    return {"test": test, "rule": rule, "message": message}


def _literal(node: ast.AST | None):
    if node is None:
        return None, False
    try:
        return ast.literal_eval(node), True
    except _EXCEPTIONS:
        return None, False


def _entry_formula(entry: object) -> str:
    if not isinstance(entry, dict):
        return ""
    rules = entry.get("rules") if isinstance(entry.get("rules"), dict) else {}
    return str(rules.get("formula") or entry.get("formula") or "").strip()


def _entry_has_rule(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    if _entry_formula(entry):
        return True
    rules = entry.get("rules")
    if isinstance(rules, dict) and any(
            rules.get(k) for k in ("formula", "examples", "rule", "rules")):
        return True
    examples = entry.get("examples")
    return isinstance(examples, (list, tuple)) and bool(examples)


def _build_import_maps(import_nodes: list[ast.AST],
                       contract: object) -> tuple[dict[str, dict],
                                                  dict[str, str]]:
    entries: list[dict] = []
    if isinstance(contract, dict):
        entries = [e for e in (contract.get("exports") or [])
                   if isinstance(e, dict)]
    by_mod_sym: dict[tuple[str, str], dict] = {}
    modules: set[str] = set()
    for entry in entries:
        module = str(entry.get("module") or "").strip()
        symbol = str(entry.get("symbol") or "").strip()
        if module:
            modules.add(module)
        if module and symbol and "." not in symbol:
            by_mod_sym[(module, symbol)] = entry
    local_entries: dict[str, dict] = {}
    module_aliases: dict[str, str] = {}
    for node in import_nodes:
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                hit = by_mod_sym.get((node.module, alias.name))
                if hit is None:
                    candidates = {
                        (str(e.get("module") or ""),
                         str(e.get("symbol") or "")): e
                        for e in entries
                        if str(e.get("symbol") or "") == alias.name
                        and str(e.get("module") or "").startswith(
                            node.module + ".")
                    }
                    if len(candidates) == 1:
                        hit = next(iter(candidates.values()))
                if hit is not None:
                    local_entries[local] = hit
                else:
                    local_entries.pop(local, None)
                module_aliases.pop(local, None)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                local = alias.asname or name.split(".", 1)[0]
                related = name in modules or any(
                    mod.startswith(name + ".") for mod in modules)
                if related:
                    if alias.asname:
                        module_aliases[local] = name
                    else:
                        module_aliases[local] = name.split(".", 1)[0] \
                            if name.startswith(local + ".") else local
                else:
                    module_aliases.pop(local, None)
                local_entries.pop(local, None)
    return local_entries, module_aliases


def _import_nodes(stmts: list[ast.stmt]) -> list[ast.AST]:
    return [stmt for stmt in stmts
            if isinstance(stmt, (ast.Import, ast.ImportFrom))]


def _function_import_nodes(fn: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []

    def scan(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                out.append(stmt)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                                   ast.ClassDef)):
                continue
            else:
                body = getattr(stmt, "body", None)
                if isinstance(body, list):
                    scan(body)
                for attr in ("orelse", "finalbody"):
                    nested = getattr(stmt, attr, None)
                    if isinstance(nested, list):
                        scan(nested)
                if isinstance(stmt, ast.Try):
                    for handler in stmt.handlers:
                        scan(handler.body)

    scan(list(getattr(fn, "body", []) or []))
    return out


def _target_names(target: ast.AST | None) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        out: set[str] = set()
        for elt in target.elts:
            out.update(_target_names(elt))
        return out
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return set()


def _shadowed_names(fn: ast.AST) -> set[str]:
    out: set[str] = set()
    stack = list(getattr(fn, "body", []) or [])
    args = getattr(fn, "args", None)
    if args is not None:
        for arg in (list(args.posonlyargs) + list(args.args)
                    + list(args.kwonlyargs)):
            out.add(arg.arg)
        if args.vararg:
            out.add(args.vararg.arg)
        if args.kwarg:
            out.add(args.kwarg.arg)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            out.add(node.name)
            continue
        if isinstance(node, ast.Assign):
            for target in node.targets:
                out.update(_target_names(target))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            out.update(_target_names(node.target))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            out.update(_target_names(node.target))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    out.update(_target_names(item.optional_vars))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            out.add(str(node.name))
        elif isinstance(node, ast.NamedExpr):
            out.update(_target_names(node.target))
        stack.extend(ast.iter_child_nodes(node))
    return out


def _attr_chain(node: ast.AST) -> tuple[str, list[str]] | None:
    attrs: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        attrs.reverse()
        return cur.id, attrs
    return None


def _call_entry(call: ast.Call, local_entries: dict[str, dict],
                module_aliases: dict[str, str], contract: object) -> dict | None:
    func = call.func
    if isinstance(func, ast.Name):
        return local_entries.get(func.id)
    if isinstance(func, ast.Attribute):
        chain = _attr_chain(func)
        if chain is not None and isinstance(contract, dict):
            base, attrs = chain
            module = module_aliases.get(base)
            if module and attrs:
                full_module = module + ("." + ".".join(attrs[:-1])
                                        if len(attrs) > 1 else "")
                symbol = attrs[-1]
                for entry in contract.get("exports") or []:
                    if isinstance(entry, dict) \
                            and str(entry.get("module") or "") == full_module \
                            and str(entry.get("symbol") or "") == symbol:
                        return entry
    return None


def _resolve_alias(node: ast.AST | None,
                   aliases: dict[str, ast.AST]) -> ast.AST | None:
    seen: set[str] = set()
    while isinstance(node, ast.Name) and node.id in aliases \
            and node.id not in seen:
        seen.add(node.id)
        node = aliases[node.id]
    return node


def _contains_contract_call(node: ast.AST,
                            local_entries: dict[str, dict],
                            module_aliases: dict[str, str],
                            contract: object) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) \
                and _call_entry(sub, local_entries, module_aliases,
                                contract) is not None:
            return True
    return False


def _is_weak_test_expr(test: ast.AST) -> bool:
    if isinstance(test, ast.BoolOp):
        return all(_is_weak_test_expr(value) for value in test.values)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _is_weak_test_expr(test.operand)
    if isinstance(test, ast.Name):
        return test.id in _WEAK_NAMES
    if isinstance(test, ast.Constant):
        return isinstance(test.value, (bool, type(None)))
    if isinstance(test, ast.Call):
        fn = test.func
        name = fn.id if isinstance(fn, ast.Name) else (
            fn.attr if isinstance(fn, ast.Attribute) else "")
        return name in ("isinstance", "bool", "hasattr")
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        op = test.ops[0]
        comp = test.comparators[0]
        if isinstance(op, (ast.Is, ast.IsNot)) \
                and isinstance(comp, ast.Constant) \
                and comp.value is None:
            return True
    return False


def _is_weak_assert(node: ast.Assert) -> bool:
    return _is_weak_test_expr(node.test)


def _classify_assert(node: ast.Assert,
                     aliases: dict[str, ast.AST],
                     local_entries: dict[str, dict],
                     module_aliases: dict[str, str],
                     contract: object,
                     out: dict) -> None:
    out["assertions"] += 1
    if _is_weak_assert(node):
        out["weak"] += 1
        return
    test = node.test
    is_relational = False
    if isinstance(test, ast.Compare) and len(test.ops) == 1 \
            and len(test.comparators) == 1:
        op = test.ops[0]
        left, right = test.left, test.comparators[0]
        lval, lok = _literal(left)
        rval, rok = _literal(right)
        if isinstance(op, (ast.Eq, ast.NotEq)) and (lok != rok):
            lit_val = lval if lok else rval
            expr_node = right if lok else left
            resolved = _resolve_alias(expr_node, aliases)
            if isinstance(op, ast.NotEq):
                # ``fn(x) != sentinel`` is a negative relational property, not
                # a hardcoded expected value.
                is_relational = True
            elif isinstance(resolved, ast.Call):
                entry = _call_entry(resolved, local_entries,
                                    module_aliases, contract)
                out["literal_expected"] += 1
                if entry is not None and _entry_formula(entry):
                    out["literal_entries"].append({
                        "symbol": str(entry.get("symbol") or ""),
                        "expected": repr(lit_val),
                        "formula": _entry_formula(entry),
                    })
                return
            elif isinstance(resolved, (ast.BinOp, ast.UnaryOp, ast.BoolOp)) \
                    or _contains_contract_call(resolved, local_entries,
                                               module_aliases, contract):
                # Formula/algebraic comparison like ``fn(x) - expected == 0``.
                is_relational = True
            else:
                out["literal_expected"] += 1
                return
        elif not lok and not rok:
            if any(isinstance(sub, (ast.Call, ast.Name, ast.Subscript,
                                    ast.Attribute, ast.BinOp, ast.UnaryOp))
                   for sub in (left, right)):
                is_relational = True
        elif isinstance(op, (ast.Eq, ast.NotEq)):
            # Two literals: no behavior check.
            pass
        else:
            if any(isinstance(sub, (ast.Call, ast.Name, ast.Attribute,
                                    ast.Subscript, ast.BinOp))
                   for sub in ast.walk(test)):
                is_relational = True
    elif isinstance(test, ast.Compare):
        if any(isinstance(sub, (ast.Call, ast.Name, ast.Attribute,
                                ast.Subscript, ast.BinOp))
               for sub in ast.walk(test)):
            is_relational = True
    elif isinstance(test, (ast.BoolOp, ast.UnaryOp)):
        is_relational = True
    elif isinstance(test, ast.Call):
        src = ast.unparse(test) if hasattr(ast, "unparse") else ""
        if "all(" in src or "any(" in src:
            is_relational = True
        else:
            # Helper predicates (`math.isclose`, custom `check_relation`)
            # are relational checks.
            is_relational = True
    if is_relational:
        out["relational"] += 1


def _walk_stmts(stmts: list[ast.stmt],
                aliases: dict[str, ast.AST],
                local_entries: dict[str, dict],
                module_aliases: dict[str, str],
                contract: object,
                out: dict) -> None:
    def invalidate_names(node: ast.AST, keep: str = "") -> None:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id != keep:
                aliases.pop(sub.id, None)

    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                for name in _target_names(target):
                    aliases.pop(name, None)
            if isinstance(stmt.value, ast.Call):
                for sub in ast.walk(stmt.value):
                    if isinstance(sub, ast.Name):
                        # Mutation through another alias invalidates it.
                        if not (len(stmt.targets) == 1
                                and isinstance(stmt.targets[0], ast.Name)
                                and sub.id == stmt.targets[0].id):
                            aliases.pop(sub.id, None)
            if len(stmt.targets) == 1 \
                    and isinstance(stmt.targets[0], ast.Name):
                aliases[stmt.targets[0].id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            for name in _target_names(stmt.target):
                aliases.pop(name, None)
            if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                aliases[stmt.target.id] = stmt.value
        elif isinstance(stmt, ast.AugAssign):
            for name in _target_names(stmt.target):
                aliases.pop(name, None)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            invalidate_names(stmt.value)
        elif isinstance(stmt, ast.Assert):
            _classify_assert(stmt, aliases, local_entries, module_aliases,
                             contract, out)
        elif isinstance(stmt, ast.With):
            for item in stmt.items:
                if item.optional_vars is not None:
                    for name in _target_names(item.optional_vars):
                        aliases.pop(name, None)
                ctx = item.context_expr
                if isinstance(ctx, ast.Call):
                    fn = ctx.func
                    name = fn.id if isinstance(fn, ast.Name) else (
                        fn.attr if isinstance(fn, ast.Attribute) else "")
                    if name in ("raises", "warns"):
                        out["exception_checks"] += 1
            _walk_stmts(stmt.body, dict(aliases), local_entries,
                        module_aliases, contract, out)
        elif isinstance(stmt, ast.If):
            branch_aliases = dict(aliases)
            _walk_stmts(stmt.body, branch_aliases, local_entries,
                        module_aliases, contract, out)
            _walk_stmts(stmt.orelse, dict(aliases), local_entries,
                        module_aliases, contract, out)
            for name in _shadowed_names(stmt):
                aliases.pop(name, None)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            body_aliases = dict(aliases)
            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                for name in _target_names(stmt.target):
                    body_aliases.pop(name, None)
            _walk_stmts(stmt.body, body_aliases, local_entries,
                        module_aliases, contract, out)
            for name in _shadowed_names(stmt):
                aliases.pop(name, None)
        elif isinstance(stmt, ast.Try):
            _walk_stmts(stmt.body, dict(aliases), local_entries,
                        module_aliases, contract, out)
            for handler in stmt.handlers:
                handler_aliases = dict(aliases)
                if handler.name:
                    handler_aliases.pop(str(handler.name), None)
                _walk_stmts(handler.body, handler_aliases, local_entries,
                            module_aliases, contract, out)
            _walk_stmts(stmt.orelse, dict(aliases), local_entries,
                        module_aliases, contract, out)
            _walk_stmts(stmt.finalbody, dict(aliases), local_entries,
                        module_aliases, contract, out)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef)):
            continue


def _classify_test(code: str, contract: object) -> dict:
    out = {
        "assertions": 0, "relational": 0, "literal_expected": 0,
        "exception_checks": 0, "weak": 0,
        "literal_entries": [],
    }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return out
    module_imports = _import_nodes(tree.body)
    module_local, module_aliases = _build_import_maps(module_imports, contract)
    _walk_stmts(tree.body, {}, module_local, module_aliases, contract, out)

    def process_fn(fn: ast.AST) -> None:
        imports = module_imports + _function_import_nodes(fn)
        local_entries, module_aliases = _build_import_maps(imports, contract)
        shadowed = _shadowed_names(fn)
        for name in shadowed:
            local_entries.pop(name, None)
            module_aliases.pop(name, None)
        _walk_stmts(list(getattr(fn, "body", []) or []), {},
                    local_entries, module_aliases, contract, out)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            process_fn(node)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef,
                                     ast.AsyncFunctionDef)):
                    process_fn(item)
    return out


def _has_public_rule(contract: object) -> bool:
    if not isinstance(contract, dict):
        return False
    return any(_entry_has_rule(entry)
               for entry in contract.get("exports") or [])


def _iter_test_functions(tree: ast.Module):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name.startswith("test_"):
            yield node, False
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef,
                                     ast.AsyncFunctionDef)) \
                        and item.name.startswith("test_"):
                    yield item, True


def assertion_quality_problems(tests: list[dict], contract: object = None,
                               invariant: object = None) -> dict:
    """Return warning-only assertion quality diagnostics and stats."""
    stats = {
        "tests": 0,
        "assertions": 0,
        "relational": 0,
        "literal_expected": 0,
        "literal_with_formula": 0,
        "exception_checks": 0,
        "weak": 0,
    }
    warnings: list[dict] = []
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        stats["tests"] += 1
        name = str(entry.get("name") or "test")
        info = _classify_test(str(entry.get("code") or ""), contract)
        for key in ("assertions", "relational", "literal_expected",
                    "exception_checks", "weak"):
            stats[key] += int(info.get(key) or 0)
        for item in info.get("literal_entries") or []:
            stats["literal_with_formula"] += 1
            warnings.append(_issue(
                name, "literal_expected_with_public_formula",
                f"test asserts hardcoded {item.get('expected')} for "
                f"{item.get('symbol')!r}, but the public contract gives "
                f"formula {item.get('formula')!r}; derive expected values "
                f"from the formula over the inputs"))
    stmt = ""
    if isinstance(invariant, dict):
        stmt = str(invariant.get("statement") or "")
    elif invariant is not None:
        stmt = str(invariant)
    if _RELATION_HINT_RE.search(stmt) and stats["assertions"] > 0 \
            and stats["relational"] == 0:
        warnings.append(_issue(
            "", "relational_assertion_missing",
            "invariant contains relational language but generated tests have no "
            "relational/invariant assertion; prefer formula/relation-derived "
            "comparisons over only hardcoded literal expectations"))
    if stats["literal_expected"] >= 2 and stats["relational"] == 0 \
            and _has_public_rule(contract):
        warnings.append(_issue(
            "", "literal_only_assertion_suite",
            "all expected values in this suite are hardcoded literals with no "
            "relational/formula-derived assertion; derive at least one "
            "expectation from the public rule to reduce speculative literals"))
    typing_total = 0
    typing_annotated = 0
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        try:
            tree = ast.parse(str(entry.get("code") or ""))
        except SyntaxError:
            continue
        for node, is_class_method in _iter_test_functions(tree):
            typing_total += 1
            args = list(node.args.posonlyargs) + list(node.args.args) \
                + list(node.args.kwonlyargs)
            if is_class_method and args and args[0].arg in ("self", "cls"):
                args = args[1:]
            all_args_typed = all(arg.annotation is not None for arg in args)
            if node.args.vararg is not None \
                    and node.args.vararg.annotation is None:
                all_args_typed = False
            if node.args.kwarg is not None \
                    and node.args.kwarg.annotation is None:
                all_args_typed = False
            if all_args_typed and node.returns is not None:
                typing_annotated += 1
    return {
        "ok": True, "blocking": [], "warnings": warnings, "stats": stats,
        "typing": {
            "test_functions": typing_total,
            "fully_annotated_test_functions": typing_annotated,
        },
    }
