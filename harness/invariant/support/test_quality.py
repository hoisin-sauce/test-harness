"""Public static test-quality checks: contradictions and assertion evidence."""
from __future__ import annotations

import ast
from collections import defaultdict


def _issue(test: str, rule: str, message: str) -> dict:
    return {"test": test, "rule": rule, "message": message}


def _target_names(target: ast.AST | None) -> list[str]:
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


def _bound_target_names(root: ast.AST) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(root):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out.add(node.id)
    return out


def _literal_expr(node: ast.AST | None):
    if node is None:
        return None, False
    try:
        return ast.literal_eval(node), True
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None, False


def _call_key(node: ast.Call) -> tuple | None:
    """Return a stable literal call key for direct module/function calls only.

    Method calls on local/stateful objects depend on hidden receiver state and
    must not be compared as if they were pure calls with identical arguments.
    """
    if not isinstance(node.func, ast.Name):
        return None
    name = node.func.id
    args = []
    for arg in node.args:
        if isinstance(arg, ast.Starred):
            return None
        val, ok = _literal_expr(arg)
        if not ok:
            return None
        args.append(repr(val))
    kwargs = []
    for kw in node.keywords:
        if kw.arg is None:
            return None
        val, ok = _literal_expr(kw.value)
        if not ok:
            return None
        kwargs.append((kw.arg, repr(val)))
    kwargs.sort()
    return name, tuple(args), tuple(kwargs)


def _import_prefixes(tree: ast.Module) -> dict[str, str]:
    """Map imported local names to their source module to avoid cross-module
    collisions (pkg_a.convert vs pkg_b.convert)."""
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                out[alias.asname or alias.name] = node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                out[alias.asname or alias.name.split(".")[0]] = alias.name
    return out


def _extract_simple_contradictions(test_name: str,
                                   code: str) -> list[dict]:
    """Extract literal direct-call equality expectations from pure test bodies.

    Only top-level, sequential assertions/assignments in test functions are
    considered. Aliases are cleared on reassignment or mutation; local
    helper functions, guarded branches, and setup calls are skipped so stateful
    or control-flow-dependent tests are not compared as pure calls.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    imports = _import_prefixes(tree)
    out: list[dict] = []

    def visit_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        local_defs = {
            n.name for n in ast.walk(fn)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef)) and n is not fn
        }
        aliases: dict[str, tuple] = {}
        stateful_setup = False

        def resolve_call(node: ast.Call) -> tuple | None:
            key = _call_key(node)
            if key is None:
                return None
            name = key[0]
            if name in local_defs:
                return None
            mod = imports.get(name)
            if mod:
                return (f"{mod}.{name}",) + key[1:]
            return key

        def visit_stmts(stmts: list[ast.stmt]) -> None:
            nonlocal stateful_setup
            for stmt in stmts:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            aliases.pop(target.id, None)
                    if len(stmt.targets) == 1 \
                            and isinstance(stmt.targets[0], ast.Name) \
                            and isinstance(stmt.value, ast.Call):
                        key = resolve_call(stmt.value)
                        if key is not None:
                            aliases[stmt.targets[0].id] = key
                    elif isinstance(stmt.value, ast.Call):
                        # Reassignment from another call may mutate aliases
                        # passed as arguments; invalidate them defensively.
                        for sub in ast.walk(stmt.value):
                            if isinstance(sub, ast.Name):
                                aliases.pop(sub.id, None)
                elif isinstance(stmt, ast.AnnAssign):
                    if isinstance(stmt.target, ast.Name):
                        aliases.pop(stmt.target.id, None)
                        if isinstance(stmt.value, ast.Call):
                            key = resolve_call(stmt.value)
                            if key is not None:
                                aliases[stmt.target.id] = key
                elif isinstance(stmt, ast.AugAssign):
                    if isinstance(stmt.target, ast.Name):
                        aliases.pop(stmt.target.id, None)
                elif isinstance(stmt, ast.Expr) and isinstance(
                        stmt.value, ast.Call):
                    # Any standalone call is potential setup/mutation; do
                    # not treat this function's direct calls as pure.
                    stateful_setup = True
                    for sub in ast.walk(stmt.value):
                        if isinstance(sub, ast.Name):
                            aliases.pop(sub.id, None)
                elif isinstance(stmt, ast.Assert):
                    test = stmt.test
                    if not isinstance(test, ast.Compare) \
                            or len(test.ops) != 1 \
                            or len(test.comparators) != 1:
                        continue
                    if not isinstance(test.ops[0], ast.Eq):
                        continue
                    left, right = test.left, test.comparators[0]
                    key = None
                    if isinstance(left, ast.Call):
                        key = resolve_call(left)
                    elif isinstance(left, ast.Name) \
                            and left.id in aliases:
                        key = aliases[left.id]
                    if key is None:
                        continue
                    expected, ok = _literal_expr(right)
                    if not ok:
                        continue
                    if not stateful_setup:
                        out.append({"test": test_name, "call": key,
                                    "expected": repr(expected)})
                # Deliberately skip If/For/While/Try/With and nested defs:
                # guarded or stateful assertions are not pure comparisons.

        visit_stmts(fn.body)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name.startswith("test_"):
            visit_fn(node)
    return out


def _parametrized_contradictions(test_name: str,
                                 tree: ast.Module) -> list[dict]:
    """Extract literal call expectations from literal parametrize rows.

    Supports module constants, simple list/helper-expanded constant rows and
    local row variables.  Control-flow/stateful tests are skipped.
    """
    from . import deterministic_semantics as ds
    from . import pure_eval as pe
    constants = ds._module_literal_constants(tree)
    imports = _import_prefixes(tree)
    out: list[dict] = []

    def visit_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        rows = ds._parametrize_envs(fn, constants)
        if not rows or rows == [{}]:
            return
        local_defs = {
            n.name for n in ast.walk(fn)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef)) and n is not fn}
        for row_env in rows:
            evaluator = pe.evaluator_for_tree(tree, row_env)
            base_env = dict(constants)
            base_env.update(row_env)
            aliases: dict[str, tuple] = {}
            stateful_setup = False

            def eval_expr(node: ast.AST, env: dict):
                try:
                    val = evaluator.eval_expr(node, env)
                except (pe.PureEvalError, pe.PureEvalLimit,
                        pe._UnknownPath):
                    return None, False
                if val is pe.UNKNOWN:
                    return None, False
                return val, True

            def resolve_call(node: ast.Call):
                if not isinstance(node.func, ast.Name):
                    return None
                fname = node.func.id
                if fname in local_defs:
                    return None
                args: list = []
                for arg in node.args:
                    if isinstance(arg, ast.Starred):
                        return None
                    val, ok = eval_expr(arg, base_env)
                    if not ok:
                        return None
                    args.append(repr(val))
                kws = []
                for kw in node.keywords:
                    if kw.arg is None:
                        return None
                    val, ok = eval_expr(kw.value, base_env)
                    if not ok:
                        return None
                    kws.append((kw.arg, repr(val)))
                kws.sort()
                mod = imports.get(fname)
                full = f"{mod}.{fname}" if mod else fname
                return (full, tuple(args), tuple(kws))

            def walk_stmts(stmts: list[ast.stmt]) -> None:
                nonlocal stateful_setup
                for stmt in stmts:
                    if isinstance(stmt, ast.Assign):
                        for target in stmt.targets:
                            for name in _target_names(target):
                                aliases.pop(name, None)
                        if len(stmt.targets) == 1 \
                                and isinstance(stmt.targets[0], ast.Name) \
                                and isinstance(stmt.value, ast.Call):
                            key = resolve_call(stmt.value)
                            if key is not None:
                                aliases[stmt.targets[0].id] = key
                    elif isinstance(stmt, ast.AnnAssign):
                        if isinstance(stmt.target, ast.Name):
                            aliases.pop(stmt.target.id, None)
                            if isinstance(stmt.value, ast.Call):
                                key = resolve_call(stmt.value)
                                if key is not None:
                                    aliases[stmt.target.id] = key
                    elif isinstance(stmt, ast.AugAssign):
                        for name in _target_names(stmt.target):
                            aliases.pop(name, None)
                    elif isinstance(stmt, ast.Expr) \
                            and isinstance(stmt.value, ast.Call):
                        stateful_setup = True
                        for sub in ast.walk(stmt.value):
                            if isinstance(sub, ast.Name):
                                aliases.pop(sub.id, None)
                    elif isinstance(stmt, ast.Assert):
                        test = stmt.test
                        if not isinstance(test, ast.Compare) \
                                or len(test.ops) != 1 \
                                or len(test.comparators) != 1 \
                                or not isinstance(test.ops[0], ast.Eq):
                            continue
                        left, right = test.left, test.comparators[0]
                        key = None
                        if isinstance(left, ast.Call):
                            key = resolve_call(left)
                        elif isinstance(left, ast.Name) \
                                and left.id in aliases:
                            key = aliases[left.id]
                        if key is None:
                            continue
                        expected, ok = eval_expr(right, base_env)
                        if not ok:
                            continue
                        if not stateful_setup:
                            out.append({"test": test_name, "call": key,
                                        "expected": repr(expected)})
                    elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While,
                                           ast.With, ast.AsyncWith, ast.Try,
                                           ast.If)):
                        # Control flow / stateful setup is skipped.
                        for name in _bound_target_names(stmt):
                            aliases.pop(name, None)
                        continue

            walk_stmts(fn.body)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name.startswith("test_"):
            visit_fn(node)
        elif isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and m.name.startswith("test_"):
                    visit_fn(m)
    return out


def _reference_table_contradictions(tree: ast.Module) -> list[dict]:
    """Compare direct literal assertions against literal expected tables."""
    from . import pure_eval as pe
    tables: list[tuple[str, dict]] = []
    for stmt in tree.body:
        target = value = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            target, value = stmt.targets[0].id, stmt.value
        elif isinstance(stmt, ast.AnnAssign) \
                and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            target, value = stmt.target.id, stmt.value
        if not target or value is None:
            continue
        low = target.lower()
        if not any(word in low for word in (
                "expect", "reference", "want", "table", "gold", "oracle")):
            continue
        try:
            val = ast.literal_eval(value)
        except (ValueError, TypeError, SyntaxError, MemoryError,
                RecursionError):
            continue
        if isinstance(val, dict) and val and all(
                isinstance(k, (int, float, str, bool, type(None)))
                and isinstance(v, (int, float, str, bool, type(None)))
                for k, v in val.items()):
            tables.append((target, val))
    if not tables:
        return []
    out: list[dict] = []
    evaluator = pe.evaluator_for_tree(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        test = node.test
        if not isinstance(test, ast.Compare) or len(test.ops) != 1 \
                or len(test.comparators) != 1 \
                or not isinstance(test.ops[0], ast.Eq):
            continue
        left, right = test.left, test.comparators[0]
        call = None
        other = None
        if isinstance(left, ast.Call):
            call, other = left, right
        elif isinstance(right, ast.Call):
            call, other = right, left
        if call is None or not isinstance(call.func, ast.Name):
            continue
        if len(call.args) != 1 or call.keywords:
            continue
        try:
            arg = evaluator.eval_expr(call.args[0], evaluator.env)
            expected = evaluator.eval_expr(other, evaluator.env)
        except (pe.PureEvalError, pe.PureEvalLimit, pe._UnknownPath):
            continue
        if arg is pe.UNKNOWN or expected is pe.UNKNOWN:
            continue
        for table_name, table in tables:
            if arg in table:
                ref = table[arg]
                if type(ref) is type(expected) and ref != expected:
                    out.append({
                        "rule": "contradictory_expected_values",
                        "message": (
                            f"call {call.func.id}({arg!r}) asserts "
                            f"{expected!r} but local reference table "
                            f"{table_name} maps {arg!r} to {ref!r}"),
                    })
    return out


def _is_weak_assert(node: ast.Assert) -> bool:
    test = node.test
    if isinstance(test, ast.BoolOp):
        return all(_is_weak_assert(ast.Assert(test=value))
                   for value in test.values)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _is_weak_assert(ast.Assert(test=test.operand))
    if isinstance(test, ast.Name):
        return test.id in {"True", "False", "None", "result", "out", "value"}
    if isinstance(test, ast.Constant):
        return isinstance(test.value, bool)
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


def test_quality_problems(tests: list[dict]) -> dict:
    """Check static contradictions and weak assertion evidence."""
    blocking: list[dict] = []
    warnings: list[dict] = []
    by_call: dict[tuple, list[dict]] = defaultdict(list)
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "test")
        code = str(entry.get("code") or "")
        for item in _extract_simple_contradictions(name, code):
            by_call[item["call"]].append(
                {"test": name, "expected": item["expected"]})
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        for item in _parametrized_contradictions(name, tree):
            by_call[item["call"]].append(
                {"test": name, "expected": item["expected"]})
        for item in _reference_table_contradictions(tree):
            blocking.append(_issue(name, item["rule"], item["message"]))
        asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        if asserts:
            weak = [a for a in asserts if _is_weak_assert(a)]
            if len(weak) == len(asserts) and len(asserts) >= 1:
                warnings.append(_issue(
                    name, "weak_assertion_evidence",
                    "test assertions are limited to type/truthiness checks; "
                    "assert concrete values, ordering, state, or declared failures"))
    for call, observations in by_call.items():
        expected_values = {o["expected"] for o in observations}
        if len(expected_values) > 1:
            names = sorted({o["test"] for o in observations})
            blocking.append(_issue(
                names[0] if names else "", "contradictory_expected_values",
                f"literal call {call[0]}({', '.join(call[1])}) has conflicting "
                f"expected values {sorted(expected_values)} across tests: "
                f"{names}"))
    return {"ok": not blocking, "blocking": blocking, "warnings": warnings}
