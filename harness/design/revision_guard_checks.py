"""Generic audit revision/precheck helpers for additive repairs and derivations.
This module keeps the precheck/guard additions out of the frozen-size
``test_audit.py`` facade. It only inspects public test code, accepted public
findings, and public contract/invariant metadata; any uncertain evaluation
fails closed and leaves the patch to the full safety guard.
"""
from __future__ import annotations
import ast
import re
from harness.invariant.support import deterministic_semantics as ds
from harness.invariant.support import pure_eval as pe
from harness.invariant.support import pure_imports as pi
from .audit_guard_helpers import (
    _content_tokens, _error_name_tokens, parse_value_text,
    quote_formula_rule, structured_equal,
)
REVISION_APPEND_INSTRUCTIONS = (
    " Preserve every existing test function, parametrize row, and assertion "
    "verbatim except the specific broken line(s) named by the finding; when "
    "fixing a coverage gap, append new rows or add a standalone new test "
    "function instead of rewriting the whole function. Keep the diff minimal: "
    "do not add unrelated type checks, ordering checks, or extra validation."
)
RETRY_APPEND_INSTRUCTIONS = (
    " Preserve original rows and assertions verbatim and append only the "
    "minimal corrected/new rows or standalone test needed; drop only the "
    "offending added row/assertion."
)
REJECTION_AUTHORITY_RE = re.compile(
    r"\b(?:raise|raises|raising|valueerror|typeerror|exception|error|"
    r"reject|rejects|rejected|invalid|forbid|forbids|disallow|"
    r"disallows|must\s+not|must\s+be|otherwise|fails?|cannot|"
    r"required?|at\s+least|at\s+most)\b", re.I)
_RAISES_NAMES = {
    "raises", "assertRaises", "assertRaisesRegex", "warns", "assertWarns",
    "assertWarnsRegex",
}
_SAFE_BUILTIN_CALLS = frozenset({
    "abs", "all", "any", "bool", "chr", "dict", "divmod", "enumerate",
    "float", "int", "isinstance", "iter", "len", "list", "max", "min",
    "next", "ord", "print", "range", "repr", "reversed", "round", "set",
    "sorted", "str", "sum", "tuple", "zip",
})
_PURE_ERRORS = (
    pe.PureEvalError, pe.PureEvalLimit, pe._UnknownPath,
) + pe.PURE_VALUE_ERRORS
def finding_requests_new_test(finding: object) -> bool:
    """True when an accepted finding explicitly asks for new coverage."""
    if not isinstance(finding, dict):
        return False
    lens = str(finding.get("lens") or "")
    if lens == "spec_violating_passes_tests":
        return True
    blob = " ".join(str(finding.get(k) or "")
                    for k in ("fix", "problem", "counterexample"))
    return bool(re.search(
        r"\b(?:add|new|create|standalone|missing|extra)\b[^.;]*"
        r"\b(?:test|coverage|case|rows?)\b", blob, re.I))
def _is_raises_call(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.id if isinstance(func, ast.Name) else (
        func.attr if isinstance(func, ast.Attribute) else "")
    return name in _RAISES_NAMES
def _is_parametrize_call(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.id if isinstance(func, ast.Name) else (
        func.attr if isinstance(func, ast.Attribute) else "")
    return name == "parametrize"
def _test_functions(tree: ast.Module) -> list:
    out = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name.startswith("test_"):
            out.append(node)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            out.extend(m for m in node.body
                       if isinstance(m, (ast.FunctionDef,
                                         ast.AsyncFunctionDef))
                       and m.name.startswith("test_"))
    return out
def _local_helpers(tree: ast.Module, fn) -> dict[str, ast.AST]:
    helpers: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) \
                and not node.name.startswith("test_"):
            helpers[node.name] = node
    for sub in ast.walk(fn):
        if sub is fn or not isinstance(sub, ast.FunctionDef):
            continue
        if not sub.name.startswith("test_"):
            helpers.setdefault(sub.name, sub)
    return helpers
def _assigned_nodes(tree: ast.Module) -> dict[str, ast.AST]:
    out: dict[str, ast.AST] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            out[stmt.targets[0].id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) \
                and isinstance(stmt.target, ast.Name) \
                and stmt.value is not None:
            out[stmt.target.id] = stmt.value
    return out
def _resolve_values_node(node: ast.AST | None,
                        assigned: dict[str, ast.AST],
                        depth: int = 0) -> ast.AST | None:
    if node is None or depth > 4:
        return node
    if isinstance(node, ast.Name) and node.id in assigned:
        return _resolve_values_node(assigned[node.id], assigned, depth + 1)
    return node
def _parametrize_entries(tree: ast.Module) -> list[dict]:
    constants = ds._module_literal_constants(tree)
    assigned = _assigned_nodes(tree)
    entries: list[dict] = []
    for fn in _test_functions(tree):
        for dec in fn.decorator_list:
            if not _is_parametrize_call(dec):
                continue
            names = ds._param_names_from_decorator(dec)
            if not names:
                continue
            values = dec.args[1] if len(dec.args) >= 2 else None
            for kw in dec.keywords:
                if kw.arg in ("argvalues", "values"):
                    values = kw.value
            values = _resolve_values_node(values, assigned)
            if not isinstance(values, (ast.List, ast.Tuple)):
                continue
            for index, elt in enumerate(values.elts):
                row_args = None
                if isinstance(elt, ast.Call):
                    func = elt.func
                    fname = (func.attr if isinstance(func, ast.Attribute)
                             else func.id if isinstance(func, ast.Name)
                             else "")
                    if fname == "param" and elt.args:
                        row_args = list(elt.args)
                env = None
                if row_args is not None:
                    vals = []
                    ok = True
                    for arg in row_args:
                        val, good = ds._eval_literalish(arg, constants)
                        if not good:
                            ok = False
                            break
                        vals.append(val)
                    if ok:
                        if len(names) == 1 and len(vals) == 1:
                            env = {names[0]: vals[0]}
                        elif len(vals) == len(names):
                            env = dict(zip(names, vals))
                else:
                    val, ok = ds._eval_literalish(elt, constants)
                    if ok:
                        if len(names) == 1:
                            env = {names[0]: val}
                        elif isinstance(val, (tuple, list)) \
                                and len(val) == len(names):
                            env = dict(zip(names, val))
                try:
                    text = ast.unparse(elt)[:200]
                except (ValueError, TypeError):
                    text = ""
                entries.append({
                    "fn": fn, "fn_name": fn.name, "decorator": dec,
                    "index": index, "key": ast.dump(
                        elt, include_attributes=False),
                    "node": elt, "names": names, "env": env,
                    "literal": env is not None, "text": text,
                    "constants": constants,
                })
    return entries
def _entry_key(entry: dict) -> tuple[str, str]:
    return (str(entry.get("fn_name") or ""), str(entry.get("key") or ""))
def added_row_entries(original_code: object,
                      patched_code: object) -> list[dict]:
    try:
        patched_tree = ast.parse(str(patched_code or ""))
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        return []
    try:
        orig_tree = ast.parse(str(original_code or ""))
        orig_entries = _parametrize_entries(orig_tree)
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        orig_entries = []
    orig_counts: dict[tuple[str, str], int] = {}
    for entry in orig_entries:
        key = _entry_key(entry)
        orig_counts[key] = orig_counts.get(key, 0) + 1
    out: list[dict] = []
    for entry in _parametrize_entries(patched_tree):
        key = _entry_key(entry)
        if orig_counts.get(key, 0) > 0:
            orig_counts[key] -= 1
            continue
        out.append(entry)
    return out
def _function_param_names(fn) -> list[str]:
    args = (list(fn.args.posonlyargs) + list(fn.args.args)
            + list(fn.args.kwonlyargs))
    for extra in (fn.args.vararg, fn.args.kwarg):
        if extra is not None:
            args.append(extra)
    return [a.arg for a in args if a.arg and a.arg not in ("self", "cls")]
def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
    return ""
def _contains_target_call(node: ast.AST,
                          helper_names: set[str]) -> bool:
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        if isinstance(sub.func, ast.Name):
            name = sub.func.id
            if name in helper_names or name in _SAFE_BUILTIN_CALLS:
                continue
            return True
        if isinstance(sub.func, ast.Attribute):
            base = sub.func.value
            while isinstance(base, (ast.Attribute, ast.Subscript)):
                base = base.value
            if isinstance(base, ast.Name) \
                    and base.id in helper_names:
                continue
            return True
        return True
    return False
def _names_in(node: ast.AST) -> set[str]:
    return {sub.id for sub in ast.walk(node)
            if isinstance(sub, ast.Name)
            and isinstance(sub.ctx, ast.Load)}
def _helper_calls_in(node: ast.AST,
                     helper_names: set[str]) -> list[ast.Call]:
    out = []
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        if isinstance(sub.func, ast.Name) \
                and sub.func.id in helper_names:
            out.append(sub)
    return out
def _row_evaluator(tree: ast.Module, fn, env: dict):
    try:
        evaluator, eval_env = ds._row_evaluator(tree, fn, env)
    except (pe.PureEvalError, pe.PureEvalLimit, ValueError, TypeError,
            KeyError, RecursionError, MemoryError):
        return pe.evaluator_for_tree(tree, env), dict(env)
    for name in ds._local_function_nodes(tree, fn):
        eval_env.pop(name, None)
    return evaluator, eval_env
def _eval_expr_bounded(expr: ast.AST, evaluator, env: dict,
                       helper_nodes: dict[str, ast.AST],
                       budget: pi.HelperEvalBudget):
    calls = _helper_calls_in(expr, set(helper_nodes))
    try:
        if calls:
            source = "\n".join(
                ast.unparse(helper_nodes[name])
                for name in sorted({c.func.id for c in calls
                                    if isinstance(c.func, ast.Name)
                                    and c.func.id in helper_nodes}))
            value = pi.evaluate_helper_expression(
                evaluator, expr, env, budget, helper_source=source)
            if value is pi.HELPER_SKIP:
                return False, None
        else:
            value = evaluator.eval_expr(expr, env)
    except _PURE_ERRORS:
        return False, None
    if value is pe.UNKNOWN:
        return False, None
    try:
        concrete = pi.is_concrete_value(value)
    except (MemoryError, RecursionError, OverflowError, StopIteration):
        return False, None
    return (True, value) if concrete else (False, None)
def _negative_exception_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    def walk_exc(n: ast.AST | None) -> None:
        if n is None:
            return
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
        elif isinstance(n, (ast.Tuple, ast.List)):
            for elt in n.elts:
                walk_exc(elt)
    if isinstance(node, ast.Call):
        if node.args:
            walk_exc(node.args[0])
        for kw in node.keywords:
            if kw.arg in ("expected_exception", "exc_type"):
                walk_exc(kw.value)
    return names
def _condition_active(cond: ast.AST, env: dict) -> bool | None:
    try:
        ev = pe.PureEvaluator(dict(env))
        value = ev.eval_expr(cond, dict(env))
    except _PURE_ERRORS:
        return None
    if value is pe.UNKNOWN:
        return None
    try:
        return bool(value)
    except (TypeError, ValueError, ArithmeticError, MemoryError,
            StopIteration, RecursionError):
        return None
def _condition_state(cond: ast.AST, env: dict) -> bool | None:
    state = _condition_active(cond, env)
    if state is not None:
        return state
    try:
        value, ok = ds._eval_condition(cond, env)
    except (TypeError, ValueError, ArithmeticError, MemoryError,
            RecursionError, StopIteration):
        return None
    return bool(value) if ok else None
def _branch_active(node: ast.AST, fn, parent_map: dict,
                   env: dict) -> bool:
    """True unless an enclosing if-condition deterministically excludes node."""
    cur = node
    while cur in parent_map:
        parent = parent_map[cur]
        if parent is fn:
            return True
        if isinstance(parent, ast.If):
            cond = _condition_state(parent.test, env)
            if cond is not None and (
                    (cond and cur in parent.orelse)
                    or (not cond and cur in parent.body)):
                return False
        cur = parent
    return False
def _helper_call_args(hnode: ast.AST, n: int,
                      names: set[str]) -> bool:
    """True when a helper can be called positionally with named inputs."""
    args = getattr(hnode, "args", None)
    if args is None:
        return False
    positional = list(getattr(args, "posonlyargs", [])) \
        + list(args.args)
    min_args = max(0, len(positional) - len(args.defaults))
    if n < min_args or (args.vararg is None and n > len(positional)):
        return False
    supplied = positional[:n]
    return all(a.arg in names for a in supplied) if supplied else n == 0
def _negative_row_info(fn, entry: dict, tree: ast.Module,
                       helper_names: set[str]) -> dict:
    """Detect whether this row executes a documented raises/rejection path."""
    env = entry.get("env") or {}
    row_names = set(env)
    parent_map = ds._parents(fn)
    candidate_nodes: list[tuple[ast.AST, set[str]]] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.With):
            for item in node.items:
                if _is_raises_call(item.context_expr):
                    if any(name in row_names for name in _names_in(node)) \
                            and _branch_active(node, fn, parent_map, env):
                        candidate_nodes.append((
                            node, _negative_exception_names(
                                item.context_expr)))
                    break
        elif isinstance(node, ast.Try):
            for handler in node.handlers:
                if handler.type is None:
                    continue
                if any(name in row_names for name in _names_in(node)) \
                        and _branch_active(node, fn, parent_map, env):
                    candidate_nodes.append((
                        node, _negative_exception_names(handler.type)))
    if not candidate_nodes:
        return {"is_negative": False, "exception_names": set()}
    names: set[str] = set()
    for _node, excs in candidate_nodes:
        names |= excs
    return {"is_negative": True, "exception_names": names}
def _helper_positional_names(hnode: ast.AST, n: int) -> list[str]:
    args = getattr(hnode, "args", None)
    if args is None: return []
    positional = list(getattr(args, "posonlyargs", [])) + list(args.args)
    return [a.arg for a in positional[:n]]
def _helper_call_node(hnode: ast.AST, hname: str,
                      n: int) -> ast.Call | None:
    names = _helper_positional_names(hnode, n)
    if len(names) != n:
        return None
    return ast.Call(
        func=ast.Name(id=hname, ctx=ast.Load()),
        args=[ast.Name(id=p, ctx=ast.Load()) for p in names],
        keywords=[])
def _row_baseline_expectations(tree: ast.Module, fn, entries: list[dict],
                               exclude: dict | None = None,
                               skip_assert_ids: set[int] | None = None) \
        -> list[tuple]:
    out: list[tuple] = []
    fn_name = getattr(fn, "name", "")
    exclude_key = _entry_key(exclude) if exclude is not None else None
    for other in entries:
        if other.get("fn_name") != fn_name or not other.get("literal"):
            continue
        if exclude_key is not None and _entry_key(other) == exclude_key:
            continue
        try:
            base = _analyze_row(
                tree, other, _allow_fallback=False,
                _skip_assert_ids=skip_assert_ids)
        except (ValueError, TypeError, KeyError, AttributeError,
                RecursionError, MemoryError, OverflowError, StopIteration):
            continue
        if base.get("conflict") or not base.get("has_expected"):
            continue
        out.append((other, base.get("expected_value")))
    return out
def _helper_matches_baseline(tree: ast.Module, fn, hname: str, hnode: ast.AST,
                             n: int, expectations: list[tuple],
                             helpers: dict[str, ast.AST]) -> bool:
    call = _helper_call_node(hnode, hname, n)
    if call is None: return False
    arg_names = _helper_positional_names(hnode, n)
    budget = pi.HelperEvalBudget()
    for other, expected in expectations:
        env = other.get("env") or {}
        if any(name not in env for name in arg_names): continue
        base_env = {**pe.SAFE_MODULES, **(other.get("constants") or {}),
                    **env}
        evaluator, eval_env = _row_evaluator(tree, fn, base_env)
        ok, hv = _eval_expr_bounded(
            call, evaluator, eval_env, helpers, budget)
        if ok and structured_equal(hv, expected):
            return True
    return False
def _analyze_row(tree: ast.Module, entry: dict, _allow_fallback: bool = True,
                 _skip_assert_ids: set[int] | None = None) -> dict:
    fn = entry["fn"]
    env = entry.get("env")
    result = {
        "literal": env is not None,
        "verified_helper": False,
        "conflict": "",
        "helper_results": [],
        "expected_values": [],
        "negative": {"is_negative": False, "exception_names": set()},
        "expected_value": None,
        "has_expected": False,
    }
    if not isinstance(env, dict):
        return result
    constants = entry.get("constants") or {}
    helpers = _local_helpers(tree, fn)
    helper_names = set(helpers)
    base_env = {**pe.SAFE_MODULES, **constants, **env}
    evaluator, eval_env = _row_evaluator(tree, fn, base_env)
    budget = pi.HelperEvalBudget()
    fn_params = _function_param_names(fn)
    parent_map = ds._parents(fn)
    skip_asserts = _skip_assert_ids or set()
    active_asserts = [
        node for node in ast.walk(fn)
        if isinstance(node, ast.Assert) and id(node) not in skip_asserts
        and _branch_active(node, fn, parent_map, {**constants, **env})]
    input_params: list[str] = []
    expected_param: str | None = None
    expected_side_values: list[object] = []
    bound_helper_results: list[tuple[str, object]] = []
    bound_helper_names: set[str] = set()
    comparison_conflicts: list[str] = []
    for node in active_asserts:
        test = node.test
        if isinstance(test, ast.Compare) and len(test.ops) == 1 \
                and len(test.comparators) == 1:
            left, right = test.left, test.comparators[0]
            op = test.ops[0]
            left_target = _contains_target_call(left, helper_names)
            right_target = _contains_target_call(right, helper_names)
            sides = []
            if left_target and not right_target:
                sides.append((right, True))
            elif right_target and not left_target:
                sides.append((left, True))
            else:
                sides.append((left, False))
                sides.append((right, False))
            for side, related_to_target in sides:
                if related_to_target:
                    ok, val = _eval_expr_bounded(
                        side, evaluator, eval_env, helpers, budget)
                    if ok:
                        expected_side_values.append(val)
                        if isinstance(side, ast.Name) \
                                and side.id in env:
                            expected_param = side.id
                    for call in _helper_calls_in(side, helper_names):
                        bound_helper_names.add(_call_name(call))
                        ok2, hv = _eval_expr_bounded(
                            call, evaluator, eval_env, helpers, budget)
                        if ok2:
                            bound_helper_results.append((
                                _call_name(call), hv))
                    for name in _names_in(side):
                        if name in env and name not in input_params \
                                and related_to_target:
                            if name != expected_param:
                                input_params.append(name)
                else:
                    ok_a, va = _eval_expr_bounded(
                        left, evaluator, eval_env, helpers, budget)
                    ok_b, vb = _eval_expr_bounded(
                        right, evaluator, eval_env, helpers, budget)
                    left_calls = _helper_calls_in(left, helper_names)
                    right_calls = _helper_calls_in(right, helper_names)
                    if (left_calls or right_calls) \
                            and (left_target or right_target):
                        for side_node, side_calls, other_ok, other_val in (
                                (left, left_calls, ok_b, vb),
                                (right, right_calls, ok_a, va)):
                            if not side_calls:
                                continue
                            bound_helper_names.add(
                                _call_name(side_calls[0]))
                            ok_h, hv = _eval_expr_bounded(
                                side_node, evaluator, eval_env,
                                helpers, budget)
                            if ok_h:
                                bound_helper_results.append((
                                    _call_name(side_calls[0]), hv))
                                if other_ok:
                                    expected_side_values.append(other_val)
                    if ok_a and ok_b and op in (ast.Eq, ast.Is,
                                                ast.NotEq, ast.IsNot):
                        equal = structured_equal(va, vb)
                        bad = (not equal if isinstance(
                            op, (ast.Eq, ast.Is)) else equal)
                        if bad:
                            try:
                                expr_text = ast.unparse(test)[:160]
                            except (ValueError, TypeError):
                                expr_text = "assertion"
                            comparison_conflicts.append(
                                f"test-local assertion `{expr_text}` "
                                f"evaluates to {va!r} vs {vb!r} for row "
                                f"{entry.get('text')}")
                        if isinstance(left, ast.Name) and left.id in env:
                            expected_param = left.id
                            expected_side_values.append(va)
                        if isinstance(right, ast.Name) and right.id in env:
                            expected_param = right.id
                            expected_side_values.append(vb)
                    elif op in (ast.Eq, ast.Is) and (
                            isinstance(left, ast.Name)
                            and left.id in env):
                        if left.id not in input_params:
                            expected_param = left.id
                    elif op in (ast.Eq, ast.Is) and (
                            isinstance(right, ast.Name)
                            and right.id in env):
                        if right.id not in input_params:
                            expected_param = right.id
    if comparison_conflicts:
        result["conflict"] = "; ".join(comparison_conflicts[:2])
        return result
    for node in active_asserts:
        if not isinstance(node.test, ast.Compare) \
                or len(node.test.ops) != 1 \
                or len(node.test.comparators) != 1:
            continue
        left, right = node.test.left, node.test.comparators[0]
        for side in (left, right):
            if _contains_target_call(side, helper_names):
                for call in ast.walk(side):
                    if not isinstance(call, ast.Call):
                        continue
                    if isinstance(call.func, ast.Name) \
                            and (call.func.id in helper_names
                                 or call.func.id in _SAFE_BUILTIN_CALLS):
                        continue
                    for arg in list(call.args) + [
                            kw.value for kw in call.keywords]:
                        for name in _names_in(arg):
                            if name in env and name != expected_param \
                                    and name not in input_params:
                                input_params.append(name)
    if not input_params:
        input_params = [p for p in fn_params
                        if p in env and p != expected_param]
    expected_value = None
    has_expected = False
    if expected_side_values:
        expected_value = expected_side_values[0]
        has_expected = True
        for other in expected_side_values[1:]:
            if not structured_equal(expected_value, other):
                result["conflict"] = (
                    f"conflicting expected values for row "
                    f"{entry.get('text')}: {expected_value!r} vs {other!r}")
                return result
    remaining_expected_params = [p for p in fn_params
                                 if p in env and p not in input_params]
    if not has_expected and len(remaining_expected_params) == 1:
        expected_value = env[remaining_expected_params[0]]
        has_expected = True
        expected_param = remaining_expected_params[0]
    if expected_param is None and len(remaining_expected_params) == 1:
        expected_param = remaining_expected_params[0]
    input_env_names = input_params or [
        p for p in fn_params if p in env and p != expected_param]
    result["input_values"] = [env[p] for p in input_env_names]
    helper_results = list(bound_helper_results)
    fallback_results: list[tuple[str, object]] = []
    if not bound_helper_names and _allow_fallback:
        module_ids = {id(stmt) for stmt in tree.body
                      if isinstance(stmt, ast.FunctionDef)}
        name_set = set(input_env_names)
        n_args = len(input_env_names)
        candidates = [
            (hname, helpers[hname]) for hname in sorted(helpers)
            if hname not in fn_params
            and id(helpers[hname]) in module_ids
            and _helper_call_args(helpers[hname], n_args, name_set)]
        expectations = (_row_baseline_expectations(
            tree, fn, _parametrize_entries(tree), exclude=entry)
            if candidates else [])
        if expectations:
            for hname, hnode in candidates:
                if not _helper_matches_baseline(
                        tree, fn, hname, hnode, n_args,
                        expectations, helpers):
                    continue
                call = _helper_call_node(hnode, hname, n_args)
                if call is None:
                    continue
                ok, hv = _eval_expr_bounded(
                    call, evaluator, eval_env, helpers, budget)
                if ok:
                    fallback_results.append((hname, hv))
    result["negative"] = _negative_row_info(
        fn, entry, tree, helper_names)
    if has_expected:
        result["expected_value"] = expected_value
        result["has_expected"] = True
    for hname, hv in bound_helper_results:
        if has_expected:
            if not structured_equal(hv, expected_value):
                result["conflict"] = (
                    f"test-local reference helper `{hname}` evaluates "
                    f"to {hv!r} for row inputs {env!r} but the new row "
                    f"expects {expected_value!r} ({entry.get('text')})")
                result["helper_results"] = helper_results
                return result
            result["verified_helper"] = True
        else:
            result["verified_helper"] = True
            result["expected_value"] = hv
            result["has_expected"] = True
    if fallback_results:
        matching = [item for item in fallback_results
                    if has_expected and structured_equal(
                        item[1], expected_value)]
        helper_results.extend(matching or fallback_results[:1])
        if matching:
            result["verified_helper"] = True
        elif has_expected:
            hname, hv = fallback_results[0]
            result["helper_results"] = helper_results
            result["conflict"] = (
                f"test-local reference helper `{hname}` evaluates "
                f"to {hv!r} for row inputs {env!r} but the new row "
                f"expects {expected_value!r} ({entry.get('text')})")
            return result
        else:
            result["verified_helper"] = True
            result["expected_value"] = fallback_results[0][1]
            result["has_expected"] = True
    result["helper_results"] = helper_results
    return result
def _clause_authorized(clauses: list[str], corpus: str,
                       exc_names: set[str]) -> bool:
    lower_exc = {str(x).lower() for x in exc_names if str(x)}
    for clause in clauses:
        if not clause:
            continue
        if REJECTION_AUTHORITY_RE.search(clause):
            clause_exc = _error_name_tokens(clause)
            if lower_exc and clause_exc and not (lower_exc & clause_exc):
                continue
            return True
    if not corpus or not clauses:
        return False
    finding_tokens: set[str] = set()
    for clause in clauses:
        finding_tokens |= _content_tokens(clause)
    for chunk in re.split(r"[.;\n]+", corpus):
        if not REJECTION_AUTHORITY_RE.search(chunk):
            continue
        if lower_exc:
            chunk_exc = _error_name_tokens(chunk)
            if chunk_exc and not (lower_exc & chunk_exc):
                continue
        overlap = finding_tokens & _content_tokens(chunk)
        if len(overlap) >= 2 or any(
                len(t) >= 8 or "_" in t for t in overlap):
            return True
    return False
def _relevant_findings(candidate: dict,
                       findings: list[dict]) -> list[dict]:
    name = str(candidate.get("name") or "")
    out = []
    for f in findings or []:
        if not isinstance(f, dict):
            continue
        if candidate.get("is_new_test"):
            if finding_requests_new_test(f):
                out.append(f)
        elif name in [str(n) for n in (f.get("test_names") or [])]:
            out.append(f)
    return out
def _quote_has_rule(quotes: list[str]) -> bool:
    for quote in quotes:
        text = str(quote or "").strip()
        if len(text) < 8:
            continue
        if quote_formula_rule(text):
            return True
        if REJECTION_AUTHORITY_RE.search(text) \
                and _error_name_tokens(text):
            return True
    return False
def _rule_expected_values(quotes: list[str],
                          input_values: list) -> list:
    if not input_values:
        return []
    try:
        from harness.invariant.support import public_rules as pr
    except ImportError:
        return []
    out = []
    pattern = (r"([A-Za-z_]\w*)\(([^)]*)\)\s*"
               r"(?:returns?|gives?|equals?|is|produces?|yields?|"
               r"->|==|=)\s*([^.;\n]+)")
    for quote in quotes:
        for match in re.finditer(pattern, str(quote or ""), re.I):
            params = [p.strip() for p in match.group(2).split(",")
                      if p.strip()]
            if len(params) != len(input_values):
                continue
            expr = re.split(r"\b(?:for|when|if|where|provided)\b",
                            match.group(3), maxsplit=1)[0]
            expr = expr.strip().rstrip(".,;")
            if not expr:
                continue
            value, error = pr.evaluate_formula(
                expr, dict(zip(params, input_values)))
            if not error:
                out.append(value)
    return out
def relevant_findings(candidate: dict, findings: list[dict]) -> list[dict]:
    """Public wrapper for finding-to-candidate association."""
    return _relevant_findings(candidate, findings)
def quote_has_rule(quotes: list[str]) -> bool:
    return _quote_has_rule(quotes)
def verify_added_rows(candidate: dict, findings: list[dict],
                      spec_corpus: str = "",
                      contract_formula: bool = False) -> list[dict]:
    """Return per-added-row deterministic verification statuses."""
    original = candidate.get("original_code") or ""
    patched = candidate.get("code") or ""
    entries = added_row_entries(original, patched)
    if not entries:
        return []
    try:
        tree = ast.parse(str(patched))
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        return [{
            "text": e["text"], "status": "unverified",
            "reason": "patched code does not parse",
        } for e in entries]
    relevant = _relevant_findings(candidate, findings)
    quotes = [str(f.get("spec_quote") or "") for f in relevant]
    out: list[dict] = []
    for entry in entries:
        item = {"text": entry.get("text") or "",
                "key": entry.get("key") or "",
                "fn_name": entry.get("fn_name") or "",
                "status": "unverified", "reason": ""}
        if contract_formula:
            item["status"] = "formula"
            out.append(item)
            continue
        if not entry.get("literal"):
            item["reason"] = (
                f"added row {item['text']} is not literal and cannot be "
                "bounded-evaluated")
            out.append(item)
            continue
        try:
            analysis = _analyze_row(tree, entry)
        except (ValueError, TypeError, KeyError, AttributeError,
                RecursionError, MemoryError, OverflowError, StopIteration):
            item["reason"] = (
                f"added row {item['text']} could not be safely evaluated")
            out.append(item)
            continue
        if analysis.get("conflict"):
            item["status"] = "conflict"
            item["reason"] = analysis["conflict"]
            out.append(item)
            continue
        if analysis.get("verified_helper"):
            item["status"] = "helper"
            out.append(item)
            continue
        if analysis.get("has_expected"):
            rule_vals = _rule_expected_values(
                quotes, list(analysis.get("input_values") or []))
            if rule_vals:
                expected = analysis.get("expected_value")
                conflicts = [v for v in rule_vals
                             if not structured_equal(v, expected)]
                if conflicts:
                    item["status"] = "conflict"
                    item["reason"] = (
                        f"added row {item['text']} expects {expected!r} but "
                        f"the quoted public rule yields {conflicts[0]!r}")
                    out.append(item)
                    continue
        neg = analysis.get("negative") or {}
        if neg.get("is_negative"):
            exc_names = set(neg.get("exception_names") or ())
            if _clause_authorized(quotes, spec_corpus, exc_names):
                item["status"] = "negative"
                out.append(item)
                continue
            item["reason"] = (
                f"negative added row {item['text']} expects exception "
                f"{sorted(exc_names) or ['rejection']} but no quoted public "
                "raises/validation clause authorizes it")
            out.append(item)
            continue
        if analysis.get("has_expected") and (
                analysis.get("expected_value") is False
                or analysis.get("expected_value") is None):
            if _clause_authorized(quotes, spec_corpus, set()):
                item["status"] = "negative"
                out.append(item)
                continue
        if _quote_has_rule(quotes):
            item["status"] = "rule"
            item["reason"] = (
                "quoted public rule matched; full safety guard "
                "verification is still required")
            out.append(item)
            continue
        item["reason"] = (
            f"added row {item['text']} lacks a deterministic public "
            "formula, matching test-local reference helper, explicit "
            "documented rejection clause, or verifiable quoted public rule")
        out.append(item)
    return out
def target_assertion_conflict(tree: ast.Module, fn, assert_node: ast.Assert,
                              entry: dict, helpers: dict) -> str:
    """Return a conflict message when an added target assertion disagrees
    with a test-local reference helper; otherwise return empty string."""
    env = entry.get("env")
    if not isinstance(env, dict):
        return ""
    test = assert_node.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1
            and len(test.comparators) == 1
            and isinstance(test.ops[0], (ast.Eq, ast.Is))):
        return ""
    constants = entry.get("constants") or ds._module_literal_constants(tree)
    if not _branch_active(assert_node, fn, ds._parents(fn),
                          {**constants, **env}):
        return ""
    left, right = test.left, test.comparators[0]
    helper_names = set(helpers)
    left_target = _contains_target_call(left, helper_names)
    right_target = _contains_target_call(right, helper_names)
    if left_target == right_target:
        return ""
    target_side = left if left_target else right
    expected_side = right if left_target else left
    base_env = {**pe.SAFE_MODULES, **constants, **env}
    evaluator, eval_env = _row_evaluator(tree, fn, base_env)
    budget = pi.HelperEvalBudget()
    ok_exp, expected = _eval_expr_bounded(
        expected_side, evaluator, eval_env, helpers, budget)
    if not ok_exp: return ""
    args_vals = None
    for call in ast.walk(target_side):
        if not isinstance(call, ast.Call):
            continue
        if isinstance(call.func, ast.Name) and (
                call.func.id in helpers
                or call.func.id in _SAFE_BUILTIN_CALLS):
            continue
        vals, ok_args = [], True
        for arg in list(call.args) + [kw.value for kw in call.keywords]:
            ok_arg, val = _eval_expr_bounded(
                arg, evaluator, eval_env, helpers, budget)
            if not ok_arg:
                ok_args = False
                break
            vals.append(val)
        if ok_args:
            args_vals = vals
        break
    if args_vals is None: return ""
    try:
        arg_exprs = [ast.parse(repr(v), mode="eval").body
                     for v in args_vals]
    except (SyntaxError, ValueError, TypeError, RecursionError,
            MemoryError):
        return ""
    bound_names = {_call_name(c) for c in
                   _helper_calls_in(expected_side, helper_names)}
    if bound_names:
        candidates = [(n, h) for n, h in helpers.items() if n in bound_names]
    else:
        name_pool = set(env) | set(_function_param_names(fn))
        module_ids = {id(s) for s in tree.body
                      if isinstance(s, ast.FunctionDef)}
        candidates = [(n, h) for n, h in helpers.items()
                      if id(h) in module_ids
                      and _helper_call_args(h, len(args_vals), name_pool)]
        if candidates:
            expectations = _row_baseline_expectations(
                tree, fn, _parametrize_entries(tree),
                skip_assert_ids={id(assert_node)})
            candidates = [
                (n, h) for n, h in candidates
                if _helper_matches_baseline(
                    tree, fn, n, h, len(args_vals),
                    expectations, helpers)]
    results = []
    for hname, hnode in candidates:
        call = ast.Call(
            func=ast.Name(id=hname, ctx=ast.Load()),
            args=[ast.parse(ast.unparse(e), mode="eval").body
                  for e in arg_exprs],
            keywords=[])
        ok_h, hv = _eval_expr_bounded(
            call, evaluator, eval_env, helpers, budget)
        if ok_h:
            results.append((hname, hv))
    if not results: return ""
    try:
        text = ast.unparse(assert_node)[:160]
    except (ValueError, TypeError):
        text = "assertion"
    if bound_names:
        mismatched = [(n, v) for n, v in results
                      if not structured_equal(v, expected)]
        if not mismatched: return ""
        hname, hv = mismatched[0]
    elif any(structured_equal(v, expected) for _, v in results):
        return ""
    else:
        hname, hv = results[0]
    return (
        f"added assertion `{text}` expects {expected!r} but "
        f"test-local reference helper `{hname}` evaluates to "
        f"{hv!r} for row inputs {args_vals!r}")


def additive_check_reasons(candidate: dict, findings: list[dict],
                           contract_formula: bool,
                           spec_corpus: str) -> list[str]:
    verdicts = verify_added_rows(
        candidate, findings, spec_corpus,
        contract_formula=contract_formula)
    if not verdicts:
        return []
    bad = [v for v in verdicts
           if v.get("status") in ("conflict", "unverified")]
    if not bad:
        return []
    details = []
    for item in bad[:4]:
        reason = str(item.get("reason") or "").strip()
        text = str(item.get("text") or "")
        if text and text not in reason:
            reason = f"row `{text}`: {reason}"
        details.append(reason)
    return details
