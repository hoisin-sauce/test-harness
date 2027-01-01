"""Pure evaluation conflict checks for generated tests.

Extracted helpers keep the main public-contract checker module bounded.
"""
from __future__ import annotations

import ast
import math
import re

from . import deterministic_semantics as ds
from . import pure_eval as pe
from . import pure_imports as pi


def _issue(test: str, rule: str, message: str) -> dict:
    return {"test": test, "rule": rule, "message": message}


_PURE_ERRORS = (
    pe.PureEvalError, pe.PureEvalLimit, pe._UnknownPath,
) + pe.PURE_VALUE_ERRORS


def _assigned_names(node: ast.AST) -> set[str]:
    out: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assign):
            for target in sub.targets:
                out.update(ds._target_names(target))
        elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
            out.update(ds._target_names(sub.target))
        elif isinstance(sub, (ast.For, ast.AsyncFor)):
            out.update(ds._target_names(sub.target))
    return out


def _target_root_name(target: ast.AST) -> str | None:
    node = target
    while isinstance(node, (ast.Subscript, ast.Attribute, ast.Starred)):
        node = node.value
    if isinstance(node, ast.Name):
        return node.id
    return None


def _has_control_transfer(node: ast.AST) -> bool:
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef,
                                ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(current, (ast.Return, ast.Raise)):
            return True
        stack.extend(ast.iter_child_nodes(current))
    return False


def _comparison_sides(test: ast.AST) -> tuple[ast.AST, ast.AST] | None:
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1
            and len(test.comparators) == 1
            and isinstance(test.ops[0], (ast.Eq, ast.Is))):
        return None
    return test.left, test.comparators[0]


def _function_param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef
                          ) -> set[str]:
    args = list(fn.args.posonlyargs) + list(fn.args.args) \
        + list(fn.args.kwonlyargs)
    if fn.args.vararg is not None:
        args.append(fn.args.vararg)
    if fn.args.kwarg is not None:
        args.append(fn.args.kwarg)
    return {arg.arg for arg in args if arg.arg}


def _import_bound_names(stmt: ast.AST) -> set[str]:
    if isinstance(stmt, ast.Import):
        return {alias.asname or alias.name.split(".")[0]
                for alias in stmt.names}
    if isinstance(stmt, ast.ImportFrom):
        return {alias.asname or alias.name
                for alias in stmt.names if alias.name != "*"}
    return set()


def _captured_names(node: ast.AST) -> set[str]:
    """Names read from an enclosing scope by a lambda/function/class."""
    if isinstance(node, ast.Lambda):
        bound = _function_param_names(node)
        for sub in ast.walk(node.body):
            if isinstance(sub, ast.comprehension):
                bound.update(ds._target_names(sub.target))
        return {
            sub.id for sub in ast.walk(node.body)
            if isinstance(sub, ast.Name)
            and isinstance(sub.ctx, ast.Load) and sub.id not in bound
        }
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        bound = _function_param_names(node)
        declared: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, (ast.Nonlocal, ast.Global)):
                declared.update(sub.names)
        bound -= declared
        for sub in ast.walk(node):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef,
                                ast.ClassDef)) and sub is not node:
                bound.add(sub.name)
            elif isinstance(sub, ast.Assign):
                for target in sub.targets:
                    bound.update(ds._target_names(target))
            elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                bound.update(ds._target_names(sub.target))
            elif isinstance(sub, (ast.For, ast.AsyncFor)):
                bound.update(ds._target_names(sub.target))
            elif isinstance(sub, ast.comprehension):
                bound.update(ds._target_names(sub.target))
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                bound.update(_import_bound_names(sub))
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                bound.add(str(sub.name))
            elif isinstance(sub, ast.NamedExpr):
                bound.update(ds._target_names(sub.target))
        out: set[str] = set(declared)
        for stmt in node.body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) \
                        and isinstance(sub.ctx, ast.Load) \
                        and sub.id not in bound:
                    out.add(sub.id)
        return out
    if isinstance(node, ast.ClassDef):
        out = set()
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                out.update(_captured_names(stmt))
            else:
                out.update({
                    sub.id for sub in ast.walk(stmt)
                    if isinstance(sub, ast.Name)
                    and isinstance(sub.ctx, ast.Load)
                })
        return out
    return set()


def _expr_reference_roots(node: ast.AST) -> set[str]:
    roots: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            roots.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            base = sub.value
            while isinstance(base, (ast.Attribute, ast.Subscript)):
                base = base.value
            if isinstance(base, ast.Name):
                roots.add(base.id)
    return roots


def _invalidated_names(node: ast.AST) -> set[str]:
    """Names assigned, mutated, or passed to calls within one AST."""
    names: set[str] = set()
    for sub in ast.walk(node):
        targets: list[ast.AST] = []
        if isinstance(sub, ast.Assign):
            targets = list(sub.targets)
        elif isinstance(sub, (ast.AnnAssign, ast.AugAssign, ast.For,
                              ast.AsyncFor, ast.NamedExpr)):
            targets = [sub.target]
        elif isinstance(sub, ast.Delete):
            targets = list(sub.targets)
        elif isinstance(sub, (ast.With, ast.AsyncWith)):
            targets = [item.optional_vars for item in sub.items
                       if item.optional_vars is not None]
        for target in targets:
            names.update(ds._target_names(target))
            root = _target_root_name(target)
            if root is not None:
                names.add(root)
        if isinstance(sub, ast.Call):
            for arg in list(sub.args) + [kw.value for kw in sub.keywords]:
                names.update(_expr_reference_roots(arg))
            names.update(_expr_reference_roots(sub.func))
    return names


def _record_ref_bindings(stmt: ast.stmt, ref_map: dict[str, set[str]]) -> None:
    """Track local names a binding may capture or alias by reference."""
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                         ast.ClassDef)):
        ref_map[stmt.name] = _captured_names(stmt)
        return
    if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
        return
    value = stmt.value
    targets = (stmt.targets if isinstance(stmt, ast.Assign)
               else [stmt.target])
    name_targets = [target.id for target in targets
                    if isinstance(target, ast.Name)]
    if value is None:
        for name in name_targets:
            ref_map.pop(name, None)
        return
    refs: set[str] = set()
    if isinstance(value, ast.Lambda):
        refs.update(_captured_names(value))
    elif isinstance(value, ast.Name):
        refs.add(value.id)
        refs.update(ref_map.get(value.id, set()))
    elif isinstance(value, (ast.Attribute, ast.Subscript)):
        base = value
        while isinstance(base, (ast.Attribute, ast.Subscript)):
            base = base.value
        if isinstance(base, ast.Name):
            refs.add(base.id)
            refs.update(ref_map.get(base.id, set()))
    elif isinstance(value, (ast.List, ast.Tuple, ast.Set)):
        for elt in value.elts:
            if isinstance(elt, ast.Lambda):
                refs.update(_captured_names(elt))
            elif isinstance(elt, ast.Name):
                refs.add(elt.id)
                refs.update(ref_map.get(elt.id, set()))
    elif isinstance(value, ast.Dict):
        for elt in list(value.keys) + list(value.values):
            if isinstance(elt, ast.Lambda):
                refs.update(_captured_names(elt))
            elif isinstance(elt, ast.Name):
                refs.add(elt.id)
                refs.update(ref_map.get(elt.id, set()))
    elif isinstance(value, ast.Call):
        for sub in ast.walk(value):
            if isinstance(sub, ast.Lambda):
                refs.update(_captured_names(sub))
        func_root = value.func
        while isinstance(func_root, ast.Attribute):
            func_root = func_root.value
        if isinstance(func_root, ast.Name):
            refs.update(ref_map.get(func_root.id, set()))
        for arg in list(value.args) + [kw.value for kw in value.keywords]:
            if isinstance(arg, ast.Name) and arg.id in ref_map:
                refs.update(ref_map.get(arg.id, set()))
    if name_targets:
        for name in name_targets:
            if refs:
                ref_map[name] = set(refs)
            else:
                ref_map.pop(name, None)
    else:
        for target in targets:
            root = _target_root_name(target)
            if root is not None:
                ref_map.pop(root, None)


def _direct_call_names(node: ast.AST) -> set[str]:
    return {
        sub.func.id for sub in ast.walk(node)
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
    }


def _helper_call_names(node: ast.AST, helper_names: set[str]) -> list[str]:
    if not helper_names:
        return []
    found: list[str] = []
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        func = sub.func
        name = ""
        if isinstance(func, ast.Name) and func.id in helper_names:
            name = func.id
        elif isinstance(func, ast.Attribute) and any(
                isinstance(inner, ast.Name) and inner.id in helper_names
                for inner in ast.walk(func.value)):
            name = ast.unparse(func)
        if name and name not in found:
            found.append(name)
    return found


def _helper_source(call_names: list[str], evaluator: object) -> str:
    parts: list[str] = []
    for name in sorted(call_names):
        fn = getattr(evaluator, "functions", {}).get(name)
        if fn is None:
            fn = getattr(evaluator, "classes", {}).get(name)
        node = getattr(fn, "node", None)
        if node is None:
            parts.append(name)
            continue
        try:
            parts.append(ast.unparse(node))
        except pi._UNPARSE_ERRORS:
            parts.append(name)
    return "\n".join(parts)


def _no_mutate_symbols(contract: object) -> set[str]:
    out: set[str] = set()
    if not isinstance(contract, dict):
        return out
    for entry in contract.get("exports") or []:
        if not isinstance(entry, dict):
            continue
        text = " ".join(
            [str(entry.get("returns") or "")]
            + [str(x) for x in entry.get("behavior") or []]
            + [str(x) for x in entry.get("raises") or []])
        if re.search(r"\b(?:does\s+not|doesn't|never)\s+mutat\w*|"
                     r"\bwithout\s+mutat\w*|\bnot\s+mutated\b|\bimmutab",
                     text, re.I):
            leaf = str(entry.get("symbol") or "").split(".")[-1]
            if leaf:
                out.add(leaf)
    return out


def _undefined_annotation_names(tree: ast.Module,
                               fn: ast.FunctionDef | ast.AsyncFunctionDef
                               ) -> list[str]:
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            if any(alias.name == "annotations" for alias in node.names):
                return []
    if isinstance(__builtins__, dict):
        defined: set[str] = set(__builtins__.keys())
    else:
        defined = set(dir(__builtins__))
    defined.update({
        "list", "tuple", "dict", "set", "str", "int", "float", "bool",
        "object", "None", "any", "bytes", "type"})
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                defined.update(ds._target_names(target))
        elif isinstance(node, ast.AnnAssign):
            defined.update(ds._target_names(node.target))
    annotations: list[ast.AST] = []
    args = (list(fn.args.posonlyargs) + list(fn.args.args)
            + list(fn.args.kwonlyargs))
    if fn.args.vararg:
        args.append(fn.args.vararg)
    if fn.args.kwarg:
        args.append(fn.args.kwarg)
    for arg in args:
        if arg.annotation is not None:
            annotations.append(arg.annotation)
    if fn.returns is not None:
        annotations.append(fn.returns)
    missing: list[str] = []
    for annotation in annotations:
        for node in ast.walk(annotation):
            if isinstance(node, ast.Name) and node.id not in defined:
                if node.id not in missing:
                    missing.append(node.id)
            elif isinstance(node, ast.Attribute):
                base = node
                while isinstance(base, ast.Attribute):
                    base = base.value
                if isinstance(base, ast.Name) and base.id not in defined \
                        and base.id not in missing:
                    missing.append(base.id)
    return missing


def _pure_assertion_conflicts(test_name: str,
                              fn: ast.FunctionDef | ast.AsyncFunctionDef,
                              tree: ast.Module,
                              constants: dict,
                              contract: object = None) -> list[dict]:
    out: list[dict] = []
    missing_annotations = _undefined_annotation_names(tree, fn)
    if missing_annotations:
        out.append(_issue(
            test_name, "undefined_annotation_name",
            f"test function annotation references undefined name(s) "
            f"{missing_annotations}"))
    row_envs = ds._parametrize_envs(fn, constants) or [{}]
    local_names = {
        node.name for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)) and node is not fn}
    local_names.update(
        node.name for node in ast.walk(fn)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)) and node is not fn)
    identifiers = {
        node.id for node in ast.walk(fn) if isinstance(node, ast.Name)}
    identifiers.update(
        node.attr for node in ast.walk(fn)
        if isinstance(node, ast.Attribute))
    preserve_mutables = bool(
        _no_mutate_symbols(contract) & identifiers)
    budget = pi.HelperEvalBudget()
    max_helper_rows = 64
    for row_index, row in enumerate(row_envs):
        isolated = pi.clone_literal_pair(constants, row)
        if isolated is None:
            continue
        row_constants, row_copy = isolated
        env = {**pe.SAFE_MODULES, **row_constants, **row_copy}
        evaluator = pe.evaluator_for_tree(tree, env)
        opaque_results: set[str] = set()
        result_values: dict[str, list[dict]] = {}
        opaque_mutations: dict[str, dict] = {}
        ref_map: dict[str, set[str]] = {}
        escaped_tainted: set[str] = set()
        shadowed_names = _function_param_names(fn)
        helpers_allowed = row_index < max_helper_rows

        def mutation_state(name: str) -> dict:
            return opaque_mutations.setdefault(
                name, {"exact": None, "appended": [], "unknown": False})

        def record_opaque_mutation(stmt: ast.stmt) -> None:
            if isinstance(stmt, (ast.Assign, ast.AugAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) \
                    else [stmt.target]
                for target in targets:
                    root = _target_root_name(target)
                    if root is None or root not in opaque_results:
                        continue
                    if isinstance(target, ast.Name):
                        if isinstance(stmt, ast.AugAssign):
                            mutation_state(root)["unknown"] = True
                        continue
                    mutation_state(root)["unknown"] = True
                return
            if isinstance(stmt, ast.Delete):
                for target in stmt.targets:
                    root = _target_root_name(target)
                    if root is not None and root in opaque_results:
                        mutation_state(root)["unknown"] = True
                return
            if not isinstance(stmt, ast.Expr) or not isinstance(
                    stmt.value, ast.Call):
                return
            call = stmt.value
            func = call.func
            if not (isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)):
                return
            var, attr = func.value.id, func.attr
            if var not in opaque_results:
                return
            if attr in ("pop", "remove", "sort", "reverse", "insert"):
                mutation_state(var)["unknown"] = True
                return
            if attr == "clear":
                state = mutation_state(var)
                state["exact"] = []
                state["appended"] = []
                state["unknown"] = False
                return
            if attr in ("append", "extend"):
                vals: list[object] = []
                for arg in call.args:
                    try:
                        vals.append(ast.literal_eval(arg))
                    except (ValueError, TypeError, SyntaxError,
                            MemoryError, RecursionError, OverflowError,
                            StopIteration):
                        mutation_state(var)["unknown"] = True
                        return
                state = mutation_state(var)
                if len(call.args) == 1 and attr == "extend" \
                        and isinstance(vals[0], (list, tuple)):
                    additions = list(vals[0])
                else:
                    additions = vals
                state["appended"].extend(additions)
                if state["exact"] is not None:
                    state["exact"].extend(additions)
                return
            if attr in ("update", "setdefault", "popitem"):
                mutation_state(var)["unknown"] = True

        def process_block(stmts: list[ast.stmt]) -> bool:
            nonlocal env
            for stmt in stmts:
                if isinstance(stmt, (ast.Return, ast.Raise)):
                    return True
                if isinstance(stmt, ast.If):
                    try:
                        cond = evaluator.eval_expr(stmt.test, env)
                    except _PURE_ERRORS:
                        cond = pe.UNKNOWN
                    if cond is pe.UNKNOWN or not isinstance(cond, bool):
                        roots = _invalidated_names(stmt)
                        pending = list(roots)
                        seen_roots: set[str] = set()
                        while pending:
                            current = pending.pop()
                            if current in seen_roots:
                                continue
                            seen_roots.add(current)
                            deps = ref_map.get(current)
                            if deps:
                                pending.extend(deps)
                        for name in seen_roots:
                            escaped_tainted.add(name)
                            env.pop(name, None)
                            opaque_mutations.pop(name, None)
                        for name in _assigned_names(stmt):
                            shadowed_names.add(name)
                        for sub in ast.walk(stmt):
                            if isinstance(sub, (ast.Import, ast.ImportFrom)):
                                shadowed_names.update(_import_bound_names(sub))
                        continue
                    branch = stmt.body if cond else stmt.orelse
                    if branch and process_block(branch):
                        return True
                    continue
                if isinstance(stmt, ast.Assert):
                    if evaluator.saw_unordered_iteration:
                        continue
                    sides = _comparison_sides(stmt.test)
                    handled_result = False
                    if sides is not None:
                        left, right = sides
                        for var, expr in ((left, right), (right, left)):
                            if isinstance(var, ast.Name) \
                                    and var.id in opaque_results:
                                handled_result = True
                                if var.id in escaped_tainted:
                                    continue
                                if _direct_call_names(expr) \
                                        & shadowed_names:
                                    continue
                                active_helpers = (
                                    set(evaluator.functions)
                                    | set(evaluator.classes)
                                ) - shadowed_names
                                call_names = _helper_call_names(
                                    expr, active_helpers)
                                helper_expr = ""
                                if call_names:
                                    if not helpers_allowed:
                                        continue
                                    try:
                                        helper_expr = ast.unparse(expr)
                                    except pi._UNPARSE_ERRORS:
                                        continue
                                    source = _helper_source(
                                        call_names, evaluator)
                                    helper_env = {
                                        **pe.SAFE_MODULES,
                                        **row_constants, **row_copy, **env,
                                    }
                                    val = pi.evaluate_helper_expression(
                                        evaluator, expr, helper_env, budget,
                                        helper_source=source)
                                    if val is pi.HELPER_SKIP:
                                        continue
                                    provenance = "local_helper"
                                else:
                                    try:
                                        val = evaluator.eval_expr(expr, env)
                                    except _PURE_ERRORS:
                                        continue
                                    if evaluator.saw_unordered_iteration:
                                        continue
                                    provenance = "known_expression"
                                if not pi.is_concrete_value(val):
                                    continue
                                bucket = result_values.setdefault(
                                    var.id, [])
                                if all(not _same_value(
                                        val, entry["value"])
                                       for entry in bucket):
                                    bucket.append({
                                        "value": val,
                                        "provenance": provenance,
                                        "helper_expr": helper_expr,
                                    })
                                state = opaque_mutations.get(var.id)
                                if state and not state.get("unknown"):
                                    exact = state.get("exact")
                                    if exact is not None:
                                        if isinstance(val, (list, tuple)) \
                                                and list(val) != exact:
                                            out.append(_issue(
                                                test_name,
                                                "mutated_opaque_assertion",
                                                f"assertion expects {var.id!r} "
                                                f"to equal {val!r} after it was "
                                                f"cleared and rebuilt as "
                                                f"{exact!r}"))
                                    else:
                                        appended = state.get("appended") or []
                                        if isinstance(val, (list, tuple)) \
                                                and appended and any(
                                                    item not in val
                                                    for item in appended):
                                            out.append(_issue(
                                                test_name,
                                                "mutated_opaque_assertion",
                                                f"assertion expects {var.id!r} "
                                                f"to equal {val!r}, but it was "
                                                f"mutated by appending "
                                                f"{appended!r}"))
                    if handled_result:
                        continue
                    if local_names and ds._expr_has_local_call(
                            stmt.test, local_names):
                        continue
                    try:
                        val = evaluator.eval_expr(stmt.test, env)
                    except _PURE_ERRORS:
                        continue
                    if evaluator.saw_unordered_iteration:
                        continue
                    try:
                        is_true = evaluator._truth(val)
                    except _PURE_ERRORS:
                        continue
                    if not is_true:
                        try:
                            source = ast.unparse(stmt.test)
                        except pi._UNPARSE_ERRORS:
                            source = "assertion"
                        out.append(_issue(
                            test_name, "false_pure_assertion",
                            f"top-level assertion `{source}` is false for "
                            f"parametrized inputs {row!r} by pure evaluation"))
                    continue
                record_opaque_mutation(stmt)
                _record_ref_bindings(stmt, ref_map)
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    bound_targets = (
                        stmt.targets if isinstance(stmt, ast.Assign)
                        else [stmt.target])
                    for bound_target in bound_targets:
                        for bound_name in ds._target_names(bound_target):
                            escaped_tainted.discard(bound_name)
                for name in (_assigned_names(stmt)
                             | _import_bound_names(stmt)):
                    shadowed_names.add(name)
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef)):
                    shadowed_names.discard(stmt.name)
                reset_targets: list[ast.AST] = []
                if isinstance(stmt, ast.Assign):
                    reset_targets = list(stmt.targets)
                elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
                    reset_targets = [stmt.target]
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    reset_targets = [stmt.target]
                for reset_target in reset_targets:
                    for reset_name in ds._target_names(reset_target):
                        opaque_results.discard(reset_name)
                        result_values.pop(reset_name, None)
                        opaque_mutations.pop(reset_name, None)
                setup_helper_skip = False
                active_setup_helpers = (
                    set(evaluator.functions) | set(evaluator.classes)
                ) - shadowed_names
                if helpers_allowed and isinstance(
                        stmt, (ast.Assign, ast.AnnAssign)) \
                        and stmt.value is not None:
                    setup_calls = _helper_call_names(
                        stmt.value, active_setup_helpers)
                    if setup_calls:
                        setup_env = {
                            **pe.SAFE_MODULES, **row_constants,
                            **row_copy, **env,
                        }
                        setup_val = pi.evaluate_helper_expression(
                            evaluator, stmt.value, setup_env, budget,
                            helper_source=_helper_source(
                                setup_calls, evaluator))
                        if setup_val is pi.HELPER_SKIP:
                            setup_helper_skip = True
                        else:
                            try:
                                setup_targets = (
                                    stmt.targets
                                    if isinstance(stmt, ast.Assign)
                                    else [stmt.target])
                                for setup_target in setup_targets:
                                    evaluator.assign_target(
                                        setup_target, setup_val, env)
                                continue
                            except _PURE_ERRORS:
                                setup_helper_skip = True
                # Execute pure setup/loop statements; treat statements with
                # unknown/imported calls as opaque bindings and taint mutable
                # arguments so later assertions about mutated state are
                # skipped.
                snapshot = dict(env)
                try:
                    if setup_helper_skip:
                        raise pe._UnknownPath()
                    result = evaluator.exec_block([stmt], env,
                                                  allow_fallthrough=True)
                    if result is not pe._NO_RETURN:
                        return True
                    continue
                except _PURE_ERRORS:
                    env.clear()
                    env.update(snapshot)
                    if _has_control_transfer(stmt):
                        return True
                targets = _assigned_names(stmt)
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)) \
                        and stmt.value is not None and any(
                            isinstance(sub, ast.Call)
                            for sub in ast.walk(stmt.value)):
                    for name in targets:
                        opaque_results.add(name)
                taint_roots: set[str] = set()
                for sub in ast.walk(stmt):
                    if not isinstance(sub, ast.Call):
                        continue
                    fn_node = sub.func
                    method_receiver: str | None = None
                    if isinstance(fn_node, ast.Attribute):
                        method_receiver = _target_root_name(fn_node)
                    while isinstance(fn_node, ast.Attribute):
                        fn_node = fn_node.value
                    if isinstance(fn_node, ast.Name):
                        if not (isinstance(stmt, ast.Expr)
                                and stmt.value is sub
                                and method_receiver in opaque_results):
                            taint_roots.add(fn_node.id)
                    for arg in list(sub.args) + [
                            kw.value for kw in sub.keywords]:
                        for inner in ast.walk(arg):
                            if isinstance(inner, ast.Name):
                                taint_roots.add(inner.id)
                # Propagate escape taint through aliases and callback/closure
                # captures so opaque calls cannot mutate tracked state without
                # invalidating later pure assertions about it.
                captured_deps: set[str] = set()
                pending = list(taint_roots)
                seen_roots: set[str] = set()
                while pending:
                    current = pending.pop()
                    if current in seen_roots:
                        continue
                    seen_roots.add(current)
                    deps = ref_map.get(current)
                    if deps:
                        captured_deps.update(deps)
                        pending.extend(deps)
                for root in seen_roots | captured_deps:
                    if preserve_mutables and root in row:
                        continue
                    is_local = (
                        root in env or root in opaque_results
                        or root in result_values or root in ref_map
                        or root in row or root in row_constants)
                    if not is_local:
                        continue
                    val = env.get(root)
                    is_captured = root in captured_deps
                    tracks_unknown = (root in opaque_results
                                      or root in result_values)
                    if not is_captured and not tracks_unknown:
                        if isinstance(val, (int, float, bool, str,
                                            type(None))):
                            continue
                        if isinstance(val, tuple) and all(
                                isinstance(x, (int, float, bool, str,
                                               type(None))) for x in val):
                            continue
                    escaped_tainted.add(root)
                    env.pop(root, None)
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    targets = {n for n in targets
                               if n not in opaque_results}
                for name in targets:
                    env.pop(name, None)
            return False

        process_block(fn.body)
        if evaluator.saw_unordered_iteration:
            result_values = {}
        for var, entries in result_values.items():
            if len(entries) < 2:
                continue
            rendered = sorted({
                pi.render_concrete_value(entry["value"])
                for entry in entries
            })
            if len(rendered) < 2:
                continue
            message = (
                f"test appears internally inconsistent: result {var!r} is "
                f"asserted equal to conflicting concrete values {rendered} "
                f"for parametrized inputs {row!r}")
            helper_exprs = sorted({
                entry["helper_expr"] for entry in entries
                if entry.get("helper_expr")
            })
            if helper_exprs:
                joined = "; ".join(f"`{src}`" for src in helper_exprs)
                message += (
                    f"; local helper expression {joined} disagrees with "
                    f"another expected value, so reconcile the expectations "
                    f"against the public contract/invariant instead of "
                    f"trusting the helper blindly")
            else:
                message += (
                    "; reconcile the conflicting expectations against the "
                    "public contract/invariant")
            out.append(_issue(
                test_name, "contradictory_result_assertions", message))
    # Deduplicate issues produced across rows.
    unique: list[dict] = []
    seen: set[tuple] = set()
    for item in out:
        key = (item.get("test"), item.get("rule"), item.get("message"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _same_value(a: object, b: object) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b
    if isinstance(a, complex) and isinstance(b, complex):
        return (_same_value(a.real, b.real)
                and _same_value(a.imag, b.imag))
    try:
        return bool(a == b)
    except (TypeError, ValueError, ArithmeticError, MemoryError,
            StopIteration, RecursionError):
        return False


