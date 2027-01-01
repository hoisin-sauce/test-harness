"""Bounded secondary-assertion consistency checks for generated tests.

These checks only evaluate small, concrete control-flow/loop patterns over
values already established by an earlier assertion or pure local helper.  Any
unknown call, mutation, slice, non-concrete value, or unsupported statement
fails closed and skips the affected assertion instead of guessing.
"""
from __future__ import annotations

import ast

from . import deterministic_semantics as ds
from . import pure_eval as pe
from . import pure_imports as pi
from .pure_assertion_checks import (
    _PURE_ERRORS,
    _function_param_names,
    _helper_call_names,
    _helper_source,
    _record_ref_bindings,
    _target_root_name,
)


_MAX_LOOP_ITEMS = 64

_SAFE_BUILTIN_NAMES = frozenset({
    "abs", "all", "any", "bool", "chr", "dict", "divmod", "enumerate",
    "float", "int", "isinstance", "iter", "len", "list", "max", "min",
    "next", "ord", "print", "range", "repr", "reversed", "round", "set",
    "sorted", "str", "sum", "tuple", "zip",
})

_READ_ONLY_METHODS = frozenset({
    "capitalize", "casefold", "count", "copy", "endswith", "find",
    "get", "index", "isalnum", "isalpha", "isascii", "isdigit",
    "islower", "isspace", "isupper", "items", "join", "keys", "lower",
    "lstrip", "partition", "replace", "rfind", "rpartition", "rsplit",
    "rstrip", "split", "splitlines", "startswith", "strip", "swapcase",
    "title", "upper", "values", "zfill",
})


def _issue(test: str, message: str, stmt: ast.AST) -> dict:
    item = {"test": test, "rule": "contradictory_secondary_assertion",
            "message": message}
    line = getattr(stmt, "lineno", None)
    if isinstance(line, int):
        item["line"] = line
    try:
        item["excerpt"] = ast.unparse(stmt)
    except pi._UNPARSE_ERRORS:
        pass
    return item


def _expr_names(node: ast.AST) -> set[str]:
    return {
        sub.id for sub in ast.walk(node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    }


def _clone_value(value: object) -> object | None:
    isolated = pi.clone_literal_pair({}, {"value": value})
    if isolated is None:
        return None
    return isolated[1].get("value")


def _unsafe_expression(node: ast.AST, active_helpers: set[str],
                       shadowed: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Await, ast.Yield, ast.YieldFrom,
                             ast.NamedExpr, ast.Slice)):
            return True
        if not isinstance(sub, ast.Call):
            continue
        func = sub.func
        if isinstance(func, ast.Attribute):
            return True
        if not isinstance(func, ast.Name):
            return True
        if func.id in _SAFE_BUILTIN_NAMES:
            continue
        if func.id in active_helpers and func.id not in shadowed:
            continue
        return True
    return False


class _RowContext:
    def __init__(self, tree: ast.Module, env: dict, budget: object) -> None:
        self.evaluator = pe.evaluator_for_tree(tree, dict(env))
        self.base_env = dict(env)
        self.budget = budget
        self.shadowed: set[str] = set()

    def active_helpers(self) -> set[str]:
        return (set(self.evaluator.functions)
                | set(self.evaluator.classes)) - self.shadowed

    def eval_value(self, expr: ast.AST, env: dict, *,
                   allow_range: bool = False) -> object | None:
        helpers = self.active_helpers()
        if _unsafe_expression(expr, helpers, self.shadowed):
            return None
        direct = {
            sub.func.id for sub in ast.walk(expr)
            if isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
        }
        if direct & self.shadowed:
            return None
        call_names = _helper_call_names(expr, helpers)
        if self.evaluator.saw_unordered_iteration:
            return None
        try:
            if call_names:
                if hasattr(self.budget, "remaining_evals") \
                        and self.budget.remaining_evals <= 0:
                    return None
                source = _helper_source(call_names, self.evaluator)
                helper_env = {**self.base_env, **env}
                value = pi.evaluate_helper_expression(
                    self.evaluator, expr, helper_env, self.budget,
                    helper_source=source)
                if value is pi.HELPER_SKIP:
                    return None
            else:
                value = self.evaluator.eval_expr(expr, env)
        except _PURE_ERRORS:
            return None
        if self.evaluator.saw_unordered_iteration:
            return None
        if value is pe.UNKNOWN:
            return None
        if allow_range and isinstance(value, range):
            return value
        if not pi.is_concrete_value(value):
            return None
        return value

    def eval_bool(self, test: ast.AST, env: dict) -> bool | None:
        value = self.eval_value(test, env)
        if value is None:
            return None
        try:
            return bool(value)
        except (TypeError, ValueError, ArithmeticError, MemoryError,
                StopIteration, RecursionError):
            return None


class _State:
    def __init__(self, env: dict) -> None:
        self.env = env
        self.opaque_vars: set[str] = set()
        self.established: set[str] = set()
        self.alias_groups: dict[str, set[str]] = {}
        self.ref_map: dict[str, set[str]] = {}
        self.shadowed: set[str] = set()
        self.reported: set[tuple[int | None, str]] = set()

    def group_for(self, name: str) -> set[str]:
        group = self.alias_groups.get(name)
        if group is None:
            group = {name}
            self.alias_groups[name] = group
        return group

    def add_alias(self, target: str, source: str) -> None:
        if target == source:
            return
        group = self.group_for(source)
        self.remove_from_alias(target)
        group.add(target)
        self.alias_groups[target] = group

    def remove_from_alias(self, name: str) -> None:
        group = self.alias_groups.get(name)
        if group is not None:
            group.discard(name)
            if len(group) <= 1:
                for member in list(group):
                    self.alias_groups.pop(member, None)
        self.alias_groups.pop(name, None)

    def drop_names(self, names: set[str]) -> None:
        if not names:
            return
        to_drop: set[str] = set()
        for name in names:
            group = self.alias_groups.get(name)
            to_drop.update(group if group is not None else {name})
        for name in to_drop:
            self.env.pop(name, None)
            self.established.discard(name)
            self.remove_from_alias(name)

    def drop_group(self, name: str, extra: set[str] | None = None) -> None:
        names = {name}
        if extra:
            names.update(extra)
        self.drop_names(names)
        group = self.alias_groups.get(name)
        if group is not None:
            self.drop_names(set(group))


def _expand_refs(names: set[str], ref_map: dict[str, set[str]]) -> set[str]:
    out: set[str] = set()
    pending = list(names)
    while pending:
        name = pending.pop()
        if name in out:
            continue
        out.add(name)
        refs = ref_map.get(name)
        if refs:
            pending.extend(refs)
    return out


def _call_mutation_names(call: ast.Call, state: _State,
                         ctx: _RowContext) -> set[str]:
    names: set[str] = set()
    func = call.func
    if isinstance(func, ast.Attribute):
        root = _target_root_name(func)
        if root is not None:
            if func.attr not in _READ_ONLY_METHODS:
                names.update(_expand_refs({root}, state.ref_map))
            else:
                names.update(state.ref_map.get(root, set()))
        return names
    if not isinstance(func, ast.Name):
        roots = _expr_names(func)
        return _expand_refs(roots, state.ref_map)
    name = func.id
    if name in _SAFE_BUILTIN_NAMES:
        return set()
    helpers = ctx.active_helpers()
    if name in helpers and name not in state.shadowed:
        roots: set[str] = set()
        for arg in list(call.args) + [kw.value for kw in call.keywords]:
            roots.update(_expr_names(arg))
        roots.update(state.ref_map.get(name, set()))
        return _expand_refs(roots, state.ref_map)
    roots: set[str] = set()
    for arg in list(call.args) + [kw.value for kw in call.keywords]:
        roots.update(_expr_names(arg))
    roots.update(state.ref_map.get(name, set()))
    roots.update({name})
    return _expand_refs(roots, state.ref_map)


def _expr_mutation_names(node: ast.AST, state: _State,
                         ctx: _RowContext) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            names.update(_call_mutation_names(sub, state, ctx))
    return names


def _node_mutation_names(node: ast.AST, state: _State,
                         ctx: _RowContext) -> set[str]:
    names: set[str] = set(_expr_mutation_names(node, state, ctx))
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assign):
            for target in sub.targets:
                root = _target_root_name(target)
                if root is not None:
                    names.add(root)
        elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
            root = _target_root_name(sub.target)
            if root is not None:
                names.add(root)
        elif isinstance(sub, ast.Delete):
            for target in sub.targets:
                root = _target_root_name(target)
                if root is not None:
                    names.add(root)
        elif isinstance(sub, (ast.For, ast.AsyncFor)):
            for target_name in ds._target_names(sub.target):
                names.add(target_name)
    return names


def _invalidate_expr_mutations(node: ast.AST, state: _State,
                               ctx: _RowContext) -> bool:
    names = _expr_mutation_names(node, state, ctx)
    if not names:
        return False
    state.drop_names(names)
    return True


class _LoopFrame:
    def __init__(self, expr_text: str, source_name: str | None,
                 source_value: object, index: int, element: object,
                 target_name: str) -> None:
        self.expr_text = expr_text
        self.source_name = source_name
        self.source_value = source_value
        self.index = index
        self.element = element
        self.target_name = target_name


def _iterable_values(expr: ast.AST, env: dict,
                     ctx: _RowContext) -> list | None:
    value = ctx.eval_value(expr, env, allow_range=True)
    if value is None:
        return None
    if isinstance(value, range):
        if len(value) > _MAX_LOOP_ITEMS:
            return None
        return list(value)
    if isinstance(value, (list, tuple, str)):
        if len(value) > _MAX_LOOP_ITEMS:
            return None
        return list(value)
    return None


def _iteration_message(excerpt: str, row: dict, frame: _LoopFrame,
                       line: int | None) -> str:
    source_render = pi.render_concrete_value(frame.source_value)
    elem_render = pi.render_concrete_value(frame.element)
    line_part = f" (line {line})" if line is not None else ""
    return (
        f"secondary assertion `{excerpt}` is false for parametrized inputs "
        f"{row!r}: iterating `{frame.expr_text}` over known value "
        f"{source_render} gives element {elem_render} at index "
        f"{frame.index}, contradicting the assertion{line_part}")


def _top_level_message(excerpt: str, row: dict, env: dict,
                       established: set[str], test: ast.AST,
                       line: int | None) -> str:
    names = sorted(_expr_names(test) & established)
    evidence = []
    for name in names:
        if name in env:
            evidence.append(
                f"{name}={pi.render_concrete_value(env[name])}")
    if not evidence:
        evidence = ["established concrete result value"]
    line_part = f" (line {line})" if line is not None else ""
    return (
        f"secondary assertion `{excerpt}` is false for parametrized inputs "
        f"{row!r}: established value(s) {', '.join(evidence)} contradict the "
        f"assertion{line_part}")


def _record_establishment(var: str, expr: ast.AST, env: dict,
                          state: _State, ctx: _RowContext,
                          allow_establish: bool) -> bool:
    if not allow_establish or var in env:
        return False
    value = ctx.eval_value(expr, env)
    if value is None:
        return False
    cloned = _clone_value(value)
    if cloned is None:
        return False
    env[var] = cloned
    state.established.add(var)
    return True


def _handle_assert(stmt: ast.Assert, state: _State, ctx: _RowContext,
                   row: dict, issues: list[dict], test_name: str,
                   loop_stack: list[_LoopFrame], allow_establish: bool
                   ) -> None:
    env = state.env
    if _invalidate_expr_mutations(stmt.test, state, ctx):
        return
    direct_whole_eq = False
    test = stmt.test
    if isinstance(test, ast.Compare) and len(test.ops) == 1 \
            and len(test.comparators) == 1 \
            and isinstance(test.ops[0], ast.Eq):
        left, right = test.left, test.comparators[0]
        if isinstance(left, ast.Name) or isinstance(right, ast.Name):
            direct_whole_eq = True
        for var_node, expr in ((left, right), (right, left)):
            if isinstance(var_node, ast.Name):
                if _record_establishment(
                        var_node.id, expr, env, state, ctx,
                        allow_establish):
                    continue
    if direct_whole_eq and not loop_stack:
        return
    names = _expr_names(test)
    loop_names = {frame.target_name for frame in loop_stack}
    if not loop_stack and not (names & state.established):
        return
    if loop_stack and not (names & (state.established | loop_names)):
        return
    verdict = ctx.eval_bool(test, env)
    if verdict is not False:
        return
    try:
        excerpt = ast.unparse(stmt)
    except pi._UNPARSE_ERRORS:
        excerpt = "assertion"
    line = stmt.lineno if isinstance(getattr(stmt, "lineno", None), int) \
        else None
    key = (line, excerpt)
    if loop_stack and key in state.reported:
        return
    if loop_stack:
        state.reported.add(key)
        message = _iteration_message(
            excerpt, row, loop_stack[-1], line)
    else:
        message = _top_level_message(
            excerpt, row, env, state.established, test, line)
    issues.append(_issue(test_name, message, stmt))


def _handle_assignment(stmt: ast.stmt, state: _State, ctx: _RowContext
                       ) -> None:
    if isinstance(stmt, ast.Assign):
        targets = stmt.targets
        value = stmt.value
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            for target in targets:
                root = _target_root_name(target)
                if root is not None:
                    state.drop_group(root)
            if value is not None:
                mutated = _expr_mutation_names(value, state, ctx)
                state.drop_names(mutated)
            _record_ref_bindings(stmt, state.ref_map)
            return
        target_name = targets[0].id
    elif isinstance(stmt, ast.AnnAssign):
        if not isinstance(stmt.target, ast.Name):
            root = _target_root_name(stmt.target)
            if root is not None:
                state.drop_group(root)
            if stmt.value is not None:
                mutated = _expr_mutation_names(stmt.value, state, ctx)
                state.drop_names(mutated)
            _record_ref_bindings(stmt, state.ref_map)
            return
        target_name = stmt.target.id
        value = stmt.value
    else:
        return

    _record_ref_bindings(stmt, state.ref_map)
    value = value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None
    if value is None:
        state.remove_from_alias(target_name)
        state.env.pop(target_name, None)
        state.established.discard(target_name)
        state.opaque_vars.discard(target_name)
        return
    mutated = _expr_mutation_names(value, state, ctx)
    if mutated:
        state.drop_names(mutated)
    eval_value = ctx.eval_value(value, state.env)
    source_name = value.id if isinstance(value, ast.Name) else None
    if eval_value is None:
        state.remove_from_alias(target_name)
        state.env.pop(target_name, None)
        state.established.discard(target_name)
        if source_name is not None and (
                source_name in state.env or source_name in state.opaque_vars
                or source_name in state.established
                or source_name in state.ref_map):
            state.add_alias(target_name, source_name)
            if source_name in state.opaque_vars:
                state.opaque_vars.add(target_name)
                return
        if any(isinstance(sub, ast.Call) for sub in ast.walk(value)):
            state.opaque_vars.add(target_name)
            state.established.discard(target_name)
        else:
            state.opaque_vars.discard(target_name)
        return
    cloned = _clone_value(eval_value)
    if cloned is None:
        state.remove_from_alias(target_name)
        state.env.pop(target_name, None)
        state.established.discard(target_name)
        return
    state.remove_from_alias(target_name)
    state.env[target_name] = cloned
    if source_name is not None and source_name in state.env \
            and isinstance(state.env.get(source_name),
                           (list, dict, set)):
        state.add_alias(target_name, source_name)
        if source_name in state.established:
            state.established.add(target_name)
    elif source_name is not None:
        state.alias_groups.pop(target_name, None)
    if any(isinstance(sub, ast.Call) for sub in ast.walk(value)):
        state.opaque_vars.add(target_name)
        state.established.add(target_name)
    else:
        state.opaque_vars.discard(target_name)


def _handle_for(stmt: ast.For, state: _State, ctx: _RowContext,
                row: dict, issues: list[dict], test_name: str,
                loop_stack: list[_LoopFrame], depth: int) -> bool:
    env = state.env
    target = stmt.target
    if not isinstance(target, ast.Name):
        _skip_loop(stmt.body, state, ctx)
        return False
    if target.id in env:
        _skip_loop(stmt.body, state, ctx)
        state.drop_names({target.id})
        return False
    if stmt.orelse:
        _skip_loop(stmt.body, state, ctx)
        _skip_loop(stmt.orelse, state, ctx)
        return False
    if any(isinstance(sub, (ast.Return, ast.Raise, ast.Break,
                            ast.Continue))
           for sub in ast.walk(ast.Module(body=stmt.body,
                                          type_ignores=[]))):
        _skip_loop(stmt.body, state, ctx)
        return False
    if depth > 4:
        _skip_loop(stmt.body, state, ctx)
        return False
    iterable = _iterable_values(stmt.iter, env, ctx)
    if iterable is None:
        _skip_loop(stmt.body, state, ctx)
        return False
    protected = set(state.established)
    for name in env:
        if isinstance(env.get(name), (list, tuple, dict, set)):
            protected.add(name)
    protected = _expand_refs(protected, state.ref_map)
    mutations = _node_mutation_names(
        ast.Module(body=stmt.body, type_ignores=[]), state, ctx)
    if mutations & protected:
        state.drop_names(mutations)
        return False
    source_name = None
    iter_root = _target_root_name(stmt.iter)
    if iter_root in env:
        source_name = iter_root
    source_value = env.get(source_name) if source_name else list(iterable)
    if source_value is None:
        source_value = list(iterable)
    try:
        expr_text = ast.unparse(stmt.iter)
    except pi._UNPARSE_ERRORS:
        expr_text = "iterable"
    assigned_in_body = _assigned_names(stmt.body)
    for index, element in enumerate(iterable):
        iter_env = dict(env)
        iter_env[target.id] = element
        frame = _LoopFrame(
            expr_text, source_name, source_value, index, element,
            target.id)
        saved_env = state.env
        state.env = iter_env
        try:
            _process_block(
                state, stmt.body, ctx, row, issues, test_name,
                loop_stack + [frame], depth + 1, allow_establish=False)
        finally:
            state.env = saved_env
        if state.env is not env:
            state.env = env
    for name in assigned_in_body | {target.id}:
        state.env.pop(name, None)
        state.established.discard(name)
        state.remove_from_alias(name)
    return False


def _assigned_names(stmts: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Assign):
                for target in sub.targets:
                    names.update(ds._target_names(target))
            elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                names.update(ds._target_names(sub.target))
            elif isinstance(sub, (ast.For, ast.AsyncFor)):
                names.update(ds._target_names(sub.target))
    return names


def _skip_loop(body: list[ast.stmt], state: _State,
               ctx: _RowContext) -> None:
    names = _node_mutation_names(
        ast.Module(body=body, type_ignores=[]), state, ctx)
    if names:
        state.drop_names(names)


def _handle_if(stmt: ast.If, state: _State, ctx: _RowContext,
               row: dict, issues: list[dict], test_name: str,
               loop_stack: list[_LoopFrame], depth: int,
               allow_establish: bool) -> bool:
    if _invalidate_expr_mutations(stmt.test, state, ctx):
        names = _node_mutation_names(
            ast.Module(body=stmt.body + stmt.orelse, type_ignores=[]),
            state, ctx)
        state.drop_names(names)
        return False
    condition = ctx.eval_bool(stmt.test, state.env)
    if condition is None:
        names = _node_mutation_names(
            ast.Module(body=stmt.body + stmt.orelse, type_ignores=[]),
            state, ctx)
        state.drop_names(names)
        has_transfer = any(
            isinstance(sub, (ast.Return, ast.Raise))
            for sub in ast.walk(ast.Module(
                body=stmt.body + stmt.orelse, type_ignores=[])))
        return has_transfer
    branch = stmt.body if condition else stmt.orelse
    if not branch:
        return False
    return _process_block(
        state, branch, ctx, row, issues, test_name,
        loop_stack, depth, allow_establish)


def _handle_unsupported(stmt: ast.stmt, state: _State,
                        ctx: _RowContext) -> None:
    names = _node_mutation_names(stmt, state, ctx)
    if names:
        state.drop_names(names)
    for name in _assigned_names([stmt]):
        state.env.pop(name, None)
        state.established.discard(name)
        state.remove_from_alias(name)
    for name in ds._target_names(getattr(stmt, "target", None)):
        state.env.pop(name, None)
        state.established.discard(name)
        state.remove_from_alias(name)


def _process_block(state: _State, stmts: list[ast.stmt],
                   ctx: _RowContext, row: dict, issues: list[dict],
                   test_name: str, loop_stack: list[_LoopFrame],
                   depth: int, allow_establish: bool) -> bool:
    for stmt in stmts:
        if isinstance(stmt, (ast.Return, ast.Raise)):
            return True
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Assert):
            _handle_assert(
                stmt, state, ctx, row, issues, test_name,
                loop_stack, allow_establish and not loop_stack)
            continue
        if isinstance(stmt, ast.If):
            if _handle_if(
                    stmt, state, ctx, row, issues, test_name,
                    loop_stack, depth, allow_establish):
                return True
            continue
        if isinstance(stmt, ast.For):
            _handle_for(
                stmt, state, ctx, row, issues, test_name,
                loop_stack, depth)
            continue
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            _handle_assignment(stmt, state, ctx)
            for name in _assigned_names([stmt]):
                state.shadowed.add(name)
                ctx.shadowed.add(name)
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            _record_ref_bindings(stmt, state.ref_map)
            state.shadowed.add(stmt.name)
            ctx.shadowed.add(stmt.name)
            continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".")[0]
                state.shadowed.add(bound)
                ctx.shadowed.add(bound)
            continue
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant):
                continue
            _invalidate_expr_mutations(stmt.value, state, ctx)
            continue
        _handle_unsupported(stmt, state, ctx)
        if isinstance(stmt, (ast.While, ast.AsyncFor, ast.Try, ast.TryStar,
                             ast.With, ast.AsyncWith)):
            continue
    return False


def _secondary_conflicts(test_name: str,
                         fn: ast.FunctionDef | ast.AsyncFunctionDef,
                         tree: ast.Module, constants: dict) -> list[dict]:
    issues: list[dict] = []
    row_envs = ds._parametrize_envs(fn, constants) or [{}]
    for row in row_envs:
        isolated = pi.clone_literal_pair(constants, row)
        if isolated is None:
            continue
        row_constants, row_copy = isolated
        env = {**pe.SAFE_MODULES, **row_constants, **row_copy}
        ctx = _RowContext(tree, env, pi.HelperEvalBudget())
        state = _State(env)
        param_names = _function_param_names(fn)
        state.shadowed.update(param_names)
        ctx.shadowed.update(param_names)
        _process_block(
            state, fn.body, ctx, row, issues, test_name, [], 0, True)
    return issues


def secondary_assertion_problems(tests: list[dict],
                                 contract: object = None) -> dict:
    """Return definite contradictory secondary-assertion issues."""
    blocking: list[dict] = []
    for test in tests or []:
        if not isinstance(test, dict):
            continue
        name = str(test.get("name") or "test")
        code = str(test.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        constants = ds._module_literal_constants(tree)
        funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and node.name.startswith("test_"):
                funcs.append(node)
            elif isinstance(node, ast.ClassDef):
                for method in node.body:
                    if isinstance(method, (ast.FunctionDef,
                                           ast.AsyncFunctionDef)) \
                            and method.name.startswith("test_"):
                        funcs.append(method)
        for fn in funcs:
            for issue in _secondary_conflicts(name, fn, tree, constants):
                if issue not in blocking:
                    blocking.append(issue)
    unique: list[dict] = []
    seen: set[tuple] = set()
    for item in blocking:
        key = (item.get("test"), item.get("rule"), item.get("message"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return {"blocking": unique, "warnings": []}
