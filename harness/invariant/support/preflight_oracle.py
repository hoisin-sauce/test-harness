"""Deterministic pure-call/helper oracle for public test preflight.
Extracts parametrize/loop rows, canonicalizes symbolic target calls without
executing target code, evaluates concrete row/helper expectations with bounded
sandboxed evaluation, and reports row-level contradictory expectations.
Stateful, mutating, unordered, non-concrete, dynamic, or over-budget paths
fail closed and never produce a finding.
"""
from __future__ import annotations
import ast
import types
from collections import namedtuple
from harness.design import contract_eval as ce
from . import deterministic_semantics as ds
from . import pure_eval as pe
from . import pure_imports as pi
from .pure_runtime import UnsupportedOperator, UnsafeOperation
_ROW_LIMIT = 64
_LITERAL_ERRORS = (ValueError, TypeError, SyntaxError, MemoryError, RecursionError, OverflowError, StopIteration)
_SANDBOX_ERRORS = pe.SANDBOX_ERRORS + (UnsupportedOperator, UnsafeOperation)
_UNPARSE_ERRORS = (ValueError, TypeError, MemoryError, RecursionError, OverflowError, StopIteration)
OracleRow = namedtuple('OracleRow', 'index values rendered')
def _concrete(value: object) -> bool:
    try:
        return pi.is_concrete_value(value)
    except _LITERAL_ERRORS:
        return False
def _unparse(node: ast.AST, fallback: str='') -> str:
    try:
        return ast.unparse(node)
    except _UNPARSE_ERRORS:
        return fallback
def _render_row(values: dict) -> str: return pi.render_concrete_value(dict(values))
def _render_value(value: object) -> str:
    try:
        return pi.render_concrete_value(value)
    except _LITERAL_ERRORS:
        return repr(value)
def _eval_row_expr(node: ast.AST | None, constants: dict):
    if node is None: return (None, False)
    try:
        val = ast.literal_eval(node)
    except _LITERAL_ERRORS:
        pass
    else:
        if _concrete(val): return (val, True)
    env = {k: v for k, v in constants.items() if _concrete(v)}
    try:
        evaluator = pe.PureEvaluator(env, max_steps=2000)
        val = evaluator.eval_expr(node, env)
    except _SANDBOX_ERRORS:
        return (None, False)
    if evaluator.saw_unordered_iteration or val is pe.UNKNOWN or (not _concrete(val)): return (None, False)
    return (val, True)
def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name): return node.id
    if isinstance(node, ast.Attribute): return node.attr
    return ''
def _argnames(dec: ast.Call):
    names_node = dec.args[0] if dec.args else None
    values_node = dec.args[1] if len(dec.args) >= 2 else None
    for kw in dec.keywords:
        if kw.arg in ('argnames', 'parameter_names'): names_node = kw.value
        elif kw.arg in ('argvalues', 'values'): values_node = kw.value
    if names_node is None: return (None, values_node)
    if isinstance(names_node, ast.Constant) and isinstance(names_node.value, str): names = [p.strip() for p in names_node.value.split(',') if p.strip()]
    elif isinstance(names_node, (ast.Tuple, ast.List)):
        names = []
        for elt in names_node.elts:
            if not (isinstance(elt, ast.Constant) and isinstance(elt.value, str)): return (None, values_node)
            text = elt.value.strip()
            if text: names.append(text)
    else: return (None, values_node)
    if not names or len(set(names)) != len(names): return (None, values_node)
    return (names, values_node)
def _row_from_values(names: list[str], value: object) -> dict | None:
    if len(names) == 1: return {names[0]: value}
    if isinstance(value, (list, tuple)) and len(value) == len(names): return dict(zip(names, value))
    return None
def _pytest_param_row(node: ast.Call, names: list[str], constants: dict):
    if any((isinstance(arg, ast.Starred) for arg in node.args)): return None
    for kw in node.keywords:
        if kw.arg not in ('id', 'marks'): return None
    values: list = []
    for arg in node.args:
        val, ok = _eval_row_expr(arg, constants)
        if not ok: return None
        values.append(val)
    if len(names) == 1 and len(values) == 1: return {names[0]: values[0]}
    if len(values) == len(names): return dict(zip(names, values))
    return None
def _decorator_rows(dec: ast.Call, constants: dict, max_rows: int):
    names, values_node = _argnames(dec)
    if not names or values_node is None: return ([], 1, False, True)
    if isinstance(values_node, ast.Name) and values_node.id in constants and isinstance(constants[values_node.id], (list, tuple)):
        items = constants[values_node.id]
        source_kind = 'values'
    elif isinstance(values_node, (ast.List, ast.Tuple)):
        items = values_node.elts
        source_kind = 'nodes'
    else:
        val, ok = _eval_row_expr(values_node, constants)
        if not ok or not isinstance(val, (list, tuple)): return ([], 1, False, True)
        items = val
        source_kind = 'values'
    rows: list[tuple[int, dict]] = []
    dynamic = 0
    truncated = False
    for index, item in enumerate(items):
        if len(rows) >= max_rows:
            truncated = True
            break
        if source_kind == 'values':
            row = _row_from_values(names, item)
            if row is None:
                dynamic += 1
                continue
        elif isinstance(item, ast.Call) and _call_name(item.func) == 'param':
            row = _pytest_param_row(item, names, constants)
            if row is None:
                dynamic += 1
                continue
        else:
            val, ok = _eval_row_expr(item, constants)
            if not ok:
                dynamic += 1
                continue
            row = _row_from_values(names, val)
            if row is None:
                dynamic += 1
                continue
        rows.append((index, row))
    return (rows, dynamic, truncated, not rows)
def _parametrize_report(fn: ast.FunctionDef | ast.AsyncFunctionDef, constants: dict, max_rows: int) -> dict:
    decorators = [dec for dec in fn.decorator_list if isinstance(dec, ast.Call) and _call_name(dec.func) == 'parametrize']
    if not decorators: return {'parametrized': False, 'rows': [], 'dynamic_rows': 0, 'truncated': 0, 'failed': False}
    combined: list[tuple[int, dict]] = []
    dynamic_total = truncated_total = 0
    first = True
    for dec in decorators:
        rows, dynamic, truncated, failed = _decorator_rows(dec, constants, max_rows)
        dynamic_total += dynamic
        if truncated: truncated_total += 1
        if failed: return {'parametrized': True, 'rows': [], 'dynamic_rows': 1, 'truncated': 0, 'failed': True}
        if first:
            combined = list(rows)
            first = False
            continue
        product: list[tuple[int, dict]] = []
        for _, base_row in combined:
            for _, row in rows:
                if len(product) >= max_rows:
                    truncated_total += 1
                    break
                product.append((0, {**base_row, **row}))
            if len(product) >= max_rows: break
        combined = product
    if len(combined) > max_rows:
        truncated_total += 1
        combined = combined[:max_rows]
    if len(decorators) > 1: combined = [(idx, row) for idx, (_, row) in enumerate(combined)]
    rows_out = [OracleRow(index=index, values=dict(row), rendered=_render_row(row)) for index, row in combined]
    return {'parametrized': True, 'rows': rows_out, 'dynamic_rows': dynamic_total, 'truncated': truncated_total, 'failed': bool(decorators and (not rows_out))}
def parametrize_rows(fn: ast.FunctionDef | ast.AsyncFunctionDef, constants: dict | None=None, *, max_rows: int=_ROW_LIMIT) -> list[OracleRow]:
    """Extract concrete parametrize rows, preserving source indices."""
    return list(_parametrize_report(fn, dict(constants or {}), int(max_rows))['rows'])
def _loop_iterable(node: ast.AST, constants: dict, local_env: dict, max_rows: int):
    env = {**constants, **local_env}
    if isinstance(node, ast.Name) and node.id in env:
        val = env[node.id]
        ok = _concrete(val)
    else: val, ok = _eval_row_expr(node, env)
    if not ok or not isinstance(val, (list, tuple)): return (None, False)
    return (list(val[:max_rows]), len(val) > max_rows)
def _assigned_names_in(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assign):
            for target in sub.targets:
                names.update(ds._target_names(target))
        elif isinstance(sub, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor, ast.NamedExpr)): names.update(ds._target_names(sub.target))
        elif isinstance(sub, ast.Delete):
            for target in sub.targets:
                names.update(ds._target_names(target))
        elif isinstance(sub, (ast.With, ast.AsyncWith)):
            for item in sub.items:
                if item.optional_vars is not None: names.update(ds._target_names(item.optional_vars))
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): names.add(sub.name)
    return names
def _loop_capture_rows(fn: ast.FunctionDef | ast.AsyncFunctionDef, constants: dict, max_rows: int) -> tuple[dict[int, list[OracleRow]], bool]:
    out: dict[int, list[OracleRow]] = {}
    truncated = False
    def scan(stmts: list[ast.stmt], local_env: dict) -> None:
        nonlocal truncated
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                val, ok = _eval_row_expr(stmt.value, {**constants, **local_env})
                if ok: local_env[stmt.targets[0].id] = val
                else: local_env.pop(stmt.targets[0].id, None)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and (stmt.value is not None):
                val, ok = _eval_row_expr(stmt.value, {**constants, **local_env})
                if ok: local_env[stmt.target.id] = val
                else: local_env.pop(stmt.target.id, None)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                target_names = ds._target_names(stmt.target)
                if not target_names: continue
                controls = (ast.If, ast.While, ast.Try, ast.TryStar, ast.With, ast.AsyncWith, ast.Break, ast.Continue, ast.Return, ast.Raise)
                if any((isinstance(sub, controls) for sub in ast.walk(stmt))): continue
                body_assigned: set[str] = set()
                for sub in stmt.body:
                    body_assigned.update(_assigned_names_in(sub))
                if set(target_names) & body_assigned: continue
                values, cut = _loop_iterable(stmt.iter, constants, local_env, max_rows)
                if cut: truncated = True
                if values is None: continue
                rows: list[OracleRow] = []
                for index, item in enumerate(values):
                    row = _row_from_values(target_names, item)
                    if row is None:
                        rows = []
                        break
                    rows.append(OracleRow(index=index, values=row, rendered=_render_row(row)))
                if rows: out[id(stmt)] = rows
                scan(stmt.body, dict(local_env))
    scan(fn.body, {})
    return (out, truncated)
def loop_rows(fn: ast.FunctionDef | ast.AsyncFunctionDef, constants: dict | None=None, *, max_rows: int=_ROW_LIMIT) -> dict[int, list[OracleRow]]:
    """Extract literal/constant loop rows keyed by loop node id."""
    rows, _ = _loop_capture_rows(fn, dict(constants or {}), int(max_rows))
    return rows
def _bare_import_info(tree: ast.Module, fn: ast.AST):
    from_imports: dict[str, tuple[str, str]] = {}
    module_roots: dict[str, str] = {}
    full_modules: set[str] = set()
    for node in ds._import_nodes(tree, fn):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module in pi.ALLOWED_IMPORT_MODULES: continue
            for alias in node.names:
                if alias.name != '*': from_imports[alias.asname or alias.name] = (node.module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split('.')[0]
                if root in pi.ALLOWED_IMPORT_MODULES: continue
                full_modules.add(alias.name)
                bound = alias.asname or root
                module_roots[bound] = alias.name if alias.asname else root
    return (from_imports, module_roots, full_modules)
_ImportInfo = namedtuple('_ImportInfo', 'contract_by_name contract_module_alias contract_by_modsym from_imports module_roots full_modules')
def _build_import_info(tree: ast.Module, fn: ast.AST, contract: object) -> _ImportInfo:
    mapping: dict = {}
    module_alias: dict = {}
    by_modsym: dict = {}
    if isinstance(contract, dict):
        for entry in contract.get('exports') or []:
            if isinstance(entry, dict):
                mod = str(entry.get('module') or '').strip()
                sym = str(entry.get('symbol') or '').strip()
                if mod and sym: by_modsym[mod, sym] = entry
        mapping, module_alias = ds._import_map(tree, contract, fn)
    from_imports, module_roots, full_modules = _bare_import_info(tree, fn)
    return _ImportInfo(mapping, module_alias, by_modsym, from_imports, module_roots, full_modules)
def _dotted_parts(node: ast.AST) -> list[str] | None:
    if isinstance(node, ast.Name): return [node.id]
    if isinstance(node, ast.Attribute):
        base = _dotted_parts(node.value)
        return None if base is None else base + [node.attr]
    return None
def _callee_from_entry(entry: dict, fallback: str):
    mod = str(entry.get('module') or '').strip()
    sym = str(entry.get('symbol') or fallback or '').strip()
    key = f'{mod}.{sym}' if mod else sym
    return (key, sym or fallback, entry)
def _resolve_callee(func: ast.AST, ctx: '_Ctx', info: _ImportInfo):
    if isinstance(func, ast.Name):
        name = func.id
        if name in ctx.rebound: return None
        if name in ctx.shadowed_helpers:
            if name in ctx.body_from:
                mod, orig = ctx.body_from[name]
                if mod in pi.ALLOWED_IMPORT_MODULES: return None
                entry = info.contract_by_modsym.get((mod, orig))
                if entry is not None: return _callee_from_entry(entry, orig)
                return (f'{mod}.{orig}', orig, None)
            if name in info.from_imports:
                mod, orig = info.from_imports[name]
                if mod in pi.ALLOWED_IMPORT_MODULES: return None
                entry = info.contract_by_modsym.get((mod, orig))
                if entry is not None: return _callee_from_entry(entry, orig)
                return (f'{mod}.{orig}', orig, None)
            return None
        if name in ctx.helper_names: return None
        if name in info.contract_by_name:
            entry = info.contract_by_name[name]
            if entry: return _callee_from_entry(entry, name)
        if name in info.from_imports:
            mod, orig = info.from_imports[name]
            if mod in pi.ALLOWED_IMPORT_MODULES: return None
            entry = info.contract_by_modsym.get((mod, orig))
            if entry is not None: return _callee_from_entry(entry, orig)
            return (f'{mod}.{orig}', orig, None)
        return None
    if isinstance(func, ast.Attribute):
        parts = _dotted_parts(func)
        if not parts or len(parts) < 2: return None
        root = parts[0]
        if root in ctx.rebound or root in ctx.shadowed_helpers or root in ctx.helper_names: return None
        mod_root = ctx.body_roots.get(root)
        if mod_root:
            if mod_root in pi.ALLOWED_IMPORT_MODULES: return None
            if len(parts) == 2: mod, attr = (mod_root, parts[1])
            else: mod, attr = ('.'.join(parts[:-1]), parts[-1])
            entry = info.contract_by_modsym.get((mod, attr))
            if entry is not None: return _callee_from_entry(entry, attr)
            return (f'{mod}.{attr}', '.'.join(parts), None)
        mod = info.contract_module_alias.get(root)
        if mod:
            sym = '.'.join(parts[1:])
            entry = info.contract_by_modsym.get((mod, sym))
            if entry is not None: return _callee_from_entry(entry, parts[-1])
            return (f'{mod}.{sym}', '.'.join(parts), None)
        bound_root = info.module_roots.get(root)
        if bound_root:
            if len(parts) == 2: mod, attr = (bound_root, parts[1])
            else: mod, attr = ('.'.join(parts[:-1]), parts[-1])
            if mod.split('.')[0] in pi.ALLOWED_IMPORT_MODULES: return None
            if bound_root in info.full_modules or mod in info.full_modules or any((full.startswith(bound_root + '.') for full in info.full_modules)):
                entry = info.contract_by_modsym.get((mod, attr))
                if entry is not None: return _callee_from_entry(entry, attr)
                return (f'{mod}.{attr}', '.'.join(parts), None)
    return None
def _expr_has_target(node: ast.AST, ctx: '_Ctx', info: _ImportInfo) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _resolve_callee(sub.func, ctx, info) is not None: return True
    return False
def _helper_call_names(node: ast.AST, ctx: '_Ctx') -> list[str]:
    active = ctx.helper_names - ctx.shadowed_helpers
    if not active: return []
    found: list[str] = []
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call): continue
        func = sub.func
        name = ''
        if isinstance(func, ast.Name) and func.id in active: name = func.id
        elif isinstance(func, ast.Attribute) and any((isinstance(inner, ast.Name) and inner.id in active for inner in ast.walk(func.value))): name = _unparse(func)
        if name and name not in found: found.append(name)
    return found
def _helper_source(call_names: list[str], evaluator: object) -> str:
    parts: list[str] = []
    for name in sorted(call_names):
        fn = getattr(evaluator, 'functions', {}).get(name)
        if fn is None: fn = getattr(evaluator, 'classes', {}).get(name)
        node = getattr(fn, 'node', None)
        parts.append(name if node is None else _unparse(node, name))
    return '\n'.join(parts)
class _Ctx:
    __slots__ = ('env', 'calls', 'sources', 'helper_names', 'shadowed_helpers', 'rebound', 'body_from', 'body_roots', 'row_index', 'row_values', 'rendered_row', 'parametrized', 'evaluator')
    def __init__(self, env: dict, helper_names: set[str], fn_params: set[str], row_index: int, row_values: dict, rendered_row: str, parametrized: bool, evaluator: object) -> None:
        self.env = env
        self.calls: dict[str, dict] = {}
        self.sources: dict[str, dict] = {}
        self.helper_names = set(helper_names)
        self.shadowed_helpers = set(fn_params)
        self.rebound = set(fn_params)
        self.body_from: dict[str, tuple[str, str]] = {}
        self.body_roots: dict[str, str] = {}
        self.row_index = row_index
        self.row_values = dict(row_values)
        self.rendered_row = rendered_row
        self.parametrized = parametrized
        self.evaluator = evaluator
    def copy(self) -> '_Ctx':
        out = object.__new__(_Ctx)
        for name in ('env', 'calls', 'sources', 'helper_names', 'shadowed_helpers', 'rebound', 'body_from', 'body_roots', 'row_values'):
            setattr(out, name, dict(getattr(self, name)) if name in ('env', 'calls', 'sources', 'body_from', 'body_roots', 'row_values') else set(getattr(self, name)))
        for name in ('row_index', 'rendered_row', 'parametrized', 'evaluator'):
            setattr(out, name, getattr(self, name))
        return out
class _Collector:
    __slots__ = ('observations', 'derivatives', 'issues', 'warnings', 'stats', 'seen_internal', 'seen_warnings', 'budget_warned')
    def __init__(self) -> None:
        self.observations: list[dict] = []
        self.derivatives: list[dict] = []
        self.issues: list[dict] = []
        self.warnings: list[dict] = []
        self.stats: dict = {'tests': 0, 'functions': 0, 'rows': 0, 'assertions': 0, 'observations': 0, 'derivative_observations': 0, 'conflicts': 0, 'dedup_conflicts': 0, 'internal_errors': 0, 'skips': {}}
        self.seen_internal: set[tuple] = set()
        self.seen_warnings: set[tuple] = set()
        self.budget_warned: set[tuple] = set()
def _skip(collector: _Collector, reason: str) -> None:
    skips = collector.stats['skips']
    skips[reason] = int(skips.get(reason, 0)) + 1
def _add_warning(collector: _Collector, test: str, rule: str, message: str, **extra) -> None:
    key = (test, rule, message)
    if key in collector.seen_warnings: return
    collector.seen_warnings.add(key)
    issue = {'test': test, 'rule': rule, 'message': message, 'severity': 'warning'}
    issue.update(extra)
    collector.warnings.append(issue)
def _warn_budget(collector: _Collector, test: str) -> None:
    key = (test, 'budget')
    if key in collector.budget_warned: return
    collector.budget_warned.add(key)
    _add_warning(collector, test, 'oracle_budget_exhausted', 'pure helper evaluation budget was exhausted; remaining rows/assertions were skipped without emitting oracle findings')
def _excerpt(code: str, line: int) -> str:
    lines = code.splitlines()
    return lines[line - 1].strip()[:240] if 1 <= line <= len(lines) else ''
class _FnRun:
    __slots__ = ('test_name', 'fn_name', 'code', 'tree', 'fn', 'info', 'budget', 'collector', 'row_constants')
    def __init__(self, test_name: str, fn_name: str, code: str, tree: ast.Module, fn: ast.FunctionDef | ast.AsyncFunctionDef, info: _ImportInfo, budget: pi.HelperEvalBudget, collector: _Collector, row_constants: dict) -> None:
        self.test_name = test_name
        self.fn_name = fn_name
        self.code = code
        self.tree = tree
        self.fn = fn
        self.info = info
        self.budget = budget
        self.collector = collector
        self.row_constants = row_constants
def _make_evaluator(tree: ast.Module, fn: ast.FunctionDef | ast.AsyncFunctionDef, env: dict):
    evaluator, _ = ds._row_evaluator(tree, fn, env)
    return evaluator
def _local_helper_names(evaluator: object, tree: ast.Module, fn: ast.AST) -> set[str]:
    names = {n for n in getattr(evaluator, 'functions', {}) if not n.startswith('test_')}
    names.update((n for n in getattr(evaluator, 'classes', {}) if not n.startswith('Test')))
    names.update((n for n in ds._local_function_nodes(tree, fn) if not n.startswith('test_')))
    names.update((node.name for node in ast.walk(fn) if node is not fn and isinstance(node, ast.ClassDef)))
    return names
def _probe_pure_raise(ctx: _Ctx, run: _FnRun, expr: ast.AST):
    if run.budget.remaining_evals <= 0 or run.budget.expired(): return None
    safe = {k: v for k, v in ctx.env.items() if k not in pe.SAFE_MODULES and (not isinstance(v, types.ModuleType)) and _concrete(v)}
    isolated = pi.clone_literal_pair({}, safe)
    if isolated is None: return None
    _, cloned = isolated
    env = {**pe.SAFE_MODULES, **cloned}
    evaluator = _make_evaluator(run.tree, run.fn, env)
    evaluator.max_steps = min(2000, max(1, run.budget.remaining_steps))
    evaluator.deadline = run.budget.deadline
    try:
        evaluator.eval_expr(expr, env)
    except pe.PureEvalError as raised:
        return raised.exc
    except _SANDBOX_ERRORS:
        return None
    return None
def _record_internal(run: _FnRun, ctx: _Ctx, expr: ast.AST, exc: BaseException) -> None:
    source = _unparse(expr, 'expression')[:200]
    exc_type = type(exc).__name__
    key = (run.test_name, run.fn_name, source, exc_type)
    if key in run.collector.seen_internal: return
    run.collector.seen_internal.add(key)
    line = int(getattr(expr, 'lineno', 0) or 0)
    issue = {'test': run.test_name, 'rule': 'test_internal_expression_error', 'message': f'test-local expression `{source}` raises {exc_type} for parametrized inputs {ctx.rendered_row}: {str(exc)[:200]}', 'row_index': ctx.row_index, 'rendered_row': ctx.rendered_row, 'line': line, 'excerpt': _excerpt(run.code, line), 'expression': source, 'exception': exc_type, 'severity': 'blocking'}
    run.collector.issues.append(issue)
    run.collector.stats['internal_errors'] = int(run.collector.stats['internal_errors']) + 1
def _eval_value(expr: ast.AST, ctx: _Ctx, run: _FnRun):
    if _expr_has_target(expr, ctx, run.info):
        _skip(run.collector, 'nested_target_call')
        return pi.HELPER_SKIP
    helper_calls = _helper_call_names(expr, ctx)
    if run.budget.remaining_evals <= 0 or run.budget.remaining_steps <= 0 or run.budget.expired():
        _skip(run.collector, 'budget_exhausted')
        _warn_budget(run.collector, run.test_name)
        return pi.HELPER_SKIP
    source = _helper_source(helper_calls, ctx.evaluator) if helper_calls else ''
    val = pi.evaluate_helper_expression(ctx.evaluator, expr, dict(ctx.env), run.budget, helper_source=source)
    if val is pi.HELPER_SKIP:
        if helper_calls:
            _skip(run.collector, 'helper_eval_skipped')
            if run.budget.remaining_evals <= 0 or run.budget.expired(): _warn_budget(run.collector, run.test_name)
            else:
                exc = _probe_pure_raise(ctx, run, expr)
                if exc is not None: _record_internal(run, ctx, expr, exc)
        else: _skip(run.collector, 'non_concrete')
        return pi.HELPER_SKIP
    if not _concrete(val):
        _skip(run.collector, 'non_concrete')
        return pi.HELPER_SKIP
    return val
def _is_literal_expr(expr: ast.AST) -> bool:
    try:
        ast.literal_eval(expr)
    except _LITERAL_ERRORS:
        return False
    return True
def _expected_provenance(expr: ast.AST, ctx: _Ctx, run: _FnRun):
    if isinstance(expr, ast.Name) and expr.id in ctx.sources:
        src = ctx.sources[expr.id]
        return (src.get('provenance') or 'known_expression', src.get('helper_expr'))
    if _helper_call_names(expr, ctx): return ('local_helper', _unparse(expr, 'helper'))
    if _is_literal_expr(expr): return ('literal', None)
    row_names = set(ctx.row_values) | set(run.row_constants)
    if any((isinstance(sub, ast.Name) and sub.id in row_names for sub in ast.walk(expr))): return ('row_value', None)
    return ('known_expression', None)
def _is_dict_fromkeys(call: ast.Call) -> bool:
    func = call.func
    return isinstance(func, ast.Attribute) and func.attr == 'fromkeys' and isinstance(func.value, ast.Name) and (func.value.id == 'dict') and (not call.keywords) and (len(call.args) >= 1)
def _dedup_derivative(expr: ast.AST, ctx: _Ctx):
    if not isinstance(expr, ast.Call) or expr.keywords or len(expr.args) != 1 or (not isinstance(expr.func, ast.Name)): return None
    name = expr.func.id
    if name in ('set', 'frozenset'):
        base = expr.args[0]
        if _helper_call_names(base, ctx): return (name, base)
        return None
    if name not in ('list', 'tuple', 'sorted'): return None
    inner = expr.args[0]
    if not isinstance(inner, ast.Call) or inner.keywords or len(inner.args) != 1: return None
    inner_func = inner.func
    if isinstance(inner_func, ast.Name) and inner_func.id in ('set', 'frozenset'):
        base = inner.args[0]
        if not _helper_call_names(base, ctx): return None
        return ('list_set' if name == 'list' else 'tuple_set' if name == 'tuple' else 'sorted_set', base)
    if _is_dict_fromkeys(inner) and name in ('list', 'tuple'):
        base = inner.args[0]
        if _helper_call_names(base, ctx): return ('list_dict_keys' if name == 'list' else 'tuple_dict_keys', base)
    return None
def _dedup_expected(mode: str, base_val: object, expr: ast.AST):
    if not isinstance(base_val, (list, tuple)): return None
    source = _unparse(expr, 'dedup')
    base = {'value': None, 'derivative': None, 'provenance': 'local_helper', 'helper_expr': source, 'expression': source, 'dedup_mode': mode}
    if mode in ('set', 'frozenset'):
        try:
            val = set(base_val) if mode == 'set' else frozenset(base_val)
        except _LITERAL_ERRORS:
            return None
        return {**base, 'value': val} if _concrete(val) else None
    if mode == 'sorted_set':
        try:
            val = sorted(set(base_val))
        except _LITERAL_ERRORS:
            return None
        return {**base, 'value': val} if _concrete(val) else None
    if mode in ('list_dict_keys', 'tuple_dict_keys'):
        try:
            unique = list(dict.fromkeys(base_val))
        except _LITERAL_ERRORS:
            return None
        val = unique if mode == 'list_dict_keys' else tuple(unique)
        return {**base, 'value': val} if _concrete(val) else None
    if mode in ('list_set', 'tuple_set'):
        unique: list = []
        seen: set[str] = set()
        try:
            for item in base_val:
                hash(item)
                rendered = pi.stable_value_repr(item)
                if rendered is None: return None
                if rendered not in seen:
                    seen.add(rendered)
                    unique.append(item)
        except _LITERAL_ERRORS:
            return None
        repr_items = sorted(unique, key=lambda item: pi.stable_value_repr(item) or '')
        derivative = {'type': 'list' if mode == 'list_set' else 'tuple', 'unique_count': len(unique), 'unique_reprs': sorted(seen), 'representative': repr_items if mode == 'list_set' else tuple(repr_items)}
        return {**base, 'derivative': derivative}
    return None
def _eval_expected(expr: ast.AST, ctx: _Ctx, run: _FnRun):
    derivative = _dedup_derivative(expr, ctx)
    if derivative is not None:
        mode, base_expr = derivative
        base_val = _eval_value(base_expr, ctx, run)
        if base_val is pi.HELPER_SKIP: return None
        return _dedup_expected(mode, base_val, expr)
    val = _eval_value(expr, ctx, run)
    if val is pi.HELPER_SKIP: return None
    provenance, helper_expr = _expected_provenance(expr, ctx, run)
    return {'value': val, 'derivative': None, 'provenance': provenance, 'helper_expr': helper_expr, 'expression': _unparse(expr, 'expected'), 'dedup_mode': None}
def _record_observation(call_info: dict, exp: dict, ctx: _Ctx, run: _FnRun, node: ast.AST) -> None:
    line = int(getattr(node, 'lineno', 0) or 0)
    base = {'test': run.test_name, 'function': run.fn_name, 'row_index': ctx.row_index, 'rendered_row': ctx.rendered_row, 'call_key': call_info['key'], 'call': call_info['display'], 'provenance': exp.get('provenance') or 'known_expression', 'helper_expr': exp.get('helper_expr'), 'expression': exp.get('expression') or '', 'dedup_mode': exp.get('dedup_mode'), 'line': line, 'excerpt': _excerpt(run.code, line)}
    if exp.get('derivative') is not None:
        rec = dict(base)
        rec['derivative'] = exp['derivative']
        run.collector.derivatives.append(rec)
        run.collector.stats['derivative_observations'] = int(run.collector.stats['derivative_observations']) + 1
        return
    value = exp.get('value')
    stable = pi.stable_value_repr(value)
    if stable is None:
        _skip(run.collector, 'non_concrete')
        return
    rec = dict(base)
    rec['value'] = value
    rec['stable'] = stable
    run.collector.observations.append(rec)
    run.collector.stats['observations'] = int(run.collector.stats['observations']) + 1
def _canonical_params(entry: dict | None, args: list[object], kwargs: list[tuple[str, object]]) -> tuple:
    signature = str((entry or {}).get('signature') or '').strip()
    if signature:
        try:
            info = ce.signature_info(signature)
        except _LITERAL_ERRORS:
            info = None
        if info:
            params = [p for p in info.get('params') or [] if p.get('kind') in ('positional', 'positional-only', 'keyword-only')]
            pos_names = [str(p.get('name')) for p in params if p.get('kind') in ('positional', 'positional-only')]
            mapping: dict[str, str] = {}
            for idx, value in enumerate(args):
                name = pos_names[idx] if idx < len(pos_names) else f'arg{idx}'
                mapping[name] = pi.stable_value_repr(value) or ''
            for name, value in kwargs:
                mapping[name] = pi.stable_value_repr(value) or ''
            return tuple(sorted(mapping.items()))
    out: list[tuple] = []
    for idx, value in enumerate(args):
        out.append(('arg', idx, pi.stable_value_repr(value) or ''))
    for name, value in sorted(kwargs):
        out.append(('kw', name, pi.stable_value_repr(value) or ''))
    return tuple(out)
def _call_display(symbol: str, args: list[object], kwargs: list[tuple[str, object]]) -> str:
    parts = [_render_value(value) for value in args]
    parts.extend((f'{name}={_render_value(value)}' for name, value in sorted(kwargs)))
    return f"{symbol}({', '.join(parts)})"
def _eval_call_ref(node: ast.Call, ctx: _Ctx, run: _FnRun):
    resolved = _resolve_callee(node.func, ctx, run.info)
    if resolved is None: return None
    callee_key, symbol, entry = resolved
    if any((isinstance(arg, ast.Starred) for arg in node.args)) or any((kw.arg is None for kw in node.keywords)):
        _skip(run.collector, 'starred_or_dynamic_args')
        return None
    args: list[object] = []
    for arg in node.args:
        val = _eval_value(arg, ctx, run)
        if val is pi.HELPER_SKIP: return None
        args.append(val)
    kwargs: list[tuple[str, object]] = []
    for kw in node.keywords:
        if kw.arg is None:
            _skip(run.collector, 'starred_or_dynamic_args')
            return None
        val = _eval_value(kw.value, ctx, run)
        if val is pi.HELPER_SKIP: return None
        kwargs.append((kw.arg, val))
    key = (callee_key, _canonical_params(entry, args, kwargs))
    return {'key': key, 'display': _call_display(symbol, args, kwargs), 'entry': entry, 'callee': symbol}
def _side_call_ref(node: ast.AST, ctx: _Ctx, info: _ImportInfo):
    if isinstance(node, ast.Name) and node.id in ctx.calls: return ('var', node.id)
    if isinstance(node, ast.Call) and _resolve_callee(node.func, ctx, info) is not None: return ('call', node)
    return None
def _process_assert(stmt: ast.Assert, ctx: _Ctx, run: _FnRun) -> None:
    test = stmt.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and (len(test.comparators) == 1) and isinstance(test.ops[0], ast.Eq)): return
    left, right = (test.left, test.comparators[0])
    left_ref = _side_call_ref(left, ctx, run.info)
    right_ref = _side_call_ref(right, ctx, run.info)
    if left_ref is None and right_ref is None: return
    if left_ref is not None and right_ref is not None: return
    if left_ref is not None:
        kind, value = left_ref
        expect_side = right
    else:
        kind, value = right_ref
        expect_side = left
    call_info = dict(ctx.calls[value]) if kind == 'var' else _eval_call_ref(value, ctx, run)
    if call_info is None: return
    if _expr_has_target(expect_side, ctx, run.info):
        _skip(run.collector, 'nested_target_call')
        return
    exp = _eval_expected(expect_side, ctx, run)
    if exp is None: return
    run.collector.stats['assertions'] = int(run.collector.stats['assertions']) + 1
    _record_observation(call_info, exp, ctx, run, stmt)
def _clear_target(ctx: _Ctx, name: str) -> None:
    ctx.calls.pop(name, None)
    ctx.sources.pop(name, None)
    ctx.env.pop(name, None)
    ctx.shadowed_helpers.add(name)
    ctx.rebound.add(name)
def _assign_concrete(ctx: _Ctx, targets: list[ast.AST], value: object) -> bool:
    if len(targets) == 1 and isinstance(targets[0], ast.Name):
        _clear_target(ctx, targets[0].id)
        ctx.env[targets[0].id] = value
        return True
    if len(targets) == 1 and isinstance(targets[0], (ast.Tuple, ast.List)):
        elts = targets[0].elts
        if any((not isinstance(elt, ast.Name) for elt in elts)): return False
        names = [elt.id for elt in elts]
        if not isinstance(value, (list, tuple)) or len(value) != len(names): return False
        for name, item in zip(names, value):
            _clear_target(ctx, name)
            ctx.env[name] = item
        return True
    for target in targets:
        for name in ds._target_names(target):
            _clear_target(ctx, name)
    return False
def _invalidate_target(ctx: _Ctx, target: ast.AST) -> None:
    for name in ds._target_names(target):
        _clear_target(ctx, name)
    base = target
    while isinstance(base, (ast.Attribute, ast.Subscript, ast.Starred)):
        base = base.value
    if isinstance(base, ast.Name) and (not isinstance(target, ast.Name)):
        ctx.calls.pop(base.id, None)
        ctx.sources.pop(base.id, None)
        ctx.env.pop(base.id, None)
def _process_assign(stmt: ast.Assign | ast.AnnAssign, ctx: _Ctx, run: _FnRun) -> None:
    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
    value = stmt.value
    if value is None:
        for target in targets:
            _invalidate_target(ctx, target)
        return
    if isinstance(value, ast.Call) and _resolve_callee(value.func, ctx, run.info) is not None:
        call_info = _eval_call_ref(value, ctx, run)
        if call_info is not None and len(targets) == 1 and isinstance(targets[0], ast.Name):
            name = targets[0].id
            _clear_target(ctx, name)
            ctx.calls[name] = call_info
            return
        for target in targets:
            _invalidate_target(ctx, target)
        return
    if _expr_has_target(value, ctx, run.info):
        for target in targets:
            _invalidate_target(ctx, target)
        _skip(run.collector, 'nested_target_call')
        return
    exp = _eval_expected(value, ctx, run)
    if exp is None or exp.get('derivative') is not None:
        for target in targets:
            _invalidate_target(ctx, target)
        return
    if not _assign_concrete(ctx, targets, exp['value']):
        for target in targets:
            _invalidate_target(ctx, target)
        return
    if len(targets) == 1 and isinstance(targets[0], ast.Name): ctx.sources[targets[0].id] = {'provenance': exp.get('provenance'), 'helper_expr': exp.get('helper_expr')}
def _invalidate_call_arguments(node: ast.AST, ctx: _Ctx) -> None:
    names: set[str] = set()
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call): continue
        func = sub.func
        if isinstance(func, ast.Attribute):
            base = func.value
            while isinstance(base, (ast.Attribute, ast.Subscript)):
                base = base.value
            if isinstance(base, ast.Name): names.add(base.id)
        for arg in list(sub.args) + [kw.value for kw in sub.keywords]:
            names.update((inner.id for inner in ast.walk(arg) if isinstance(inner, ast.Name)))
    for name in names:
        ctx.calls.pop(name, None)
        if name in ctx.env and isinstance(ctx.env[name], (list, dict, set, bytearray)):
            ctx.env.pop(name, None)
            ctx.sources.pop(name, None)
def _process_import(stmt: ast.Import | ast.ImportFrom, ctx: _Ctx) -> None:
    if isinstance(stmt, ast.ImportFrom) and stmt.module:
        if stmt.module in pi.ALLOWED_IMPORT_MODULES:
            for alias in stmt.names:
                local = alias.asname or alias.name
                ctx.shadowed_helpers.add(local)
                ctx.rebound.add(local)
            return
        for alias in stmt.names:
            if alias.name != '*':
                local = alias.asname or alias.name
                ctx.body_from[local] = (stmt.module, alias.name)
                ctx.shadowed_helpers.add(local)
                ctx.rebound.discard(local)
    elif isinstance(stmt, ast.Import):
        for alias in stmt.names:
            root = alias.name.split('.')[0]
            bound = alias.asname or root
            ctx.shadowed_helpers.add(bound)
            if root in pi.ALLOWED_IMPORT_MODULES: ctx.rebound.add(bound)
            else:
                ctx.body_roots[bound] = alias.name if alias.asname else root
                ctx.rebound.discard(bound)
def _invalidate_unknown(stmt: ast.If, ctx: _Ctx) -> None:
    for part in (stmt.body, stmt.orelse):
        for sub in part:
            for name in _assigned_names_in(sub):
                _clear_target(ctx, name)
            for node in ast.walk(sub):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for alias in node.names:
                        if alias.name != '*': _clear_target(ctx, alias.asname or alias.name.split('.')[0])
def _process_if(stmt: ast.If, ctx: _Ctx, run: _FnRun, loop_map: dict) -> bool:
    cond = _eval_value(stmt.test, ctx, run)
    if cond is pi.HELPER_SKIP:
        _invalidate_unknown(stmt, ctx)
        return False
    try:
        taken = bool(cond)
    except _LITERAL_ERRORS:
        _invalidate_unknown(stmt, ctx)
        return False
    return _process_block(stmt.body if taken else stmt.orelse, ctx, run, loop_map)
def _loop_body_is_safe(stmt: ast.For | ast.AsyncFor, ctx: _Ctx) -> bool:
    target_names = set(ds._target_names(stmt.target))
    for sub in ast.walk(stmt):
        if isinstance(sub, (ast.Break, ast.Continue, ast.Return, ast.Raise, ast.Try, ast.TryStar, ast.With, ast.AsyncWith, ast.While, ast.If, ast.AugAssign, ast.Delete)): return False
        if isinstance(sub, ast.Assign):
            for target in sub.targets:
                if not isinstance(target, ast.Name): return False
                if target.id not in target_names and target.id in ctx.env: return False
        elif isinstance(sub, (ast.AnnAssign, ast.NamedExpr)):
            if not isinstance(sub.target, ast.Name): return False
            if sub.target.id not in target_names and sub.target.id in ctx.env: return False
        elif isinstance(sub, ast.Expr) and isinstance(sub.value, ast.Call):
            func = sub.value.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                name = func.value.id
                if name in ctx.calls or (name in ctx.env and isinstance(ctx.env[name], (list, dict, set, bytearray))): return False
    return True
def _loop_child_ctx(base: _Ctx, loop_row: OracleRow, target_names: list[str]) -> _Ctx:
    child = base.copy()
    child.row_values = {**base.row_values, **loop_row.values}
    child.rendered_row = _render_row(child.row_values)
    if not base.parametrized: child.row_index = loop_row.index
    for name in target_names:
        _clear_target(child, name)
    for name, value in loop_row.values.items():
        child.env[name] = value
        child.rebound.add(name)
        child.shadowed_helpers.add(name)
    return child
def _process_for(stmt: ast.For | ast.AsyncFor, ctx: _Ctx, run: _FnRun, loop_map: dict) -> None:
    rows = loop_map.get(id(stmt))
    if not rows or not _loop_body_is_safe(stmt, ctx):
        for sub in stmt.body:
            for name in _assigned_names_in(sub):
                _clear_target(ctx, name)
        _skip(run.collector, 'unsafe_or_dynamic_loop')
        return
    target_names = ds._target_names(stmt.target)
    for loop_row in rows:
        child = _loop_child_ctx(ctx, loop_row, target_names)
        run.collector.stats['rows'] = int(run.collector.stats['rows']) + 1
        _process_block(stmt.body, child, run, loop_map)
    for name in list(target_names):
        _clear_target(ctx, name)
    for sub in stmt.body:
        for name in _assigned_names_in(sub):
            _clear_target(ctx, name)
def _process_block(stmts: list[ast.stmt], ctx: _Ctx, run: _FnRun, loop_map: dict) -> bool:
    for stmt in stmts:
        if isinstance(stmt, ast.Assert): _process_assert(stmt, ctx, run)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)): _process_assign(stmt, ctx, run)
        elif isinstance(stmt, ast.AugAssign): _invalidate_target(ctx, stmt.target)
        elif isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Call): _invalidate_call_arguments(stmt.value, ctx)
        elif isinstance(stmt, ast.If):
            if _process_if(stmt, ctx, run, loop_map): return True
        elif isinstance(stmt, (ast.For, ast.AsyncFor)): _process_for(stmt, ctx, run, loop_map)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)): _process_import(stmt, ctx)
        elif isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                _invalidate_target(ctx, target)
        elif isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)): return True
        elif isinstance(stmt, (ast.With, ast.AsyncWith, ast.Try, ast.TryStar, ast.While)):
            for name in _assigned_names_in(stmt):
                _clear_target(ctx, name)
            _skip(run.collector, 'unsupported_control_flow')
    return False
def _fn_param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
    if fn.args.vararg is not None: args.append(fn.args.vararg)
    if fn.args.kwarg is not None: args.append(fn.args.kwarg)
    return {arg.arg for arg in args if arg.arg}
def _test_functions(tree: ast.Module):
    out: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test_'): out.append(node)
        elif isinstance(node, ast.ClassDef): out.extend((m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith('test_')))
    return out
def _budget_for_features(features: object) -> pi.HelperEvalBudget:
    feats = features if isinstance(features, dict) else {}
    kwargs: dict = {}
    for key, arg in (('max_helper_evals', 'max_evals'), ('max_helper_steps', 'max_total_steps'), ('max_eval_steps', 'max_eval_steps'), ('helper_timeout_seconds', 'timeout_seconds')):
        value = feats.get(key)
        if isinstance(value, int) and (not isinstance(value, bool)): kwargs[arg] = max(0, value)
        elif key == 'helper_timeout_seconds' and isinstance(value, (int, float)) and (not isinstance(value, bool)): kwargs[arg] = max(0.0, float(value))
    return pi.HelperEvalBudget(**kwargs)
def _process_test(test: dict, collector: _Collector, features: object, contract: object) -> None:
    test_name = str(test.get('name') or 'test')
    code = str(test.get('code') or '')
    collector.stats['tests'] = int(collector.stats['tests']) + 1
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return
    constants = ds._module_literal_constants(tree)
    max_rows = _ROW_LIMIT
    if isinstance(features, dict) and isinstance(features.get('max_rows'), int): max_rows = max(1, int(features['max_rows']))
    budget = _budget_for_features(features)
    functions = _test_functions(tree)
    if not functions: return
    for fn in functions:
        collector.stats['functions'] = int(collector.stats['functions']) + 1
        report = _parametrize_report(fn, constants, max_rows)
        if report['failed']:
            _skip(collector, 'dynamic_parametrize_rows')
            _add_warning(collector, test_name, 'oracle_skipped_dynamic_rows', 'parametrize rows are dynamic/unparseable and were skipped without guessing values', function=fn.name)
            continue
        if report['dynamic_rows']:
            _skip(collector, 'dynamic_parametrize_rows')
            _add_warning(collector, test_name, 'oracle_skipped_dynamic_rows', f"skipped {report['dynamic_rows']} dynamic/unparseable parametrize row(s) while preserving concrete row indices", function=fn.name)
        if report['truncated']: _skip(collector, 'truncated_rows')
        if report['parametrized']:
            rows = list(report['rows'])
            if not rows: continue
        else: rows = [OracleRow(index=0, values={}, rendered='{}')]
        loop_map, cut = _loop_capture_rows(fn, constants, max_rows)
        if cut: _skip(collector, 'truncated_rows')
        info = _build_import_info(tree, fn, contract)
        fn_params = _fn_param_names(fn)
        for row in rows:
            isolated = pi.clone_literal_pair(constants, row.values)
            if isolated is None:
                _skip(collector, 'clone_failed')
                continue
            row_constants, row_copy = isolated
            env = {**pe.SAFE_MODULES, **row_constants, **row_copy}
            evaluator = _make_evaluator(tree, fn, env)
            ctx = _Ctx(env=env, helper_names=_local_helper_names(evaluator, tree, fn), fn_params=fn_params, row_index=row.index, row_values=row.values, rendered_row=row.rendered, parametrized=bool(report['parametrized']), evaluator=evaluator)
            run = _FnRun(test_name=test_name, fn_name=fn.name, code=code, tree=tree, fn=fn, info=info, budget=budget, collector=collector, row_constants=row_constants)
            collector.stats['rows'] = int(collector.stats['rows']) + 1
            _process_block(fn.body, ctx, run, loop_map)
            if budget.remaining_evals <= 0 or budget.expired():
                _skip(collector, 'budget_exhausted')
                _warn_budget(collector, test_name)
def _derivative_conflicts(deriv: dict, value: object) -> bool:
    dtype = str(deriv.get('type') or '')
    unique_count = int(deriv.get('unique_count') or 0)
    unique_reprs = list(deriv.get('unique_reprs') or [])
    if isinstance(value, (list, tuple)):
        if type(value).__name__ != dtype or len(value) != unique_count: return True
        rendered: set[str] = set()
        for item in value:
            text = pi.stable_value_repr(item)
            if text is None: return False
            rendered.add(text)
        if len(rendered) != len(value): return True
        return sorted(rendered) != unique_reprs
    return True
def _detect_conflicts(collector: _Collector) -> None:
    groups: dict[tuple, list[dict]] = {}
    for obs in collector.observations:
        key = (obs['test'], obs['function'], obs['row_index'], obs['rendered_row'], obs['call_key'])
        groups.setdefault(key, []).append(obs)
    for deriv in collector.derivatives:
        key = (deriv['test'], deriv['function'], deriv['row_index'], deriv['rendered_row'], deriv['call_key'])
        group = groups.get(key, [])
        if not any((_derivative_conflicts(deriv['derivative'], obs['value']) for obs in group)): continue
        representative = deriv['derivative'].get('representative')
        stable = pi.stable_value_repr(representative)
        if stable is None: continue
        pseudo = dict(deriv)
        pseudo.pop('derivative', None)
        pseudo.update(value=representative, stable=stable, provenance='local_helper_dedup')
        groups.setdefault(key, []).append(pseudo)
        collector.stats['dedup_conflicts'] = int(collector.stats['dedup_conflicts']) + 1
    for key, group in groups.items():
        by_stable: dict[str, dict] = {}
        for obs in group:
            by_stable.setdefault(obs['stable'], obs)
        if len(by_stable) < 2: continue
        _, _, row_index, rendered_row, _ = key
        rendered_values = sorted({_render_value(o['value']) for o in group})
        call = sorted({o['call'] for o in group})[0]
        helper_exprs = sorted({str(o.get('helper_expr')) for o in group if o.get('helper_expr') and o.get('provenance') in ('local_helper', 'local_helper_dedup')})
        has_dedup = any((o.get('dedup_mode') or o.get('provenance') == 'local_helper_dedup' for o in group))
        message = f'test appears internally inconsistent: call `{call}` is asserted equal to conflicting concrete values {rendered_values} for parametrized inputs {rendered_row} (row {row_index})'
        if has_dedup: message += '; a deduplicated/set derivative disagrees in multiplicity or order with another expectation for the same call'
        if helper_exprs:
            joined = '; '.join((f'`{src}`' for src in helper_exprs))
            message += f'; local helper expression {joined} disagrees with another expected value, so reconcile the expectations against the public contract/invariant instead of trusting the helper blindly'
        else: message += '; reconcile the conflicting expectations against the public contract/invariant'
        assertions = []
        for obs in group:
            entry = {'line': int(obs.get('line') or 0), 'excerpt': str(obs.get('excerpt') or ''), 'value': _render_value(obs['value']), 'provenance': str(obs.get('provenance') or ''), 'expression': str(obs.get('expression') or '')}
            if obs.get('helper_expr'): entry['helper_expression'] = str(obs['helper_expr'])
            if obs.get('dedup_mode'): entry['dedup_mode'] = str(obs['dedup_mode'])
            assertions.append(entry)
        assertions.sort(key=lambda item: (item['line'], item['value'], item['provenance'], item['expression'], item.get('helper_expression') or ''))
        lines = sorted({item['line'] for item in assertions if item['line']})
        line = lines[0] if lines else 0
        collector.issues.append({'test': key[0], 'function': key[1], 'rule': 'contradictory_result_assertions', 'message': message, 'row_index': row_index, 'rendered_row': rendered_row, 'call': call, 'conflicting_values': rendered_values, 'conflict_kind': 'multiplicity_dedup' if has_dedup else 'expected_value', 'assertions': assertions, 'line': line, 'excerpt': next((item['excerpt'] for item in assertions if item['line'] == line), ''), 'severity': 'blocking'})
        collector.stats['conflicts'] = int(collector.stats['conflicts']) + 1
def _issue_key(item: dict) -> tuple: return (str(item.get('test') or ''), str(item.get('function') or ''), int(item.get('row_index') or 0), str(item.get('rule') or ''), str(item.get('call') or ''), int(item.get('line') or 0), str(item.get('message') or ''), repr(item.get('conflicting_values') or []), repr(item.get('excerpt') or ''))
def _warning_key(item: dict) -> tuple: return (str(item.get('test') or ''), str(item.get('function') or ''), str(item.get('rule') or ''), str(item.get('message') or ''))
def preflight_oracle_problems(tests: list[dict], contract: object=None, invariants: object=None, features: dict[str, bool] | None=None) -> dict:
    """Run deterministic bounded row/call/helper contradiction checks."""
    collector = _Collector()
    for test in tests or []:
        if isinstance(test, dict): _process_test(test, collector, features, contract)
    _detect_conflicts(collector)
    blocking = sorted(collector.issues, key=_issue_key)
    warnings = sorted(collector.warnings, key=_warning_key)
    stats = dict(collector.stats)
    stats['skips'] = dict(sorted(collector.stats['skips'].items()))
    stats['blocking'] = len(blocking)
    stats['warnings'] = len(warnings)
    return {'ok': not blocking, 'blocking': blocking, 'warnings': warnings, 'stats': stats}
