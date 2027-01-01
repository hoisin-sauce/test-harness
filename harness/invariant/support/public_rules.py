"""Safe evaluation of optional public contract rules/examples against tests.

The public contract may optionally declare a tiny arithmetic ``formula`` and/or
literal ``examples`` for an export.  This module evaluates those public rules
for statically literal test cases without executing any implementation.
"""
from __future__ import annotations

import ast

from harness.design import contract_eval as ce
from . import deterministic_semantics as ds
from . import pure_eval as pe

_ALLOWED_FUNCS = {
    "max": max, "min": min, "abs": abs, "int": int, "bool": bool,
    "str": str, "len": len, "round": round,
}
_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}
_UNARY_OPS = {
    ast.USub: lambda a: -a,
    ast.UAdd: lambda a: +a,
    ast.Not: lambda a: not a,
}
_COMPARE_OPS = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
}


class _UnsafeExpression(ValueError):
    pass


def _eval_node(node: ast.AST, env: dict):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str, bool, type(None))):
            return node.value
        raise _UnsafeExpression("unsupported constant")
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in ("True", "False", "None"):
            return {"True": True, "False": False, "None": None}[node.id]
        raise _UnsafeExpression(f"unknown name {node.id}")
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](
            _eval_node(node.left, env), _eval_node(node.right, env))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand, env))
    if isinstance(node, ast.BoolOp):
        vals = [_eval_node(v, env) for v in node.values]
        return all(vals) if isinstance(node.op, ast.And) else any(vals)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        op = _COMPARE_OPS.get(type(node.ops[0]))
        if op is not None:
            return op(_eval_node(node.left, env),
                      _eval_node(node.comparators[0], env))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _ALLOWED_FUNCS and not node.keywords:
        fn = _ALLOWED_FUNCS[node.func.id]
        return fn(*[_eval_node(a, env) for a in node.args])
    if isinstance(node, (ast.Tuple, ast.List)):
        vals = [_eval_node(e, env) for e in node.elts]
        return tuple(vals) if isinstance(node, ast.Tuple) else vals
    if isinstance(node, ast.Dict):
        return {_eval_node(k, env): _eval_node(v, env)
                for k, v in zip(node.keys, node.values) if k is not None}
    if isinstance(node, ast.IfExp):
        return (_eval_node(node.body, env) if _eval_node(node.test, env)
                else _eval_node(node.orelse, env))
    if isinstance(node, ast.Subscript):
        base = _eval_node(node.value, env)
        idx = _eval_node(node.slice, env)
        return base[idx]
    raise _UnsafeExpression(f"disallowed syntax {type(node).__name__}")


def evaluate_formula(formula: object, env: dict) -> tuple[object, str]:
    text = str(formula or "").strip()
    if not text:
        return None, "empty formula"
    try:
        tree = ast.parse(text, mode="eval")
        return _eval_node(tree, env), ""
    except (SyntaxError, ValueError, TypeError, KeyError, IndexError,
            ZeroDivisionError, OverflowError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def formula_problems(formula: object, allowed_names: object = None) -> list[str]:
    """Return structural problems for a pure public contract formula."""
    text = str(formula or "").strip()
    if not text:
        return ["formula is empty"]
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        return [f"formula syntax error: {exc.msg}"]
    allowed = {str(x) for x in (allowed_names or [])}
    problems: list[str] = []

    def walk(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            walk(node.body)
            return
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, str, bool, type(None))):
                problems.append("formula constant type is not supported")
            return
        if isinstance(node, ast.Name):
            if node.id in allowed or node.id in ("True", "False", "None"):
                return
            problems.append(f"formula uses unknown name {node.id!r}")
            return
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _BIN_OPS:
                problems.append("formula uses an unsupported operator")
            walk(node.left)
            walk(node.right)
            return
        if isinstance(node, ast.UnaryOp):
            if type(node.op) not in _UNARY_OPS:
                problems.append("formula uses an unsupported unary operator")
            walk(node.operand)
            return
        if isinstance(node, ast.BoolOp):
            for value in node.values:
                walk(value)
            return
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or type(node.ops[0]) not in _COMPARE_OPS:
                problems.append("formula uses an unsupported comparison")
            walk(node.left)
            walk(node.comparators[0])
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) \
                    or node.func.id not in _ALLOWED_FUNCS or node.keywords:
                problems.append("formula calls an unsupported function")
                return
            for arg in node.args:
                walk(arg)
            return
        if isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                walk(elt)
            return
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if key is None:
                    problems.append("formula uses dictionary unpacking")
                else:
                    walk(key)
                walk(value)
            return
        if isinstance(node, ast.IfExp):
            walk(node.test)
            walk(node.body)
            walk(node.orelse)
            return
        if isinstance(node, ast.Subscript):
            walk(node.value)
            walk(node.slice)
            return
        problems.append(f"formula uses disallowed syntax {type(node).__name__}")

    walk(tree)
    return problems


def bind_call_params(entry: dict, args: list, kwargs: dict) -> dict:
    """Public wrapper for binding signature parameters to call arguments."""
    return _bind_call_params(entry, args, kwargs) or {}


def _literal(node: ast.AST | None):
    if node is None:
        return None, False
    try:
        return ast.literal_eval(node), True
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None, False


def _symbol_rules(contract: object) -> dict[str, list[tuple[str, dict]]]:
    out: dict[str, list[tuple[str, dict]]] = {}
    if not isinstance(contract, dict):
        return out
    for entry in contract.get("exports") or []:
        if not isinstance(entry, dict):
            continue
        rules = entry.get("rules")
        examples = entry.get("examples")
        if not rules and not examples:
            continue
        symbol = str(entry.get("symbol") or "").strip()
        if symbol:
            out.setdefault(symbol, []).append((symbol, entry))
    return out


def _entry_rules(entry: dict) -> tuple[str, list]:
    rules = entry.get("rules") if isinstance(entry.get("rules"), dict) else {}
    formula = rules.get("formula") or entry.get("formula") or ""
    examples = entry.get("examples")
    if examples is None:
        examples = rules.get("examples")
    return str(formula or ""), list(examples) if isinstance(examples, (list, tuple)) else []


def _bind_call_params(entry: dict, args: list, kwargs: dict) -> dict | None:
    sig = str(entry.get("signature") or "").strip()
    try:
        info = ce.signature_info(sig) if sig else None
    except (ValueError, TypeError):
        info = None
    if not info:
        return None
    params = list(info.get("params") or [])
    positional = [p for p in params
                  if p.get("kind") in ("positional", "positional-only")]
    keyword_only = [p for p in params
                    if p.get("kind") == "keyword-only"]
    posonly = {p.get("name") for p in params
               if p.get("kind") == "positional-only"}
    vararg = next((p for p in params if p.get("kind") == "varargs"), None)
    kwarg = next((p for p in params if p.get("kind") == "kwargs"), None)
    env: dict = {}
    extra_args: list = []
    for idx, val in enumerate(args):
        if idx < len(positional):
            env[positional[idx]["name"]] = val
        elif vararg is not None:
            extra_args.append(val)
        else:
            return None
    if vararg is not None:
        env[vararg["name"]] = tuple(extra_args)
    extra_kwargs: dict = {}
    known_names = {p.get("name") for p in positional + keyword_only}
    for key, val in kwargs.items():
        if key in posonly:
            return None
        if key in known_names:
            env[key] = val
        elif kwarg is not None:
            extra_kwargs[key] = val
        else:
            return None
    if kwarg is not None:
        env[kwarg["name"]] = extra_kwargs
    for param in params:
        name = param.get("name")
        kind = param.get("kind")
        if kind in ("varargs", "kwargs") and name not in env:
            env[name] = () if kind == "varargs" else {}
            continue
        if name and name not in env and param.get("default") is not None:
            try:
                env[name] = ast.literal_eval(str(param.get("default")))
            except (ValueError, SyntaxError, TypeError):
                # Leave unsupported default unbound; formulas that need it
                # will fail evaluation and be skipped, while formulas that do
                # not depend on it still work.
                continue
    return env


def _strict_equal(a: object, b: object) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(
            _strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        for key, value in a.items():
            matches = [k for k in b if type(k) is type(key) and k == key]
            if len(matches) != 1:
                return False
            if not _strict_equal(value, b[matches[0]]):
                return False
        return True
    return a == b


def _strict_env_equal(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    return all(_strict_equal(a[key], b[key]) for key in a)


def _check_expected(entry: dict, args: list, kwargs: dict,
                    expected: object, test: str) -> dict | None:
    formula, examples = _entry_rules(entry)
    symbol = str(entry.get("symbol") or "")
    if formula:
        env = _bind_call_params(entry, args, kwargs)
        if env is None:
            return None
        actual, err = evaluate_formula(formula, env)
        # If the public formula cannot be evaluated safely, skip rather than
        # falling back to potentially stale examples.
        if err:
            return None
        mismatch = expected != actual
        if not mismatch and isinstance(expected, bool) != isinstance(actual, bool):
            mismatch = True
        if mismatch:
            return {
                "test": test, "rule": "contract_formula_mismatch",
                "message": f"call to {symbol!r} with {env} asserts "
                           f"{expected!r} but public contract formula "
                           f"{formula!r} evaluates to {actual!r}"}
        return None
    if examples:
        env = _bind_call_params(entry, args, kwargs)
        if env is None:
            return None
        for ex in examples:
            if not isinstance(ex, dict) or "expected" not in ex:
                continue
            ex_env = _bind_call_params(
                entry, list(ex.get("args") or []),
                dict(ex.get("kwargs") or {}))
            if ex_env is None or not _strict_env_equal(ex_env, env):
                continue
            ex_expected = ex["expected"]
            # Different literal types are not comparable examples; only flag
            # a mismatch when both examples agree on the value type.
            if type(ex_expected) is not type(expected):
                continue
            if not _strict_equal(expected, ex_expected):
                return {
                    "test": test, "rule": "contract_example_mismatch",
                    "message": f"call to {symbol!r} asserts {expected!r} "
                               f"but public contract example expects "
                               f"{ex_expected!r}"}
    return None


def _imports_for_nodes(nodes: list[ast.AST],
                       contract: object) -> dict[str, dict]:
    entries: list[dict] = []
    if isinstance(contract, dict):
        entries = [e for e in (contract.get("exports") or [])
                   if isinstance(e, dict)]
    by_mod_sym: dict[tuple[str, str], dict] = {}
    modules: set[str] = set()
    for entry in entries:
        mod = str(entry.get("module") or "").strip()
        sym = str(entry.get("symbol") or "").strip()
        if mod:
            modules.add(mod)
        if mod and sym and "." not in sym:
            by_mod_sym[(mod, sym)] = entry
    mapping: dict[str, dict] = {}
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                hit = by_mod_sym.get((node.module, alias.name))
                if hit is None:
                    candidates = {
                        (str(e.get("module") or ""), str(e.get("symbol") or "")): e
                        for e in entries
                        if str(e.get("symbol") or "") == alias.name
                        and str(e.get("module") or "").startswith(
                            node.module + ".")
                    }
                    if len(candidates) == 1:
                        hit = next(iter(candidates.values()))
                if hit is not None:
                    mapping[local] = hit
                else:
                    mapping.pop(local, None)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    local = alias.asname
                else:
                    local = alias.name.split(".", 1)[0]
                if alias.name in modules:
                    mapping.pop(local, None)
    return mapping


def _import_nodes(stmts: list[ast.stmt]) -> list[ast.AST]:
    return [stmt for stmt in stmts
            if isinstance(stmt, (ast.Import, ast.ImportFrom))]


def _function_local_import_nodes(fn: ast.AST) -> list[ast.AST]:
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


def _imports_map(tree: ast.Module, contract: object) -> dict[str, dict]:
    return _imports_for_nodes(_import_nodes(tree.body), contract)


def _imports_map_for_function(tree: ast.Module, fn: ast.AST,
                              contract: object) -> dict[str, dict]:
    mapping = _imports_map(tree, contract)
    local_imports = _function_local_import_nodes(fn)
    if local_imports:
        # Apply local imports in source order over the module-level mapping.
        for node in local_imports:
            delta = _imports_for_nodes([node], contract)
            if isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    local = alias.asname or alias.name
                    if local in delta:
                        mapping[local] = delta[local]
                    else:
                        mapping.pop(local, None)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.split(".", 1)[0]
                    if local in delta:
                        mapping[local] = delta[local]
                    else:
                        mapping.pop(local, None)
    return mapping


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


def _bound_target_names(root: ast.AST) -> set[str]:
    """Names bound by assignments/defs/loops/with/except in a function."""
    out: set[str] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node is not root:
                out.add(node.name)
                continue
        if isinstance(node, ast.ClassDef):
            if node is not root:
                out.add(node.name)
                continue
        if isinstance(node, ast.arg):
            out.add(node.arg)
        elif isinstance(node, ast.Assign):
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


def _rebound_param_names(fn: ast.AST, param_names: set[str]) -> set[str]:
    rebound: set[str] = set()
    stack = list(getattr(fn, "body", []) or [])
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            continue
        if isinstance(node, ast.Assign):
            for target in node.targets:
                rebound.update(_target_names(target))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            rebound.update(_target_names(node.target))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            rebound.update(_target_names(node.target))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    rebound.update(_target_names(item.optional_vars))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            rebound.add(str(node.name))
        elif isinstance(node, ast.NamedExpr):
            rebound.update(_target_names(node.target))
        stack.extend(ast.iter_child_nodes(node))
    return rebound & param_names


def _call_leaf_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _stmt_terminates(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        if _call_leaf_name(stmt.value.func) in {
                "skip", "fail", "xfail", "exit", "quit", "skipTest"}:
            return True
    if isinstance(stmt, ast.If) and stmt.body and stmt.orelse:
        return _stmts_terminate(stmt.body) and _stmts_terminate(stmt.orelse)
    return False


def _stmts_terminate(stmts: list[ast.stmt]) -> bool:
    return any(_stmt_terminates(stmt) for stmt in stmts)


def _context_is_raises(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Call):
        name = _call_leaf_name(expr.func)
        return name in ("raises", "warns")
    return False


def _resolve_value(node: ast.AST, env: dict, evaluator=None):
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id], True
    val, ok = _literal(node)
    if ok:
        return val, True
    if evaluator is not None:
        try:
            val = evaluator.eval_expr(node, env)
        except (pe.PureEvalError, pe.PureEvalLimit, pe._UnknownPath):
            return None, False
        if val is not pe.UNKNOWN:
            return val, True
    return None, False


def _call_values(call: ast.Call, env: dict, evaluator=None
                 ) -> tuple[list, dict] | None:
    args: list = []
    kwargs: dict = {}
    for arg in call.args:
        if isinstance(arg, ast.Starred):
            return None
        val, ok = _resolve_value(arg, env, evaluator)
        if not ok:
            return None
        args.append(val)
    for kw in call.keywords:
        if kw.arg is None:
            return None
        val, ok = _resolve_value(kw.value, env, evaluator)
        if not ok:
            return None
        kwargs[kw.arg] = val
    return args, kwargs


def _parametrize_cases(fn) -> list[dict]:
    out: list[dict] = []
    for dec in fn.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        f = dec.func
        fname = f.attr if isinstance(f, ast.Attribute) else (
            f.id if isinstance(f, ast.Name) else "")
        if fname != "parametrize":
            continue
        first = dec.args[0] if dec.args else None
        values = dec.args[1] if len(dec.args) >= 2 else None
        for kw in dec.keywords:
            if kw.arg in ("argnames", "parameter_names"):
                first = kw.value
            elif kw.arg in ("argvalues", "values"):
                values = kw.value
        names: list[str] = []
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            names = [x.strip() for x in first.value.split(",") if x.strip()]
        elif isinstance(first, (ast.Tuple, ast.List)):
            names = [e.value.strip() for e in first.elts
                     if isinstance(e, ast.Constant)
                     and isinstance(e.value, str) and e.value.strip()]
        if not names or not isinstance(values, (ast.List, ast.Tuple)):
            continue
        for row in values.elts:
            if isinstance(row, ast.Call):
                rf = row.func
                rfname = (rf.attr if isinstance(rf, ast.Attribute) else
                          rf.id if isinstance(rf, ast.Name) else "")
                if rfname == "param" and row.args:
                    vals_list = []
                    ok = True
                    for arg in row.args:
                        av, aok = _literal(arg)
                        if not aok:
                            ok = False
                            break
                        vals_list.append(av)
                    if not ok:
                        continue
                    if len(names) == 1 and len(vals_list) == 1:
                        out.append({names[0]: vals_list[0]})
                    elif len(vals_list) == len(names):
                        out.append(dict(zip(names, vals_list)))
                    continue
            vals, ok = _literal(row)
            if not ok:
                continue
            if len(names) == 1:
                out.append({names[0]: vals})
            elif isinstance(vals, (tuple, list)) and len(vals) == len(names):
                out.append(dict(zip(names, vals)))
    return out


_UNKNOWN_GUARD = object()


def _eval_guard(node: ast.AST, env: dict):
    """Safely evaluate a simple conditional guard against parametrize values."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id == "True":
            return True
        if node.id == "False":
            return False
        if node.id == "None":
            return None
        return _UNKNOWN_GUARD
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        vals = []
        for elt in node.elts:
            val = _eval_guard(elt, env)
            if val is _UNKNOWN_GUARD:
                return _UNKNOWN_GUARD
            vals.append(val)
        if isinstance(node, ast.Tuple):
            return tuple(vals)
        if isinstance(node, ast.List):
            return vals
        try:
            return set(vals)
        except TypeError:
            return _UNKNOWN_GUARD
    if isinstance(node, ast.UnaryOp):
        val = _eval_guard(node.operand, env)
        if val is _UNKNOWN_GUARD:
            return _UNKNOWN_GUARD
        if isinstance(node.op, ast.Not):
            return not val
        if isinstance(node.op, ast.USub):
            try:
                return -val
            except TypeError:
                return _UNKNOWN_GUARD
        if isinstance(node.op, ast.UAdd):
            try:
                return +val
            except TypeError:
                return _UNKNOWN_GUARD
        return _UNKNOWN_GUARD
    if isinstance(node, ast.BoolOp):
        vals = [_eval_guard(v, env) for v in node.values]
        known = [v for v in vals if v is not _UNKNOWN_GUARD]
        if isinstance(node.op, ast.And):
            if any(not v for v in known):
                return False
            if any(v is _UNKNOWN_GUARD for v in vals):
                return _UNKNOWN_GUARD
            return True
        if isinstance(node.op, ast.Or):
            if any(bool(v) for v in known):
                return True
            if any(v is _UNKNOWN_GUARD for v in vals):
                return _UNKNOWN_GUARD
            return False
        return _UNKNOWN_GUARD
    if isinstance(node, ast.BinOp):
        left = _eval_guard(node.left, env)
        right = _eval_guard(node.right, env)
        if left is _UNKNOWN_GUARD or right is _UNKNOWN_GUARD:
            return _UNKNOWN_GUARD
        try:
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Mod):
                return left % right
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return _UNKNOWN_GUARD
        return _UNKNOWN_GUARD
    if isinstance(node, ast.Compare):
        left = _eval_guard(node.left, env)
        if left is _UNKNOWN_GUARD:
            return _UNKNOWN_GUARD
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_guard(comparator, env)
            if right is _UNKNOWN_GUARD:
                return _UNKNOWN_GUARD
            try:
                if isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                elif isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                elif isinstance(op, ast.In):
                    ok = left in right
                elif isinstance(op, ast.NotIn):
                    ok = left not in right
                elif isinstance(op, ast.Is):
                    ok = left is right
                elif isinstance(op, ast.IsNot):
                    ok = left is not right
                else:
                    return _UNKNOWN_GUARD
            except (TypeError, ValueError):
                return _UNKNOWN_GUARD
            if not ok:
                return False
            left = right
        return True
    return _UNKNOWN_GUARD


def _iter_active_asserts(stmts: list[ast.stmt], env: dict):
    """Yield assertions reachable under the current parametrize guard values."""
    for stmt in stmts:
        if isinstance(stmt, ast.Assert):
            yield stmt
        elif isinstance(stmt, ast.If):
            val = _eval_guard(stmt.test, env)
            if val is _UNKNOWN_GUARD:
                continue
            branch = stmt.body if bool(val) else stmt.orelse
            yield from _iter_active_asserts(branch, env)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            continue
        elif isinstance(stmt, ast.With):
            yield from _iter_active_asserts(stmt.body, env)
        elif isinstance(stmt, ast.Try):
            yield from _iter_active_asserts(stmt.body, env)
            for handler in stmt.handlers:
                yield from _iter_active_asserts(handler.body, env)
            yield from _iter_active_asserts(stmt.orelse, env)
            yield from _iter_active_asserts(stmt.finalbody, env)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef)):
            continue
        else:
            nested = getattr(stmt, "body", None)
            if isinstance(nested, list):
                yield from _iter_active_asserts(nested, env)


def _check_test_code(test: dict, contract: object) -> list[dict]:
    name = str(test.get("name") or "test")
    code = str(test.get("code") or "")
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name.startswith("test_"):
            funcs.append(node)
        elif isinstance(node, ast.ClassDef):
            methods = [m for m in node.body
                       if isinstance(m, (ast.FunctionDef,
                                         ast.AsyncFunctionDef))]
            if node.name.startswith("Test") or any(
                    m.name.startswith("test_") for m in methods):
                funcs.extend(m for m in methods if m.name.startswith("test_"))
    issues: list[dict] = []
    for fn in funcs:
        fn_mapping = _imports_map_for_function(tree, fn, contract)
        if not fn_mapping:
            continue
        bound_names = _bound_target_names(fn)
        mapping = {k: v for k, v in fn_mapping.items()
                   if k not in bound_names}
        if not mapping:
            continue
        module_constants = ds._module_literal_constants(tree)
        rows = ds._parametrize_envs(fn, module_constants)
        # Keep compatibility with simple literal rows (including pytest.param
        # and module constants) while filtering out entries that cannot be
        # bound from literal data.
        legacy_rows = _parametrize_cases(fn)
        if not rows or rows == [{}]:
            rows = legacy_rows or [{}]
        param_names = {k for row in rows for k in row}
        if _rebound_param_names(fn, param_names):
            # Parametrize variables are modified before assertions; static
            # row values are stale and cannot be used safely.
            continue
        for row_env in rows:
            call_env = {**module_constants, **row_env}
            evaluator = pe.evaluator_for_tree(tree, call_env)
            findings: list[tuple[ast.Assert, dict]] = []

            def walk(stmts: list[ast.stmt], bindings: dict) -> bool:
                for stmt in stmts:
                    if isinstance(stmt, ast.Assign):
                        for target in stmt.targets:
                            for n in _target_names(target):
                                bindings.pop(n, None)
                        if len(stmt.targets) == 1 \
                                and isinstance(stmt.targets[0], ast.Name):
                            target_name = stmt.targets[0].id
                            if isinstance(stmt.value, ast.Call):
                                key = (stmt.value.func.id
                                       if isinstance(stmt.value.func, ast.Name)
                                       else "")
                                if key in mapping:
                                    bindings[target_name] = (
                                        stmt.value, mapping[key])
                                for sub in ast.walk(stmt.value):
                                    if isinstance(sub, ast.Name) \
                                            and sub.id != target_name:
                                        bindings.pop(sub.id, None)
                        else:
                            for sub in ast.walk(stmt.value):
                                if isinstance(sub, ast.Name):
                                    bindings.pop(sub.id, None)
                    elif isinstance(stmt, ast.AnnAssign):
                        for n in _target_names(stmt.target):
                            bindings.pop(n, None)
                        if isinstance(stmt.target, ast.Name) \
                                and isinstance(stmt.value, ast.Call):
                            key = (stmt.value.func.id
                                   if isinstance(stmt.value.func, ast.Name)
                                   else "")
                            if key in mapping:
                                bindings[stmt.target.id] = (
                                    stmt.value, mapping[key])
                    elif isinstance(stmt, ast.AugAssign):
                        for n in _target_names(stmt.target):
                            bindings.pop(n, None)
                    elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                        for n in _bound_target_names(stmt):
                            bindings.pop(n, None)
                    elif isinstance(stmt, ast.If):
                        val = _eval_guard(stmt.test, row_env)
                        if val is _UNKNOWN_GUARD:
                            for n in _bound_target_names(stmt):
                                bindings.pop(n, None)
                            if _stmts_terminate(stmt.body) \
                                    or _stmts_terminate(stmt.orelse):
                                return True
                        else:
                            branch = stmt.body if bool(val) else stmt.orelse
                            if walk(branch, bindings):
                                return True
                    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                        skip_body = False
                        for item in stmt.items:
                            if item.optional_vars is not None:
                                for n in _target_names(item.optional_vars):
                                    bindings.pop(n, None)
                            if _context_is_raises(item.context_expr):
                                skip_body = True
                        if skip_body:
                            for n in _bound_target_names(stmt):
                                bindings.pop(n, None)
                        elif walk(stmt.body, bindings):
                            return True
                    elif isinstance(stmt, ast.Try):
                        if stmt.handlers:
                            # Exception handlers make the try-body assertion
                            # path row-dependent; skip rather than guess.
                            for n in _bound_target_names(stmt):
                                bindings.pop(n, None)
                            if walk(stmt.finalbody, bindings):
                                return True
                        else:
                            if walk(stmt.body, bindings):
                                return True
                            if walk(stmt.orelse, bindings):
                                return True
                            if walk(stmt.finalbody, bindings):
                                return True
                    elif isinstance(stmt, ast.Assert):
                        findings.append((stmt, dict(bindings)))
                    elif isinstance(stmt, ast.Expr) \
                            and isinstance(stmt.value, ast.Call):
                        for sub in ast.walk(stmt.value):
                            if isinstance(sub, ast.Name):
                                bindings.pop(sub.id, None)
                        if _stmt_terminates(stmt):
                            return True
                    elif isinstance(stmt, (ast.FunctionDef,
                                           ast.AsyncFunctionDef,
                                           ast.ClassDef)):
                        bindings.pop(stmt.name, None)
                    elif isinstance(stmt, (ast.Return, ast.Raise,
                                           ast.Continue, ast.Break)):
                        return True
                return False

            walk(fn.body, {})
            for node, result_calls in findings:
                test_expr = node.test
                if not isinstance(test_expr, ast.Compare) \
                        or len(test_expr.ops) != 1 \
                        or not isinstance(test_expr.ops[0], ast.Eq) \
                        or len(test_expr.comparators) != 1:
                    continue
                left, right = test_expr.left, test_expr.comparators[0]
                call = None
                entry = None
                expected_node = right
                for side, other in ((left, right), (right, left)):
                    if isinstance(side, ast.Call):
                        key = (side.func.id
                               if isinstance(side.func, ast.Name) else "")
                        if key in mapping:
                            call, entry, expected_node = (
                                side, mapping[key], other)
                            break
                    elif isinstance(side, ast.Name) \
                            and side.id in result_calls:
                        call, entry = result_calls[side.id]
                        expected_node = other
                        break
                if call is None or entry is None:
                    continue
                expected, ok = _resolve_value(
                    expected_node, call_env, evaluator)
                if not ok:
                    continue
                values = _call_values(call, call_env, evaluator)
                if values is None:
                    continue
                issue = _check_expected(entry, values[0], values[1],
                                        expected, name)
                if issue:
                    issues.append(issue)
    return issues


def public_contract_rule_problems(tests: list[dict], contract: object) -> dict:
    """Check statically literal test cases against optional public rules."""
    by_symbol = _symbol_rules(contract)
    if not by_symbol:
        return {"ok": True, "blocking": [], "warnings": []}
    blocking: list[dict] = []
    warnings: list[dict] = []
    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        blocking.extend(_check_test_code(entry, contract))
    return {"ok": not blocking, "blocking": blocking, "warnings": warnings}
