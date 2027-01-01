"""Deterministic public-only semantic sanity checks for generated tests.

Complementary to ``contract_conformance`` (imports/signatures/exceptions),
``public_rules`` (contract formulas/examples) and ``test_quality`` (direct
contradictions).  This module validates literal argument shapes and ranges
against public parameter descriptions, rejects tautological assertions, and
surfaces suspicious literal-only suites.  It never executes implementation
source or uses held-out data.
"""
from __future__ import annotations

import ast
import re

from harness.design import contract_eval as ce
from . import assertion_lint as _assertion_lint
from . import constraint_model as cm
from . import pure_eval as pe

_ERRORS = (ValueError, TypeError, SyntaxError, MemoryError, RecursionError,
           AttributeError, KeyError, IndexError)
_BOUND_RE = re.compile(r"(>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)")
_RANGE_RE = re.compile(
    r"\b(-?\d+(?:\.\d+)?)\s*(?:\.\.|to)\s*(-?\d+(?:\.\d+)?)\b")
_BETWEEN_RE = re.compile(
    r"\bbetween\s+(-?\d+(?:\.\d+)?)\s+and\s+(-?\d+(?:\.\d+)?)\b", re.I)
_AT_LEAST_RE = re.compile(
    r"\bat\s+least\s+(-?\d+(?:\.\d+)?)\b", re.I)
_AT_MOST_RE = re.compile(
    r"\b(?:at\s+most|no\s+more\s+than)\s+(-?\d+(?:\.\d+)?)\b", re.I)
_POSITIVE_INT_RE = re.compile(
    r"\b(?:positive|strictly\s+positive)\b", re.I)


def _numeric_bounds(text: str) -> list[tuple[str, str]]:
    """Extract symbolic/prose numeric bounds from a descriptor segment."""
    out: list[tuple[str, str]] = []
    for op, raw in _BOUND_RE.findall(text):
        out.append((op, raw))
    for raw in _AT_LEAST_RE.findall(text):
        out.append((">=", raw))
    for raw in _AT_MOST_RE.findall(text):
        out.append(("<=", raw))
    return out
def _issue(test: str, rule: str, message: str) -> dict:
    return {"test": test, "rule": rule, "message": message}


def _literal(node: ast.AST | None):
    if node is None:
        return None, False
    try:
        return ast.literal_eval(node), True
    except _ERRORS:
        return None, False


_NEGATIVE_CALL_RE = re.compile(
    r"(?:raises|assertRaises|expect_raises|expect_error|should_raise|"
    r"assert_raises)", re.I)


def _call_name(func: ast.AST | None) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _is_raises_call(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    return bool(_NEGATIVE_CALL_RE.search(_call_name(node.func)))


def _parents(tree: ast.AST) -> dict:
    out = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            out[child] = parent
    return out


def _has_failure_guard(body: list[ast.stmt]) -> bool:
    """True when a try body raises AssertionError/pytest.fail after a call."""
    for stmt in body:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Raise) and sub.exc is not None:
                exc = sub.exc
                if isinstance(exc, ast.Call):
                    exc = exc.func
                if isinstance(exc, ast.Name) and exc.id == "AssertionError":
                    return True
                if isinstance(exc, ast.Attribute) \
                        and exc.attr == "AssertionError":
                    return True
            if isinstance(sub, ast.Call):
                fn = sub.func
                name = fn.id if isinstance(fn, ast.Name) else (
                    fn.attr if isinstance(fn, ast.Attribute) else "")
                if name == "fail":
                    return True
            if isinstance(sub, ast.Assert) and isinstance(
                    sub.test, ast.Constant) and sub.test.value is False:
                return True
    return False


def _call_in_try_body(node: ast.AST, try_node: ast.Try) -> bool:
    for stmt in try_node.body:
        if any(sub is node for sub in ast.walk(stmt)):
            return True
    return False


def _in_raises_context(node: ast.AST, parent_map: dict) -> bool:
    cur = node
    while cur in parent_map:
        cur = parent_map[cur]
        if isinstance(cur, ast.With):
            if any(_is_raises_call(item.context_expr)
                   for item in cur.items):
                return True
        if isinstance(cur, ast.Try):
            if cur.handlers and _call_in_try_body(node, cur) \
                    and (_has_failure_guard(cur.body)
                         or _has_failure_guard(cur.orelse)):
                return True
        if isinstance(cur, ast.Call):
            if _NEGATIVE_CALL_RE.search(_call_name(cur.func)):
                # A contract call nested in expect_error(lambda: f(-1)).
                return True
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            break
    return False


_PARAM_RE = re.compile(r"(?:@pytest\.)?mark\.parametrize$")


def _param_names_from_decorator(dec: ast.Call) -> list[str]:
    if len(dec.args) < 1:
        return []
    first = dec.args[0]
    if isinstance(first, ast.Constant) and isinstance(first.value, str):
        return [x.strip() for x in first.value.split(",") if x.strip()]
    if isinstance(first, (ast.Tuple, ast.List)):
        return [e.value.strip() for e in first.elts
                if isinstance(e, ast.Constant)
                and isinstance(e.value, str) and e.value.strip()]
    return []


def _eval_row_expr(node: ast.AST | None,
                   constants: dict[str, object] | None = None):
    """Evaluate a parametrize row; tolerate symbolic exception-class cells."""
    val, ok = _eval_literalish(node, constants)
    if ok:
        return val, True
    if isinstance(node, ast.Name) and re.match(
            r"[A-Za-z_]\w*(?:Error|Exception|Warning|Exit|Interrupt)$",
            node.id):
        return node.id, True
    if isinstance(node, (ast.Tuple, ast.List)):
        vals = []
        for elt in node.elts:
            ev, eok = _eval_row_expr(elt, constants)
            if not eok:
                return None, False
            vals.append(ev)
        return (tuple(vals) if isinstance(node, ast.Tuple) else vals), True
    return None, False


def _eval_literalish(node: ast.AST | None,
                     constants: dict[str, object] | None = None):
    """Evaluate a literal/constant/comprehension expression safely."""
    if node is None:
        return None, False
    val, ok = _literal(node)
    if ok:
        return val, True
    consts = constants or {}
    try:
        ev = pe.PureEvaluator(dict(consts))
        val = ev.eval_expr(node, dict(consts))
    except (pe.PureEvalError, pe.PureEvalLimit, pe._UnknownPath):
        return None, False
    if val is pe.UNKNOWN:
        return None, False
    return val, True


def _module_literal_constants(tree: ast.Module) -> dict[str, object]:
    out: dict[str, object] = {}
    assigned: list[tuple[str, ast.AST]] = []
    for stmt in tree.body:
        target = None
        value = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            target, value = stmt.targets[0].id, stmt.value
        elif isinstance(stmt, ast.AnnAssign) \
                and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            target, value = stmt.target.id, stmt.value
        if target is None or value is None:
            continue
        assigned.append((target, value))
        val, ok = _literal(value)
        if ok:
            out[target] = val
    # Resolve simple computed constants (aliases, list concatenation and
    # comprehensions over local pure helpers) in source order.
    if assigned:
        try:
            evaluator = pe.evaluator_for_tree(tree)
        except (pe.PureEvalError, ValueError, TypeError):
            evaluator = None
        if evaluator is not None:
            env = dict(evaluator.env)
            for target, value in assigned:
                if target in out:
                    env[target] = out[target]
                    continue
                try:
                    val = evaluator.eval_expr(value, env)
                except (pe.PureEvalError, pe.PureEvalLimit,
                        pe._UnknownPath):
                    continue
                if val is pe.UNKNOWN or isinstance(
                        val, (pe.PureFunction, pe.PureClass,
                              pe.PureInstance, pe.PureBoundMethod)):
                    continue
                out[target] = val
                env[target] = val
    return out


def _parametrize_envs(fn: ast.FunctionDef | ast.AsyncFunctionDef,
                      constants: dict[str, object] | None = None
                      ) -> list[dict]:
    envs: list[dict] = [{}]
    constants = constants or {}
    for dec in fn.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        func = dec.func
        name = func.attr if isinstance(func, ast.Attribute) else (
            func.id if isinstance(func, ast.Name) else "")
        if name != "parametrize":
            continue
        names_node = dec.args[0] if dec.args else None
        values_node = dec.args[1] if len(dec.args) >= 2 else None
        for kw in dec.keywords:
            if kw.arg in ("argnames", "parameter_names"):
                names_node = kw.value
            elif kw.arg in ("argvalues", "values"):
                values_node = kw.value
        fake_dec = ast.Call(func=dec.func, args=[names_node], keywords=[])
        names = _param_names_from_decorator(fake_dec)
        if not names or values_node is None:
            continue
        rows: list[dict] = []
        resolved_values = None
        if isinstance(values_node, ast.Name) \
                and values_node.id in constants \
                and isinstance(constants[values_node.id], (list, tuple)):
            resolved_values = list(constants[values_node.id])
        elif isinstance(values_node, (ast.List, ast.Tuple)):
            # Row expressions may still be pytest.param/names/computed.
            resolved_values = None
            for row in values_node.elts:
                if isinstance(row, ast.Call):
                    func = row.func
                    fname = func.attr if isinstance(func, ast.Attribute) else (
                        func.id if isinstance(func, ast.Name) else "")
                    if fname == "param" and row.args:
                        vals: list = []
                        all_ok = True
                        for arg in row.args:
                            av, aok = _eval_row_expr(arg, constants)
                            if not aok:
                                all_ok = False
                                break
                            vals.append(av)
                        if not all_ok:
                            continue
                        if len(names) == 1 and len(vals) == 1:
                            rows.append({names[0]: vals[0]})
                        elif len(vals) == len(names):
                            rows.append(dict(zip(names, vals)))
                        continue
                val, ok = _eval_row_expr(row, constants)
                if not ok:
                    continue
                if len(names) == 1:
                    rows.append({names[0]: val})
                elif isinstance(val, (tuple, list)) and len(val) == len(names):
                    rows.append(dict(zip(names, val)))
        else:
            val, ok = _eval_literalish(values_node, constants)
            if ok and isinstance(val, (list, tuple)):
                resolved_values = list(val)
        if resolved_values is not None:
            for row in resolved_values:
                if len(names) == 1:
                    rows.append({names[0]: row})
                elif isinstance(row, (tuple, list)) and len(row) == len(names):
                    rows.append(dict(zip(names, row)))
        if rows:
            envs = [{**base, **row} for base in envs for row in rows]
    return envs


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


def _rebound_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(_target_names(target))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            names.update(_target_names(node.target))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            names.update(_target_names(node.target))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    names.update(_target_names(item.optional_vars))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(str(node.name))
        elif isinstance(node, ast.NamedExpr):
            names.update(_target_names(node.target))
    return names


def _loop_env_map(fn: ast.FunctionDef | ast.AsyncFunctionDef
                  ) -> dict[int, list[dict]]:
    """Resolve simple literal loops per AST node in statement order."""
    assigned: dict[str, object] = {}
    loop_envs: dict[int, list[dict]] = {}

    def scan(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                    and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                val, ok = _literal(stmt.value)
                if ok:
                    assigned[name] = val
                else:
                    assigned.pop(name, None)
            elif isinstance(stmt, ast.AnnAssign) \
                    and isinstance(stmt.target, ast.Name):
                name = stmt.target.id
                val, ok = _literal(stmt.value) if stmt.value is not None \
                    else (None, False)
                if ok:
                    assigned[name] = val
                else:
                    assigned.pop(name, None)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                target_names = _target_names(stmt.target)
                if not target_names:
                    continue
                iterable = stmt.iter
                values = None
                if isinstance(iterable, ast.Name) and iterable.id in assigned:
                    values = assigned[iterable.id]
                else:
                    val, ok = _literal(iterable)
                    if ok:
                        values = val
                if not isinstance(values, (list, tuple)):
                    continue
                # Skip loops with branch/skip/rebind control flow that can
                # make a static row list unsound.
                has_control = any(
                    isinstance(n, (ast.If, ast.Continue, ast.Break,
                                   ast.Return))
                    for n in ast.walk(stmt))
                body_targets = {
                    n for sub in stmt.body
                    for n in _rebound_names(
                        ast.FunctionDef(name="_", args=ast.arguments(
                            posonlyargs=[], args=[], kwonlyargs=[],
                            kw_defaults=[], defaults=[]),
                            body=[sub], decorator_list=[]))
                }
                if has_control or set(target_names) & body_targets:
                    continue
                rows: list[dict] = []
                for row in values:
                    if len(target_names) == 1:
                        rows.append({target_names[0]: row})
                    elif isinstance(row, (list, tuple)) \
                            and len(row) == len(target_names):
                        rows.append(dict(zip(target_names, row)))
                if rows:
                    loop_envs[id(stmt)] = rows
                scan(stmt.body)

    scan(fn.body)
    return loop_envs


def _ancestor_loops(node: ast.AST, fn: ast.AST,
                    parent_map: dict) -> list[ast.For | ast.AsyncFor]:
    out: list[ast.For | ast.AsyncFor] = []
    cur = node
    while cur in parent_map:
        cur = parent_map[cur]
        if isinstance(cur, (ast.For, ast.AsyncFor)):
            out.append(cur)
        if cur is fn:
            break
    return list(reversed(out))


def _envs_for_call(call: ast.AST, fn: ast.AST, parent_map: dict,
                   param_envs: list[dict],
                   loop_env_map: dict[int, list[dict]]) -> list[dict]:
    envs = list(param_envs or [{}])
    for loop in _ancestor_loops(call, fn, parent_map):
        rows = loop_env_map.get(id(loop))
        if not rows:
            continue
        envs = [{**base, **row} for base in envs for row in rows]
    return envs or [{}]


def _resolve_expr(node: ast.AST, env: dict):
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id], True
    return _literal(node)


def _eval_condition(node: ast.AST, env: dict):
    """Best-effort literal guard evaluation for parametrized branches."""
    if isinstance(node, ast.Constant):
        return node.value, True
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id], True
        if node.id == "True":
            return True, True
        if node.id == "False":
            return False, True
        if node.id == "None":
            return None, True
        return None, False
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        val, ok = _eval_condition(node.operand, env)
        return (not bool(val), True) if ok else (None, False)
    if isinstance(node, ast.BoolOp):
        vals = []
        for value in node.values:
            val, ok = _eval_condition(value, env)
            if not ok:
                return None, False
            vals.append(val)
            if isinstance(node.op, ast.And) and not val:
                return False, True
            if isinstance(node.op, ast.Or) and val:
                return True, True
        return (all(vals) if isinstance(node.op, ast.And)
                else any(vals)), True
    if isinstance(node, ast.Compare):
        left, ok = _resolve_expr(node.left, env)
        if not ok:
            return None, False
        for op, comp_node in zip(node.ops, node.comparators):
            right, ok = _resolve_expr(comp_node, env)
            if not ok:
                return None, False
            try:
                if isinstance(op, ast.Eq):
                    good = left == right
                elif isinstance(op, ast.NotEq):
                    good = left != right
                elif isinstance(op, ast.Lt):
                    good = left < right
                elif isinstance(op, ast.LtE):
                    good = left <= right
                elif isinstance(op, ast.Gt):
                    good = left > right
                elif isinstance(op, ast.GtE):
                    good = left >= right
                elif isinstance(op, ast.Is):
                    good = left is right
                elif isinstance(op, ast.IsNot):
                    good = left is not right
                elif isinstance(op, ast.In):
                    good = left in right
                elif isinstance(op, ast.NotIn):
                    good = left not in right
                else:
                    return None, False
            except (TypeError, ValueError):
                return None, False
            if not good:
                return False, True
            left = right
        return True, True
    return None, False


def _guard_prunes_call(call: ast.AST, fn: ast.AST, parent_map: dict,
                       env: dict) -> bool:
    """True when a known parametrize condition statically excludes this call."""
    cur: ast.AST = call
    while cur in parent_map:
        parent = parent_map[cur]
        if parent is fn:
            break
        if isinstance(parent, ast.If):
            val, ok = _eval_condition(parent.test, env)
            if ok:
                in_body = any(cur is s for s in parent.body)
                in_else = any(cur is s for s in parent.orelse)
                if in_body or in_else:
                    taken = bool(val)
                    if (in_body and not taken) or (in_else and taken):
                        return True
        cur = parent
    return False


def _import_nodes(tree: ast.Module, fn: ast.AST | None = None
                  ) -> list[ast.AST]:
    nodes: list[ast.AST] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            nodes.append(stmt)
    if fn is not None:
        for node in ast.walk(fn):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                nodes.append(node)
    return nodes


def _import_map(tree: ast.Module, contract: object,
                fn: ast.AST | None = None
                ) -> tuple[dict[str, dict], dict[str, str]]:
    entries: list[dict] = []
    if isinstance(contract, dict):
        entries = [e for e in contract.get("exports") or []
                   if isinstance(e, dict)]
    by_mod_sym: dict[tuple[str, str], dict] = {}
    modules: set[str] = set()
    for e in entries:
        mod = str(e.get("module") or "").strip()
        sym = str(e.get("symbol") or "").strip()
        if mod:
            modules.add(mod)
        if mod and sym:
            by_mod_sym[(mod, sym)] = e
    mapping: dict[str, dict] = {}
    module_alias: dict[str, str] = {}
    for node in _import_nodes(tree, fn):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                local = alias.asname or alias.name
                hit = by_mod_sym.get((node.module, alias.name))
                if hit is None and node.module:
                    # Allow package-root re-export only when exactly one
                    # declared submodule exports that symbol.
                    candidates = [
                        e for (mod, sym), e in by_mod_sym.items()
                        if sym == alias.name
                        and mod.startswith(node.module + ".")
                    ]
                    if len(candidates) == 1:
                        hit = candidates[0]
                if hit is not None:
                    mapping[local] = hit
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in modules:
                    module_alias[alias.asname or alias.name] = alias.name
    return mapping, module_alias


def _call_entry(call: ast.Call, mapping: dict[str, dict],
                module_alias: dict[str, str], contract: object) -> dict | None:
    func = call.func
    if isinstance(func, ast.Name):
        return mapping.get(func.id)
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        mod = module_alias.get(func.value.id)
        if not mod or not isinstance(contract, dict):
            return None
        for entry in contract.get("exports") or []:
            if isinstance(entry, dict) and entry.get("module") == mod \
                    and entry.get("symbol") == func.attr:
                return entry
    return None


def _expand_star_args(args: list[ast.AST], env: dict
                      ) -> list[ast.AST] | None:
    out: list[ast.AST] = []
    for arg in args:
        if isinstance(arg, ast.Starred):
            val, ok = _resolve_expr(arg.value, env)
            if not ok or not isinstance(val, (list, tuple)):
                return None
            out.extend(ast.Constant(value=v) for v in val)
        else:
            out.append(arg)
    return out


def _bind_values(entry: dict, args: list[ast.AST], kwargs: list[ast.keyword],
                 env: dict) -> dict[str, tuple[object, bool]]:
    info = None
    sig = str(entry.get("signature") or "").strip()
    if sig:
        try:
            info = ce.signature_info(sig)
        except _ERRORS:
            info = None
    out: dict[str, tuple[object, bool]] = {}
    expanded = _expand_star_args(args, env)
    unknown = expanded is None or any(kw.arg is None for kw in kwargs)
    if info:
        params = [p for p in info.get("params") or []
                  if p.get("kind") in ("positional", "positional-only",
                                       "keyword-only")]
        pos_names = [p.get("name") for p in params
                     if p.get("kind") in ("positional", "positional-only")]
        required = set(info.get("required") or [])
        if expanded is not None:
            for idx, name in enumerate(pos_names):
                if idx < len(expanded):
                    out[str(name)] = _resolve_expr(expanded[idx], env)
        else:
            for p in params:
                name = str(p.get("name") or "")
                if name:
                    out[name] = (None, False)
        for kw in kwargs:
            if kw.arg:
                out[kw.arg] = _resolve_expr(kw.value, env)
        for p in params:
            name = str(p.get("name") or "")
            if name and name not in out and (unknown or name in required):
                out[name] = (None, False)
    else:
        if expanded is not None:
            for idx, arg in enumerate(expanded):
                out[f"arg{idx}"] = _resolve_expr(arg, env)
        for kw in kwargs:
            if kw.arg:
                out[kw.arg] = _resolve_expr(kw.value, env)
    return out


def _type_name(value: object) -> str:
    if isinstance(value, bool):
        return "bool"
    if value is None:
        return "None"
    return type(value).__name__


_TYPE_TOKEN_RE = re.compile(
    r"\b(lists?|tuples?|dicts?|sets?|strs?|strings?|ints?|integers?|"
    r"floats?|bools?|booleans?)\b", re.I)
_TYPE_ALIAS = {
    "list": "list", "lists": "list", "tuple": "tuple",
    "tuples": "tuple", "dict": "dict", "dicts": "dict",
    "set": "set", "sets": "set", "str": "str", "strs": "str",
    "string": "str", "strings": "str", "int": "int", "ints": "int",
    "integer": "int", "integers": "int", "float": "float",
    "floats": "float", "bool": "bool", "bools": "bool",
    "boolean": "bool", "booleans": "bool",
}
_NONE_ALLOWED_RE = re.compile(
    r"\b(?:nullable|null|optional)\b|\bnone\s+or\b|\bor\s+none\b|"
    r"\bmay\s+be\s+none\b", re.I)


def _descriptor_segments(desc: str):
    segments = [seg.strip() for seg in re.split(r";", desc) if seg.strip()]
    type_idx = None
    type_match = None
    for idx, seg in enumerate(segments):
        match = _TYPE_TOKEN_RE.search(seg)
        if match:
            type_idx = idx
            type_match = match
            break
    return segments, type_idx, type_match


def _descriptor_bound_segments(segments: list[str], type_idx: int | None,
                               ptype: str | None) -> list[str]:
    out: list[str] = []
    for idx, seg in enumerate(segments):
        if type_idx is not None and idx <= type_idx:
            out.append(seg)
            continue
        match = _TYPE_TOKEN_RE.search(seg)
        if match and ptype and _TYPE_ALIAS.get(match.group(1).lower()) == ptype:
            out.append(seg)
    return out


def _descriptor_checks_value(value: object, types: set[str]) -> bool:
    if not types:
        return True
    if "bool" in types and isinstance(value, bool):
        return True
    if isinstance(value, bool):
        return False
    if "int" in types and isinstance(value, int):
        return True
    if "float" in types and isinstance(value, (int, float)):
        return True
    if "str" in types and isinstance(value, str):
        return True
    if "dict" in types and isinstance(value, dict):
        return True
    if "list" in types and isinstance(value, list):
        return True
    if "tuple" in types and isinstance(value, tuple):
        return True
    return False


def _check_descriptor(param: str, value: object, desc: str,
                      test_name: str) -> list[dict]:
    out: list[dict] = []
    d = str(desc or "").strip()
    if not d:
        return out
    low = d.lower()
    label = f"parameter {param!r}"
    if value is None:
        if _NONE_ALLOWED_RE.search(low):
            return out
        return [_issue(test_name, "contract_argument_type_mismatch",
                       f"{label} received None but contract description is "
                       f"{d!r}")]

    segments, type_idx, type_match = _descriptor_segments(d)
    if type_match is None or type_idx is None:
        return out
    ptype = _TYPE_ALIAS.get(type_match.group(1).lower())
    if ptype is None:
        return out
    type_seg = segments[type_idx]
    type_low = type_seg.lower()
    rest = type_seg[type_match.end():]

    # Bounds/ranges only from the argument's type segment(s), not from
    # behavioral prose or error branches.
    if ptype in ("int", "float") and isinstance(value, (int, float)) \
            and not isinstance(value, bool):
        bound_text = "; ".join(
            _descriptor_bound_segments(segments, type_idx, ptype))
        for op, bound_s in _numeric_bounds(bound_text):
            bound = float(bound_s)
            v = float(value)
            bad = (
                (op == ">=" and v < bound)
                or (op == ">" and v <= bound)
                or (op == "<=" and v > bound)
                or (op == "<" and v >= bound)
            )
            if bad:
                out.append(_issue(
                    test_name, "contract_argument_bound_mismatch",
                    f"{label} value {value!r} violates contract bound "
                    f"{op} {bound_s} from {d!r}"))
        if not _numeric_bounds(bound_text) \
                and _POSITIVE_INT_RE.search(bound_text) \
                and float(value) < 1:
            out.append(_issue(
                test_name, "contract_argument_bound_mismatch",
                f"{label} value {value!r} must be positive from {d!r}"))
        range_match = _RANGE_RE.search(bound_text) \
            or _BETWEEN_RE.search(bound_text)
        if range_match:
            lo = float(range_match.group(1))
            hi = float(range_match.group(2))
            if not (lo <= float(value) <= hi):
                out.append(_issue(
                    test_name, "contract_argument_range_mismatch",
                    f"{label} value {value!r} is outside contract range "
                    f"{range_match.group(0)!r} from {d!r}"))

    if ptype == "str":
        if not isinstance(value, str):
            out.append(_issue(
                test_name, "contract_argument_type_mismatch",
                f"{label} expects str, got {_type_name(value)}"))
            return out
        flags = cm.charset_flags(d)
        if flags["nonempty_required"] and not flags["empty_allowed"] \
                and not value:
            out.append(_issue(
                test_name, "contract_argument_shape_mismatch",
                f"{label} must be non-empty"))
        if cm.all_digits_only(d) \
                and not all("0" <= ch <= "9" for ch in value):
            out.append(_issue(
                test_name, "contract_argument_shape_mismatch",
                f"{label} must contain ASCII digits 0-9 only, got {value!r}"))
        return out

    if ptype == "int":
        allow_float = bool(re.search(r"\bint\s+or\s+float\b|"
                                     r"\bfloat\s+or\s+int\b", low))
        if isinstance(value, bool) or not (
                isinstance(value, int) or (allow_float
                                           and isinstance(value, float))):
            out.append(_issue(
                test_name, "contract_argument_type_mismatch",
                f"{label} expects int (not bool), got {_type_name(value)}"))
        return out

    if ptype == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            out.append(_issue(
                test_name, "contract_argument_type_mismatch",
                f"{label} expects float, got {_type_name(value)}"))
        return out

    if ptype == "bool":
        if not isinstance(value, bool):
            out.append(_issue(
                test_name, "contract_argument_type_mismatch",
                f"{label} expects bool, got {_type_name(value)}"))
        return out

    if ptype == "dict":
        if not isinstance(value, dict):
            out.append(_issue(
                test_name, "contract_argument_type_mismatch",
                f"{label} expects dict, got {_type_name(value)}"))
        return out

    if ptype in ("list", "tuple", "set"):
        seg_low = type_seg.lower()
        schema = cm.container_schema(d)
        allow_list = ptype == "tuple" and schema["accept_tuple"] \
            or ptype == "list"
        allow_tuple = ptype == "tuple" or (
            ptype == "list" and schema["accept_tuple"])
        allow_set = ptype == "set"
        if ptype == "list" and not isinstance(value, list) \
                and not (allow_tuple and isinstance(value, tuple)) \
                and not (allow_set and isinstance(value, set)):
            out.append(_issue(
                test_name, "contract_argument_shape_mismatch",
                f"{label} expects {schema['outer'] or 'list'}, got "
                f"{_type_name(value)}"))
            return out
        if ptype == "tuple" and allow_list and not isinstance(
                value, (list, tuple)):
            out.append(_issue(
                test_name, "contract_argument_shape_mismatch",
                f"{label} expects list or tuple, got {_type_name(value)}"))
            return out
        if ptype == "tuple" and not allow_list \
                and not isinstance(value, tuple):
            out.append(_issue(
                test_name, "contract_argument_shape_mismatch",
                f"{label} expects tuple, got {_type_name(value)}"))
            return out
        if ptype == "set" and not isinstance(value, set):
            out.append(_issue(
                test_name, "contract_argument_shape_mismatch",
                f"{label} expects set, got {_type_name(value)}"))
            return out
        if not isinstance(value, (list, tuple, set)):
            return out
        seq = list(value)
        if re.search(r"\bnon-empty\s+(?:list|tuple|set)\b", seg_low) \
                and not seq:
            out.append(_issue(
                test_name, "contract_argument_shape_mismatch",
                f"{label} must be non-empty"))
            return out
        elem = rest.lower()
        if " of " in elem:
            elem = elem.split(" of ", 1)[1]
        elem = re.sub(r"\([^)]*\bnot\b[^)]*\)", " ", elem)
        # Pair-of-pairs rules when the element description states pairs or
        # a two-field record shape; "pairwise" is not a pair container.
        schema = cm.container_schema(d)
        is_pair = bool(schema["pair"]) and "not a" not in elem
        nested = bool(schema["rows"]) or (
            bool(re.search(r"\blists?\b", elem))
            and not re.search(r"\bnot\s+(?:a\s+)?lists?\b", elem)
            and "not a list" not in low)
        if is_pair:
            endpoint_types: set[str] = set()
            keyed: tuple[str, str] | None = None
            km = re.search(
                r"\b(str|int|integer|float|bool)\s+keys?\b"
                r".*?\b(str|int|integer|float|bool)\s+values?\b",
                elem, re.I)
            if km:
                keyed = (
                    _TYPE_ALIAS.get(km.group(1).lower(), ""),
                    _TYPE_ALIAS.get(km.group(2).lower(), ""))
            else:
                type_text = re.sub(
                    r"\([^)]*(?:each\s+pair|pair\s+is|pairs?\s+are)"
                    r"[^)]*\)", " ", elem, flags=re.I)
                toks = _TYPE_TOKEN_RE.findall(type_text)
                endpoint_types = {_TYPE_ALIAS[t.lower()] for t in toks}
                if len(endpoint_types) > 1:
                    # Ambiguous union endpoint types: validate pair arity
                    # only rather than guessing endpoint types.
                    endpoint_types = set()
            for idx, item in enumerate(seq):
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    out.append(_issue(
                        test_name, "contract_argument_shape_mismatch",
                        f"{label}[{idx}] must be a 2-element pair, got "
                        f"{item!r}"))
                    continue
                if keyed:
                    pos_types = list(keyed)
                elif endpoint_types:
                    pos_types = [endpoint_types, endpoint_types]
                else:
                    pos_types = []
                for pos, endpoint in enumerate(item):
                    allowed_types = pos_types[pos] if pos < len(pos_types) \
                        else None
                    if not allowed_types:
                        continue
                    types = allowed_types if isinstance(allowed_types, set) \
                        else {allowed_types}
                    if types == {"int"}:
                        ok = isinstance(endpoint, int) \
                            and not isinstance(endpoint, bool)
                    elif types == {"float"}:
                        ok = isinstance(endpoint, (int, float)) \
                            and not isinstance(endpoint, bool)
                    elif types == {"str"}:
                        ok = isinstance(endpoint, str)
                    elif types == {"bool"}:
                        ok = isinstance(endpoint, bool)
                    else:
                        ok = _descriptor_checks_value(endpoint, types)
                    if not ok:
                        out.append(_issue(
                            test_name, "contract_argument_type_mismatch",
                            f"{label}[{idx}] endpoint must be "
                            f"{'/'.join(sorted(types))}, got {endpoint!r}"))
                        break
                relation = schema.get("pair_relation")
                if relation and all(
                        isinstance(x, (int, float)) and not isinstance(x, bool)
                        for x in item):
                    _, _, op = relation
                    bad_order = (
                        (op == "<=" and item[0] > item[1])
                        or (op == "<" and item[0] >= item[1])
                        or (op == ">=" and item[0] < item[1])
                        or (op == ">" and item[0] <= item[1])
                    )
                    if bad_order:
                        out.append(_issue(
                            test_name, "contract_argument_range_mismatch",
                            f"{label}[{idx}] violates documented ordering "
                            f"{relation[0]} {op} {relation[1]}, got {item!r}"))
        elif nested:
            allow_row_tuple = bool(re.search(
                r"lists?\s+or\s+tuples?|tuples?\s+or\s+lists?", elem))
            for idx, item in enumerate(seq):
                ok_row = isinstance(item, list) or (
                    allow_row_tuple and isinstance(item, tuple))
                if not ok_row or ("non-empty" in elem and not item):
                    out.append(_issue(
                        test_name, "contract_argument_shape_mismatch",
                        f"{label}[{idx}] must be a non-empty list, got "
                        f"{item!r}"))
            if schema["equal_length"]:
                if not re.search(r"different length|vary|varies|may differ",
                                 low) and seq and all(
                        isinstance(x, (list, tuple)) for x in seq):
                    lens = {len(x) for x in seq}
                    if len(lens) > 1:
                        out.append(_issue(
                            test_name, "contract_argument_shape_mismatch",
                            f"{label} rows must have equal length, got lengths "
                            f"{sorted(lens)}"))
            # Inner element types come only from a nested "lists of X"
            # clause; a descriptor like "list of non-empty equal-length
            # lists" has no scalar element type and must not require each
            # cell to be a list.
            inner_elem = elem.rsplit(" of ", 1)[1] if " of " in elem else ""
            row_types = _TYPE_TOKEN_RE.findall(inner_elem)
            row_types_set = {_TYPE_ALIAS[t.lower()] for t in row_types}
            if row_types_set and all(
                    isinstance(x, (list, tuple)) for x in seq):
                for idx, item in enumerate(seq):
                    for pos, sub in enumerate(item):
                        if not _descriptor_checks_value(
                                sub, row_types_set):
                            out.append(_issue(
                                test_name, "contract_argument_type_mismatch",
                                f"{label}[{idx}][{pos}] does not match "
                                f"{'/'.join(sorted(row_types_set))}, got "
                                f"{_type_name(sub)}"))
                            break
        else:
            toks = _TYPE_TOKEN_RE.findall(elem)
            elem_types = {_TYPE_ALIAS[t.lower()] for t in toks}
            if elem_types:
                if "str" in elem_types:
                    if "unique" in elem \
                            and len(seq) != len(set(map(repr, seq))):
                        out.append(_issue(
                            test_name, "contract_argument_shape_mismatch",
                            f"{label} elements must be unique"))
                    require_nonempty = bool(re.search(
                        r"non-empty\s+(?:str|string)s?\b", elem))
                    for idx, item in enumerate(seq):
                        if not _descriptor_checks_value(item, elem_types):
                            out.append(_issue(
                                test_name, "contract_argument_type_mismatch",
                                f"{label}[{idx}] does not match "
                                f"{'/'.join(sorted(elem_types))}, got "
                                f"{_type_name(item)}"))
                        elif require_nonempty and isinstance(item, str) \
                                and not item:
                            out.append(_issue(
                                test_name, "contract_argument_shape_mismatch",
                                f"{label}[{idx}] must be a non-empty string"))
                else:
                    for idx, item in enumerate(seq):
                        if not _descriptor_checks_value(item, elem_types):
                            out.append(_issue(
                                test_name, "contract_argument_type_mismatch",
                                f"{label}[{idx}] expected "
                                f"{'/'.join(sorted(elem_types))}, got "
                                f"{_type_name(item)}"))
        return out

    return out

_has_side_effect_expr = _assertion_lint.has_side_effect_expr


def _tautology_issues(test_name: str, code: str) -> list[dict]:
    return _assertion_lint.tautology_issues(test_name, code)


_UNSET = object()


def _entry_signature_meta(entry: dict) -> dict | None:
    sig = str(entry.get("signature") or "").strip()
    if not sig:
        return None
    try:
        info = ce.signature_info(sig)
    except _ERRORS:
        return None
    params = [p for p in (info.get("params") or [])
              if p.get("kind") in ("positional", "positional-only",
                                   "keyword-only")]
    names = [str(p.get("name") or "") for p in params if p.get("name")]
    pos_names = [str(p.get("name") or "") for p in params
                 if p.get("kind") in ("positional", "positional-only")
                 and p.get("name")]
    if pos_names and pos_names[0] in ("self", "cls"):
        pos_names = pos_names[1:]
    defaults: dict[str, object] = {}
    for name, raw in (info.get("defaults") or {}).items():
        try:
            defaults[str(name)] = ast.literal_eval(str(raw))
        except _ERRORS:
            defaults[str(name)] = _UNSET
    return {"names": names, "pos_names": pos_names,
            "defaults": defaults}


def _provided_param_nodes(call: ast.Call,
                          meta: dict) -> dict[str, ast.AST] | None:
    if any(isinstance(a, ast.Starred) for a in call.args):
        return None
    out: dict[str, ast.AST] = {}
    pos_names = meta["pos_names"]
    for idx, arg in enumerate(call.args):
        if idx >= len(pos_names):
            return None
        out[pos_names[idx]] = arg
    for kw in call.keywords:
        if kw.arg is None:
            return None
        if kw.arg in out:
            return None
        out[kw.arg] = kw.value
    return out


def _default_equivalence_issues(
        test_name: str, fn: ast.FunctionDef | ast.AsyncFunctionDef,
        mapping: dict[str, dict], module_alias: dict[str, str],
        contract: object, parent_map: dict,
        constants: dict[str, object] | None = None) -> list[dict]:
    """Flag `f(x, opt=v) == f(x)` assertions without a default guard.

    When a parametrized row supplies a non-default value for an optional
    parameter, comparing the explicit call to the omitted-default call is not
    implied by the public contract (unless guarded by a condition that checks
    the parameter).
    """
    param_envs = _parametrize_envs(fn, constants) or [{}]
    loop_env_map = _loop_env_map(fn)
    aliases: dict[str, list[ast.Call]] = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) \
                and isinstance(node.value, ast.Call):
            aliases.setdefault(node.targets[0].id, []).append(node.value)
    out: list[dict] = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.Assert):
            continue
        test = node.test
        if not (isinstance(test, ast.Compare) and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Eq)
                and len(test.comparators) == 1):
            continue

        def resolve(expr: ast.AST) -> ast.Call | None:
            if isinstance(expr, ast.Call):
                return expr
            if isinstance(expr, ast.Name):
                calls = aliases.get(expr.id) or []
                if len(calls) == 1:
                    return calls[0]
            return None

        c1 = resolve(test.left)
        c2 = resolve(test.comparators[0])
        if c1 is None or c2 is None:
            continue
        e1 = _call_entry(c1, mapping, module_alias, contract)
        e2 = _call_entry(c2, mapping, module_alias, contract)
        if not e1 or not e2:
            continue
        if (e1.get("module"), e1.get("symbol")) != (
                e2.get("module"), e2.get("symbol")):
            continue
        if ast.dump(c1, include_attributes=False) == ast.dump(
                c2, include_attributes=False):
            continue
        meta = _entry_signature_meta(e1)
        if meta is None:
            continue
        p1 = _provided_param_nodes(c1, meta)
        p2 = _provided_param_nodes(c2, meta)
        if p1 is None or p2 is None:
            continue
        differing = (set(p1) ^ set(p2)) & set(meta["defaults"])
        if not differing:
            continue
        emitted = False
        for pname in sorted(differing):
            default_val = meta["defaults"][pname]
            if default_val is _UNSET:
                continue
            call_with = c1 if pname in p1 else c2
            arg_node = p1[pname] if pname in p1 else p2[pname]
            if isinstance(arg_node, ast.Constant):
                # Explicit literal arguments are checked by public formula /
                # example rules; only parametrized/value-derived arguments
                # make omitted-default equivalence suspect here.
                continue
            envs = _envs_for_call(call_with, fn, parent_map, param_envs,
                                  loop_env_map) or [{}]
            differs = False
            for env in envs:
                val, ok = _resolve_expr(arg_node, env)
                if not ok:
                    continue
                if type(val) is not type(default_val) or val != default_val:
                    differs = True
                    break
            if not differs:
                continue
            # Skip comparisons guarded by a condition on the parameter/arg.
            guard_names = {pname} | {
                n.id for n in ast.walk(arg_node) if isinstance(n, ast.Name)}
            guarded = False
            cur: ast.AST = node
            while cur in parent_map and cur is not fn:
                cur = parent_map[cur]
                if isinstance(cur, (ast.If, ast.While, ast.IfExp)):
                    cond = getattr(cur, "test", None)
                    if cond is not None:
                        cond_names = {
                            n.id for n in ast.walk(cond)
                            if isinstance(n, ast.Name)}
                        if cond_names & guard_names:
                            guarded = True
                            break
                if isinstance(cur, (ast.FunctionDef,
                                    ast.AsyncFunctionDef,
                                    ast.ClassDef)) and cur is not fn:
                    guarded = True
                    break
            if guarded:
                continue
            out.append(_issue(
                test_name, "default_equivalence_assertion",
                f"assertion compares {ast.unparse(call_with)[:120]} "
                f"(explicit {pname}) with the same call omitting defaulted "
                f"{pname}; parametrized rows include non-default values, so "
                f"equality is not implied by the contract; guard the "
                f"comparison with the default value or remove it"))
            emitted = True
            break
        if emitted:
            continue
    return out


_PARTIAL_UNKNOWN = object()
_PARTIAL_BUILTINS = {
    "int": int, "float": float, "str": str, "bool": bool, "len": len,
    "abs": abs, "round": round, "ord": ord, "chr": chr, "sum": sum,
    "min": min, "max": max, "sorted": sorted, "tuple": tuple,
    "list": list, "set": set, "dict": dict,
}
_PARTIAL_ERRORS = (ValueError, TypeError, IndexError, KeyError,
                   ZeroDivisionError, OverflowError, AttributeError)


class _PartialEvalRaised(Exception):
    def __init__(self, exc: BaseException) -> None:
        super().__init__(str(exc))
        self.exc = exc


def _partial_eval(node: ast.AST | None, env: dict):
    """Bounded pure expression evaluation for test-local sanity checks."""
    if node is None:
        return _PARTIAL_UNKNOWN
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id, _PARTIAL_UNKNOWN)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        vals = [_partial_eval(e, env) for e in node.elts]
        if any(v is _PARTIAL_UNKNOWN for v in vals):
            return _PARTIAL_UNKNOWN
        if isinstance(node, ast.Tuple):
            return tuple(vals)
        if isinstance(node, ast.List):
            return list(vals)
        return set(vals)
    if isinstance(node, ast.Dict):
        keys = [_partial_eval(k, env) for k in node.keys]
        vals = [_partial_eval(v, env) for v in node.values]
        if any(v is _PARTIAL_UNKNOWN for v in keys + vals):
            return _PARTIAL_UNKNOWN
        try:
            return dict(zip(keys, vals))
        except _PARTIAL_ERRORS as exc:
            raise _PartialEvalRaised(exc) from exc
    if isinstance(node, ast.Slice):
        parts = [
            None if x is None else _partial_eval(x, env)
            for x in (node.lower, node.upper, node.step)]
        if any(v is _PARTIAL_UNKNOWN for v in parts):
            return _PARTIAL_UNKNOWN
        return slice(*parts)
    if isinstance(node, ast.UnaryOp):
        val = _partial_eval(node.operand, env)
        if val is _PARTIAL_UNKNOWN:
            return _PARTIAL_UNKNOWN
        try:
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.Not):
                return not val
            if isinstance(node.op, ast.Invert):
                return ~val
        except _PARTIAL_ERRORS as exc:
            raise _PartialEvalRaised(exc) from exc
        return _PARTIAL_UNKNOWN
    if isinstance(node, ast.BinOp):
        left = _partial_eval(node.left, env)
        right = _partial_eval(node.right, env)
        if left is _PARTIAL_UNKNOWN or right is _PARTIAL_UNKNOWN:
            return _PARTIAL_UNKNOWN
        try:
            if isinstance(node.op, ast.Add):
                out = left + right
            elif isinstance(node.op, ast.Sub):
                out = left - right
            elif isinstance(node.op, ast.Mult):
                out = left * right
                if hasattr(out, "__len__") and len(out) > 4096:
                    return _PARTIAL_UNKNOWN
            elif isinstance(node.op, ast.Div):
                out = left / right
            elif isinstance(node.op, ast.FloorDiv):
                out = left // right
            elif isinstance(node.op, ast.Mod):
                out = left % right
            elif isinstance(node.op, ast.Pow):
                if isinstance(right, (int, float)) and abs(right) > 12:
                    return _PARTIAL_UNKNOWN
                out = left ** right
            else:
                return _PARTIAL_UNKNOWN
        except _PARTIAL_ERRORS as exc:
            raise _PartialEvalRaised(exc) from exc
        return out
    if isinstance(node, ast.Subscript):
        val = _partial_eval(node.value, env)
        idx = _partial_eval(node.slice, env)
        if val is _PARTIAL_UNKNOWN or idx is _PARTIAL_UNKNOWN:
            return _PARTIAL_UNKNOWN
        try:
            return val[idx]
        except _PARTIAL_ERRORS as exc:
            raise _PartialEvalRaised(exc) from exc
    if isinstance(node, ast.Compare):
        left = _partial_eval(node.left, env)
        if left is _PARTIAL_UNKNOWN:
            return _PARTIAL_UNKNOWN
        cur = left
        for op, comp in zip(node.ops, node.comparators):
            right = _partial_eval(comp, env)
            if right is _PARTIAL_UNKNOWN:
                return _PARTIAL_UNKNOWN
            try:
                if isinstance(op, ast.Eq):
                    ok = cur == right
                elif isinstance(op, ast.NotEq):
                    ok = cur != right
                elif isinstance(op, ast.Lt):
                    ok = cur < right
                elif isinstance(op, ast.LtE):
                    ok = cur <= right
                elif isinstance(op, ast.Gt):
                    ok = cur > right
                elif isinstance(op, ast.GtE):
                    ok = cur >= right
                elif isinstance(op, ast.In):
                    ok = cur in right
                elif isinstance(op, ast.NotIn):
                    ok = cur not in right
                elif isinstance(op, ast.Is):
                    ok = cur is right
                elif isinstance(op, ast.IsNot):
                    ok = cur is not right
                else:
                    return _PARTIAL_UNKNOWN
            except _PARTIAL_ERRORS as exc:
                raise _PartialEvalRaised(exc) from exc
            if not ok:
                return False
            cur = right
        return True
    if isinstance(node, ast.BoolOp):
        vals: list = []
        for item in node.values:
            val = _partial_eval(item, env)
            if val is _PARTIAL_UNKNOWN:
                return _PARTIAL_UNKNOWN
            vals.append(val)
        if isinstance(node.op, ast.And):
            return all(vals)
        if isinstance(node.op, ast.Or):
            return any(vals)
        return _PARTIAL_UNKNOWN
    if isinstance(node, ast.IfExp):
        test = _partial_eval(node.test, env)
        if test is _PARTIAL_UNKNOWN:
            return _PARTIAL_UNKNOWN
        return _partial_eval(node.body if test else node.orelse, env)
    if isinstance(node, ast.Call):
        func = node.func
        if not isinstance(func, ast.Name) or func.id not in _PARTIAL_BUILTINS:
            return _PARTIAL_UNKNOWN
        if node.keywords:
            return _PARTIAL_UNKNOWN
        args = [_partial_eval(a, env) for a in node.args]
        if any(a is _PARTIAL_UNKNOWN for a in args):
            return _PARTIAL_UNKNOWN
        try:
            return _PARTIAL_BUILTINS[func.id](*args)
        except _PARTIAL_ERRORS as exc:
            raise _PartialEvalRaised(exc) from exc
    return _PARTIAL_UNKNOWN


def _descriptor_checkable(desc: object) -> bool:
    """True when a descriptor states a deterministic acceptance constraint.

    Bare type words are intentionally insufficient: a value can have the
    documented type and still fail a behavior-specific precondition, so
    negative-context validation must skip unless the public descriptor gives
    an explicit domain constraint.
    """
    d = str(desc or "").strip()
    if not d:
        return False
    if _numeric_bounds(d) or _POSITIVE_INT_RE.search(d):
        return True
    if cm.length_constraints(d):
        return True
    flags = cm.charset_flags(d)
    if any(bool(flags.get(k)) for k in (
            "ascii_digits_rule", "nonempty_required", "empty_rejected",
            "whitespace_rejected", "leading_zero_disallowed", "alnum_only")):
        return True
    if cm.all_digits_only(d):
        return True
    schema = cm.container_schema(d)
    if any(bool(schema.get(k)) for k in (
            "pair", "rows", "equal_length", "nonempty_rows",
            "unique", "nonempty", "accept_tuple")) or schema.get(
                "pair_relation") or schema.get("pair_element_types"):
        return True
    return False


def _local_function_nodes(tree: ast.Module,
                          fn: ast.FunctionDef | ast.AsyncFunctionDef
                          ) -> dict[str, ast.FunctionDef]:
    out: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(fn):
        if node is fn or not isinstance(node, ast.FunctionDef):
            continue
        out.setdefault(node.name, node)
    return out


def _row_evaluator(tree: ast.Module, fn: ast.FunctionDef | ast.AsyncFunctionDef,
                   env: dict):
    nested = _local_function_nodes(tree, fn)
    eval_env = dict(env)
    evaluator = pe.evaluator_for_tree(tree, eval_env)
    for name, node in nested.items():
        f = pe.PureFunction(node, eval_env, node.args.defaults,
                            list(node.args.kw_defaults))
        eval_env[name] = f
        evaluator.functions[name] = f
    for node in ast.walk(fn):
        if node is fn or not isinstance(node, ast.ClassDef):
            continue
        cls = pe.PureClass(node, eval_env)
        eval_env[node.name] = cls
        evaluator.classes[node.name] = cls
    return evaluator, eval_env


def _expr_has_local_call(node: ast.AST, local_names: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Name) and func.id in local_names:
                return True
    return False


def _inside_handler_or_nested(node: ast.AST, fn: ast.AST,
                              parent_map: dict) -> bool:
    cur = node
    while cur in parent_map:
        cur = parent_map[cur]
        if cur is fn:
            return False
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef,
                            ast.Lambda)):
            return True
        if isinstance(cur, (ast.Try, ast.TryStar)):
            if cur.handlers:
                return True
        if isinstance(cur, (ast.With, ast.AsyncWith)):
            if any(_is_raises_call(item.context_expr)
                   for item in cur.items):
                return True
        # Expressions under conditionals, loops, comprehensions, or
        # short-circuit boolean operators may not execute for every row.
        if isinstance(cur, (ast.If, ast.IfExp, ast.While, ast.For,
                            ast.AsyncFor, ast.comprehension, ast.BoolOp)):
            return True
    return False


def _test_internal_expression_issues(
        test_name: str, fn: ast.FunctionDef | ast.AsyncFunctionDef,
        parent_map: dict, constants: dict[str, object],
        tree: ast.Module | None = None) -> list[dict]:
    """Flag pure test-local expressions/helpers that raise for rows."""
    envs = [e for e in _parametrize_envs(fn, constants) if e]
    if not envs:
        envs = [{}]
    if tree is None:
        tree = ast.Module(body=[fn], type_ignores=[])
    out: list[dict] = []
    seen: set[tuple] = set()
    local_names = set(_local_function_nodes(tree, fn))
    local_names.update(
        n.name for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not n.name.startswith("test_"))
    safe_calls = [
        node for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and not _inside_handler_or_nested(node, fn, parent_map)
        and not _in_raises_context(node, parent_map)
    ]
    safe_asserts = [
        node for node in ast.walk(fn)
        if isinstance(node, ast.Assert)
        and not _inside_handler_or_nested(node, fn, parent_map)
        and not _in_raises_context(node, parent_map)
    ]
    for env in envs:
        full_env = {**constants, **env}
        evaluator, eval_env = _row_evaluator(tree, fn, full_env)
        for call in safe_calls:
            try:
                evaluator.eval_expr(call, eval_env)
            except pe.PureEvalError as raised:
                try:
                    source = ast.unparse(call)
                except (ValueError, TypeError):
                    source = getattr(call.func, "id", "call")
                detail = (
                    f"test-local expression `{source}` raises "
                    f"{type(raised.exc).__name__} for parametrized inputs "
                    f"{env!r}: {raised.exc}")
                key = (source, type(raised.exc).__name__)
                if key in seen:
                    continue
                seen.add(key)
                out.append(_issue(
                    test_name, "test_internal_expression_error", detail))
            except (pe.PureEvalLimit, pe._UnknownPath):
                continue
        # Compare literal/row expectations against test-local pure helpers.
        for node in safe_asserts:
            test = node.test
            if isinstance(test, ast.Compare) and len(test.ops) == 1 \
                    and len(test.comparators) == 1 \
                    and isinstance(test.ops[0], (ast.Eq, ast.NotEq)):
                left, right = test.left, test.comparators[0]
                if not (_expr_has_local_call(left, local_names)
                        or _expr_has_local_call(right, local_names)):
                    continue
                # Require the non-helper side to be a literal constant; do not
                # infer mismatch against dynamic row variables/state.
                def _is_literal_side(n: ast.AST) -> bool:
                    return isinstance(n, ast.Constant)
                if not (
                    (_expr_has_local_call(left, local_names)
                     and _is_literal_side(right))
                    or (_expr_has_local_call(right, local_names)
                        and _is_literal_side(left))):
                    continue
                try:
                    lv = evaluator.eval_expr(left, eval_env)
                    rv = evaluator.eval_expr(right, eval_env)
                except (pe.PureEvalError, pe.PureEvalLimit,
                        pe._UnknownPath):
                    continue
                if lv is pe.UNKNOWN or rv is pe.UNKNOWN:
                    continue
                equal = (lv == rv)
                bad = (not equal if isinstance(test.ops[0], ast.Eq)
                       else equal)
                if not bad:
                    continue
                try:
                    source = ast.unparse(test)
                except (ValueError, TypeError):
                    source = "assertion"
                key = ("assert", source, repr(env))
                if key in seen:
                    continue
                seen.add(key)
                out.append(_issue(
                    test_name, "expected_vs_helper_mismatch",
                    f"literal/expected value {rv!r} disagrees with the "
                    f"test's own pure helper result {lv!r} for "
                    f"`{source}` with inputs {env!r}"))
    return out


def _simple_raises_domain(desc: object) -> bool:
    """Validate negative contexts only for structurally modeled scalar rules.

    Container/composite descriptors and unmodeled prose grammars are skipped
    conservatively rather than guessed from keyword lists.
    """
    raw = str(desc or "")
    schema = cm.container_schema(raw)
    if any(schema.get(k) for k in (
            "pair", "rows", "equal_length", "nonempty_rows", "unique",
            "nonempty", "accept_tuple", "pair_relation",
            "pair_element_types", "row_types")):
        return False
    if cm.primary_type(raw) in ("int", "float"):
        return bool(_numeric_bounds(raw) or _POSITIVE_INT_RE.search(raw))
    return False


def _raises_context_valid_input_issue(
        entry: dict, bound: dict[str, tuple[object, bool]],
        leaf: str) -> dict | None:
    """Return a blocker when a raises-context call satisfies every public
    parameter constraint and no documented failure condition is visible.
    """
    descs = entry.get("parameters")
    if not isinstance(descs, dict) or not descs:
        return None
    checked = 0
    validated_params: list[str] = []
    for param, (value, ok) in bound.items():
        desc = descs.get(param)
        if desc is None:
            # A supplied parameter without a described constraint means the
            # failure could come from that parameter; skip safely.
            return None
        if not ok:
            return None
        if not _descriptor_checkable(desc) or not _simple_raises_domain(desc):
            return None
        issues = _check_descriptor(str(param), value, str(desc), leaf)
        if issues:
            # The call actually violates a documented public constraint;
            # raising in this negative test is legitimate.
            return None
        checked += 1
        validated_params.append(str(param))
    if checked == 0:
        return None
    # Only treat as definitely valid when every required supplied argument
    # was validated; omitted defaults are valid by contract.
    return {
        "test": leaf,
        "rule": "raises_context_valid_input_mismatch",
        "message": (
            f"call to {leaf!r} inside a pytest.raises/exception context "
            f"satisfies all documented public parameter constraints "
            f"({', '.join(validated_params)}); no documented failure "
            f"condition applies to {bound!r}"),
    }


def deterministic_semantic_problems(tests: list[dict], contract: object,
                                    invariants: object = None) -> dict:
    blocking: list[dict] = []
    warnings: list[dict] = []
    for test in tests or []:
        if not isinstance(test, dict):
            continue
        name = str(test.get("name") or "test")
        code = str(test.get("code") or "")
        lint = _assertion_lint.assertion_lint_issues(name, code)
        blocking.extend(lint["blocking"])
        warnings.extend(lint["warnings"])
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        parent_map = _parents(tree)
        module_constants = _module_literal_constants(tree)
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
                    funcs.extend(m for m in methods
                                 if m.name.startswith("test_"))
        for fn in funcs:
            for item in _test_internal_expression_issues(
                    name, fn, parent_map, module_constants, tree=tree):
                if item not in blocking:
                    blocking.append(item)
        if not isinstance(contract, dict):
            continue
        for fn in funcs:
            mapping, module_alias = _import_map(tree, contract, fn)
            if not mapping and not module_alias:
                continue
            for item in _default_equivalence_issues(
                    name, fn, mapping, module_alias, contract, parent_map,
                    module_constants):
                if item not in blocking:
                    blocking.append(item)
            fn_args = [a.arg for a in
                       list(fn.args.posonlyargs) + list(fn.args.args)
                       + list(fn.args.kwonlyargs)]
            if fn.args.vararg:
                fn_args.append(fn.args.vararg.arg)
            if fn.args.kwarg:
                fn_args.append(fn.args.kwarg.arg)
            local_bound = set(fn_args)
            for node in ast.walk(fn):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef)) and node is not fn:
                    local_bound.add(node.name)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        local_bound.update(_target_names(target))
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                    local_bound.update(_target_names(node.target))
                elif isinstance(node, (ast.For, ast.AsyncFor)):
                    local_bound.update(_target_names(node.target))
                elif isinstance(node, (ast.With, ast.AsyncWith)):
                    for item in node.items:
                        if item.optional_vars is not None:
                            local_bound.update(
                                _target_names(item.optional_vars))
                elif isinstance(node, ast.NamedExpr):
                    local_bound.update(_target_names(node.target))
            rebound = _rebound_names(fn) & set(fn_args)
            param_envs = [
                {k: v for k, v in env.items() if k not in rebound}
                for env in _parametrize_envs(fn)
            ] or [{}]
            loop_env_map = _loop_env_map(fn)
            for call in ast.walk(fn):
                if not isinstance(call, ast.Call):
                    continue
                func = call.func
                if isinstance(func, ast.Name) and func.id in local_bound:
                    # Locally bound/shadowed helper or parameter, not the
                    # contract import.
                    continue
                # Skip calls inside nested helper functions/classes.
                nested_fn = False
                cur = call
                while cur in parent_map:
                    cur = parent_map[cur]
                    if cur is fn:
                        break
                    if isinstance(cur, (ast.FunctionDef,
                                        ast.AsyncFunctionDef, ast.ClassDef)):
                        nested_fn = True
                        break
                if nested_fn:
                    continue
                entry = _call_entry(call, mapping, module_alias, contract)
                if entry is None:
                    continue
                in_raises = _in_raises_context(call, parent_map)
                descs = entry.get("parameters")
                if not isinstance(descs, dict):
                    continue
                envs = _envs_for_call(
                    call, fn, parent_map, param_envs, loop_env_map)
                for env in envs:
                    if _guard_prunes_call(call, fn, parent_map, env):
                        continue
                    bound = _bind_values(entry, call.args, call.keywords, env)
                    if in_raises:
                        issue = _raises_context_valid_input_issue(
                            entry, bound, fn.name)
                        if issue is not None and issue not in blocking:
                            blocking.append(issue)
                        continue
                    for param, (value, ok) in bound.items():
                        if not ok:
                            continue
                        desc = descs.get(param)
                        if not desc:
                            continue
                        for item in _check_descriptor(
                                str(param), value, str(desc), fn.name):
                            if item not in blocking:
                                blocking.append(item)
    return {"ok": not blocking, "blocking": blocking, "warnings": warnings}
