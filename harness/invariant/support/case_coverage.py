"""Deterministic public-only case-coverage validation.

Checks that generated tests exercise the public case families derived by
``case_obligations.derive_case_obligations``: omitted/decisive defaults,
boundary/type/format constraints, exception classes, and shape obligations.
Never inspects hidden tests, gold files, mutants, or evaluation results.
"""
from __future__ import annotations

import ast
import math
import re

from harness.design import contract_eval as ce
from . import branch_isolation as bi
from .bounded_literal_eval import MAX_ITEMS as _EVAL_MAX_ITEMS
from .bounded_literal_eval import safe_eval as _safe_eval
from . import case_obligations as co
from . import public_family_checks as _extra_family
from . import deterministic_semantics as ds
from . import gate_policy as _gp
from . import partition_templates as _pt
from . import public_rules as pr

_NEGATIVE_HELPER_RE = re.compile(
    r"(?:^|_)(?:raises?|assert_raises|assertRaises|assertRaisesRegex|"
    r"expect_raises|expect_error|should_raise|rejects?|must_fail|fails?)(?:_|$)|"
    r"\b(?:raises|assert_raises|assertRaises|expect_raises|expect_error|"
    r"should_raise)\b", re.I)

def _issue(test: str, rule: str, message: str, obligation_id: str,
           family: str, *, hard_blocking: bool | None = None) -> dict:
    out = {"test": test, "rule": rule, "message": message,
           "obligation_id": obligation_id, "family": family,
           "severity": "coverage"}
    if hard_blocking is not None:
        out["hard_blocking"] = bool(hard_blocking)
    return out

def _sig_params(entry: dict) -> list[dict]:
    sig = str(entry.get("signature") or "").strip()
    if not sig:
        return []
    try:
        return list(ce.signature_info(sig).get("params") or [])
    except (ValueError, TypeError, KeyError):
        return []

def _leaf_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _extract_exc_names(node: ast.AST | None) -> list[str]:
    if node is None:
        return []
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in node.elts:
            out.extend(_extract_exc_names(elt))
        return out
    return []


_GENERIC_EXCEPTIONS = {
    "Exception", "BaseException", "ValueError", "TypeError", "LookupError",
    "KeyError", "IndexError", "RuntimeError", "AssertionError",
}
_BARE_EXCEPTION = "<bare>"


def _documented_exceptions(entry: dict) -> set[str]:
    out: set[str] = set()
    try:
        for parsed in ce.parse_raises_list(entry.get("raises") or []):
            for name in parsed.get("names") or []:
                if name:
                    out.add(str(name))
    except (TypeError, ValueError, KeyError):
        pass
    return out


def _exception_context(call: ast.Call, parent_map: dict,
                       documented: set[str] | None = None
                       ) -> tuple[bool, set[str]]:
    cur = call
    names: set[str] = set()
    negative = False
    documented = documented or set()
    while cur in parent_map:
        parent = parent_map[cur]
        if isinstance(parent, ast.With):
            for item in parent.items:
                expr = item.context_expr
                if isinstance(expr, ast.Call):
                    leaf = _leaf_name(expr.func)
                    if _NEGATIVE_HELPER_RE.search(leaf):
                        negative = True
                        if expr.args:
                            names.update(_extract_exc_names(expr.args[0]))
        elif isinstance(parent, ast.Try):
            if any(cur is b for b in parent.body) and parent.handlers:
                handler_names: set[str] = set()
                has_bare = False
                for handler in parent.handlers:
                    if handler.type is None:
                        has_bare = True
                    handler_names.update(_extract_exc_names(handler.type))
                if has_bare:
                    handler_names.add(_BARE_EXCEPTION)
                # Treat a try body as a negative context only when its
                # handler catches a documented validation exception (or a
                # generic catch-all/bare handler), not arbitrary control flow.
                if has_bare or not handler_names or (
                        handler_names & (documented | _GENERIC_EXCEPTIONS)):
                    negative = True
                    names.update(handler_names)
        elif isinstance(parent, ast.Call):
            if _NEGATIVE_HELPER_RE.search(_leaf_name(parent.func)):
                negative = True
        elif isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
            break
        cur = parent
    return negative, names


def _local_bound_names(fn: ast.AST) -> set[str]:
    out: set[str] = set()
    args = getattr(fn, "args", None)
    if args is not None:
        for a in (list(getattr(args, "posonlyargs", []))
                  + list(args.args) + list(args.kwonlyargs)):
            out.add(a.arg)
        if args.vararg:
            out.add(args.vararg.arg)
        if args.kwarg:
            out.add(args.kwarg.arg)
    for node in ast.walk(fn):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)) and node is not fn:
            out.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                out.update(ds._target_names(target))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            out.update(ds._target_names(node.target))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            out.update(ds._target_names(node.target))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    out.update(ds._target_names(item.optional_vars))
        elif isinstance(node, ast.NamedExpr):
            out.update(ds._target_names(node.target))
    return out


def _class_method_entry(contract: object, class_symbol: str,
                        attr: str) -> dict | None:
    if not isinstance(contract, dict):
        return None
    method_symbol = f"{class_symbol}.{attr}"
    for entry in contract.get("exports") or []:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("symbol") or "") == method_symbol:
            return entry
    return None


def _instance_class_map(fn: ast.AST, mapping: dict[str, dict],
                        module_aliases: dict[str, str],
                        contract: object) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in ast.walk(fn):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or not isinstance(node.value, ast.Call):
            continue
        entry = ds._call_entry(node.value, mapping, module_aliases, contract)
        if entry is None:
            continue
        if str(entry.get("kind") or "").lower() in ("class", "protocol"):
            out[target.id] = str(entry.get("symbol") or "")
    return out


def _lambda_default_bindings(call: ast.Call, parent_map: dict,
                             env: dict) -> dict:
    """Resolve enclosing lambda default arguments from the current row env."""
    out: dict = dict(env)
    cur: ast.AST = call
    while cur in parent_map:
        parent = parent_map[cur]
        if isinstance(parent, ast.Lambda):
            args = parent.args
            pos = list(getattr(args, "posonlyargs", [])) + list(args.args)
            defaults = list(args.defaults)
            start = len(pos) - len(defaults)
            for idx, default in enumerate(defaults):
                target = pos[start + idx]
                val, ok = ds._resolve_expr(default, env)
                if ok:
                    out[target.arg] = val
            # A lambda body sees both its defaults and enclosing bindings.
            for k, v in env.items():
                out.setdefault(k, v)
        elif isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
            break
        cur = parent
    return out


def _iterable_values(node: ast.AST, assigned: dict[str, object]) -> list | None:
    if isinstance(node, ast.Name) and node.id in assigned:
        val = assigned[node.id]
        if isinstance(val, (list, tuple)):
            return list(val)
        return None
    if isinstance(node, (ast.List, ast.Tuple)):
        if len(node.elts) > _EVAL_MAX_ITEMS:
            return None
        vals: list = []
        for elt in node.elts:
            val, ok = _safe_eval(elt)
            if not ok:
                return None
            vals.append(val)
        return vals
    if isinstance(node, ast.Set):
        if len(node.elts) > _EVAL_MAX_ITEMS:
            return None
        vals = []
        for elt in node.elts:
            val, ok = _safe_eval(elt)
            if not ok:
                return None
            vals.append(val)
        return vals or None
    return None


def _case_loop_env_map(fn: ast.AST) -> dict[int, list[dict]]:
    assigned: dict[str, object] = {}
    loop_envs: dict[int, list[dict]] = {}

    def scan(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                    and isinstance(stmt.targets[0], ast.Name):
                value, ok = _safe_eval(stmt.value)
                if ok and isinstance(value, (list, tuple, dict, set)):
                    assigned[stmt.targets[0].id] = value
                else:
                    assigned.pop(stmt.targets[0].id, None)
            elif isinstance(stmt, ast.AnnAssign) \
                    and isinstance(stmt.target, ast.Name) \
                    and stmt.value is not None:
                value, ok = _safe_eval(stmt.value)
                if ok and isinstance(value, (list, tuple, dict, set)):
                    assigned[stmt.target.id] = value
                else:
                    assigned.pop(stmt.target.id, None)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                target_names = ds._target_names(stmt.target)
                if not target_names:
                    continue
                values = _iterable_values(stmt.iter, assigned)
                if not values:
                    continue
                has_control = any(
                    isinstance(n, (ast.If, ast.Continue, ast.Break,
                                   ast.Return)) for n in ast.walk(stmt))
                if has_control:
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
            else:
                nested = getattr(stmt, "body", None)
                if isinstance(nested, list):
                    scan(nested)

    def scan_all(stmts: list[ast.stmt]) -> None:
        scan(stmts)

    if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        scan_all(list(fn.body))
    return loop_envs


def _helper_param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    args = fn.args
    pos = list(getattr(args, "posonlyargs", [])) + list(args.args)
    return [a.arg for a in pos]


def _resolve_callable_entry(expr: ast.AST, mapping: dict[str, dict],
                            module_alias: dict[str, str],
                            instances: dict[str, str],
                            contract: object) -> dict | None:
    if isinstance(expr, ast.Name):
        entry = mapping.get(expr.id)
        if entry is not None:
            return entry
        return None
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        if expr.value.id in instances:
            entry = _class_method_entry(
                contract, instances[expr.value.id], expr.attr)
            if entry is not None:
                return entry
        fake_call = ast.Call(func=expr, args=[], keywords=[])
        return ds._call_entry(fake_call, mapping, module_alias, contract)
    if isinstance(expr, ast.Call):
        return ds._call_entry(expr, mapping, module_alias, contract)
    return None


def _literal_assignments(node: ast.AST, *, module_only: bool = False
                         ) -> dict[str, object]:
    """Collect unambiguous literal local/module assignments (scalars included)."""
    out: dict[str, object] = {}
    seen_counts: dict[str, int] = {}
    nodes = (node.body if module_only and isinstance(node, ast.Module)
             else list(ast.walk(node)))
    for sub in nodes:
        targets: list[ast.AST] = []
        value = None
        if isinstance(sub, ast.Assign):
            targets = list(sub.targets)
            value = sub.value
        elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
            targets = [sub.target]
            value = sub.value
        else:
            continue
        if value is None:
            continue
        val, ok = _safe_eval(value)
        for target in targets:
            for name in ds._target_names(target):
                seen_counts[name] = seen_counts.get(name, 0) + 1
                if ok:
                    out[name] = val
    return {k: v for k, v in out.items() if seen_counts.get(k) == 1}


def _test_functions(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                funcs.append(node)
        elif isinstance(node, ast.ClassDef):
            bases = [b.attr if isinstance(b, ast.Attribute) else
                     (b.id if isinstance(b, ast.Name) else "")
                     for b in node.bases]
            is_test_class = node.name.startswith("Test") or any(
                b.endswith("TestCase") for b in bases)
            if is_test_class:
                funcs.extend(
                    m for m in node.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and m.name.startswith("test_"))
    return funcs

def _collect_observations(tests: list[dict], contract: object) -> list[dict]:
    observations: list[dict] = []
    for test in tests or []:
        if not isinstance(test, dict):
            continue
        test_name = str(test.get("name") or "test")
        code = str(test.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        module_literals = _literal_assignments(tree, module_only=True)
        all_funcs = _test_functions(tree)
        funcs = all_funcs
        # Include nested local helpers (e.g. decorated _check helpers defined
        # inside a test function) so observations inside them are not missed.
        by_func_name: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and not node.name.startswith("test_"):
                by_func_name.setdefault(node.name, node)
        for fn in all_funcs:
            by_func_name.setdefault(fn.name, fn)
        parent_map = ds._parents(tree)
        seen_calls: set[tuple] = set()

        def scan_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef,
                    envs: list[dict], *,
                    outer_mapping: dict[str, dict] | None = None,
                    outer_aliases: dict[str, str] | None = None,
                    outer_instances: dict[str, str] | None = None,
                    callable_entries: dict[str, dict] | None = None,
                    vararg_nodes: dict[str, list[ast.AST]] | None = None,
                    active_helpers: tuple[str, ...] = ()) -> None:
            mapping, module_alias = ds._import_map(tree, contract, fn)
            if outer_mapping:
                merged_mapping = dict(outer_mapping)
                merged_mapping.update(mapping)
                mapping = merged_mapping
            if outer_aliases:
                merged_aliases = dict(outer_aliases)
                merged_aliases.update(module_alias)
                module_alias = merged_aliases
            instances = _instance_class_map(fn, mapping, module_alias, contract)
            if outer_instances:
                merged_inst = dict(outer_instances)
                merged_inst.update(instances)
                instances = merged_inst
            callable_entries = dict(callable_entries or {})
            vararg_nodes = dict(vararg_nodes or {})
            if not mapping and not module_alias and not instances \
                    and not callable_entries:
                return
            local_bound = _local_bound_names(fn)
            local_literals = _literal_assignments(fn)
            param_envs = envs or ds._parametrize_envs(
                fn, module_literals) or [{}]
            param_envs = [{**module_literals, **local_literals, **env}
                          for env in param_envs]
            loop_env = _case_loop_env_map(fn)
            for call in ast.walk(fn):
                if not isinstance(call, ast.Call):
                    continue
                skip = False
                cur = call
                while cur in parent_map:
                    cur = parent_map[cur]
                    if cur is fn:
                        break
                    if isinstance(cur, (ast.FunctionDef,
                                        ast.AsyncFunctionDef,
                                        ast.ClassDef)):
                        skip = True
                        break
                if skip:
                    continue
                # Recurse into local helper calls with argument bindings so
                # validation helpers (try/except wrappers, nested _check_*
                # helpers) yield observations.
                hname = _leaf_name(call.func)
                helper = by_func_name.get(hname)
                if helper is not None and hname not in active_helpers \
                        and hname not in callable_entries \
                        and hname not in vararg_nodes \
                        and not isinstance(call.func, ast.Attribute):
                    hpos = _helper_param_names(helper)
                    hvararg = helper.args.vararg.arg \
                        if helper.args.vararg is not None else ""
                    hkwarg = helper.args.kwarg.arg \
                        if helper.args.kwarg is not None else ""
                    call_envs = ds._envs_for_call(
                        call, fn, parent_map, param_envs, loop_env)
                    for env in call_envs or [{}]:
                        helper_callables: dict[str, dict] = {}
                        helper_varargs: dict[str, list[ast.AST]] = {}
                        helper_instances: dict[str, str] = {}
                        henv: dict = {}
                        for idx, arg in enumerate(call.args):
                            if isinstance(arg, ast.Starred):
                                continue
                            if idx < len(hpos):
                                pname = hpos[idx]
                                val, ok = ds._resolve_expr(arg, env)
                                if ok:
                                    henv[pname] = val
                                    continue
                                entry = _resolve_callable_entry(
                                    arg, mapping, module_alias, instances,
                                    contract)
                                if entry is not None:
                                    helper_callables[pname] = entry
                                elif isinstance(arg, ast.Name) \
                                        and arg.id in instances:
                                    helper_instances[pname] = \
                                        instances[arg.id]
                            elif hvararg:
                                if isinstance(arg, ast.Name) and arg.id in env:
                                    val, ok = ds._resolve_expr(arg, env)
                                    helper_varargs.setdefault(
                                        hvararg, []).append(
                                            ast.Constant(value=val)
                                            if ok else arg)
                                else:
                                    helper_varargs.setdefault(
                                        hvararg, []).append(arg)
                        for kw in call.keywords:
                            if kw.arg is None:
                                continue
                            val, ok = ds._resolve_expr(kw.value, env)
                            if ok:
                                henv[kw.arg] = val
                            elif kw.arg in hpos:
                                entry = _resolve_callable_entry(
                                    kw.value, mapping, module_alias,
                                    instances, contract)
                                if entry is not None:
                                    helper_callables[kw.arg] = entry
                        # Defaults for helper parameters.
                        hdefaults = list(helper.args.defaults)
                        for pname, default in zip(
                                hpos[len(hpos) - len(hdefaults):], hdefaults):
                            if pname not in henv:
                                try:
                                    henv[pname] = ast.literal_eval(default)
                                except (ValueError, SyntaxError, TypeError):
                                    pass
                        merged_helper_instances = dict(instances)
                        merged_helper_instances.update(helper_instances)
                        scan_fn(
                            helper, [henv],
                            outer_mapping=mapping,
                            outer_aliases=module_alias,
                            outer_instances=merged_helper_instances,
                            callable_entries=helper_callables,
                            vararg_nodes=helper_varargs,
                            active_helpers=active_helpers + (hname,))
                    continue
                if isinstance(call.func, ast.Name) \
                        and call.func.id in local_bound \
                        and call.func.id not in callable_entries \
                        and call.func.id not in vararg_nodes:
                    continue
                # Expand *args for wrapper helpers (fn(*args)).
                call_args = list(call.args)
                expanded_args: list[ast.AST] = []
                for arg in call_args:
                    if isinstance(arg, ast.Starred) \
                            and isinstance(arg.value, ast.Name) \
                            and arg.value.id in vararg_nodes:
                        expanded_args.extend(vararg_nodes[arg.value.id])
                    else:
                        expanded_args.append(arg)
                entry = None
                func = call.func
                if isinstance(func, ast.Name) \
                        and func.id in callable_entries:
                    entry = callable_entries[func.id]
                if entry is None and isinstance(func, ast.Attribute) \
                        and isinstance(func.value, ast.Name) \
                        and func.value.id in instances:
                    entry = _class_method_entry(
                        contract, instances[func.value.id], func.attr)
                if entry is None:
                    entry = ds._call_entry(
                        call, mapping, module_alias, contract)
                if entry is None:
                    continue
                symbol = f"{entry.get('module')}:{entry.get('symbol')}"
                negative, exceptions = _exception_context(
                    call, parent_map, _documented_exceptions(entry))
                params = _sig_params(entry)
                defaults = {
                    str(p.get("name")) for p in params
                    if p.get("kind") in ("positional", "positional-only",
                                         "keyword-only")
                    and p.get("default") is not None}
                call_loop_envs = ds._envs_for_call(
                    call, fn, parent_map, param_envs, loop_env)
                all_envs = envs if outer_mapping is not None else call_loop_envs
                if not all_envs:
                    all_envs = call_loop_envs
                for env in all_envs:
                    local_env = _lambda_default_bindings(
                        call, parent_map, env)
                    bound = ds._bind_values(
                        entry, expanded_args, call.keywords, local_env)
                    values = {str(k): v for k, (v, ok) in bound.items() if ok}
                    omitted = defaults - set(bound)
                    for sp in params:
                        name = str(sp.get("name"))
                        if name in bound or sp.get("default") is None:
                            continue
                        try:
                            values[name] = ast.literal_eval(
                                str(sp.get("default")))
                        except (ValueError, SyntaxError, TypeError):
                            pass
                    key = (test_name, symbol, repr(sorted(values.items(),
                                                       key=lambda kv: kv[0])),
                           repr(sorted(omitted)), bool(negative))
                    if key in seen_calls:
                        continue
                    seen_calls.add(key)
                    observations.append({
                        "test": test_name, "symbol": symbol,
                        "param_values": values, "omitted": omitted,
                        "negative": negative, "exceptions": exceptions,
                        "entry": entry, "env": dict(env), "code": code,
                    })

        for fn in funcs:
            scan_fn(fn, [])
    return observations

def _find(observations: list[dict], symbol: str, param: str, pred,
          *, negative: bool | None = None) -> bool:
    for obs in observations:
        if obs["symbol"] != symbol:
            continue
        if negative is not None and bool(obs["negative"]) != negative:
            continue
        if param not in obs["param_values"]:
            continue
        try:
            if pred(obs["param_values"][param], obs):
                return True
        except (TypeError, ValueError, KeyError, OverflowError,
                RecursionError):
            continue
    return False


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _has_non_ascii_digit(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return any(ch.isdigit() and not ("0" <= ch <= "9") for ch in value)


def _iterable_kind_invalid(value: object, *, accept_tuple: bool) -> bool:
    if isinstance(value, dict):
        return True
    if isinstance(value, set):
        return True
    if isinstance(value, str):
        return True
    if not accept_tuple and isinstance(value, tuple):
        return True
    return False


def _has_pair_arity_invalid(value: object) -> bool:
    if not isinstance(value, (list, tuple)):
        return False
    if not value:
        return False
    # A list/tuple that itself looks like a pair of scalars is valid input;
    # only nested pair elements with wrong arity count.
    nested = [x for x in value if isinstance(x, (list, tuple))]
    return any(len(x) != 2 for x in nested)


def _has_pair_element_type_invalid(value: object,
                                   element_type: str) -> bool:
    if not isinstance(value, (list, tuple)):
        return False
    nested = [x for x in value if isinstance(x, (list, tuple))]
    if not nested:
        return False

    def right(item: object) -> bool:
        if element_type == "str":
            return isinstance(item, str)
        if element_type == "int":
            return isinstance(item, int) and not isinstance(item, bool)
        if element_type == "float":
            return isinstance(item, (int, float)) and not isinstance(item, bool)
        if element_type == "bool":
            return isinstance(item, bool)
        return False

    return any(not right(item) for row in nested for item in row)


def _has_empty_row(value: object) -> bool:
    if not isinstance(value, (list, tuple)) or not value:
        return False
    rows = [x for x in value if isinstance(x, (list, tuple))]
    # Require all rows empty so an unequal-row check cannot mask the empty-row
    # behavior being distinguished.
    return len(rows) == len(value) and all(len(x) == 0 for x in rows)


def _has_ragged(value: object) -> bool:
    if not isinstance(value, (list, tuple)):
        return False
    lens = {len(x) for x in value if isinstance(x, (list, tuple))}
    return len(lens) > 1


def _row_matches_type(row: object, row_types: list[str]) -> bool:
    expected = set(row_types or ["list"])
    if "list" in expected and isinstance(row, list):
        return True
    if "tuple" in expected and isinstance(row, tuple):
        return True
    return False


def _has_row_type_invalid(value: object,
                          row_types: list[str] | None = None) -> bool:
    if not isinstance(value, (list, tuple)) or not value:
        return False
    expected = list(row_types or ["list"])
    # Require an invalid sequence-like row type with equal row lengths so
    # ragged/short-circuit checks cannot mask the type rule.
    if not any(not _row_matches_type(x, expected) for x in value):
        return False
    if not any(not _row_matches_type(x, expected) for x in value):
        return False
    row_like = (list, tuple, str, bytes, dict, set)
    lens: set[int] = set()
    for x in value:
        if isinstance(x, row_like):
            try:
                lens.add(len(x))
            except TypeError:
                return True
    return len(lens) <= 1


def _string_charset(observations: list[dict], symbol: str,
                    param: str) -> set[str]:
    chars: set[str] = set()
    for obs in observations:
        if obs["symbol"] != symbol or obs["negative"]:
            continue
        value = obs["param_values"].get(param)
        if isinstance(value, str) and value:
            chars.update(value)
    return chars


def _default_decisive_ok(observations: list[dict], symbol: str, param: str,
                         formula: str, default_val: object) -> bool | None:
    """Return True/False when formula is evaluable, None when unsupported."""
    if not formula:
        return None
    if not re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(param)}(?![A-Za-z0-9_])",
            formula):
        return None
    alternatives: list[object] = []
    if isinstance(default_val, bool):
        alternatives = [not default_val]
    elif isinstance(default_val, (int, float)) and not isinstance(
            default_val, bool):
        alternatives = [default_val + 1, default_val + 10, default_val - 1,
                        default_val * 2]
    elif isinstance(default_val, str):
        alternatives = [default_val + "x", default_val + "_alt", "",
                       "x" + default_val]
    if not alternatives:
        return None
    evaluable = False
    for obs in observations:
        if obs["symbol"] != symbol or param not in obs["omitted"]:
            continue
        if obs["negative"]:
            continue
        entry = obs["entry"]
        sig_params = _sig_params(entry)
        if not sig_params:
            return None
        base_env: dict = {}
        ok = True
        for p in sig_params:
            kind = p.get("kind")
            if kind not in ("positional", "positional-only", "keyword-only"):
                continue
            name = str(p.get("name"))
            if name in obs["param_values"]:
                val = obs["param_values"][name]
            elif p.get("default") is not None:
                try:
                    val = ast.literal_eval(str(p.get("default")))
                except (ValueError, SyntaxError, TypeError):
                    if name == param:
                        ok = False
                        break
                    continue
            else:
                ok = False
                break
            base_env[name] = val
        if not ok:
            continue
        actual, err_a = pr.evaluate_formula(formula, base_env)
        if err_a:
            continue
        evaluable = True
        for alt in alternatives:
            alt_env = dict(base_env)
            alt_env[param] = alt
            alt_val, err_b = pr.evaluate_formula(formula, alt_env)
            if err_b:
                continue
            if type(actual) is not type(alt_val) or actual != alt_val:
                return True
    return False if evaluable else None

def _check_family(family: dict, obs: list[dict], obligation: dict,
                  tests: object = None, contract: object = None
                  ) -> str | None:
    """Return a missing-requirement detail string, or None if satisfied/skip."""
    fam = str(family.get("family") or "")
    symbol = obligation.get("symbol") or ""
    param = str(family.get("param") or obligation.get("parameter") or "")
    if fam == "default_omitted":
        ok = any(o["symbol"] == symbol and param in o["omitted"]
                 and not o["negative"] for o in obs)
        return None if ok else (
            f"add a positive call to {symbol.split(':')[-1]} omitting "
            f"{param}")
    if fam == "default_decisive":
        default_val = family.get("default")
        formula = str(family.get("formula") or "")
        result = _default_decisive_ok(obs, symbol, param, formula,
                                      default_val)
        if result is None:
            return None  # cannot evaluate safely; do not guess
        return None if result else (
            f"include a call omitting {param} with an input where the "
            f"default affects the result (use a boundary/floor input)")
    if fam == "invalid_bool":
        ok = _find(obs, symbol, param,
                   lambda v, _o: isinstance(v, bool), negative=True)
        return None if ok else (
            f"add a negative case passing bool for {param}")
    if fam == "invalid_type":
        ptype = family.get("type")
        if ptype in ("int", "float"):
            def wrong(v, _o):
                if isinstance(v, bool):
                    return True
                if ptype == "int":
                    return not isinstance(v, int)
                return not isinstance(v, (int, float))
        elif ptype == "str":
            def wrong(v, _o):
                return not isinstance(v, str)
        else:
            return None
        ok = _find(obs, symbol, param, wrong, negative=True)
        return None if ok else (
            f"add a negative wrong-type case for {param}")
    if fam in ("below_lower", "above_upper", "valid_lower", "valid_upper"):
        bound = float(family.get("bound"))
        inclusive = bool(family.get("inclusive"))
        if fam == "below_lower":
            pred = lambda v, _o: _is_number(v) and (
                v < bound if inclusive else v <= bound)
            neg = True
        elif fam == "above_upper":
            pred = lambda v, _o: _is_number(v) and (
                v > bound if inclusive else v >= bound)
            neg = True
        elif fam == "valid_lower":
            target = bound if inclusive else bound + 1
            pred = lambda v, _o: _is_number(v) and float(v) == target
            neg = False
        else:
            target = bound if inclusive else bound - 1
            pred = lambda v, _o: _is_number(v) and float(v) == target
            neg = False
        ok = _find(obs, symbol, param, pred, negative=neg)
        return None if ok else (
            f"add {'negative' if neg else 'positive'} boundary case for "
            f"{param} around {bound:g}")
    if fam == "non_ascii_digit":
        ok = _find(obs, symbol, param, lambda v, _o: _has_non_ascii_digit(v),
                   negative=True)
        return None if ok else (
            f"add a non-ASCII Unicode digit negative case for {param}")
    if fam == "non_empty_str":
        ok = _find(obs, symbol, param, lambda v, _o: v == "", negative=True)
        return None if ok else f"add an empty-string negative case for {param}"
    if fam == "disallowed_charset_chars":
        ok = _find(
            obs, symbol, param,
            lambda v, _o: isinstance(v, str) and any(
                not ch.isalnum() and not ch.isspace() for ch in v),
            negative=True)
        return None if ok else (
            f"add a negative case with disallowed punctuation characters "
            f"for {param}")
    if fam == "exact_length_boundary":
        length = int(family.get("length") or 0)
        if length <= 0:
            return None
        allowed = _string_charset(obs, symbol, param)

        def plausible(v, _o, target_len):
            if not isinstance(v, str) or len(v) != target_len:
                return False
            if not v.strip() or v.strip() != v:
                return False
            return True

        low = _find(obs, symbol, param,
                    lambda v, o: plausible(v, o, length - 1),
                    negative=True)
        high = _find(obs, symbol, param,
                     lambda v, o: plausible(v, o, length + 1),
                     negative=True)
        if low and high:
            return None
        missing = []
        if not low:
            missing.append(str(length - 1))
        if not high:
            missing.append(str(length + 1))
        return (f"add negative string case(s) of length "
                f"{'/'.join(missing)} around exact length {length} for {param}")
    if fam == "above_length":
        length = int(family.get("length") or 0)
        ok = _find(obs, symbol, param,
                   lambda v, _o: isinstance(v, str) and len(v) > length,
                   negative=True)
        return None if ok else (
            f"add a negative string longer than {length} chars for {param}")
    if fam == "whitespace_invalid":
        ok = _find(obs, symbol, param,
                   lambda v, _o: isinstance(v, str) and v != "" and \
                       v.strip() != v, negative=True)
        return None if ok else (
            f"add leading/trailing whitespace negative case for {param}")
    if fam == "leading_zero_invalid":
        ok = _find(obs, symbol, param,
                   lambda v, _o: _extra_family.has_leading_zero(
                       v, family.get("component_rule")), negative=True)
        return None if ok else (
            f"add a leading-zero invalid case for {param}")
    if fam == "outer_container_invalid":
        outer = str(family.get("outer") or "list")
        accept_tuple = bool(family.get("accept_tuple"))
        row_types = list(family.get("row_types") or [])
        if not accept_tuple:
            # Require a tuple specifically whose elements would otherwise be
            # valid rows; an arbitrary tuple like (1, 2) still fails row
            # validation and does not distinguish tuple acceptance.
            if row_types == ["list"]:
                def equivalent_tuple(v, _o):
                    return (isinstance(v, tuple) and bool(v)
                            and all(isinstance(x, list) for x in v))
            else:
                def equivalent_tuple(v, _o):
                    return (isinstance(v, tuple) and bool(v)
                            and all(isinstance(x, (list, tuple))
                                    for x in v))
            ok = _find(obs, symbol, param, equivalent_tuple, negative=True)
        else:
            ok = _find(obs, symbol, param,
                       lambda v, _o: not isinstance(v, (list, tuple)),
                       negative=True)
        return None if ok else (
            f"add a tuple outer-container negative case with valid rows for "
            f"{param}")
    if fam == "pair_arity_invalid":
        ok = _find(obs, symbol, param, lambda v, _o: _has_pair_arity_invalid(v),
                   negative=True)
        return None if ok else (
            f"add a wrong element-arity (length != 2) negative case for {param}")
    if fam == "pair_element_type_invalid":
        etype = str(family.get("element_type") or "")
        ok = _find(
            obs, symbol, param,
            lambda v, _o: _has_pair_element_type_invalid(v, etype),
            negative=True)
        return None if ok else (
            f"add a pair containing a non-{etype} element negative case for "
            f"{param}")
    if fam == "iterable_kind_invalid":
        ok = _find(obs, symbol, param,
                   lambda v, _o: _iterable_kind_invalid(v, accept_tuple=True),
                   negative=True)
        return None if ok else (
            f"add a dict/set/generator/string negative container case for "
            f"{param}")
    if fam == "empty_row_invalid":
        ok = _find(obs, symbol, param, lambda v, _o: _has_empty_row(v),
                   negative=True)
        return None if ok else f"add an empty-row negative case for {param}"
    if fam == "ragged_rows_invalid":
        ok = _find(obs, symbol, param, lambda v, _o: _has_ragged(v),
                   negative=True)
        return None if ok else f"add an unequal-length row negative case for {param}"
    if fam == "row_type_invalid":
        row_types = list(family.get("row_types") or [])
        ok = _find(obs, symbol, param,
                   lambda v, _o: _has_row_type_invalid(v, row_types),
                   negative=True)
        expected = "/".join(row_types) or "list"
        return None if ok else (
            f"add an invalid-row-type string/tuple-row negative case with "
            f"equal row lengths for {param}; expected row type {expected}")
    if fam == "negative_exception":
        exc = str(family.get("exception") or "")
        for o in obs:
            if o["symbol"] != symbol or not o["negative"]:
                continue
            if exc and exc in o["exceptions"]:
                return None
        return (f"add a negative case expecting {exc or 'the documented '
                'exception'}")
    if str(family.get("partition_family") or "") or fam.startswith(
            "partition:"):
        if tests is not None or contract is not None:
            return _pt.check_partition_family(
                family, obs, obligation, tests=tests, contract=contract)
        return None
    handled, detail = _extra_family.check_extra_family(
        fam, obs, obligation, symbol, param)
    return detail if handled else None


def _syntax_blocking(tests: list[dict]) -> list[dict]:
    """Emit one parse/syntax diagnostic per syntactically invalid test."""
    out: list[dict] = []
    for test in tests or []:
        if not isinstance(test, dict):
            continue
        name = str(test.get("name") or "test")
        code = str(test.get("code") or "")
        try:
            ast.parse(code)
        except SyntaxError as exc:
            detail = str(exc.msg or "invalid syntax")
            out.append(_issue(
                name, "syntax_error",
                f"test code is not parseable Python: {detail}",
                "", "syntax_error", hard_blocking=True))
            out[-1]["severity"] = "blocking"
            out[-1]["line"] = getattr(exc, "lineno", None) or 0
    return out


def case_coverage_problems(tests: list[dict], contract: object,
                           invariant: dict | None = None,
                           invariants: object = None,
                           features: dict | None = None) -> dict:
    """Validate public case-family coverage for generated tests."""
    syntax = _syntax_blocking(tests)
    if syntax:
        return {
            "ok": False,
            "blocking": syntax,
            "warnings": [],
            "obligations": [],
            "coverage": {"total": 0, "satisfied": 0, "missing": 0},
        }
    invs: list[dict] = []
    if isinstance(invariants, (list, tuple)):
        invs.extend(i for i in invariants if isinstance(i, dict))
    if isinstance(invariant, dict) and invariant not in invs:
        invs.append(invariant)
    if not invs and isinstance(contract, dict):
        # No invariant supplied: render contract-derived obligations by using
        # an empty synthetic invariant statement.
        invs = [{"id": "I1", "statement": "", "target": "", "covers": []}]
    part_disabled = isinstance(features, dict) and (
        features.get("case_partition_obligations") is False or any(
            features.get(key) is False for key in (
                "partition_coverage", "partition_templates", "partition")))
    obligations: list[dict] = []
    seen: set[str] = set()
    for inv in invs:
        for ob in co.derive_case_obligations(contract, inv):
            if part_disabled and str(ob.get("kind") or "") == "partition":
                continue
            if ob["id"] not in seen:
                seen.add(ob["id"])
                obligations.append(ob)
            if len(obligations) >= co.MAX_OBLIGATIONS:
                break
    if not obligations:
        return {"ok": True, "blocking": [], "warnings": [],
                "obligations": [], "coverage": {"satisfied": 0, "missing": 0}}
    observations = _collect_observations(tests, contract)
    blocking: list[dict] = []
    warnings: list[dict] = []
    satisfied = 0
    for ob in obligations:
        missing: list[str] = []
        for family in ob.get("families") or []:
            if not isinstance(family, dict):
                continue
            detail = _check_family(family, observations, ob,
                                   tests=tests, contract=contract)
            if detail:
                missing.append(detail)
        if not missing:
            satisfied += 1
            continue
        test_name = ""
        # Prefer the first test that references the obligation symbol.
        leaf = str(ob.get("symbol") or "").split(":")[-1].split(".")[-1]
        for test in tests or []:
            if isinstance(test, dict) and leaf and leaf in str(
                    test.get("code") or ""):
                test_name = str(test.get("name") or "")
                break
        issue_list = warnings if ob.get("severity") == "warning" else blocking
        hard_blocking = _gp.is_hard_blocker(ob)
        missing_families: list[str] = []
        for family in ob.get("families") or []:
            if not isinstance(family, dict):
                continue
            detail = _check_family(family, observations, ob,
                                   tests=tests, contract=contract)
            if detail:
                missing_families.append(str(family.get("family") or ""))
        rule = ("case_obligation_warning"
                if ob.get("severity") == "warning"
                else "missing_case_obligation")
        issue_list.append(_issue(
            test_name, rule,
            f"{ob.get('id')}: " + "; ".join(missing),
            str(ob.get("id") or ""),
            ",".join(missing_families), hard_blocking=hard_blocking))
    seen_issues: set[tuple] = set()
    unique_block: list[dict] = []
    unique_warn: list[dict] = []
    for target, bucket in ((blocking, unique_block), (warnings, unique_warn)):
        for item in target:
            key = (item.get("test"), item.get("rule"), item.get("message"))
            if key in seen_issues:
                continue
            seen_issues.add(key)
            bucket.append(item)
    branch_issues = bi.branch_mapping_problems(obligations, tests)
    by_id = {str(ob.get("id") or ""): ob for ob in obligations
             if isinstance(ob, dict)}
    for item in branch_issues:
        if isinstance(item, dict):
            ob = by_id.get(str(item.get("obligation_id") or ""))
            item["hard_blocking"] = (
                _gp.is_hard_blocker(ob) if isinstance(ob, dict) else False)
    unique_block.extend(branch_issues)
    return {
        "ok": not unique_block,
        "blocking": unique_block,
        "warnings": unique_warn,
        "obligations": obligations,
        "coverage": {
            "total": len(obligations),
            "satisfied": satisfied,
            "missing": len(obligations) - satisfied,
        },
    }
