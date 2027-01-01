"""Shared bounded static observations of contract calls in generated tests.

Resolves contract callees through the existing deterministic-semantics and
case-coverage AST helpers (imports, aliases, instances, parametrize rows, and
literal loops) and emits one ``CallObservation`` per concrete call/row.  The
resolver is static and conservative: unresolved/dynamic arguments are exposed
as flags rather than guessed, nested helper calls are followed with bounded
depth/call caps, and metadata ``covers``/``intent`` claims are copied as
untrusted metadata (never evidence of execution).
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

from . import case_coverage as cc
from . import deterministic_semantics as ds

MAX_TESTS = 400
MAX_CALLS_PER_TEST = 240
MAX_ROWS_PER_CALL = 240
MAX_OBSERVATIONS = 6000
MAX_HELPER_DEPTH = 4
MAX_ASSERTIONS = 64
MAX_SOURCE_CHARS = 200
MAX_CONTEXT_CHARS = 480
MAX_ITER_ITEMS = 200

_DEFAULT_CAPS = {
    "max_tests": MAX_TESTS,
    "max_calls_per_test": MAX_CALLS_PER_TEST,
    "max_rows_per_call": MAX_ROWS_PER_CALL,
    "max_observations": MAX_OBSERVATIONS,
    "max_helper_depth": MAX_HELPER_DEPTH,
}


def _cap(features: object, key: str, default: int) -> int:
    if isinstance(features, dict):
        value = features.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return default


def _safe(value: object) -> object:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, set):
        return sorted((_safe(v) for v in value), key=repr)
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in sorted(
            value.items(), key=lambda kv: str(kv[0]))}
    return repr(value)


def _covers_of(test: dict) -> tuple[str, ...]:
    raw = test.get("covers")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[str] = []
    for item in raw:
        value = str(item or "").strip()
        if value and value not in out:
            out.append(value)
    return tuple(out)


@dataclass
class CallObservation:
    test: str
    function: str
    symbol: str
    entry: dict
    params: dict = field(default_factory=dict)
    unresolved: tuple[str, ...] = ()
    unresolved_params: tuple[str, ...] = ()
    omitted: tuple[str, ...] = ()
    defaulted: tuple[str, ...] = ()
    concrete: bool = True
    negative: bool = False
    exceptions: tuple[str, ...] = ()
    assertion_lines: tuple[int, ...] = ()
    covers: tuple[str, ...] = ()
    intent: str = ""
    line: int = 0
    end_line: int = 0
    call_source: str = ""
    code_context: str = ""
    row_index: int = 0

    @property
    def raises(self) -> bool:
        return self.negative

    def to_dict(self) -> dict:
        entry = self.entry if isinstance(self.entry, dict) else {}
        return {
            "test": self.test,
            "function": self.function,
            "symbol": self.symbol,
            "module": entry.get("module") or "",
            "entry_symbol": entry.get("symbol") or "",
            "params": _safe(self.params),
            "unresolved": list(self.unresolved),
            "unresolved_params": list(self.unresolved_params),
            "omitted": list(self.omitted),
            "defaulted": list(self.defaulted),
            "concrete": bool(self.concrete),
            "negative": bool(self.negative),
            "raises": bool(self.negative),
            "exceptions": list(self.exceptions),
            "assertion_lines": list(self.assertion_lines),
            "covers": list(self.covers),
            "intent": self.intent,
            "line": int(self.line),
            "end_line": int(self.end_line),
            "call": self.call_source,
            "code_context": self.code_context,
            "row_index": int(self.row_index),
        }


def _call_source(call: ast.Call) -> str:
    try:
        text = ast.unparse(call)
    except (ValueError, TypeError):
        fn = call.func
        text = (fn.id if isinstance(fn, ast.Name) else
                getattr(fn, "attr", "call"))
    return str(text)[:MAX_SOURCE_CHARS]


def _code_context(code: str, line: int) -> str:
    if line <= 0:
        return ""
    lines = code.splitlines()
    if not lines:
        return ""
    start = max(1, line - 1)
    end = min(len(lines), line + 1)
    parts = []
    for idx in range(start, end + 1):
        text = lines[idx - 1].strip()
        if len(text) > 160:
            text = text[:157] + "..."
        parts.append(f"{idx}: {text}")
    return "\n".join(parts)[:MAX_CONTEXT_CHARS]


def _has_call(node: ast.AST, call: ast.AST) -> bool:
    return any(sub is call for sub in ast.walk(node))


def _names_in(node: ast.AST) -> set[str]:
    return {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}


def _result_names(call: ast.AST, parent_map: dict) -> set[str]:
    names: set[str] = set()
    cur: ast.AST = call
    while cur in parent_map:
        parent = parent_map[cur]
        if isinstance(parent, ast.Assign) and _has_call(parent.value, call):
            for target in parent.targets:
                names.update(ds._target_names(target))
        elif isinstance(parent, ast.AnnAssign) \
                and parent.value is not None \
                and _has_call(parent.value, call):
            names.update(ds._target_names(parent.target))
        elif isinstance(parent, ast.NamedExpr) \
                and _has_call(parent.value, call):
            names.update(ds._target_names(parent.target))
        elif isinstance(parent, ast.With):
            for item in parent.items:
                if item.optional_vars is not None \
                        and _has_call(item.context_expr, call):
                    names.update(ds._target_names(item.optional_vars))
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
            break
        cur = parent
    return names


def _linked_assertion_lines(fn: ast.AST, call: ast.Call, parent_map: dict,
                            result_names: set[str],
                            negative: bool) -> tuple[int, ...]:
    lines: set[int] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            if _has_call(node.test, call) or (
                    result_names and (_names_in(node.test) & result_names)):
                lines.add(int(node.lineno))
    cur: ast.AST = call
    while cur in parent_map:
        parent = parent_map[cur]
        if isinstance(parent, ast.With):
            for item in parent.items:
                expr = item.context_expr
                if isinstance(expr, ast.Call) and cc._NEGATIVE_HELPER_RE.search(
                        cc._leaf_name(expr.func)):
                    lines.add(int(parent.lineno))
        if isinstance(parent, ast.Call) and cc._NEGATIVE_HELPER_RE.search(
                cc._leaf_name(parent.func)):
            lines.add(int(parent.lineno))
        if isinstance(parent, ast.Try) and parent.handlers and (
                negative or _has_call(parent, call)):
            if any(_has_call(stmt, call) for stmt in parent.body):
                lines.add(int(parent.lineno))
                for handler in parent.handlers:
                    lines.add(int(handler.lineno))
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
            break
        cur = parent
    return tuple(sorted(lines)[:MAX_ASSERTIONS])


def _helper_bindings(call: ast.Call, helper: ast.AST, env: dict,
                     mapping: dict, module_alias: dict, instances: dict,
                     contract: object) -> tuple[dict, dict, dict, dict]:
    hpos = cc._helper_param_names(helper)
    vararg = helper.args.vararg.arg if helper.args.vararg is not None else ""
    henv: dict = {}
    callables: dict[str, dict] = {}
    varargs: dict[str, list[ast.AST]] = {}
    hinstances: dict[str, str] = {}
    for idx, arg in enumerate(call.args):
        if isinstance(arg, ast.Starred):
            continue
        if idx < len(hpos):
            pname = hpos[idx]
            val, ok = ds._resolve_expr(arg, env)
            if ok:
                henv[pname] = val
                continue
            entry = cc._resolve_callable_entry(
                arg, mapping, module_alias, instances, contract)
            if entry is not None:
                callables[pname] = entry
            elif isinstance(arg, ast.Name) and arg.id in instances:
                hinstances[pname] = instances[arg.id]
        elif vararg:
            if isinstance(arg, ast.Name) and arg.id in env:
                val, ok = ds._resolve_expr(arg, env)
                varargs.setdefault(vararg, []).append(
                    ast.Constant(value=val) if ok else arg)
            else:
                varargs.setdefault(vararg, []).append(arg)
    for kw in call.keywords:
        if kw.arg is None:
            continue
        val, ok = ds._resolve_expr(kw.value, env)
        if ok:
            henv[kw.arg] = val
        elif kw.arg in hpos:
            entry = cc._resolve_callable_entry(
                kw.value, mapping, module_alias, instances, contract)
            if entry is not None:
                callables[kw.arg] = entry
    defaults = list(helper.args.defaults)
    for pname, default in zip(hpos[len(hpos) - len(defaults):], defaults):
        if pname not in henv:
            try:
                henv[pname] = ast.literal_eval(default)
            except (ValueError, SyntaxError, TypeError):
                pass
    return henv, callables, varargs, hinstances


def _expand_call_args(call: ast.Call, vararg_nodes: dict) -> list[ast.AST]:
    out: list[ast.AST] = []
    for arg in call.args:
        if isinstance(arg, ast.Starred) and isinstance(arg.value, ast.Name) \
                and arg.value.id in vararg_nodes:
            values = vararg_nodes[arg.value.id]
            if len(values) <= MAX_ITER_ITEMS:
                out.extend(values)
                continue
        out.append(arg)
    return out


def _safe_const_expr(node: ast.AST, env: dict):
    value, ok = ds._resolve_expr(node, env)
    if ok:
        return value, True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in ("set", "frozenset", "list", "tuple") \
            and len(node.args) <= 1 and not node.keywords:
        if not node.args:
            return {"set": set, "frozenset": frozenset, "list": list,
                    "tuple": tuple}[node.func.id](), True
        inner, ok = _safe_const_expr(node.args[0], env)
        if ok and isinstance(inner, (list, tuple, set, frozenset, str,
                                     dict)):
            try:
                if node.func.id in ("set", "frozenset") and isinstance(
                        inner, dict):
                    inner = list(inner)
                return {"set": set, "frozenset": frozenset, "list": list,
                        "tuple": tuple}[node.func.id](inner), True
            except TypeError:
                return None, False
    return None, False


def _prepare_bind_expr(node: ast.AST, env: dict, bind_env: dict,
                       counter: list[int]) -> ast.AST:
    value, ok = ds._resolve_expr(node, env)
    if ok:
        return node
    value, ok = _safe_const_expr(node, env)
    if not ok:
        return node
    name = f"__obs_{counter[0]}"
    counter[0] += 1
    bind_env[name] = value
    return ast.Name(id=name, ctx=ast.Load())


def _bind_observation(entry: dict, call: ast.Call, args: list[ast.AST],
                      env: dict) -> tuple[dict, list[str], list[str],
                                          list[str]]:
    bind_env = dict(env)
    counter = [0]
    prepared_args = [
        _prepare_bind_expr(arg, env, bind_env, counter) if not isinstance(
            arg, ast.Starred) else arg for arg in args]
    prepared_keywords = []
    for kw in call.keywords:
        if kw.arg is None:
            prepared_keywords.append(kw)
        else:
            prepared_keywords.append(ast.keyword(
                arg=kw.arg, value=_prepare_bind_expr(
                    kw.value, env, bind_env, counter)))
    bound = ds._bind_values(entry, prepared_args, prepared_keywords, bind_env)
    params: dict = {}
    unresolved: list[str] = []
    for name, (value, ok) in bound.items():
        if ok:
            params[str(name)] = value
        else:
            unresolved.append(str(name))
    if any(kw.arg is None for kw in call.keywords):
        unresolved.append("**kwargs")
    if any(isinstance(arg, ast.Starred) for arg in call.args):
        unresolved.append("*args")
    params_sig = cc._sig_params(entry)
    omitted: list[str] = []
    defaulted: list[str] = []
    for sp in params_sig:
        name = str(sp.get("name") or "")
        if not name or name in bound:
            continue
        if sp.get("default") is None:
            continue
        omitted.append(name)
        try:
            params[name] = ast.literal_eval(str(sp.get("default")))
            defaulted.append(name)
        except (ValueError, SyntaxError, TypeError):
            unresolved.append(name)
    unresolved = sorted(set(unresolved))
    return params, unresolved, sorted(omitted), sorted(defaulted)


def _exception_context(call: ast.Call, parent_map: dict,
                       entry: dict) -> tuple[bool, set[str]]:
    negative, names = cc._exception_context(
        call, parent_map, cc._documented_exceptions(entry))
    if not negative:
        try:
            negative = bool(ds._in_raises_context(call, parent_map))
        except (AttributeError, TypeError):
            negative = False
    return bool(negative), names


class _TestCaseState:
    def __init__(self, test: dict, code: str, stats: dict,
                 caps: dict, contract: object):
        self.test = test
        self.name = str(test.get("name") or "test")
        self.code = code
        self.stats = stats
        self.caps = caps
        self.contract = contract
        self.covers = _covers_of(test)
        self.intent = str(test.get("intent") or "").strip()
        self.calls = 0
        self.observations: list[CallObservation] = []
        self.seen: set[tuple] = set()
        self.parent_map: dict = {}


def _scan_function(fn: ast.AST, envs: list[dict], state: _TestCaseState,
                   tree: ast.Module, constants: dict,
                   by_func_name: dict, outer_mapping: dict | None = None,
                   outer_aliases: dict | None = None,
                   outer_instances: dict | None = None,
                   callable_entries: dict | None = None,
                   vararg_nodes: dict | None = None,
                   active_helpers: tuple[str, ...] = (),
                   depth: int = 0, inherited_negative: bool = False,
                   inherited_exceptions: set[str] | None = None) -> None:
    contract = state.contract
    stats = state.stats
    mapping, module_alias = ds._import_map(tree, contract, fn)
    if outer_mapping:
        merged = dict(outer_mapping)
        merged.update(mapping)
        mapping = merged
    if outer_aliases:
        merged_alias = dict(outer_aliases)
        merged_alias.update(module_alias)
        module_alias = merged_alias
    instances = cc._instance_class_map(fn, mapping, module_alias, contract)
    if outer_instances:
        merged_inst = dict(outer_instances)
        merged_inst.update(instances)
        instances = merged_inst
    callable_entries = dict(callable_entries or {})
    vararg_nodes = dict(vararg_nodes or {})
    if not mapping and not module_alias and not instances \
            and not callable_entries:
        return
    local_bound = cc._local_bound_names(fn)
    local_literals = cc._literal_assignments(fn)
    base_envs = envs or ds._parametrize_envs(fn, constants) or [{}]
    param_envs = [{**constants, **local_literals, **env}
                  for env in base_envs]
    loop_env = cc._case_loop_env_map(fn)
    fn_name = str(getattr(fn, "name", "") or "")
    for call in ast.walk(fn):
        if not isinstance(call, ast.Call):
            continue
        skip = False
        cur: ast.AST = call
        while cur in state.parent_map:
            cur = state.parent_map[cur]
            if cur is fn:
                break
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef,
                                ast.ClassDef)):
                skip = True
                break
        if skip:
            continue
        leaf = cc._leaf_name(call.func)
        helper = by_func_name.get(leaf)
        if helper is not None and leaf not in active_helpers \
                and leaf not in callable_entries \
                and leaf not in vararg_nodes \
                and not isinstance(call.func, ast.Attribute):
            if depth >= state.caps["max_helper_depth"]:
                stats["helper_depth_skipped"] += 1
                continue
            call_negative, call_exc = _exception_context(call, state.parent_map,
                                                         {})
            call_envs = ds._envs_for_call(
                call, fn, state.parent_map, param_envs, loop_env) or [{}]
            for cenv in call_envs:
                if ds._guard_prunes_call(call, fn, state.parent_map, cenv):
                    continue
                henv, hcallables, hvarargs, hinst = _helper_bindings(
                    call, helper, cenv, mapping, module_alias, instances,
                    contract)
                merged_inst = dict(instances)
                merged_inst.update(hinst)
                _scan_function(
                    helper, [henv], state, tree, constants, by_func_name,
                    outer_mapping=mapping, outer_aliases=module_alias,
                    outer_instances=merged_inst,
                    callable_entries=hcallables, vararg_nodes=hvarargs,
                    active_helpers=active_helpers + (leaf,), depth=depth + 1,
                    inherited_negative=inherited_negative or call_negative,
                    inherited_exceptions=(inherited_exceptions or set())
                    | call_exc)
            continue
        if isinstance(call.func, ast.Name) \
                and call.func.id in local_bound \
                and call.func.id not in callable_entries \
                and call.func.id not in vararg_nodes:
            continue
        expanded_args = _expand_call_args(call, vararg_nodes)
        entry = None
        func = call.func
        if isinstance(func, ast.Name) and func.id in callable_entries:
            entry = callable_entries[func.id]
        if entry is None and isinstance(func, ast.Attribute) \
                and isinstance(func.value, ast.Name) \
                and func.value.id in instances:
            entry = cc._class_method_entry(
                contract, instances[func.value.id], func.attr)
        if entry is None:
            entry = ds._call_entry(call, mapping, module_alias, contract)
        if entry is None:
            continue
        state.calls += 1
        if state.calls > state.caps["max_calls_per_test"]:
            stats["calls_truncated"] += 1
            return
        stats["contract_calls"] += 1
        negative, exceptions = _exception_context(call, state.parent_map, entry)
        negative = negative or inherited_negative
        exceptions = set(exceptions) | set(inherited_exceptions or ())
        result_names = _result_names(call, state.parent_map)
        assertion_lines = _linked_assertion_lines(
            fn, call, state.parent_map, result_names, negative)
        source = _call_source(call)
        line = int(getattr(call, "lineno", 0) or 0)
        end_line = int(getattr(call, "end_lineno", line) or line)
        context = _code_context(state.code, line)
        envs_for_call = ds._envs_for_call(
            call, fn, state.parent_map, param_envs, loop_env) or [{}]
        if len(envs_for_call) > state.caps["max_rows_per_call"]:
            stats["rows_truncated"] += len(envs_for_call) \
                - state.caps["max_rows_per_call"]
            envs_for_call = envs_for_call[:state.caps["max_rows_per_call"]]
        for row_index, env in enumerate(envs_for_call):
            try:
                if ds._guard_prunes_call(call, fn, state.parent_map, env):
                    stats["guarded_rows_skipped"] += 1
                    continue
                local_env = cc._lambda_default_bindings(
                    call, state.parent_map, env)
                params, unresolved, omitted, defaulted = _bind_observation(
                    entry, call, expanded_args, local_env)
            except (AttributeError, TypeError, KeyError, ValueError):
                stats["resolver_unavailable"] += 1
                continue
            entry_symbol = str(entry.get("module") or "") + ":" + \
                str(entry.get("symbol") or "")
            key = (state.name, fn_name, entry_symbol, line,
                   repr(sorted((k, _safe(v)) for k, v in params.items())),
                   tuple(unresolved), bool(negative))
            if key in state.seen:
                continue
            state.seen.add(key)
            if len(state.observations) >= state.caps["max_observations"]:
                stats["observations_truncated"] += 1
                return
            obs = CallObservation(
                test=state.name, function=fn_name, symbol=entry_symbol,
                entry=entry, params=params, unresolved=tuple(unresolved),
                unresolved_params=tuple(
                    x for x in unresolved if not x.startswith("*")),
                omitted=tuple(omitted), defaulted=tuple(defaulted),
                concrete=not unresolved, negative=bool(negative),
                exceptions=tuple(sorted(str(x) for x in exceptions)),
                assertion_lines=assertion_lines, covers=state.covers,
                intent=state.intent, line=line, end_line=end_line,
                call_source=source, code_context=context,
                row_index=row_index)
            state.observations.append(obs)
            stats["observations"] += 1
            if negative:
                stats["negative_observations"] += 1
            else:
                stats["positive_observations"] += 1
            if unresolved:
                stats["unresolved_observations"] += 1


def collect_call_observations(tests: object, contract: object = None,
                              invariants: object = None,
                              features: dict | None = None,
                              stats: dict | None = None
                              ) -> list[CallObservation]:
    """Resolve bounded static contract-call observations from test code."""
    caps = {key: _cap(features, f"test_observations_{key}", default)
            for key, default in _DEFAULT_CAPS.items()}
    stats_out = stats if isinstance(stats, dict) else {}
    stats_out.update({
        "tests_scanned": 0, "parse_errors": 0, "contract_calls": 0,
        "observations": 0, "positive_observations": 0,
        "negative_observations": 0, "unresolved_observations": 0,
        "guarded_rows_skipped": 0, "rows_truncated": 0,
        "calls_truncated": 0, "observations_truncated": 0,
        "helper_depth_skipped": 0, "resolver_unavailable": 0,
    })
    if not isinstance(contract, dict) or not isinstance(tests, (list, tuple)):
        return []
    observations: list[CallObservation] = []
    for test in tests:
        if not isinstance(test, dict):
            continue
        if stats_out["tests_scanned"] >= caps["max_tests"]:
            stats_out["tests_truncated"] = stats_out.get(
                "tests_truncated", 0) + 1
            break
        stats_out["tests_scanned"] += 1
        code = str(test.get("code") or "")
        if not code.strip():
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            stats_out["parse_errors"] += 1
            continue
        try:
            constants = ds._module_literal_constants(tree)
        except (AttributeError, TypeError):
            stats_out["resolver_unavailable"] += 1
            continue
        if len(observations) >= caps["max_observations"]:
            stats_out["observations_truncated"] += 1
            break
        test_caps = dict(caps)
        test_caps["max_observations"] = max(
            1, caps["max_observations"] - len(observations))
        state = _TestCaseState(test, code, stats_out, test_caps, contract)
        state.parent_map = ds._parents(tree)
        by_func_name: dict[str, ast.AST] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and not node.name.startswith("test_"):
                by_func_name.setdefault(node.name, node)
        funcs = cc._test_functions(tree)
        for fn in funcs:
            by_func_name.setdefault(fn.name, fn)
        for fn in funcs:
            try:
                _scan_function(fn, [], state, tree, constants, by_func_name)
            except (AttributeError, TypeError, KeyError, ValueError):
                stats_out["resolver_unavailable"] += 1
        observations.extend(state.observations)
    observations.sort(key=lambda obs: (
        obs.test, obs.line, obs.function, obs.symbol,
        repr(sorted((k, _safe(v)) for k, v in obs.params.items())),
        obs.negative, obs.row_index))
    return observations


def report_call_observations(tests: object, contract: object = None,
                             invariants: object = None,
                             features: dict | None = None) -> dict:
    stats: dict = {}
    observations = collect_call_observations(
        tests, contract, invariants, features, stats=stats)
    return {"ok": True,
            "observations": [obs.to_dict() for obs in observations],
            "stats": stats}
