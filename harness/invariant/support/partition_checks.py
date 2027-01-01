"""Bounded AST observation extraction and partition family checkers.

Companion to ``partition_templates`` (which derives obligations and owns the
public API).  Parses tests/parametrize/literals only; never executes target
code.  Requires linked assertions for relation/aggregate/graph/threshold
transition obligations and fails closed on unresolved values.
"""
from __future__ import annotations

import ast
import re
import unicodedata

from harness.design import contract_eval as ce
from . import deterministic_semantics as ds
from . import exercised_raises as er
from . import public_predicates as pp

MAX_TESTS = 120
MAX_OBSERVATIONS = 400
MAX_ROWS_PER_TEST = 120
MAX_LITERAL_DEPTH = 5
MAX_LITERAL_ITEMS = 80
_ERRORS = (ValueError, TypeError, SyntaxError, MemoryError, RecursionError,
           KeyError, AttributeError, IndexError, OverflowError)
_NEG_HELPER_RE = re.compile(
    r"(?:^|_)(?:raises?|assert_raises|expect_raises|should_raise|"
    r"rejects?|must_fail|fails?)(?:_|$)|\b(?:raises|assert_raises|"
    r"expect_raises|should_raise)\b", re.I)
_GENERIC_EXCEPTIONS = frozenset({
    "Exception", "BaseException", "ValueError", "TypeError", "LookupError",
    "KeyError", "IndexError", "RuntimeError", "AssertionError",
})
def _text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()
def _load_predicates(items: object) -> list[pp.Predicate]:
    out: list[pp.Predicate] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        params = item.get("params")
        kwargs = dict(params) if isinstance(params, dict) else {}
        try:
            out.append(pp.make_predicate(
                str(item.get("kind") or ""),
                clause=str(item.get("clause") or ""),
                param=str(item.get("param") or ""), **kwargs))
        except (ValueError, TypeError):
            continue
    return out

# ---------------------------------------------------------------------------
# Bounded test AST observation extraction
# ---------------------------------------------------------------------------
def _leaf_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""
def _exc_names(node: ast.AST | None) -> set[str]:
    if node is None:
        return set()
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Attribute):
        return {node.attr}
    if isinstance(node, (ast.Tuple, ast.List)):
        out: set[str] = set()
        for elt in node.elts:
            out.update(_exc_names(elt))
        return out
    return set()
def _negative_context(call: ast.AST, parent_map: dict,
                      documented: set[str], raise_helpers: dict | None = None) -> tuple[bool, set[str]]:
    cur = call
    names: set[str] = set()
    negative = False
    while cur in parent_map:
        parent = parent_map[cur]
        if isinstance(parent, ast.With):
            for item in parent.items:
                expr = item.context_expr
                if isinstance(expr, ast.Call):
                    leaf = _leaf_name(expr.func)
                    if leaf == "raises" or _NEG_HELPER_RE.search(leaf):
                        negative = True
                        if expr.args:
                            names.update(_exc_names(expr.args[0]))
        elif isinstance(parent, ast.Try):
            if any(cur is b for b in parent.body) and parent.handlers:
                hnames: set[str] = set()
                bare = False
                for handler in parent.handlers:
                    if handler.type is None:
                        bare = True
                    hnames.update(_exc_names(handler.type))
                if bare:
                    hnames.add("<bare>")
                if bare or not hnames or hnames & (
                        documented | _GENERIC_EXCEPTIONS):
                    negative = True
                    names.update(hnames)
        elif isinstance(parent, ast.Call):
            cap = er.call_capture(parent, cur, raise_helpers)
            if cap is not None or _NEG_HELPER_RE.search(_leaf_name(parent.func)):
                negative = True
                if cap is not None: names.update(cap.get("exceptions") or ())
        elif isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
            break
        cur = parent
    return negative, names
def _lambda_default_bindings(call: ast.Call, parent_map: dict, env: dict) -> dict:
    out = dict(env); cur: ast.AST = call
    while cur in parent_map:
        parent = parent_map[cur]
        if isinstance(parent, ast.Lambda):
            args = parent.args; pos = list(getattr(args, "posonlyargs", [])) + list(args.args)
            for arg, default in zip(pos[len(pos) - len(args.defaults):], args.defaults):
                val, ok = ds._resolve_expr(default, env)
                if ok: out[arg.arg] = val
        elif isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)): break
        cur = parent
    return out
def _documented_exceptions(entry: dict) -> set[str]:
    out: set[str] = set()
    try:
        for parsed in ce.parse_raises_list(entry.get("raises") or []):
            for name in parsed.get("names") or []:
                if name:
                    out.add(str(name))
    except _ERRORS:
        pass
    return out
def _walk_own(node: ast.AST):
    yield node
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef)):
            continue
        yield from _walk_own(child)
def _test_functions(tree: ast.Module):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                yield node
        elif isinstance(node, ast.ClassDef):
            bases = [b.attr if isinstance(b, ast.Attribute) else
                     (b.id if isinstance(b, ast.Name) else "")
                     for b in node.bases]
            is_test_class = node.name.startswith("Test") or any(
                b.endswith("TestCase") for b in bases)
            if is_test_class:
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef,
                                         ast.AsyncFunctionDef)) \
                            and item.name.startswith("test_"):
                        yield item
def _literal_bindings(fn: ast.AST) -> dict[str, object]:
    values: dict[str, object] = {}
    counts: dict[str, int] = {}
    for node in ast.walk(fn):
        targets: list[ast.AST] = []
        value: ast.AST | None = None
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value = node.value
        if value is None:
            continue
        try:
            val = ast.literal_eval(value)
            ok = True
        except _ERRORS:
            ok = False
        for target in targets:
            for name in ds._target_names(target):
                counts[name] = counts.get(name, 0) + 1
                if ok:
                    values[name] = val
    return {k: v for k, v in values.items() if counts.get(k) == 1}
def _assigned_names(fn: ast.AST) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                out.update(ds._target_names(target))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            out.update(ds._target_names(node.target))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            out.update(ds._target_names(node.target))
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            out.update(ds._target_names(node.optional_vars))
        elif isinstance(node, ast.NamedExpr):
            out.update(ds._target_names(node.target))
    return out
def _instance_map(fn: ast.AST, mapping: dict[str, dict],
                  module_alias: dict[str, str], contract: object
                  ) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in _walk_own(fn):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or not isinstance(
                node.value, ast.Call):
            continue
        entry = ds._call_entry(node.value, mapping, module_alias, contract)
        if entry is not None and str(entry.get("kind") or "").lower() in (
                "class", "protocol"):
            out[target.id] = str(entry.get("symbol") or "")
    return out
def _method_entry(contract: object, class_symbol: str,
                  attr: str) -> dict | None:
    if not isinstance(contract, dict):
        return None
    wanted = f"{class_symbol}.{attr}"
    for entry in contract.get("exports") or []:
        if isinstance(entry, dict) and str(entry.get("symbol") or "") == wanted:
            return entry
    return None
def _result_names(call: ast.Call, parent_map: dict) -> set[str]:
    out: set[str] = set()
    cur: ast.AST = call
    while cur in parent_map:
        parent = parent_map[cur]
        if isinstance(parent, ast.Assign):
            if _contains_node(parent.value, call):
                for target in parent.targets:
                    out.update(ds._target_names(target))
            break
        if isinstance(parent, ast.AnnAssign):
            if parent.value is not None and _contains_node(parent.value, call):
                out.update(ds._target_names(parent.target))
            break
        if isinstance(parent, (ast.Assert, ast.Return, ast.With, ast.For,
                               ast.If, ast.Expr)):
            break
        cur = parent
    return out
def _contains_node(node: ast.AST, target: ast.AST) -> bool:
    return any(sub is target for sub in ast.walk(node))
def _linked_asserts(asserts: list[ast.Assert], call: ast.Call,
                    result_names: set[str]) -> list[ast.Assert]:
    out: list[ast.Assert] = []
    for node in asserts:
        if _contains_node(node.test, call):
            out.append(node)
            continue
        if result_names:
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Name) and isinstance(
                        sub.ctx, ast.Load) and sub.id in result_names:
                    out.append(node)
                    break
    return out
def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)[:180]
    except _ERRORS:
        return ""
def _extract_observations(tests: object, contract: object) -> tuple[list[dict], dict]:
    tests_list = [t for t in tests if isinstance(t, dict)] \
        if isinstance(tests, list) else []
    stats = {"tests_scanned": 0, "tests_parsed": 0, "parse_errors": 0,
             "observations": 0, "tests_truncated": 0, "rows_truncated": False}
    if len(tests_list) > MAX_TESTS:
        stats["tests_truncated"] = len(tests_list) - MAX_TESTS
    observations: list[dict] = []
    for test in tests_list[:MAX_TESTS]:
        if len(observations) >= MAX_OBSERVATIONS:
            break
        stats["tests_scanned"] += 1
        test_name = _text(test.get("name")) or "test"
        code = str(test.get("code") or "")
        try:
            tree = ast.parse(code)
        except _ERRORS:
            stats["parse_errors"] += 1
            continue
        stats["tests_parsed"] += 1
        try:
            module_constants = ds._module_literal_constants(tree)
        except _ERRORS:
            module_constants = {}
        by_helper: dict[str, ast.AST] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)) and not node.name.startswith(
                                     "test_"):
                by_helper.setdefault(node.name, node)
        parent_map = ds._parents(tree)
        raise_helpers = er.analyze_raise_helpers(by_helper)
        seen_obs: set[tuple] = set()

        def scan_fn(fn: ast.AST, envs: list[dict], *, outer_mapping=None,
                    outer_aliases=None, outer_instances=None,
                    active_helpers: tuple[str, ...] = (),
                    depth: int = 0) -> None:
            if depth > 2 or len(observations) >= MAX_OBSERVATIONS:
                return
            mapping, module_alias = ds._import_map(tree, contract, fn)
            if outer_mapping:
                mapping = {**outer_mapping, **mapping}
            if outer_aliases:
                module_alias = {**outer_aliases, **module_alias}
            instances = _instance_map(fn, mapping, module_alias, contract)
            if outer_instances:
                instances = {**outer_instances, **instances}
            if not mapping and not module_alias and not instances:
                return
            local_literals = _literal_bindings(fn)
            if envs:
                param_envs = envs
            else:
                try:
                    param_envs = ds._parametrize_envs(
                        fn, module_constants) or [{}]
                except _ERRORS:
                    param_envs = [{}]
            param_envs = [{**module_constants, **local_literals, **env}
                          for env in param_envs]
            if len(param_envs) > MAX_ROWS_PER_TEST:
                stats["rows_truncated"] = True
                param_envs = param_envs[:MAX_ROWS_PER_TEST]
            try:
                loop_env = ds._loop_env_map(fn)
            except _ERRORS:
                loop_env = {}
            shadow = _assigned_names(fn)
            for arg in getattr(getattr(fn, "args", None), "args", []) or []:
                shadow.add(arg.arg)
            asserts = [n for n in _walk_own(fn) if isinstance(n, ast.Assert)]
            for call in _walk_own(fn):
                if not isinstance(call, ast.Call):
                    continue
                if len(observations) >= MAX_OBSERVATIONS:
                    return
                func = call.func
                hname = _leaf_name(func) if isinstance(func, ast.Name) else ""
                helper = by_helper.get(hname) if hname else None
                if helper is not None and hname not in active_helpers and (
                        hname not in mapping or hname in shadow):
                    try:
                        call_envs = ds._envs_for_call(
                            call, fn, parent_map, param_envs, loop_env)
                    except _ERRORS:
                        call_envs = param_envs
                    hpos = [a.arg for a in helper.args.args] if isinstance(
                        helper, (ast.FunctionDef, ast.AsyncFunctionDef)) else []
                    for env in call_envs[:MAX_ROWS_PER_TEST]:
                        henv: dict = {}
                        ok = True
                        for idx, arg in enumerate(call.args):
                            if isinstance(arg, ast.Starred):
                                ok = False
                                break
                            if idx < len(hpos):
                                val, got = ds._resolve_expr(arg, env)
                                if got:
                                    henv[hpos[idx]] = val
                        for kw in call.keywords:
                            if kw.arg:
                                val, got = ds._resolve_expr(kw.value, env)
                                if got:
                                    henv[kw.arg] = val
                        if ok:
                            scan_fn(helper, [henv],
                                    outer_mapping=mapping,
                                    outer_aliases=module_alias,
                                    outer_instances=instances,
                                    active_helpers=active_helpers + (hname,),
                                    depth=depth + 1)
                    continue
                entry = None
                if isinstance(func, ast.Name) and func.id not in shadow:
                    entry = mapping.get(func.id)
                elif isinstance(func, ast.Attribute) and isinstance(
                        func.value, ast.Name):
                    if func.value.id in instances:
                        entry = _method_entry(
                            contract, instances[func.value.id], func.attr)
                    elif func.value.id not in shadow:
                        entry = ds._call_entry(
                            call, mapping, module_alias, contract)
                if entry is None:
                    continue
                try:
                    call_envs = ds._envs_for_call(
                        call, fn, parent_map, param_envs, loop_env)
                except _ERRORS:
                    call_envs = param_envs
                result_names = _result_names(call, parent_map)
                linked = _linked_asserts(asserts, call, result_names)
                sources = [_safe_unparse(a) for a in linked]
                negative, exceptions = _negative_context(
                    call, parent_map, _documented_exceptions(entry), raise_helpers)
                symbol = f"{entry.get('module')}:{entry.get('symbol')}"
                for env in call_envs[:MAX_ROWS_PER_TEST]:
                    try:
                        bound = ds._bind_values(
                            entry, call.args, call.keywords, _lambda_default_bindings(call, parent_map, env))
                    except _ERRORS:
                        continue
                    values = {str(k): v for k, (v, ok) in bound.items() if ok}
                    if not values:
                        continue
                    key = (test_name, id(call), symbol,
                           repr(sorted(values.items(),
                                       key=lambda kv: kv[0])), negative)
                    if key in seen_obs:
                        continue
                    seen_obs.add(key)
                    observations.append({
                        "partition_obs": True, "test": test_name,
                        "symbol": symbol, "param_values": values,
                        "negative": negative, "exceptions": exceptions,
                        "linked_asserts": linked,
                        "linked_assertions": bool(linked),
                        "assertion_sources": [s for s in sources if s],
                        "entry": entry, "depth": depth,
                    })
                    if len(observations) >= MAX_OBSERVATIONS:
                        break

        for fn in _test_functions(tree):
            scan_fn(fn, [])
    stats["observations"] = len(observations)
    return observations, stats
def _adapt_observations(observations: object, tests: object,
                        contract: object) -> list[dict]:
    if tests is not None:
        obs, _stats = _extract_observations(tests, contract)
        if obs or not observations:
            return obs
    if not isinstance(observations, list):
        return []
    if observations and all(isinstance(o, dict) and o.get("partition_obs")
                            for o in observations):
        return [o for o in observations if isinstance(o, dict)]
    if contract is not None:
        codes: list[dict] = []
        seen: set[tuple] = set()
        for item in observations:
            if isinstance(item, dict) and isinstance(item.get("code"), str):
                key = (str(item.get("test") or ""), item["code"])
                if key not in seen:
                    seen.add(key)
                    codes.append({"name": key[0], "code": key[1]})
        if codes:
            obs, _stats = _extract_observations(codes, contract)
            if obs:
                return obs
    out: list[dict] = []
    for item in observations:
        if not isinstance(item, dict):
            continue
        copy = dict(item)
        copy.setdefault("param_values", {})
        copy.setdefault("negative", False)
        copy.setdefault("linked_asserts", [])
        copy.setdefault("linked_assertions", False)
        copy.setdefault("assertion_sources", [])
        out.append(copy)
    return out

# ---------------------------------------------------------------------------
# Family checkers
# ---------------------------------------------------------------------------
def _sym_obs(observations: list[dict], obligation: dict,
             param: str | None = None) -> list[dict]:
    symbol = str(obligation.get("symbol") or "")
    out = []
    for obs in observations:
        if obs.get("symbol") != symbol:
            continue
        if param is not None and param not in (obs.get("param_values") or {}):
            continue
        out.append(obs)
    return out
def _check_fixed(spec: dict, ob: dict, observations: list[dict]) -> str | None:
    param = str(spec.get("param") or ob.get("parameter") or "")
    preds = _load_predicates(spec.get("predicates"))
    pattern = str(spec.get("pattern") or "")
    target = next((p for p in preds if p.kind == "fixed_format"
                   and str(p.get("pattern") or "") == pattern), None)
    if target is None:
        return None
    others = [p for p in preds if p is not target]
    seps = [str(s.get("char")) for s in spec.get("separators") or []
            if isinstance(s, dict) and s.get("char")]
    if not seps:
        return None
    eligible = []
    for obs in _sym_obs(observations, ob, param):
        value = (obs.get("param_values") or {}).get(param)
        if not isinstance(value, str) or not obs.get("negative"):
            continue
        if pp.evaluate_predicate(target, value) is not False:
            continue
        if any(pp.evaluate_predicate(p, value) is False for p in others):
            continue
        eligible.append(value)

    def wrong_char(v: str) -> bool:
        for idx, ch in enumerate(v):
            if ch in seps:
                continue
            for sep in seps:
                fixed = v[:idx] + sep + v[idx + 1:]
                if pp.evaluate_predicate(target, fixed) is True:
                    return True
        return False

    def wrong_pos(v: str) -> bool:
        for idx, ch in enumerate(v):
            if ch not in seps:
                continue
            stripped = v[:idx] + v[idx + 1:]
            for sep in seps:
                for pos in range(len(v)):
                    if pos == idx:
                        continue
                    cand = stripped[:pos] + sep + stripped[pos:]
                    if pp.evaluate_predicate(target, cand) is True:
                        return True
        return False

    missing: list[str] = []
    required = list(spec.get("required_kinds") or
                    ["wrong_separator_char", "wrong_separator_position"])
    if "wrong_separator_char" in required and not any(
            wrong_char(v) for v in eligible):
        missing.append("wrong separator character with slots valid")
    if "wrong_separator_position" in required and not any(
            wrong_pos(v) for v in eligible):
        missing.append("wrong separator position with slots valid")
    if missing:
        return (f"add isolating negative case(s) for {param} around format "
                f"{pattern}: " + "; ".join(missing))
    return None
def _flatten_values(value: object, depth: int = 0,
                    out: list | None = None) -> list:
    if out is None:
        out = []
    if depth > MAX_LITERAL_DEPTH or len(out) >= MAX_LITERAL_ITEMS:
        return out
    if isinstance(value, dict):
        for _k, v in sorted(value.items(), key=lambda kv: repr(kv[0])):
            _flatten_values(v, depth + 1, out)
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(
            value, (set, frozenset)) else value
        for item in items[:MAX_LITERAL_ITEMS]:
            _flatten_values(item, depth + 1, out)
    else:
        out.append(value)
    return out
def _peq(a: object, b: object) -> bool:
    return type(a) is type(b) and a == b
def _obs_values(obs: dict) -> list:
    pairs = sorted((obs.get("param_values") or {}).items(),
                   key=lambda kv: str(kv[0]))
    return [v for _k, v in pairs]
def _boundary_pair_ok(kind: str, obs: dict) -> bool:
    vals = _flatten_values(_obs_values(obs))
    strings = [v for v in vals if isinstance(v, str)]
    if kind == "casefold":
        return any(a != b and a.casefold() == b.casefold()
                   for i, a in enumerate(strings)
                   for b in strings[i + 1:])
    if kind == "strip":
        return any(a != b and a.strip() == b.strip()
                   for i, a in enumerate(strings)
                   for b in strings[i + 1:])
    if kind == "unicode_normalization":
        forms = ("NFC", "NFD", "NFKC", "NFKD")
        return any(
            a != b and any(unicodedata.normalize(form, a) ==
                           unicodedata.normalize(form, b) for form in forms)
            for i, a in enumerate(strings) for b in strings[i + 1:])
    if kind == "ascii_vs_non_ascii":
        for i, a in enumerate(strings):
            for b in strings[i + 1:]:
                if a.isascii() == b.isascii():
                    continue
                if unicodedata.normalize("NFKC", a).casefold() == (
                        unicodedata.normalize("NFKC", b).casefold()):
                    return True
                if (a.isdigit() and b.isdigit()) or (
                        a.isalpha() and b.isalpha()):
                    return True
        return False
    if kind == "exact_equal":
        return any(_peq(a, b) for i, a in enumerate(vals)
                   for b in vals[i + 1:])
    if kind == "exact_distinct":
        return any(not _peq(a, b) for i, a in enumerate(vals)
                   for b in vals[i + 1:])
    return False
def _adjacent_pairs(vals: list) -> tuple[bool, bool]:
    adj = sep = False
    nums: list[float] = []
    chars: list[str] = []
    for v in vals:
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            nums.append(float(v))
        elif isinstance(v, str):
            if len(v) == 1 and v.isascii() and v.isalnum():
                chars.append(v)
            elif len(v) > 1:
                chars.extend(ch for ch in v
                             if ch.isascii() and ch.isalnum())
    for i, a in enumerate(nums):
        for b in nums[i + 1:]:
            diff = abs(a - b)
            if diff == 1:
                adj = True
            elif diff > 1:
                sep = True
    for i, a in enumerate(chars):
        for b in chars[i + 1:]:
            diff = abs(ord(a) - ord(b))
            if diff == 1:
                adj = True
            elif diff > 1:
                sep = True
    return adj, sep
def _check_relation(spec: dict, ob: dict, observations: list[dict]) -> str | None:
    param = str(spec.get("param") or ob.get("parameter") or "")
    obs_sym = _sym_obs(observations, ob, param)
    eligible = [o for o in obs_sym if o.get("linked_assertions")
                or o.get("negative")]
    missing: list[str] = []
    for kind in spec.get("boundary_kinds") or []:
        if not any(_boundary_pair_ok(kind, o) for o in eligible):
            missing.append(kind.replace("_", " "))
    if spec.get("adjacency_required"):
        adj = sep = False
        for o in eligible:
            vals = _flatten_values(_obs_values(o))
            a, s = _adjacent_pairs(vals)
            adj = adj or a
            sep = sep or s
        if not adj:
            missing.append("adjacent element pair")
        if not sep:
            missing.append("non-adjacent element pair")
    if missing:
        return (f"add linked boundary pair(s) for {param} distinguishing "
                f"exact equality from: " + ", ".join(missing))
    return None
def _numeric_leaves(value: object, depth: int = 0) -> list[float]:
    out: list[float] = []
    if depth > MAX_LITERAL_DEPTH:
        return out
    if isinstance(value, bool):
        return out
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        for v in value.values():
            out.extend(_numeric_leaves(v, depth + 1))
    elif isinstance(value, (list, tuple, set, frozenset)):
        if len(value) > MAX_LITERAL_ITEMS:
            return out
        for item in value:
            out.extend(_numeric_leaves(item, depth + 1))
    return out[:MAX_LITERAL_ITEMS]
def _has_zero_sum(value: object, require_mixed: bool = True,
                  depth: int = 0) -> bool:
    if depth > MAX_LITERAL_DEPTH:
        return False
    if not isinstance(value, (list, tuple, set, frozenset, dict)):
        return False
    nums = _numeric_leaves(value)
    if len(nums) >= (2 if require_mixed else 1):
        if not require_mixed or (
                any(n > 0 for n in nums) and any(n < 0 for n in nums)):
            total = sum(nums)
            scale = max(1.0, sum(abs(n) for n in nums))
            if abs(total) <= 1e-9 * scale:
                return True
    items = list(value.values()) if isinstance(value, dict) else list(value)
    for item in items[:MAX_LITERAL_ITEMS]:
        if isinstance(item, (list, tuple, set, frozenset, dict)) and \
                _has_zero_sum(item, require_mixed, depth + 1):
            return True
    return False
def _has_aggregation_case(value: object) -> bool:
    return isinstance(value, (list, tuple, set, frozenset, dict)) and bool(
        value) and bool(_numeric_leaves(value))
def _is_empty_container(value: object) -> bool:
    return isinstance(value, (list, tuple, set, frozenset, dict)) and not value

def _is_negative_only(value: object) -> bool:
    if not isinstance(value, (list, tuple, set, frozenset, dict)):
        return False
    nums = _numeric_leaves(value)
    return bool(nums) and all(n < 0 for n in nums)

def _assert_sources(obs: dict) -> str:
    return " ; ".join(str(s) for s in obs.get("assertion_sources") or [])

def _assert_mentions_key(obs: dict, key: str) -> bool:
    if not key:
        return True
    return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(key)}"
                          rf"(?![A-Za-z0-9_])", _assert_sources(obs)))

def _check_aggregate(spec: dict, ob: dict,
                     observations: list[dict]) -> str | None:
    param = str(spec.get("param") or ob.get("parameter") or "")
    key = str(spec.get("result_key") or "")
    eligible = [o for o in _sym_obs(observations, ob, param)
                if o.get("linked_assertions")]
    missing: list[str] = []
    mixed_required = bool(spec.get("require_mixed_sign_zero"))
    zero_required = bool(spec.get("require_zero_sum"))
    if mixed_required or zero_required:
        cands = [o for o in eligible if _has_zero_sum(
            (o.get("param_values") or {}).get(param), mixed_required)]
        if not cands:
            label = ("mixed-sign zero-sum cancellation group with linked "
                     "assertion" if mixed_required else
                     "zero-sum aggregation group with linked assertion")
            missing.append(label)
        elif key and not any(_assert_mentions_key(o, key) for o in cands):
            missing.append(f"linked assertion checking result key {key!r} "
                           "on the zero-sum result")
    else:
        cands = [o for o in eligible if _has_aggregation_case(
            (o.get("param_values") or {}).get(param))]
        if spec.get("require_aggregation_case") and not cands:
            missing.append("non-empty aggregation input with linked "
                           "assertion")
        elif key and cands and not any(
                _assert_mentions_key(o, key) for o in cands):
            missing.append(f"linked assertion checking result key {key!r}")
    if spec.get("requires_empty") and not any(
            _is_empty_container((o.get("param_values") or {}).get(param))
            for o in eligible):
        missing.append("empty-group zero-total case with linked assertion")
    if spec.get("requires_negative_only") and not any(
            _is_negative_only((o.get("param_values") or {}).get(param))
            for o in eligible):
        missing.append("negative-only group case with linked assertion")
    if missing:
        return f"add for {param}: " + "; ".join(missing)
    return None

def _extract_edges(value: object) -> list[tuple[object, object]] | None:
    if not isinstance(value, (list, tuple, set, frozenset)):
        return None
    items = list(value)
    if len(items) < 1 or len(items) > MAX_LITERAL_ITEMS:
        return None
    edges: list[tuple[object, object]] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        a, b = item
        if not isinstance(a, (str, int, float)) or isinstance(a, bool) or \
                not isinstance(b, (str, int, float)) or isinstance(b, bool):
            return None
        edges.append((a, b))
    return edges or None

def _has_fanin(edges: list[tuple[object, object]], minimum: int = 2) -> bool:
    sources: dict[object, set] = {}
    for src, dst in edges:
        if src == dst:
            continue
        sources.setdefault(dst, set()).add(src)
    return any(len(srcs) >= minimum for srcs in sources.values())

def _has_cycle(edges: list[tuple[object, object]]) -> bool:
    nodes = {x for edge in edges for x in edge}
    state: dict[object, int] = {}
    adj: dict[object, list] = {}
    for src, dst in edges:
        adj.setdefault(src, []).append(dst)

    def visit(node: object) -> bool:
        if state.get(node) == 1:
            return True
        if state.get(node) == 2:
            return False
        state[node] = 1
        for nxt in adj.get(node, ()):
            if visit(nxt):
                return True
        state[node] = 2
        return False

    return any(visit(n) for n in nodes)

def _literal_seq_values(node: ast.AST) -> list | None:
    try:
        val = ast.literal_eval(node)
    except _ERRORS:
        return None
    if isinstance(val, (list, tuple, set)):
        return list(val)
    return None

def _assert_orders_graph(assert_node: ast.Assert, nodes: set) -> bool:
    test = assert_node.test
    for sub in ast.walk(test):
        if isinstance(sub, ast.Compare) and any(
                isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
                for op in sub.ops):
            sides = [sub.left] + list(sub.comparators)
            for side in sides:
                for inner in ast.walk(side):
                    if isinstance(inner, ast.Subscript):
                        return True
                    if isinstance(inner, ast.Call) and isinstance(
                            inner.func, ast.Attribute) and \
                            inner.func.attr in ("index", "find"):
                        return True
                    if isinstance(inner, ast.Call) and isinstance(
                            inner.func, ast.Name) and \
                            inner.func.id == "sorted":
                        return True
    for sub in ast.walk(test):
        if not isinstance(sub, ast.Compare) or not any(
                isinstance(op, (ast.Eq, ast.NotEq)) for op in sub.ops):
            continue
        for side in [sub.left] + list(sub.comparators):
            vals = _literal_seq_values(side)
            if vals and len(vals) >= 2 and sum(
                    1 for v in vals if v in nodes) >= 2:
                return True
            for inner in ast.walk(side):
                if isinstance(inner, ast.Call) and isinstance(
                        inner.func, ast.Name) and inner.func.id == "sorted":
                    return True
    return False

def _has_order_assertion(obs: dict, nodes: set) -> bool:
    return any(_assert_orders_graph(a, nodes)
               for a in obs.get("linked_asserts") or []
               if isinstance(a, ast.Assert))

def _check_graph(spec: dict, ob: dict, observations: list[dict]) -> str | None:
    param = str(spec.get("param") or ob.get("parameter") or "")
    graph_obs: list[tuple[dict, list, set]] = []
    cycle_negative = False
    need_multi = bool(spec.get("require_multiple_predecessors"))
    fanin_min = int(spec.get("fanin_min") or 2)
    for obs in _sym_obs(observations, ob, param):
        edges = _extract_edges((obs.get("param_values") or {}).get(param))
        if not edges:
            continue
        nodes = {x for edge in edges for x in edge}
        if spec.get("require_cycle_negative") and obs.get("negative") and \
                _has_cycle(edges):
            cycle_negative = True
        if len(nodes) < 2 or _has_cycle(edges):
            continue
        if need_multi and not _has_fanin(edges, fanin_min):
            continue
        graph_obs.append((obs, edges, nodes))
    missing: list[str] = []
    if not graph_obs:
        label = ("acyclic pair graph with converging fan-in"
                 if need_multi else "non-trivial acyclic pair graph")
        missing.append(label)
    elif spec.get("require_ordering_assertion") and not any(
            _has_order_assertion(obs, nodes)
            for obs, _edges, nodes in graph_obs):
        missing.append("linked ordering assertion over the pair graph")
    if spec.get("require_cycle_negative") and not cycle_negative:
        missing.append("explicit cycle negative case")
    if missing:
        return f"add for {param}: " + "; ".join(missing)
    return None

def _num_match(value: object, target: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return abs(float(value) - target) <= 1e-9 * max(1.0, abs(target))

def _fmt_num(value: float) -> str:
    return f"{float(value):g}"

def _cat_matches(val: float, cat: dict, bound_val: float) -> bool:
    name = str(cat.get("name") or "").lower()
    if name == "below": return val < bound_val
    if name == "at": return val == bound_val
    if name == "above": return val > bound_val
    return _num_match(val, float(cat.get("value")))

def _check_numeric(spec: dict, ob: dict, observations: list[dict]) -> str | None:
    param = str(spec.get("param") or ob.get("parameter") or "")
    rows = []
    for obs in _sym_obs(observations, ob, param):
        val = (obs.get("param_values") or {}).get(param)
        if isinstance(val, bool) or not isinstance(val, (int, float)): continue
        rows.append((obs, float(val)))
    reject = bool(spec.get("rejects_outside"))
    missing: list[str] = []
    for bound in spec.get("bounds") or []:
        if not isinstance(bound, dict): continue
        bound_val = float(bound.get("bound", 0))
        label = f"{bound.get('side', 'bound')} {_fmt_num(bound_val)}"
        for cat in bound.get("categories") or []:
            target = float(cat.get("value"))
            hits = [obs for obs, val in rows if _cat_matches(val, cat, bound_val)]
            if not hits:
                missing.append(f"{cat.get('name')} value "
                               f"{_fmt_num(target)} ({label})")
            elif reject and not cat.get("valid") and not any(
                    o.get("negative") for o in hits):
                missing.append(f"negative-context {cat.get('name')} value "
                               f"{_fmt_num(target)} ({label})")
    if missing:
        return f"add threshold case(s) for {param}: " + "; ".join(missing)
    return None

def _check_transition(spec: dict, ob: dict,
                      observations: list[dict]) -> str | None:
    param = str(spec.get("param") or ob.get("parameter") or "")
    rows = []
    for obs in _sym_obs(observations, ob, param):
        val = (obs.get("param_values") or {}).get(param)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        rows.append((obs, float(val)))
    missing: list[str] = []
    for cat in spec.get("categories") or []:
        target = float(cat.get("value"))
        hits = [obs for obs, val in rows if _num_match(val, target)]
        if not hits:
            missing.append(f"{cat.get('name')} value {_fmt_num(target)}")
        elif spec.get("require_linked_assertion") and not any(
                o.get("linked_assertions") for o in hits):
            missing.append(f"linked assertion at {cat.get('name')} value "
                           f"{_fmt_num(target)}")
    if missing:
        return (f"add transition boundary case(s) for {param} around "
                f"{spec.get('bound')}: " + "; ".join(missing))
    return None

_CHECKERS = {
    "fixed_format": _check_fixed,
    "relation_neighbor": _check_relation,
    "aggregate_cancellation": _check_aggregate,
    "graph_order": _check_graph,
    "numeric_threshold": _check_numeric,
    "threshold_transition": _check_transition,
}

def _resolve_family_input(family: object, obligation: dict | None
                          ) -> tuple[str, dict, dict]:
    ob = obligation if isinstance(obligation, dict) else {}
    if isinstance(family, dict):
        if "spec" in family and ("partition_family" in family or "family" in family):
            ob = ob or family
            fam = str(family.get("partition_family")
                      or family.get("family") or "")
            spec = family.get("spec") if isinstance(family.get("spec"), dict) \
                else ob.get("spec") if isinstance(ob.get("spec"), dict) else {}
        elif "partition_family" in family and ob.get("spec"):
            fam = str(family.get("partition_family") or "")
            spec = ob.get("spec") if isinstance(ob.get("spec"), dict) else {}
        else:
            return "", {}, ob
        if fam.startswith("partition:"):
            fam = fam.split(":", 1)[1]
        return fam, spec, ob
    if isinstance(family, str):
        fam = family[len("partition:"):] if family.startswith("partition:") else family
        spec = ob.get("spec") if isinstance(ob.get("spec"), dict) else {}
        return fam, spec, ob
    return "", {}, ob

def check_partition_family(family: object, observations: object = None,
                           obligation: dict | None = None, *,
                           tests: object = None,
                           contract: object = None) -> str | None:
    """Check one partition family; return missing detail string or None.

    Accepts a family name, a family metadata dict, or an obligation dict.  For
    case_coverage delegation, ``observations`` may be the shared observation
    list; pass ``tests``/``contract`` when linked assertions are required.
    """
    fam, spec, ob = _resolve_family_input(family, obligation)
    checker = _CHECKERS.get(fam)
    if checker is None or not isinstance(spec, dict) or not spec:
        return None
    obs = _adapt_observations(observations, tests, contract)
    return checker(spec, ob, obs)

extract_observations = _extract_observations
