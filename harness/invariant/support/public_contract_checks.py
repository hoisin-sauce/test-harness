"""Public-contract conflict checks for generated tests.

These checks are derived only from the public contract/invariant text and the
test AST.  They reject tests whose literal expectations contradict an explicit
public rule (empty-input behavior, type-only rejection authority, default
attempt bounds, or a stated distribution formula).  Unsupported prose is
skipped rather than guessed.
"""
from __future__ import annotations

import ast
import re

from harness.design import contract_eval as ce
from . import constraint_model as cm
from . import deterministic_semantics as ds

from . import pure_eval as pe
from . import secondary_assertion_checks as sac
from .pure_assertion_checks import _pure_assertion_conflicts


def _issue(test: str, rule: str, message: str) -> dict:
    return {"test": test, "rule": rule, "message": message}


def _entry_clauses(entry: dict) -> list[str]:
    out: list[str] = []
    for item in entry.get("raises") or []:
        out.append(str(item))
    for item in entry.get("behavior") or []:
        out.extend(str(item).split(";"))
    for key in ("when", "returns"):
        value = entry.get(key)
        if value:
            out.extend(str(value).split(";"))
    return [c.strip() for c in out if c.strip()]


def _entry_empty_policy(entry: dict) -> str:
    """Return 'returns', 'rejects', 'mixed', or '' from public prose."""
    reject_terms = (
        r"reject(?:s|ed|ing)?|raises?|raising|invalid|forbidden|"
        r"not\s+allowed|not\s+permitted|must\s+not|disallow(?:s|ed)?|"
        r"non-empty|nonempty")
    return_terms = (
        r"returns?|returning|yields?|produces?|gives?|allowed|valid|"
        r"permitted|accepts?")
    rejected = False
    returned = False
    for clause in _entry_clauses(entry):
        low = clause.lower()
        if not re.search(r"\b(?:empty|blank)\b", low):
            continue
        if re.search(r"\b(?:" + reject_terms + r")\b", low):
            rejected = True
        if re.search(r"\b(?:" + return_terms + r")\b", low):
            returned = True
    if rejected and returned:
        return "mixed"
    if rejected:
        return "rejects"
    if returned:
        return "returns"
    return ""


def _descriptor_rejects_empty(desc: object) -> bool:
    text = str(desc or "")
    if not text:
        return False
    flags = cm.charset_flags(text)
    if flags.get("empty_rejected") or flags.get("nonempty_required"):
        return True
    schema = cm.container_schema(text)
    return bool(schema.get("nonempty"))


def _is_empty_value(value: object) -> bool:
    return isinstance(value, (str, list, tuple, dict, set)) and len(value) == 0


_TYPE_REJECTION_GRAMMAR = {
    "valueerror", "typeerror", "error", "exception", "raises", "raise",
    "rejects", "reject", "when", "if", "either", "any", "argument",
    "arguments", "arg", "args", "parameter", "parameters", "param",
    "text", "value", "input", "field", "item", "object", "operand",
    "given", "provided", "must", "be", "is", "are", "with", "or",
    "and", "a", "an", "the", "not", "non", "str", "strs", "string",
    "strings", "type", "types", "only", "wrong", "invalid",
}


def _clause_is_type_only_str_rejection(clause: str) -> bool:
    low = str(clause or "").lower()
    low = re.sub(r"\([^)]*\)", " ", low)
    if not re.search(r"\b(?:not\s+(?:an?\s+)?str(?:ing)?s?|"
                     r"non[-\s]?str(?:ing)?s?)\b", low):
        return False
    tokens = re.findall(r"[a-z]+", low)
    return bool(tokens) and all(
        token in _TYPE_REJECTION_GRAMMAR for token in tokens)


def _entry_rejects_only_non_str(entry: dict) -> bool:
    """True only when every public failure clause is a non-str type check."""
    clauses = [str(x) for x in (entry.get("raises") or []) if str(x).strip()]
    for item in entry.get("behavior") or []:
        for clause in str(item).split(";"):
            if re.search(r"\b(?:raises?|reject(?:s|ed)?|invalid|otherwise)\b",
                         clause, re.I):
                clauses.append(clause)
    if not clauses:
        return False
    return all(_clause_is_type_only_str_rejection(c) for c in clauses)


def _unverified_raises_match_issues(test_name: str, tree: ast.Module,
                                    contract: object) -> list[dict]:
    corpus = ""
    if isinstance(contract, dict):
        corpus = " ".join(str(x) for x in contract.get("exports") or [])
        corpus += " " + str(contract.get("testability") or "")
    if re.search(r"\b(?:message|msg|error\s+text)\b", corpus, re.I):
        return []
    out: list[dict] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else (
            func.id if isinstance(func, ast.Name) else "")
        if name not in ("raises", "warns"):
            continue
        has_match = any(kw.arg == "match" for kw in node.keywords)
        if has_match:
            out.append(_issue(
                test_name, "unverified_exception_message_match",
                f"pytest.{name}(..., match=...) asserts an error-message pattern "
                f"not specified by the public contract"))
    return out


def _loop_unpack_mismatch_issues(test_name: str,
                                 fn: ast.FunctionDef | ast.AsyncFunctionDef
                                 ) -> list[dict]:
    tables: dict[str, object] = {}
    for stmt in fn.body:
        target = value = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            target, value = stmt.targets[0].id, stmt.value
        elif isinstance(stmt, ast.AnnAssign) \
                and isinstance(stmt.target, ast.Name):
            target, value = stmt.target.id, stmt.value
        if not target or value is None:
            continue
        try:
            val = ast.literal_eval(value)
        except (ValueError, TypeError, SyntaxError, MemoryError,
                RecursionError):
            continue
        if isinstance(val, (list, tuple)):
            tables[target] = val
    if not tables:
        return []
    out: list[dict] = []
    for stmt in ast.walk(fn):
        if not isinstance(stmt, (ast.For, ast.AsyncFor)):
            continue
        target = stmt.target
        if not isinstance(target, (ast.Tuple, ast.List)):
            continue
        if any(isinstance(elt, ast.Starred) for elt in target.elts):
            continue
        expected = len(target.elts)
        if not (isinstance(stmt.iter, ast.Name)
                and stmt.iter.id in tables):
            continue
        for idx, row in enumerate(tables[stmt.iter.id]):
            if isinstance(row, (list, tuple)) and len(row) != expected:
                out.append(_issue(
                    test_name, "loop_row_unpack_mismatch",
                    f"loop unpacks {expected} value(s) but literal row {idx} "
                    f"has length {len(row)}"))
                return out
    return out


def _descriptor_type_ok(value: object, typ: str) -> bool:
    if typ == "str":
        return isinstance(value, str)
    if typ == "list":
        return isinstance(value, list)
    if typ == "tuple":
        return isinstance(value, tuple)
    if typ == "dict":
        return isinstance(value, dict)
    if typ == "bool":
        return isinstance(value, bool)
    return False


def _local_literal_assignments(fn: ast.AST) -> dict[str, object]:
    counts: dict[str, int] = {}
    values: dict[str, object] = {}
    targets: list[tuple[ast.AST, ast.AST | None]] = []
    for stmt in getattr(fn, "body", []):
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                targets.append((target, stmt.value))
        elif isinstance(stmt, ast.AnnAssign):
            targets.append((stmt.target, stmt.value))
    for target, value in targets:
        if not isinstance(target, ast.Name):
            continue
        counts[target.id] = counts.get(target.id, 0) + 1
        if value is None:
            continue
        try:
            values[target.id] = ast.literal_eval(value)
        except (ValueError, TypeError, SyntaxError, MemoryError,
                RecursionError):
            continue
    return {name: val for name, val in values.items()
            if counts.get(name) == 1}


def _iter_contract_call_envs(fn: ast.AST, tree: ast.Module, contract: dict,
                             constants: dict):
    mapping, module_alias = ds._import_map(tree, contract, fn)
    if not mapping and not module_alias:
        return
    local_literals = _local_literal_assignments(fn)
    parent_map = ds._parents(tree)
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
                local_bound.update(ds._target_names(target))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            local_bound.update(ds._target_names(node.target))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            local_bound.update(ds._target_names(node.target))
    rebound = ds._rebound_names(fn) & set(fn_args)
    param_envs = [
        {**local_literals, **{k: v for k, v in env.items()
                              if k not in rebound}}
        for env in ds._parametrize_envs(fn, constants)
    ] or [local_literals]
    loop_env_map = ds._loop_env_map(fn)
    for call in ast.walk(fn):
        if not isinstance(call, ast.Call):
            continue
        func = call.func
        if isinstance(func, ast.Name) and func.id in local_bound:
            continue
        cur = call
        nested = False
        while cur in parent_map:
            cur = parent_map[cur]
            if cur is fn:
                break
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef,
                                ast.ClassDef)):
                nested = True
                break
        if nested:
            continue
        entry = ds._call_entry(call, mapping, module_alias, contract)
        if entry is None:
            continue
        in_raises = ds._in_raises_context(call, parent_map)
        descs = entry.get("parameters")
        if not isinstance(descs, dict):
            continue
        envs = ds._envs_for_call(
            call, fn, parent_map, param_envs, loop_env_map)
        for env in envs:
            if ds._guard_prunes_call(call, fn, parent_map, env):
                continue
            bound = ds._bind_values(entry, call.args, call.keywords, env)
            yield call, entry, env, bound, in_raises, descs


def public_contract_conflict_problems(tests: list[dict],
                                      contract: object,
                                      invariants: object = None) -> dict:
    blocking: list[dict] = []
    if not isinstance(contract, dict):
        return {"blocking": blocking, "warnings": []}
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
        for issue in _unverified_raises_match_issues(name, tree, contract):
            if issue not in blocking:
                blocking.append(issue)
        for fn in funcs:
            for issue in _pure_assertion_conflicts(
                    name, fn, tree, constants, contract):
                if issue not in blocking:
                    blocking.append(issue)
            for issue in _loop_unpack_mismatch_issues(name, fn):
                if issue not in blocking:
                    blocking.append(issue)
            for call, entry, env, bound, in_raises, descs in \
                    _iter_contract_call_envs(fn, tree, contract, constants):
                if in_raises:
                    policy = _entry_empty_policy(entry)
                    empties = [
                        (param, value) for param, (value, ok) in bound.items()
                        if ok and _is_empty_value(value)]
                    if policy == "returns" and empties:
                        desc_rejects = any(
                            _descriptor_rejects_empty(descs.get(param, ""))
                            for param, _ in empties)
                        other_problems = []
                        for param, (value, ok) in bound.items():
                            if any(param == p for p, _ in empties):
                                continue
                            desc = descs.get(param)
                            if not isinstance(desc, str) or not desc:
                                continue
                            other_problems.extend(ds._check_descriptor(
                                param, value, desc, name))
                        if not desc_rejects and not other_problems:
                            detail = ", ".join(
                                f"{param}={value!r}" for param, value in empties)
                            issue = _issue(
                                name, "contract_empty_raises_conflict",
                                f"raises-context call passes empty input "
                                f"({detail}) but the public behavior explicitly "
                                f"allows/returns a result for empty input")
                            if issue not in blocking:
                                blocking.append(issue)
                    if _entry_rejects_only_non_str(entry):
                        all_str = bool(bound) and all(
                            ok and isinstance(value, str)
                            for value, ok in bound.values())
                        if all_str:
                            desc_problems = []
                            for param, (value, ok) in bound.items():
                                desc = descs.get(param)
                                if isinstance(desc, str) and desc:
                                    desc_problems.extend(ds._check_descriptor(
                                        param, value, desc, name))
                            if not desc_problems:
                                issue = _issue(
                                    name, "contract_type_only_raises_conflict",
                                    f"raises-context call passes a str input "
                                    f"{dict((p, v) for p, (v, _) in bound.items())!r}"
                                    f" but the public contract only rejects "
                                    f"non-str values")
                                if issue not in blocking:
                                    blocking.append(issue)
                    continue
                for param, (value, ok) in bound.items():
                    if not ok:
                        continue
                    desc = descs.get(param)
                    if not isinstance(desc, str) or not desc:
                        continue
                    for issue in ds._check_descriptor(
                            param, value, desc, name):
                        if issue not in blocking:
                            blocking.append(issue)
                    schema = cm.container_schema(desc)
                    names = schema.get("pair_names")
                    if schema.get("pair") and names \
                            and isinstance(value, (list, tuple)):
                        for idx, item in enumerate(value):
                            if not isinstance(item, (list, tuple)) \
                                    or len(item) != 2:
                                continue
                            for pos, pname in enumerate(names):
                                if pos >= len(item):
                                    continue
                                match = re.search(
                                    rf"\b{re.escape(pname)}\b\s*"
                                    r"(?:is|are|:)\s*(?:an?\s+)?"
                                    r"(list|tuple|dict|str|string|int|"
                                    r"integer|float|bool|boolean)\b",
                                    desc, re.I)
                                if not match:
                                    continue
                                typ = cm.TYPE_ALIAS.get(
                                    match.group(1).lower(), "")
                                endpoint = item[pos]
                                if typ == "int":
                                    good = isinstance(endpoint, int) \
                                        and not isinstance(endpoint, bool)
                                elif typ == "float":
                                    good = isinstance(
                                        endpoint, (int, float)) \
                                        and not isinstance(endpoint, bool)
                                else:
                                    good = _descriptor_type_ok(
                                        endpoint, typ)
                                if not good:
                                    issue = _issue(
                                        name,
                                        "contract_argument_type_mismatch",
                                        f"parameter {param!r}[{idx}] "
                                        f"{pname!r} must be {typ}, got "
                                        f"{type(endpoint).__name__}")
                                    if issue not in blocking:
                                        blocking.append(issue)
                                    break
    for issue in sac.secondary_assertion_problems(
            tests, contract).get("blocking") or []:
        if issue not in blocking:
            blocking.append(issue)
    return {"blocking": blocking, "warnings": []}
