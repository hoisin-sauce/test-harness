"""Safe deterministic imports and pure helper-evaluation support.

Imports are limited to a small deterministic standard-library allowlist and are
bound to opaque markers so unused imports never abort evaluation while any
actual use fails closed through the evaluator's unknown-path handling.  The
module also hosts the isolated literal cloning and sandboxed helper-call
wrapper used by assertion conflict checks.
"""
from __future__ import annotations

import ast
import bisect
import collections
import heapq
import itertools
import math
import re
import string
import time
import types


# -- shared pure-evaluator safety tables ------------------------------------
SAFE_MODULES = {"re": re, "math": math, "string": string}
SAFE_STR_METHODS = {
    "lower", "upper", "strip", "lstrip", "rstrip", "split", "rsplit",
    "startswith", "endswith", "replace", "find", "rfind", "count",
    "join", "partition", "rpartition", "splitlines", "capitalize",
    "title", "swapcase", "zfill", "isdigit", "isalpha", "isalnum",
    "isspace", "islower", "isupper", "casefold", "encode", "isascii",
}
SAFE_SEQ_METHODS = {
    "count", "index", "copy", "append", "extend", "insert", "pop",
    "remove", "clear", "reverse", "sort",
}
SAFE_DICT_METHODS = {
    "get", "keys", "values", "items", "copy", "pop", "setdefault",
    "clear", "update",
}
SAFE_MODULE_ATTRS = {
    "re": {"sub", "match", "fullmatch", "search", "findall", "finditer",
           "escape"},
    "math": {"floor", "ceil", "sqrt", "fabs", "isclose", "gcd", "lcm",
             "trunc", "isfinite", "isinf", "isnan"},
    "string": {"ascii_lowercase", "ascii_uppercase", "ascii_letters",
               "digits", "hexdigits", "octdigits", "punctuation",
               "whitespace", "printable"},
}
_SAFE_STR_METHODS = SAFE_STR_METHODS
_SAFE_SEQ_METHODS = SAFE_SEQ_METHODS
_SAFE_DICT_METHODS = SAFE_DICT_METHODS
_SAFE_MODULE_ATTRS = SAFE_MODULE_ATTRS


# -- safe deterministic import resolver -------------------------------------
ALLOWED_IMPORT_MODULES = frozenset({
    "bisect", "collections", "heapq", "itertools", "math", "re", "string",
})
_ALLOWED_MODULE_OBJECTS = {
    "bisect": bisect, "collections": collections, "heapq": heapq,
    "itertools": itertools, "math": math, "re": re, "string": string,
}


class PureImportUnsupported(Exception):
    """An import is outside the deterministic allowlist or unsafe shape."""


class PureImportedSymbol:
    """Opaque marker for an allowlisted imported name.

    Binding a marker keeps unused imports harmless; referencing the marker
    resolves to the evaluator's unknown value, so any use fails closed.
    """

    __slots__ = ("module", "name")

    def __init__(self, module: str, name: str) -> None:
        self.module = module
        self.name = name

    def __repr__(self) -> str:
        prefix = f"{self.module}." if self.module else ""
        return f"<imported {prefix}{self.name}>"


def _import_bound_names(stmt: ast.AST) -> list[str]:
    if isinstance(stmt, ast.Import):
        return [alias.asname or alias.name.split(".")[0]
                for alias in stmt.names]
    if isinstance(stmt, ast.ImportFrom):
        return [alias.asname or alias.name
                for alias in stmt.names if alias.name != "*"]
    return []


def resolve_import_bindings(stmt: ast.AST) -> dict[str, object]:
    """Return env bindings for a safe import statement or raise unsupported."""
    if isinstance(stmt, ast.Import):
        bindings: dict[str, object] = {}
        for alias in stmt.names:
            if alias.name not in ALLOWED_IMPORT_MODULES \
                    or not alias.name.isidentifier():
                raise PureImportUnsupported(alias.name)
            bound = alias.asname or alias.name
            if not bound.isidentifier():
                raise PureImportUnsupported(bound)
            bindings[bound] = PureImportedSymbol(alias.name, alias.name)
        if not bindings:
            raise PureImportUnsupported("empty import")
        return bindings
    if isinstance(stmt, ast.ImportFrom):
        if stmt.level != 0 or not stmt.module \
                or stmt.module not in ALLOWED_IMPORT_MODULES:
            raise PureImportUnsupported(str(stmt.module or ""))
        bindings = {}
        for alias in stmt.names:
            if alias.name == "*" or not alias.name.isidentifier() \
                    or not hasattr(_ALLOWED_MODULE_OBJECTS[stmt.module],
                                   alias.name):
                raise PureImportUnsupported(alias.name)
            bound = alias.asname or alias.name
            if not bound.isidentifier():
                raise PureImportUnsupported(bound)
            bindings[bound] = PureImportedSymbol(stmt.module, alias.name)
        if not bindings:
            raise PureImportUnsupported("empty from-import")
        return bindings
    raise PureImportUnsupported(type(stmt).__name__)


def apply_module_imports(tree: ast.Module, base_env: dict,
                         functions: dict, classes: dict) -> None:
    """Bind final module-level imports and shadowed local definitions."""
    final: dict[str, tuple[str, object]] = {}
    for stmt in getattr(tree, "body", []):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            final[stmt.name] = ("local", None)
            continue
        if not isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue
        bound_names = _import_bound_names(stmt)
        try:
            bindings = resolve_import_bindings(stmt)
        except PureImportUnsupported:
            bindings = {}
        for name in bound_names:
            value = bindings.get(name)
            if value is None:
                value = PureImportedSymbol("", name)
            final[name] = ("import", value)
    for name, (kind, value) in final.items():
        if kind == "local":
            continue
        base_env[name] = value
        functions.pop(name, None)
        classes.pop(name, None)


# -- literal cloning and helper evaluation sandbox --------------------------
class PureCloneUnsupported(Exception):
    """A value cannot be safely cloned for pure helper evaluation."""


class HelperEvalBudget:
    """Per-test caps and memoization for sandboxed helper evaluation."""

    __slots__ = ("remaining_evals", "remaining_steps", "deadline", "memo",
                 "max_eval_steps", "max_memo")

    def __init__(self, *, max_evals: int = 64,
                 max_total_steps: int = 24000,
                 max_eval_steps: int = 4000,
                 timeout_seconds: float = 2.0,
                 max_memo: int = 128) -> None:
        self.remaining_evals = int(max_evals)
        self.remaining_steps = int(max_total_steps)
        self.max_eval_steps = int(max_eval_steps)
        self.deadline = time.monotonic() + float(timeout_seconds)
        self.memo: dict[tuple, object] = {}
        self.max_memo = int(max_memo)

    def expired(self) -> bool:
        return time.monotonic() > self.deadline


HELPER_SKIP = object()

_MAX_CLONE_NODES = 4096
_MAX_CLONE_DEPTH = 32
_MAX_VALUE_NODES = 2048
_MAX_VALUE_DEPTH = 32
_RESOURCE_ERRORS = (MemoryError, RecursionError, OverflowError, StopIteration)
_CLONE_ERRORS = (PureCloneUnsupported,) + _RESOURCE_ERRORS
_UNPARSE_ERRORS = (ValueError, TypeError) + _RESOURCE_ERRORS


def _pure_eval_module():
    from . import pure_eval as pe
    return pe


def _clone_dict_value(mapping: dict, memo: dict, counter: list,
                      depth: int, pairs: list | None,
                      allow_special: bool) -> dict:
    ident = id(mapping)
    if ident in memo:
        return memo[ident]
    if depth > _MAX_CLONE_DEPTH:
        raise PureCloneUnsupported("clone depth limit")
    out: dict = {}
    memo[ident] = out
    if pairs is not None:
        pairs.append((mapping, out))
    for key, value in mapping.items():
        cloned_key = _clone_value(key, memo, counter, depth + 1, pairs,
                                  allow_special)
        out[cloned_key] = _clone_value(value, memo, counter, depth + 1,
                                       pairs, allow_special)
    return out


def _clone_value(value: object, memo: dict, counter: list, depth: int,
                 pairs: list | None, allow_special: bool) -> object:
    if depth > _MAX_CLONE_DEPTH:
        raise PureCloneUnsupported("clone depth limit")
    ident = id(value)
    if ident in memo:
        return memo[ident]
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, range):
        return value
    counter[0] += 1
    if counter[0] > _MAX_CLONE_NODES:
        raise PureCloneUnsupported("clone node limit")
    if isinstance(value, list):
        out_list: list = []
        memo[ident] = out_list
        out_list.extend(_clone_value(item, memo, counter, depth + 1, pairs,
                                     allow_special)
                        for item in value)
        return out_list
    if isinstance(value, tuple):
        items = tuple(_clone_value(item, memo, counter, depth + 1, pairs,
                                   allow_special)
                      for item in value)
        memo[ident] = items
        return items
    if isinstance(value, dict):
        return _clone_dict_value(value, memo, counter, depth, pairs,
                                 allow_special)
    if isinstance(value, set):
        out_set: set = set()
        memo[ident] = out_set
        for item in value:
            out_set.add(_clone_value(item, memo, counter, depth + 1, pairs,
                                     allow_special))
        return out_set
    if isinstance(value, frozenset):
        items = frozenset(_clone_value(item, memo, counter, depth + 1, pairs,
                                       allow_special)
                          for item in value)
        memo[ident] = items
        return items
    if isinstance(value, ast.AST):
        return value
    if isinstance(value, types.ModuleType) and allow_special:
        return value
    pe = _pure_eval_module()
    if value is pe.UNKNOWN and allow_special:
        return value
    if isinstance(value, PureImportedSymbol) and allow_special:
        return value
    if isinstance(value, pe.PureFunction) and allow_special:
        new_fn = pe.PureFunction(value.node, {}, value.defaults,
                                 value.kw_defaults)
        memo[ident] = new_fn
        new_fn.closure = _clone_dict_value(value.closure, memo, counter,
                                           depth + 1, pairs, allow_special)
        return new_fn
    if isinstance(value, pe.PureClass) and allow_special:
        new_cls = pe.PureClass(value.node, {})
        memo[ident] = new_cls
        new_cls.closure = _clone_dict_value(value.closure, memo, counter,
                                            depth + 1, pairs, allow_special)
        return new_cls
    if isinstance(value, pe.PureInstance) and allow_special:
        new_inst = object.__new__(pe.PureInstance)
        memo[ident] = new_inst
        new_inst.cls = _clone_value(value.cls, memo, counter, depth + 1,
                                    pairs, allow_special)
        new_inst.attrs = _clone_dict_value(value.attrs, memo, counter,
                                           depth + 1, pairs, allow_special)
        return new_inst
    if isinstance(value, pe.PureBoundMethod) and allow_special:
        new_bound = object.__new__(pe.PureBoundMethod)
        memo[ident] = new_bound
        new_bound.func = _clone_value(value.func, memo, counter, depth + 1,
                                      pairs, allow_special)
        new_bound.env = _clone_dict_value(value.env, memo, counter,
                                          depth + 1, pairs, allow_special)
        return new_bound
    raise PureCloneUnsupported(type(value).__name__)


def clone_literal_pair(constants: dict, row: dict
                       ) -> tuple[dict, dict] | None:
    """Return isolated copies of constants and row preserving aliases."""
    memo: dict = {}
    counter = [0]
    try:
        copied_constants = _clone_value(
            dict(constants), memo, counter, 0, None, False)
        copied_row = _clone_value(dict(row), memo, counter, 0, None, False)
    except _CLONE_ERRORS:
        return None
    if not isinstance(copied_constants, dict) \
            or not isinstance(copied_row, dict):
        return None
    return copied_constants, copied_row


def is_concrete_value(value: object) -> bool:
    """True for definite primitive/container values with no NaN or markers."""
    counter = [0]
    return _is_concrete(value, 0, counter)


def _is_concrete(value: object, depth: int, counter: list) -> bool:
    if depth > _MAX_VALUE_DEPTH:
        return False
    counter[0] += 1
    if counter[0] > _MAX_VALUE_NODES:
        return False
    if value is None or isinstance(value, (bool, int, str, bytes)):
        return True
    if isinstance(value, float):
        return value == value
    if isinstance(value, (list, tuple)):
        return all(_is_concrete(item, depth + 1, counter) for item in value)
    if isinstance(value, dict):
        return all(_is_concrete(k, depth + 1, counter)
                   and _is_concrete(v, depth + 1, counter)
                   for k, v in value.items())
    if isinstance(value, (set, frozenset)):
        return all(_is_concrete(item, depth + 1, counter) for item in value)
    return False


def _stable_repr(value: object, depth: int = 0, counter: list | None = None
                 ) -> str | None:
    if counter is None:
        counter = [0]
    if depth > _MAX_VALUE_DEPTH:
        return None
    counter[0] += 1
    if counter[0] > _MAX_VALUE_NODES:
        return None
    if value is None:
        return "None"
    if isinstance(value, bool):
        return f"bool:{value!r}"
    if isinstance(value, int):
        return f"int:{value!r}"
    if isinstance(value, float):
        return f"float:{value!r}"
    if isinstance(value, str):
        return f"str:{value!r}"
    if isinstance(value, bytes):
        return f"bytes:{value!r}"
    if isinstance(value, (list, tuple)):
        parts = [_stable_repr(item, depth + 1, counter) for item in value]
        if any(part is None for part in parts):
            return None
        return f"{type(value).__name__}:[{','.join(parts)}]"
    if isinstance(value, dict):
        entries = []
        for key, item in value.items():
            k_part = _stable_repr(key, depth + 1, counter)
            v_part = _stable_repr(item, depth + 1, counter)
            if k_part is None or v_part is None:
                return None
            entries.append(f"{k_part}={v_part}")
        entries.sort()
        return "dict:{" + ",".join(entries) + "}"
    if isinstance(value, (set, frozenset)):
        parts = [_stable_repr(item, depth + 1, counter) for item in value]
        if any(part is None for part in parts):
            return None
        parts.sort()
        return f"{type(value).__name__}:{{{','.join(parts)}}}"
    return None


def stable_value_repr(value: object) -> str | None:
    """Deterministic type-and-value rendering for concrete values."""
    if not is_concrete_value(value):
        return None
    return _stable_repr(value)


def render_concrete_value(value: object) -> str:
    """Readable deterministic rendering for diagnostics."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(render_concrete_value(x) for x in value) + "]"
    if isinstance(value, tuple):
        body = ", ".join(render_concrete_value(x) for x in value)
        if len(value) == 1:
            body += ","
        return f"({body})"
    if isinstance(value, dict):
        parts = [
            f"{render_concrete_value(k)}: {render_concrete_value(v)}"
            for k, v in value.items()
        ]
        parts.sort()
        return "{" + ", ".join(parts) + "}"
    if isinstance(value, (set, frozenset)):
        parts = sorted(render_concrete_value(x) for x in value)
        label = "set" if isinstance(value, set) else "frozenset"
        return f"{label}([" + ", ".join(parts) + "])"
    return repr(value)


def _stable_env_key(env: dict) -> str | None:
    pe = _pure_eval_module()
    ignored = (types.ModuleType, PureImportedSymbol, ast.AST)
    unstable = (pe.PureFunction, pe.PureClass, pe.PureInstance,
                pe.PureBoundMethod)
    entries: list[str] = []
    for key in sorted(env):
        if not isinstance(key, str):
            return None
        value = env[key]
        if value is pe.UNKNOWN or isinstance(value, ignored):
            continue
        if isinstance(value, unstable):
            return None
        if not is_concrete_value(value):
            return None
        rendered = _stable_repr(value)
        if rendered is None:
            return None
        entries.append(f"{key}={rendered}")
    return "|".join(entries)


def _closure_key(closure: dict, known_ids: set[int]) -> str | None:
    pe = _pure_eval_module()
    entries: list[str] = []
    for key in sorted(closure):
        if not isinstance(key, str):
            return None
        value = closure[key]
        if value is pe.UNKNOWN or isinstance(value, (ast.AST,
                                                     PureImportedSymbol)):
            continue
        if isinstance(value, types.ModuleType):
            entries.append(f"{key}=module:{value.__name__}")
            continue
        if isinstance(value, (pe.PureFunction, pe.PureClass)):
            if id(value) in known_ids:
                continue
            return None
        if isinstance(value, (pe.PureInstance, pe.PureBoundMethod)):
            return None
        if not is_concrete_value(value):
            return None
        rendered = _stable_repr(value)
        if rendered is None:
            return None
        entries.append(f"{key}={rendered}")
    return "|".join(entries)


def _definitions_key(evaluator: object) -> str | None:
    pe = _pure_eval_module()
    items: list[tuple[str, str, object]] = []
    known_ids: set[int] = set()
    for attr in ("functions", "classes"):
        mapping = getattr(evaluator, attr, None) or {}
        for name in sorted(mapping):
            obj = mapping[name]
            known_ids.add(id(obj))
            items.append((attr, name, obj))
    parts: list[str] = []
    for attr, name, obj in items:
        node = getattr(obj, "node", None)
        if node is None:
            return None
        try:
            source = ast.unparse(node)
        except _UNPARSE_ERRORS:
            return None
        closure = getattr(obj, "closure", None)
        if not isinstance(closure, dict):
            return None
        closure_key = _closure_key(closure, known_ids)
        if closure_key is None:
            return None
        parts.append(f"{attr}:{name}:{source}:{closure_key}")
    return "\n".join(parts)


def _clone_cached_value(value: object) -> object:
    try:
        return _clone_value(value, {}, [0], 0, None, False)
    except _CLONE_ERRORS:
        return HELPER_SKIP


def _value_changed(original: object, cloned: object) -> bool:
    if isinstance(original, dict):
        if not isinstance(cloned, dict) or original.keys() != cloned.keys():
            return True
        return any(_value_changed(original[k], cloned[k]) for k in original)
    if isinstance(original, list):
        if not isinstance(cloned, list) or len(original) != len(cloned):
            return True
        return any(_value_changed(a, b)
                   for a, b in zip(original, cloned))
    if isinstance(original, tuple):
        if not isinstance(cloned, tuple) or len(original) != len(cloned):
            return True
        return any(_value_changed(a, b)
                   for a, b in zip(original, cloned))
    if isinstance(original, (set, frozenset)):
        return type(original) is not type(cloned) or original != cloned
    if isinstance(original, float):
        if not isinstance(cloned, float):
            return True
        if original != original and cloned != cloned:
            return False
        return original != cloned
    if original is None or isinstance(original, (bool, int, str, bytes)):
        return type(original) is not type(cloned) or original != cloned
    return False


def evaluate_helper_expression(evaluator: object, expr: ast.AST, env: dict,
                               budget: HelperEvalBudget, *,
                               helper_source: str = "") -> object:
    """Evaluate one helper-call expression on an isolated copy of the env.

    Returns ``HELPER_SKIP`` for any unsupported, mutating, non-deterministic,
    resource-limited, or error path so callers skip instead of guessing.
    """
    if budget.remaining_evals <= 0 or budget.remaining_steps <= 0 \
            or budget.expired():
        return HELPER_SKIP
    try:
        expr_source = ast.unparse(expr)
    except _UNPARSE_ERRORS:
        return HELPER_SKIP
    try:
        env_key = _stable_env_key(env)
        if env_key is None:
            return HELPER_SKIP
        definitions_key = _definitions_key(evaluator)
    except _RESOURCE_ERRORS:
        return HELPER_SKIP
    memo_key: tuple | None = None
    if definitions_key is not None:
        memo_key = (helper_source, expr_source, env_key, definitions_key)
        if memo_key in budget.memo:
            cached = _clone_cached_value(budget.memo[memo_key])
            return cached
    pe = _pure_eval_module()
    memo: dict = {}
    pairs: list = []
    counter = [0]
    try:
        sandbox_env = _clone_value(env, memo, counter, 0, pairs, True)
        sandbox_funcs = {}
        for name, fn in getattr(evaluator, "functions", {}).items():
            sandbox_funcs[name] = _clone_value(
                fn, memo, counter, 0, pairs, True)
        sandbox_classes = {}
        for name, cls in getattr(evaluator, "classes", {}).items():
            sandbox_classes[name] = _clone_value(
                cls, memo, counter, 0, pairs, True)
    except _CLONE_ERRORS:
        return HELPER_SKIP
    if not isinstance(sandbox_env, dict):
        return HELPER_SKIP
    budget.remaining_evals -= 1
    max_steps = min(budget.max_eval_steps, budget.remaining_steps)
    if max_steps <= 0:
        return HELPER_SKIP
    sandbox = pe.PureEvaluator(
        sandbox_env, functions=sandbox_funcs, classes=sandbox_classes,
        max_steps=max_steps, max_depth=12, deadline=budget.deadline)
    try:
        value = sandbox.eval_expr(expr, sandbox_env)
    except pe.SANDBOX_ERRORS:
        budget.remaining_steps = max(
            0, budget.remaining_steps - int(sandbox.steps))
        return HELPER_SKIP
    budget.remaining_steps = max(
        0, budget.remaining_steps - int(sandbox.steps))
    if sandbox.saw_unordered_iteration:
        return HELPER_SKIP
    try:
        changed = any(_value_changed(original, cloned)
                      for original, cloned in pairs)
    except _RESOURCE_ERRORS:
        return HELPER_SKIP
    if changed:
        return HELPER_SKIP
    try:
        concrete = is_concrete_value(value)
    except _RESOURCE_ERRORS:
        return HELPER_SKIP
    if not concrete:
        return HELPER_SKIP
    if memo_key is not None and len(budget.memo) < budget.max_memo:
        cached = _clone_cached_value(value)
        if cached is not HELPER_SKIP:
            budget.memo[memo_key] = cached
    return value
