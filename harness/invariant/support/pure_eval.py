"""Bounded pure-Python interpreter for test-local helper verification.

This module evaluates only deterministic pure expressions and straight-line
test-local helper code over literal/parametrized values.  It never imports or
calls target implementation code, filesystem/network/time/random facilities,
or unknown external objects.  Unsupported constructs yield ``UNKNOWN`` so
callers skip rather than guess.
"""
from __future__ import annotations

import ast
import re
import time
import types
from collections.abc import Iterable

from .pure_imports import (
    SAFE_MODULES, PureImportUnsupported, PureImportedSymbol,
    apply_module_imports, resolve_import_bindings,
    _SAFE_DICT_METHODS, _SAFE_MODULE_ATTRS, _SAFE_SEQ_METHODS,
    _SAFE_STR_METHODS,
)
from .pure_runtime import (
    UNKNOWN, PureEvalLimit, PureEvalError, _UnknownPath, _Fallthrough,
    PureFunction, PureClass, PureInstance, PureBoundMethod,
    _NO_RETURN, _BreakLoop, _ContinueLoop, MAX_ITEMS, MAX_SEQ_LEN,
    apply_binary, bounded_list, check_result_size, contains_instance,
    check_regex_call, UnsupportedOperator, UnsafeOperation,
)


PURE_VALUE_ERRORS = (
    TypeError, ValueError, KeyError, IndexError, AttributeError,
    ArithmeticError, RuntimeError, RecursionError, OverflowError,
    re.error, MemoryError, StopIteration,
)
SANDBOX_ERRORS = (
    PureEvalError, PureEvalLimit, _UnknownPath,
) + PURE_VALUE_ERRORS
_MAX_ITEMS = MAX_ITEMS
_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "chr": chr,
    "dict": dict, "divmod": divmod, "enumerate": enumerate, "float": float,
    "int": int, "iter": iter, "len": len, "list": list, "max": max,
    "min": min, "next": next, "ord": ord, "range": range, "repr": repr,
    "reversed": reversed, "round": round, "set": set, "slice": slice,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "isinstance": isinstance,
}

def _safe_iter_values(value: object) -> list:
    if isinstance(value, PureInstance) or value is UNKNOWN:
        raise _UnknownPath()
    if isinstance(value, (str, bytes, bytearray, list, tuple, set,
                          frozenset, dict)):
        if len(value) > _MAX_ITEMS:
            raise PureEvalLimit("iterable too large")
        return list(value)
    if isinstance(value, range):
        if len(value) > _MAX_ITEMS:
            raise PureEvalLimit("range too large")
        return list(value)
    if isinstance(value, (map, filter, zip, enumerate, reversed, Iterable)):
        out: list = []
        try:
            for item in value:
                out.append(item)
                if len(out) > _MAX_ITEMS:
                    raise PureEvalLimit("iterator too large")
        except PureEvalError:
            raise
        except TypeError:
            raise _UnknownPath()
        except StopIteration:
            pass
        return out
    raise _UnknownPath()


def _assign_target(self, target: ast.AST, value: object, env: dict) -> None:
    if isinstance(target, ast.Name):
        env[target.id] = value
        return
    if isinstance(target, (ast.Tuple, ast.List)):
        if isinstance(value, (str, bytes, dict, set, frozenset)) \
                or not isinstance(value, (list, tuple)):
            if not isinstance(value, Iterable) or isinstance(
                    value, (str, bytes, dict, set, frozenset)):
                raise PureEvalError(ValueError(
                    "cannot unpack non-iterable value"))
            value = bounded_list(value)
        elts = list(target.elts)
        star_indices = [
            i for i, e in enumerate(elts) if isinstance(e, ast.Starred)]
        if not star_indices:
            if len(elts) != len(value):
                raise PureEvalError(ValueError(
                    f"expected {len(elts)} values to unpack, got {len(value)}"))
            for elt, val in zip(elts, value):
                self.assign_target(elt, val, env)
            return
        if len(star_indices) > 1:
            raise _UnknownPath()
        star = star_indices[0]
        before = star
        after = len(elts) - star - 1
        if len(value) < before + after:
            raise PureEvalError(ValueError("not enough values to unpack"))
        for i in range(before):
            self.assign_target(elts[i], value[i], env)
        if after:
            for i in range(after):
                self.assign_target(
                    elts[star + 1 + i], value[len(value) - after + i], env)
        self.assign_target(
            elts[star].value,
            bounded_list(value[before:len(value) - after if after else None]),
            env)
        return
    if isinstance(target, ast.Starred):
        self.assign_target(target.value, bounded_list(value), env)
        return
    if isinstance(target, ast.Attribute):
        base = self.eval_expr(target.value, env)
        if isinstance(base, PureInstance):
            base.attrs[target.attr] = value
            return
        raise _UnknownPath()
    if isinstance(target, ast.Subscript):
        base = self.eval_expr(target.value, env)
        key = self.eval_expr(target.slice, env)
        if key is UNKNOWN:
            raise _UnknownPath()
        if isinstance(base, (list, dict)):
            try:
                base[key] = value
            except PURE_VALUE_ERRORS as exc:
                raise PureEvalError(exc) from exc
            return
        raise _UnknownPath()
    raise _UnknownPath()


class PureEvaluator:
    def __init__(self, env: dict | None = None, *,
                 functions: dict[str, PureFunction] | None = None,
                 classes: dict[str, PureClass] | None = None,
                 max_steps: int = 4000, max_depth: int = 12,
                 deadline: float | None = None) -> None:
        self.env: dict[str, object] = dict(env or {})
        self.functions: dict[str, PureFunction] = dict(functions or {})
        self.classes: dict[str, PureClass] = dict(classes or {})
        for name, node in self.env.items():
            if isinstance(node, ast.FunctionDef):
                self.functions[name] = PureFunction(node, self.env)
            elif isinstance(node, ast.ClassDef):
                self.classes[name] = PureClass(node, self.env)
        self.steps = 0
        self.max_steps = int(max_steps)
        self.max_depth = int(max_depth)
        self.depth = 0
        self.deadline = deadline
        self.saw_unordered_iteration = False

    # -- budget -----------------------------------------------------------
    def _step(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise PureEvalLimit("evaluation step limit reached")
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise PureEvalLimit("evaluation deadline reached")

    def _truth(self, value: object) -> bool:
        if value is UNKNOWN or contains_instance(value):
            raise _UnknownPath()
        try:
            return bool(value)
        except PURE_VALUE_ERRORS as exc:
            raise PureEvalError(exc) from exc

    def _iter_values(self, value: object) -> list:
        if isinstance(value, (set, frozenset)):
            self.saw_unordered_iteration = True
        return _safe_iter_values(value)

    def assign_target(self, target: ast.AST, value: object,
                      env: dict) -> None:
        _assign_target(self, target, value, env)

    # -- attributes / calls ------------------------------------------------
    def _instance_method(self, inst: PureInstance, attr: str):
        fn = inst.cls.methods.get(attr)
        if fn is None:
            return UNKNOWN
        closure = dict(inst.cls.closure)
        closure["__class__"] = inst.cls
        closure["self"] = inst
        return PureBoundMethod(
            PureFunction(fn, closure, fn.args.defaults,
                         list(fn.args.kw_defaults)), closure)

    def _eval_attribute(self, node: ast.Attribute, env: dict):
        base = self.eval_expr(node.value, env)
        if base is UNKNOWN:
            raise _UnknownPath()
        attr = node.attr
        if isinstance(base, PureInstance):
            if attr.startswith("__") and attr.endswith("__"):
                raise _UnknownPath()
            if attr in base.attrs:
                return base.attrs[attr]
            bound = self._instance_method(base, attr)
            if bound is not UNKNOWN:
                return bound
            raise PureEvalError(AttributeError(attr))
        if isinstance(base, types.ModuleType):
            allowed = _SAFE_MODULE_ATTRS.get(base.__name__)
            if allowed and attr in allowed:
                return getattr(base, attr)
            raise _UnknownPath()
        if isinstance(base, re.Match) and attr in (
                "group", "groups", "start", "end", "span"):
            return getattr(base, attr)
        # Safe builtin value methods are resolved only when called; return
        # the bound Python method for expression use if allowed.
        if isinstance(base, str) and attr in _SAFE_STR_METHODS:
            return getattr(base, attr)
        if isinstance(base, (list, tuple)) and attr in _SAFE_SEQ_METHODS:
            return getattr(base, attr)
        if isinstance(base, dict) and attr in _SAFE_DICT_METHODS:
            return getattr(base, attr)
        if isinstance(base, set) and attr in {"copy", "add", "discard",
                                               "remove", "clear", "update"}:
            return getattr(base, attr)
        raise _UnknownPath()

    def _call_local(self, fn: PureFunction, args: list, kwargs: dict):
        if self.depth >= self.max_depth:
            raise PureEvalLimit("recursion depth limit reached")
        if fn.is_lambda:
            fn_node = fn.node
            params_node = fn_node.args
            body = fn_node.body
            is_lambda = True
        else:
            fn_node = fn.node
            params_node = fn_node.args
            body = fn_node.body
            is_lambda = False
        local = dict(fn.closure)
        # Bind positional-only / normal positional args.
        posonly = list(getattr(params_node, "posonlyargs", []))
        positional = posonly + list(params_node.args)
        defaults = list(fn.defaults)
        first_default = len(positional) - len(defaults)
        idx = 0
        for pidx, arg in enumerate(positional):
            if idx < len(args):
                local[arg.arg] = args[idx]
                idx += 1
            elif arg.arg in kwargs:
                local[arg.arg] = kwargs.pop(arg.arg)
            elif pidx >= first_default:
                local[arg.arg] = self.eval_expr(
                    defaults[pidx - first_default], fn.closure)
            else:
                raise PureEvalError(TypeError(
                    f"missing required argument {arg.arg!r}"))
        if idx < len(args):
            if params_node.vararg is not None:
                local[params_node.vararg.arg] = tuple(args[idx:])
            else:
                raise PureEvalError(TypeError("too many positional arguments"))
        else:
            if params_node.vararg is not None:
                local[params_node.vararg.arg] = ()
        for kwarg, default in zip(params_node.kwonlyargs,
                                  fn.kw_defaults):
            if kwarg.arg in kwargs:
                local[kwarg.arg] = kwargs.pop(kwarg.arg)
            elif default is not None:
                local[kwarg.arg] = self.eval_expr(default, fn.closure)
            else:
                raise PureEvalError(TypeError(
                    f"missing required keyword argument {kwarg.arg!r}"))
        if params_node.kwarg is not None:
            local[params_node.kwarg.arg] = dict(kwargs)
        elif kwargs:
            raise PureEvalError(TypeError(
                f"unexpected keyword argument {next(iter(kwargs))!r}"))
        self.depth += 1
        try:
            if is_lambda:
                return self.eval_expr(body, local)
            result = self.exec_block(body, local, allow_fallthrough=True)
            return None if result is _NO_RETURN else result
        finally:
            self.depth -= 1

    def _resolve_builtin_class_base(self, cls: PureClass,
                                    seen: set[int]) -> str:
        if id(cls) in seen:
            raise _UnknownPath()
        seen.add(id(cls))
        if cls.methods or cls.node.keywords or len(cls.node.bases) != 1:
            raise _UnknownPath()
        for stmt in cls.node.body:
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(
                    stmt.value, ast.Constant) and isinstance(
                    stmt.value.value, str):
                continue
            raise _UnknownPath()
        base_node = cls.node.bases[0]
        if isinstance(base_node, (ast.Starred, ast.Subscript)):
            raise _UnknownPath()
        try:
            base = self.eval_expr(base_node, cls.closure)
        except SANDBOX_ERRORS:
            raise _UnknownPath()
        if isinstance(base, PureClass):
            return self._resolve_builtin_class_base(base, seen)
        if isinstance(base, str) and base in (
                "str", "int", "float", "bool", "list", "tuple",
                "dict", "set"):
            return base
        raise _UnknownPath()

    def _construct_local_class(self, cls: PureClass, args: list,
                               kwargs: dict):
        if cls.node.bases:
            return self._call_callable(
                self._resolve_builtin_class_base(cls, set()), args, kwargs)
        inst = PureInstance(cls)
        init = cls.methods.get("__init__")
        if init is not None:
            closure = dict(cls.closure)
            closure["__class__"] = cls
            self._call_local(
                PureFunction(init, closure, init.args.defaults,
                             list(init.args.kw_defaults)),
                [inst] + list(args), dict(kwargs))
        elif args or kwargs:
            raise PureEvalError(TypeError("constructor takes no arguments"))
        return inst

    def _call_callable(self, func: object, args: list, kwargs: dict):
        if func is UNKNOWN:
            raise _UnknownPath()
        if isinstance(func, PureFunction):
            return self._call_local(func, list(args), dict(kwargs))
        if isinstance(func, PureBoundMethod):
            return self._call_bound(func, args, kwargs)
        if isinstance(func, PureClass):
            return self._construct_local_class(func, args, kwargs)
        if isinstance(func, PureImportedSymbol):
            raise _UnknownPath()
        if isinstance(func, str) and func in _SAFE_BUILTINS:
            if any(contains_instance(a) for a in args) or any(
                    contains_instance(v) for v in kwargs.values()):
                raise _UnknownPath()
            fn = _SAFE_BUILTINS[func]
            if func in ("list", "tuple", "iter", "enumerate", "reversed",
                        "str", "repr") and any(
                    isinstance(a, (set, frozenset)) for a in args):
                self.saw_unordered_iteration = True

            def wrap(value):
                if isinstance(value, (PureFunction, PureClass,
                                      PureBoundMethod)):
                    return lambda *a, **kw: self._call_callable(
                        value, list(a), dict(kw))
                return value

            if func == "isinstance" and len(args) == 2:
                types = {"list": list, "tuple": tuple, "dict": dict,
                         "str": str, "int": int, "float": float,
                         "bool": bool, "set": set}
                if isinstance(args[1], PureClass):
                    raise _UnknownPath()
                if args[1] in types:
                    args = [args[0], types[args[1]]]
            args = [wrap(a) for a in args]
            kwargs = {k: wrap(v) for k, v in kwargs.items()}
            try:
                out = fn(*args, **kwargs)
            except PureEvalError:
                raise
            except PURE_VALUE_ERRORS as exc:
                raise PureEvalError(exc) from exc
            # Normalize large lazy iterables to bounded snapshots.
            if isinstance(out, range) and len(out) > _MAX_ITEMS:
                raise PureEvalLimit("range result too large")
            if isinstance(out, (map, filter, zip, enumerate)):
                out = self._iter_values(out)
            check_result_size(out)
            return out
        if callable(func):
            if contains_instance(getattr(func, "__self__", None)) or any(
                    contains_instance(a) for a in args) or any(
                    contains_instance(v) for v in kwargs.values()):
                raise _UnknownPath()
            # Bound methods on safe builtin values.
            if getattr(func, "__name__", "") in ("join", "list", "tuple") \
                    and any(isinstance(a, (set, frozenset))
                            for a in args):
                self.saw_unordered_iteration = True
            try:
                check_regex_call(func, args, kwargs)
            except UnsafeOperation:
                raise _UnknownPath()
            try:
                out = func(*args, **kwargs)
            except PureEvalError:
                raise
            except PURE_VALUE_ERRORS as exc:
                raise PureEvalError(exc) from exc
            check_result_size(out)
            return out
        raise _UnknownPath()

    def _call_bound(self, bound: PureBoundMethod, args: list, kwargs: dict):
        return self._call_local(
            bound.func, [bound.env.get("self", UNKNOWN)] + list(args),
            dict(kwargs))

    def eval_expr(self, node: ast.AST | None, env: dict | None = None):
        self._step()
        env = self.env if env is None else env
        if node is None:
            return None
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                val = env[node.id]
                if isinstance(val, ast.FunctionDef):
                    return PureFunction(val, env, val.args.defaults,
                                        list(val.args.kw_defaults))
                if isinstance(val, PureImportedSymbol):
                    return UNKNOWN
                return val
            if node.id in self.functions:
                return self.functions[node.id]
            if node.id in self.classes:
                return self.classes[node.id]
            if node.id in ("True", "False", "None"):
                return {"True": True, "False": False, "None": None}[node.id]
            if node.id in _SAFE_BUILTINS:
                return node.id
            if node.id in ("__name__",):
                return "__main__"
            return UNKNOWN
        if isinstance(node, ast.Lambda):
            return PureFunction(node, dict(env), node.args.defaults,
                                list(node.args.kw_defaults))
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            vals = []
            for elt in node.elts:
                if isinstance(elt, ast.Starred):
                    inner = self.eval_expr(elt.value, env)
                    vals.extend(self._iter_values(inner))
                else:
                    vals.append(self.eval_expr(elt, env))
            if any(v is UNKNOWN for v in vals):
                raise _UnknownPath()
            if isinstance(node, ast.Tuple):
                return tuple(vals)
            if isinstance(node, ast.List):
                return list(vals)
            try:
                return set(vals)
            except TypeError as exc:
                raise PureEvalError(exc) from exc
        if isinstance(node, ast.Dict):
            out = {}
            for key, val in zip(node.keys, node.values):
                if key is None:
                    inner = self.eval_expr(val, env)
                    if not isinstance(inner, dict):
                        raise _UnknownPath()
                    out.update(inner)
                    continue
                kv = self.eval_expr(key, env)
                vv = self.eval_expr(val, env)
                if kv is UNKNOWN or vv is UNKNOWN:
                    raise _UnknownPath()
                try:
                    out[kv] = vv
                except TypeError as exc:
                    raise PureEvalError(exc) from exc
            return out
        if isinstance(node, ast.Slice):
            parts = [
                None if x is None else self.eval_expr(x, env)
                for x in (node.lower, node.upper, node.step)]
            if any(v is UNKNOWN for v in parts):
                raise _UnknownPath()
            return slice(*parts)
        if isinstance(node, ast.UnaryOp):
            val = self.eval_expr(node.operand, env)
            if val is UNKNOWN or contains_instance(val):
                raise _UnknownPath()
            if isinstance(node.op, ast.Not):
                return not self._truth(val)
            try:
                if isinstance(node.op, ast.UAdd):
                    return +val
                if isinstance(node.op, ast.USub):
                    return -val
                if isinstance(node.op, ast.Invert):
                    return ~val
            except PURE_VALUE_ERRORS as exc:
                raise PureEvalError(exc) from exc
            raise _UnknownPath()
        if isinstance(node, ast.BinOp):
            left = self.eval_expr(node.left, env)
            right = self.eval_expr(node.right, env)
            if left is UNKNOWN or right is UNKNOWN:
                raise _UnknownPath()
            if contains_instance(left) or contains_instance(right):
                raise _UnknownPath()
            try:
                return apply_binary(node.op, left, right)
            except PureEvalLimit:
                raise
            except UnsupportedOperator:
                raise _UnknownPath()
            except PURE_VALUE_ERRORS as exc:
                raise PureEvalError(exc) from exc
        if isinstance(node, ast.Subscript):
            base = self.eval_expr(node.value, env)
            idx = self.eval_expr(node.slice, env)
            if base is UNKNOWN or idx is UNKNOWN:
                raise _UnknownPath()
            if contains_instance(base) or contains_instance(idx):
                raise _UnknownPath()
            try:
                out = base[idx]
                check_result_size(out)
                return out
            except PURE_VALUE_ERRORS as exc:
                raise PureEvalError(exc) from exc
        if isinstance(node, ast.Compare):
            left = self.eval_expr(node.left, env)
            if left is UNKNOWN:
                raise _UnknownPath()
            cur = left
            for op, comp in zip(node.ops, node.comparators):
                right = self.eval_expr(comp, env)
                if right is UNKNOWN:
                    raise _UnknownPath()
                try:
                    if isinstance(op, ast.Is):
                        ok = cur is right
                    elif isinstance(op, ast.IsNot):
                        ok = cur is not right
                    else:
                        if contains_instance(cur) or contains_instance(right):
                            raise _UnknownPath()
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
                        else:
                            raise _UnknownPath()
                except _UnknownPath:
                    raise
                except PURE_VALUE_ERRORS as exc:
                    raise PureEvalError(exc) from exc
                if not ok:
                    return False
                cur = right
            return True
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                last = True
                for item in node.values:
                    val = self.eval_expr(item, env)
                    last = val
                    if not self._truth(val):
                        return val
                return last
            if isinstance(node.op, ast.Or):
                last = False
                for item in node.values:
                    val = self.eval_expr(item, env)
                    last = val
                    if self._truth(val):
                        return val
                return last
            raise _UnknownPath()
        if isinstance(node, ast.IfExp):
            test = self.eval_expr(node.test, env)
            return self.eval_expr(
                node.body if self._truth(test) else node.orelse, env)
        if isinstance(node, ast.NamedExpr):
            val = self.eval_expr(node.value, env)
            self.assign_target(node.target, val, env)
            return val
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp,
                             ast.DictComp)):
            results = self._eval_comprehension(node, env)
            if isinstance(node, ast.SetComp):
                try:
                    return set(results)
                except TypeError as exc:
                    raise PureEvalError(exc) from exc
            if isinstance(node, ast.DictComp):
                return dict(results)
            return results
        if isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            for value in node.values:
                if isinstance(value, ast.Constant) and isinstance(
                        value.value, str):
                    parts.append(value.value)
                elif isinstance(value, ast.FormattedValue):
                    if value.conversion != -1 \
                            or value.format_spec is not None:
                        raise _UnknownPath()
                    val = self.eval_expr(value.value, env)
                    if val is UNKNOWN or contains_instance(val):
                        raise _UnknownPath()
                    try:
                        parts.append(format(val))
                    except PURE_VALUE_ERRORS as exc:
                        raise PureEvalError(exc) from exc
                else:
                    raise _UnknownPath()
            out = "".join(parts)
            check_result_size(out)
            return out
        if isinstance(node, ast.Attribute):
            return self._eval_attribute(node, env)
        if isinstance(node, ast.Call):
            return self._eval_call(node, env)
        raise _UnknownPath()

    def _eval_call(self, node: ast.Call, env: dict):
        func = self.eval_expr(node.func, env)
        args: list = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                val = self.eval_expr(arg.value, env)
                args.extend(self._iter_values(val))
            else:
                args.append(self.eval_expr(arg, env))
        kwargs: dict = {}
        for kw in node.keywords:
            if kw.arg is None:
                val = self.eval_expr(kw.value, env)
                if not isinstance(val, dict):
                    raise _UnknownPath()
                kwargs.update(val)
            else:
                kwargs[kw.arg] = self.eval_expr(kw.value, env)
        if any(a is UNKNOWN for a in args) or any(
                v is UNKNOWN for v in kwargs.values()):
            raise _UnknownPath()
        return self._call_callable(func, args, kwargs)

    def _eval_comprehension(self, node: ast.AST, env: dict) -> list:
        results: list = []
        comp_env = dict(env)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            generators = node.generators
            element = node.elt
        else:
            generators = node.generators
            element = (node.key, node.value)
        self._walk_comprehension(
            generators, 0, comp_env, element, results,
            dict_mode=isinstance(node, ast.DictComp))
        if len(results) > _MAX_ITEMS:
            raise PureEvalLimit("comprehension too large")
        return results

    def _walk_comprehension(self, generators, idx: int, env: dict,
                            element, results: list,
                            *, dict_mode: bool = False) -> None:
        self._step()
        if idx >= len(generators):
            if dict_mode:
                key, val = element
                kv = self.eval_expr(key, env)
                vv = self.eval_expr(val, env)
                if kv is UNKNOWN or vv is UNKNOWN:
                    raise _UnknownPath()
                results.append((kv, vv))
            else:
                val = self.eval_expr(element, env)
                if val is UNKNOWN:
                    raise _UnknownPath()
                results.append(val)
                if len(results) > _MAX_ITEMS:
                    raise PureEvalLimit("comprehension too large")
            return
        gen = generators[idx]
        if getattr(gen, "is_async", 0):
            raise _UnknownPath()
        iterable = self.eval_expr(gen.iter, env)
        if iterable is UNKNOWN:
            raise _UnknownPath()
        values = self._iter_values(iterable)
        for item in values:
            local = dict(env)
            self.assign_target(gen.target, item, local)
            ok = True
            for cond in gen.ifs:
                cv = self.eval_expr(cond, local)
                if not self._truth(cv):
                    ok = False
                    break
            if not ok:
                continue
            self._walk_comprehension(
                generators, idx + 1, local, element, results,
                dict_mode=dict_mode)

    # -- statements --------------------------------------------------------
    def exec_block(self, stmts: list[ast.stmt], env: dict,
                   *, allow_fallthrough: bool = True,
                   max_loop_iterations: int = _MAX_ITEMS):
        for stmt in stmts:
            self._step()
            if isinstance(stmt, ast.Return):
                if stmt.value is None:
                    return None
                return self.eval_expr(stmt.value, env)

            if isinstance(stmt, ast.Expr):
                val = self.eval_expr(stmt.value, env)
                # A docstring or bare pure expression is safe; a call to an
                # unknown/target object raises _UnknownPath and stops.
                _ = val
                continue
            if isinstance(stmt, ast.Assign):
                val = self.eval_expr(stmt.value, env)
                if val is UNKNOWN:
                    raise _UnknownPath()
                for target in stmt.targets:
                    self.assign_target(target, val, env)
                continue
            if isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    val = self.eval_expr(stmt.value, env)
                    if val is UNKNOWN:
                        raise _UnknownPath()
                    self.assign_target(stmt.target, val, env)
                continue
            if isinstance(stmt, ast.AugAssign):
                current = self.eval_expr(stmt.target, env)
                rhs = self.eval_expr(stmt.value, env)
                if current is UNKNOWN or rhs is UNKNOWN:
                    raise _UnknownPath()
                if contains_instance(current) or contains_instance(rhs):
                    raise _UnknownPath()
                try:
                    new = apply_binary(stmt.op, current, rhs)
                except PureEvalLimit:
                    raise
                except UnsupportedOperator:
                    raise _UnknownPath()
                except PURE_VALUE_ERRORS as exc:
                    raise PureEvalError(exc) from exc
                self.assign_target(stmt.target, new, env)
                continue
            if isinstance(stmt, ast.If):
                test = self.eval_expr(stmt.test, env)
                branch = stmt.body if self._truth(test) else stmt.orelse
                if not branch:
                    continue
                result = self.exec_block(branch, env,
                                         allow_fallthrough=allow_fallthrough)
                if result is not _NO_RETURN:
                    return result
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                if isinstance(stmt, ast.AsyncFor):
                    raise _UnknownPath()
                iterable = self.eval_expr(stmt.iter, env)
                if iterable is UNKNOWN:
                    raise _UnknownPath()
                values = self._iter_values(iterable)
                if len(values) > max_loop_iterations:
                    raise PureEvalLimit("loop too large")
                broke = False
                for item in values:
                    self.assign_target(stmt.target, item, env)
                    try:
                        result = self.exec_block(
                            stmt.body, env, allow_fallthrough=True)
                        if result is not _NO_RETURN:
                            return result
                    except _BreakLoop:
                        broke = True
                        break
                    except _ContinueLoop:
                        continue
                if not broke and stmt.orelse:
                    result = self.exec_block(
                        stmt.orelse, env, allow_fallthrough=True)
                    if result is not _NO_RETURN:
                        return result
                continue
            if isinstance(stmt, ast.While):
                count = 0
                while True:
                    if count >= max_loop_iterations:
                        raise PureEvalLimit("while loop too large")
                    test = self.eval_expr(stmt.test, env)
                    if not self._truth(test):
                        break
                    try:
                        result = self.exec_block(stmt.body, env,
                                                 allow_fallthrough=True)
                        if result is not _NO_RETURN:
                            return result
                    except _BreakLoop:
                        break
                    except _ContinueLoop:
                        pass
                    count += 1
                if stmt.orelse:
                    result = self.exec_block(stmt.orelse, env,
                                             allow_fallthrough=True)
                    if result is not _NO_RETURN:
                        return result
                continue
            if isinstance(stmt, ast.Break):
                raise _BreakLoop()
            if isinstance(stmt, ast.Continue):
                raise _ContinueLoop()
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.FunctionDef):
                fn = PureFunction(stmt, env, stmt.args.defaults,
                                  list(stmt.args.kw_defaults))
                env[stmt.name] = fn
                self.functions[stmt.name] = fn
                continue
            if isinstance(stmt, ast.ClassDef):
                cls = PureClass(stmt, env)
                env[stmt.name] = cls
                self.classes[stmt.name] = cls
                continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                try:
                    env.update(resolve_import_bindings(stmt))
                except PureImportUnsupported:
                    raise _UnknownPath()
                continue
            if isinstance(stmt, ast.Raise):
                exc_name = "Exception"
                if stmt.exc is not None:
                    node = stmt.exc
                    if isinstance(node, ast.Call):
                        node = node.func
                    if isinstance(node, ast.Name):
                        exc_name = node.id
                    elif isinstance(node, ast.Attribute):
                        exc_name = node.attr
                raise PureEvalError(RuntimeError(f"raises {exc_name}"))
            if isinstance(stmt, (ast.Assert, ast.Delete, ast.Global,
                                 ast.Nonlocal, ast.With, ast.Try,
                                 ast.TryStar)):
                raise _UnknownPath()
            raise _UnknownPath()
        if not allow_fallthrough:
            raise _UnknownPath()
        return _NO_RETURN

    def call_function(self, fn: PureFunction, args: list | None = None,
                      kwargs: dict | None = None):
        return self._call_local(fn, list(args or []), dict(kwargs or {}))


def evaluator_for_tree(tree: ast.Module, env: dict | None = None, *,
                       functions: dict[str, PureFunction] | None = None
                       ) -> PureEvaluator:
    """Build an evaluator preloaded with module-level pure definitions."""
    base_env: dict[str, object] = {}
    module_env = dict(env or {})
    funcs: dict[str, PureFunction] = dict(functions or {})
    classes: dict[str, PureClass] = {}
    # First register definitions so closes/functions can refer to each other,
    # then evaluate pure module assignments in source order.
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            fn = PureFunction(stmt, base_env, stmt.args.defaults,
                              list(stmt.args.kw_defaults))
            funcs[stmt.name] = fn
            base_env[stmt.name] = fn
        elif isinstance(stmt, ast.ClassDef):
            cls = PureClass(stmt, base_env)
            classes[stmt.name] = cls
            base_env[stmt.name] = cls
    apply_module_imports(tree, base_env, funcs, classes)
    base_env.update(module_env)
    evaluator = PureEvaluator(base_env, functions=funcs, classes=classes)
    for stmt in tree.body:
        targets: list[ast.AST] = []
        value: ast.AST | None = None
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        else:
            continue
        if value is None:
            continue
        try:
            val = evaluator.eval_expr(value, base_env)
        except SANDBOX_ERRORS:
            continue
        if val is UNKNOWN:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                base_env[target.id] = val
    return evaluator
