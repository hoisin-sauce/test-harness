"""Static analysis of local test helpers that capture exceptions.

Recognizes local helper functions that invoke a callable parameter inside a
``try``/``except`` or raises-capturing context (or delegate that parameter to
another such helper).  Used by exercised-coverage scanning so calls passed as
lambdas, function arguments, or direct arguments to an arbitrarily named local
helper inherit the helper's raises context instead of being treated as plain
unlinked calls.
"""
from __future__ import annotations

import ast
import re

_RAISES_CALL_RE = re.compile(
    r"(?:raises?|raises_regex|assert_?raises\w*|expect_?(?:raises?|error|"
    r"exception)|should_?raise|rejects?|must_?fail)", re.I)
_BROAD_EXCEPTIONS = frozenset({"Exception", "BaseException"})


def _leaf_name(func: ast.AST | None) -> str:
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else ""


def _helper_params(helper: ast.AST) -> list[str]:
    args = getattr(helper, "args", None)
    if args is None:
        return []
    names = [a.arg for a in list(getattr(args, "posonlyargs", []))
             + list(args.args)]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    names.extend(a.arg for a in args.kwonlyargs)
    return names


def _looks_like_exception(token: str) -> bool:
    if not token:
        return False
    return bool(re.search(r"(?:Error|Exception|Warning|Exit|Interrupt)$",
                          token)) or token[0].isupper()


def extract_exception_names(node: ast.AST | None) -> tuple[set[str], bool]:
    names: set[str] = set()
    dynamic = False
    if node is None:
        return names, True
    if isinstance(node, ast.Name):
        if _looks_like_exception(node.id):
            names.add(node.id)
        else:
            dynamic = True
    elif isinstance(node, ast.Attribute):
        if _looks_like_exception(node.attr):
            names.add(node.attr)
        else:
            dynamic = True
    elif isinstance(node, (ast.Tuple, ast.List)):
        if not node.elts:
            dynamic = True
        for elt in node.elts:
            sub_names, sub_dynamic = extract_exception_names(elt)
            names.update(sub_names)
            dynamic = dynamic or sub_dynamic
    else:
        dynamic = True
    return names, dynamic


def expected_raises_exceptions(call: ast.Call) -> dict:
    leaf = _leaf_name(call.func)
    kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
    explicit: list[ast.AST] = []
    for key in ("expected_exception", "expected", "exc", "exception",
                "exception_type", "error"):
        if key in kw_map:
            explicit.append(kw_map[key])
    if not explicit and _RAISES_CALL_RE.search(leaf or "") and call.args:
        explicit.append(call.args[0])
    names: set[str] = set()
    dynamic = not bool(explicit)
    for node in explicit:
        sub_names, sub_dynamic = extract_exception_names(node)
        names.update(sub_names)
        dynamic = dynamic or sub_dynamic
    return {"names": names, "dynamic": dynamic}


def _param_calls_in(node: ast.AST, params: set[str]) -> set[str]:
    found: set[str] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef,
                                ast.ClassDef)):
            continue
        if isinstance(current, ast.Call) and isinstance(current.func, ast.Name) \
                and current.func.id in params:
            found.add(current.func.id)
        stack.extend(ast.iter_child_nodes(current))
    return found


def _record(capture: dict, param: str, names: set[str],
            dynamic: bool) -> bool:
    info = capture.setdefault(param, {"exceptions": set(), "dynamic": False})
    before = (len(info["exceptions"]), info["dynamic"])
    info["exceptions"].update(names)
    info["dynamic"] = info["dynamic"] or bool(dynamic)
    return before != (len(info["exceptions"]), info["dynamic"])


def _scan_direct_captures(helper: ast.AST, params: list[str],
                          capture: dict) -> bool:
    changed = False
    param_set = set(params)
    try_nodes = (ast.Try, getattr(ast, "TryStar", ast.Try))
    stack = list(getattr(helper, "body", []) or [])
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            continue
        if isinstance(node, try_nodes) and node.handlers:
            invoked = _param_calls_in(ast.Module(body=list(node.body),
                                                 type_ignores=[]), param_set)
            if invoked:
                names: set[str] = set()
                dynamic = False
                for handler in node.handlers:
                    if handler.type is None:
                        dynamic = True
                        continue
                    sub_names, sub_dynamic = extract_exception_names(handler.type)
                    names.update(sub_names)
                    dynamic = dynamic or sub_dynamic
                for param in invoked:
                    changed = _record(capture, param, names, dynamic) or changed
        elif isinstance(node, ast.With):
            for item in node.items:
                expr = item.context_expr
                if not (isinstance(expr, ast.Call)
                        and _RAISES_CALL_RE.search(_leaf_name(expr.func) or "")):
                    continue
                invoked = _param_calls_in(ast.Module(body=list(node.body),
                                                     type_ignores=[]),
                                          param_set)
                if not invoked:
                    continue
                expected = expected_raises_exceptions(expr)
                for param in invoked:
                    changed = _record(capture, param, expected["names"],
                                      expected["dynamic"]) or changed
        stack.extend(ast.iter_child_nodes(node))
    return changed


def _call_arg_for_param(call: ast.Call, target_info: dict,
                        param: str) -> ast.AST | None:
    order = target_info.get("order") or []
    for idx, arg in enumerate(call.args):
        if idx < len(order) and order[idx] == param:
            return arg
    for kw in call.keywords:
        if kw.arg == param:
            return kw.value
    return None


def _propagate_nested(capture: dict, helper: ast.AST, params: list[str],
                      all_info: dict[str, dict]) -> bool:
    changed = False
    param_set = set(params)
    stack = list(getattr(helper, "body", []) or [])
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            continue
        if isinstance(node, ast.Call):
            name = _leaf_name(node.func)
            target_info = all_info.get(name)
            if target_info and target_info.get("capture"):
                for target_param, target_capture in \
                        target_info["capture"].items():
                    arg = _call_arg_for_param(node, target_info,
                                              target_param)
                    if arg is None:
                        continue
                    mentioned = {
                        sub.id for sub in ast.walk(arg)
                        if isinstance(sub, ast.Name)
                        and isinstance(sub.ctx, ast.Load)
                        and sub.id in param_set}
                    for param in mentioned:
                        changed = _record(
                            capture, param,
                            set(target_capture.get("exceptions") or ()),
                            bool(target_capture.get("dynamic"))) or changed
        stack.extend(ast.iter_child_nodes(node))
    return changed


def analyze_raise_helpers(helpers: dict[str, dict]) -> dict[str, dict]:
    """Return helper-name -> capturing-parameter metadata."""
    all_info: dict[str, dict] = {}
    for name, entry in helpers.items():
        node = entry.get("node") if isinstance(entry, dict) else entry
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = _helper_params(node)
        all_info[name] = {"node": node, "order": params, "params": params,
                          "capture": {}}
    for name, info in list(all_info.items()):
        _scan_direct_captures(info["node"], info["params"], info["capture"])
    for _ in range(len(all_info) + 1):
        changed = False
        for info in all_info.values():
            changed = _propagate_nested(
                info["capture"], info["node"], info["params"],
                all_info) or changed
        if not changed:
            break
    out: dict[str, dict] = {}
    for name, info in all_info.items():
        capture = info.get("capture") or {}
        if not capture:
            continue
        exceptions: set[str] = set()
        dynamic = False
        for item in capture.values():
            exceptions.update(item.get("exceptions") or ())
            dynamic = dynamic or bool(item.get("dynamic"))
        out[name] = {
            "order": list(info.get("order") or []),
            "capture": {
                param: {"exceptions": set(item.get("exceptions") or ()),
                        "dynamic": bool(item.get("dynamic"))}
                for param, item in capture.items()},
            "exceptions": exceptions,
            "dynamic": dynamic,
        }
    return out


def call_capture(call: ast.Call, child: ast.AST,
                 raise_helpers: dict | None) -> dict | None:
    """Return capture metadata when ``child`` is an argument to a capturing helper."""
    if not isinstance(call, ast.Call) or not isinstance(raise_helpers, dict):
        return None
    name = _leaf_name(call.func)
    info = raise_helpers.get(name)
    if not info:
        return None
    param_name = ""
    arg_index = None
    for idx, arg in enumerate(call.args):
        if arg is child:
            arg_index = idx
            break
    if arg_index is not None:
        order = info.get("order") or []
        if arg_index < len(order):
            param_name = order[arg_index]
    else:
        for kw in call.keywords:
            if kw.value is child and kw.arg:
                param_name = kw.arg
                break
    if not param_name:
        return None
    capture = (info.get("capture") or {}).get(param_name)
    if not capture:
        return None
    return {"exceptions": set(capture.get("exceptions") or ()),
            "dynamic": bool(capture.get("dynamic"))}


def exceptions_satisfy(caught: object, expected: set[str] | None) -> bool:
    caught_set = {str(x) for x in (caught or ())}
    expected_set = {str(x) for x in (expected or ())}
    if not expected_set:
        return True
    if caught_set & expected_set:
        return True
    return bool(caught_set & _BROAD_EXCEPTIONS)


def mentioned_helper_names(node: ast.AST, helpers: dict[str, dict]) -> list[str]:
    names: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in helpers \
                and sub.id not in names:
            names.append(sub.id)
    return names



def named_helper_argument_captures(call: ast.Call,
                                   raise_helpers: dict | None,
                                   helpers: dict[str, dict]) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    candidates = list(call.args) + [kw.value for kw in call.keywords]
    for arg in candidates:
        if isinstance(arg, ast.Name) and arg.id in helpers:
            capture = call_capture(call, arg, raise_helpers)
            if capture is not None:
                out.append((arg.id, capture))
    return out
