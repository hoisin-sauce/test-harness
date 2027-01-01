"""Static attribute guards for fully inspectable test-local classes.

Generated tests often define local fake or helper classes.  This module checks
that attribute reads on those classes' instances and class objects refer to
attributes the class actually defines.  It is deliberately conservative: any
class with an unknown base, class decorator, dynamic attribute hook, or
unresolved instance binding is skipped rather than risking a false positive.
"""
from __future__ import annotations

import ast

_DYNAMIC_HOOKS = frozenset({
    "__getattr__", "__getattribute__", "__setattr__", "__delattr__",
    "__new__",
})
_DYNAMIC_CALL_NAMES = frozenset({"setattr", "delattr", "exec"})
_TYPE_OBJECT_ATTRS = frozenset({"mro"})


class _ClassInfo:
    __slots__ = (
        "name", "class_attrs", "instance_attrs", "inspectable", "dynamic",
        "reason",
    )

    def __init__(self, name: str) -> None:
        self.name = name
        self.class_attrs: set[str] = set()
        self.instance_attrs: set[str] = set()
        self.inspectable = True
        self.dynamic = False
        self.reason = ""


def _call_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _decorator_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _arg_names(args: ast.arguments) -> list[str]:
    out = [a.arg for a in list(getattr(args, "posonlyargs", []))
           + list(args.args) + list(args.kwonlyargs)]
    if args.vararg is not None:
        out.append(args.vararg.arg)
    if args.kwarg is not None:
        out.append(args.kwarg.arg)
    return out


def _target_names(target: ast.AST) -> list[str]:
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


def _slot_names(value: ast.AST | None) -> list[str] | None:
    if isinstance(value, ast.Constant):
        return [value.value] if isinstance(value.value, str) else None
    if isinstance(value, (ast.Tuple, ast.List, ast.Set)):
        names: list[str] = []
        for elt in value.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                names.append(elt.value)
            else:
                return None
        return names
    return None


class _ClassBodyCollector(ast.NodeVisitor):
    """Collect direct class attributes and method definitions."""

    def __init__(self) -> None:
        self.class_attrs: set[str] = set()
        self.instance_attrs: set[str] = set()
        self.dynamic = False
        self.methods: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.class_attrs.add(node.name)
        if node.name in _DYNAMIC_HOOKS:
            self.dynamic = True
        self.methods.append(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_attrs.add(node.name)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._add_target(target, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._add_target(node.target, node.value)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            self._add_name(node.target.id, None)

    def _add_target(self, target: ast.AST,
                    value: ast.AST | None) -> None:
        if isinstance(target, ast.Name):
            self._add_name(target.id, value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._add_target(elt, None)
        elif isinstance(target, ast.Starred):
            self._add_target(target.value, None)

    def _add_name(self, name: str, value: ast.AST | None) -> None:
        if name == "__slots__" and value is not None:
            names = _slot_names(value)
            if names is None or "__dict__" in names:
                self.dynamic = True
                return
            self.instance_attrs.update(names)
            self.class_attrs.update(names)
            return
        self.class_attrs.add(name)
        if name in _DYNAMIC_HOOKS:
            self.dynamic = True


def _scan_method(collector: _ClassBodyCollector,
                 fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
    decorators = {_decorator_name(d) for d in fn.decorator_list}
    if "staticmethod" in decorators:
        return
    is_classmethod = "classmethod" in decorators
    params = list(getattr(fn.args, "posonlyargs", [])) + list(fn.args.args) \
        + list(fn.args.kwonlyargs)
    if not params:
        return
    first = params[0].arg
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call):
            name = _call_name(sub.func)
            if name in ("setattr", "delattr") and sub.args \
                    and isinstance(sub.args[0], ast.Name) \
                    and sub.args[0].id == first:
                collector.dynamic = True
            elif name == "vars" and sub.args \
                    and isinstance(sub.args[0], ast.Name) \
                    and sub.args[0].id == first:
                collector.dynamic = True
            elif name == "exec":
                collector.dynamic = True
        elif isinstance(sub, ast.Attribute) \
                and isinstance(sub.value, ast.Name) \
                and sub.value.id == first:
            if sub.attr == "__dict__":
                collector.dynamic = True
            if isinstance(sub.ctx, ast.Store):
                if is_classmethod:
                    collector.class_attrs.add(sub.attr)
                else:
                    collector.instance_attrs.add(sub.attr)


def _direct_class_info(node: ast.ClassDef) -> _ClassInfo:
    info = _ClassInfo(node.name)
    if node.decorator_list:
        info.inspectable = False
        info.reason = "decorated class"
        return info
    if node.keywords:
        info.inspectable = False
        info.reason = "class keyword/metaclass"
        return info
    collector = _ClassBodyCollector()
    for item in node.body:
        collector.visit(item)
    for method in collector.methods:
        _scan_method(collector, method)
    info.class_attrs = set(collector.class_attrs)
    info.instance_attrs = set(collector.instance_attrs)
    info.dynamic = collector.dynamic
    if collector.dynamic:
        info.reason = "dynamic attribute hook"
    return info


def _collect_usable_classes(
        tree: ast.Module) -> dict[str, _ClassInfo]:
    nodes_by_name: dict[str, list[ast.ClassDef]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            nodes_by_name.setdefault(node.name, []).append(node)
    infos = {node: _direct_class_info(node)
             for nodes in nodes_by_name.values() for node in nodes}
    for nodes in nodes_by_name.values():
        if len(nodes) > 1:
            for node in nodes:
                infos[node].inspectable = False
                infos[node].reason = "duplicate local class name"
    resolving: set[ast.ClassDef] = set()
    resolved: set[ast.ClassDef] = set()

    def resolve(node: ast.ClassDef) -> _ClassInfo:
        info = infos[node]
        if node in resolved:
            return info
        if node in resolving:
            info.inspectable = False
            info.reason = "cyclic inheritance"
            return info
        resolving.add(node)
        if info.inspectable:
            for base in node.bases:
                if isinstance(base, ast.Name) and base.id == "object":
                    continue
                if not isinstance(base, ast.Name):
                    info.inspectable = False
                    info.reason = "unknown base expression"
                    break
                base_nodes = nodes_by_name.get(base.id) or []
                if len(base_nodes) != 1 or base_nodes[0] is node:
                    info.inspectable = False
                    info.reason = "unknown base class"
                    break
                base_info = resolve(base_nodes[0])
                if not base_info.inspectable:
                    info.inspectable = False
                    info.reason = "uninspectable base class"
                    break
                info.class_attrs.update(base_info.class_attrs)
                info.instance_attrs.update(base_info.instance_attrs)
                if base_info.dynamic:
                    info.dynamic = True
                    info.reason = "dynamic base class"
        resolving.discard(node)
        resolved.add(node)
        return info

    usable: dict[str, _ClassInfo] = {}
    for name, nodes in nodes_by_name.items():
        if len(nodes) != 1:
            continue
        info = resolve(nodes[0])
        if info.inspectable and not info.dynamic:
            usable[name] = info
    return usable


class _ScopeCollector(ast.NodeVisitor):
    """Collect local variable bindings and attribute reads in one scope."""

    def __init__(self) -> None:
        self.sources: dict[str, list[ast.AST | None]] = {}
        self.seeds: dict[str, tuple[str, str]] = {}
        self.shadowing: set[str] = set()
        self.extra_attrs: dict[str, set[str]] = {}
        self.dynamic_vars: set[str] = set()
        self.alias_groups: dict[str, set[str]] = {}
        self.attr_nodes: list[tuple[ast.Attribute, frozenset[str]]] = []
        self.blocked_stack: list[frozenset[str]] = []
        self.dynamic_scope = False

    def register_params(self, params: list[str], *,
                        seed_param: str = "",
                        seed_token: tuple[str, str] | None = None) -> None:
        for name in params:
            if not name:
                continue
            self.shadowing.add(name)
            if seed_token is not None and name == seed_param:
                self.seeds[name] = seed_token
            else:
                self.sources.setdefault(name, []).append(None)

    def _blocked(self) -> frozenset[str]:
        return self.blocked_stack[-1] if self.blocked_stack else frozenset()

    def _push_blocked(self, names: set[str] | frozenset[str]) -> None:
        self.blocked_stack.append(self._blocked() | frozenset(names))

    def _pop_blocked(self) -> None:
        self.blocked_stack.pop()

    def _record_unknown(self, name: str) -> None:
        self.shadowing.add(name)
        self.sources.setdefault(name, []).append(None)

    def _record_expr(self, name: str, expr: ast.AST) -> None:
        self.shadowing.add(name)
        self.sources.setdefault(name, []).append(expr)

    def _record_attr_store(self, target: ast.Attribute) -> None:
        base = target.value
        if isinstance(base, ast.Name):
            self.extra_attrs.setdefault(base.id, set()).add(target.attr)
            if target.attr == "__dict__":
                self.dynamic_vars.add(base.id)

    def _remove_alias_member(self, name: str) -> None:
        group = self.alias_groups.get(name)
        if group is None:
            return
        group.discard(name)
        self.alias_groups.pop(name, None)
        if len(group) <= 1:
            for member in list(group):
                self.alias_groups.pop(member, None)

    def _add_alias(self, target: str, source: str) -> None:
        if target == source:
            return
        group = self.alias_groups.get(source)
        if group is None:
            group = {source}
        self._remove_alias_member(target)
        group.add(source)
        group.add(target)
        for member in group:
            self.alias_groups[member] = group

    def propagate_aliases(self) -> None:
        if not self.alias_groups:
            return
        groups: list[set[str]] = []
        seen_groups: set[int] = set()
        for group in self.alias_groups.values():
            if id(group) in seen_groups:
                continue
            seen_groups.add(id(group))
            groups.append(group)
        for group in groups:
            extras: set[str] = set()
            for name in group:
                extras.update(self.extra_attrs.get(name, set()))
            dynamic = any(name in self.dynamic_vars for name in group)
            for name in group:
                if extras:
                    self.extra_attrs.setdefault(name, set()).update(extras)
                if dynamic:
                    self.dynamic_vars.add(name)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            name = alias.asname or alias.name.split(".", 1)[0]
            if name:
                self._record_unknown(name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                self.dynamic_scope = True
                continue
            name = alias.asname or alias.name
            if name:
                self._record_unknown(name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_unknown(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_unknown(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def _assign_target(self, target: ast.AST,
                       value: ast.AST | None) -> None:
        if isinstance(target, ast.Name):
            if isinstance(value, ast.Name):
                self._add_alias(target.id, value.id)
            else:
                self._remove_alias_member(target.id)
            if value is None:
                self._record_unknown(target.id)
            else:
                self._record_expr(target.id, value)
        elif isinstance(target, ast.Attribute):
            self._record_attr_store(target)
            self.visit(target.value)
        elif isinstance(target, ast.Subscript):
            self.visit(target.value)
            self.visit(target.slice)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._assign_target(elt, None)
        elif isinstance(target, ast.Starred):
            self._assign_target(target.value, None)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._assign_target(target, node.value)
        self.visit(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._assign_target(node.target, node.value)
            self.visit(node.value)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        target = node.target
        if isinstance(target, ast.Name):
            self._record_unknown(target.id)
        elif isinstance(target, ast.Attribute):
            self.attr_nodes.append((target, self._blocked()))
            self.visit(target.value)
        elif isinstance(target, ast.Subscript):
            self.visit(target.value)
            self.visit(target.slice)
        self.visit(node.value)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        if isinstance(node.target, ast.Name):
            if isinstance(node.value, ast.Name):
                self._add_alias(node.target.id, node.value.id)
            else:
                self._remove_alias_member(node.target.id)
            self._record_expr(node.target.id, node.value)
        self.visit(node.value)

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                self._record_unknown(target.id)
            elif isinstance(target, ast.Attribute):
                self.attr_nodes.append((target, self._blocked()))
                self.visit(target.value)
            elif isinstance(target, ast.Subscript):
                self.visit(target.value)
                self.visit(target.slice)

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self._assign_target(node.target, None)
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit_For(node)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self._assign_target(item.optional_vars, None)
        for stmt in node.body:
            self.visit(stmt)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.visit_With(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            self.visit(node.type)
        if node.name:
            self._record_unknown(node.name)
        for stmt in node.body:
            self.visit(stmt)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for default in node.args.kw_defaults:
            if default is not None:
                self.visit(default)
        self._push_blocked(set(_arg_names(node.args)))
        try:
            self.visit(node.body)
        finally:
            self._pop_blocked()

    def _visit_comp(self, node: ast.AST,
                    exprs: list[ast.AST]) -> None:
        blocked: set[str] = set()
        for gen in node.generators:  # type: ignore[attr-defined]
            self._push_blocked(blocked)
            try:
                self.visit(gen.iter)
            finally:
                self._pop_blocked()
            blocked.update(_target_names(gen.target))
            for cond in gen.ifs:
                self._push_blocked(blocked)
                try:
                    self.visit(cond)
                finally:
                    self._pop_blocked()
        self._push_blocked(blocked)
        try:
            for expr in exprs:
                self.visit(expr)
        finally:
            self._pop_blocked()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comp(node, [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comp(node, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comp(node, [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comp(node, [node.key, node.value])

    def visit_Match(self, node: ast.Match) -> None:
        self.visit(node.subject)
        for case in node.cases:
            for sub in ast.walk(case.pattern):
                name = getattr(sub, "name", None)
                if isinstance(name, str) and name:
                    self._record_unknown(name)
                rest = getattr(sub, "rest", None)
                if isinstance(rest, str) and rest:
                    self._record_unknown(rest)
            if case.guard is not None:
                self.visit(case.guard)
            for stmt in case.body:
                self.visit(stmt)

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node.func)
        if name in ("setattr", "delattr"):
            target = node.args[0] if node.args else None
            if isinstance(target, ast.Name):
                var = target.id
                if name == "delattr":
                    self.dynamic_vars.add(var)
                elif len(node.args) >= 2 \
                        and isinstance(node.args[1], ast.Constant) \
                        and isinstance(node.args[1].value, str):
                    self.extra_attrs.setdefault(var, set()).add(
                        node.args[1].value)
                else:
                    self.dynamic_vars.add(var)
        elif name == "vars":
            if node.args and isinstance(node.args[0], ast.Name):
                self.dynamic_vars.add(node.args[0].id)
        elif name == "exec":
            self.dynamic_scope = True
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.ctx, ast.Load):
            if isinstance(node.value, ast.Name) \
                    and node.attr == "__dict__":
                self.dynamic_vars.add(node.value.id)
            self.attr_nodes.append((node, self._blocked()))
        self.generic_visit(node)


def _resolve_expr(node: ast.AST, resolved: dict[str, tuple[str, str]],
                  usable: dict[str, _ClassInfo],
                  shadowing: set[str]) -> tuple[str, str] | None:
    if isinstance(node, ast.Name):
        if node.id in resolved:
            return resolved[node.id]
        if node.id in usable and node.id not in shadowing:
            return ("class", node.id)
        return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name in usable and name not in shadowing:
            return ("inst", name)
    return None


def _resolve_bindings(collector: _ScopeCollector,
                      usable: dict[str, _ClassInfo]
                      ) -> dict[str, tuple[str, str]]:
    resolved: dict[str, tuple[str, str]] = {}
    for name, token in collector.seeds.items():
        if collector.sources.get(name):
            collector.sources[name].append(None)
        else:
            resolved[name] = token
    pending = {name: list(srcs)
               for name, srcs in collector.sources.items()
               if name not in resolved}
    for _ in range(max(1, len(pending) + 1)):
        changed = False
        for name, srcs in pending.items():
            if name in resolved:
                continue
            vals: list[tuple[str, str]] = []
            ok = True
            for src in srcs:
                if src is None:
                    ok = False
                    break
                val = _resolve_expr(src, resolved, usable,
                                    collector.shadowing)
                if val is None:
                    ok = False
                    break
                vals.append(val)
            if ok and vals and all(v == vals[0] for v in vals):
                resolved[name] = vals[0]
                changed = True
        if not changed:
            break
    return resolved


def _excerpt(code: str, line: int | None) -> str:
    if not line or line < 1:
        return ""
    lines = code.splitlines()
    return lines[line - 1].strip() if line <= len(lines) else ""


def _collector_issues(collector: _ScopeCollector,
                      usable: dict[str, _ClassInfo],
                      test_name: str, code: str) -> list[dict]:
    if collector.dynamic_scope:
        return []
    collector.propagate_aliases()
    resolved = _resolve_bindings(collector, usable)
    issues: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    for node, blocked in collector.attr_nodes:
        attr = node.attr
        if attr.startswith("__") and attr.endswith("__"):
            continue
        base = node.value
        var_name = ""
        token: tuple[str, str] | None = None
        if isinstance(base, ast.Name):
            var_name = base.id
            if var_name in blocked or var_name in collector.dynamic_vars:
                continue
            if var_name in resolved:
                token = resolved[var_name]
            elif var_name in usable \
                    and var_name not in collector.shadowing:
                token = ("class", var_name)
            else:
                continue
        elif isinstance(base, ast.Call):
            token = _resolve_expr(base, resolved, usable,
                                  collector.shadowing)
        if token is None:
            continue
        kind, cls_name = token
        info = usable.get(cls_name)
        if info is None:
            continue
        extras = set(collector.extra_attrs.get(cls_name, set()))
        if var_name:
            extras.update(collector.extra_attrs.get(var_name, set()))
        if kind == "inst":
            allowed = info.class_attrs | info.instance_attrs | extras
            label = f"local class {cls_name!r} instance"
            if var_name:
                label += f" {var_name!r}"
        else:
            if attr in _TYPE_OBJECT_ATTRS:
                continue
            allowed = info.class_attrs | extras
            label = f"local class {cls_name!r}"
        if attr in allowed:
            continue
        key = (attr, cls_name, kind + ":" + var_name)
        if key in seen:
            continue
        seen.add(key)
        defined = sorted(
            a for a in (info.class_attrs | info.instance_attrs)
            if not (a.startswith("__") and a.endswith("__")))
        shown = ", ".join(defined[:24])
        if len(defined) > 24:
            shown += ", ..."
        line = getattr(node, "lineno", None)
        issues.append({
            "test": test_name,
            "rule": "undefined_attribute_access",
            "message": (
                f"accesses undefined attribute {attr!r} on {label}; "
                f"defined attributes: {shown or '(none)'}"),
            "line": line,
            "excerpt": _excerpt(code, line),
        })
    return issues


def local_attribute_problems(code: str,
                             test_name: str = "test") -> dict:
    """Return blocking diagnostics for undefined local-class attributes."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"ok": True, "blocking": [], "warnings": [], "checked": False}
    usable = _collect_usable_classes(tree)
    if not usable:
        return {"ok": True, "blocking": [], "warnings": [], "checked": False}
    issues: list[dict] = []

    module_collector = _ScopeCollector()
    for stmt in tree.body:
        module_collector.visit(stmt)
    issues.extend(_collector_issues(
        module_collector, usable, test_name, code))

    method_parent: dict[ast.AST, ast.ClassDef] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                method_parent[item] = node
    class_name_for_node: dict[ast.ClassDef, str] = {}
    for name, info in usable.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == name:
                class_name_for_node[node] = name
                break

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = _arg_names(fn.args)
        seed_param = ""
        seed_token: tuple[str, str] | None = None
        parent = method_parent.get(fn)
        if parent is not None and parent in class_name_for_node:
            cls_name = class_name_for_node[parent]
            decorators = {_decorator_name(d)
                          for d in fn.decorator_list}
            positional = list(getattr(fn.args, "posonlyargs", [])) \
                + list(fn.args.args) + list(fn.args.kwonlyargs)
            if "staticmethod" not in decorators and positional:
                seed_param = positional[0].arg
                if "classmethod" in decorators:
                    seed_token = ("class", cls_name)
                else:
                    seed_token = ("inst", cls_name)
        collector = _ScopeCollector()
        collector.register_params(params, seed_param=seed_param,
                                  seed_token=seed_token)
        for stmt in fn.body:
            collector.visit(stmt)
        issues.extend(_collector_issues(
            collector, usable, test_name, code))

    seen: set[tuple] = set()
    unique: list[dict] = []
    for item in issues:
        key = (item.get("test"), item.get("rule"), item.get("message"),
               item.get("line"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return {"ok": not unique, "blocking": unique, "warnings": [],
            "checked": True}
