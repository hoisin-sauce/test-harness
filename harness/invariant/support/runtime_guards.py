"""Public static guards against nondeterministic runtime/environment failures."""
from __future__ import annotations

import ast

_TIME_BLOCKED_ATTRS = {
    "sleep", "time", "monotonic", "perf_counter", "time_ns",
    "process_time", "thread_time", "clock_gettime",
}
_TIME_BLOCKED_FULLS = {f"time.{name}" for name in _TIME_BLOCKED_ATTRS}
_DATETIME_BLOCKED = {"now", "utcnow", "today"}
_ENV_BLOCKED = {"getenv"}
_ENV_ATTRS = {"environ"}
_NONDET_RANDOM_FUNCS = {
    "random", "randint", "randrange", "choice", "choices", "shuffle",
    "sample", "uniform", "gauss", "seed",
}


def _issue(test: str, rule: str, message: str, *,
           line: int | None = None, excerpt: str = "") -> dict:
    out = {"test": test, "rule": rule, "message": message}
    if line:
        out["line"] = int(line)
    if excerpt:
        out["excerpt"] = excerpt[:160]
    return out


def _excerpt(code: str, line: int | None) -> str:
    if not line or line < 1:
        return ""
    lines = code.splitlines()
    return lines[line - 1].strip() if line <= len(lines) else ""


def runtime_guard_problems(code: str, test_name: str = "test") -> dict:
    """Return blocking and warning diagnostics for runtime hazards."""
    blocking: list[dict] = []
    warnings: list[dict] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"ok": False, "blocking": [_issue(
            test_name, "syntax_error", "test code is not parseable Python")],
            "warnings": []}
    import_aliases: dict[str, str] = {}
    imported_random_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                import_aliases[alias.asname or root] = alias.name
                if alias.name == "random" or alias.name.startswith("random."):
                    imported_random_names.add(alias.asname or "random")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root == "time" or root == "datetime":
                for alias in node.names:
                    import_aliases[alias.asname or alias.name] = \
                        f"{root}.{alias.name}"
            elif root == "os":
                for alias in node.names:
                    import_aliases[alias.asname or alias.name] = \
                        f"os.{alias.name}"
            elif root == "random":
                for alias in node.names:
                    imported_random_names.add(alias.asname or alias.name)
    has_local_random = any(
        isinstance(n, ast.Call) and (
            (isinstance(n.func, ast.Attribute) and n.func.attr == "Random")
            or (isinstance(n.func, ast.Name) and n.func.id == "Random"))
        for n in ast.walk(tree))
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    def _scope_bound(fn: ast.AST | None) -> set[str]:
        bound: set[str] = set()
        roots = [fn] if fn is not None else list(tree.body)

        def scan(node: ast.AST) -> None:
            if node is not fn and isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef,
                           ast.ClassDef)):
                if fn is None:
                    # Module-level function/class name is a binding.
                    bound.add(node.name)
                return
            if isinstance(node, ast.arg):
                bound.add(node.arg)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                return
            elif isinstance(node, ast.Name) and isinstance(
                    node.ctx, (ast.Store, ast.Del)):
                bound.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                bound.add(str(node.name))
            for child in ast.iter_child_nodes(node):
                scan(child)

        for root in roots:
            if fn is not None and root is fn:
                args = getattr(fn, "args", None)
                if args is not None:
                    for a in (list(getattr(args, "posonlyargs", []))
                              + list(args.args) + list(args.kwonlyargs)):
                        bound.add(a.arg)
                    if args.vararg:
                        bound.add(args.vararg.arg)
                    if args.kwarg:
                        bound.add(args.kwarg.arg)
                for stmt in getattr(fn, "body", []) or []:
                    scan(stmt)
            else:
                scan(root)
        return bound

    module_bound = _scope_bound(None)
    fn_bound_cache: dict[int, set[str]] = {}

    def _bound_for(node: ast.AST) -> set[str]:
        cur: ast.AST = node
        while cur in parents:
            cur = parents[cur]
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                key = id(cur)
                if key not in fn_bound_cache:
                    fn_bound_cache[key] = _scope_bound(cur) | module_bound
                return fn_bound_cache[key]
        return module_bound

    def _full_name(node: ast.AST | None) -> str:
        if isinstance(node, ast.Name):
            if node.id in _bound_for(node):
                return ""
            return import_aliases.get(node.id, "")
        if isinstance(node, ast.Attribute):
            base = _full_name(node.value)
            return f"{base}.{node.attr}" if base else ""
        return ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            line = getattr(node, "lineno", None)
            if isinstance(f, ast.Attribute):
                full_call = _full_name(f)
                base_name = full_call.rsplit(".", 1)[0] if "." in full_call else ""
                attr = f.attr
                if full_call in _TIME_BLOCKED_FULLS:
                    blocking.append(_issue(
                        test_name, "nondeterministic_time_use",
                        f"direct {full_call}() call; inject a deterministic "
                        f"time dependency or remove wall-clock dependence",
                        line=line, excerpt=_excerpt(code, line)))
                elif full_call.startswith("datetime.") \
                        and attr in _DATETIME_BLOCKED:
                    blocking.append(_issue(
                        test_name, "nondeterministic_datetime_use",
                        f"direct {full_call}() call; tests must be "
                        f"deterministic/injected",
                        line=line, excerpt=_excerpt(code, line)))
                elif base_name == "os" and attr in _ENV_BLOCKED:
                    warnings.append(_issue(
                        test_name, "environment_access",
                        f"reads process environment via {full_call}",
                        line=line, excerpt=_excerpt(code, line)))
                elif base_name.split(".", 1)[0] == "random" \
                        and attr in _NONDET_RANDOM_FUNCS \
                        and not has_local_random \
                        and "Random" not in base_name:
                    warnings.append(_issue(
                        test_name, "nondeterministic_random_use",
                        f"uses random.{attr} without a local seeded Random",
                        line=line, excerpt=_excerpt(code, line)))
            elif isinstance(f, ast.Name):
                full = _full_name(f)
                if full in _TIME_BLOCKED_FULLS:
                    blocking.append(_issue(
                        test_name, "nondeterministic_time_use",
                        f"direct importer {full}() is nondeterministic; "
                        f"inject deterministic time behavior",
                        line=line, excerpt=_excerpt(code, line)))
                elif full.startswith("datetime.") \
                        and full.rsplit(".", 1)[-1] in _DATETIME_BLOCKED:
                    blocking.append(_issue(
                        test_name, "nondeterministic_datetime_use",
                        f"direct importer {full}() is nondeterministic",
                        line=line, excerpt=_excerpt(code, line)))
                elif full.startswith("os.") and full.split(".")[-1] in _ENV_BLOCKED:
                    warnings.append(_issue(
                        test_name, "environment_access",
                        f"reads process environment via {full}()",
                        line=line, excerpt=_excerpt(code, line)))
                elif f.id in imported_random_names \
                        and f.id in {"random"} and not has_local_random:
                    warnings.append(_issue(
                        test_name, "nondeterministic_random_use",
                        "uses unseeded random function",
                        line=line, excerpt=_excerpt(code, line)))
                elif f.id == "open":
                    # Reading from generated/fixture paths can still be
                    # legitimate; surface deterministic/IO risk as a warning.
                    warnings.append(_issue(
                        test_name, "filesystem_io_use",
                        "opens a path directly; prefer tmp_path/tempfile or "
                        "contract-declared data",
                        line=line, excerpt=_excerpt(code, line)))
        elif isinstance(node, ast.Attribute) and node.attr in _ENV_ATTRS \
                and isinstance(node.value, ast.Name):
            base = _full_name(node.value)
            if base == "os":
                warnings.append(_issue(
                    test_name, "environment_access",
                    "accesses os.environ; tests should not depend on process "
                    "environment",
                    line=getattr(node, "lineno", None),
                    excerpt=_excerpt(code, getattr(node, "lineno", None))))
        elif isinstance(node, ast.Assign):
            # Top-level mutable state risks cross-test coupling.
            if isinstance(node, (ast.Assign,)):
                for target in node.targets:
                    if isinstance(target, ast.Name) and isinstance(node.value, (ast.List, ast.Dict, ast.Set)):
                        if any(stmt is node for stmt in tree.body):
                            warnings.append(_issue(
                                test_name, "module_level_mutable_state",
                                f"module-level mutable assignment {target.id!r} "
                                f"risks cross-test state leakage",
                                line=getattr(node, "lineno", None),
                                excerpt=_excerpt(code, getattr(node, "lineno", None))))
    return {"ok": not blocking, "blocking": blocking, "warnings": warnings}
