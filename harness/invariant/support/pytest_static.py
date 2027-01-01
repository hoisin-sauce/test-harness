"""Static pytest collection/schema checks for generated invariant tests.

Public-code-only checks that catch errors pytest would otherwise discover during
collection/execution: duplicate definitions, malformed parametrize decorators
and rows, unknown fixture arguments, and malformed pytest.param calls.
"""
from __future__ import annotations

import ast

from . import parametrize_schema as ps_schema
from .parametrize_schema import (
    issue as _issue,
    line_excerpt as _line_excerpt,
    literal_str_list as _literal_str_list,
    module_constants as _module_constants,
)

# Built-in pytest fixtures (stdlib pytest policy).
_STDLIB_FIXTURES = {
    "tmp_path", "tmp_path_factory", "tmpdir", "tmpdir_factory",
    "monkeypatch", "capsys", "capfd", "capsysbinary", "capfdbinary",
    "caplog", "recwarn", "request", "pytestconfig", "doctest_namespace",
}
# Optional third-party/plugin fixtures are accepted for compatibility but
# surfaced as warnings rather than hard-coded as core pytest fixtures.
_PLUGIN_FIXTURES = {"mocker", "cache"}
_KNOWN_FIXTURES = _STDLIB_FIXTURES | _PLUGIN_FIXTURES





def _is_fixture_decorator(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        node = node.func
    return (isinstance(node, ast.Attribute) and node.attr == "fixture") \
        or (isinstance(node, ast.Name) and node.id == "fixture")


def _target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts:
            out.extend(_target_names(elt))
        return out
    return []


def _parametrize_problems(fn, test_name: str, code: str,
                          constants: dict[str, ast.AST] | None = None
                          ) -> tuple[list[dict], set[str], list[dict]]:
    return ps_schema.parametrize_problems(fn, test_name, code, constants)


def pytest_static_problems(tests: list[dict]) -> dict:
    """Return structured pytest collection/schema diagnostics."""
    issues: list[dict] = []
    warnings: list[dict] = []
    checked = 0

    def check_fn(fn: ast.AST, entry_name: str, code: str,
                 constants: dict[str, ast.AST], allowed_fixtures: set[str],
                 kind_label: str) -> None:
        p_issues, param_names, p_warnings = _parametrize_problems(
            fn, entry_name, code, constants)
        issues.extend(p_issues)
        warnings.extend(p_warnings)
        for dec in fn.decorator_list:
            if isinstance(dec, ast.Call):
                f = dec.func
                fname = f.attr if isinstance(f, ast.Attribute) else (
                    f.id if isinstance(f, ast.Name) else "")
                if fname == "parametrize":
                    first = dec.args[0] if dec.args else None
                    for kw in dec.keywords:
                        if kw.arg in ("argnames", "parameter_names"):
                            first = kw.value
                    param_names.update(
                        _literal_str_list(first, constants))
        for arg in list(fn.args.posonlyargs) + list(fn.args.args) \
                + list(fn.args.kwonlyargs):
            if arg.arg in ("self", "cls") or arg.arg in param_names \
                    or arg.arg in _KNOWN_FIXTURES \
                    or arg.arg in allowed_fixtures:
                if arg.arg in _PLUGIN_FIXTURES:
                    warnings.append(_issue(
                        entry_name, "plugin_fixture_assumed",
                        f"{kind_label} argument {arg.arg!r} is a plugin "
                        f"fixture not built into pytest; ensure the test "
                        f"environment provides its plugin",
                        line=getattr(fn, "lineno", None),
                        excerpt=_line_excerpt(code, getattr(fn, "lineno", None))))
                continue
            issues.append(_issue(
                entry_name, "unknown_test_fixture",
                f"{kind_label} argument {arg.arg!r} is neither "
                f"parametrized nor a known pytest fixture",
                line=getattr(fn, "lineno", None),
                excerpt=_line_excerpt(code, getattr(fn, "lineno", None))))
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                f = node.func
                fname = f.attr if isinstance(f, ast.Attribute) else (
                    f.id if isinstance(f, ast.Name) else "")
                if fname == "param" and isinstance(f, ast.Attribute) \
                        and isinstance(f.value, ast.Name) \
                        and f.value.id == "pytest":
                    if not node.args:
                        issues.append(_issue(
                            entry_name, "pytest_param_empty",
                            "pytest.param() has no value arguments",
                            line=getattr(node, "lineno", None),
                            excerpt=_line_excerpt(
                                code, getattr(node, "lineno", None))))

    for entry in tests or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "test")
        code = str(entry.get("code") or "")
        checked += 1
        try:
            tree = ast.parse(code)
        except SyntaxError:
            issues.append(_issue(name, "syntax_error",
                                 "test code is not parseable Python"))
            continue
        top_funcs = [n for n in tree.body
                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        constants = _module_constants(tree)
        seen_funcs: set[str] = set()
        for fn in top_funcs:
            if fn.name in seen_funcs:
                issues.append(_issue(
                    name, "duplicate_test_function",
                    f"duplicate function definition {fn.name!r}",
                    line=getattr(fn, "lineno", None),
                    excerpt=_line_excerpt(code, getattr(fn, "lineno", None))))
            seen_funcs.add(fn.name)
        fixture_defs = {
            fn.name for fn in top_funcs
            if any(_is_fixture_decorator(d) for d in fn.decorator_list)}
        for fn in top_funcs:
            if fn.name.startswith("test_"):
                check_fn(fn, name, code, constants, fixture_defs,
                         "test function")
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef) \
                    or not cls.name.startswith("Test"):
                continue
            methods = [m for m in cls.body
                       if isinstance(m, (ast.FunctionDef,
                                         ast.AsyncFunctionDef))]
            class_fixtures = {
                m.name for m in methods
                if any(_is_fixture_decorator(d) for d in m.decorator_list)}
            allowed = fixture_defs | class_fixtures
            seen_methods: set[str] = set()
            for m in methods:
                if m.name in seen_methods:
                    issues.append(_issue(
                        name, "duplicate_test_function",
                        f"duplicate class method definition {m.name!r}",
                        line=getattr(m, "lineno", None),
                        excerpt=_line_excerpt(code,
                                              getattr(m, "lineno", None))))
                seen_methods.add(m.name)
                if m.name.startswith("test_"):
                    check_fn(m, name, code, constants, allowed,
                             "test method")
    return {"ok": not issues, "blocking": issues,
            "warnings": warnings, "checked_tests": checked}


def raw_parametrize_schema_problems(tests: list[dict]) -> dict:
    """Strict parametrize schema diagnostics on raw, unprocessed code.

    Unlike ``pytest_static_problems`` applied to preprocessed tests, this
    entry point never runs preprocessing/normalization first, so schema
    errors introduced by a candidate patch cannot be masked by repairs.
    """
    return ps_schema.raw_parametrize_schema_problems(tests)
