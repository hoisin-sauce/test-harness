"""Side-effect-safe static linting for boolean tautologies and no-ops.

The checker works purely on the test AST.  It detects assertions whose truth
value is fixed by constants or boolean structure (``expr or True``,
``expr and False``, constant-only comparisons) and flags redundant boolean
operands (``expr and True``, ``expr or False``) as warnings.  Anything that
might contain calls, subscripts, awaits, yields, or assignment expressions is
left alone so a suggested cleanup cannot change evaluation order or effects.
"""
from __future__ import annotations

import ast

from .bounded_literal_eval import safe_eval

_EVAL_ERRORS = (TypeError, ValueError, LookupError, ZeroDivisionError,
                OverflowError, MemoryError, RecursionError)
_MAX_DEPTH = 64


def _issue(test: str, rule: str, message: str) -> dict:
    return {"test": test, "rule": rule, "message": message}


def has_side_effect_expr(node: ast.AST) -> bool:
    """Return True when evaluating *node* may perform observable work."""
    return any(isinstance(sub, (ast.Call, ast.Await, ast.Yield,
                                ast.YieldFrom, ast.Subscript, ast.NamedExpr))
               for sub in ast.walk(node))


def _apply_compare(op: ast.cmpop, left: object,
                   right: object) -> tuple[bool, bool]:
    try:
        if isinstance(op, ast.Eq):
            return left == right, True
        if isinstance(op, ast.NotEq):
            return left != right, True
        if isinstance(op, ast.Lt):
            return left < right, True
        if isinstance(op, ast.LtE):
            return left <= right, True
        if isinstance(op, ast.Gt):
            return left > right, True
        if isinstance(op, ast.GtE):
            return left >= right, True
        if isinstance(op, ast.In):
            return left in right, True
        if isinstance(op, ast.NotIn):
            return left not in right, True
    except _EVAL_ERRORS:
        return False, False
    return False, False


def _const_value(node: ast.AST, _depth: int = 0) -> tuple[object, bool]:
    """Evaluate a bounded, side-effect-free constant expression."""
    if _depth > _MAX_DEPTH:
        return None, False
    value, ok = safe_eval(node)
    if ok:
        return value, True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value, ok = _const_value(node.operand, _depth + 1)
        if ok:
            return (not value), True
        return None, False
    if isinstance(node, ast.BoolOp):
        values: list[object] = []
        for operand in node.values:
            value, ok = _const_value(operand, _depth + 1)
            if not ok:
                return None, False
            values.append(value)
        if isinstance(node.op, ast.And):
            result: object = True
            for value in values:
                if not value:
                    return value, True
                result = value
            return result, True
        if isinstance(node.op, ast.Or):
            for value in values:
                if value:
                    return value, True
            return values[-1], True
        return None, False
    if isinstance(node, ast.Compare):
        left, ok = _const_value(node.left, _depth + 1)
        if not ok:
            return None, False
        for op, comparator in zip(node.ops, node.comparators):
            right, ok = _const_value(comparator, _depth + 1)
            if not ok:
                return None, False
            matched, ok = _apply_compare(op, left, right)
            if not ok:
                return None, False
            if not matched:
                return False, True
            left = right
        return True, True
    return None, False


def _truth_status(node: ast.AST, _depth: int = 0) -> str | None:
    """Return ``"true"``/``"false"`` when truthiness is structurally fixed."""
    if _depth > _MAX_DEPTH:
        return None
    value, ok = _const_value(node, _depth)
    if ok:
        return "true" if value else "false"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _truth_status(node.operand, _depth + 1)
        if inner == "true":
            return "false"
        if inner == "false":
            return "true"
        return None
    if isinstance(node, ast.BoolOp):
        statuses = [_truth_status(value, _depth + 1)
                    for value in node.values]
        if isinstance(node.op, ast.Or):
            if "true" in statuses:
                return "true"
            if all(status == "false" for status in statuses):
                return "false"
        elif isinstance(node.op, ast.And):
            if "false" in statuses:
                return "false"
            if all(status == "true" for status in statuses):
                return "true"
    return None


def _copy_of_self(left: ast.AST, right: ast.AST,
                  call_assigned: set[str]) -> bool:
    return (
        isinstance(left, ast.Name)
        and left.id not in call_assigned
        and isinstance(right, ast.Call)
        and isinstance(right.func, ast.Name)
        and right.func.id in ("list", "tuple")
        and len(right.args) == 1
        and isinstance(right.args[0], ast.Name)
        and right.args[0].id == left.id
    )


def _legacy_tautology(test_name: str, test: ast.AST,
                      call_assigned: set[str]) -> dict | None:
    if isinstance(test, ast.Constant) and test.value is True:
        return _issue(
            test_name, "tautological_assertion",
            "assert True does not verify behavior")
    if isinstance(test, ast.Compare) and len(test.ops) == 1 \
            and len(test.comparators) == 1:
        left, right = test.left, test.comparators[0]
        if isinstance(test.ops[0], (ast.Eq, ast.Is, ast.Lt, ast.LtE,
                                    ast.Gt, ast.GtE)) \
                and not has_side_effect_expr(left) \
                and not has_side_effect_expr(right) \
                and ast.dump(left, include_attributes=False) == ast.dump(
                    right, include_attributes=False):
            return _issue(
                test_name, "tautological_assertion",
                "assertion compares an expression to itself")
        if isinstance(test.ops[0], (ast.Eq, ast.Is)):
            if _copy_of_self(left, right, call_assigned) \
                    or _copy_of_self(right, left, call_assigned):
                return _issue(
                    test_name, "tautological_assertion",
                    "assertion compares a value to a shallow copy of "
                    "itself; it cannot detect mutation or behavior")
    return None


def _constant_operand_issues(test_name: str, node: ast.BoolOp,
                             blocking: list[dict],
                             warnings: list[dict], *,
                             root: bool) -> None:
    """Inspect one side-effect-free BoolOp for constant-operand defects."""
    is_and = isinstance(node.op, ast.And)
    is_or = isinstance(node.op, ast.Or)
    if not (is_and or is_or):
        return
    status = _truth_status(node)
    if root:
        if status == "true":
            blocking.append(_issue(
                test_name, "tautological_assertion",
                "assertion is always true because a boolean operand is a "
                "truthy constant"))
            return
        if status == "false":
            blocking.append(_issue(
                test_name, "contradictory_assertion",
                "assertion is always false because a boolean operand is a "
                "falsy constant"))
            return
    elif status == "true":
        warnings.append(_issue(
            test_name, "tautological_assertion",
            "nested boolean subexpression is always true and has no effect"))
        return
    elif status == "false":
        warnings.append(_issue(
            test_name, "contradictory_assertion",
            "nested boolean subexpression is always false"))
        return
    for operand in node.values:
        value, ok = _const_value(operand)
        if not ok:
            continue
        if is_and and value:
            warnings.append(_issue(
                test_name, "noop_assertion",
                "assertion `and` operand is a truthy constant and has no "
                "effect"))
        elif is_or and not value:
            warnings.append(_issue(
                test_name, "noop_assertion",
                "assertion `or` operand is a falsy constant and has no "
                "effect"))


def assertion_lint_issues(test_name: str, code: str) -> dict:
    """Return blocking/warning assertion-lint issues for one test source."""
    blocking: list[dict] = []
    warnings: list[dict] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"blocking": blocking, "warnings": warnings}
    call_assigned: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) \
                and isinstance(node.value, ast.Call):
            call_assigned.add(node.targets[0].id)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        test = node.test
        legacy = _legacy_tautology(test_name, test, call_assigned)
        if legacy is not None:
            blocking.append(legacy)
            continue
        if isinstance(test, ast.Constant):
            if test.value:
                blocking.append(_issue(
                    test_name, "tautological_assertion",
                    "assertion uses a constant truthy value and does not "
                    "verify behavior"))
            # Bare falsy constants (e.g. assert False sentinels) keep the
            # historical behavior and are not linted here.
            continue
        if has_side_effect_expr(test):
            continue
        status = _truth_status(test)
        if status == "true":
            blocking.append(_issue(
                test_name, "tautological_assertion",
                "assertion is always true for constant or boolean-constant "
                "operands"))
            continue
        if status == "false":
            blocking.append(_issue(
                test_name, "contradictory_assertion",
                "assertion is always false for constant or boolean-constant "
                "operands"))
            continue
        if isinstance(test, ast.BoolOp):
            _constant_operand_issues(
                test_name, test, blocking, warnings, root=True)
        for sub in ast.walk(test):
            if sub is test or not isinstance(sub, ast.BoolOp):
                continue
            if has_side_effect_expr(sub):
                continue
            _constant_operand_issues(
                test_name, sub, blocking, warnings, root=False)
    return {"blocking": blocking, "warnings": warnings}


def tautology_issues(test_name: str, code: str) -> list[dict]:
    """Compatibility helper returning only the blocking assertion issues."""
    return assertion_lint_issues(test_name, code)["blocking"]
