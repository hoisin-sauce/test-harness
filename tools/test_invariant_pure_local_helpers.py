"""Neutral synthetic tests for pure local helper evaluation."""
from __future__ import annotations

import ast
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.invariant.support import pure_assertion_checks as pac  # noqa: E402
from harness.invariant.support import pure_eval as pe  # noqa: E402
from harness.invariant.support import pure_imports as pi  # noqa: E402
from harness.invariant.support import public_contract_checks as pcc  # noqa: E402
from harness.invariant.support import public_validator as pv  # noqa: E402


def _contract() -> dict:
    return {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(value)", "parameters": {"value": "input value"},
        "returns": "list", "raises": [], "behavior": [],
        "contract_refs": [],
    }]}


def _conflicts(code: str) -> list[dict]:
    res = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": code}], _contract())
    return [item for item in res["blocking"]
            if item.get("rule") == "contradictory_result_assertions"]


def _validator_conflicts(code: str) -> list[dict]:
    res = pv.validate_public_tests(
        [{"name": "test_case", "code": code}], contract=_contract())
    return [item for item in res["blocking"]
            if item.get("rule") == "contradictory_result_assertions"]


def _case(extra: str = "", helper_body: str = "return sorted(values)") -> str:
    return (
        "import pytest\n"
        "from pkg.mod import f\n"
        f"{extra}"
        "def helper(values):\n"
        f"    {helper_body}\n"
        "@pytest.mark.parametrize('values, expected', "
        "[([2, 1], [2, 1])])\n"
        "def test_case(values, expected):\n"
        "    result = f(values)\n"
        "    assert result == expected\n"
        "    assert result == helper(values)\n"
    )


def test_matching_helper_is_accepted():
    code = _case().replace("assert result == expected",
                           "assert result == [1, 2]")
    assert _conflicts(code) == []
    assert _validator_conflicts(code) == []


def test_contradictory_helper_blocked_via_public_validator():
    issues = _validator_conflicts(_case())
    assert len(issues) == 1
    message = issues[0]["message"]
    assert "[1, 2]" in message and "[2, 1]" in message
    assert "'values': [2, 1]" in message
    assert "helper(values)" in message
    assert "internally inconsistent" in message
    assert "public contract" in message
    assert "trusting the helper blindly" in message


def test_unused_allowlisted_import_in_helper_still_evaluates():
    code = _case(helper_body=(
        "from collections import deque\n"
        "    import heapq\n"
        "    return sorted(values)"))
    assert len(_conflicts(code)) == 1


def test_unsupported_target_star_and_relative_imports_are_skipped():
    for helper_body in (
            "import os\n    return sorted(values)",
            "from pkg.mod import g\n    return sorted(values)",
            "from collections import *\n    return sorted(values)",
            "from . import helper\n    return sorted(values)",
            "import collections.abc\n    return sorted(values)"):
        assert _conflicts(_case(helper_body=helper_body)) == [], helper_body
    stmt = ast.parse("from collections import *").body[0]
    try:
        pi.resolve_import_bindings(stmt)
    except pi.PureImportUnsupported:
        pass
    else:
        raise AssertionError("star import was accepted")
    relative = ast.parse("from . import helper").body[0]
    try:
        pi.resolve_import_bindings(relative)
    except pi.PureImportUnsupported:
        pass
    else:
        raise AssertionError("relative import was accepted")


def test_helper_calling_unknown_or_target_is_skipped():
    assert _conflicts(_case(helper_body="return other(values)")) == []
    code = (
        "import pytest\n"
        "from pkg.mod import f, g\n"
        "def helper(values):\n"
        "    return g(values)\n"
        "@pytest.mark.parametrize('values, expected', "
        "[([2, 1], [2, 1])])\n"
        "def test_case(values, expected):\n"
        "    result = f(values)\n"
        "    assert result == expected\n"
        "    assert result == helper(values)\n"
    )
    assert _conflicts(code) == []


def test_helper_mutation_is_skipped_and_inputs_isolated():
    mutate = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(values):\n"
        "    values.append(9)\n"
        "    return [1]\n"
        "@pytest.mark.parametrize('values, expected', [([2], [3])])\n"
        "def test_case(values, expected):\n"
        "    result = f(values)\n"
        "    assert result == expected\n"
        "    assert result == helper(values)\n"
    )
    assert _conflicts(mutate) == []
    setup_mutate = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(values):\n"
        "    values.append(9)\n"
        "    return [1]\n"
        "@pytest.mark.parametrize('values, expected', [([2], [3])])\n"
        "def test_case(values, expected):\n"
        "    derived = helper(values)\n"
        "    result = f(values)\n"
        "    assert result == expected\n"
        "    assert result == derived\n"
    )
    assert _conflicts(setup_mutate) == []
    nested_mutate = _case(helper_body=(
        "values[0].append(9)\n    return [1]"),
        ).replace("[([2, 1], [2, 1])]", "[([[2], [1]], [3])]")
    assert _conflicts(nested_mutate) == []

    shared = [1]
    constants = {"shared": shared}
    row = {"left": shared, "right": shared}
    isolated = pi.clone_literal_pair(constants, row)
    assert isolated is not None
    copied_constants, copied_row = isolated
    assert copied_row["left"] is copied_row["right"]
    assert copied_constants["shared"] is copied_row["left"]
    copied_row["left"].append(2)
    assert shared == [1]
    assert copied_constants["shared"] == [1, 2]
    assert row["left"] == [1]


def test_helper_limits_stop_without_blocking():
    for helper_body in (
            "i = 0\n    while i < 100000:\n        i += 1\n    return [i]",
            "return helper(values) if values else [1]",
            "return sorted(list(range(1000)))"):
        assert _conflicts(_case(helper_body=helper_body)) == [], helper_body
    budget = pi.HelperEvalBudget(max_evals=0)
    tree = ast.parse("def helper(x):\n    return x\n")
    evaluator = pe.evaluator_for_tree(tree, {"x": [1]})
    expr = ast.parse("helper(x)", mode="eval").body
    assert pi.evaluate_helper_expression(
        evaluator, expr, {"x": [1]}, budget) is pi.HELPER_SKIP


def test_helper_unsupported_constructs_and_exceptions_skipped():
    for helper_body in (
            "try:\n        return sorted(values)\n"
            "    except ValueError:\n        return []",
            "raise ValueError('bad')",
            "return object()",
            "return helper"):
        assert _conflicts(_case(helper_body=helper_body)) == [], helper_body


def test_multiple_rows_have_no_state_leakage_or_cross_row_memo():
    code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(values):\n"
        "    return [item * 2 for item in values]\n"
        "@pytest.mark.parametrize('values, expected', "
        "[([1], [2]), ([2], [5])])\n"
        "def test_case(values, expected):\n"
        "    result = f(values)\n"
        "    assert result == expected\n"
        "    assert result == helper(values)\n"
    )
    issues = _conflicts(code)
    assert len(issues) == 1
    message = issues[0]["message"]
    assert "'values': [2]" in message
    assert "[4]" in message and "[5]" in message
    assert "'values': [1]" not in message


def test_repeated_runs_are_deterministic():
    code = _case(helper_body="return set(values)")
    code = code.replace("([2, 1], [2, 1])", "([2, 1], [1])")
    first = _validator_conflicts(code)
    assert len(first) == 1
    for _ in range(3):
        assert _validator_conflicts(code) == first
    assert "set([" in first[0]["message"]


def test_set_order_iteration_is_skipped():
    for helper_body in (
            "out = []\n    for item in {3, 1, 2}:\n"
            "        out.append(item)\n    return out",
            "return list({3, 1, 2})"):
        assert _conflicts(_case(helper_body=helper_body)) == [], helper_body


def test_safe_module_level_import_and_helper_class():
    unused_module = _case(extra="from collections import deque\n")
    assert len(_conflicts(unused_module)) == 1
    math_module = _case(extra="import math\n",
                        helper_body="return [math.floor(values[0])]")
    assert len(_conflicts(math_module)) == 1
    class_code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "class Ref:\n"
        "    def __init__(self, values):\n"
        "        self.values = values\n"
        "    def compute(self):\n"
        "        return sorted(self.values)\n"
        "@pytest.mark.parametrize('values, expected', "
        "[([2, 1], [2, 1])])\n"
        "def test_case(values, expected):\n"
        "    result = f(values)\n"
        "    assert result == expected\n"
        "    assert result == Ref(values).compute()\n"
    )
    assert len(_conflicts(class_code)) == 1


def test_shadowed_or_imported_helper_is_skipped():
    param_shadow = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(values):\n"
        "    return [1]\n"
        "@pytest.mark.parametrize('values, expected, helper', "
        "[([2, 1], [2, 1], [9])])\n"
        "def test_case(values, expected, helper):\n"
        "    result = f(values)\n"
        "    assert result == expected\n"
        "    assert result == helper(values)\n"
    )
    assert _conflicts(param_shadow) == []

    local_assignment = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(values):\n"
        "    return [1]\n"
        "@pytest.mark.parametrize('values, expected', "
        "[([2, 1], [9])])\n"
        "def test_case(values, expected):\n"
        "    helper = lambda item: [1]\n"
        "    result = f(values)\n"
        "    assert result == expected\n"
        "    assert result == helper(values)\n"
    )
    assert _conflicts(local_assignment) == []

    module_import_shadow = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(values):\n"
        "    return [1]\n"
        "from pkg.mod import helper\n"
        "@pytest.mark.parametrize('values, expected', "
        "[([2, 1], [2, 1])])\n"
        "def test_case(values, expected):\n"
        "    result = f(values)\n"
        "    assert result == expected\n"
        "    assert result == helper(values)\n"
    )
    assert _conflicts(module_import_shadow) == []

    body_import_shadow = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(values):\n"
        "    return [1]\n"
        "@pytest.mark.parametrize('values, expected', "
        "[([2, 1], [2, 1])])\n"
        "def test_case(values, expected):\n"
        "    from pkg.mod import helper\n"
        "    result = f(values)\n"
        "    assert result == expected\n"
        "    assert result == helper(values)\n"
    )
    assert _conflicts(body_import_shadow) == []

    imported_only = (
        "import pytest\n"
        "from pkg.mod import f, helper\n"
        "@pytest.mark.parametrize('values, expected', "
        "[([2, 1], [2, 1])])\n"
        "def test_case(values, expected):\n"
        "    result = f(values)\n"
        "    assert result == expected\n"
        "    assert result == helper(values)\n"
    )
    assert _conflicts(imported_only) == []


def test_imported_symbol_marker_fails_closed():
    tree = ast.parse(
        "from collections import deque\n"
        "def uses_deque(values):\n"
        "    return list(deque(values))\n"
        "def unused_deque(values):\n"
        "    return sorted(values)\n")
    evaluator = pe.evaluator_for_tree(tree)
    assert evaluator.call_function(
        evaluator.functions["unused_deque"], [[2, 1]]) == [1, 2]
    try:
        evaluator.call_function(
            evaluator.functions["uses_deque"], [[2, 1]])
    except pe._UnknownPath:
        pass
    else:
        raise AssertionError("used imported marker did not fail closed")
    assert pi.resolve_import_bindings(
        ast.parse("from collections import deque").body[0])
    assert not pi.is_concrete_value(pi.PureImportedSymbol("collections",
                                                          "deque"))
    assert pac._same_value([1, 2], [1, 2])


def _rules(code: str) -> list[str]:
    res = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": code}], _contract())
    return [item.get("rule") for item in res["blocking"]]


def _call_unknown(tree_source: str, fn_name: str, args: list,
                  env: dict | None = None) -> None:
    tree = ast.parse(tree_source)
    evaluator = pe.evaluator_for_tree(tree, dict(env or {}))
    try:
        evaluator.call_function(evaluator.functions[fn_name], args)
    except (pe._UnknownPath, pe.PureEvalError, pe.PureEvalLimit):
        return
    raise AssertionError(f"{fn_name} did not fail closed")


def test_formatted_value_conversion_and_format_spec_fail_closed():
    for expr in ('f"{x!r}"', 'f"{x:03d}"', 'f"{x:.2f}"'):
        evaluator = pe.PureEvaluator({})
        try:
            evaluator.eval_expr(ast.parse(expr, mode="eval").body,
                                {"x": 2})
        except pe._UnknownPath:
            pass
        else:
            raise AssertionError(expr)
    for expr in ("f'{values[0]!r}'", "f'{values[0]:03d}'",
                 "f'{values[0]:.2f}'"):
        code = _case(helper_body=f"return [{expr}]")
        assert _conflicts(code) == [], expr


def test_resource_bounds_stop_before_large_allocations():
    evaluator = pe.PureEvaluator({})
    for expr in ("[0] * 1000000000", "'a' * 1000000000",
                 "10 ** 100000", "1 << 100000"):
        started = time.monotonic()
        try:
            evaluator.eval_expr(ast.parse(expr, mode="eval").body, {})
        except pe.PureEvalLimit:
            pass
        else:
            raise AssertionError(expr)
        assert time.monotonic() - started < 2.0, expr

    node = ast.parse("big * big", mode="eval").body
    node.left = ast.Constant(value=1 << 3000)
    node.right = ast.Constant(value=1 << 3000)
    try:
        evaluator.eval_expr(node, {})
    except pe.PureEvalLimit:
        pass
    else:
        raise AssertionError("large integer multiplication not bounded")

    node = ast.parse("big ** 2", mode="eval").body
    node.left = ast.Constant(value=1 << 3000)
    try:
        evaluator.eval_expr(node, {})
    except pe.PureEvalLimit:
        pass
    else:
        raise AssertionError("large pow growth not bounded")

    for source in (
            "def f():\n    x = [0]\n    x *= 1000000000\n    return x\n",
            "def f():\n    x = 10\n    x **= 100000\n    return x\n",
            "def f():\n    a, b = range(100000000)\n    return a\n"):
        tree = ast.parse(source)
        ev = pe.evaluator_for_tree(tree)
        try:
            ev.call_function(ev.functions["f"], [])
        except pe.PureEvalLimit:
            pass
        else:
            raise AssertionError(source)

    assert MemoryError in pe.PURE_VALUE_ERRORS
    assert MemoryError in pe.SANDBOX_ERRORS
    assert MemoryError in pac._PURE_ERRORS


def test_regex_invalid_and_backtracking_patterns_skip_promptly():
    assert re.error in pac._PURE_ERRORS
    env = dict(pe.SAFE_MODULES)
    tree_source = (
        "import re\n"
        "def invalid(text):\n"
        "    return re.match('[', text)\n"
        "def risky(text):\n"
        "    return re.match('(a+)+$', text)\n"
        "def simple(text):\n"
        "    return bool(re.match('[a-z]+$', text))\n")
    _call_unknown(tree_source, "invalid", ["abc"], env)
    started = time.monotonic()
    _call_unknown(tree_source, "risky", ["a" * 200], env)
    assert time.monotonic() - started < 2.0
    tree = ast.parse(tree_source)
    evaluator = pe.evaluator_for_tree(tree, env)
    assert evaluator.call_function(
        evaluator.functions["simple"], ["abc"]) is True
    invalid_code = _case(
        extra="import re\n",
        helper_body="return re.match('[', values)")
    assert _conflicts(invalid_code) == []


def test_deterministic_if_keeps_assignments_and_terminators_stop_block():
    persisted = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('values', [([1],)])\n"
        "def test_case(values):\n"
        "    result = 2\n"
        "    if True:\n"
        "        result = 1\n"
        "    assert result == 1\n")
    assert "false_pure_assertion" not in _rules(persisted)
    still_false = persisted.replace("result = 1", "result = 3")
    assert "false_pure_assertion" in _rules(still_false)
    for terminator in ("return", "raise ValueError('stop')"):
        code = (
            "import pytest\nfrom pkg.mod import f\n"
            "@pytest.mark.parametrize('values', [([1],)])\n"
            "def test_case(values):\n"
            "    result = f(values)\n"
            "    assert result == [1]\n"
            f"    {terminator}\n"
            "    assert result == [2]\n")
        rules = _rules(code)
        assert "contradictory_result_assertions" not in rules, terminator
        assert "false_pure_assertion" not in rules, terminator


def test_pure_instance_special_operations_fail_closed():
    source = (
        "class Box:\n"
        "    def __init__(self, value):\n"
        "        self.value = value\n"
        "    def __bool__(self):\n"
        "        return False\n"
        "    def __eq__(self, other):\n"
        "        return True\n"
        "    def __str__(self):\n"
        "        return 'box'\n"
        "def make(value):\n"
        "    return Box(value)\n"
        "def truth(value):\n"
        "    return bool(Box(value))\n"
        "def branch(value):\n"
        "    if Box(value):\n"
        "        return 1\n"
        "    return 2\n"
        "def order(a, b):\n"
        "    return Box(a) < Box(b)\n"
        "def equal(a, b):\n"
        "    return Box(a) == Box(b)\n"
        "def text(value):\n"
        "    return str(Box(value))\n"
        "def shown(value):\n"
        "    return f'{Box(value)}'\n"
        "def kind(value):\n"
        "    return isinstance(Box(value), int)\n")
    tree = ast.parse(source)
    evaluator = pe.evaluator_for_tree(tree)
    inst = evaluator.call_function(evaluator.functions["make"], [3])
    assert isinstance(inst, pe.PureInstance)
    for name, args in (("truth", [1]), ("branch", [1]),
                       ("order", [1, 2]), ("equal", [1, 1]),
                       ("text", [1]), ("shown", [1]), ("kind", [1])):
        _call_unknown(source, name, args)


def test_opaque_subscript_slice_attribute_and_augassign_mutations():
    mutations = (
        ("    result[0] = 9\n", ""),
        ("    result[:] = [9]\n", ""),
        ("    result.attr = 9\n", "    result.append(9)\n"),
        ("    result += [10]\n", "    result.append(9)\n"),
        ("    result[0] += 1\n", ""),
    )
    for mutation, setup in mutations:
        code = (
            "import pytest\nfrom pkg.mod import f\n"
            "@pytest.mark.parametrize('values', [([1],)])\n"
            "def test_case(values):\n"
            "    result = f(values)\n"
            "    assert result == [1, 2]\n"
            f"{setup}"
            f"{mutation}"
            "    assert result == [1, 2]\n")
        rules = _rules(code)
        assert "mutated_opaque_assertion" not in rules, (mutation, rules)
    appended = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [1, 2]\n"
        "    result.append(9)\n"
        "    assert result == [1, 2]\n")
    assert "mutated_opaque_assertion" in _rules(appended)


def test_same_value_uses_python_equality_with_numeric_edge_cases():
    assert pac._same_value(2, 2.0)
    assert pac._same_value(True, 1)
    assert pac._same_value({1}, {1.0})
    assert pac._same_value(1 + 2j, 1 + 2j)
    nan = float("nan")
    assert pac._same_value(nan, nan)
    assert not pac._same_value([1], (1,))
    numeric = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == 2\n"
        "    assert result == 2.0\n")
    assert _conflicts(numeric) == []
    bool_int = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == True\n"
        "    assert result == 1\n")
    assert _conflicts(bool_int) == []


def test_uncloneable_row_fails_closed_without_mutating_inputs():
    assert pi.clone_literal_pair({"x": [1]}, {"x": [1], "c": 1j}) is None
    code = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('values, marker', [([1], 1j)])\n"
        "def test_case(values, marker):\n"
        "    values.append(9)\n"
        "    result = f(values)\n"
        "    assert values == [1]\n")
    rules = _rules(code)
    assert "false_pure_assertion" not in rules, rules
    assert "contradictory_result_assertions" not in rules, rules


def test_memoization_isolates_mutables_and_tracks_closure_changes():
    tree = ast.parse("K = 1\ndef helper(x):\n    return [x + K]\n")
    evaluator = pe.evaluator_for_tree(tree, {})
    helper_source = ast.unparse(evaluator.functions["helper"].node)
    expr = ast.parse("helper(x)", mode="eval").body
    budget = pi.HelperEvalBudget()
    first = pi.evaluate_helper_expression(
        evaluator, expr, {"x": 1}, budget, helper_source=helper_source)
    assert first == [2]
    first.append(99)
    second = pi.evaluate_helper_expression(
        evaluator, expr, {"x": 1}, budget, helper_source=helper_source)
    assert second == [2]
    assert second is not first
    evaluator.functions["helper"].closure["K"] = 5
    third = pi.evaluate_helper_expression(
        evaluator, expr, {"x": 1}, budget, helper_source=helper_source)
    assert third == [6]


def test_annotation_builtins_are_defined():
    code = (
        "from pkg.mod import f\n"
        "def test_case(value: range, other: complex,\n"
        "              third: frozenset) -> Exception:\n"
        "    assert f(value) is not None\n")
    tree = ast.parse(code)
    fn = next(node for node in tree.body
              if isinstance(node, ast.FunctionDef))
    missing = pac._undefined_annotation_names(tree, fn)
    assert missing == [], missing
    res = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": code}], _contract())
    assert not any(item.get("rule") == "undefined_annotation_name"
                   for item in res["blocking"]), res


def test_stop_iteration_and_boundary_errors_skip_cleanly():
    for err in (StopIteration, OverflowError, RecursionError, MemoryError):
        assert err in pe.PURE_VALUE_ERRORS
        assert err in pe.SANDBOX_ERRORS
        assert err in pac._PURE_ERRORS
    direct = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    value = next(iter([]))\n"
        "    assert value == 1\n")
    assert _rules(direct) == []
    helper = (
        "from pkg.mod import f\n"
        "def helper():\n"
        "    return next(iter([]))\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == helper()\n"
        "    assert result == [1]\n")
    assert _rules(helper) == []
    valid = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    value = next(iter([3]))\n"
        "    assert value == 3\n")
    assert "false_pure_assertion" not in _rules(valid)


def test_unknown_if_branches_invalidate_assigned_and_called_state():
    permissive = [
        (
            "assigned scalar in unknown branch",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    x = 0\n"
            "    if unknown_flag:\n"
            "        x = 1\n"
            "    assert x == 1\n",
        ),
        (
            "mutated list in unknown branch",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    items = [1, 2]\n"
            "    if unknown_flag:\n"
            "        items.append(3)\n"
            "    assert items == [1, 2, 3]\n",
        ),
        (
            "call argument in unknown condition",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    items = [1, 2]\n"
            "    if opaque_pred(items):\n"
            "        pass\n"
            "    assert items == [1, 2, 3]\n",
        ),
        (
            "opaque result reassigned in unknown branch",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    assert result == [1]\n"
            "    if unknown_flag:\n"
            "        result = [2]\n"
            "    assert result == [2]\n",
        ),
    ]
    for label, code in permissive:
        rules = _rules(code)
        assert "false_pure_assertion" not in rules, (label, rules)
        assert "contradictory_result_assertions" not in rules, (label, rules)
    still_checked = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    x = 0\n"
        "    if False:\n"
        "        x = 1\n"
        "    assert x == 1\n")
    assert "false_pure_assertion" in _rules(still_checked)


def test_unordered_iteration_skips_top_level_assertions_across_seeds():
    deterministic_false = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    seen = list({'alpha', 'beta', 'gamma'})\n"
        "    assert seen == []\n")
    rules = _rules(deterministic_false)
    assert "false_pure_assertion" not in rules
    assert "contradictory_result_assertions" not in rules
    seed_code = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    seen = list({'alpha', 'beta', 'gamma'})\n"
        "    assert seen == ['alpha', 'beta', 'gamma']\n")
    import os
    import subprocess
    script = (
        "import json, os\n"
        "from harness.invariant.support import public_contract_checks as pcc\n"
        "contract = {'exports': [{'module': 'pkg.mod', 'symbol': 'f', "
        "'kind': 'function', 'signature': 'f(value)', 'parameters': "
        "{'value': 'input value'}, 'returns': 'list', 'raises': [], "
        "'behavior': [], 'contract_refs': []}]}\n"
        "res = pcc.public_contract_conflict_problems(\n"
        "    [{'name': 'test_case', 'code': os.environ['CASE_CODE']}], "
        "contract)\n"
        "print(json.dumps([x.get('rule') for x in res['blocking']]))\n"
    )
    for seed in ("1", "2", "12345"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        env["CASE_CODE"] = seed_code
        proc = subprocess.run(
            [sys.executable, "-c", script], cwd=str(ROOT),
            env=env, capture_output=True, text=True, check=True)
        assert "false_pure_assertion" not in proc.stdout, (seed, proc.stdout)
        assert "contradictory_result_assertions" not in proc.stdout, (
            seed, proc.stdout)


def test_falsy_concrete_builtin_values_trigger_false_assertion():
    falsey = [
        ("x = 0\n    assert x", "zero"),
        ("items = []\n    assert items", "empty list"),
        ("text = ''\n    assert text", "empty string"),
        ("mapping = {}\n    assert mapping", "empty dict"),
        ("items = set()\n    assert items", "empty set"),
        ("value = None\n    assert value", "none"),
        ("flag = False\n    assert flag", "false"),
    ]
    for body, label in falsey:
        code = (
            "from pkg.mod import f\n"
            "def test_case():\n"
            f"    {body}\n")
        assert "false_pure_assertion" in _rules(code), (label, _rules(code))
    truthy = [
        "x = 1\n    assert x",
        "items = [1]\n    assert items",
        "text = 'x'\n    assert text",
        "mapping = {'a': 1}\n    assert mapping",
        "flag = True\n    assert flag",
    ]
    for body in truthy:
        code = (
            "from pkg.mod import f\n"
            "def test_case():\n"
            f"    {body}\n")
        assert "false_pure_assertion" not in _rules(code), (
            body, _rules(code))


def test_concrete_reassignment_resets_stale_opaque_tracking():
    conflicting = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [1]\n"
        "    result = [1]\n"
        "    assert result == [2]\n")
    rules = _rules(conflicting)
    assert "contradictory_result_assertions" not in rules, rules
    assert "false_pure_assertion" in rules, rules
    consistent = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [1]\n"
        "    result = [2]\n"
        "    assert result == [2]\n")
    assert "contradictory_result_assertions" not in _rules(consistent)
    assert "false_pure_assertion" not in _rules(consistent)
    mutated_then_rebound = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [1, 2]\n"
        "    result.append(9)\n"
        "    result = [3]\n"
        "    assert result == [3]\n")
    rules = _rules(mutated_then_rebound)
    assert "mutated_opaque_assertion" not in rules, rules
    assert "contradictory_result_assertions" not in rules, rules


def test_preserve_mutables_uses_identifier_boundaries():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "sort", "kind": "function",
        "signature": "sort(x)", "parameters": {"x": "values"},
        "returns": "list", "raises": [], "behavior": ["does not mutate input"],
        "contract_refs": [],
    }]}
    false_match = (
        "import pytest\n"
        "from pkg.mod import sort\n"
        "@pytest.mark.parametrize('values', [[2]])\n"
        "def test_case(values):\n"
        "    sorted_values = list(values)\n"
        "    run(values)\n"
        "    assert values == [9]\n")
    res = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": false_match}], contract)
    assert not any(item.get("rule") == "false_pure_assertion"
                   for item in res["blocking"]), res
    real_call = (
        "import pytest\n"
        "from pkg.mod import sort\n"
        "@pytest.mark.parametrize('values', [[2]])\n"
        "def test_case(values):\n"
        "    result = sort(values)\n"
        "    assert values == [9]\n")
    res = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": real_call}], contract)
    assert any(item.get("rule") == "false_pure_assertion"
               for item in res["blocking"]), res


def test_unordered_frozenset_unpack_fails_closed():
    tree = ast.parse("def helper():\n    a, b = fs\n    return [a, b]\n")
    evaluator = pe.evaluator_for_tree(tree, {"fs": frozenset({1, 2})})
    try:
        evaluator.call_function(evaluator.functions["helper"], [])
    except pe.PureEvalError:
        pass
    else:
        raise AssertionError("frozenset unpack was accepted")
    helper_tree = ast.parse(
        "def helper(values):\n    a, b = values\n    return [a, b]\n")
    helper_evaluator = pe.evaluator_for_tree(helper_tree)
    expr = ast.parse("helper(values)", mode="eval").body
    result = pi.evaluate_helper_expression(
        helper_evaluator, expr, {"values": frozenset({1, 2})},
        pi.HelperEvalBudget())
    assert result is pi.HELPER_SKIP


def _call_unknown_path(source: str, fn_name: str, args: list) -> None:
    tree = ast.parse(source)
    evaluator = pe.evaluator_for_tree(tree)
    try:
        evaluator.call_function(evaluator.functions[fn_name], args)
    except pe._UnknownPath:
        return
    raise AssertionError(f"{fn_name} did not yield unknown")


def test_builtin_inheritance_constructs_base_values():
    source = (
        "class MyStr(str):\n"
        "    pass\n"
        "class MyInt(int):\n"
        "    pass\n"
        "class MyList(list):\n"
        "    pass\n"
        "class SubStr(MyStr):\n"
        "    pass\n"
        "def as_text(value):\n"
        "    return MyStr(value)\n"
        "def as_int(value):\n"
        "    return MyInt(value)\n"
        "def as_list(value):\n"
        "    return MyList(value)\n"
        "def sub_text(value):\n"
        "    return SubStr(value)\n"
        "def is_text(value):\n"
        "    return isinstance(MyStr(value), str)\n"
    )
    tree = ast.parse(source)
    evaluator = pe.evaluator_for_tree(tree)
    assert evaluator.call_function(evaluator.functions["as_text"], ["abc"]) == "abc"
    assert evaluator.call_function(evaluator.functions["as_int"], ["7"]) == 7
    assert evaluator.call_function(evaluator.functions["as_list"], [[1, 2]]) == [1, 2]
    assert evaluator.call_function(evaluator.functions["sub_text"], ["xyz"]) == "xyz"
    assert evaluator.call_function(evaluator.functions["is_text"], ["abc"]) is True


def test_custom_or_unknown_class_construction_is_unknown_not_error():
    source = (
        "class NewStr(str):\n"
        "    def __new__(cls, value):\n"
        "        return str.__new__(cls, value)\n"
        "class InitStr(str):\n"
        "    def __init__(self, value):\n"
        "        super().__init__(value)\n"
        "class UnknownBase(MissingBase):\n"
        "    pass\n"
        "class MultiBase(str, int):\n"
        "    pass\n"
        "def new_text(value):\n"
        "    return NewStr(value)\n"
        "def init_text(value):\n"
        "    return InitStr(value)\n"
        "def unknown_text(value):\n"
        "    return UnknownBase(value)\n"
        "def multi_text(value):\n"
        "    return MultiBase(value)\n"
    )
    for name in ("new_text", "init_text", "unknown_text", "multi_text"):
        _call_unknown_path(source, name, ["abc"])
