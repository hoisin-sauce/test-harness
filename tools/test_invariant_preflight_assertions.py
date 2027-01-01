"""CPU tests for side-effect-safe assertion tautology/no-op linting."""
from __future__ import annotations

import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.invariant.support import assertion_lint as al  # noqa: E402
from harness.invariant.support import deterministic_semantics as ds  # noqa: E402


def _test(code: str, name: str = "test_case") -> list[dict]:
    return [{"name": name, "kind": "positive", "code": code}]


def _lint(code: str) -> dict:
    return al.assertion_lint_issues("test_case", code)


def _rules(items: list[dict]) -> set[str]:
    return {item["rule"] for item in items}


def test_or_true_and_truthy_constants_are_blocking_tautologies():
    for expression in [
        "x or True",
        "x or 1",
        "x or 'nonempty'",
        "x or [1]",
        "True or x",
        "(x or True) or y",
    ]:
        code = f"def test_case():\n    x = get()\n    assert {expression}\n"
        res = _lint(code)
        assert res["blocking"], (expression, res)
        assert "tautological_assertion" in _rules(res["blocking"]), res
        assert res["warnings"] == [], (expression, res)


def test_and_false_and_falsy_constants_are_blocking_contradictions():
    for expression in [
        "x and False",
        "x and 0",
        "x and ''",
        "x and None",
        "x and []",
        "False and x",
    ]:
        code = f"def test_case():\n    x = get()\n    assert {expression}\n"
        res = _lint(code)
        assert res["blocking"], (expression, res)
        assert "contradictory_assertion" in _rules(res["blocking"]), res
        assert res["warnings"] == [], (expression, res)


def test_nested_boolop_and_not_constant_folding():
    always_true = [
        "not (x and False)",
        "not (x and 0)",
        "not ((x or False) and False)",
    ]
    for expression in always_true:
        res = _lint(f"def test_case():\n    assert {expression}\n")
        assert "tautological_assertion" in _rules(res["blocking"]), (
            expression, res)
    always_false = [
        "not (x or True)",
        "not (x or 1)",
        "(x and False) and y",
    ]
    for expression in always_false:
        res = _lint(f"def test_case():\n    assert {expression}\n")
        assert "contradictory_assertion" in _rules(res["blocking"]), (
            expression, res)
    nested_noop = _lint(
        "def test_case():\n    assert (x and True) or (y or False)\n")
    assert nested_noop["blocking"] == [], nested_noop
    assert "noop_assertion" in _rules(nested_noop["warnings"]), nested_noop
    nested_tautology = _lint(
        "def test_case():\n    assert (x or True) and y\n")
    assert nested_tautology["blocking"] == [], nested_tautology
    assert "tautological_assertion" in _rules(nested_tautology["warnings"]), (
        nested_tautology)


def test_and_true_or_false_are_noop_warnings():
    for expression in [
        "x and True",
        "x and (1 + 1)",
        "x or False",
        "x or (0 or '')",
    ]:
        res = _lint(f"def test_case():\n    assert {expression}\n")
        assert res["blocking"] == [], (expression, res)
        assert "noop_assertion" in _rules(res["warnings"]), (expression, res)


def test_constant_only_comparisons_and_unary_not():
    tautologies = [
        "1 + 1 == 2",
        "2 > 1",
        "1 != 2",
        "'a' in 'abc'",
        "'z' not in 'abc'",
        "(1, 2) == (1, 2)",
        "not (1 == 2)",
        "1",
    ]
    for expression in tautologies:
        res = _lint(f"def test_case():\n    assert {expression}\n")
        assert "tautological_assertion" in _rules(res["blocking"]), (
            expression, res)
    contradictions = [
        "1 + 1 == 3",
        "2 < 1",
        "1 == 2",
        "(1, 2) == (1, 3)",
        "not (1 == 1)",
    ]
    for expression in contradictions:
        res = _lint(f"def test_case():\n    assert {expression}\n")
        assert "contradictory_assertion" in _rules(res["blocking"]), (
            expression, res)


def test_side_effecting_expressions_are_not_flagged():
    cases = [
        "def test_case():\n    assert check(x) or True\n",
        "def test_case():\n    assert check(x) and False\n",
        "def test_case():\n    assert check(x) and True\n",
        "def test_case():\n    assert check(x) or False\n",
        "def test_case():\n    assert data[0] or True\n",
        "def test_case():\n    assert data[0] and False\n",
        "def test_case():\n    assert (x or True) and check(y)\n",
        "async def test_case():\n    assert x or True or await check()\n",
        "def test_case():\n    assert (yield 1) or True\n",
        "def test_case():\n    assert (z := check()) and False\n",
    ]
    for code in cases:
        res = _lint(code)
        assert res["blocking"] == [], (code, res)
        assert res["warnings"] == [], (code, res)
    # Existing side-effect guard also keeps stateful self-comparisons.
    for expression in ["f() == f()", "f() != f()"]:
        res = _lint(f"def test_case():\n    assert {expression}\n")
        assert res["blocking"] == [], (expression, res)


def test_existing_tautologies_and_sentinels_preserved():
    for code in [
        "def test_case():\n    assert True\n",
        "def test_case():\n    x = 1\n    assert x == x\n",
        "def test_case():\n    x = 1\n    assert x < x\n",
        "def test_case():\n    x = 1\n    assert x is x\n",
        "def test_case():\n    items = [1, 2]\n"
        "    assert items == list(items)\n",
        "def test_case():\n    items = [1, 2]\n"
        "    assert tuple(items) == items\n",
    ]:
        res = _lint(code)
        assert "tautological_assertion" in _rules(res["blocking"]), (
            code, res)
    accepted = [
        "def test_case():\n    x = float('nan')\n    assert x != x\n",
        "def test_case():\n    starts = [3, 1, 2]\n"
        "    assert starts == sorted(starts)\n",
        "def test_case():\n    x = list(x)\n    assert x == list(x)\n",
        "def test_case():\n    assert False\n",
        "def test_case():\n    assert False, 'should have raised'\n",
        "def test_case():\n    assert None\n",
    ]
    for code in accepted:
        res = _lint(code)
        assert res["blocking"] == [], (code, res)
        assert res["warnings"] == [], (code, res)


def test_deterministic_semantic_problems_integration_blocking_and_warnings():
    res = ds.deterministic_semantic_problems(
        _test("def test_case():\n    x = get()\n    assert x or True\n"), {})
    assert res["ok"] is False, res
    assert "tautological_assertion" in _rules(res["blocking"]), res

    res = ds.deterministic_semantic_problems(
        _test("def test_case():\n    x = get()\n    assert x and False\n"), {})
    assert res["ok"] is False, res
    assert "contradictory_assertion" in _rules(res["blocking"]), res

    res = ds.deterministic_semantic_problems(
        _test("def test_case():\n    x = get()\n    assert x and True\n"), {})
    assert res["ok"] is True, res
    assert res["blocking"] == [], res
    assert "noop_assertion" in _rules(res["warnings"]), res

    res = ds.deterministic_semantic_problems(
        _test("def test_case():\n    x = get()\n    assert x or False\n"), {})
    assert res["ok"] is True, res
    assert "noop_assertion" in _rules(res["warnings"]), res

    res = ds.deterministic_semantic_problems(
        _test("def test_case():\n    x = get()\n    assert x or True\n"
              "    assert x and True\n"), {})
    assert res["ok"] is False, res
    assert "tautological_assertion" in _rules(res["blocking"]), res
    assert "noop_assertion" in _rules(res["warnings"]), res

    legacy = ds._tautology_issues(
        "test_case", "def test_case():\n    assert x and True\n")
    assert legacy == [], legacy
    legacy = ds._tautology_issues(
        "test_case", "def test_case():\n    assert x or True\n")
    assert isinstance(legacy, list) and legacy, legacy
    assert set(legacy[0]) == {"test", "rule", "message"}, legacy
    assert legacy[0]["rule"] == "tautological_assertion", legacy
