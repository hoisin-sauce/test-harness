"""Neutral synthetic tests for the deterministic pure-call preflight oracle."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.invariant.support import deterministic_semantics as ds  # noqa: E402
from harness.invariant.support import preflight_oracle as po  # noqa: E402


def _contract(symbol: str = "f", module: str = "pkg.mod") -> dict:
    return {"exports": [{
        "module": module, "symbol": symbol, "kind": "function",
        "signature": f"{symbol}(value)", "parameters": {"value": "input"},
        "returns": "list", "raises": [], "behavior": [],
        "contract_refs": [],
    }]}


def _run(code: str, contract: object = None, features: dict | None = None):
    return po.preflight_oracle_problems(
        [{"name": "test_case", "code": code}], contract=contract,
        features=features)


def _rules(result: dict, bucket: str = "blocking") -> list[str]:
    return [str(item.get("rule")) for item in result[bucket]]


def _conflicts(result: dict) -> list[dict]:
    return [item for item in result["blocking"]
            if item.get("rule") == "contradictory_result_assertions"]


def _helper_case(helper_body: str = "return [1, 2]",
                 body: str | None = None) -> str:
    body = body or (
        "    assert f(value) == expected\n"
        "    assert f(value) == helper(value)\n")
    return (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(value):\n"
        f"    {helper_body}\n"
        "@pytest.mark.parametrize('value, expected', "
        "[([2, 1], [2, 1])])\n"
        "def test_case(value, expected):\n"
        f"{body}")


def test_parametrize_rows_extraction_and_dynamic_rows():
    tree = ast.parse(
        "import pytest\n"
        "ROWS = [(1, 2), (3, 6)]\n"
        "@pytest.mark.parametrize(argnames='x, expected', "
        "values=ROWS)\n"
        "def test_case(x, expected):\n"
        "    pass\n")
    constants = ds._module_literal_constants(tree)
    rows = po.parametrize_rows(tree.body[-1], constants)
    assert [row.index for row in rows] == [0, 1]
    assert [row.values for row in rows] == [
        {"x": 1, "expected": 2}, {"x": 3, "expected": 6}]
    assert rows[0].rendered == "{'expected': 2, 'x': 1}"

    mixed = ast.parse(
        "import pytest\n"
        "@pytest.mark.parametrize(('x', 'expected'), [\n"
        "    pytest.param(1, 2, id='a'),\n"
        "    make_dynamic_row(),\n"
        "    (3, 6),\n"
        "])\n"
        "def test_case(x, expected):\n"
        "    pass\n")
    fn = mixed.body[1]
    rows = po.parametrize_rows(fn, ds._module_literal_constants(mixed))
    assert [row.index for row in rows] == [0, 2]
    assert [row.values for row in rows] == [
        {"x": 1, "expected": 2}, {"x": 3, "expected": 6}]

    comp = ast.parse(
        "import pytest\n"
        "@pytest.mark.parametrize('x', [i * 2 for i in range(3)])\n"
        "def test_case(x):\n"
        "    pass\n")
    rows = po.parametrize_rows(
        comp.body[1], ds._module_literal_constants(comp))
    assert [(row.index, row.values["x"]) for row in rows] == [
        (0, 0), (1, 2), (2, 4)]

    loop_tree = ast.parse(
        "def test_case():\n"
        "    for value, expected in [([1], [1]), ([3], [3])]:\n"
        "        pass\n")
    loop_map = po.loop_rows(loop_tree.body[0])
    loop = next(iter(loop_map.values()))
    assert [row.index for row in loop] == [0, 1]
    assert [row.values for row in loop] == [
        {"value": [1], "expected": [1]},
        {"value": [3], "expected": [3]}]


def test_direct_call_helper_vs_literal_contradiction():
    code = _helper_case()
    res = _run(code, _contract())
    assert res["ok"] is False
    conflicts = _conflicts(res)
    assert len(conflicts) == 1
    issue = conflicts[0]
    assert issue["test"] == "test_case"
    assert issue["rule"] == "contradictory_result_assertions"
    assert issue["row_index"] == 0
    assert "value" in issue["rendered_row"]
    assert "f(" in issue["call"] and "[2, 1]" in issue["call"]
    assert issue["conflicting_values"] == ["[1, 2]", "[2, 1]"]
    assert issue["severity"] == "blocking"
    assert issue["line"] > 0 and "assert" in issue["excerpt"]
    assert "public contract" in issue["message"]
    assert "helper(value)" in issue["message"]
    assert "trusting the helper blindly" in issue["message"]
    assert [entry["value"] for entry in issue["assertions"]] == [
        "[1, 2]", "[2, 1]"] or sorted(
            entry["value"] for entry in issue["assertions"]) == [
                "[1, 2]", "[2, 1]"]

    # Contract metadata is optional; imported external callees still resolve.
    no_contract = _run(code, None)
    assert len(_conflicts(no_contract)) == 1


def test_assigned_result_variable_and_helper_either_side():
    assigned = _helper_case(body=(
        "    result = f(value)\n"
        "    assert result == expected\n"
        "    assert result == helper(value)\n"))
    assert len(_conflicts(_run(assigned, _contract()))) == 1

    left_helper = _helper_case(body=(
        "    assert helper(value) == f(value)\n"
        "    assert expected == f(value)\n"))
    assert len(_conflicts(_run(left_helper, _contract()))) == 1

    assigned_left = _helper_case(body=(
        "    result = f(value)\n"
        "    assert expected == result\n"
        "    assert helper(value) == result\n"))
    assert len(_conflicts(_run(assigned_left, _contract()))) == 1


def test_keyword_args_aliases_and_module_attribute_calls():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(value, flag=False)",
        "parameters": {"value": "input", "flag": "bool"},
        "returns": "list", "raises": [], "behavior": [],
        "contract_refs": [],
    }]}
    code = (
        "import pytest\n"
        "from pkg.mod import f as target\n"
        "def helper(value):\n"
        "    return [2]\n"
        "@pytest.mark.parametrize('value, expected', [(1, [1])])\n"
        "def test_case(value, expected):\n"
        "    assert target(value, flag=True) == expected\n"
        "    assert target(value=value, flag=True) == helper(value)\n")
    res = _run(code, contract)
    issues = _conflicts(res)
    assert len(issues) == 1
    assert "flag=True" in issues[0]["call"]

    positional_keyword = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "@pytest.mark.parametrize('value', [3])\n"
        "def test_case(value):\n"
        "    assert f(value) == [1]\n"
        "    assert f(value=value) == [2]\n")
    assert len(_conflicts(_run(positional_keyword, _contract()))) == 1

    module_call = (
        "import pytest\n"
        "import pkg.mod as m\n"
        "@pytest.mark.parametrize('value', [3])\n"
        "def test_case(value):\n"
        "    assert m.f(value) == [1]\n"
        "    assert m.f(value) == [2]\n")
    assert len(_conflicts(_run(module_call, _contract()))) == 1


def test_matching_rows_pass_without_findings():
    code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(value):\n"
        "    return list(value)\n"
        "@pytest.mark.parametrize('value, expected', "
        "[([2, 1], [2, 1]), ([4, 3], [4, 3])])\n"
        "def test_case(value, expected):\n"
        "    assert f(value) == expected\n"
        "    assert f(value) == helper(value)\n")
    res = _run(code, _contract())
    assert res["ok"] is True
    assert res["blocking"] == []
    assert res["stats"]["observations"] == 4


def test_row_derived_and_loop_expected_values():
    code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(value):\n"
        "    return [0]\n"
        "@pytest.mark.parametrize('value, factor', [(3, 2)])\n"
        "def test_case(value, factor):\n"
        "    expected = [value * factor]\n"
        "    assert f(value) == expected\n"
        "    assert f(value) == helper(value)\n")
    res = _run(code, _contract())
    issue = _conflicts(res)[0]
    assert issue["conflicting_values"] == ["[0]", "[6]"]
    assert any(entry["provenance"] == "row_value"
               for entry in issue["assertions"])

    loop_code = (
        "from pkg.mod import f\n"
        "def helper(value):\n"
        "    return [0]\n"
        "def test_case():\n"
        "    for value, expected in [([1], [1]), ([2], [2])]:\n"
        "        assert f(value) == expected\n"
        "        assert f(value) == helper(value)\n")
    loop_res = _run(loop_code, _contract())
    loop_issues = _conflicts(loop_res)
    assert [issue["row_index"] for issue in loop_issues] == [0, 1]
    assert all(issue["row_index"] in (0, 1) for issue in loop_issues)


def test_stateful_nonconcrete_unordered_mutating_and_budget_skip():
    stateful = (
        "from pkg.mod import f\n"
        "class Box:\n"
        "    def __init__(self):\n"
        "        self.items = []\n"
        "    def add(self, value):\n"
        "        self.items.append(value)\n"
        "        return len(self.items)\n"
        "def test_case():\n"
        "    box = Box()\n"
        "    assert box.add(1) == 1\n"
        "    assert box.add(1) == 2\n")
    assert _run(stateful, _contract())["blocking"] == []

    nonconcrete = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    assert f(make_value()) == 1\n"
        "    assert f(make_value()) == 2\n")
    assert _run(nonconcrete, _contract())["blocking"] == []

    unordered = _helper_case(
        helper_body="return [item for item in {1, 2}]",
        body=(
            "    assert f(value) == expected\n"
            "    assert f(value) == helper(value)\n"))
    assert _run(unordered, _contract())["blocking"] == []

    mutating = _helper_case(
        helper_body="value.append(9)\n    return [1]")
    assert _run(mutating, _contract())["blocking"] == []

    starred = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "@pytest.mark.parametrize('args', [([1],)])\n"
        "def test_case(args):\n"
        "    assert f(*args) == 1\n"
        "    assert f(*args) == 2\n")
    assert _run(starred, _contract())["blocking"] == []

    for max_evals in (0, 1):
        budget = _run(_helper_case(), _contract(),
                      features={"max_helper_evals": max_evals})
        assert budget["ok"] is True and budget["blocking"] == []
        assert "oracle_budget_exhausted" in _rules(budget, "warnings")
        assert budget["stats"]["skips"]["budget_exhausted"] > 0


def test_dynamic_rows_are_skipped_not_guessed():
    code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(value):\n"
        "    return [value]\n"
        "@pytest.mark.parametrize('value, expected', "
        "[(1, [1]), make_row(), (3, [3])])\n"
        "def test_case(value, expected):\n"
        "    assert f(value) == expected\n"
        "    assert f(value) == helper(value)\n")
    res = _run(code, _contract())
    assert res["blocking"] == []
    assert "oracle_skipped_dynamic_rows" in _rules(res, "warnings")
    assert res["stats"]["skips"]["dynamic_parametrize_rows"] >= 1

    all_dynamic = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "@pytest.mark.parametrize('value', make_rows())\n"
        "def test_case(value):\n"
        "    assert f(value) == [1]\n"
        "    assert f(value) == [2]\n")
    res = _run(all_dynamic, _contract())
    assert res["blocking"] == []
    assert "oracle_skipped_dynamic_rows" in _rules(res, "warnings")


def test_multiplicity_dedup_disagreement_is_conservative():
    code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(value):\n"
        "    return list(value)\n"
        "@pytest.mark.parametrize('value', [[1, 1, 2]])\n"
        "def test_case(value):\n"
        "    assert f(value) == helper(value)\n"
        "    assert f(value) == list(set(helper(value)))\n")
    res = _run(code, _contract())
    issues = _conflicts(res)
    assert len(issues) == 1
    issue = issues[0]
    assert issue["conflict_kind"] == "multiplicity_dedup"
    assert "[1, 1, 2]" in issue["conflicting_values"]
    assert "[1, 2]" in issue["conflicting_values"]
    assert "multiplicity" in issue["message"]
    assert res["stats"]["dedup_conflicts"] >= 1

    no_duplicates = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(value):\n"
        "    return list(value)\n"
        "@pytest.mark.parametrize('value', [[1, 2]])\n"
        "def test_case(value):\n"
        "    assert f(value) == helper(value)\n"
        "    assert f(value) == list(set(helper(value)))\n")
    assert _conflicts(_run(no_duplicates, _contract())) == []

    seen_list = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(value):\n"
        "    return list(value)\n"
        "def dedupe(value):\n"
        "    seen = []\n"
        "    for item in value:\n"
        "        if item not in seen:\n"
        "            seen.append(item)\n"
        "    return seen\n"
        "@pytest.mark.parametrize('value', [[1, 1, 2]])\n"
        "def test_case(value):\n"
        "    assert f(value) == helper(value)\n"
        "    assert f(value) == dedupe(helper(value))\n")
    seen_issues = _conflicts(_run(seen_list, _contract()))
    assert len(seen_issues) == 1
    assert seen_issues[0]["conflicting_values"] == ["[1, 1, 2]", "[1, 2]"]


def test_helper_raise_internal_error_only_when_definite():
    raising = _helper_case(helper_body="raise ValueError('bad')")
    res = _run(raising, _contract())
    assert "test_internal_expression_error" in _rules(res)
    assert _conflicts(res) == []
    issue = next(item for item in res["blocking"]
                 if item["rule"] == "test_internal_expression_error")
    assert issue["severity"] == "blocking"
    assert issue["row_index"] == 0
    assert "helper(value)" in issue["expression"]
    assert issue["exception"] in ("RuntimeError", "ValueError")
    assert "ValueError" in issue["message"]

    unreachable = (
        "from pkg.mod import f\n"
        "def helper(value):\n"
        "    raise ValueError('bad')\n"
        "def test_case():\n"
        "    if False:\n"
        "        assert f(1) == helper(1)\n")
    assert _run(unreachable, _contract())["blocking"] == []

    row_specific = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(value):\n"
        "    if value == 2:\n"
        "        raise ValueError('bad')\n"
        "    return [1]\n"
        "@pytest.mark.parametrize('value', [1, 2])\n"
        "def test_case(value):\n"
        "    assert f(value) == helper(value)\n")
    row_res = _run(row_specific, _contract())
    errors = [item for item in row_res["blocking"]
              if item["rule"] == "test_internal_expression_error"]
    assert len(errors) == 1
    assert errors[0]["row_index"] == 1


def test_output_is_deterministic_and_sorted():
    tests = [
        {"name": "test_case", "code": _helper_case()},
        {"name": "test_other", "code": (
            "import pytest\n"
            "from pkg.mod import f\n"
            "def helper(value):\n"
            "    return [0]\n"
            "@pytest.mark.parametrize('value', [[1], [1]])\n"
            "def test_case(value):\n"
            "    assert f(value) == [1]\n"
            "    assert f(value) == helper(value)\n")},
    ]
    first = po.preflight_oracle_problems(tests, _contract())
    second = po.preflight_oracle_problems(tests, _contract())
    assert json.dumps(first, sort_keys=True) == json.dumps(
        second, sort_keys=True)
    keys = [(item["test"], item["row_index"], item["call"], item["line"])
            for item in first["blocking"]]
    assert keys == sorted(keys)
    assert list(first["stats"]["skips"]) == sorted(first["stats"]["skips"])
