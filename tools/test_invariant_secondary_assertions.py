"""Neutral tests for bounded secondary-assertion consistency checks."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.invariant.support import public_contract_checks as pcc  # noqa: E402
from harness.invariant.support import public_validator as pv  # noqa: E402
from harness.invariant.support import secondary_assertion_checks as sac  # noqa: E402


def _contract() -> dict:
    return {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(value)", "parameters": {"value": "input value"},
        "returns": "list", "raises": [], "behavior": [],
        "contract_refs": [],
    }]}


def _issues(code: str) -> list[dict]:
    res = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": code}], _contract())
    return [item for item in res.get("blocking") or []
            if item.get("rule") == "contradictory_secondary_assertion"]


def _secondary_result(code: str) -> dict:
    return sac.secondary_assertion_problems(
        [{"name": "test_case", "code": code}], _contract())


def test_contradictory_all_elements_loop_is_blocked_with_evidence():
    code = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [1, 2, 3]\n"
        "    for item in result:\n"
        "        assert item == 0\n")
    issues = _issues(code)
    assert len(issues) == 1, issues
    message = issues[0]["message"]
    assert "assert item == 0" in message
    assert "[1, 2, 3]" in message
    assert "line 6" in message
    assert issues[0].get("line") == 6
    assert "assert item == 0" in str(issues[0].get("excerpt"))


def test_matching_all_elements_loop_is_accepted():
    code = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [0, 0, 0]\n"
        "    for item in result:\n"
        "        assert item == 0\n")
    assert _issues(code) == []


def test_index_secondary_assertion_contradiction_and_match():
    bad = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [1, 2, 3]\n"
        "    assert result[0] == 0\n")
    issues = _issues(bad)
    assert len(issues) == 1, issues
    assert "[1, 2, 3]" in issues[0]["message"]
    assert "result[0]" in issues[0]["message"]
    good = bad.replace("result[0] == 0", "result[0] == 1")
    assert _issues(good) == []


def test_if_on_concrete_length_only_checks_active_branch():
    active_bad = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [1, 2, 3]\n"
        "    if len(result) == 3:\n"
        "        assert result[0] == 0\n")
    assert len(_issues(active_bad)) == 1, _issues(active_bad)
    inactive_ok = active_bad.replace("len(result) == 3", "len(result) == 4")
    assert _issues(inactive_ok) == []
    active_ok = active_bad.replace("result[0] == 0", "result[0] == 1")
    assert _issues(active_ok) == []


def test_loop_conditional_assertion_uses_concrete_element_value():
    matching = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [0, 1, 0]\n"
        "    for item in result:\n"
        "        if item != 0:\n"
        "            assert item == 1\n")
    assert _issues(matching) == []
    contradictory = matching.replace("assert item == 1", "assert item == 2")
    issues = _issues(contradictory)
    assert len(issues) == 1, issues
    assert "[0, 1, 0]" in issues[0]["message"]


def test_alias_and_mutation_cases_fail_closed():
    cases = [
        (
            "direct mutation before loop",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    assert result == [1, 2, 3]\n"
            "    result.append(4)\n"
            "    for item in result:\n"
            "        assert item == 1\n",
        ),
        (
            "alias mutation before loop",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    assert result == [1, 2, 3]\n"
            "    alias = result\n"
            "    alias.append(4)\n"
            "    for item in result:\n"
            "        assert item == 1\n",
        ),
        (
            "alias assigned before establishment",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    alias = result\n"
            "    assert result == [1, 2, 3]\n"
            "    alias.pop()\n"
            "    for item in result:\n"
            "        assert item == 1\n",
        ),
        (
            "mutation inside loop body",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    assert result == [1, 2, 3]\n"
            "    for item in result:\n"
            "        result.append(item)\n"
            "        assert item == 1\n",
        ),
        (
            "slice iterable",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    assert result == [1, 2, 3]\n"
            "    for item in result[1:]:\n"
            "        assert item == 1\n",
        ),
    ]
    for label, code in cases:
        assert _issues(code) == [], (label, _issues(code))


def test_unknown_loop_helper_and_mutation_helpers_fail_closed():
    cases = [
        (
            "unknown iterable helper",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    assert result == [1, 2, 3]\n"
            "    for item in opaque_iterable(result):\n"
            "        assert item == 0\n",
        ),
        (
            "unknown expected helper",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    assert result == opaque_expected(1)\n"
            "    for item in result:\n"
            "        assert item == 0\n",
        ),
        (
            "unknown helper in bonus assertion",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    assert result == [0, 0]\n"
            "    for item in result:\n"
            "        assert item == opaque_value(item)\n",
        ),
        (
            "mutation helper before loop",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    assert result == [1, 2, 3]\n"
            "    mutate(result)\n"
            "    for item in result:\n"
            "        assert item == 1\n",
        ),
    ]
    for label, code in cases:
        assert _issues(code) == [], (label, _issues(code))


def test_pure_local_helper_and_parametrized_expected_rows():
    helper_code = (
        "from pkg.mod import f\n"
        "def ref(value):\n"
        "    return [value, value]\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == ref(2)\n"
        "    for item in result:\n"
        "        assert item == 3\n")
    issues = _issues(helper_code)
    assert len(issues) == 1, issues
    assert "[2, 2]" in issues[0]["message"]

    assigned_helper = (
        "from pkg.mod import f\n"
        "def ref(value):\n"
        "    return [value, value]\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    expected = ref(2)\n"
        "    assert result == expected\n"
        "    for item in result:\n"
        "        assert item == 2\n")
    assert _issues(assigned_helper) == []
    assigned_bad = assigned_helper.replace("assert item == 2",
                                           "assert item == 3")
    assert len(_issues(assigned_bad)) == 1, _issues(assigned_bad)

    row_code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "@pytest.mark.parametrize('expected', [[1, 2]])\n"
        "def test_case(expected):\n"
        "    result = f(1)\n"
        "    assert result == expected\n"
        "    for item in result:\n"
        "        assert item == 0\n")
    row_issues = _issues(row_code)
    assert len(row_issues) == 1, row_issues
    assert "expected" in row_issues[0]["message"]
    assert "[1, 2]" in row_issues[0]["message"]


def test_public_validator_wires_secondary_check_and_is_deterministic():
    code = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [1, 2]\n"
        "    for item in result:\n"
        "        assert item == 0\n")
    res = pv.validate_public_tests(
        [{"name": "test_case", "code": code}],
        contract=_contract(), invariants=[], features={})
    assert any(
        item.get("rule") == "contradictory_secondary_assertion"
        for item in res.get("blocking") or []), res
    first = _secondary_result(code)
    assert first["blocking"]
    for _ in range(3):
        assert _secondary_result(code) == first
    pcc_first = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": code}], _contract())
    for _ in range(3):
        assert pcc.public_contract_conflict_problems(
            [{"name": "test_case", "code": code}],
            _contract()) == pcc_first


def test_local_helper_mutation_invalidates_passed_arguments():
    cases = [
        (
            "helper statement clears argument",
            "from pkg.mod import f\n"
            "def clear_list(items):\n"
            "    items.clear()\n"
            "    return items\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    assert result == [1, 2, 3]\n"
            "    clear_list(result)\n"
            "    for item in result:\n"
            "        assert item == 1\n",
        ),
        (
            "helper assignment clears argument",
            "from pkg.mod import f\n"
            "def clear_list(items):\n"
            "    items.clear()\n"
            "    return items\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    assert result == [1, 2, 3]\n"
            "    refreshed = clear_list(result)\n"
            "    for item in result:\n"
            "        assert item == 1\n",
        ),
        (
            "helper keyword argument is tainted",
            "from pkg.mod import f\n"
            "def mutate(items):\n"
            "    items.append(4)\n"
            "    return items\n"
            "def test_case():\n"
            "    result = f(1)\n"
            "    assert result == [1, 2, 3]\n"
            "    mutate(items=result)\n"
            "    assert result[0] == 0\n",
        ),
    ]
    for label, code in cases:
        assert _issues(code) == [], (label, _issues(code))


def test_unordered_iteration_is_sticky_and_skips_later_assertions():
    code = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [1, 2, 3]\n"
        "    values = list({1, 2, 3})\n"
        "    assert result[0] == 0\n")
    assert _issues(code) == []
