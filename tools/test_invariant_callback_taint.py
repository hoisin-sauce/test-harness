"""Neutral tests for callback/closure escape taint in pure assertion checks."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.invariant.support import public_contract_checks as pcc  # noqa: E402
from harness.invariant.support import public_validator as pv  # noqa: E402


def _contract() -> dict:
    return {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(value)", "parameters": {"value": "input value"},
        "returns": "list", "raises": [], "behavior": [],
        "contract_refs": [],
    }]}


def _res(code: str) -> dict:
    return pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": code}], _contract())


def _rules(code: str) -> set[str]:
    return {item.get("rule") for item in _res(code).get("blocking") or []}


def test_lambda_and_closure_mutation_is_not_false_pure_assertion():
    cases = [
        (
            "inline lambda callback",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    calls = []\n"
            "    run(1, lambda x: calls.append(x))\n"
            "    assert calls == [0.1]\n",
        ),
        (
            "named lambda callback",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    calls = []\n"
            "    cb = lambda x: calls.append(x)\n"
            "    run(1, cb)\n"
            "    assert calls == [0.1]\n",
        ),
        (
            "local closure callback",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    calls = []\n"
            "    def cb(x):\n"
            "        calls.append(x)\n"
            "    run(1, cb)\n"
            "    assert calls == [0.1]\n",
        ),
        (
            "local class callback object",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    calls = []\n"
            "    class Sink:\n"
            "        def __call__(self, value):\n"
            "            calls.append(value)\n"
            "    sink = Sink()\n"
            "    run(1, sink)\n"
            "    assert calls == [0.1]\n",
        ),
        (
            "local fake method reference",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    calls = []\n"
            "    class Sink:\n"
            "        def record(self, value):\n"
            "            calls.append(value)\n"
            "    sink = Sink()\n"
            "    run(1, sink.record)\n"
            "    assert calls == [0.1]\n",
        ),
        (
            "aliased list passed to opaque call",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    calls = []\n"
            "    alias = calls\n"
            "    run(1, alias)\n"
            "    assert calls == [0.1]\n",
        ),
        (
            "nonlocal scalar rebound by closure",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    count = 0\n"
            "    def cb():\n"
            "        nonlocal count\n"
            "        count += 1\n"
            "    run(cb)\n"
            "    assert count == 1\n",
        ),
        (
            "nonlocal list rebound by closure",
            "from pkg.mod import f\n"
            "def test_case():\n"
            "    calls = []\n"
            "    def cb():\n"
            "        nonlocal calls\n"
            "        calls = [1]\n"
            "    run(cb)\n"
            "    assert calls == [1]\n",
        ),
    ]
    for label, code in cases:
        rules = _rules(code)
        assert "false_pure_assertion" not in rules, (label, _res(code))
        assert "contradictory_result_assertions" not in rules, (
            label, _res(code))


def test_callback_escaped_result_does_not_create_false_contradiction():
    code = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [1, 2]\n"
        "    run(lambda: result.append(3))\n"
        "    assert result == [1, 2, 3]\n")
    rules = _rules(code)
    assert "false_pure_assertion" not in rules, _res(code)
    assert "contradictory_result_assertions" not in rules, _res(code)


def test_unescaped_literal_list_false_assertion_still_caught():
    code = (
        "def test_case():\n"
        "    calls = []\n"
        "    assert calls == [0.1]\n")
    rules = _rules(code)
    assert "false_pure_assertion" in rules, _res(code)


def test_unrelated_list_is_not_tainted_by_other_callback_escape():
    code = (
        "def test_case():\n"
        "    calls = []\n"
        "    other = []\n"
        "    run(1, lambda x: calls.append(x))\n"
        "    assert other == [0.1]\n")
    rules = _rules(code)
    assert "false_pure_assertion" in rules, _res(code)
    messages = [item.get("message") for item in _res(code)["blocking"]
                if item.get("rule") == "false_pure_assertion"]
    assert any("other" in str(message) for message in messages), messages


def test_direct_mutation_positive_control_still_reports_mutated_assertion():
    code = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    result = f(1)\n"
        "    assert result == [1, 2]\n"
        "    result.append(9)\n"
        "    assert result == [1, 2]\n")
    assert "mutated_opaque_assertion" in _rules(code), _res(code)


def test_public_validator_accepts_callback_mutated_state_expectation():
    code = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    calls = []\n"
        "    def cb(value):\n"
        "        calls.append(value)\n"
        "    run(1, cb)\n"
        "    assert calls == [0.1]\n")
    res = pv.validate_public_tests(
        [{"name": "test_case", "code": code}],
        contract=_contract(), invariants=[], features={})
    assert not any(
        item.get("rule") in ("false_pure_assertion",
                             "contradictory_result_assertions")
        for item in res.get("blocking") or []), res


def test_unknown_if_branch_taints_called_arguments():
    code = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    calls = []\n"
        "    if unknown_flag:\n"
        "        run(calls)\n"
        "    assert calls == [0.1]\n")
    rules = _rules(code)
    assert "false_pure_assertion" not in rules, _res(code)
    assert "contradictory_result_assertions" not in rules, _res(code)
