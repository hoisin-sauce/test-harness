"""CPU tests for static test quality/contradiction checks."""
from __future__ import annotations

from harness.invariant.support import test_quality as tq


def test_detects_literal_call_contradiction_across_tests():
    tests = [
        {"name": "test_a", "code": "def test_a():\n    assert fn(1) == 2\n"},
        {"name": "test_b", "code": "def test_b():\n    assert fn(1) == 3\n"},
    ]
    res = tq.test_quality_problems(tests)
    assert res["ok"] is False
    assert any(x["rule"] == "contradictory_expected_values"
               for x in res["blocking"])


def test_method_calls_on_different_state_are_not_contradictions():
    tests = [
        {"name": "test_a", "code": (
            "def test_a():\n    w = RecentWindow(2)\n    w.push('a')\n"
            "    assert w.items() == ['a']\n")},
        {"name": "test_b", "code": (
            "def test_b():\n    w = RecentWindow(2)\n    w.push('b')\n"
            "    w.push('c')\n    assert w.items() == ['b', 'c']\n")},
    ]
    res = tq.test_quality_problems(tests)
    assert res["ok"] is True, res
    assert not any(x["rule"] == "contradictory_expected_values"
                   for x in res["blocking"])


def test_consistent_calls_and_distinct_arguments_pass():
    tests = [
        {"name": "test_a", "code": "def test_a():\n    assert fn(1) == 2\n"},
        {"name": "test_b", "code": "def test_b():\n    assert fn(2) == 4\n"},
    ]
    res = tq.test_quality_problems(tests)
    assert res["ok"] is True, res


def test_weak_assertion_evidence_is_warning_only():
    tests = [{"name": "test_weak", "code": (
        "def test_weak():\n"
        "    result = fn(1)\n"
        "    assert isinstance(result, int)\n")}]
    res = tq.test_quality_problems(tests)
    assert res["ok"] is True
    assert any(x["rule"] == "weak_assertion_evidence"
               for x in res["warnings"])
