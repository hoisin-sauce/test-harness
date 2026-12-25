"""CPU-only tests for tools/invariant_repair_v2.py.

Run: python -m pytest tools/test_invariant_repair_v2.py -q
"""
from __future__ import annotations

import invariant_repair_v2 as rv

MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "inv"}]
TESTS = [{"name": "test_a"}, {"name": "test_b"}, {"name": "test_c"}]


def test_failing_tests_pairs_names_with_tails():
    chk = {"ok": [True, False, False], "tails": ["", "boom-b", "boom-c"]}
    out = rv.failing_tests(chk, TESTS)
    assert [f["name"] for f in out] == ["test_b", "test_c"]
    assert out[0]["tail"] == "boom-b"


def test_failing_tests_caps_the_list():
    chk = {"ok": [False] * 6, "tails": ["t"] * 6}
    tests = [{"name": f"test_{i}"} for i in range(6)]
    assert len(rv.failing_tests(chk, tests)) == rv.MAX_FAILURES


def test_repair_messages_multi_lists_every_failure():
    failures = [{"name": "test_b", "tail": "assert 1 == 2"},
                {"name": "test_c", "tail": "NameError: x"}]
    msgs = rv.repair_messages_multi(MSGS, '{"tests": []}', failures)
    assert len(msgs) == len(MSGS) + 2
    content = msgs[-1]["content"]
    assert "test_b" in content and "assert 1 == 2" in content
    assert "test_c" in content and "NameError: x" in content
    assert "pass independently" in content
