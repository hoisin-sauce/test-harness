"""CPU tests for obligation-driven sizing, dedupe and parameterization gates."""
from __future__ import annotations

from harness.invariant.support import invariant_contract as ic
from harness.invariant.support import test_sizing as ts


def _inv(statement: str):
    return {"id": "I1", "statement": statement,
            "target": "tpkg.mod:fn", "covers": ["fn"]}


def _clause_ids(statement: str) -> list[str]:
    inv = _inv(statement)
    return [o["id"] for o in ic.statement_obligations(inv)
            if o.get("kind") == "clause"]


INV = _inv("fn(x) returns x; fn(0) returns 0")
CLAUSES = _clause_ids("fn(x) returns x; fn(0) returns 0")


def _entry(name: str, code: str, *, intent: str = "I1:clause:1",
           group: str | None = None, covers=None, kind: str = "positive"):
    out = {"name": name, "kind": kind, "code": code, "intent": intent,
           "group": group or intent, "covers": list(covers or CLAUSES)}
    return out


def test_exact_duplicates_are_removed_explicitly_and_merge_covers():
    code_a = ("def test_a():\n"
              "    # formatting/comment differences are ignored\n"
              "    assert fn(1) == 1, 'msg a'\n")
    code_b = ("def test_b():\n"
              "    assert fn(1) == 1\n")
    tests = [
        _entry("test_a", code_a, covers=[CLAUSES[0]]),
        _entry("test_b", code_b, covers=[CLAUSES[1]]),
    ]
    out = ts.check_test_sizing(tests, [INV], require_metadata=True)
    assert out["ok"] is True, out
    assert out["deduped_count"] == 1
    assert len(out["tests"]) == 1
    assert out["tests"][0]["covers"] == [CLAUSES[0], CLAUSES[1]]
    assert out["deduped"][0]["kept"] in ("test_a", "test_b")
    assert {out["deduped"][0]["kept"], out["deduped"][0]["dropped"]} == \
        {"test_a", "test_b"}


def test_one_parameterized_function_with_ten_rows_is_accepted():
    rows = ", ".join(f"({i}, {i})" for i in range(10))
    code = (
        "import pytest\n"
        f"@pytest.mark.parametrize('x,expected', [{rows}])\n"
        "def test_matrix(x, expected):\n"
        "    assert fn(x) == expected\n"
    )
    out = ts.check_test_sizing(
        [_entry("test_matrix", code)], [INV], require_metadata=True)
    assert out["ok"] is True, out
    stats = out["stats"]
    assert stats["parameterized_functions"] == 1
    assert stats["parameter_rows"] == 10
    assert stats["test_functions"] == 1


def test_ten_single_value_functions_for_same_intent_require_parameterization():
    tests = []
    for i in range(10):
        code = f"def test_case_{i}():\n    assert fn({i}) == {i}\n"
        tests.append(_entry(f"test_case_{i}", code, intent="I1:clause:1"))
    out = ts.check_test_sizing(tests, [INV], require_metadata=True)
    assert out["ok"] is True, out
    rules = [x["rule"] for x in out["warnings"]]
    assert rules.count("duplicate_test_intent") == 9
    assert "consolidate_parameterized" in rules or "duplicate_test_intent" in rules


def test_same_group_literal_variants_require_consolidation():
    tests = []
    for i in range(3):
        code = f"def test_case_{i}():\n    assert fn({i}) == {i}\n"
        tests.append(_entry(f"test_case_{i}", code, intent="",
                            group="validation"))
    out = ts.check_test_sizing(tests, [INV], require_metadata=False)
    assert out["ok"] is True, out
    assert any(x["rule"] == "consolidate_parameterized"
               for x in out["warnings"])


def test_hint_only_test_is_warning_not_required_coverage():
    inv = _inv("fn(x) must be valid; validation applies to invalid types")
    clauses = [o["id"] for o in ic.statement_obligations(inv)
               if o.get("kind") == "clause"]
    hints = [o["id"] for o in ic.statement_obligations(inv)
             if o.get("kind") == "hint"]
    assert clauses and hints
    code = "def test_x():\n    assert fn(1) == 1\n"
    entry = {"name": "test_x", "kind": "positive", "code": code,
             "intent": hints[0], "group": "hint",
             "covers": [hints[0]] + clauses}
    out = ts.check_test_sizing([entry], [inv], require_metadata=True)
    assert out["ok"] is True, out
    assert not any(x["rule"] == "hint_only_test"
                   for x in out["warnings"])  # clause also covered
    entry2 = dict(entry, covers=[hints[0]])
    out2 = ts.check_test_sizing([entry2], [inv], require_metadata=True)
    assert any(x["rule"] == "hint_only_test" for x in out2["warnings"])
    assert any(x["rule"] == "uncovered_obligation"
               for x in out2["blocking"])
    assert out2["stats"]["hint_only_tests"] == 1
    assert out2["stats"]["required_clause_count"] >= 1


def test_distinct_intents_and_many_functions_are_accepted_without_count_cap():
    tests = []
    for i in range(8):
        code = (
            "import pytest\n"
            "@pytest.mark.parametrize('x', [1, 2, 3])\n"
            f"def test_part_{i}(x):\n"
            f"    assert fn(x + {i}) == x + {i}\n"
        )
        tests.append(_entry(f"test_part_{i}", code,
                            intent=f"I1:clause:{i % len(CLAUSES) + 1}_part_{i}"))
    out = ts.check_test_sizing(tests, [INV], require_metadata=True)
    # Distinct intents are not capped by any fixed per-invariant number.
    assert out["ok"] is True, out
    assert out["stats"]["test_functions"] == 8
    assert out["stats"]["distinct_intent_count"] == 8
    assert out["stats"]["parameterized_functions"] == 8
    assert len(out["tests"]) == 8


def test_loop_and_parametrize_variable_usage_checks():
    loops_ok = (
        "def test_loop():\n"
        "    for x in (1, 2, 3):\n"
        "        assert fn(x) == x\n"
    )
    assert ts.check_test_sizing(
        [_entry("test_loop", loops_ok)], [INV],
        require_metadata=True)["ok"] is True
    loop_unused = (
        "def test_loop_bad():\n"
        "    for unused in (1, 2, 3):\n"
        "        assert fn(1) == 1\n"
    )
    res = ts.check_test_sizing(
        [_entry("test_loop_bad", loop_unused)], [INV],
        require_metadata=True)
    assert res["ok"] is False
    assert any(x["rule"] == "loop_variable_unused"
               for x in res["blocking"])
    param_unused = (
        "import pytest\n"
        "@pytest.mark.parametrize('unused', [1, 2])\n"
        "def test_param_bad(unused):\n"
        "    assert fn(1) == 1\n"
    )
    res2 = ts.check_test_sizing(
        [_entry("test_param_bad", param_unused)], [INV],
        require_metadata=True)
    assert res2["ok"] is False
    assert any(x["rule"] == "parametrize_arg_unused"
               for x in res2["blocking"])


def test_parametrize_row_label_column_may_be_unused_by_body():
    code = (
        "import pytest\n"
        "@pytest.mark.parametrize('x, label', [(1, 'one'), (2, 'two')], "
        "ids=lambda v: v if isinstance(v, str) else None)\n"
        "def test_matrix(x, label):\n"
        "    assert fn(x) == x\n"
    )
    out = ts.check_test_sizing(
        [_entry("test_matrix", code)], [INV], require_metadata=True)
    assert out["ok"] is True, out


def test_parameterized_plus_supplementary_single_test_same_intent_is_allowed():
    param_code = (
        "import pytest\n"
        "@pytest.mark.parametrize('x', [1, 2, 3])\n"
        "def test_matrix(x):\n"
        "    assert fn(x) == x\n"
    )
    single_code = (
        "def test_extra():\n"
        "    assert fn(0) == 0\n"
        "    assert len([0]) == 1\n"
    )
    out = ts.check_test_sizing(
        [_entry("test_matrix", param_code, intent="I1:clause:1"),
         _entry("test_extra", single_code, intent="I1:clause:1")],
        [INV], require_metadata=True)
    assert out["ok"] is True, out
    assert any(x["rule"] == "repeated_intent_group"
               for x in out["warnings"])


def test_malformed_parametrize_row_shapes_are_blocking():
    bad_rows = (
        "import pytest\n"
        "@pytest.mark.parametrize('a, b', [(1, 2), (3, 4, 5)])\n"
        "def test_bad(a, b):\n"
        "    assert fn(a + b) == a + b\n"
    )
    res = ts.check_test_sizing(
        [_entry("test_bad", bad_rows)], [INV], require_metadata=True)
    assert any(x["rule"] == "parametrize_row_shape"
               and "row 2" in x["message"] for x in res["blocking"])
    bad_dict = (
        "import pytest\n"
        "@pytest.mark.parametrize('a, b', [({'a': 1, 'b': 2, 'c': 3, 'd': 4})])\n"
        "def test_bad(a, b):\n"
        "    assert fn(a) == 1\n"
    )
    res2 = ts.check_test_sizing(
        [_entry("test_bad", bad_dict)], [INV], require_metadata=True)
    assert any(x["rule"] == "parametrize_row_shape" for x in res2["blocking"])
    good_pytest_param = (
        "import pytest\n"
        "@pytest.mark.parametrize('a, b', [pytest.param(1, 2, id='x'), (3, 4)])\n"
        "def test_good(a, b):\n"
        "    assert fn(a + b) == a + b\n"
    )
    ok = ts.check_test_sizing(
        [_entry("test_good", good_pytest_param)], [INV], require_metadata=True)
    assert ok["ok"] is True, ok


def test_auxiliary_unused_parametrization_column_is_warning_not_block():
    code = (
        "import pytest\n"
        "@pytest.mark.parametrize('bad, row_id', [(1, 'one'), (2, 'two')])\n"
        "def test_matrix(bad, row_id):\n"
        "    assert fn(bad) == bad\n"
    )
    out = ts.check_test_sizing(
        [_entry("test_matrix", code)], [INV], require_metadata=True)
    assert out["ok"] is True, out
    assert any(x["rule"] == "parametrize_auxiliary_unused"
               for x in out["warnings"])


def test_obligation_metadata_and_coverage_checks():
    code = "def test_x():\n    assert fn(1) == 1\n"
    missing = ts.check_test_structure(
        [{"name": "test_x", "kind": "positive", "code": code}],
        [INV], require_metadata=True)
    assert missing["ok"] is False
    rules = [x["rule"] for x in missing["blocking"]]
    assert "missing_test_metadata" in rules
    unknown = ts.check_test_sizing(
        [_entry("test_x", code, intent="I1:clause:1",
                covers=["I1:clause:1", "I1:bogus"])],
        [INV], require_metadata=True)
    assert any(x["rule"] == "unknown_obligation"
               for x in unknown["blocking"])
    uncovered = ts.check_test_sizing(
        [_entry("test_x", code, intent="I1:clause:1",
                covers=[CLAUSES[0]])],
        [INV], require_metadata=True)
    assert any(x["rule"] == "uncovered_obligation"
               for x in uncovered["blocking"])
