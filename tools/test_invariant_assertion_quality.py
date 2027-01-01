"""CPU tests for public-only assertion quality diagnostics."""
from __future__ import annotations

from harness.invariant.support import assertion_quality as aq

CONTRACT = {
    "exports": [{
        "module": "tpkg.mod", "symbol": "fn", "kind": "function",
        "signature": "fn(x, *, scale=1)", "returns": "int",
        "parameters": {"x": "amount", "scale": "multiplier"},
        "raises": [], "behavior": ["returns x * scale"],
        "rules": {"formula": "x * scale"},
        "contract_refs": ["R1"],
    }],
}
INV = {"id": "I1", "statement": "fn is idempotent and returns a stable result"}


def test_literal_expected_with_public_formula_is_warning():
    tests = [{"name": "test_literal", "code": (
        "from tpkg.mod import fn\n\n"
        "def test_literal():\n"
        "    assert fn(3, scale=2) == 6\n")}]
    res = aq.assertion_quality_problems(tests, CONTRACT, INV)
    assert res["ok"] is True
    assert any(x["rule"] == "literal_expected_with_public_formula"
               for x in res["warnings"])
    assert res["stats"]["literal_with_formula"] == 1
    assert any(x["rule"] == "relational_assertion_missing"
               for x in res["warnings"])


def test_formula_derived_relational_assertion_is_preferred():
    tests = [{"name": "test_relation", "code": (
        "from tpkg.mod import fn\n\n"
        "def test_relation():\n"
        "    assert fn(3, scale=2) == 3 * 2\n")}]
    res = aq.assertion_quality_problems(tests, CONTRACT, INV)
    assert res["ok"] is True
    assert not any(x["rule"] == "literal_expected_with_public_formula"
                   for x in res["warnings"])
    assert not any(x["rule"] == "relational_assertion_missing"
                   for x in res["warnings"])
    assert res["stats"]["relational"] == 1
    assert res["stats"]["literal_with_formula"] == 0


def test_exception_checks_are_counted_and_non_invariant_no_relation_hint():
    tests = [{"name": "test_negative", "code": (
        "import pytest\nfrom tpkg.mod import fn\n\n"
        "def test_negative():\n"
        "    with pytest.raises(ValueError):\n"
        "        fn(True)\n")}]
    res = aq.assertion_quality_problems(
        tests, CONTRACT, {"id": "I1", "statement": "invalid input raises ValueError"})
    assert res["stats"]["exception_checks"] == 1
    assert not any(x["rule"] == "relational_assertion_missing"
                   for x in res["warnings"])
