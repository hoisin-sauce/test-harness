"""Neutral synthetic CPU tests for assertion-site audit coverage/confidence."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.design import audit_coverage as ac  # noqa: E402
from harness.design import audit_speedups as sp  # noqa: E402

PLAIN_SPEC = ["f computes an output for each input."]
PLAIN_CONTRACT = {
    "exports": [{
        "module": "pkg.ops", "symbol": "f", "signature": "f(x)",
        "behavior": ["f returns a transformed output"],
    }],
}
PLAIN_INVARIANTS = [{
    "id": "I1", "statement": "f computes an output", "target": "pkg.ops:f",
}]


def test_site_inventory_covers_assert_raises_and_helper_assertions():
    tests = [{
        "name": "test_mix",
        "kind": "positive",
        "code": (
            "import pytest\n"
            "from pkg.ops import parse\n"
            "def _check(value):\n"
            "    assert value >= 0\n"
            "def test_mix(helper=None):\n"
            "    assert parse(1) == 1\n"
            "    with pytest.raises(ValueError):\n"
            "        parse(-1)\n"
            "    _check(2)\n"
            "    if helper is not None:\n"
            "        helper.assertEqual(1, 1)\n"
        ),
    }]
    inventory = ac.build_site_inventory(tests)
    assert inventory["parse_ok"] is True
    assert inventory["expected"] == 4
    sites = inventory["tests"]["test_mix"]
    assert {site["kind"] for site in sites} == {
        "assert", "raises", "helper_assert"}
    assert all(site["site_id"] for site in sites)
    assert len({site["site_id"] for site in sites}) == len(sites)
    assert any(site["kind"] == "assert" and site["line"] == 6
               and site["expression"] == "parse(1) == 1" for site in sites)
    assert any(site["kind"] == "raises" and site["line"] == 7
               and "pytest.raises(ValueError)" in site["expression"]
               for site in sites)
    assert any(site["kind"] == "helper_assert" and site["line"] == 4
               and site["expression"] == "value >= 0" for site in sites)
    assert any(site["kind"] == "helper_assert" and site["line"] == 11
               and "assertEqual(1, 1)" in site["expression"]
               for site in sites)
    assert inventory == ac.build_site_inventory(tests)
    assert inventory["legacy_counts"]["test_mix"] == 3
    assert inventory["legacy_counts"]["test_mix"] == \
        sp.assertion_inventory(tests)["test_mix"]
    assert ac.legacy_assertion_inventory(tests) == \
        sp.assertion_inventory(tests)
    assert set(inventory["sites_by_id"]) == {
        site["site_id"] for site in sites}


def test_duplicate_and_over_reported_assertions_cannot_satisfy_gaps():
    tests = [
        {
            "name": "test_a",
            "code": ("def test_a():\n"
                     "    assert f(1) == 2\n"
                     "    assert f(2) == 3\n"),
        },
        {
            "name": "test_b",
            "code": "def test_b():\n    assert f(3) == 4\n",
        },
    ]
    reports = {
        "test_a": [
            "f(1) == 2",
            "assert f(1) == 2",
            "f(1) == 2",
        ],
        "test_b": ["f(1) == 2", "f(2) == 3"],
    }
    summary = ac.evaluate_audit_coverage(tests, reports)
    assert summary["assertions_expected"] == 3
    assert summary["assertions_checked"] == 1
    assert summary["unverified_tests"] == ["test_a", "test_b"]
    assert summary["audit_status"] == "inconclusive"
    reasons = {(row["test"], row["reason"])
               for row in summary["unmatched_reports"]}
    assert ("test_a", "duplicate_report") in reasons
    assert ("test_b", "no_matching_site") in reasons
    assert all(row["reason"] != "duplicate_report"
               for row in summary["unmatched_reports"]
               if row["test"] == "test_b")

    duplicate_sites = [{
        "name": "test_dup",
        "code": ("def test_dup():\n"
                 "    assert f(1) == 2\n"
                 "    assert f(1) == 2\n"),
    }]
    dup_summary = ac.evaluate_audit_coverage(
        duplicate_sites, {"test_dup": ["f(1) == 2"]})
    assert dup_summary["assertions_expected"] == 2
    assert dup_summary["assertions_checked"] == 1
    assert dup_summary["audit_status"] == "inconclusive"


def test_reconciliation_ratio_and_audit_status_states():
    tests = [{
        "name": "test_good",
        "code": (
            "import pytest\n"
            "from pkg.ops import f\n"
            "def test_good():\n"
            "    assert f(1) == 2\n"
            "    with pytest.raises(ValueError):\n"
            "        f(-1)\n"
        ),
    }]
    reports = {
        "test_good": [
            {"assertion": "assert f(1) == 2", "status": "consistent"},
            "with pytest.raises(ValueError):",
        ],
    }
    summary = ac.evaluate_audit_coverage(tests, reports)
    assert summary["assertions_expected"] == 2
    assert summary["assertions_checked"] == 2
    assert summary["assertion_coverage_ratio"] == 1.0
    assert summary["per_test_ratio"] == {"test_good": 1.0}
    assert summary["unmatched_reports"] == []
    assert summary["audit_status"] == "clean"

    assert ac.audit_status(run=False, findings=0,
                           coverage=summary) == "not_run"
    assert ac.audit_status(run=True, findings=2,
                           coverage=summary) == "findings"
    assert ac.audit_status(
        run=True, findings=[{"lens": "x"}], coverage=summary) == "findings"
    assert ac.audit_status(
        run=True, findings=0, assertion_coverage_ratio=0.5,
        threshold=0.5, parse_ok=True) == "clean"
    assert ac.audit_status(
        run=True, findings=0, assertion_coverage_ratio=0.5,
        threshold=0.8, parse_ok=True) == "inconclusive"
    assert ac.audit_status(
        run=True, findings=0, assertion_coverage_ratio=1.0,
        parse_ok=False) == "inconclusive"
    assert ac.audit_status(
        run=True, findings=0, assertion_coverage_ratio=1.0,
        unresolved_high_risk=["test_good"]) == "inconclusive"

    partial = ac.evaluate_audit_coverage(
        tests, {"test_good": ["line 5: assert f(1) == 2"]})
    assert partial["assertions_checked"] == 1
    assert partial["assertions_expected"] == 2
    assert partial["assertion_coverage_ratio"] == 0.5
    assert partial["unverified_tests"] == ["test_good"]
    assert partial["audit_status"] == "inconclusive"

    uncertain = ac.evaluate_audit_coverage(
        [{"name": "test_u",
          "code": "def test_u():\n    assert f(1) == 2\n"}],
        {"test_u": [{"assertion": "f(1) == 2",
                     "status": "uncertain"}]})
    assert uncertain["assertions_checked"] == 0
    assert uncertain["audit_status"] == "inconclusive"
    assert any(row["reason"] == "uncertain_status"
               for row in uncertain["unmatched_reports"])

    bad = ac.evaluate_audit_coverage(
        [{"name": "test_bad", "code": "def test_bad(:\n"}], {})
    assert bad["parse_ok"] is False
    assert bad["audit_status"] == "inconclusive"
    assert "test_bad" in bad["unverified_tests"]

    inventory = ac.build_site_inventory(tests)
    reconciled = ac.reconcile_semantic_reply(inventory, {
        "tests": [{
            "test": "test_good",
            "assertions": [
                {"assertion": "f(1) == 2", "status": "consistent"},
                {"assertion": "pytest.raises(ValueError)",
                 "status": "contradiction"},
            ],
        }],
    })
    assert reconciled["verified"] == 2
    assert reconciled["unverified_tests"] == []


def test_metadata_fields_expose_site_aware_audit_hooks():
    tests = [{"name": "test_x",
              "code": "def test_x():\n    assert f(1) == 2\n"}]
    summary = ac.evaluate_audit_coverage(
        tests, {"test_x": ["f(1) == 2"]})
    fields = ac.audit_metadata_fields(summary)
    assert fields["audit_assertion_status"] == "clean"
    assert fields["audit_assertion_coverage_ratio"] == 1.0
    assert fields["audit_assertion_sites_verified"] == 1
    assert fields["audit_assertion_sites_expected"] == 1
    assert fields["audit_unverified_tests"] == []
    assert fields["audit_unmatched_assertion_reports"] == []
    assert fields["audit_site_coverage"]["threshold"] == 1.0
    assert ac.audit_metadata_fields(summary)["audit_site_coverage"] == {
        "per_test_ratio": {"test_x": 1.0},
        "unverified_tests": [],
        "unresolved_high_risk": [],
        "threshold": 1.0,
        "parse_ok": True,
    }


def test_targeted_completion_selects_only_unverified_tests_once():
    tests = [
        {
            "name": "test_done",
            "code": "def test_done():\n    assert f(1) == 2\n",
        },
        {
            "name": "test_pending",
            "code": ("def test_pending():\n"
                     "    assert f(2) == 3\n"
                     "    assert f(3) == 4\n"),
        },
    ]
    summary = ac.evaluate_audit_coverage(
        tests,
        {"test_done": ["f(1) == 2"],
         "test_pending": ["f(2) == 3"]},
        high_risk=["test_done", "test_pending"])
    assert summary["unverified_tests"] == ["test_pending"]
    assert summary["unresolved_high_risk"] == ["test_pending"]
    selection = ac.select_targeted_completion_tests(
        tests, summary, high_risk=["test_done", "test_pending"])
    assert selection["allowed"] is True
    assert selection["targeted"] is True
    assert selection["selected_tests"] == ["test_pending"]
    assert [t["name"] for t in selection["selected"]] == ["test_pending"]
    assert selection["reason"] == "unverified_tests_selected"

    exhausted = ac.select_targeted_completion_tests(
        tests, summary, completion_passes_used=1)
    assert exhausted["allowed"] is False
    assert exhausted["selected_tests"] == []
    assert exhausted["reason"] == "completion_pass_limit_reached"

    clean_summary = ac.evaluate_audit_coverage(
        [tests[0]], {"test_done": ["f(1) == 2"]},
        high_risk=["test_done"])
    clean_selection = ac.select_targeted_completion_tests(
        [tests[0]], clean_summary, high_risk=["test_done"])
    assert clean_summary["unresolved_high_risk"] == []
    assert clean_selection["allowed"] is False
    assert clean_selection["selected_tests"] == []
    assert clean_selection["reason"] == "no_unverified_tests"

    legacy_cov = {
        "unverified_tests": ["test_pending"],
        "unresolved_high_risk": [],
        "tests": {
            "test_done": {"expected": 1, "verified": 1,
                          "unverified": 0, "parse_ok": True},
            "test_pending": {"expected": 2, "verified": 1,
                             "unverified": 1, "parse_ok": True},
        },
    }
    legacy_selection = ac.select_targeted_completion_tests(
        tests, legacy_cov)
    assert legacy_selection["selected_tests"] == ["test_pending"]

    plan = ac.plan_targeted_completion_pass(tests, summary)
    assert plan["needed"] is True
    assert plan["below_gate"] is True
    assert plan["selected_tests"] == ["test_pending"]
    done_plan = ac.plan_targeted_completion_pass(
        tests, summary, completion_passes_used=1)
    assert done_plan["needed"] is False
    assert done_plan["selected_tests"] == []


def test_parametrized_negative_table_signal_is_not_a_default_trigger():
    tests = [{
        "name": "test_reject_table",
        "kind": "negative",
        "code": (
            "import pytest\n"
            "from pkg.ops import f\n"
            "@pytest.mark.parametrize('value', ['', ' ', 'x-y', '12x'])\n"
            "def test_reject_table(value):\n"
            "    with pytest.raises(ValueError):\n"
            "        f(value)\n"
        ),
    }]
    analysis = sp.analyze_selective_reasons(
        PLAIN_SPEC, PLAIN_CONTRACT, PLAIN_INVARIANTS, tests, {})
    assert "parametrized_cases" in analysis["computed_reasons"]
    assert "raises_literal_matrix" in analysis["computed_reasons"]
    assert analysis["selected"] is False
    assert analysis["score"] < sp.TIERED_STRUCTURAL_THRESHOLD
    assert sp.selective_reasons(
        PLAIN_SPEC, PLAIN_CONTRACT, PLAIN_INVARIANTS, tests) == \
        analysis["reasons"]


def test_literal_loop_negative_table_triggers_generic_signal():
    tests = [{
        "name": "test_loop_rejects",
        "kind": "negative",
        "code": (
            "import pytest\n"
            "from pkg.ops import f\n"
            "def test_loop_rejects():\n"
            "    for bad in ['', ' ', '12x']:\n"
            "        with pytest.raises(ValueError):\n"
            "            f(bad)\n"
        ),
    }]
    analysis = sp.analyze_selective_reasons(
        PLAIN_SPEC, PLAIN_CONTRACT, PLAIN_INVARIANTS, tests, {})
    assert "raises_literal_matrix" in analysis["computed_reasons"]
    assert analysis["selected"] is False


def test_simple_raises_and_nonliteral_tables_do_not_over_trigger():
    simple = [{
        "name": "test_simple_raises",
        "kind": "negative",
        "code": (
            "import pytest\n"
            "from pkg.ops import f\n"
            "def test_simple_raises():\n"
            "    with pytest.raises(ValueError):\n"
            "        f(-1)\n"
        ),
    }]
    analysis = sp.analyze_selective_reasons(
        PLAIN_SPEC, PLAIN_CONTRACT, PLAIN_INVARIANTS, simple, {})
    assert "raises_literal_matrix" not in analysis["computed_reasons"]
    assert analysis["selected"] is False

    dynamic = [{
        "name": "test_dynamic_table",
        "code": (
            "import pytest\n"
            "from pkg.ops import f\n"
            "@pytest.mark.parametrize('value', [bad_a, bad_b, bad_c])\n"
            "def test_dynamic_table(value):\n"
            "    with pytest.raises(ValueError):\n"
            "        f(value)\n"
        ),
    }]
    dynamic_analysis = sp.analyze_selective_reasons(
        PLAIN_SPEC, PLAIN_CONTRACT, PLAIN_INVARIANTS, dynamic, {})
    assert "raises_literal_matrix" not in \
        dynamic_analysis["computed_reasons"]

    relational = [{
        "name": "test_relational",
        "code": (
            "import pytest\n"
            "from pkg.ops import f\n"
            "@pytest.mark.parametrize('x', [1, 2, 3])\n"
            "def test_relational(x):\n"
            "    assert f(x) > x\n"
        ),
    }]
    relational_analysis = sp.analyze_selective_reasons(
        PLAIN_SPEC, PLAIN_CONTRACT, PLAIN_INVARIANTS, relational, {})
    assert "parametrized_cases" in relational_analysis["computed_reasons"]
    assert "raises_literal_matrix" not in \
        relational_analysis["computed_reasons"]
    assert relational_analysis["selected"] is False


def test_existing_audit_speedup_contracts_preserved():
    assert sp.TIERED_STRUCTURAL_THRESHOLD == 2
    assert sp.SELECTIVE_POLICIES == ("legacy", "tiered")
    assert "literal_with_public_formula" in sp.HIGH_PRECISION_TRIGGERS
    assert "raises_literal_matrix" not in sp.STRUCTURAL_TRIGGERS

    contract = {
        "exports": [{
            "module": "pkg.ops", "symbol": "scale",
            "signature": "scale(x)", "formula": "2 * x",
        }],
    }
    spec = ["scale computes twice its input."]
    invariants = [{
        "id": "I1", "statement": "scale computes twice its input",
        "target": "pkg.ops:scale",
    }]
    tests = [{
        "name": "test_scale",
        "code": ("from pkg.ops import scale\n"
                 "def test_scale():\n"
                 "    assert scale(3) == 6\n"),
    }]
    analysis = sp.analyze_selective_reasons(
        spec, contract, invariants, tests, {})
    assert analysis["selected"] is True
    assert analysis["decision_reason"] == "high_precision_trigger"
    assert analysis["reasons"] == ["literal_with_public_formula"]

    inventory = {"test_a": 1, "test_b": 2}
    coverage_map = {
        "test_a": {"assertions": 1, "statuses": ["mystery"]},
        "test_b": {"assertions": 1, "statuses": ["consistent"]},
    }
    cov = sp.evaluate_pass_coverage(coverage_map, inventory)
    assert cov["assertion_count_gaps"] == ["test_b"]
    assert cov["status_noise_tests"] == ["test_a"]
    assert cov["unverified_tests"] == ["test_a", "test_b"]
    assert cov["assertions_checked"] == 2
    assert cov["assertions_expected"] == 3
    assert ac.evaluate_pass_coverage_compat(
        coverage_map, inventory) == cov
