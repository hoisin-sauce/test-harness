"""Synthetic CPU tests for standalone invariant quality metrics/scorecard."""
from __future__ import annotations

import copy
import json

from harness.invariant.support import mutant_outcomes as mo
from harness.invariant.support import quality_metrics as qm
from harness.invariant.support import quality_scorecard as qs


def _mutant(*runs: tuple[str, dict], **extra) -> dict:
    record = {
        "description": "synthetic mutant",
        "applied": True,
        "runs": [{"test": name, "result": result} for name, result in runs],
    }
    record.update(extra)
    return record


def _assertion_run(test: str = "test_a") -> tuple[str, dict]:
    return test, {"ok": False, "rc": 1,
                  "tail": "FAILED tests/test_x.py::test_a\n"
                          "E   AssertionError: assert 1 == 2"}


def _pass_run(test: str = "test_a") -> tuple[str, dict]:
    return test, {"ok": True, "rc": 0, "tail": "1 passed"}


def _base_records() -> list[dict]:
    return [
        _mutant(("test_a", {"ok": False, "rc": 1,
                            "tail": "E   AssertionError: assert 1 == 2"}),
                _pass_run("test_b")),
        _mutant(_pass_run("test_a"),
                ("test_b", {"ok": False, "rc": 1,
                            "tail": "E   AssertionError: assert 2 == 3"})),
        _mutant(("test_a", {"ok": False, "rc": 1,
                            "tail": "E   AssertionError: assert 3 == 4"}),
                ("test_b", {"ok": False, "rc": 1,
                            "tail": "E   AssertionError: assert 4 == 5"})),
    ]


def _base_tests() -> list[dict]:
    return [
        {"name": "test_a", "baseline_ok": True, "guards": [], "flaky": False},
        {"name": "test_b", "baseline_ok": True, "guards": [], "flaky": False},
    ]


def _base_coverage() -> dict:
    return {
        "ratio": 0.8,
        "target_reached": True,
        "targets": ["pkg_a/mod.py", "pkg_b/mod.py"],
        "body_ratio": 0.7,
        "branch_ratio": 0.6,
        "files": {
            "pkg_a/mod.py": {"covered": 8, "executable": 10, "ratio": 0.8,
                             "body_ratio": 0.7, "branch_ratio": 0.6},
            "pkg_b/mod.py": {"covered": 6, "executable": 8, "ratio": 0.7,
                             "body_ratio": 0.6, "branch_ratio": 0.5},
        },
    }


def _base_public_validation() -> dict:
    return {
        "ok": True,
        "blocking": [],
        "warnings": [],
        "case_coverage": {
            "ok": True,
            "coverage": {"total": 3, "satisfied": 3, "missing": 0},
            "obligations": [{"id": "o1"}, {"id": "o2"}, {"id": "o3"}],
        },
        "exercised_coverage": {
            "ok": True,
            "stats": {
                "enabled": True, "tests": 2, "exports": 2,
                "exports_exercised": 2, "exports_missing": 0,
                "clauses": 2, "clauses_exercised": 2, "clauses_missing": 0,
                "raises_clauses": 1, "raises_exercised": 1,
                "unlinked_calls": 0, "unresolved_calls": 0,
            },
        },
        "negative_isolation": {
            "stats": {
                "domains": 2, "domains_with_observations": 2,
                "authoritative_predicates": 2, "advisory_predicates": 0,
                "observations": 6, "positive_observations": 2,
                "negative_observations": 4, "concrete_negatives": 3,
                "unresolved_negatives": 0, "isolated_predicates": 2,
                "masked_predicates": 0, "missing_predicates": 0,
                "subsumed_predicates": 0,
            },
        },
        "partition_coverage": {
            "stats": {"disabled": False, "obligations": 2,
                      "satisfied": 2, "missing": 0,
                      "blocking": 0, "warnings": 0},
        },
        "assertion_quality": {
            "stats": {
                "tests": 2, "assertions": 10, "relational": 5,
                "literal_expected": 2, "literal_with_formula": 0,
                "exception_checks": 2, "weak": 1,
            },
            "typing": {"test_functions": 2,
                       "fully_annotated_test_functions": 1},
        },
        "test_quality": {"blocking": [], "warnings": []},
    }


def _base_audit() -> dict:
    return {
        "semantic_enabled": True,
        "semantic_called": True,
        "semantic_parse_ok": True,
        "semantic_unverified_tests": [],
        "semantic_trace_contradictions": 0,
        "semantic_contradiction_details": [],
        "revision_unverified_findings": [],
        "semantic_pass_errors": [],
        "semantic_unmatched_reports": [],
    }


def _base_q3_metrics() -> dict:
    return {
        "source_mutation": {
            "measured": True, "score": 0.8, "classes_total": 3,
            "classes_killed": 2,
        },
        "order_isolation": {"measured": True, "ok": True},
        "property_metamorphic": {
            "measured": True, "property_tests": 2,
            "metamorphic_relations": 1,
        },
        "refactor_stability": {"measured": True, "ok": True, "failures": 0},
        "combined_suite_pass": True,
    }


def _base_scorecard(**overrides) -> dict:
    kwargs = {
        "execution": {
            "mutation_score": 1.0,
            "baseline_ok": True,
            "mutations": _base_records(),
            "tests": _base_tests(),
        },
        "coverage": _base_coverage(),
        "tests": _base_tests(),
        "public_validation": _base_public_validation(),
        "audit_meta": _base_audit(),
        "metrics": _base_q3_metrics(),
    }
    kwargs.update(overrides)
    return qs.compute_quality_scorecard(**kwargs)


def test_classify_mutant_run_distinguishes_all_outcomes():
    assert mo.classify_mutant_run(
        {"ok": True, "rc": 0, "tail": "1 passed"}) == "pass"
    assert mo.classify_mutant_run(
        {"ok": False, "rc": 1,
         "tail": "E   AssertionError: assert 1 == 2"}) == "assertion_fail"
    assert mo.classify_mutant_run(
        {"ok": False, "rc": 1,
         "tail": "Traceback (most recent call last):\n"
                 "TypeError: bad operand"}) == "behavioral_error"
    assert mo.classify_mutant_run(
        {"ok": False, "rc": None, "tail": "timeout after 30s"}) == "timeout"
    assert mo.classify_mutant_run(
        {"ok": False, "rc": 2,
         "tail": "Traceback...\nModuleNotFoundError: No module named 'x'"}) \
        == "import_error"
    assert mo.classify_mutant_run(
        {"ok": False, "rc": 2,
         "tail": "ERROR collecting tests/test_x.py\n"
                 "Interrupted: 1 error during collection"}) \
        == "collection_error"
    assert mo.classify_mutant_run(
        {"ok": False, "rc": None,
         "tail": "error: [Errno 28] No space left on device"}) == "infra_error"


def test_timeout_and_infra_are_not_valid_or_caught_in_clean_score():
    records = [
        _mutant(("test_a", {"ok": False, "rc": None,
                            "tail": "timeout after 45s"})),
        _mutant(("test_a", {"ok": False, "rc": None,
                            "tail": "error: worker crashed"})),
        _mutant(("test_a", {"ok": False, "rc": 1,
                            "tail": "E   AssertionError: assert 1 == 2"})),
        _mutant(("test_a", {"ok": False, "rc": 1,
                            "tail": "ValueError: bad value"})),
        _mutant(_pass_run("test_a")),
    ]
    summary = mo.mutation_outcome_summary(records)
    assert summary["outcome_counts"]["timeout"] == 1
    assert summary["outcome_counts"]["infra_error"] == 1
    assert summary["outcome_counts"]["assertion_fail"] == 1
    assert summary["outcome_counts"]["behavioral_error"] == 1
    assert summary["outcome_counts"]["pass"] == 1
    # Legacy semantics: timeout/infra were old "fail" catches, no valid mutant
    # inflation was excluded.  Legacy score stays exactly the old formula.
    assert summary["valid"] == 5
    assert summary["caught"] == 4
    assert summary["mutation_score"] == 0.8
    assert summary["mutation_score_legacy"] == 0.8
    # Clean semantics exclude timeout/infra from valid AND caught sets.
    assert summary["valid_clean"] == 3
    assert summary["caught_clean"] == 2
    assert summary["survivors_clean"] == 1
    assert summary["mutation_score_clean"] == 0.667
    assert mo.clean_mutation_score(records) == 0.667
    assert mo.clean_mutation_score(summary) == 0.667
    assert summary["outcomes_rich"] is True
    assert summary["measured"] is True
    # Assertion/behavioral failures remain clean valid catches.
    assert summary["valid_clean"] >= summary["caught_clean"]
    assert summary["assertion_fail_count"] == 1
    assert summary["behavioral_error_count"] == 1


def test_import_and_collection_errors_are_not_clean_valid_or_caught():
    records = [
        _mutant(("test_a", {"ok": False, "rc": 2,
                            "tail": "ModuleNotFoundError: No module named 'x'"})),
        _mutant(("test_a", {"ok": False, "rc": 2,
                            "tail": "ERROR collecting tests/test_x.py\n"
                                    "Interrupted: 1 error during collection"})),
    ]
    summary = mo.mutation_outcome_summary(records)
    assert summary["import_error_count"] == 1
    assert summary["collection_error_count"] == 1
    assert summary["valid_clean"] == 0
    assert summary["caught_clean"] == 0
    assert summary["mutation_score_clean"] is None
    assert mo.clean_mutation_score(records) is None
    assert summary["measured"] is True


def test_legacy_only_runs_keep_legacy_score_but_are_not_rich_measured():
    records = [
        {"applied": True, "valid": True, "caught": True,
         "runs": [{"test": "test_a", "result": "fail"}]},
        {"applied": True, "valid": True, "caught": False,
         "runs": [{"test": "test_a", "result": "pass"}]},
    ]
    summary = mo.mutation_outcome_summary(records)
    assert summary["mutation_score"] == 0.5
    assert summary["mutation_score_clean"] == 0.5
    assert summary["outcomes_rich"] is False
    assert summary["measured"] is False


def test_kill_matrix_monolith_vs_diverse_multi_test_killers():
    monolith_records = [
        _mutant(_assertion_run("test_a"), _pass_run("test_b")),
        _mutant(_assertion_run("test_a"), _pass_run("test_b")),
        _mutant(_assertion_run("test_a"), _pass_run("test_b")),
    ]
    mono = qm.mutation_kill_matrix(monolith_records, _base_tests())
    assert mono["mutations_attempted"] == 3
    assert mono["mutations_applied"] == 3
    assert mono["mutations_valid"] == 3
    assert mono["valid_mutant_ratio"] == 1.0
    assert mono["survivors"] == 0
    assert mono["kill_count_by_test"] == {"test_a": 3}
    assert mono["unique_killers"] == 1
    assert mono["max_kills_by_single_test"] == 3
    assert mono["distinct_kill_vectors"] == 1
    assert mono["single_test_kills_all"] is True
    assert mono["behavioral_test_ratio"] == 0.5

    diverse = qm.mutation_kill_matrix(_base_records(), _base_tests())
    assert diverse["kill_count_by_test"] == {"test_a": 2, "test_b": 2}
    assert diverse["unique_killers"] == 2
    assert diverse["max_kills_by_single_test"] == 2
    assert diverse["distinct_kill_vectors"] == 3
    assert diverse["single_test_kills_all"] is False
    assert diverse["behavioral_test_ratio"] == 1.0


def test_kill_matrix_excludes_timeout_infra_from_valid_and_kills():
    records = [
        _mutant(("test_a", {"ok": False, "rc": None,
                            "tail": "timeout after 10s"})),
        _mutant(("test_a", {"ok": False, "rc": None,
                            "tail": "error: environment error"})),
        _mutant(_assertion_run("test_a")),
    ]
    matrix = qm.mutation_kill_matrix(records, _base_tests())
    assert matrix["mutations_attempted"] == 3
    assert matrix["mutations_valid"] == 1
    assert matrix["valid_mutant_ratio"] == 0.333
    assert matrix["kill_count_by_test"] == {"test_a": 1}
    assert matrix["unique_killers"] == 1


def test_executed_assertion_vacuity_metrics_are_conservative():
    weak_tests = [{
        "name": "test_weak_only",
        "code": ("def test_weak_only():\n"
                 "    assert True\n"
                 "    assert 1 == 1\n"),
        "executed_lines": [1, 2, 3],
    }]
    weak = qm.executed_assertion_metrics(weak_tests)
    assert weak["available"] is True
    assert weak["measured"] is True
    assert weak["assertions_static"] == 2
    assert weak["assertions_executed"] == 2
    assert weak["vacuous_assertions_executed"] == 2
    assert weak["vacuous_assertion_ratio"] == 1.0
    assert weak["weak_assertion_ratio_static"] == 0.5
    assert weak["tests_without_executed_assertions"] == 0

    strong_tests = [{
        "name": "test_strong",
        "code": ("def test_strong():\n"
                 "    got = 2 + 2\n"
                 "    assert got == 4\n"
                 "    assert got > 0\n"),
        "executed_lines": [1, 2, 3, 4],
    }]
    strong = qm.executed_assertion_metrics(strong_tests)
    assert strong["assertions_executed"] == 2
    assert strong["vacuous_assertions_executed"] == 0
    assert strong["vacuous_assertion_ratio"] == 0.0

    unmeasured_entries = [{
        "name": entry["name"], "code": entry["code"],
    } for entry in weak_tests]
    unmeasured = qm.executed_assertion_metrics(unmeasured_entries, None)
    assert unmeasured["available"] is True
    assert unmeasured["measured"] is False
    assert unmeasured["assertions_executed"] is None
    assert unmeasured["vacuous_assertion_ratio"] is None


def test_public_validation_quality_static_profiles_and_zero_obligations():
    quality = qm.public_validation_quality(_base_public_validation())
    assert quality["measured"] is True
    assert quality["case_coverage"]["total"] == 3
    assert quality["case_coverage"]["satisfied"] == 3
    assert quality["case_coverage"]["missing"] == 0
    assert quality["case_coverage"]["measured"] is True
    assert quality["exercised_coverage"]["measured"] is True
    assert quality["exercised_coverage"]["export_ratio"] == 1.0
    assert quality["exercised_coverage"]["clause_ratio"] == 1.0
    assert quality["negative_profile"]["measured"] is True
    assert quality["negative_profile"]["has_negative"] is True
    assert quality["negative_profile"]["missing_predicates"] == 0
    assert quality["partition_profile"]["measured"] is True
    assert quality["partition_profile"]["ratio"] == 1.0
    assert quality["assertion_profile"]["measured"] is True
    assert quality["assertion_profile"]["weak_assertion_ratio"] == 0.1
    assert quality["obligations"]["total"] == 5
    assert quality["obligations"]["satisfied"] == 5
    assert quality["obligations"]["measured"] is True
    assert quality["weak_assertion_ratio"] == 0.1
    assert quality["relational_assertion_ratio"] == 0.5

    zero = qm.public_validation_quality({
        "ok": True,
        "case_coverage": {
            "ok": True,
            "coverage": {"total": 0, "satisfied": 0, "missing": 0},
            "obligations": [],
        },
        "partition_coverage": {
            "stats": {"disabled": True, "obligations": 0,
                      "satisfied": 0, "missing": 0},
        },
        "assertion_quality": {"stats": {"tests": 0, "assertions": 0}},
    })
    assert zero["case_coverage"]["total"] == 0
    assert zero["case_coverage"]["measured"] is False
    assert zero["case_coverage"]["ratio"] is None
    assert zero["partition_profile"]["measured"] is False
    assert zero["obligations"]["total"] == 0
    assert zero["obligations"]["measured"] is False
    assert zero["obligations"]["ratio"] is None
    assert zero["assertion_profile"]["measured"] is False
    assert zero["measured"] is False

    missing = qm.public_validation_quality(None)
    assert missing["available"] is False
    assert missing["measured"] is False


def test_coverage_adapter_preserves_traditional_and_reports_partial_targets():
    summary = qm.coverage_quality_summary({
        "ratio": 0.75,
        "target_reached": True,
        "targets": ["pkg_a/mod.py", "pkg_b/mod.py", "pkg_c/mod.py"],
        "files": {
            "pkg_a/mod.py": {
                "covered": 8, "executable": 10, "ratio": 0.8,
                "body_ratio": 0.7, "branch_ratio": 0.6,
            },
            "pkg_b/mod.py": {
                "covered": 4, "executable": 8, "ratio": 0.5,
                "body_ratio": 0.5, "branch_ratio": 0.25,
            },
        },
    })
    assert summary["traditional_ratio"] == 0.75
    assert summary["ratio"] == 0.75
    assert summary["target_reached"] is True
    assert summary["traditional"]["ratio"] == 0.75
    assert summary["traditional"]["target_reached"] is True
    assert summary["body_measured"] is True
    assert summary["body_ratio"] == 0.6
    assert summary["branch_measured"] is True
    assert summary["branch_ratio"] == 0.425
    assert summary["targets_total"] == 3
    assert summary["targets_covered"] == 2
    assert summary["targets_missing"] == 1
    assert summary["missing_targets"] == ["pkg_c/mod.py"]
    assert summary["partial_targets"] is True
    assert summary["all_targets_covered"] is False

    direct = qm.coverage_quality_summary({
        "ratio": 0.3,
        "target_reached": True,
        "body_ratio": 0.4,
        "branch_ratio": 0.2,
    })
    assert direct["traditional_ratio"] == 0.3
    assert direct["body_ratio"] == 0.4
    assert direct["branch_ratio"] == 0.2
    assert direct["partial_targets"] is False


def test_per_invariant_attribution_uses_metadata_names_and_kill_matrix():
    invariants = [{"id": "I1"}, {"id": "I2"}]
    tests = [
        {"name": "test_i1_alpha", "baseline_ok": True},
        {"name": "test_beta", "baseline_ok": True,
         "metadata": {"invariant": "I2"}},
        {"name": "test_orphan", "baseline_ok": True},
    ]
    mutations = [
        _mutant(_assertion_run("test_i1_alpha"), _pass_run("test_beta")),
        _mutant(_assertion_run("test_i1_alpha"), _pass_run("test_beta")),
        _mutant(_pass_run("test_i1_alpha"), _assertion_run("test_beta")),
    ]
    result = qm.per_invariant_attribution(
        tests, invariants=invariants, mutations=mutations)
    assert result["measured"] is True
    assert result["invariants_with_tests"] == 2
    assert result["invariants_with_kills"] == 2
    i1 = result["invariants"]["I1"]
    assert i1["tests"] == ["test_i1_alpha"]
    assert i1["sources"] == ["name"]
    assert i1["kill_count"] == 2
    assert i1["unique_killers"] == 1
    i2 = result["invariants"]["I2"]
    assert i2["tests"] == ["test_beta"]
    assert i2["sources"] == ["metadata"]
    assert i2["kill_count"] == 1
    assert result["unattributed_tests"] == ["test_orphan"]

    from_matrix = qm.per_invariant_attribution(
        tests, invariants=invariants,
        kill_matrix={"test_i1_alpha": ["m1", "m2"], "test_beta": ["m3"]})
    assert from_matrix["invariants"]["I1"]["kill_count"] == 2
    assert from_matrix["invariants"]["I1"]["mutants_killed"] == ["m1", "m2"]
    assert from_matrix["invariants"]["I2"]["kill_count"] == 1


def test_audit_quality_summary_clean_and_unmeasured():
    clean = qm.audit_quality_summary(_base_audit())
    assert clean["measured"] is True
    assert clean["clean"] is True
    assert clean["contradiction_count"] == 0
    assert clean["unverified_count"] == 0

    dirty = qm.audit_quality_summary({
        **_base_audit(),
        "semantic_unverified_tests": ["test_a"],
        "semantic_trace_contradictions": 1,
        "revision_unverified_findings": [{"test": "test_b"}],
    })
    assert dirty["measured"] is True
    assert dirty["clean"] is False

    missing = qm.audit_quality_summary(None)
    assert missing["available"] is False
    assert missing["measured"] is False
    assert missing["clean"] is None


def test_scorecard_q0_legacy_report_unchanged_and_additive_schema():
    report = {
        "execution": {
            "ok": False,
            "verdict": "weak",
            "mutation_score": 0.5,
            "valid_mutants": 2,
            "caught_mutants": 1,
            "baseline_ok": True,
            "mutations": [
                {"applied": True, "valid": True, "caught": True,
                 "runs": [{"test": "test_a", "result": "fail"}]},
                {"applied": True, "valid": True, "caught": False,
                 "runs": [{"test": "test_a", "result": "pass"}]},
            ],
        },
        "pass": False,
        "strict_pass": False,
    }
    snapshot = copy.deepcopy(report)
    result = qs.compute_quality_scorecard(report=report)
    assert report == snapshot
    assert set(result) == {
        "schema_version", "tier", "metrics", "gates", "reasons", "config"}
    assert result["schema_version"] == qs.SCHEMA_VERSION
    assert result["tier"] == "Q0"
    assert result["metrics"]["legacy"]["mutation_score"] == 0.5
    assert result["metrics"]["legacy"]["pass"] is False
    assert result["metrics"]["legacy"]["strict_pass"] is False
    assert result["metrics"]["schema_version"] == qs.SCHEMA_VERSION
    assert result["config"]["schema_version"] == qs.SCHEMA_VERSION
    assert any("q1_clean_outcomes" in reason
               for reason in result["reasons"])
    assert any("q1_body_coverage" in reason for reason in result["reasons"])
    for name, gate in result["gates"].items():
        assert gate["name"] == name
        assert gate["status"] in (
            "pass", "fail", "unmeasured", "not_applicable")
    json.dumps(result, sort_keys=True)


def test_scorecard_tier_monotonicity_and_fail_reasons():
    full = _base_scorecard()
    assert full["tier"] == "Q3", full["reasons"]
    assert full["reasons"] == []
    assert full["gates"]["q1_baseline_ok"]["status"] == "pass"
    assert full["gates"]["q1_clean_outcomes"]["status"] == "pass"
    assert full["gates"]["q2_unique_killers_diversity"]["status"] == "pass"
    assert full["gates"]["q3_semantic_audit"]["status"] == "pass"

    no_q3 = _base_scorecard(audit_meta=None,
                            metrics={"source_mutation": {
                                "measured": True, "score": 0.8,
                                "classes_total": 3, "classes_killed": 2},
                                "order_isolation": {"measured": True,
                                                    "ok": True},
                                "combined_suite_pass": True})
    assert no_q3["tier"] == "Q2"
    assert any("q3_property_metamorphic" in reason
               for reason in no_q3["reasons"])
    assert any("q3_semantic_audit" in reason
               for reason in no_q3["reasons"])

    low_branch = _base_scorecard(
        coverage={**_base_coverage(), "branch_ratio": 0.1},
        audit_meta=None,
        metrics={"source_mutation": {
            "measured": True, "score": 0.8,
            "classes_total": 3, "classes_killed": 2}})
    assert low_branch["tier"] == "Q1"
    assert any("q2_branch_coverage" in reason
               for reason in low_branch["reasons"])

    weak_pv = _base_public_validation()
    weak_pv["assertion_quality"] = {
        "stats": {"tests": 2, "assertions": 10, "relational": 0,
                  "weak": 10, "literal_expected": 0,
                  "literal_with_formula": 0, "exception_checks": 0}}
    weak_only = _base_scorecard(
        public_validation=weak_pv, audit_meta=None,
        metrics={"source_mutation": {
            "measured": True, "score": 0.8,
            "classes_total": 3, "classes_killed": 2}})
    assert weak_only["tier"] == "Q0"
    assert any("q1_weak_vacuous_assertions" in reason
               for reason in weak_only["reasons"])

    records_with_timeout = copy.deepcopy(_base_records())
    records_with_timeout[0]["runs"].append({
        "test": "test_a",
        "result": {"ok": False, "rc": None, "tail": "timeout after 5s"},
    })
    timed = _base_scorecard(execution={
        "mutation_score": 1.0,
        "baseline_ok": True,
        "mutations": records_with_timeout,
        "tests": _base_tests(),
    })
    assert timed["tier"] == "Q0"
    assert any("q1_clean_outcomes" in reason
               and "timeout_count" in reason for reason in timed["reasons"])

    monolith_records = [
        _mutant(_assertion_run("test_a"), _pass_run("test_b")),
        _mutant(_assertion_run("test_a"), _pass_run("test_b")),
        _mutant(_assertion_run("test_a"), _pass_run("test_b")),
    ]
    monolith = _base_scorecard(execution={
        "mutation_score": 1.0,
        "baseline_ok": True,
        "mutations": monolith_records,
        "tests": _base_tests(),
    })
    assert monolith["tier"] == "Q1"
    assert any("q2_unique_killers_diversity" in reason
               for reason in monolith["reasons"])


def test_scorecard_unmeasured_not_applicable_and_unmet_gates_explicit():
    no_coverage = _base_scorecard(coverage=None)
    assert no_coverage["gates"]["q1_body_coverage"]["status"] == "unmeasured"
    assert no_coverage["tier"] == "Q0"
    assert any("q1_body_coverage unmeasured" in reason
               for reason in no_coverage["reasons"])
    assert no_coverage["gates"]["q1_combined_suite_pass"]["status"] == "pass"

    no_combined = _base_scorecard(metrics={
        k: v for k, v in _base_q3_metrics().items()
        if k != "combined_suite_pass"
    })
    assert no_combined["gates"]["q1_combined_suite_pass"]["status"] == \
        "not_applicable"
    assert no_combined["tier"] == "Q3"

    pv_zero = _base_public_validation()
    pv_zero["case_coverage"] = {
        "ok": True,
        "coverage": {"total": 0, "satisfied": 0, "missing": 0},
        "obligations": [],
    }
    pv_zero["partition_coverage"] = {
        "stats": {"disabled": True, "obligations": 0, "satisfied": 0,
                  "missing": 0},
    }
    zero_obligations = _base_scorecard(public_validation=pv_zero)
    assert zero_obligations["metrics"]["public_validation"][
        "obligations"]["measured"] is False
    assert zero_obligations["gates"]["q2_obligations"]["status"] == \
        "not_applicable"
    assert zero_obligations["gates"]["q2_partition"]["status"] == \
        "not_applicable"
    assert zero_obligations["tier"] == "Q3"

    no_source = _base_scorecard(metrics={
        k: v for k, v in _base_q3_metrics().items()
        if k != "source_mutation"
    })
    assert no_source["gates"]["q2_source_mutation_classes"]["status"] == \
        "unmeasured"
    assert no_source["tier"] == "Q1"
    assert any("q2_source_mutation_classes" in reason
               for reason in no_source["reasons"])

    strict = _base_scorecard(
        execution={
            "mutation_score": 1.0,
            "baseline_ok": True,
            "mutations": [
                _base_records()[0],
                _base_records()[1],
                _mutant(_pass_run("test_a"), _pass_run("test_b")),
            ],
            "tests": _base_tests(),
        },
        config={"q2": {"min_clean_mutation_score": 0.5,
                       "require_clean_strict": True}})
    assert strict["tier"] == "Q1"
    assert strict["config"]["q2"]["require_clean_strict"] is True
    assert qs.DEFAULT_THRESHOLDS["q2"]["require_clean_strict"] is False
    assert any("strict" in reason for reason in strict["reasons"])
