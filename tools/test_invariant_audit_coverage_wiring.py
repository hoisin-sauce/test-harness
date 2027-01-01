"""Wiring tests for audit confidence, site coverage, and rejection metadata."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
for _p in (str(ROOT), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import invariant_tests as it  # noqa: E402
from harness.design import test_audit as ta  # noqa: E402

SPEC = ["f(x) returns twice x for integer x."]
CONTRACT = {
    "exports": [{
        "module": "pkg.ops", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "int"}, "returns": "int",
        "behavior": ["f returns twice its argument"],
    }],
    "testability": ["pure in-memory function"],
}
INVARIANTS = [{
    "id": "I1", "statement": "f(x) returns twice x",
    "contract_refs": ["f"], "target": "pkg.ops:f",
}]


@pytest.fixture(autouse=True)
def _clean_audit_env(monkeypatch):
    for name in (
            ta.ENV_FLAG, ta.GUARD_ENV_FLAG, ta.SEMANTIC_ENV_FLAG,
            ta.COMPLETENESS_ENV_FLAG, ta.SEMANTIC_PASSES_ENV,
            ta.SEMANTIC_PASS2_ENV, ta.SELECTIVE_POLICY_ENV,
            "DESIGN_HELDOUT_TEST_AUDIT_REJECTION_RETRY",
            "DESIGN_HELDOUT_TEST_AUDIT_PRECHECK_RETRY"):
        monkeypatch.delenv(name, raising=False)


def _tests():
    return [
        {"name": "test_f_one", "kind": "positive",
         "code": "def test_f_one():\n    assert f(1) == 2\n"},
        {"name": "test_f_two", "kind": "positive",
         "code": "def test_f_two():\n    assert f(2) == 4\n"},
    ]


def _semantic_reply(assertions_by_test, findings=None):
    return {
        "findings": list(findings or []),
        "tests": [
            {
                "test": name,
                "trace_steps": ["compute f(x)"],
                "assertions": assertions,
            }
            for name, assertions in assertions_by_test.items()
        ],
    }


def _assertion(text, status="consistent"):
    return {"assertion": text, "status": status, "steps": ["recompute"],
            "computed": "derived", "expected": "derived"}


def _chat(semantic_replies, audit_findings=None, patches=None,
          guard_reply=None):
    semantic_iter = iter(list(semantic_replies))
    calls = []

    def chat(messages, n_predict):
        system = messages[0]["content"]
        calls.append(system)
        if "semantic test correctness verifier" in system:
            reply = next(semantic_iter)
            if isinstance(reply, str):
                return {"content": reply, "timings": {}}
            return {"content": json.dumps(reply), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps(
                {"findings": list(audit_findings or [])}), "timings": {}}
        if "patch safety reviewer" in system:
            return {"content": json.dumps(guard_reply or {}), "timings": {}}
        return {"content": json.dumps(
            {"patches": list(patches or [])}), "timings": {}}

    return chat, calls


def _run(chat, *, semantic=True, guard=False, completeness=False):
    return ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems,
        semantic=semantic, guard=guard, completeness=completeness)


def test_below_gate_zero_findings_is_inconclusive_and_additive(monkeypatch):
    monkeypatch.setenv(ta.SEMANTIC_PASSES_ENV, "1")
    chat, _ = _chat([_semantic_reply({
        "test_f_one": [_assertion("f(1) == 2")],
    })])
    tests, meta = _run(chat)
    assert meta["findings"] == []
    assert meta["audit_parse_ok"] is True
    assert meta["audit_status"] == "inconclusive"
    assert meta["semantic_site_coverage"]["audit_status"] == "inconclusive"
    assert meta["audit_assertion_status"] == "inconclusive"
    assert meta["assertion_sites_expected"] == 2
    assert meta["assertion_sites_checked"] == 1
    assert meta["assertion_sites_ratio"] == 0.5
    assert meta["semantic_assertion_sites_expected"] == 2
    assert meta["semantic_assertion_sites_checked"] == 1
    assert meta["semantic_assertion_coverage_ratio"] == 0.5
    assert meta["audit_assertion_sites_expected"] == 2
    assert meta["audit_assertion_sites_verified"] == 1
    assert meta["unmatched_reports"] == []
    assert meta["audit_unmatched_assertion_reports"] == []
    assert meta["audit_unverified_tests"] == ["test_f_two"]
    # Legacy count keys and result schema are preserved.
    assert meta["semantic_assertions_expected"] == 2
    assert meta["semantic_assertions_checked"] == 1
    assert meta["semantic_unverified_tests"] == ["test_f_two"]
    assert meta["semantic_trace_coverage"]["test_f_one"]["assertions"] == 1
    assert meta["semantic_trace_coverage"]["test_f_one"]["passes"] == 1
    assert tests == _tests()


def test_above_gate_zero_findings_is_clean(monkeypatch):
    monkeypatch.setenv(ta.SEMANTIC_PASSES_ENV, "1")
    chat, _ = _chat([_semantic_reply({
        "test_f_one": [_assertion("f(1) == 2")],
        "test_f_two": [_assertion("f(2) == 4")],
    })])
    _, meta = _run(chat)
    assert meta["findings"] == []
    assert meta["audit_status"] == "clean"
    assert meta["audit_assertion_status"] == "clean"
    assert meta["semantic_assertion_sites_checked"] == 2
    assert meta["semantic_assertion_sites_expected"] == 2
    assert meta["semantic_assertion_coverage_ratio"] == 1.0
    assert meta["assertion_sites_ratio"] == 1.0
    assert meta["audit_assertion_coverage_ratio"] == 1.0
    assert meta["audit_unmatched_assertion_reports"] == []
    assert meta["semantic_unverified_tests"] == []
    assert meta["semantic_assertions_checked"] == 2
    assert meta["semantic_assertions_expected"] == 2


def test_findings_take_precedence_over_low_coverage(monkeypatch):
    monkeypatch.setenv(ta.SEMANTIC_PASSES_ENV, "1")
    finding = {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_f_one"],
        "spec_quote": "f(x) returns twice x for integer x.",
        "counterexample": "f returns x, passing assert f(1) == 2 only for 1",
        "problem": "test lacks a second input assertion",
        "fix": "add assert f(2) == 4",
    }
    chat, _ = _chat([_semantic_reply({"test_f_one": []})],
                    audit_findings=[finding])
    _, meta = _run(chat)
    assert len(meta["findings"]) == 1
    assert meta["audit_status"] == "findings"
    assert meta["audit_assertion_status"] == "findings"
    assert meta["semantic_assertion_coverage_ratio"] == 0.0


def test_audit_not_run_status_is_not_run():
    chat, calls = _chat([], audit_findings=[])
    _, meta = _run(chat, semantic=False)
    assert len(calls) == 1
    assert meta["audit_status"] == "not_run"
    assert meta["audit_assertion_status"] == "not_run"
    assert meta["semantic_site_coverage"] == {}
    assert meta["assertion_sites_expected"] == 0
    assert meta["assertion_sites_checked"] == 0
    assert meta["assertion_sites_ratio"] == 0.0
    # Legacy semantic fields remain present with their default values.
    assert meta["semantic_assertions_expected"] == 0
    assert meta["semantic_assertions_checked"] == 0
    assert meta["semantic_unverified_tests"] == []


def test_duplicate_and_over_reported_assertions_not_double_counted(
        monkeypatch):
    monkeypatch.setenv(ta.SEMANTIC_PASSES_ENV, "1")
    tests = [
        {"name": "test_many", "kind": "positive",
         "code": ("def test_many():\n"
                  "    assert f(1) == 2\n"
                  "    assert f(2) == 4\n")},
        {"name": "test_other", "kind": "positive",
         "code": "def test_other():\n    assert f(3) == 6\n"},
    ]
    chat, _ = _chat([_semantic_reply({
        "test_many": [
            _assertion("f(1) == 2"),
            _assertion("assert f(1) == 2"),
            _assertion("f(3) == 6"),
        ],
    })])
    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, tests,
        it.json_obj_lenient, it.ast_problems,
        semantic=True, guard=False, completeness=False)
    assert meta["assertion_sites_expected"] == 3
    assert meta["assertion_sites_checked"] == 1
    assert meta["assertion_sites_ratio"] == round(1 / 3, 6)
    assert meta["audit_status"] == "inconclusive"
    assert meta["audit_unverified_tests"] == ["test_many", "test_other"]
    reasons = {(row["test"], row["reason"])
               for row in meta["unmatched_reports"]}
    assert ("test_many", "duplicate_report") in reasons
    assert ("test_many", "no_matching_site") in reasons
    # Duplicate report does not verify the second identical site.
    assert meta["semantic_assertion_sites_checked"] == 1
    assert meta["semantic_assertion_sites_expected"] == 3
    # Legacy keys still exist.
    assert meta["semantic_assertions_expected"] == 3
    assert "semantic_assertions_checked" in meta


def test_cross_pass_site_reconciliation_merges_verified_sites():
    tests = _tests()
    chat, calls = _chat([
        _semantic_reply({"test_f_one": [_assertion("f(1) == 2")]}),
        _semantic_reply({
            "test_f_one": [_assertion("f(1) == 2")],
            "test_f_two": [_assertion("f(2) == 4")],
        }),
    ])
    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, tests,
        it.json_obj_lenient, it.ast_problems,
        semantic=True, guard=False, completeness=False)
    semantic_calls = [c for c in calls
                      if "semantic test correctness verifier" in c]
    assert len(semantic_calls) == 2
    assert meta["findings"] == []
    assert meta["assertion_sites_expected"] == 2
    assert meta["assertion_sites_checked"] == 2
    assert meta["assertion_sites_ratio"] == 1.0
    assert meta["audit_status"] == "clean"
    assert meta["semantic_assertion_sites_checked"] == 2
    assert meta["semantic_pass_details"][0]["assertion_sites_checked"] == 1
    assert meta["semantic_pass_details"][1]["assertion_sites_checked"] == 2


def test_precheck_rejection_metadata_is_additive_and_fail_closed():
    finding = {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_f_one"],
        "spec_quote": "f(x) returns twice x for integer x.",
        "counterexample": "non-int x behavior is untested",
        "problem": "test omits exception validation",
        "fix": "add pytest.raises(TypeError) for non-int input",
    }
    patch = [{
        "name": "test_f_one",
        "code": ("def test_f_one():\n"
                 "    import pytest\n"
                 "    assert f(1) == 2\n"
                 "    with pytest.raises(TypeError):\n"
                 "        f('x')\n"),
    }]
    chat, calls = _chat([], audit_findings=[finding], patches=patch)
    tests, meta = _run(chat, semantic=False, guard=True, completeness=False)
    assert tests == _tests()
    assert not any("patch safety reviewer" in c for c in calls)
    rejected = meta["guard_precheck_rejected"][0]
    assert rejected["name"] == "test_f_one"
    assert rejected["rejection_code"] == "missing_public_quote"
    assert rejected["stage"] == "precheck"
    assert rejected["retriable"] is True
    assert rejected["scope"] == "test_f_one"
    assert rejected["rejected_ast_hash"]
    assert "spec authority" in rejected["reason"]
    assert meta["guard_rejected"][0]["rejection_code"] == \
        "missing_public_quote"
    assert "missing_public_quote" in meta["rejection_codes"]
    assert meta["patches_applied"] == []
    assert meta["rejection_retry"] == {}
    assert meta["audit_status"] == "not_run"


def _approval(name):
    return {
        "name": name, "verdict": "approve",
        "reason": "supported by public spec",
        "spec_quote": "f(x) returns twice x for integer x.",
        "expected_derivations": [{
            "claim": "f(2) == 4",
            "steps": ["Recompute twice 2."],
            "computed": "4",
            "matches_patch": True,
        }],
    }


def test_guard_rejection_metadata_preserves_code_and_defaults():
    finding = {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_f_one"],
        "spec_quote": "f(x) returns twice x for integer x.",
        "counterexample": "f returns x, passing assert f(1) == 2",
        "problem": "test only checks one input",
        "fix": "add assert f(2) == 4",
    }
    patch = [{
        "name": "test_f_one",
        "code": ("def test_f_one():\n"
                 "    # verify documented doubling at two input values\n"
                 "    assert f(1) == 2\n"
                 "    assert f(2) == 4\n"),
    }]
    guard_reply = {
        "verdict": "reject",
        "patches": [{
            "name": "test_f_one", "verdict": "reject",
            "reason": "removal is not acknowledged by guard",
            "rejection_code": "weakening",
            "spec_quote": "f(x) returns twice x for integer x.",
            "changes_behavior": True,
            "removes_existing_check": False,
            "expected_derivations": [],
        }],
    }
    chat, _ = _chat([], audit_findings=[finding], patches=patch,
                    guard_reply=guard_reply)
    tests, meta = _run(chat, semantic=False, guard=True, completeness=False)
    assert tests == _tests()
    rejected = meta["guard_rejected"][0]
    assert rejected["rejection_code"] == "weakening"
    assert rejected["stage"] == "guard"
    assert rejected["retriable"] is False
    assert rejected["scope"] == "test_f_one"
    assert "not acknowledged" in rejected["reason"]
    assert rejected["rejected_ast_hash"]
    assert meta["patches_rejected"][0]["rejection_code"] == "weakening"
    assert meta["rejection_retry"] == {}
    assert meta["audit_status"] == "not_run"


def test_guard_rejection_fallback_codes_for_prepare_and_unknown():
    assert ta._classify_rejection("patch target not in accepted findings",
                                  stage="prepare") == "target_scope"
    assert ta._classify_rejection(
        "duplicate patch: normalized AST equals an earlier candidate",
        stage="precheck") == "duplicate"
    assert ta._classify_rejection(
        "noop/no-op patch: normalized AST equals original test code",
        stage="precheck", deterministic_kind="noop") == "no_change"
    assert ta._classify_rejection(
        "approval has invalid or unverified semantic derivation",
        stage="guard") == "invalid_derivation"
    assert ta._classify_rejection(
        "guard response is not a JSON object", stage="guard") == \
        "guard_uncertain"
    assert ta._classify_rejection(
        "some unclassified guard concern", stage="guard") == "guard_uncertain"
    assert ta._classify_rejection(
        "patch limit reached", stage="prepare") == "budget_exhausted"
    entry = ta._annotate_rejection(
        {"reason": "unclassified prepare failure"}, stage="prepare")
    assert entry["rejection_code"] == "unsupported_expectation"
    assert entry["retriable"] is True
