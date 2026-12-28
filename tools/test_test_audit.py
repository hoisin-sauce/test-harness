"""Regression tests for the pre-freeze adversarial test audit."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
BUILDCHAIN = TOOLS.parent / "buildchain"
for _p in (str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design_heldout_bench as dh  # noqa: E402
import invariant_tests as it  # noqa: E402
from harness.design import test_audit as ta  # noqa: E402


def _tests():
    return [
        {"name": "test_double_positive", "kind": "positive", "code":
         "def test_double_positive():\n    assert double(2) == 4\n"},
        {"name": "test_double_zero", "kind": "positive", "code":
         "def test_double_zero():\n    assert double(0) == 0\n"},
    ]


SPEC = ["double(x) returns twice x; non-int x raises ValueError."]
CONTRACT = {"exports": [{"module": "pkg.mod", "symbol": "double",
                         "behavior": ["double returns twice its argument"]}],
            "testability": ["pure in-memory function"]}
INVARIANTS = [{"id": "I1", "statement": "double(x) returns twice x",
               "contract_refs": ["double"], "target": "pkg.mod:double"}]


def test_test_audit_filters_citations_and_applies_minimal_patch():
    audit_reply = {"findings": [
        {"lens": "spec_true_breaks_tests",
         "test_names": ["test_double_positive"],
         "spec_quote": "double(x) returns twice x",
         "counterexample": "double(2) returns 4 but test expects something else",
         "problem": "test contradicts the public spec",
         "fix": "assert double(2) == 4"},
        {"lens": "spec_violating_passes_tests",
         "test_names": ["no_such_test"],
         "spec_quote": "double(x) returns twice x",
         "counterexample": "double returns x instead of 2*x",
         "problem": "missing behavior",
         "fix": "add a property assertion"},
        {"lens": "spec_true_breaks_tests",
         "test_names": ["test_double_zero"],
         "spec_quote": "not present in spec",
         "counterexample": "double(0) returns 0",
         "problem": "invented quote",
         "fix": "change something"},
    ]}
    kept, dropped = ta.filter_findings(
        audit_reply, _tests(), SPEC, CONTRACT, INVARIANTS)
    assert len(kept) == 1 and kept[0]["test_names"] == [
        "test_double_positive"]
    assert any(d.get("reason") == "no existing test name" for d in dropped)
    assert any("spec quote" in d.get("reason", "") for d in dropped)

    rev = {"patches": [
        {"name": "test_double_positive", "code":
         "def test_double_positive():\n"
         "    assert double(2) == 4\n"
         "    assert double(-2) == -4\n"},
        {"name": "test_double_zero", "code":
         "def test_double_zero():\n    pass\n"},
    ]}
    patched, applied, rejected = ta.apply_patches(rev, _tests(),
                                                  it.ast_problems)
    assert [a["name"] for a in applied] == ["test_double_positive"]
    assert any(r.get("name") == "test_double_zero" for r in rejected)
    assert patched[0]["code"].count("assert") == 2
    assert patched[1] == _tests()[1]


def test_test_audit_runs_both_calls_and_records_metadata():
    calls = []

    def chat(messages, n):
        system = messages[0]["content"]
        calls.append(system)
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": [{
                "lens": "spec_true_breaks_tests",
                "test_names": ["test_double_positive"],
                "spec_quote": "non-int x raises ValueError",
                "counterexample": "double('2') raises ValueError; test does not check",
                "problem": "test lacks negative case assertion",
                "fix": "add ValueError assertion",
            }]}), "timings": {}}
        return {"content": json.dumps({"patches": [{
            "name": "test_double_positive", "code":
            "def test_double_positive():\n"
            "    import pytest\n"
            "    assert double(2) == 4\n"
            "    with pytest.raises(ValueError):\n"
            "        double('2')\n"}]}), "timings": {}}

    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert len(calls) == 2
    assert meta["called"] and meta["audit_parse_ok"]
    assert meta["revision_called"] and meta["revision_parse_ok"]
    assert meta["findings_total"] == 1 and len(meta["findings"]) == 1
    assert meta["tests_changed"] == ["test_double_positive"]
    assert "pytest.raises" in tests[0]["code"]
    assert tests[1] == _tests()[1]


def test_disabled_audit_does_not_call_model(monkeypatch):
    monkeypatch.delenv(ta.ENV_FLAG, raising=False)
    assert ta.enabled() is False
    monkeypatch.setenv(ta.ENV_FLAG, "1")
    assert ta.enabled() is True


def test_run_case_records_test_audit_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv(ta.ENV_FLAG, "1")
    case = next(c for c in dh.discover_cases() if c["id"] == "H2_discount_cents")
    gold = dh.gold_test_chat(case)

    def chat(messages, n):
        system = messages[0]["content"]
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        if "repairing generated tests" in system:
            return {"content": json.dumps({"patches": []}), "timings": {}}
        return gold(messages, n)

    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        test_chat_fn=chat, evaluation_mode="blind",
        run_root=tmp_path / "audited")
    audit = (report.get("generated_tests") or {}).get("test_audit") or {}
    assert audit.get("called") is True
    assert audit.get("findings_total") == 0
    assert audit.get("tests_changed") == []
    assert report["generation_feedback_used"] is False
    assert report["salvaged_tests"] == 0
