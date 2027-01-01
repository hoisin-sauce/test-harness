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
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": [{
                "lens": "spec_true_breaks_tests",
                "test_names": ["test_double_positive"],
                "spec_quote": "non-int x raises ValueError",
                "counterexample": "double('2') raises ValueError; test does not check",
                "problem": "test lacks negative case assertion",
                "fix": "add ValueError assertion",
            }]}), "timings": {}}
        if "patch safety reviewer" in system:
            return {"content": json.dumps({
                "verdict": "approve",
                "patches": [{"name": "test_double_positive",
                             "verdict": "approve",
                             "reason": "matches explicit ValueError rule",
                             "spec_quote": "non-int x raises ValueError",
                             "changes_behavior": False,
                             "removes_existing_check": False,
                             "expected_derivations": [{
                                 "claim": "double('2') raises ValueError",
                                 "steps": ["Check spec: non-int x raises ValueError"],
                                 "computed": "ValueError",
                                 "matches_patch": True}]}],
            }), "timings": {}}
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
    assert len(calls) == 5
    assert meta["called"] and meta["audit_parse_ok"]
    assert meta["semantic_called"] and meta["semantic_parse_ok"]
    assert meta["revision_called"] and meta["revision_parse_ok"]
    assert meta["guard_called"] and meta["guard_parse_ok"]
    assert meta["guard_reasoning_budget"] > 0
    assert meta["findings_total"] == 1 and len(meta["findings"]) == 1
    assert meta["tests_changed"] == ["test_double_positive"]
    assert meta["patches_rejected"] == []
    assert meta["guard_verdicts"][0]["verdict"] == "approve"
    assert "pytest.raises" in tests[0]["code"]
    assert tests[1] == _tests()[1]


def _audit_and_revision_chat(audit_findings, patches, guard_reply=None):
    calls = []

    def chat(messages, n):
        system = messages[0]["content"]
        calls.append(system)
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": audit_findings}),
                    "timings": {}}
        if "patch safety reviewer" in system:
            if isinstance(guard_reply, Exception):
                raise guard_reply
            return {"content": json.dumps(guard_reply), "timings": {}}
        return {"content": json.dumps({"patches": patches}), "timings": {}}

    return chat, calls


def _double_finding():
    return {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_double_positive"],
        "spec_quote": "non-int x raises ValueError",
        "counterexample": "double('2') raises TypeError instead of ValueError",
        "problem": "test does not assert the explicit exception",
        "fix": "add a pytest.raises(ValueError) check",
    }


def _double_patch_with_raises():
    return [{
        "name": "test_double_positive",
        "code": ("def test_double_positive():\n"
                 "    import pytest\n"
                 "    assert double(2) == 4\n"
                 "    with pytest.raises(ValueError):\n"
                 "        double('2')\n"),
    }]


def test_guard_rejects_disapproved_patch_and_keeps_original():
    chat, calls = _audit_and_revision_chat(
        [_double_finding()], _double_patch_with_raises(),
        {"verdict": "reject",
         "patches": [{"name": "test_double_positive",
                      "verdict": "reject",
                      "reason": "spec wording does not require this"}]})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert len(calls) == 5
    assert tests == _tests()
    assert meta["patches_applied"] == []
    assert meta["tests_changed"] == []
    assert meta["guard_called"] and meta["guard_parse_ok"]
    assert meta["guard_rejected"][0]["name"] == "test_double_positive"
    assert any(r.get("name") == "test_double_positive"
               and "guard rejected" in str(r.get("reason"))
               for r in meta["patches_rejected"])


def test_guard_fails_closed_on_unparseable_or_error_reply():
    for guard_reply in ("not json at all", RuntimeError("verifier down")):
        if isinstance(guard_reply, Exception):
            # Build a chat that raises from the verifier branch.
            chat, _ = _audit_and_revision_chat(
                [_double_finding()], _double_patch_with_raises(),
                guard_reply)
        else:
            chat, _ = _audit_and_revision_chat(
                [_double_finding()], _double_patch_with_raises(), guard_reply)
        tests, meta = ta.run_test_audit(
            chat, SPEC, CONTRACT, INVARIANTS, _tests(),
            it.json_obj_lenient, it.ast_problems)
        assert tests == _tests()
        assert meta["patches_applied"] == []
        assert meta["guard_rejected"]
        if isinstance(guard_reply, Exception):
            assert "guard_error" in meta
        else:
            assert meta["guard_parse_ok"] is False


def test_guard_rejects_patch_outside_accepted_findings():
    audit = [_double_finding()]
    patches = [
        {"name": "test_double_positive",
         "code": ("def test_double_positive():\n"
                  "    import pytest\n"
                  "    assert double(2) == 4\n"
                  "    with pytest.raises(ValueError):\n"
                  "        double('2')\n")},
        {"name": "test_double_zero",
         "code": ("def test_double_zero():\n"
                  "    assert double(0) == 0\n"
                  "    assert double(0) == 0\n")},
    ]
    chat, calls = _audit_and_revision_chat(
        audit, patches,
        {"verdict": "approve",
         "patches": [_approval("test_double_positive")]})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert len(calls) == 5
    assert tests[1] == _tests()[1]
    assert meta["tests_changed"] == ["test_double_positive"]
    assert any(r.get("name") == "test_double_zero"
               and "not in accepted findings" in str(r.get("reason"))
               for r in meta["patches_rejected"])


def test_guard_precheck_rejects_new_raises_without_spec_authority():
    # Public spec/contract contain no rejection clause at all.
    spec = ["double(x) returns twice x."]
    audit = [{
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_double_positive"],
        "spec_quote": "double(x) returns twice x",
        "counterexample": "double('2') returns a value instead of rejecting",
        "problem": "test has no validation assertion",
        "fix": "add a pytest.raises(ValueError) check",
    }]
    patches = [{
        "name": "test_double_positive",
        "code": ("def test_double_positive():\n"
                 "    import pytest\n"
                 "    assert double(2) == 4\n"
                 "    with pytest.raises(ValueError):\n"
                 "        double('2')\n"),
    }]
    chat, calls = _audit_and_revision_chat(
        audit, patches,
        {"verdict": "approve",
         "patches": [{"name": "test_double_positive",
                      "verdict": "approve", "reason": "should not be called"}]})
    tests, meta = ta.run_test_audit(
        chat, spec, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    # Verifier was not needed because the deterministic precheck rejected it.
    assert len(calls) == 4
    assert tests == _tests()
    assert meta["patches_applied"] == []
    assert meta["guard_called"] is False
    rejected = meta["guard_precheck_rejected"]
    assert rejected[0]["name"] == "test_double_positive"
    assert "spec authority" in rejected[0]["reason"]


def test_guard_precheck_accepts_authorized_raises_with_lambda_argument():
    audit = [{
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_double_positive"],
        "spec_quote": "non-int x raises ValueError",
        "counterexample": "double(lambda x: 2 * x) is not tested for rejection",
        "problem": "test does not assert the explicit exception",
        "fix": "add a pytest.raises(ValueError) check",
    }]
    patches = [{
        "name": "test_double_positive",
        "code": ("def test_double_positive():\n"
                 "    import pytest\n"
                 "    assert double(2) == 4\n"
                 "    with pytest.raises(ValueError):\n"
                 "        double(lambda x: 2 * x)\n"),
    }]
    chat, calls = _audit_and_revision_chat(
        audit, patches,
        {"verdict": "approve",
         "patches": [_approval("test_double_positive")]})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert len(calls) == 5
    assert meta["guard_precheck_rejected"] == []
    assert meta["tests_changed"] == ["test_double_positive"]
    assert "lambda x: 2 * x" in tests[0]["code"]
    assert tests[1] == _tests()[1]


def _approval(name, quote="non-int x raises ValueError", **extra):
    entry = {
        "name": name, "verdict": "approve",
        "reason": "supported by public spec", "spec_quote": quote,
        "expected_derivations": [{
            "claim": "patched expectation",
            "steps": ["Recompute the expected value from the public rule."],
            "computed": "matches patched expectation",
            "matches_patch": True,
        }],
    }
    entry.update(extra)
    return entry


def test_guard_decouples_per_patch_verdicts_from_global_reject():
    positive = _double_finding()
    zero_finding = {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_double_zero"],
        "spec_quote": "double(x) returns twice x",
        "counterexample": "double(0) returns 1 instead of 0",
        "problem": "test lacks a second zero assertion",
        "fix": "add another zero assertion",
    }
    patches = [
        {"name": "test_double_positive", "code":
         "def test_double_positive():\n"
         "    import pytest\n"
         "    assert double(2) == 4\n"
         "    with pytest.raises(ValueError):\n"
         "        double('2')\n"},
        {"name": "test_double_zero", "code":
         "def test_double_zero():\n"
         "    assert double(0) == 0\n"
         "    assert double(-0) == 0\n"
         "    assert double(0) == double(-0)\n"},
    ]
    chat, _ = _audit_and_revision_chat(
        [positive, zero_finding], patches,
        {"verdict": "reject", "reason": "one patch is bad",
         "patches": [
             _approval("test_double_positive"),
             {"name": "test_double_zero", "verdict": "reject",
              "reason": "redundant assertion"},
         ]})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["tests_changed"] == ["test_double_positive"]
    assert meta["guard_rejected"][0]["name"] == "test_double_zero"
    assert "pytest.raises" in tests[0]["code"]
    assert tests[1] == _tests()[1]


def test_guard_rejects_approval_without_valid_public_quote():
    chat, _ = _audit_and_revision_chat(
        [_double_finding()], _double_patch_with_raises(),
        {"verdict": "approve",
         "patches": [_approval("test_double_positive",
                               quote="invented claim not in spec")]})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert tests == _tests()
    assert meta["patches_applied"] == []
    assert "spec_quote" in meta["guard_rejected"][0]["reason"]


def test_guard_fails_closed_on_missing_per_patch_verdicts():
    chat, _ = _audit_and_revision_chat(
        [_double_finding()], _double_patch_with_raises(),
        {"verdict": "approve", "reason": "looks fine"})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert tests == _tests()
    assert meta["patches_applied"] == []
    assert "missing per-patch" in meta["guard_rejected"][0]["reason"]


def test_guard_rejects_approval_without_required_derivations():
    approval = _approval("test_double_positive")
    approval.pop("expected_derivations", None)
    chat, _ = _audit_and_revision_chat(
        [_double_finding()], _double_patch_with_raises(),
        {"verdict": "approve", "patches": [approval]})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert tests == _tests()
    assert meta["patches_applied"] == []
    assert "expected_derivations" in meta["guard_rejected"][0]["reason"]


def test_guard_rejects_unverified_derivation_match():
    approval = _approval(
        "test_double_positive",
        expected_derivations=[{
            "claim": "double('2') raises ValueError",
            "steps": ["Quote says non-int x raises ValueError"],
            "computed": "ValueError",
            "matches_patch": False,
        }])
    chat, _ = _audit_and_revision_chat(
        [_double_finding()], _double_patch_with_raises(),
        {"verdict": "approve", "patches": [approval]})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert tests == _tests()
    assert meta["patches_applied"] == []
    assert "semantic derivation" in meta["guard_rejected"][0]["reason"]


def test_semantic_check_findings_merge_into_revision():
    calls = []

    def chat(messages, n):
        system = messages[0]["content"]
        calls.append(system)
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({"findings": [{
                "lens": "spec_true_breaks_tests",
                "test_names": ["test_double_zero"],
                "spec_quote": "double(x) returns twice x",
                "counterexample": "test_double_zero lacks negative zero check",
                "problem": "test zero expectation is incomplete",
                "fix": "add negative-zero assertion",
            }]}), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        return {"content": json.dumps({"patches": [{
            "name": "test_double_zero",
            "code": ("def test_double_zero():\n"
                     "    # check zero and negative-zero behavior\n"
                     "    assert double(0) == 0\n"
                     "    assert double(-0) == 0\n"),
        }]}), "timings": {}}

    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems, guard=False)
    assert meta["semantic_called"] is True
    assert meta["semantic_parse_ok"] is True
    assert meta["semantic_findings_kept"] == 1
    assert meta["revision_called"] is True
    assert meta["tests_changed"] == ["test_double_zero"]
    assert "double(-0) == 0" in tests[1]["code"]


def _zero_finding():
    return {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_double_zero"],
        "spec_quote": "double(x) returns twice x",
        "counterexample": "double(0) returns 1 instead of 0",
        "problem": "test lacks negative-zero assertion",
        "fix": "add negative-zero assertion",
    }


def _zero_patch():
    return {
        "name": "test_double_zero",
        "code": ("def test_double_zero():\n"
                 "    # check zero and negative-zero behavior\n"
                 "    assert double(0) == 0\n"
                 "    assert double(-0) == 0\n"),
    }


def _completeness_chat(first_patches, retry_patches, guard_reply):
    calls = []

    def chat(messages, n):
        system = messages[0]["content"]
        user_text = "\n".join(str(m.get("content") or "")
                              for m in messages if m.get("role") == "user")
        calls.append(system)
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": [
                _double_finding(), _zero_finding()]}), "timings": {}}
        if "patch safety reviewer" in system:
            return {"content": json.dumps(guard_reply), "timings": {}}
        if "COMPLETENESS RETRY" in user_text:
            return {"content": json.dumps({"patches": retry_patches}),
                    "timings": {}}
        return {"content": json.dumps({"patches": first_patches}),
                "timings": {}}

    return chat, calls


def test_semantic_risk_detects_omitted_default_stateful_calls():
    contract = {"exports": [
        {"module": "shoppkg.cart", "symbol": "ShoppingCart.add",
         "signature": "add(sku, quantity, unit_cents)"},
        {"module": "shoppkg.cart", "symbol": "ShoppingCart.remove",
         "signature": "remove(sku, quantity=1)"},
    ]}
    tests = [{
        "name": "test_remove", "kind": "positive",
        "code": (
            "from shoppkg.cart import ShoppingCart\n"
            "def test_remove():\n"
            "    cart = ShoppingCart()\n"
            "    cart.add('B', 2, 50)\n"
            "    cart.remove('B')\n"
            "    assert cart.items() == []\n"),
    }]
    risk = ta._semantic_risk_analysis(contract, [], tests)
    reasons = risk["reasons"]["test_remove"]
    assert "omitted_default_parameter:quantity" in reasons
    assert "multi_step_state_calls" in reasons
    assert "state_assertion_after_calls" in reasons
    assert risk["high_risk"] == ["test_remove"]


def test_semantic_passes_record_per_test_assertion_coverage():
    calls = []

    def chat(messages, n):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        calls.append(system)
        if "semantic test correctness verifier" in system:
            if "pass 1:" in user:
                return {"content": json.dumps({
                    "findings": [{
                        "lens": "spec_violating_passes_tests",
                        "test_names": ["test_double_positive"],
                        "spec_quote": "non-int x raises ValueError",
                        "counterexample": "double('2') raises TypeError",
                        "problem": "test lacks explicit exception assertion",
                        "fix": "add pytest.raises",
                    }],
                    "tests": [{
                        "test": "test_double_positive",
                        "trace_steps": ["compute double(2)"],
                        "assertions": [{
                            "assertion": "double(2) == 4",
                            "status": "consistent",
                            "steps": ["double(2) = 4"],
                            "computed": "4", "expected": "4"}],
                    }],
                }), "timings": {}}
            return {"content": json.dumps({
                "findings": [],
                "tests": [
                    {"test": "test_double_positive", "trace_steps": ["t"],
                     "assertions": [{"assertion": "double(2) == 4",
                                     "status": "consistent",
                                     "steps": ["double(2)=4"],
                                     "computed": "4", "expected": "4"}]},
                    {"test": "test_double_zero", "trace_steps": ["t"],
                     "assertions": [{"assertion": "double(0) == 0",
                                     "status": "consistent",
                                     "steps": ["double(0)=0"],
                                     "computed": "0", "expected": "0"}]},
                ],
            }), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        return {"content": json.dumps({"patches": []}), "timings": {}}

    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems, guard=False, completeness=False)
    assert meta["semantic_passes_run"] == 2
    assert meta["semantic_assertions_checked"] == 2
    assert meta["semantic_assertions_expected"] == 2
    assert meta["semantic_unverified_tests"] == []
    assert meta["semantic_findings_kept"] == 1
    rec = meta["semantic_trace_coverage"]["test_double_zero"]
    assert rec["assertions"] == 1 and rec["passes"] == 1


def test_semantic_trace_contradiction_synthesizes_finding():
    def chat(messages, n):
        system = messages[0]["content"]
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({
                "findings": [],
                "tests": [{
                    "test": "test_double_zero",
                    "trace_steps": ["double(0) = 0"],
                    "assertions": [{
                        "assertion": "double(0) == 1",
                        "status": "contradiction",
                        "steps": ["double(0) returns 0"],
                        "computed": "0",
                        "expected": "1",
                        "spec_quote": "double(x) returns twice x",
                        "counterexample": "double(0) returns 0, expected 1",
                        "problem": "wrong zero expectation",
                        "fix": "assert double(0) == 0",
                    }],
                }],
            }), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        return {"content": json.dumps({"patches": []}), "timings": {}}

    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems, guard=False, completeness=False)
    assert meta["semantic_trace_contradictions"] == 2
    assert meta["semantic_findings_kept"] == 1
    assert meta["findings"][0]["test_names"] == ["test_double_zero"]
    assert meta["semantic_contradiction_details"][0]["entry"] == \
        "test_double_zero"


def test_semantic_zero_findings_without_traces_marks_unverified():
    def chat(messages, n):
        system = messages[0]["content"]
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        return {"content": json.dumps({"findings": []}), "timings": {}}

    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems, guard=False, completeness=False)
    assert meta["semantic_passes_run"] == 2
    assert meta["semantic_assertions_checked"] == 0
    assert sorted(meta["semantic_unverified_tests"]) == [
        "test_double_positive", "test_double_zero"]


def test_completeness_retry_recovers_omitted_finding():
    first = [{
        "name": "test_double_positive",
        "code": ("def test_double_positive():\n"
                 "    import pytest\n"
                 "    assert double(2) == 4\n"
                 "    with pytest.raises(ValueError):\n"
                 "        double('2')\n"),
    }]
    chat, calls = _completeness_chat(
        first, [_zero_patch()],
        {"verdict": "approve",
         "patches": [
             _approval("test_double_positive"),
             _approval("test_double_zero", quote="double(x) returns twice x"),
         ]})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["completeness_called"] is True
    assert meta["completeness_parse_ok"] is True
    assert meta["completeness_recovered"] == ["F2"]
    assert meta["revision_unaddressed_findings"] == []
    assert meta["revision_unverified_findings"] == []
    assert set(meta["tests_changed"]) == {
        "test_double_positive", "test_double_zero"}
    assert "double(-0) == 0" in tests[1]["code"]
    assert len(calls) == 6


def test_completeness_retry_still_omits_finding():
    first = [{
        "name": "test_double_positive",
        "code": ("def test_double_positive():\n"
                 "    import pytest\n"
                 "    assert double(2) == 4\n"
                 "    with pytest.raises(ValueError):\n"
                 "        double('2')\n"),
    }]
    chat, _ = _completeness_chat(
        first, [],
        {"verdict": "approve",
         "patches": [_approval("test_double_positive")]})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["completeness_called"] is True
    assert meta["completeness_recovered"] == []
    assert [f["id"] for f in meta["revision_unaddressed_findings"]] == ["F2"]
    assert meta["tests_changed"] == ["test_double_positive"]
    assert tests[1] == _tests()[1]


def test_completeness_recovered_patch_rejected_by_guard_is_unverified():
    first = [{
        "name": "test_double_positive",
        "code": ("def test_double_positive():\n"
                 "    import pytest\n"
                 "    assert double(2) == 4\n"
                 "    with pytest.raises(ValueError):\n"
                 "        double('2')\n"),
    }]
    chat, _ = _completeness_chat(
        first, [_zero_patch()],
        {"verdict": "approve",
         "patches": [
             _approval("test_double_positive"),
             {"name": "test_double_zero", "verdict": "reject",
              "reason": "not clearly required"},
         ]})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["completeness_recovered"] == ["F2"]
    assert [f["id"] for f in meta["revision_unverified_findings"]] == ["F2"]
    assert meta["revision_unaddressed_findings"] == []
    assert meta["tests_changed"] == ["test_double_positive"]
    assert tests[1] == _tests()[1]


def test_completeness_spec_violating_multi_test_needs_one_patch():
    finding = {
        **_double_finding(),
        "test_names": ["test_double_positive", "test_double_zero"],
    }
    first = [{
        "name": "test_double_positive",
        "code": ("def test_double_positive():\n"
                 "    import pytest\n"
                 "    assert double(2) == 4\n"
                 "    with pytest.raises(ValueError):\n"
                 "        double('2')\n"),
    }]
    calls = []

    def chat(messages, n):
        system = messages[0]["content"]
        calls.append(system)
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": [finding]}),
                    "timings": {}}
        if "patch safety reviewer" in system:
            return {"content": json.dumps({
                "verdict": "approve",
                "patches": [_approval("test_double_positive")]}),
                "timings": {}}
        return {"content": json.dumps({"patches": first}), "timings": {}}

    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["completeness_called"] is False
    assert meta["revision_unaddressed_findings"] == []
    assert meta["tests_changed"] == ["test_double_positive"]


def test_completeness_can_be_disabled(monkeypatch):
    monkeypatch.setenv(ta.COMPLETENESS_ENV_FLAG, "0")
    first = [{
        "name": "test_double_positive",
        "code": ("def test_double_positive():\n"
                 "    import pytest\n"
                 "    assert double(2) == 4\n"
                 "    with pytest.raises(ValueError):\n"
                 "        double('2')\n"),
    }]
    chat, calls = _completeness_chat(
        first, [_zero_patch()],
        {"verdict": "approve",
         "patches": [_approval("test_double_positive")]})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["revision_completeness_enabled"] is False
    assert meta["completeness_called"] is False
    assert [f["id"] for f in meta["revision_unaddressed_findings"]] == ["F2"]
    assert meta["tests_changed"] == ["test_double_positive"]


def test_guard_uses_reasoning_budget_chat():
    calls = []

    def chat(messages, n):
        system = messages[0]["content"]
        calls.append(("plain", system))
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": [_double_finding()]}),
                    "timings": {}}
        return {"content": json.dumps({"patches": _double_patch_with_raises()}),
                "timings": {}}

    def chat_with_reasoning(messages, n, budget_tokens=None, **kwargs):
        system = messages[0]["content"]
        calls.append(("reasoning", system, budget_tokens))
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({"findings": []}),
                    "reasoning": "x" * 12, "timings": {}}
        if "patch safety reviewer" in system:
            return {"content": json.dumps({
                "verdict": "approve",
                "patches": [_approval("test_double_positive")],
            }), "reasoning": "y" * 20, "timings": {}}
        return {"content": json.dumps({"patches": []}), "timings": {}}

    chat.chat_with_reasoning = chat_with_reasoning
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    # Revision remains plain; semantic and guard use thinking + budget.
    kinds = [(k, s.split(".")[0]) for k, *rest in calls
             for s in [rest[0]]]
    assert ("reasoning", "You are a semantic test correctness verifier") in kinds
    assert ("reasoning", "You are a strict pre-freeze test-patch safety reviewer") in kinds
    assert any(item[0] == "reasoning" and item[2] == meta["guard_reasoning_budget"]
               for item in calls)
    assert meta["guard_reasoning_chars"] == 20
    assert meta["semantic_reasoning_chars"] == 24
    assert meta["tests_changed"] == ["test_double_positive"]


def test_guard_precheck_rejects_boundary_weakening():
    spec = ["double(x) returns twice x; x must be an int >= 0 "
            "otherwise raise ValueError."]
    invs = [{"id": "I1", "statement": spec[0], "target": "pkg.mod:double",
             "contract_refs": [], "covers": []}]
    tests = [{
        "name": "test_double_valid", "kind": "positive",
        "code": (
            "import pytest\n\n"
            "@pytest.mark.parametrize(\"x\", [0, 2, -1])\n"
            "def test_double_valid(x):\n"
            "    if x < 0:\n"
            "        with pytest.raises(ValueError):\n"
            "            double(x)\n"
            "    else:\n"
            "        assert double(x) == 2 * x\n"),
    }]
    finding = {
        "lens": "spec_true_breaks_tests",
        "test_names": ["test_double_valid"],
        "spec_quote": "x must be an int >= 0 otherwise raise ValueError",
        "counterexample": "negative limits treated as valid",
        "problem": "negative case over-constrains implementation",
        "fix": "remove -1 from parametrize list",
    }
    patch = [{
        "name": "test_double_valid",
        "code": (
            "import pytest\n\n"
            "@pytest.mark.parametrize(\"x\", [0, 2])\n"
            "def test_double_valid(x):\n"
            "    if x < 0:\n"
            "        with pytest.raises(ValueError):\n"
            "            double(x)\n"
            "    else:\n"
            "        assert double(x) == 2 * x\n"),
    }]
    orig_tests = [dict(t) for t in tests]
    chat, calls = _audit_and_revision_chat(
        [finding], patch,
        {"verdict": "reject", "patches": []})
    out_tests, meta = ta.run_test_audit(
        chat, spec, {}, invs, tests,
        it.json_obj_lenient, it.ast_problems)
    assert len(calls) == 4
    assert out_tests == orig_tests
    assert meta["patches_applied"] == []
    assert meta["guard_called"] is False
    reason = meta["guard_precheck_rejected"][0]["reason"]
    assert "contradicts quoted bound" in reason


def test_guard_requires_removal_acknowledgement_and_justification():
    spec = ["double(x) returns twice x; double(0) returns 0."]
    invs = [{"id": "I1", "statement": spec[0], "target": "pkg.mod:double",
             "contract_refs": [], "covers": []}]
    tests = [{
        "name": "test_double_zero", "kind": "positive",
        "code": (
            "def test_double_zero():\n"
            "    # check zero behavior clearly and carefully\n"
            "    assert double(0) == 1\n"),
    }]
    finding = {
        "lens": "spec_true_breaks_tests",
        "test_names": ["test_double_zero"],
        "spec_quote": "double(0) returns 0",
        "counterexample": "test expects 1 for zero",
        "problem": "wrong expected value",
        "fix": "assert double(0) == 0",
    }
    patch = [{
        "name": "test_double_zero",
        "code": (
            "def test_double_zero():\n"
            "    # check zero behavior clearly and carefully\n"
            "    assert double(0) == 0\n"),
    }]
    declined, _ = _audit_and_revision_chat(
        [finding], patch,
        {"verdict": "approve",
         "patches": [_approval("test_double_zero", quote="double(0) returns 0",
                               removes_existing_check=False)]})
    tests1, meta1 = ta.run_test_audit(
        declined, spec, {}, invs, tests,
        it.json_obj_lenient, it.ast_problems)
    assert tests1 == tests
    assert "not acknowledged" in meta1["guard_rejected"][0]["reason"]

    approved, _ = _audit_and_revision_chat(
        [finding], patch,
        {"verdict": "approve",
         "patches": [_approval(
             "test_double_zero", quote="double(0) returns 0",
             removes_existing_check=True,
             removal_justification="double(0) returns 0")]})
    tests2, meta2 = ta.run_test_audit(
        approved, spec, {}, invs, tests,
        it.json_obj_lenient, it.ast_problems)
    assert meta2["tests_changed"] == ["test_double_zero"]
    assert "== 0" in tests2[0]["code"]


def test_guard_repairs_structurally_invalid_revision():
    calls = []

    def chat(messages, n):
        system = messages[0]["content"]
        calls.append(system)
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": [_double_finding()]}),
                    "timings": {}}
        if "patch safety reviewer" in system:
            return {"content": json.dumps({
                "verdict": "approve",
                "patches": [_approval("test_double_positive")],
            }), "timings": {}}
        if "STRUCTURAL PATCH GUARD REJECTED" in messages[-1]["content"]:
            return {"content": json.dumps({"patches": [{
                "name": "test_double_positive",
                "code": ("def test_double_positive():\n"
                         "    import pytest\n"
                         "    assert double(2) == 4\n"
                         "    with pytest.raises(ValueError):\n"
                         "        double('2')\n"),
            }]}), "timings": {}}
        return {"content": json.dumps({"patches": [{
            "name": "test_double_positive",
            "code": ("def test_double_positive():\n"
                     "    assert double(2) == 4\n\n"
                     "def test_double_positive():\n"
                     "    import pytest\n"
                     "    assert double(2) == 4\n"
                     "    with pytest.raises(ValueError):\n"
                     "        double('2')\n"),
        }]}), "timings": {}}

    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["revision_repair_called"] is True
    assert meta["revision_repair_recovered"] == ["test_double_positive"]
    assert meta["tests_changed"] == ["test_double_positive"]
    assert "pytest.raises" in tests[0]["code"]


def test_guard_can_be_disabled_for_legacy_behavior():
    chat, calls = _audit_and_revision_chat(
        [_double_finding()], _double_patch_with_raises(),
        {"verdict": "reject", "patches": []})
    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems, guard=False)
    assert len(calls) == 4
    assert meta["guard_enabled"] is False
    assert meta["guard_called"] is False
    assert meta["tests_changed"] == ["test_double_positive"]
    assert "pytest.raises" in tests[0]["code"]


def test_disabled_audit_does_not_call_model(monkeypatch):
    monkeypatch.delenv(ta.ENV_FLAG, raising=False)
    assert ta.enabled() is False
    monkeypatch.setenv(ta.ENV_FLAG, "1")
    assert ta.enabled() is True


def test_selective_audit_triggers_from_public_only_signals():
    tests = _tests()
    meta = {"per_invariant": [{"static_recovery_rounds": 1}]}
    reasons = ta.selective_reasons(SPEC, CONTRACT, INVARIANTS, tests, meta)
    assert "static_recovery_used" in reasons
    # Four tests for one invariant triggers broad-suite selection.
    broad = [dict(tests[0], name=f"test_{i}") for i in range(5)]
    reasons2 = ta.selective_reasons(SPEC, CONTRACT, INVARIANTS, broad, {})
    assert "multi_test_suite" in reasons2
    # Literal-heavy tests trigger selection without any recovery metadata.
    heavy = [dict(tests[0], name=f"test_heavy_{i}") for i in range(3)] + [{
        "name": "test_heavy_3", "kind": "positive",
        "code": "def test_heavy_3():\n    assert double(3) == 6\n"}]
    reasons3 = ta.selective_reasons(SPEC, CONTRACT, INVARIANTS, heavy, {})
    assert "literal_heavy_suite" in reasons3 or \
        "multi_test_suite" in reasons3


def test_selective_mode_skips_low_risk_suite(tmp_path, monkeypatch):
    monkeypatch.setenv(ta.ENV_FLAG, "selective")
    assert ta.mode() == "selective" and ta.enabled() is True
    case = next(c for c in dh.discover_cases()
                if c["id"] == "H2_discount_cents")
    gold = dh.gold_test_chat(case)
    audit_calls = {"n": 0}

    def chat(messages, n):
        if "adversarial test-suite auditor" in messages[0]["content"]:
            audit_calls["n"] += 1
            return {"content": json.dumps({"findings": []}), "timings": {}}
        return gold(messages, n)

    # Gold suite for H2 is small enough to skip under selective mode.
    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        test_chat_fn=chat, evaluation_mode="blind",
        run_root=tmp_path / "selective_skip")
    audit = (report.get("generated_tests") or {}).get("test_audit") or {}
    if audit.get("called"):
        assert audit.get("selection_reasons")
    else:
        assert audit.get("mode") == "selective"
        assert audit.get("selection_reasons") == []
        assert audit_calls["n"] == 0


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


_WELLFORMED_SPEC = (
    "classify(text) returns True when text is a well-formed token and False "
    "for malformed tokens; the token xy is well-formed and all other "
    "non-empty tokens are malformed."
)

_WELLFORMED_TESTS = [{
    "name": "test_classify_malformed", "kind": "negative",
    "code": (
        "import pytest\n\n"
        "@pytest.mark.parametrize(\"text\", [\"x\", \"xy\", \"q\"])\n"
        "def test_classify_malformed(text):\n"
        "    assert classify(text) is False\n"),
}]

_WELLFORMED_FINDING = {
    "lens": "spec_true_breaks_tests",
    "test_names": ["test_classify_malformed"],
    "spec_quote": "the token xy is well-formed",
    "counterexample": "classify(\"xy\") is asserted False",
    "problem": "the test includes \"xy\" in the malformed list but xy is well-formed",
    "fix": "remove \"xy\" from the malformed list and keep other malformed rows",
}


def _wellformed_spec():
    invs = [{"id": "I1", "statement": _WELLFORMED_SPEC,
             "target": "pkg.mod:classify", "contract_refs": [], "covers": []}]
    return [_WELLFORMED_SPEC], invs


def test_guard_accepts_finding_authorized_row_removal_with_additions():
    spec, invs = _wellformed_spec()
    patch = [{
        "name": "test_classify_malformed",
        "code": (
            "import pytest\n\n"
            "@pytest.mark.parametrize(\"text\", [\"x\", \"q\", \"zz\", \"wq\"])\n"
            "def test_classify_malformed(text):\n"
            "    assert classify(text) is False\n"),
    }]
    guard = {
        "verdict": "reject",
        "patches": [{
            "name": "test_classify_malformed",
            "verdict": "reject",
            "reason": (
                "The patch removes the existing parametrize row \"xy\". The "
                "quoted public text never explicitly states that \"xy\" must "
                "be removed; the two added rows are individually "
                "spec-derivable, but the unapproved removal blocks approval."),
            "spec_quote": "the token xy is well-formed",
            "removes_existing_check": True,
            "removal_justification": "",
            "expected_derivations": [
                {"claim": "added row \"zz\" is malformed and expects False",
                 "steps": ["Spec states all non-empty tokens other than xy are malformed",
                           "zz is non-empty and not xy, so classify(zz) is False"],
                 "computed": "False", "matches_patch": True},
                {"claim": "added row \"wq\" is malformed and expects False",
                 "steps": ["Spec states all non-empty tokens other than xy are malformed",
                           "wq is non-empty and not xy, so classify(wq) is False"],
                 "computed": "False", "matches_patch": True},
                {"claim": "removal of \"xy\" from the malformed list",
                 "steps": ["The spec says xy is well-formed so the row contradicts it"],
                 "computed": "removal not literally requested",
                 "matches_patch": False},
            ],
        }],
    }
    chat, calls = _audit_and_revision_chat(
        [_WELLFORMED_FINDING], patch, guard)
    out, meta = ta.run_test_audit(
        chat, spec, {}, invs, [dict(t) for t in _WELLFORMED_TESTS],
        it.json_obj_lenient, it.ast_problems)
    assert meta["tests_changed"] == ["test_classify_malformed"]
    code = out[0]["code"]
    assert "\"xy\"" not in code
    assert "\"zz\"" in code and "\"wq\"" in code
    verdict = meta["guard_verdicts"][0]
    assert verdict["verdict"] == "approve"
    assert verdict.get("normalized_from_reject") is True
    assert verdict.get("authorization_source")


def test_guard_rejects_authorized_row_plus_unrelated_removal():
    spec, invs = _wellformed_spec()
    patch = [{
        "name": "test_classify_malformed",
        "code": (
            "import pytest\n\n"
            "@pytest.mark.parametrize(\"text\", [\"q\"])\n"
            "def test_classify_malformed(text):\n"
            "    assert classify(text) is False\n"),
    }]
    guard = {
        "verdict": "reject",
        "patches": [{
            "name": "test_classify_malformed",
            "verdict": "reject",
            "reason": (
                "The patch removes the existing parametrize rows \"xy\" and "
                "\"x\". The quoted public text never explicitly states that "
                "both rows must be removed."),
            "spec_quote": "the token xy is well-formed",
            "removes_existing_check": True,
            "removal_justification": "",
        }],
    }
    chat, _ = _audit_and_revision_chat(
        [_WELLFORMED_FINDING], patch, guard)
    out, meta = ta.run_test_audit(
        chat, spec, {}, invs, [dict(t) for t in _WELLFORMED_TESTS],
        it.json_obj_lenient, it.ast_problems)
    orig = _WELLFORMED_TESTS[0]["code"]
    new = patch[0]["code"]
    cand = {
        "name": "test_classify_malformed", "code": new,
        "original_code": orig,
        "weakening": ta._weakening_deltas(orig, new),
        "authorized_removals": [],
    }
    cand["authorized_removals"] = ta._authorized_removals(
        cand, [{"id": "F1", **_WELLFORMED_FINDING}])
    assert len(cand["authorized_removals"]) == 1
    assert not ta._removal_fully_authorized(cand)
    assert meta["tests_changed"] == []
    assert out[0]["code"] == orig
    assert meta["guard_verdicts"][0]["verdict"] == "reject"


def test_guard_does_not_normalize_rejection_with_added_row_problem():
    spec, invs = _wellformed_spec()
    patch = [{
        "name": "test_classify_malformed",
        "code": (
            "import pytest\n\n"
            "@pytest.mark.parametrize(\"text\", [\"x\", \"q\", \"zz\"])\n"
            "def test_classify_malformed(text):\n"
            "    assert classify(text) is False\n"),
    }]
    guard = {
        "verdict": "reject",
        "patches": [{
            "name": "test_classify_malformed",
            "verdict": "reject",
            "reason": (
                "The patch removes \"xy\" but the added row \"zz\" has a "
                "factually wrong expectation and is not derivable from the "
                "quoted rule."),
            "spec_quote": "the token xy is well-formed",
            "removes_existing_check": True,
            "removal_justification": "",
            "expected_derivations": [{
                "claim": "added row \"zz\" expects False",
                "steps": ["Spec says all other non-empty tokens malformed",
                          "zz is non-empty and not xy"],
                "computed": "False", "matches_patch": True}],
        }],
    }
    chat, _ = _audit_and_revision_chat(
        [_WELLFORMED_FINDING], patch, guard)
    out, meta = ta.run_test_audit(
        chat, spec, {}, invs, [dict(t) for t in _WELLFORMED_TESTS],
        it.json_obj_lenient, it.ast_problems)
    assert meta["tests_changed"] == []
    assert out[0]["code"] == _WELLFORMED_TESTS[0]["code"]
    assert meta["guard_verdicts"][0]["verdict"] == "reject"

def test_authorized_numeric_option_removal_uses_evidence_not_bound():
    spec = ["retry(op, limit) retries a listed status up to retries = 3 and "
            "raises when status >= 400."]
    invs = [{"id": "I1", "statement": spec[0], "target": "pkg.mod:retry"}]
    orig = (
        "import pytest\n"
        "@pytest.mark.parametrize('row', [([429, 200], 3, [0.1], 2), ([404], 0, [], 1)])\n"
        "def test_retry(row):\n"
        "    assert row is not None\n")
    patched = (
        "import pytest\n"
        "@pytest.mark.parametrize('row', [([429, 429, 200], 3, [0.1, 0.2], 3), ([404], 0, [], 1)])\n"
        "def test_retry(row):\n"
        "    assert row is not None\n")
    finding = {
        "id": "F1", "lens": "spec_true_breaks_tests",
        "test_names": ["test_retry"],
        "spec_quote": "retries a listed status up to retries = 3",
        "counterexample": "statuses=[429, 200], retries=3 gives 2 attempts",
        "problem": "row expects 4 attempts for statuses=[429, 200]",
        "fix": "replace with [429, 429, 200]",
    }
    cand = {
        "name": "test_retry", "original_code": orig, "code": patched,
        "weakening": ta._weakening_deltas(orig, patched),
        "semantic_changes": ta._semantic_changes(orig, patched),
    }
    cand["authorized_removals"] = ta._authorized_removals(cand, [finding])
    assert cand["authorized_removals"], cand
    reasons = ta._precheck_candidate(cand, [finding], ta._spec_corpus(
        spec, {}, invs))
    assert not any("contradicts quoted bound" in r for r in reasons), reasons
