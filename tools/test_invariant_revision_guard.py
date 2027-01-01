"""Neutral scripted-chat tests for revision guard/precheck reliability."""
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
from harness.design import revision_guard_checks as rg  # noqa: E402
from harness.design import test_audit as ta  # noqa: E402

SPEC = [
    "triple(x) returns 3 * x for integer x.",
    "triple(x) raises ValueError for negative x.",
]
CONTRACT = {
    "exports": [{
        "module": "pkg.ops", "symbol": "triple", "kind": "function",
        "signature": "triple(x)", "parameters": {"x": "int"},
        "returns": "int", "behavior": ["triple returns three times x"],
        "raises": ["ValueError: negative x is rejected"],
    }],
    "testability": ["pure in-memory function"],
}
INVARIANTS = [{
    "id": "I1",
    "statement": "triple(x) returns 3 * x for integer x and raises "
                 "ValueError for negative x",
    "contract_refs": ["triple"], "target": "pkg.ops:triple",
}]

ORIGINAL_ROWS = (
    "import pytest\n"
    "from pkg.ops import triple\n"
    "def _reference(x):\n"
    "    return 3 * x\n"
    "@pytest.mark.parametrize('x, expected', [(1, 3)])\n"
    "def test_triple_rows(x, expected):\n"
    "    assert triple(x) == expected\n"
)
PATCH_GOOD_ROW = (
    "import pytest\n"
    "from pkg.ops import triple\n"
    "def _reference(x):\n"
    "    return 3 * x\n"
    "@pytest.mark.parametrize('x, expected', [(1, 3), (2, 6)])\n"
    "def test_triple_rows(x, expected):\n"
    "    assert triple(x) == expected\n"
)
PATCH_BAD_ROW = PATCH_GOOD_ROW.replace("(2, 6)", "(2, 7)")

ORIGINAL_HELPER_ROW = (
    "import pytest\n"
    "from pkg.ops import triple\n"
    "def _reference(x):\n"
    "    return 3 * x\n"
    "@pytest.mark.parametrize('x', [1])\n"
    "def test_triple_helper(x):\n"
    "    assert triple(x) == _reference(x)\n"
)
PATCH_HELPER_ROW = ORIGINAL_HELPER_ROW.replace("[1]", "[1, 2]")

ORIGINAL_NEGATIVE = (
    "import pytest\n"
    "from pkg.ops import triple\n"
    "@pytest.mark.parametrize('x', [-1])\n"
    "def test_triple_negative(x):\n"
    "    with pytest.raises(ValueError):\n"
    "        triple(x)\n"
)
PATCH_NEGATIVE = ORIGINAL_NEGATIVE.replace("[-1]", "[-1, -2]")


@pytest.fixture(autouse=True)
def _clean_audit_env(monkeypatch):
    for name in (
            ta.ENV_FLAG, ta.GUARD_ENV_FLAG, ta.SEMANTIC_ENV_FLAG,
            ta.COMPLETENESS_ENV_FLAG, ta.SEMANTIC_PASSES_ENV,
            ta.SEMANTIC_PASS2_ENV, ta.SELECTIVE_POLICY_ENV,
            "DESIGN_HELDOUT_TEST_AUDIT_GUARD_ROUTING",
            "DESIGN_HELDOUT_TEST_AUDIT_REJECTION_RETRY",
            "DESIGN_HELDOUT_TEST_AUDIT_PRECHECK_RETRY"):
        monkeypatch.delenv(name, raising=False)


def _tests_rows():
    return [{"name": "test_triple_rows", "kind": "positive",
             "code": ORIGINAL_ROWS}]


def _tests_helper():
    return [{"name": "test_triple_helper", "kind": "positive",
             "code": ORIGINAL_HELPER_ROW}]


def _tests_negative():
    return [{"name": "test_triple_negative", "kind": "negative",
             "code": ORIGINAL_NEGATIVE}]


def _row_finding(name="test_triple_rows", lens="spec_violating_passes_tests"):
    return {
        "lens": lens,
        "test_names": [name],
        "spec_quote": "triple(x) returns 3 * x for integer x",
        "counterexample": "implementation returns wrong values for x=2",
        "problem": "test omits a boundary row for x=2",
        "fix": "add a parametrized row for x=2 with expected 6",
    }


def _negative_finding(name="test_triple_negative"):
    return {
        "lens": "spec_violating_passes_tests",
        "test_names": [name],
        "spec_quote": "triple(x) raises ValueError for negative x",
        "counterexample": "negative input accepted without raising",
        "problem": "test omits another negative boundary row",
        "fix": "add a parametrized negative row for x=-2",
    }


def _approval(name, quote="triple(x) returns 3 * x for integer x",
              derivations=None):
    if derivations is None:
        derivations = [{
            "claim": "row (2, 6) follows the public triple rule",
            "steps": ["apply 3 * x to x=2 to obtain 6",
                      "the added row expects 6"],
            "computed": "6", "matches_patch": True,
        }]
    return {
        "name": name, "verdict": "approve",
        "reason": "public rule and local reference helper verify the patch",
        "spec_quote": quote,
        "changes_behavior": False,
        "removes_existing_check": False,
        "removal_justification": "",
        "expected_derivations": derivations,
    }


def _scripted_chat(*, findings, patches, guard_reply=None,
                   retry_patches=None, calls=None,
                   guard_calls=None):
    def chat(messages, n_predict):
        system = messages[0]["content"]
        user = "\n".join(str(m.get("content") or "") for m in messages
                         if m.get("role") == "user")
        if calls is not None:
            calls.append((system, user))
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": findings}),
                    "timings": {}}
        if "patch safety reviewer" in system:
            if guard_calls is not None:
                guard_calls.append(user)
            if guard_reply is None:
                raise AssertionError("unexpected guard call")
            return {"content": json.dumps(guard_reply), "timings": {}}
        if "REJECTION RETRY" in user and retry_patches is not None:
            return {"content": json.dumps({"patches": retry_patches}),
                    "timings": {}}
        return {"content": json.dumps({"patches": patches}), "timings": {}}
    return chat


def test_reference_helper_parametrized_row_accepted():
    finding = _row_finding()
    chat = _scripted_chat(
        findings=[finding],
        patches=[{"name": "test_triple_rows", "code": PATCH_GOOD_ROW}],
        guard_reply={"verdict": "approve",
                     "patches": [_approval("test_triple_rows")]})
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests_rows(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["guard_called"] is True
    assert meta["guard_precheck_rejected"] == []
    assert meta["tests_changed"] == ["test_triple_rows"]
    assert "(2, 6)" in out[0]["code"]
    assert meta["finding_coverage"][0]["addressed_by_guard"] is True
    assert meta["revision_unverified_findings"] == []


def test_reference_helper_assertion_row_accepted():
    finding = _row_finding(name="test_triple_helper")
    derivation = {
        "claim": "row x=2 yields 6 from the test-local reference helper",
        "steps": ["call the local reference helper with 2 to obtain 6",
                  "the assertion compares triple(2) against the helper"],
        "computed": "6", "matches_patch": True,
    }
    chat = _scripted_chat(
        findings=[finding],
        patches=[{"name": "test_triple_helper",
                  "code": PATCH_HELPER_ROW}],
        guard_reply={"verdict": "approve",
                     "patches": [_approval(
                         "test_triple_helper", derivations=[derivation])]})
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests_helper(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["guard_precheck_rejected"] == []
    assert meta["tests_changed"] == ["test_triple_helper"]
    assert "2" in out[0]["code"]


def test_wrong_reference_helper_row_rejected_deterministically():
    finding = _row_finding()
    cand = {
        "name": "test_triple_rows",
        "original_code": ORIGINAL_ROWS,
        "code": PATCH_BAD_ROW,
        "semantic_changes": ta._semantic_changes(
            ORIGINAL_ROWS, PATCH_BAD_ROW),
        "weakening": ta._weakening_deltas(ORIGINAL_ROWS, PATCH_BAD_ROW),
    }
    reasons = ta._precheck_candidate(
        cand, [dict(finding, id="F1")],
        ta._spec_corpus(SPEC, CONTRACT, INVARIANTS),
        contract=CONTRACT, invariants=INVARIANTS)
    assert any("reference helper" in reason for reason in reasons), reasons
    assert any("7" in reason for reason in reasons), reasons
    guard_calls = []
    chat = _scripted_chat(
        findings=[finding],
        patches=[{"name": "test_triple_rows", "code": PATCH_BAD_ROW}],
        guard_reply={"verdict": "approve", "patches": []},
        guard_calls=guard_calls)
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests_rows(),
        it.json_obj_lenient, it.ast_problems)
    assert guard_calls == []
    assert meta["guard_called"] is False
    assert meta["tests_changed"] == []
    assert out[0]["code"] == ORIGINAL_ROWS
    assert meta["guard_precheck_rejected"]
    assert meta["finding_coverage"][0]["addressed_by_guard"] is False


def test_explicit_documented_exception_row_accepted():
    finding = _negative_finding()
    derivation = {
        "claim": "row x=-2 raises ValueError per the quoted public clause",
        "steps": ["the public clause says negative x raises ValueError",
                  "row -2 is negative and expects ValueError"],
        "computed": "ValueError", "matches_patch": True,
    }
    chat = _scripted_chat(
        findings=[finding],
        patches=[{"name": "test_triple_negative",
                  "code": PATCH_NEGATIVE}],
        guard_reply={"verdict": "approve",
                     "patches": [_approval(
                         "test_triple_negative",
                         quote="triple(x) raises ValueError for negative x",
                         derivations=[derivation])]})
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests_negative(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["guard_precheck_rejected"] == []
    assert meta["tests_changed"] == ["test_triple_negative"]
    assert "[-1, -2]" in out[0]["code"].replace('"', "'")


def test_standalone_new_test_accepted_when_finding_requests_coverage():
    original = _tests_rows()
    finding = {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_triple_rows"],
        "spec_quote": "triple(x) raises ValueError for negative x",
        "counterexample": "negative input may pass without raising",
        "problem": "suite lacks a negative validation test",
        "fix": "add a standalone new test function for negative input",
    }
    new_name = "test_triple_negative_extra"
    code = (
        "import pytest\n"
        "from pkg.ops import triple\n"
        "@pytest.mark.parametrize('x', [-1, -2])\n"
        "def test_triple_negative_extra(x):\n"
        "    with pytest.raises(ValueError):\n"
        "        triple(x)\n"
    )
    derivations = [
        {"claim": "row -1 raises ValueError per the public clause",
         "steps": ["negative input -1 must raise ValueError",
                   "the row expects the documented exception"],
         "computed": "ValueError", "matches_patch": True},
        {"claim": "row -2 raises ValueError per the public clause",
         "steps": ["negative input -2 must raise ValueError",
                   "the row expects the documented exception"],
         "computed": "ValueError", "matches_patch": True},
        {"claim": "the added raises context expects ValueError",
         "steps": ["the quoted public clause requires ValueError for "
                   "negative input", "the patch wraps the call in raises"],
         "computed": "ValueError", "matches_patch": True},
    ]
    chat = _scripted_chat(
        findings=[finding],
        patches=[{"name": new_name, "code": code}],
        guard_reply={"verdict": "approve",
                     "patches": [_approval(
                         new_name,
                         quote="triple(x) raises ValueError for negative x",
                         derivations=derivations)]})
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, original,
        it.json_obj_lenient, it.ast_problems)
    assert meta["guard_precheck_rejected"] == []
    assert new_name in meta["tests_changed"]
    assert [t["name"] for t in out] == ["test_triple_rows", new_name]
    assert meta["finding_coverage"][0]["addressed_by_revision"] is True
    assert meta["finding_coverage"][0]["addressed_by_guard"] is True


def test_safe_subpatch_drops_invalid_added_row_keeps_valid_row():
    finding = _row_finding()
    mixed = PATCH_GOOD_ROW.replace(
        "[(1, 3), (2, 6)]", "[(1, 3), (2, 6), (2, 7)]")
    guard_calls = []
    chat = _scripted_chat(
        findings=[finding],
        patches=[{"name": "test_triple_rows", "code": mixed}],
        guard_reply={"verdict": "approve",
                     "patches": [_approval("test_triple_rows")]},
        guard_calls=guard_calls)
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests_rows(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["guard_subpatch_extracted"]
    assert meta["guard_precheck_rejected"] == []
    assert meta["tests_changed"] == ["test_triple_rows"]
    assert "2, 6" in out[0]["code"]
    assert "2, 7" not in out[0]["code"]
    assert "(1, 3)" in out[0]["code"]
    assert len(guard_calls) == 1


def test_bounded_precheck_retry_minimal_replacement(monkeypatch):
    monkeypatch.setenv("DESIGN_HELDOUT_TEST_AUDIT_REJECTION_RETRY", "1")
    monkeypatch.setenv("DESIGN_HELDOUT_TEST_AUDIT_PRECHECK_RETRY", "1")
    finding = _row_finding()
    calls = []
    guard_calls = []
    chat = _scripted_chat(
        findings=[finding],
        patches=[{"name": "test_triple_rows", "code": PATCH_BAD_ROW}],
        retry_patches=[{"name": "test_triple_rows",
                        "code": PATCH_GOOD_ROW}],
        guard_reply={"verdict": "approve",
                     "patches": [_approval("test_triple_rows")]},
        calls=calls, guard_calls=guard_calls)
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests_rows(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["rejection_retry"].get("attempted") is True
    assert meta["rejection_retry"].get("recovered") == ["test_triple_rows"]
    assert meta["tests_changed"] == ["test_triple_rows"]
    assert "2, 6" in out[0]["code"]
    retry_users = [user for _system, user in calls
                   if "REJECTION RETRY" in user]
    assert len(retry_users) == 1
    assert "reference helper" in retry_users[0]
    assert "preserve original rows and assertions verbatim" in \
        retry_users[0].lower()
    assert len(guard_calls) == 1


def test_noop_patch_not_trivial_not_addressed_and_not_changed():
    finding = _row_finding()
    noop_code = ORIGINAL_ROWS.replace(
        "    assert triple(x) == expected\n",
        "    # harmless comment only\n    assert triple(x) == expected\n")
    guard_calls = []
    chat = _scripted_chat(
        findings=[finding],
        patches=[{"name": "test_triple_rows", "code": noop_code}],
        guard_reply={"verdict": "approve", "patches": []},
        guard_calls=guard_calls)
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests_rows(),
        it.json_obj_lenient, it.ast_problems)
    assert guard_calls == []
    assert meta["guard_called"] is False
    assert meta["tests_changed"] == []
    assert out[0]["code"] == ORIGINAL_ROWS
    row = meta["finding_coverage"][0]
    assert row["addressed_by_revision"] is False
    assert row["addressed_by_guard"] is False
    assert [f["id"] for f in meta["revision_unaddressed_findings"]] == ["F1"]
    assert meta["revision_unverified_findings"] == []
    assert meta["guard_precheck_rejected"][0].get(
        "deterministic_reject_kind") == "noop"
    trivial = {
        "name": "test_triple_rows",
        "original_code": ORIGINAL_ROWS,
        "code": noop_code,
        "guard_review_path": "trivial_accept",
    }
    cov = ta._finding_coverage([dict(finding, id="F1")], [trivial])
    assert cov[0]["addressed_by_revision"] is False
    ta._mark_guard_coverage(cov, {"test_triple_rows"},
                            {"test_triple_rows"})
    assert cov[0]["addressed_by_guard"] is False


def test_guard_rejected_finding_remains_unverified():
    finding = _row_finding()
    chat = _scripted_chat(
        findings=[finding],
        patches=[{"name": "test_triple_rows", "code": PATCH_GOOD_ROW}],
        guard_reply={"verdict": "reject",
                     "patches": [{
                         "name": "test_triple_rows", "verdict": "reject",
                         "reason": "added row is not authorized by quote"}]})
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests_rows(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["tests_changed"] == []
    assert out[0]["code"] == ORIGINAL_ROWS
    row = meta["finding_coverage"][0]
    assert row["addressed_by_guard"] is False
    assert [f["id"] for f in meta["revision_unverified_findings"]] == ["F1"]
    assert meta["revision_unaddressed_findings"] == []


def test_guard_behavior_change_still_requires_full_guard():
    finding = _row_finding(name="test_triple_behavior")
    original = (
        "from pkg.ops import triple\n"
        "def test_triple_behavior():\n"
        "    result = triple(1)\n"
        "    assert result == 3\n"
    )
    changed_behavior = original.replace("triple(1)", "triple(2)")
    guard_calls = []
    guard_reply = {
        "verdict": "reject",
        "patches": [{
            "name": "test_triple_behavior", "verdict": "reject",
            "reason": "changed behavior is not authorized",
            "spec_quote": "triple(x) returns 3 * x for integer x",
            "changes_behavior": True,
            "removes_existing_check": False,
            "removal_justification": "",
            "expected_derivations": [],
        }],
    }
    chat = _scripted_chat(
        findings=[finding],
        patches=[{"name": "test_triple_behavior",
                  "code": changed_behavior}],
        guard_reply=guard_reply, guard_calls=guard_calls)
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS,
        [{"name": "test_triple_behavior", "kind": "positive",
          "code": original}],
        it.json_obj_lenient, it.ast_problems)
    assert meta["guard_called"] is True
    assert meta["guard_review_path"]["test_triple_behavior"] == "full"
    assert len(guard_calls) == 1
    assert meta["tests_changed"] == []
    assert out[0]["code"] == original


def test_derivation_structured_value_and_formatting_variants():
    def item(claim, steps, computed):
        return {"claim": claim, "steps": steps, "computed": computed,
                "matches_patch": True}

    assert ta._derivations_valid(
        [item("2+2=4", "recompute the literal rule", "4")], 1) is True
    assert ta._derivations_valid(
        [item("(2 + 2) * 3 -> 12", "recompute grouped arithmetic", "12.0")],
        1) is True
    assert ta._derivations_valid(
        [item("2 + 2 -> 5", "recompute the literal rule", "5")], 1) is False
    assert ta._derivations_valid(
        [item("row inputs 2 produce expected 6",
              "evaluate the helper at 2 and compare with 6", "6.0")],
        1, {"original_code": ORIGINAL_ROWS, "code": PATCH_GOOD_ROW,
            "semantic_changes": ta._semantic_changes(
                ORIGINAL_ROWS, PATCH_GOOD_ROW)}) is True
    assert ta._derivations_valid(
        [item("row inputs 2 produce expected 6",
              "evaluate the helper at 2 and compare with 6", "7")],
        1, {"original_code": ORIGINAL_ROWS, "code": PATCH_GOOD_ROW,
            "semantic_changes": ta._semantic_changes(
                ORIGINAL_ROWS, PATCH_GOOD_ROW)}) is False


def test_quoted_public_rule_conflicting_row_rejected():
    original = (
        "import pytest\n"
        "from pkg.ops import triple\n"
        "@pytest.mark.parametrize('x, expected', [(1, 3)])\n"
        "def test_rule_row(x, expected):\n"
        "    assert triple(x) == expected\n"
    )
    patched = original.replace("[(1, 3)]", "[(1, 3), (2, 7)]")
    finding = _row_finding(name="test_rule_row")
    cand = {
        "name": "test_rule_row", "original_code": original, "code": patched,
        "semantic_changes": ta._semantic_changes(original, patched),
        "weakening": ta._weakening_deltas(original, patched),
    }
    reasons = ta._precheck_candidate(
        cand, [dict(finding, id="F1")],
        ta._spec_corpus(SPEC, CONTRACT, INVARIANTS),
        contract=CONTRACT, invariants=INVARIANTS)
    assert any("quoted public rule" in reason for reason in reasons), reasons
    assert any("yields 6" in reason for reason in reasons), reasons


def test_safe_subpatch_drops_conflicting_added_assertion():
    finding = _row_finding()
    mixed = (
        "import pytest\n"
        "from pkg.ops import triple\n"
        "def _reference(x):\n"
        "    return 3 * x\n"
        "@pytest.mark.parametrize('x, expected', [(1, 3), (2, 6)])\n"
        "def test_triple_rows(x, expected):\n"
        "    assert triple(x) == expected\n"
        "    assert triple(2) == 7\n"
    )
    chat = _scripted_chat(
        findings=[finding],
        patches=[{"name": "test_triple_rows", "code": mixed}],
        guard_reply={"verdict": "approve",
                     "patches": [_approval("test_triple_rows")]})
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests_rows(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["guard_subpatch_extracted"]
    assert meta["guard_precheck_rejected"] == []
    assert "2, 6" in out[0]["code"]
    assert "triple(2) == 7" not in out[0]["code"]
    assert meta["finding_coverage"][0]["addressed_by_guard"] is True


def test_precheck_retry_gate_accepts_precheck_env_only(monkeypatch):
    monkeypatch.setenv("DESIGN_HELDOUT_TEST_AUDIT_PRECHECK_RETRY", "1")
    finding = _row_finding()
    guard_calls = []
    chat = _scripted_chat(
        findings=[finding],
        patches=[{"name": "test_triple_rows", "code": PATCH_BAD_ROW}],
        retry_patches=[{"name": "test_triple_rows",
                        "code": PATCH_GOOD_ROW}],
        guard_reply={"verdict": "approve",
                     "patches": [_approval("test_triple_rows")]},
        guard_calls=guard_calls)
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests_rows(),
        it.json_obj_lenient, it.ast_problems)
    assert meta["rejection_retry"].get("attempted") is True
    assert meta["tests_changed"] == ["test_triple_rows"]
    assert "2, 6" in out[0]["code"]
    assert len(guard_calls) == 1


def test_revision_prompt_requires_preserving_rows_and_appending():
    text = ta.REVISION_SYS.lower()
    for phrase in (
            "preserve every existing test function, parametrize row, and "
            "assertion verbatim",
            "append new rows",
            "standalone new test function",
            "instead of rewriting the whole function"):
        assert phrase in text, phrase
    assert "preserve original rows and assertions verbatim" in \
        rg.RETRY_APPEND_INSTRUCTIONS.lower()
