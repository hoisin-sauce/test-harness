"""Neutral tests for generic semantic-defect prompt/audit/revision guidance."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
for _p in (str(ROOT), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import invariant_tests as it  # noqa: E402
from harness.design import semantic_defect_guidance as sdg  # noqa: E402
from harness.design import test_audit as ta  # noqa: E402
from harness.invariant import prompts as inv_prompts  # noqa: E402

SPEC = [
    "combine(a, b) returns a + b for integer a and b.",
    "combine raises TypeError for non-integer inputs.",
]
CONTRACT = {
    "exports": [{
        "module": "toypkg.math", "symbol": "combine", "kind": "function",
        "signature": "combine(a, b)",
        "parameters": {"a": "int", "b": "int"},
        "returns": "int",
        "behavior": ["combine returns a + b for integer inputs"],
        "raises": ["TypeError: non-integer inputs"],
    }],
    "testability": ["pure in-memory function"],
}
INVARIANTS = [{
    "id": "I1",
    "statement": ("combine(a, b) returns a + b for integer inputs and "
                  "raises TypeError otherwise"),
    "contract_refs": ["combine"], "target": "toypkg.math:combine",
}]

ORIGINAL_CODE = (
    "from toypkg.math import combine\n"
    "def test_combine_positive():\n"
    "    assert combine(2, 3) == 5\n"
)
BUNDLE_CODE = (
    "from toypkg.math import combine\n"
    "def test_combine_positive():\n"
    "    import pytest\n"
    "    assert combine(2, 3) == 5\n"
    "    assert combine(0, 0) == 0\n"
    "    with pytest.raises(TypeError):\n"
    "        combine('a', 1)\n"
)
MINIMAL_CODE = (
    "from toypkg.math import combine\n"
    "def test_combine_positive():\n"
    "    import pytest\n"
    "    assert combine(2, 3) == 5\n"
    "    with pytest.raises(TypeError):\n"
    "        combine('a', 1)\n"
)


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


def _tests():
    return [{
        "name": "test_combine_positive",
        "kind": "positive",
        "code": ORIGINAL_CODE,
    }]


def _clean_semantic_reply():
    return {
        "findings": [],
        "tests": [{
            "test": "test_combine_positive",
            "trace_steps": ["apply documented public rule"],
            "assertions": [{
                "assertion": "combine(2, 3) == 5",
                "status": "consistent",
                "steps": ["public rule gives 2 + 3 = 5"],
                "computed": "5", "expected": "5",
            }],
        }],
    }


def _validation_finding():
    return {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_combine_positive"],
        "spec_quote": "combine raises TypeError for non-integer inputs",
        "counterexample": ("an implementation returning 0 for non-integer "
                           "inputs passes the current test"),
        "problem": "test does not assert the explicitly documented TypeError",
        "fix": "add a pytest.raises(TypeError) check for a non-integer input",
    }


def _guard_reject_reason():
    return "patch bundles an unrelated extra assertion with the valid fix"


def _guard_reject_reply():
    return {
        "verdict": "reject",
        "patches": [{
            "name": "test_combine_positive", "verdict": "reject",
            "reason": _guard_reject_reason(),
        }],
    }


def _guard_approve_reply():
    return {
        "verdict": "approve",
        "patches": [{
            "name": "test_combine_positive", "verdict": "approve",
            "reason": "minimal replacement matches the cited public rule",
            "spec_quote": "combine raises TypeError for non-integer inputs",
            "changes_behavior": True,
            "removes_existing_check": False,
            "removal_justification": "",
            "expected_derivations": [{
                "claim": "non-integer call raises TypeError",
                "steps": ["Public rule: combine raises TypeError for "
                          "non-integer inputs"],
                "computed": "TypeError",
                "matches_patch": True,
            }],
        }],
    }


def test_generation_prompts_include_generic_defect_guidance():
    for text in (inv_prompts.GENERATOR_SYS,
                 inv_prompts.BLIND_GENERATOR_SYS):
        low = text.lower()
        for phrase in (
                "pure reference helper", "secondary assertions",
                "uniqueness/deduplication", "dictionary key iteration order",
                "exact concrete types", "verbatim public clause",
                "scripted response sequence", "documented control flow",
                "configured limit", "symmetry", "permutation",
                "public signature", "documented input domain"):
            assert phrase in low, phrase
    msgs = inv_prompts.build_blind_generation_prompt(
        {"id": "I1", "statement": "combine adds two integers",
         "target": "toypkg.math:combine", "covers": ["combine"]}, 2)
    assert "scripted response sequence" in msgs[0]["content"].lower()


def test_semantic_audit_lens_and_user_message_are_folded_in():
    text = ta.SEMANTIC_CHECK_SYS.lower()
    for phrase in (
            "check every assertion", "nested inside if/loop",
            "test-local helpers", "contradict the public rule",
            "reference helper", "overgeneralized boundary",
            "unstated constraints", "uniqueness or deduplication",
            "dictionary key iteration order", "exact concrete type",
            "deduplication, sorting, filtering, normalization",
            "derived, permutation, or symmetry calls",
            "public signature's parameter name/position",
            "documented input domain", "invalid documented inputs",
            "existing finding schema", "exact verbatim public spec_quote",
            "ambiguous mark uncertain and omit the finding"):
        assert phrase in text, phrase
    msgs = ta._semantic_messages(SPEC, CONTRACT, INVARIANTS, _tests())
    assert [m["role"] for m in msgs] == ["system", "user"]
    user = msgs[1]["content"].lower()
    for phrase in (
            "nested assertions/conditions",
            "test-local reference helpers", "contradictory secondary",
            "overgeneralized boundary", "unstated constraints",
            "documented domain", "exact public quote", "uncertain",
            "omit the finding"):
        assert phrase in user, phrase
    for attr in ("SEMANTIC_LENS_INSTRUCTIONS", "SEMANTIC_USER_REMINDER"):
        assert getattr(sdg, attr)


def test_semantic_defect_guidance_is_registered_and_generic():
    import test_oracle_free_hygiene as hygiene
    from harness.design import prompt_hygiene as ph

    assert ("harness/design/semantic_defect_guidance.py"
            in hygiene.BLIND_PROMPT_MODULES)
    manifest = ph.load_vocabulary_manifest(
        ROOT / "buildchain" / "design_heldout_vocab.json")
    for rel in ("harness/design/semantic_defect_guidance.py",
                "harness/design/test_audit.py",
                "harness/invariant/prompts.py"):
        path = ROOT / rel
        for text in ph.prompt_module_strings(path):
            result = ph.find_contamination(text, manifest)
            assert result["ok"], (rel, result["hits"])
        for s in hygiene._string_constants(path):
            low = s.lower()
            for term in hygiene.FORBIDDEN_BLIND_TERMS:
                if term == "sk-":
                    assert not re.search(r"(?<![a-z0-9_])sk-", low), (
                        rel, term)
                else:
                    assert term.lower() not in low, (rel, term)
            assert not re.search(
                r"\b(?:G(?:[1-9]|1[0-4])|H(?:[1-9]|1\d|2[0-4]))\b",
                s), (rel, s[:120])


def test_scripted_semantic_finding_drives_minimal_revision():
    original = [{
        "name": "test_combine_positive", "kind": "positive",
        "code": (
            "from toypkg.math import combine\n"
            "def test_combine_positive():\n"
            "    assert combine(2, 3) == 5\n"
            "    if True:\n"
            "        assert combine(2, 3) == 0\n"
        ),
    }]
    corrected = ORIGINAL_CODE
    finding = {
        "lens": "spec_true_breaks_tests",
        "test_names": ["test_combine_positive"],
        "spec_quote": "combine(a, b) returns a + b for integer a and b",
        "counterexample": ("combine(2, 3) returns 5 while the nested "
                           "secondary assertion expects 0"),
        "problem": ("nested secondary assertion contradicts the public rule "
                    "and the reference expectation"),
        "fix": "remove the contradictory nested secondary assertion",
        "unknown_extra": {"ignore": [1, 2]},
    }
    calls = []

    def chat(messages, n_predict):
        system = messages[0]["content"]
        user = "\n".join(str(m.get("content") or "") for m in messages
                         if m.get("role") == "user")
        calls.append((system, user))
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({
                "findings": [finding],
                "tests": [{
                    "test": "test_combine_positive",
                    "trace_steps": ["evaluate both assertions"],
                    "assertions": [{
                        "assertion": "nested assert combine(2, 3) == 0",
                        "status": "contradiction",
                        "steps": ["public rule gives 5"],
                        "computed": "5", "expected": "0",
                        "spec_quote": finding["spec_quote"],
                        "counterexample": finding["counterexample"],
                        "problem": finding["problem"],
                        "fix": finding["fix"],
                        "extra_meta": {"ignored": True},
                    }],
                    "unknown_entry_meta": {"ignored": [1, 2]},
                }],
                "unknown_top_level": {"ignored": "value"},
            }), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        if "patch safety reviewer" in system:
            raise AssertionError("guard should be disabled in this test")
        return {"content": json.dumps({"patches": [{
            "name": "test_combine_positive", "code": corrected,
        }]}), "timings": {}}

    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, original,
        it.json_obj_lenient, it.ast_problems,
        guard=False, completeness=False)
    assert meta["semantic_called"] and meta["semantic_parse_ok"]
    assert meta["semantic_findings_kept"] >= 1
    assert meta["revision_called"] and meta["revision_parse_ok"]
    assert meta["tests_changed"] == ["test_combine_positive"]
    assert "== 0" not in tests[0]["code"]
    assert "assert combine(2, 3) == 5" in tests[0]["code"]
    semantic_users = [user for system, user in calls
                      if "semantic test correctness verifier" in system]
    assert semantic_users
    assert "nested assertions" in semantic_users[0].lower()
    assert len(calls) == meta["semantic_passes_run"] + 2


def test_minimal_patch_prompts_and_rejection_retry_behavior(monkeypatch):
    revision = ta.REVISION_SYS.lower()
    for phrase in (
            "keep each patch minimal", "fix only",
            "never bundle", "exact-type", "key-order",
            "uniqueness/deduplication", "extra-validation",
            "contradictory secondary", "correct or remove",
            "instead of adding another independent assertion"):
        assert phrase in revision, phrase
    guard = ta.GUARD_SYS.lower()
    for phrase in (
            "reject patches that add exact type(...) checks",
            "dictionary key-order", "uniqueness/deduplication",
            "without an explicit public clause", "valid fix bundled",
            "minimal replacement", "drops only the unjustified extra check"):
        assert phrase in guard, phrase
    assert "minimal replacement patch" in \
        sdg.RETRY_MINIMAL_INSTRUCTIONS.lower()

    def run_flow(enable_retry: bool):
        if enable_retry:
            monkeypatch.setenv(
                "DESIGN_HELDOUT_TEST_AUDIT_REJECTION_RETRY", "1")
        else:
            monkeypatch.delenv(
                "DESIGN_HELDOUT_TEST_AUDIT_REJECTION_RETRY", raising=False)
        calls = []
        guard_calls = {"n": 0}

        def chat(messages, n_predict):
            system = messages[0]["content"]
            user = "\n".join(str(m.get("content") or "") for m in messages
                             if m.get("role") == "user")
            calls.append((system, user))
            if "semantic test correctness verifier" in system:
                return {"content": json.dumps(_clean_semantic_reply()),
                        "timings": {}}
            if "adversarial test-suite auditor" in system:
                return {"content": json.dumps(
                    {"findings": [_validation_finding()]}), "timings": {}}
            if "patch safety reviewer" in system:
                guard_calls["n"] += 1
                reply = (_guard_approve_reply() if guard_calls["n"] == 2
                         else _guard_reject_reply())
                return {"content": json.dumps(reply), "timings": {}}
            if "REJECTION RETRY" in user:
                return {"content": json.dumps({"patches": [{
                    "name": "test_combine_positive", "code": MINIMAL_CODE,
                }]}), "timings": {}}
            return {"content": json.dumps({"patches": [{
                "name": "test_combine_positive", "code": BUNDLE_CODE,
            }]}), "timings": {}}

        tests, meta = ta.run_test_audit(
            chat, SPEC, CONTRACT, INVARIANTS, _tests(),
            it.json_obj_lenient, it.ast_problems)
        return tests, meta, calls, guard_calls

    tests_off, meta_off, calls_off, guards_off = run_flow(False)
    assert guards_off["n"] == 1
    assert meta_off["rejection_retry"] == {}
    assert tests_off == _tests()
    assert meta_off["guard_rejected"][0]["reason"] == _guard_reject_reason()
    assert not any("REJECTION RETRY" in user for _, user in calls_off)

    tests_on, meta_on, calls_on, guards_on = run_flow(True)
    assert guards_on["n"] == 2
    assert meta_on["rejection_retry"].get("attempted") is True
    assert meta_on["rejection_retry"].get("recovered") == [
        "test_combine_positive"]
    assert meta_on["tests_changed"] == ["test_combine_positive"]
    assert tests_on[0]["code"].strip() == MINIMAL_CODE.strip()
    assert "combine(0, 0)" not in tests_on[0]["code"]
    retry_users = [user for _, user in calls_on
                   if "REJECTION RETRY" in user]
    assert len(retry_users) == 1
    low = retry_users[0].lower()
    assert _guard_reject_reason() in retry_users[0]
    assert "minimal replacement patch" in low
    assert "unjustified extra" in low


def test_unknown_semantic_metadata_shapes_are_ignored_safely():
    reply = {
        "findings": [{
            "lens": "spec_true_breaks_tests",
            "test_names": ["test_combine_positive"],
            "spec_quote": ("combine(a, b) returns a + b for integer a and b"),
            "counterexample": ("outer implementation contradicting a nested "
                               "assertion"),
            "problem": "nested secondary assertion overgeneralizes the rule",
            "fix": "keep only the assertion derived from the public rule",
            "unknown_extra": {"nested": [1, 2, 3]},
        }],
        "tests": [
            {
                "test": "test_combine_positive",
                "trace_steps": ["trace the public rule"],
                "unknown_entry": {"shape": "ignored"},
                "assertions": [{
                    "assertion": "combine(2, 3) == 5",
                    "status": "consistent",
                    "steps": ["apply public rule"],
                    "computed": "5", "expected": "5",
                    "unknown_assertion": {"ignored": True},
                }],
            },
            "not-an-object",
            {"test": "", "assertions": "not-a-list"},
        ],
        "unknown_top_level": {"a": [1, 2], "b": {"c": 3}},
        "branch_isolation": {"unexpected": {"shape": [1, 2, 3]}},
    }

    def chat(messages, n_predict):
        system = messages[0]["content"]
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps(reply), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        if "patch safety reviewer" in system:
            raise AssertionError("guard should be disabled in this test")
        return {"content": json.dumps({"patches": [{
            "name": "test_combine_positive", "code": MINIMAL_CODE,
        }]}), "timings": {}}

    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it.json_obj_lenient, it.ast_problems,
        guard=False, completeness=False)
    assert meta["semantic_called"] and meta["semantic_parse_ok"]
    assert meta["semantic_assertions_checked"] >= 1
    assert meta["findings"] and meta["findings"][0]["test_names"] == [
        "test_combine_positive"]
    assert meta["tests_changed"] == ["test_combine_positive"]
    assert "unknown_top_level" not in json.dumps(meta["findings"])
    assert tests[0]["code"].strip() == MINIMAL_CODE.strip()


def test_generation_prompts_include_builtin_subclass_and_snapshot_guidance():
    for text in (inv_prompts.GENERATOR_SYS,
                 inv_prompts.BLIND_GENERATOR_SYS):
        low = text.lower()
        for phrase in (
                "builtin-type fake subclasses", "class mystr(str): pass",
                "__new__", "super().__init__", "copy.deepcopy",
                "preserving each container", "derive exact expected values"):
            assert phrase in low, phrase
