"""Neutral synthetic CPU tests for generic audit speedup policies."""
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
from harness.design import audit_guard_helpers as gh  # noqa: E402
from harness.design import audit_speedups as sp  # noqa: E402
from harness.design import test_audit as ta  # noqa: E402

SPEC = [
    "f(x) returns x + 1 for integer x.",
    "f(x) raises TypeError for non-integer x.",
]
CONTRACT = {
    "exports": [{
        "module": "pkg.ops", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "int"}, "returns": "int",
        "behavior": ["f returns x + 1 for integer x"],
        "raises": ["TypeError: x must be an integer"],
    }],
    "testability": ["pure in-memory function"],
}
INVARIANTS = [{
    "id": "I1", "statement": "f(x) returns x + 1 for integer x",
    "contract_refs": ["f"], "target": "pkg.ops:f",
}]


@pytest.fixture(autouse=True)
def _clean_audit_env(monkeypatch):
    for name in (
            ta.ENV_FLAG, ta.GUARD_ENV_FLAG, ta.SEMANTIC_ENV_FLAG,
            ta.COMPLETENESS_ENV_FLAG, ta.SEMANTIC_PASSES_ENV,
            ta.SEMANTIC_PASS2_ENV, ta.SELECTIVE_POLICY_ENV,
            sp.PASS2_TARGETED_ENV, gh.ADDITIVE_GUARD_BUDGET_ENV,
            "DESIGN_HELDOUT_TEST_AUDIT_GUARD_ROUTING",
            "DESIGN_HELDOUT_TEST_AUDIT_REJECTION_RETRY",
            "DESIGN_HELDOUT_TEST_AUDIT_PRECHECK_RETRY"):
        monkeypatch.delenv(name, raising=False)


def _base_tests():
    return [
        {
            "name": "test_f_one", "kind": "positive",
            "code": ("from pkg.ops import f\n"
                     "def test_f_one():\n"
                     "    assert f(1) == 2\n"),
        },
        {
            "name": "test_f_two", "kind": "positive",
            "code": ("from pkg.ops import f\n"
                     "def test_f_two():\n"
                     "    assert f(2) == 3\n"),
        },
    ]


def _clean_semantic_reply(tests=None):
    tests = tests or _base_tests()
    return {
        "findings": [],
        "tests": [{
            "test": t["name"],
            "trace_steps": ["compute documented result"],
            "assertions": [{
                "assertion": "documented result matches",
                "status": "consistent",
                "steps": ["apply documented rule"],
                "computed": "documented", "expected": "documented",
            }],
        } for t in tests],
    }


def _scripted_chat(semantic_replies, calls=None, *, audit_reply=None,
                   revision_patches=None, guard_reply=None):
    replies = iter(list(semantic_replies))

    def chat(messages, n_predict):
        system = messages[0]["content"]
        if calls is not None:
            calls.append(system)
        if "semantic test correctness verifier" in system:
            reply = next(replies, _clean_semantic_reply())
            if isinstance(reply, str):
                return {"content": reply, "timings": {}}
            return {"content": json.dumps(reply), "timings": {}}
        if "adversarial test-suite auditor" in system:
            payload = audit_reply if audit_reply is not None \
                else {"findings": []}
            return {"content": json.dumps(payload), "timings": {}}
        if "patch safety reviewer" in system:
            if guard_reply is None:
                raise AssertionError("unexpected guard call")
            if isinstance(guard_reply, Exception):
                raise guard_reply
            return {"content": json.dumps(guard_reply), "timings": {}}
        payload = {"patches": list(revision_patches or [])}
        return {"content": json.dumps(payload), "timings": {}}

    return chat


def _semantic_calls(calls):
    return sum(1 for c in calls
               if "semantic test correctness verifier" in c)


def test_adaptive_pass2_skips_clean_fully_verified_pass1():
    calls = []
    chat = _scripted_chat([_clean_semantic_reply()], calls)
    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _base_tests(),
        it.json_obj_lenient, it.ast_problems,
        guard=False, completeness=False)
    assert _semantic_calls(calls) == 1
    assert meta["semantic_passes_run"] == 1
    assert meta["semantic_pass2_mode"] == "adaptive_v2"
    assert meta["semantic_pass2_decision"] == "skip"
    assert meta["semantic_pass2_skip_reason"] == "clean_pass1"
    assert meta["semantic_pass2_trigger_detail"]["assertions_checked"] == 2
    assert meta["semantic_pass2_trigger_detail"]["triggers"] == []
    assert meta["semantic_assertions_checked"] == 2
    assert meta["semantic_assertions_expected"] == 2
    assert meta["semantic_unverified_tests"] == []
    assert meta["semantic_parse_ok"] is True
    assert len(meta["semantic_pass_details"]) == 1
    detail = meta["semantic_pass_details"][0]
    assert detail["parse_ok"] is True
    assert detail["findings"] == 0
    assert detail["assertions_checked"] == 2
    assert detail["assertions_expected"] == 2


def _contradiction_reply():
    reply = _clean_semantic_reply()
    reply["tests"][0]["assertions"] = [{
        "assertion": "f(1) == 3",
        "status": "contradiction",
        "steps": ["f(1) returns 2"],
        "computed": "2", "expected": "3",
        "spec_quote": "f(x) returns x + 1 for integer x.",
        "counterexample": "f(1) returns 2 but the assertion expects 3",
        "problem": "assertion contradicts the public rule",
        "fix": "assert f(1) == 2",
    }]
    return reply


def test_adaptive_pass2_runs_on_contradiction_coverage_gap_and_parse_error():
    cases = [
        ("contradiction", _contradiction_reply()),
        ("coverage_gap", {
            "findings": [],
            "tests": _clean_semantic_reply()["tests"][:1],
        }),
        ("parse_failure", "not valid json"),
    ]
    for expected_trigger, pass1_reply in cases:
        calls = []
        chat = _scripted_chat(
            [pass1_reply, _clean_semantic_reply()], calls)
        _, meta = ta.run_test_audit(
            chat, SPEC, CONTRACT, INVARIANTS, _base_tests(),
            it.json_obj_lenient, it.ast_problems,
            guard=False, completeness=False)
        assert _semantic_calls(calls) == 2, expected_trigger
        assert meta["semantic_passes_run"] == 2, expected_trigger
        assert meta["semantic_pass2_decision"] == "run", expected_trigger
        assert expected_trigger in meta["semantic_pass2_triggers"], \
            (expected_trigger, meta["semantic_pass2_triggers"])
        assert meta["semantic_pass2_skip_reason"] == ""
        assert len(meta["semantic_pass_details"]) == 2


def test_semantic_pass2_always_never_and_fixed_count_behavior(monkeypatch):
    calls = []
    monkeypatch.setenv(ta.SEMANTIC_PASS2_ENV, "always")
    chat = _scripted_chat(
        [_clean_semantic_reply(), _clean_semantic_reply()], calls)
    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _base_tests(),
        it.json_obj_lenient, it.ast_problems,
        guard=False, completeness=False)
    assert _semantic_calls(calls) == 2
    assert meta["semantic_passes_run"] == 2
    assert meta["semantic_pass2_mode"] == "always"
    assert meta["semantic_pass2_decision"] == "run"

    monkeypatch.setenv(ta.SEMANTIC_PASS2_ENV, "never")
    calls = []
    chat = _scripted_chat(
        [_clean_semantic_reply(), _clean_semantic_reply()], calls)
    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _base_tests(),
        it.json_obj_lenient, it.ast_problems,
        guard=False, completeness=False)
    assert _semantic_calls(calls) == 1
    assert meta["semantic_passes_run"] == 1
    assert meta["semantic_pass2_mode"] == "never"
    assert meta["semantic_pass2_decision"] == "skip"
    assert meta["semantic_pass2_skip_reason"] == "policy_never"

    monkeypatch.delenv(ta.SEMANTIC_PASS2_ENV, raising=False)
    monkeypatch.setenv(ta.SEMANTIC_PASSES_ENV, "1")
    calls = []
    chat = _scripted_chat([_clean_semantic_reply()], calls)
    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _base_tests(),
        it.json_obj_lenient, it.ast_problems,
        guard=False, completeness=False)
    assert _semantic_calls(calls) == 1
    assert meta["semantic_passes_configured"] == 1
    assert meta["semantic_passes_run"] == 1
    assert meta["semantic_pass2_mode"] == "fixed"
    assert meta["semantic_pass2_skip_reason"] == "configured_pass_count_1"

    monkeypatch.setenv(ta.SEMANTIC_PASSES_ENV, "3")
    calls = []
    chat = _scripted_chat(
        [_clean_semantic_reply(), _clean_semantic_reply(),
         _clean_semantic_reply()], calls)
    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _base_tests(),
        it.json_obj_lenient, it.ast_problems,
        guard=False, completeness=False)
    assert _semantic_calls(calls) == 3
    assert meta["semantic_passes_run"] == 3
    assert meta["semantic_pass2_mode"] == "fixed"
    assert meta["semantic_pass2_decision"] == "run"


def _relational_suite(n=1, *, parametrized=False):
    tests = []
    for i in range(n):
        if parametrized:
            code = (
                "import pytest\n"
                "from pkg.ops import f\n"
                "@pytest.mark.parametrize('x', [1, 2, 3])\n"
                "def test_matrix(x):\n"
                "    assert f(x) > x\n"
            )
            name = "test_matrix"
        else:
            code = (
                "from pkg.ops import f\n"
                f"def test_case_{i}():\n"
                "    assert f(1) > 1\n"
            )
            name = f"test_case_{i}"
        tests.append({"name": name, "kind": "positive", "code": code})
    return tests


def _plain_contract():
    return {
        "exports": [{
            "module": "pkg.ops", "symbol": "f", "signature": "f(x)",
            "behavior": ["f returns a transformed output"],
        }],
    }


def test_selective_tiered_rejects_standalone_broad_signals():
    spec = ["f computes an output for each input."]
    contract = _plain_contract()
    invs = [{"id": "I1", "statement": "f computes an output",
             "target": "pkg.ops:f"}]
    param_suite = _relational_suite(1, parametrized=True)
    analysis = sp.analyze_selective_reasons(
        spec, contract, invs, param_suite, {})
    assert "parametrized_cases" in analysis["computed_reasons"]
    assert analysis["selected"] is False
    assert ta.selective_reasons(spec, contract, invs, param_suite) == []

    broad_suite = _relational_suite(3)
    analysis2 = sp.analyze_selective_reasons(
        spec, contract, invs, broad_suite, {})
    assert "multi_test_suite" in analysis2["computed_reasons"]
    assert analysis2["selected"] is False
    assert ta.selective_reasons(spec, contract, invs, broad_suite) == []

    ordered_spec = ["f computes a sorted output for each input."]
    reasons = ta.selective_reasons(
        ordered_spec, contract, invs, broad_suite)
    assert "multi_test_suite" in reasons
    assert "ordering_semantics" in reasons


def test_selective_high_precision_and_legacy_and_mode_controls(monkeypatch):
    contract = {
        "exports": [{
            "module": "pkg.ops", "symbol": "scale",
            "signature": "scale(x)", "formula": "2 * x",
        }],
    }
    spec = ["scale computes twice its input."]
    invs = [{"id": "I1", "statement": "scale computes twice its input",
             "target": "pkg.ops:scale"}]
    tests = [{
        "name": "test_scale", "kind": "positive",
        "code": ("from pkg.ops import scale\n"
                 "def test_scale():\n"
                 "    assert scale(3) == 6\n"),
    }]
    reasons = ta.selective_reasons(spec, contract, invs, tests, {})
    assert reasons == ["literal_with_public_formula"]

    param_spec = ["f computes an output for each input."]
    param_invs = [{"id": "I1", "statement": "f computes an output",
                   "target": "pkg.ops:f"}]
    param_suite = _relational_suite(1, parametrized=True)
    monkeypatch.setenv(ta.SELECTIVE_POLICY_ENV, "legacy")
    legacy = ta.selective_reasons(
        param_spec, _plain_contract(), param_invs, param_suite)
    assert "parametrized_cases" in legacy

    monkeypatch.setenv(ta.SELECTIVE_POLICY_ENV, "tiered")
    assert ta.selective_reasons(
        param_spec, _plain_contract(), param_invs, param_suite) == []

    monkeypatch.setenv(ta.ENV_FLAG, "always")
    assert ta.mode() == "always"
    monkeypatch.setenv(ta.ENV_FLAG, "0")
    assert ta.mode() == "off" and ta.enabled() is False


def _guard_test():
    return [{
        "name": "test_alpha", "kind": "positive",
        "code": ("from pkg.ops import f\n\n\n"
                 "def test_alpha():\n"
                 "    result = f(1)\n"
                 "    assert result == 2\n"),
    }]


def _finding():
    return {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_alpha"],
        "spec_quote": "f(x) returns x + 1 for integer x.",
        "counterexample": "f(0) returns 1 but the test never checks zero",
        "problem": "test omits the documented zero case",
        "fix": "add an assertion for the zero case",
    }


def _guard_chat(patched_code, calls, *, guard_reply=None):
    def chat(messages, n_predict):
        system = messages[0]["content"]
        calls.append(system)
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": [_finding()]}),
                    "timings": {}}
        if "patch safety reviewer" in system:
            if guard_reply is None:
                raise AssertionError("guard unexpectedly invoked")
            return {"content": json.dumps(guard_reply), "timings": {}}
        return {"content": json.dumps({"patches": [{
            "name": "test_alpha", "code": patched_code}]}), "timings": {}}
    return chat


def test_noop_comment_only_patch_rejected_without_guard_call():
    original = _guard_test()[0]["code"]
    patched = ("from pkg.ops import f\n\n\n"
               "def test_alpha():\n"
               "    # formatting/comment-only clarification\n"
               "    result = f(1)\n"
               "    assert result == 2\n")
    calls = []
    chat = _guard_chat(patched, calls)
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _guard_test(),
        it.json_obj_lenient, it.ast_problems,
        semantic=False, completeness=False)
    assert meta["guard_called"] is False
    assert out[0]["code"] == original
    assert meta["tests_changed"] == []
    assert meta["guard_review_path"]["test_alpha"] == "deterministic_reject"
    assert meta["guard_review_paths"][0]["guard_review_path"] == \
        "deterministic_reject"
    assert meta["guard_precheck_rejected"][0]["deterministic_reject_kind"] \
        == "noop"
    assert "no-op" in meta["guard_precheck_rejected"][0]["reason"]
    assert not any("patch safety reviewer" in c for c in calls)


def test_duplicate_candidate_patch_rejected_without_second_guard_call(
        monkeypatch):
    original = _guard_test()[0]["code"]
    patched = ("from pkg.ops import f\n\n\n"
               "def test_alpha():\n"
               "    result = f(2)\n"
               "    assert result == 2\n")
    monkeypatch.setenv("DESIGN_HELDOUT_TEST_AUDIT_REJECTION_RETRY", "1")
    calls = []
    guard_calls = {"n": 0}

    def chat(messages, n_predict):
        system = messages[0]["content"]
        calls.append(system)
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": [_finding()]}),
                    "timings": {}}
        if "patch safety reviewer" in system:
            guard_calls["n"] += 1
            if guard_calls["n"] > 1:
                raise AssertionError("duplicate patch reached guard")
            return {"content": json.dumps({
                "verdict": "reject",
                "patches": [{
                    "name": "test_alpha", "verdict": "reject",
                    "reason": "changed expectation is not authorized",
                    "spec_quote": "f(x) returns x + 1 for integer x.",
                    "changes_behavior": True,
                    "removes_existing_check": False,
                    "expected_derivations": [],
                }]}), "timings": {}}
        return {"content": json.dumps({"patches": [{
            "name": "test_alpha", "code": patched}]}), "timings": {}}

    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _guard_test(),
        it.json_obj_lenient, it.ast_problems,
        semantic=False, completeness=False)
    assert guard_calls["n"] == 1
    assert out[0]["code"] == original
    retry = meta["rejection_retry"]["precheck_rejected"]
    assert retry and retry[0]["deterministic_reject_kind"] == "duplicate"
    assert "duplicate" in retry[0]["reason"]


def test_behavior_change_still_requires_full_guard():
    patched = ("from pkg.ops import f\n\n\n"
               "def test_alpha():\n"
               "    result = f(2)\n"
               "    assert result == 2\n")
    calls = []
    guard_reply = {
        "verdict": "reject",
        "patches": [{
            "name": "test_alpha", "verdict": "reject",
            "reason": "changed expectation is not publicly authorized",
            "spec_quote": "f(x) returns x + 1 for integer x.",
            "changes_behavior": True,
            "removes_existing_check": False,
            "expected_derivations": [],
        }],
    }
    chat = _guard_chat(patched, calls, guard_reply=guard_reply)
    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _guard_test(),
        it.json_obj_lenient, it.ast_problems,
        semantic=False, completeness=False)
    assert meta["guard_called"] is True
    assert meta["guard_review_path"]["test_alpha"] == "full"
    assert any("patch safety reviewer" in c for c in calls)
    assert out == _guard_test()


def test_derivation_addition_still_requires_full_guard():
    patched = ("from pkg.ops import f\n\n\n"
               "def test_alpha():\n"
               "    result = f(1)\n"
               "    assert result == 2\n"
               "    assert f(0) == 1\n")
    calls = []
    guard_reply = {
        "verdict": "reject",
        "patches": [{
            "name": "test_alpha", "verdict": "reject",
            "reason": "approval lacks required expected_derivations",
            "spec_quote": "f(x) returns x + 1 for integer x.",
            "changes_behavior": True,
            "removes_existing_check": False,
            "expected_derivations": [],
        }],
    }
    chat = _guard_chat(patched, calls, guard_reply=guard_reply)
    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _guard_test(),
        it.json_obj_lenient, it.ast_problems,
        semantic=False, completeness=False)
    assert meta["guard_called"] is True
    assert meta["guard_review_path"]["test_alpha"] == "full"


def test_authorized_removal_still_requires_full_guard():
    orig = ("from pkg.ops import f\n\n\n"
            "def test_alpha():\n"
            "    result = f(1)\n"
            "    assert result == 2\n"
            "    assert f(1) == 3\n")
    removal = {
        "lens": "spec_true_breaks_tests",
        "test_names": ["test_alpha"],
        "spec_quote": "f(x) returns x + 1 for integer x.",
        "counterexample": "f(1) returns 2 but assert f(1) == 3 expects 3",
        "problem": "assert f(1) == 3 contradicts the public rule",
        "fix": "remove the contradicted assertion",
    }
    patched = ("from pkg.ops import f\n\n\n"
               "def test_alpha():\n"
               "    result = f(1)\n"
               "    assert result == 2\n")
    calls = []

    def chat(messages, n_predict):
        system = messages[0]["content"]
        calls.append(system)
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": [removal]}),
                    "timings": {}}
        if "patch safety reviewer" in system:
            return {"content": json.dumps({
                "verdict": "reject", "patches": [{
                    "name": "test_alpha", "verdict": "reject",
                    "reason": "public contract does not support the edit",
                    "spec_quote": "f(x) returns x + 1 for integer x.",
                    "changes_behavior": True,
                    "removes_existing_check": True,
                    "removal_justification": "",
                    "expected_derivations": [],
                }]}), "timings": {}}
        return {"content": json.dumps({"patches": [{
            "name": "test_alpha", "code": patched}]}), "timings": {}}

    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS,
        [{"name": "test_alpha", "kind": "positive", "code": orig}],
        it.json_obj_lenient, it.ast_problems,
        semantic=False, completeness=False)
    assert meta["guard_precheck_rejected"] == []
    assert meta["guard_called"] is True
    assert meta["guard_review_path"]["test_alpha"] == "full"
    assert out[0]["code"] == orig


def test_deterministic_precheck_reject_records_route():
    orig = ("from pkg.ops import f\n\n\n"
            "def test_alpha():\n"
            "    result = f(1)\n"
            "    assert result == 2\n"
            "    assert f(1) == 3\n")
    patched = ("from pkg.ops import f\n\n\n"
               "def test_alpha():\n"
               "    result = f(1)\n"
               "    assert result == 2\n")
    calls = []
    finding = {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_alpha"],
        "spec_quote": "f(x) returns x + 1 for integer x.",
        "counterexample": "f(0) returns 1 but the test never checks zero",
        "problem": "test omits the documented zero case",
        "fix": "add an assertion for the zero case",
    }

    def chat(messages, n_predict):
        system = messages[0]["content"]
        calls.append(system)
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": [finding]}),
                    "timings": {}}
        if "patch safety reviewer" in system:
            raise AssertionError("guard should not be called after precheck")
        return {"content": json.dumps({"patches": [{
            "name": "test_alpha", "code": patched}]}), "timings": {}}

    out, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS,
        [{"name": "test_alpha", "kind": "positive", "code": orig}],
        it.json_obj_lenient, it.ast_problems,
        semantic=False, completeness=False)
    assert meta["guard_called"] is False
    assert meta["guard_review_path"]["test_alpha"] == "deterministic_reject"
    assert meta["guard_precheck_rejected"]
    assert out[0]["code"] == orig


def test_guard_route_helper_fails_closed_on_unknown_metadata():
    candidate = {
        "name": "test_x",
        "original_code": "def test_x():\n    assert 1 == 1\n",
        "code": "def test_x():\n    # comment\n    assert 1 == 1\n",
    }
    assert sp.guard_review_route(candidate) == "full"
    candidate["semantic_changes"] = {
        "added_assertion_count": 0, "added_parametrize_count": 0,
        "added_raises_count": 0, "total_additions": 0,
        "requires_derivation": False,
    }
    candidate["weakening"] = {
        "removed_assertion_count": 0, "removed_raises_count": 0,
        "removed_parametrize_count": 0,
        "removed_test_function_count": 0, "removed_count": 0,
    }
    assert sp.guard_review_route(candidate) == "trivial_accept"
    candidate["authorized_removals"] = [{"kind": "assertion"}]
    assert sp.guard_review_route(candidate) == "full"
    candidate["authorized_removals"] = []
    candidate["code"] = "def test_x():\n    assert 2 == 2\n"
    assert sp.guard_review_route(candidate) == "full"


def _trivial_guard_candidate():
    return {
        "name": "test_x",
        "original_code": "def test_x():\n    assert 1 == 1\n",
        "code": "def test_x():\n    # comment\n    assert 1 == 1\n",
        "semantic_changes": {
            "added_assertion_count": 0, "added_parametrize_count": 0,
            "added_raises_count": 0, "total_additions": 0,
            "requires_derivation": False,
        },
        "weakening": {
            "removed_assertion_count": 0, "removed_raises_count": 0,
            "removed_parametrize_count": 0,
            "removed_test_function_count": 0, "removed_count": 0,
        },
    }


def test_guard_review_route_fails_closed_on_malformed_counts_and_ast_errors(
        monkeypatch):
    assert sp.guard_review_route(_trivial_guard_candidate()) == \
        "trivial_accept"
    for section, key, bad in (
            ("semantic_changes", "added_assertion_count", "bad"),
            ("semantic_changes", "total_additions", None),
            ("semantic_changes", "added_raises_count", float("inf")),
            ("weakening", "removed_count", [1]),
            ("weakening", "removed_assertion_count", "1.5"),
    ):
        candidate = _trivial_guard_candidate()
        candidate[section][key] = bad
        assert sp.guard_review_route(candidate) == "full", (key, bad)
    for target_name, exc_type in (("parse", RecursionError),
                                  ("parse", MemoryError),
                                  ("parse", ValueError),
                                  ("dump", RecursionError),
                                  ("dump", MemoryError)):
        candidate = _trivial_guard_candidate()

        def boom(*_args, _exc=exc_type, **_kwargs):
            raise _exc("boom")

        with monkeypatch.context() as mp:
            mp.setattr(sp.ast, target_name, boom)
            assert sp.guard_review_route(candidate) == "full", (
                target_name, exc_type)


def test_evaluate_pass_coverage_treats_missing_empty_unknown_statuses_unresolved():
    inventory = {"test_a": 1}
    for rec in (
            {"assertions": 1},
            {"assertions": 1, "statuses": []},
            {"assertions": 1, "statuses": [""]},
            {"assertions": 1, "statuses": ["mystery"]},
            {"assertions": 1, "statuses": ["uncertain"]},
    ):
        cov = sp.evaluate_pass_coverage({"test_a": rec}, inventory,
                                        ["test_a"])
        assert "test_a" in cov["unresolved_high_risk"], rec
        assert "test_a" in cov["unverified_tests"], rec
    non_high = sp.evaluate_pass_coverage(
        {"test_a": {"assertions": 1, "statuses": []}}, inventory)
    assert non_high["unverified_tests"] == ["test_a"]
    clean = sp.evaluate_pass_coverage(
        {"test_a": {"assertions": 1, "statuses": ["consistent"]}},
        inventory, ["test_a"])
    assert clean["unverified_tests"] == []
    assert clean["unresolved_high_risk"] == []


def test_test_name_aliases_includes_class_based_test_methods():
    tests = [{
        "name": "test_module",
        "code": ("from pkg.mod import f\n"
                 "def test_top():\n    assert f(1) == 1\n"
                 "class TestGroup:\n"
                 "    def test_method(self):\n        assert f(2) == 2\n"
                 "    def helper(self):\n        return 1\n"),
    }]
    aliases = sp.test_name_aliases(tests)
    assert aliases["test_module"] == "test_module"
    assert aliases["test_top"] == "test_module"
    assert aliases["test_method"] == "test_module"
    assert "helper" not in aliases


def _status_noise_reply():
    reply = _clean_semantic_reply()
    reply["tests"][0]["assertions"][0]["status"] = "mystery"
    return reply


def test_adaptive_v2_skips_complete_coverage_with_status_noise(monkeypatch):
    calls = []
    chat = _scripted_chat(
        [_status_noise_reply(), _clean_semantic_reply()], calls)
    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _base_tests(),
        it.json_obj_lenient, it.ast_problems,
        guard=False, completeness=False)
    assert _semantic_calls(calls) == 1
    assert meta["semantic_passes_run"] == 1
    assert meta["semantic_pass2_mode"] == "adaptive_v2"
    assert meta["semantic_pass2_decision"] == "skip"
    assert meta["semantic_pass2_triggers"] == []
    detail = meta["semantic_pass2_trigger_detail"]
    assert detail["assertion_count_gaps"] == []
    assert detail["status_noise_tests"] == ["test_f_one"]
    assert detail["status_noise_only"] is True

    monkeypatch.setenv(ta.SEMANTIC_PASS2_ENV, "adaptive")
    calls = []
    chat = _scripted_chat(
        [_status_noise_reply(), _clean_semantic_reply()], calls)
    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _base_tests(),
        it.json_obj_lenient, it.ast_problems,
        guard=False, completeness=False)
    assert _semantic_calls(calls) == 2
    assert meta["semantic_pass2_mode"] == "adaptive"
    assert meta["semantic_pass2_decision"] == "run"
    assert "coverage_gap" in meta["semantic_pass2_triggers"]


def test_adaptive_v2_targeted_pass2_sends_only_unverified_tests(monkeypatch):
    monkeypatch.setenv(sp.PASS2_TARGETED_ENV, "1")
    pass1 = {"findings": [], "tests": _clean_semantic_reply()["tests"][:1]}
    pass2 = {"findings": [], "tests": [_clean_semantic_reply()["tests"][1]]}
    user_messages = []

    def chat(messages, n_predict):
        system = messages[0]["content"]
        if "semantic test correctness verifier" in system:
            user_messages.append(messages[1]["content"])
            reply = pass1 if len(user_messages) == 1 else pass2
            return {"content": json.dumps(reply), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        raise AssertionError("unexpected model call")

    _, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _base_tests(),
        it.json_obj_lenient, it.ast_problems,
        guard=False, completeness=False)
    assert len(user_messages) == 2
    assert "test_f_one" in user_messages[0]
    assert "test_f_two" in user_messages[0]
    assert "test_f_two" in user_messages[1]
    assert "test_f_one" not in user_messages[1]
    assert meta["semantic_pass2_targeted"] is True
    assert meta["semantic_pass2_targeted_tests"] == ["test_f_two"]
    assert meta["semantic_passes_run"] == 2


def test_precheck_candidate_caches_original_blockers(monkeypatch):
    calls = []

    def blocker_fn(code, contract, invariants):
        calls.append(code)
        return {("rule", "message")} if "assert" in code else set()

    monkeypatch.setattr(ta, "_validation_blocker_set", blocker_fn)
    cache = {}
    orig = "def test_alpha():\n    assert f(1) == 2\n"
    cand = {
        "name": "test_alpha", "original_code": orig,
        "code": "def test_alpha():\n    assert f(1) == 2\n    assert f(2) == 3\n",
        "semantic_changes": {}, "weakening": {},
    }
    findings = []
    ta._precheck_candidate(
        cand, findings, "", contract=CONTRACT, invariants=INVARIANTS,
        blocker_cache=cache)
    ta._precheck_candidate(
        cand, findings, "", contract=CONTRACT, invariants=INVARIANTS,
        blocker_cache=cache)
    assert calls.count(orig) == 1
    assert len(calls) == 3


def test_guard_payload_filters_unrelated_findings_and_is_compact():
    relevant = _finding()
    unrelated = dict(_finding(), test_names=["test_other"],
                     spec_quote="unrelated public quote")
    cand = {
        "name": "test_alpha", "code": "def test_alpha():\n    pass\n",
        "original_code": "def test_alpha():\n    pass\n",
        "finding_ids": ["F1"], "weakening": {},
        "authorized_removals": [], "semantic_changes": {},
    }
    payload_text = gh.guard_payload_json([relevant, unrelated], [cand])
    payload = json.loads(payload_text)
    assert [f["test_names"] for f in payload["findings"]] == [
        ["test_alpha"]]
    assert ": " not in payload_text
    assert ", " not in payload_text
    msgs = ta._guard_messages(SPEC, CONTRACT, INVARIANTS,
                              [relevant, unrelated], [cand])
    user = msgs[1]["content"]
    assert "test_other" not in user
    assert payload_text in user


def test_guard_additive_reasoning_budget_is_env_gated_and_conservative(
        monkeypatch):
    additive = {
        "name": "test_alpha",
        "semantic_changes": {
            "added_assertion_count": 1, "total_additions": 1,
        },
        "weakening": {"removed_count": 0},
        "authorized_removals": [],
    }
    removal = dict(additive, weakening={"removed_count": 1})
    assert gh.guard_call_budget([additive], 2048, env={}) == 2048
    env = {gh.ADDITIVE_GUARD_BUDGET_ENV: "512"}
    assert gh.guard_call_budget([additive], 2048, env=env) == 512
    assert gh.guard_call_budget([removal], 2048, env=env) == 2048
    assert gh.guard_call_budget([], 2048, env=env) == 2048
    assert gh.guard_call_budget(
        [additive], 2048, env={gh.ADDITIVE_GUARD_BUDGET_ENV: "bad"}) == 2048


def test_evaluate_pass_coverage_separates_count_gaps_from_status_noise():
    inventory = {"test_a": 1, "test_b": 2}
    cov = sp.evaluate_pass_coverage({
        "test_a": {"assertions": 1, "statuses": ["mystery"]},
        "test_b": {"assertions": 1, "statuses": ["consistent"]},
    }, inventory)
    assert cov["assertion_count_gaps"] == ["test_b"]
    assert cov["status_noise_tests"] == ["test_a"]
    assert cov["unverified_tests"] == ["test_a", "test_b"]
    assert cov["assertions_checked"] == 2
    assert cov["assertions_expected"] == 3


def test_deterministic_rejection_helper_handles_noop_and_duplicate():
    original = "def test_a():\n    assert 1 == 1\n"
    noop = "def test_a():\n    # comment\n    assert 1 == 1\n"
    seen = set()
    assert gh.deterministic_rejection(
        {"original_code": original, "code": noop}, seen) == (
            "noop",
            "noop/no-op patch: normalized AST equals original test code")
    first = {"name": "test_a", "original_code": original,
             "code": "def test_a():\n    assert 2 == 2\n"}
    second = {"name": "test_b", "original_code": original,
              "code": "def test_a():\n    assert 2 == 2\n"}
    assert gh.deterministic_rejection(first, seen) is None
    assert gh.deterministic_rejection(second, seen) == (
        "duplicate", "duplicate patch: normalized AST equals an earlier candidate")
    assert gh.normalized_ast_hash("not python (") is None
