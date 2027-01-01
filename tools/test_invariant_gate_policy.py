"""Synthetic CPU regressions for hard-vs-advisory gate blocker policy."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
BUILDCHAIN = TOOLS.parent / "buildchain"
ROOT = TOOLS.parent
for _p in (str(ROOT), str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design_heldout_bench as dh  # noqa: E402
from harness.invariant.support import case_coverage as cc  # noqa: E402
from harness.invariant.support import case_obligations as co  # noqa: E402
from harness.invariant.support import gate_policy as gp  # noqa: E402
from harness.invariant.support import static_recovery as sr  # noqa: E402


def test_gate_policy_classifies_soft_and_hard_blockers():
    assert gp.is_hard_blocker({"rule": "ast_guard"}) is True
    assert gp.is_hard_blocker({"severity": "blocking"}) is True
    assert gp.is_hard_blocker({"severity": "coverage"}) is False
    assert gp.is_hard_blocker({
        "severity": "coverage", "hard_blocking": True}) is True
    assert gp.is_hard_blocker({
        "severity": "blocking", "hard_blocking": False}) is False
    assert gp.is_hard_blocker({
        "severity": "blocking", "advisory": True}) is False
    assert gp.is_hard_blocker({"rule": "missing_test_metadata"}) is False
    assert gp.is_hard_blocker("raw blocker") is True
    items = [
        {"rule": "ast_guard", "severity": "blocking"},
        {"rule": "missing_case_obligation", "severity": "coverage",
         "hard_blocking": False},
    ]
    hard, soft = gp.split_hard_soft(items)
    assert hard == [items[0]] and soft == [items[1]]
    assert gp.all_soft(soft) is True
    assert gp.all_soft(hard) is False
    assert gp.all_soft([]) is False


def _container_contract():
    return {
        "exports": [{
            "module": "pkg.mod", "symbol": "reshape", "kind": "function",
            "signature": "reshape(matrix)",
            "parameters": {
                "matrix": ("list of lists of ints; only a list is accepted "
                           "and otherwise raises ValueError")},
            "returns": "list", "raises": ["ValueError: invalid input"],
            "behavior": [], "contract_refs": [],
        }],
    }


def _container_invariant():
    return {
        "id": "I1", "target": "pkg.mod:reshape",
        "statement": ("reshape(matrix) accepts a list of lists and raises "
                      "ValueError for invalid input"),
        "covers": ["reshape"],
    }


def test_explicit_validation_obligations_are_hard_and_hints_stay_soft():
    contract = _container_contract()
    inv = _container_invariant()
    obligations = co.derive_case_obligations(contract, inv)
    by_family = {
        family: ob for ob in obligations
        for family in [f.get("family") for f in ob.get("families") or []]}
    outer = by_family["outer_container_invalid"]
    assert outer["severity"] == "blocking"
    assert outer["hard_blocking"] is True
    assert by_family["row_type_invalid"]["hard_blocking"] is True
    warning_ob = by_family["negative_exception"]
    assert warning_ob["severity"] == "warning"
    assert warning_ob["hard_blocking"] is False

    code = ("from pkg.mod import reshape\n"
            "def test_valid():\n"
            "    assert reshape([[1]]) == [[1]]\n")
    res = cc.case_coverage_problems(
        [{"name": "test_valid", "code": code}], contract, invariant=inv)
    blocking = [item for item in res["blocking"]
                if item.get("family") == "outer_container_invalid"]
    assert blocking and all(
        item["rule"] == "missing_case_obligation"
        and item["severity"] == "coverage"
        and item.get("hard_blocking") is True for item in blocking)
    advisory = [item for item in res["warnings"]
                if item.get("family") == "negative_exception"]
    assert advisory and all(
        item["rule"] == "case_obligation_warning"
        and item["severity"] == "coverage"
        and item.get("hard_blocking") is False for item in advisory)


def test_recovery_exhaustion_keeps_hard_obligation_but_downgrades_advisory():
    hard_issue = {
        "test": "test_valid", "rule": "missing_case_obligation",
        "message": "case:I1:constraint:x: add missing outer-container case",
        "obligation_id": "case:I1:constraint:x",
        "family": "outer_container_invalid", "severity": "coverage",
        "hard_blocking": True,
    }
    soft_issue = {
        "test": "test_valid", "rule": "case_obligation_warning",
        "message": "case:I1:raises:y: include a documented negative case",
        "obligation_id": "case:I1:raises:y",
        "family": "negative_exception", "severity": "coverage",
        "hard_blocking": False,
    }
    compact = sr.compact_diagnostics([hard_issue])[0]
    assert compact["severity"] == "coverage"
    assert compact["hard_blocking"] is True
    assert sr.coverage_only_blockers([hard_issue]) is False
    assert sr.coverage_only_blockers([soft_issue]) is True
    assert sr.coverage_only_blockers([hard_issue, soft_issue]) is False

    pv_hard = {"ok": False, "blocking": [hard_issue], "warnings": []}
    detail: dict = {}
    out_pv, stage, out_detail, soft = dh._resolve_exhausted_gate(
        pv_hard, "invariant_static_validation_failed", detail,
        {"exhausted": True})
    assert soft is False
    assert stage == "invariant_static_recovery_exhausted"
    assert out_pv is pv_hard and out_pv["blocking"] == [hard_issue]
    assert out_pv["ok"] is False
    assert out_detail["gate_before_recovery_exhaustion"] == \
        "invariant_static_validation_failed"
    assert out_detail["static_recovery"] == {"exhausted": True}

    pv_soft = {"ok": False, "blocking": [soft_issue], "warnings": []}
    detail2: dict = {}
    out_pv2, stage2, detail2, soft2 = dh._resolve_exhausted_gate(
        pv_soft, "invariant_static_validation_failed", detail2,
        {"exhausted": True})
    assert soft2 is True
    assert stage2 is None
    assert out_pv2["ok"] is True and out_pv2["blocking"] == []
    assert out_pv2["warnings"] == [soft_issue]
    assert pv_soft["blocking"] == [soft_issue]
    assert "static_recovery" not in detail2


def test_static_recovery_hard_coverage_drives_full_recovery(tmp_path):
    seen: list[list[dict]] = []
    payload = json.dumps({"tests": [{
        "name": "test_valid", "kind": "positive",
        "code": "def test_valid():\n    assert fn(1) == 1\n",
    }], "mutations": []})

    def chat(messages, n):
        seen.append(list(messages))
        return {"content": payload, "timings": {}}

    blocking = [{
        "test": "test_valid", "rule": "missing_case_obligation",
        "message": "case:I1:constraint:x: add outer-container negative",
        "obligation_id": "case:I1:constraint:x",
        "family": "outer_container_invalid", "severity": "coverage",
        "hard_blocking": True,
    }]

    def validator(_tests):
        return {"ok": False, "blocking": blocking}

    base = [{"role": "system", "content": "public blind system"},
            {"role": "user", "content": "ORIGINAL_PROMPT_SENTINEL"}]
    inv = {"id": "I1", "statement": "fn returns 1",
           "target": "pkg.mod:fn", "covers": ["fn"]}
    rec = sr.generate_with_static_recovery(
        chat, inv, tmp_path, lambda *_a: base, validator,
        max_rounds=1, fresh_fallback=False)
    meta = rec["static_recovery"]
    assert meta["exhausted"] is True
    assert meta["coverage_only_blockers"] is False
    assert meta["coverage_recovery_attempts"] == 0
    prompt = "\n".join(m["content"] for m in seen[1])
    assert "ORIGINAL_PROMPT_SENTINEL" in prompt
    assert "Coverage/metadata recovery only" not in prompt


def test_postcheck_soft_coverage_debt_keeps_applied_patch(monkeypatch):
    pre = [{"name": "test_a", "code": "def test_a():\n    assert f(1) == 1\n"}]
    audit = [{"name": "test_a", "code":
              "def test_a():\n    assert f(1) == 1\n"
              "    assert f(2) == 2\n"}]
    soft_issue = {
        "test": "test_a", "rule": "missing_case_obligation",
        "message": "case:I1:constraint:x: new advisory coverage obligation",
        "severity": "coverage", "hard_blocking": False,
    }

    def fake_issues(tests, *_args):
        if tests and "assert f(2)" in str(tests[0].get("code") or ""):
            return [soft_issue]
        return []

    monkeypatch.setattr(dh, "_audit_static_issues", fake_issues)
    meta: dict = {}
    out = dh._post_audit_postcheck(
        audit, pre, [], None, None, {}, meta)
    assert out is audit
    assert out[0]["code"] == audit[0]["code"]
    assert out[0]["code"].count("assert") == 2
    assert not meta.get("postcheck_reverted")
    assert meta["postcheck_residual_coverage_debt"] == 1
    advisory = meta["postcheck_advisory_issues"]
    assert advisory and advisory[0]["rule"] == "missing_case_obligation"
    assert advisory[0]["severity"] == "coverage"


def test_postcheck_hard_blocker_still_reverts_only_offending_patch(monkeypatch):
    pre = [
        {"name": "test_a", "code": "def test_a():\n    assert f(1) == 1\n"},
        {"name": "test_b", "code": "def test_b():\n    assert g(1) == 1\n"},
    ]
    audit = [
        {"name": "test_a", "code":
         "def test_a():\n    assert f(1) == 1\n    assert f(2) == 2\n"},
        {"name": "test_b", "code":
         "def test_b():\n    assert g(1) == 1\n    assert g(2) == 2\n"},
    ]
    hard_issue = {
        "test": "test_a", "rule": "contradictory_result_assertions",
        "message": "added assertion conflicts with the public rule",
        "severity": "blocking", "hard_blocking": True,
    }

    def fake_issues(tests, *_args):
        for t in tests or []:
            if t.get("name") == "test_a" and "assert f(2)" in str(
                    t.get("code") or ""):
                return [hard_issue]
        return []

    monkeypatch.setattr(dh, "_audit_static_issues", fake_issues)
    meta: dict = {}
    out = dh._post_audit_postcheck(
        audit, pre, [], None, None, {}, meta)
    assert out[0]["code"] == pre[0]["code"]
    assert out[1]["code"] == audit[1]["code"]
    assert meta["postcheck_reverted"] is True
    assert meta["postcheck_reverted_tests"] == ["test_a", "test_b"]
    assert meta["postcheck_blocking"][0]["test"] == "test_a"
    assert meta["patches_applied"] == []
    assert meta["tests_changed"] == []


def test_postcheck_hard_blocker_with_soft_debt_records_debt_and_reverts(
        monkeypatch):
    pre = [{"name": "test_a", "code": "def test_a():\n    assert f(1) == 1\n"}]
    audit = [{"name": "test_a", "code":
              "def test_a():\n    assert f(1) == 1\n"
              "    assert f(2) == 2\n"}]
    issues = [
        {"test": "test_a", "rule": "missing_case_obligation",
         "message": "new soft obligation", "severity": "coverage",
         "hard_blocking": False},
        {"test": "test_a", "rule": "ast_guard",
         "message": "new hard structural blocker",
         "severity": "blocking", "hard_blocking": True},
    ]

    def fake_issues(tests, *_args):
        if tests and "assert f(2)" in str(tests[0].get("code") or ""):
            return issues
        return []

    monkeypatch.setattr(dh, "_audit_static_issues", fake_issues)
    meta: dict = {}
    out = dh._post_audit_postcheck(
        audit, pre, [], None, None, {}, meta)
    assert out[0]["code"] == pre[0]["code"]
    assert meta["postcheck_reverted"] is True
    assert meta["postcheck_residual_coverage_debt"] == 1
    assert meta["postcheck_blocking"][0]["rule"] == "ast_guard"
