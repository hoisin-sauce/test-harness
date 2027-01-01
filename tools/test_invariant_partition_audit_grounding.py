"""Neutral synthetic CPU tests for partition guidance and audit grounding."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
for _p in (str(ROOT), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harness.design import audit_grounding as ag  # noqa: E402
from harness.design import semantic_defect_guidance as sdg  # noqa: E402
from harness.design import test_audit as ta  # noqa: E402
from harness.invariant import prompts as pr  # noqa: E402
from harness.invariant.support import branch_audit as ba  # noqa: E402
from harness.invariant.support import invariant_contract as ic  # noqa: E402
from harness.invariant.support import test_sizing as ts  # noqa: E402


def _line_count(rel: str) -> int:
    return len((ROOT / rel).read_text(encoding="utf-8").splitlines())


def test_partition_guidance_present_across_prompts_lenses_and_checklist():
    blind_user = pr.build_blind_generation_prompt(
        {"id": "I1", "statement": "f(x) returns x for x >= 0",
         "target": "pkg.ops:f", "covers": ["f"]}, 2)[1]["content"]
    combined = "\n".join((
        pr.GENERATOR_SYS, pr.BLIND_GENERATOR_SYS, blind_user,
        sdg.SEMANTIC_LENS_INSTRUCTIONS, sdg.SEMANTIC_USER_REMINDER,
        ba.BRANCH_LENS_INSTRUCTIONS, ta.SEMANTIC_CHECK_SYS,
        ag.PARTITION_LENS_INSTRUCTIONS, ag.partition_checklist_text(),
    )).lower()
    for phrase in ("one-fault", "disjunct", "boundary", "type/class",
                   "quantifier", "transformation", "clipping",
                   "sequential", "partition grid", "parametriz",
                   "empty-state", "precondition", "masking"):
        assert phrase in combined, phrase
    checklist = ag.partition_checklist_text(max_chars=300)
    assert "PARTITION/ISOLATION CHECKLIST" in checklist
    assert "omitted for length" in checklist
    # Existing required phrases remain intact after in-place prompt edits.
    for phrase in ("pure reference helper", "secondary assertions",
                   "uniqueness/deduplication", "dictionary key iteration order",
                   "exact concrete types", "verbatim public clause",
                   "scripted response sequence", "documented control flow",
                   "configured limit", "symmetry", "permutation",
                   "public signature", "documented input domain"):
        assert phrase in (pr.GENERATOR_SYS + pr.BLIND_GENERATOR_SYS).lower()
    assert "Do not write standalone tests for OPTIONAL hint obligations" \
        in blind_user


def test_prompt_and_module_line_caps_and_prompt_hygiene():
    assert _line_count("harness/invariant/prompts.py") <= 1027
    assert _line_count("harness/invariant/support/test_sizing.py") < 1000
    assert _line_count("harness/invariant/support/branch_audit.py") <= 1000
    assert _line_count("harness/design/audit_grounding.py") <= 1000
    import test_oracle_free_hygiene as hygiene
    from harness.design import prompt_hygiene as ph

    manifest = ph.load_vocabulary_manifest(
        ROOT / "buildchain" / "design_heldout_vocab.json")
    for rel in ("harness/design/semantic_defect_guidance.py",
                "harness/design/audit_grounding.py",
                "harness/invariant/prompts.py",
                "harness/invariant/support/branch_audit.py"):
        path = ROOT / rel
        for text in ph.prompt_module_strings(path):
            result = ph.find_contamination(text, manifest)
            assert result["ok"], (rel, result["hits"])
        for s in hygiene._string_constants(path):
            low = s.lower()
            for term in hygiene.FORBIDDEN_BLIND_TERMS:
                if term == "sk-":
                    assert not re.search(r"(?<![a-z0-9_])sk-", low)
                else:
                    assert term.lower() not in low, (rel, term)
            assert not re.search(
                r"\b(?:G(?:[1-9]|1[0-4])|H(?:[1-9]|1\d|2[0-4]))\b", s)


def _inv(statement: str, **extra) -> dict:
    inv = {"id": "I1", "statement": statement, "target": "pkg.ops:f",
           "covers": ["f"]}
    inv.update(extra)
    return inv


def _entry(name: str, code: str, covers: list[str]) -> dict:
    return {"name": name, "kind": "positive", "code": code,
            "intent": covers[0], "group": "g", "covers": list(covers)}


def test_branch_and_concrete_hint_obligations_are_coverage_checks():
    branch_inv = _inv("classify(key) returns True when key is the first member")
    code = "def test_branch():\n    assert classify('a') is True\n"
    clause = "I1:clause:1"
    res = ts.check_test_sizing(
        [_entry("test_branch", code, [clause])], [branch_inv],
        require_metadata=True)
    assert res["ok"] is False
    branch_issues = [x for x in res["blocking"]
                     if x.get("obligation_kind") == "branch"]
    assert branch_issues and branch_issues[0]["severity"] == "coverage"
    assert "I1:branch:1" in branch_issues[0]["obligation_ids"]
    covered = ts.check_test_sizing(
        [_entry("test_branch", code, [clause, "I1:branch:1"])],
        [branch_inv], require_metadata=True)
    assert covered["ok"] is True, covered

    hint_inv = _inv("f(x) returns x for x >= 0")
    hints = [o["id"] for o in ic.statement_obligations(hint_inv)
             if o.get("kind") == "hint"]
    assert any(h.endswith(":boundary") for h in hints)
    hcode = "def test_f():\n    assert f(1) == 1\n"
    hint_res = ts.check_test_sizing(
        [_entry("test_f", hcode, [clause])], [hint_inv],
        require_metadata=True)
    assert hint_res["ok"] is False
    hint_issues = [x for x in hint_res["blocking"]
                   if x.get("obligation_kind") == "concrete_hint"]
    assert hint_issues and hint_issues[0]["severity"] == "coverage"
    assert hint_res["stats"]["covered_hints"] == 0
    assert hint_res["stats"]["uncovered_hints"] >= 1
    assert hint_res["stats"]["uncovered_concrete_hints"] >= 1
    ok = ts.check_test_sizing(
        [_entry("test_f", hcode, [clause, "I1:hint:boundary"])],
        [hint_inv], require_metadata=True)
    assert ok["ok"] is True, ok
    assert ok["stats"]["covered_concrete_hints"] >= 1


def test_structured_hints_enforce_concrete_only_and_keep_advisory():
    advisory_inv = _inv(
        "f(x) returns x", hints=[{"id": "I1:hint:pref",
                                  "text": "prefer readable names"}])
    code = "def test_f():\n    assert f(1) == 1\n"
    res = ts.check_test_sizing(
        [_entry("test_f", code, ["I1:clause:1"])], [advisory_inv],
        require_metadata=True)
    assert res["ok"] is True, res
    assert any(w["rule"] == "uncovered_advisory_hint"
               and w.get("severity") == "advisory" for w in res["warnings"])
    concrete_inv = _inv(
        "f(x) returns x", hints=[{
            "id": "I1:hint:zero_case", "condition": "x == 0",
            "expected": "0", "text": "zero case returns zero"}])
    res2 = ts.check_test_sizing(
        [_entry("test_f", code, ["I1:clause:1"])], [concrete_inv],
        require_metadata=True)
    assert res2["ok"] is False
    assert any(x.get("obligation_kind") == "concrete_hint"
               and "I1:hint:zero_case" in x.get("obligation_ids", [])
               for x in res2["blocking"])
    res3 = ts.check_test_sizing(
        [_entry("test_f", code,
                ["I1:clause:1", "I1:hint:zero_case"])],
        [concrete_inv], require_metadata=True)
    assert res3["ok"] is True, res3


def test_missing_test_claim_distinguishes_metadata_gap_and_absent_behavior():
    finding = {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_f_basic"],
        "spec_quote": "combine raises TypeError for non-integer inputs",
        "counterexample": "an implementation returning 0 for non-integer "
                          "inputs passes the current test",
        "problem": "test does not assert TypeError for non-integer input",
        "fix": "add a pytest.raises(TypeError) check for non-integer input",
    }
    base = [{"name": "test_f_basic",
             "code": "def test_f_basic():\n    assert combine(2, 3) == 5\n"}]
    absent = ag.verify_missing_test_claim(finding, base)
    assert absent["ok"] is True
    assert absent["classification"] == "absent_behavior"
    assert absent["recommendation"] == "add_test"

    with_behavior = [{
        "name": "test_f_basic",
        "code": ("import pytest\n"
                 "def test_f_basic():\n"
                 "    with pytest.raises(TypeError):\n"
                 "        combine('a', 1)\n")}]
    metadata_gap = ag.verify_missing_test_claim(finding, with_behavior)
    assert metadata_gap["ok"] is False
    assert metadata_gap["classification"] == "metadata_gap"
    assert metadata_gap["recommendation"] == "link_metadata"
    assert metadata_gap["candidate_tests"] == ["test_f_basic"]

    mapped = [dict(with_behavior[0], covers=["I1:clause:1"],
                   intent="I1:clause:1")]
    present = ag.verify_missing_test_claim(finding, mapped)
    assert present["ok"] is False
    assert present["classification"] == "behavior_present"
    assert present["recommendation"] == "review_existing_test"


def test_expected_value_validation_uses_local_helper_and_public_rule():
    helper_tests = [{
        "name": "test_f_basic",
        "code": ("def _ref(a, b):\n"
                 "    return a + b\n"
                 "def test_f_basic():\n"
                 "    assert combine(2, 3) == _ref(2, 3)\n")}]
    base = {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_f_basic"],
        "spec_quote": "combine(a, b) returns a + b for integer inputs",
        "counterexample": "wrong implementation for other inputs passes",
        "problem": "missing assertion for another input pair",
        "fix": "add assert combine(4, 5) == 9",
    }
    good = ag.validate_finding_expected_values(
        base, tests=helper_tests,
        public_text="combine(a, b) returns a + b for integer inputs")
    assert good["ok"] is True and good["status"] == "verified"
    assert any(c["oracle"] == "test_local_helper" for c in good["claims"])

    bad = dict(base, fix="add assert combine(4, 5) == 10")
    bad_res = ag.validate_finding_expected_values(
        bad, tests=helper_tests,
        public_text="combine(a, b) returns a + b for integer inputs")
    assert bad_res["ok"] is False
    assert bad_res["status"] == "contradiction"
    assert any(i["kind"] == "expected_value_conflict"
               for i in bad_res["issues"])

    plain_tests = [{"name": "test_f_basic",
                    "code": ("def test_f_basic():\n"
                             "    assert combine(2, 3) == 5\n")}]
    public = ag.validate_finding_expected_values(
        dict(base, fix="add assert combine(2, 3) == 5"),
        tests=plain_tests,
        public_text="combine(a, b) returns a + b for integer inputs")
    assert public["ok"] is True and public["status"] == "verified"
    assert any(c["oracle"] == "public_rule" for c in public["claims"])
    public_bad = ag.validate_finding_expected_values(
        dict(base, fix="add assert combine(2, 3) == 6"),
        tests=plain_tests,
        public_text="combine(a, b) returns a + b for integer inputs")
    assert public_bad["ok"] is False
    assert public_bad["status"] == "contradiction"

    exc_bad = ag.validate_finding_expected_values(
        dict(base, fix="add pytest.raises(ValueError) for invalid input",
             counterexample="an implementation raising TypeError passes"),
        tests=plain_tests,
        public_text="combine raises TypeError for non-integer inputs")
    assert exc_bad["ok"] is False
    assert any(i["kind"] == "unsupported_exception"
               for i in exc_bad["issues"])


def test_conditional_or_empty_state_clause_misread_is_rejected():
    quote = "f(x) returns 0 when the collection is empty"
    bad = {
        "lens": "spec_true_breaks_tests",
        "test_names": ["test_f_basic"],
        "spec_quote": quote,
        "counterexample": "current test expects 1 for non-empty input",
        "problem": "the function always returns 0 for all inputs",
        "fix": "assert f([1]) == 0 for every input",
    }
    bad_res = ag.detect_conditional_misread(bad)
    assert bad_res["misread"] is True and bad_res["ok"] is False
    assert bad_res["conditional_clause"] is True
    assert bad_res["empty_state_clause"] is True

    good = {
        "lens": "spec_true_breaks_tests",
        "test_names": ["test_f_basic"],
        "spec_quote": quote,
        "counterexample": "empty input returns a sentinel value",
        "problem": "missing assertion for the empty-input case",
        "fix": "when the collection is empty, assert f([]) == 0",
    }
    good_res = ag.detect_conditional_misread(good)
    assert good_res["misread"] is False and good_res["ok"] is True
    assert good_res["precondition_bound"] is True


def test_finding_dedupe_is_conservative_and_composite_grounding_drops_gaps():
    f1 = {
        "id": "F1", "lens": "spec_violating_passes_tests",
        "test_names": ["test_f_basic"],
        "spec_quote": "f(x) raises ValueError for x < 0",
        "counterexample": "an implementation returning 0 for negative x passes",
        "problem": "missing negative test for ValueError",
        "fix": "add pytest.raises(ValueError) for negative x",
    }
    f2 = dict(f1, id="F2")
    f3 = dict(f1, id="F3", lens="spec_true_breaks_tests")
    deduped = ag.dedupe_findings([f1, f2, f3])
    assert len(deduped["kept"]) == 2
    assert deduped["dropped_count"] == 1
    assert deduped["kept"][0]["id"] == "F1"
    assert deduped["kept"][1]["id"] == "F3"

    tests = [{"name": "test_f_basic",
              "code": "def test_f_basic():\n    assert f(1) == 1\n"}]
    missing = dict(
        f1, id="F4", spec_quote="f(x) raises TypeError for x < 0",
        counterexample="an implementation returning 0 for negative x passes",
        problem="does not assert TypeError for invalid input",
        fix="add pytest.raises(TypeError) for invalid input")
    constant = dict(
        f1, id="F5", lens="spec_true_breaks_tests",
        spec_quote="f(x) returns 0 when x is empty",
        counterexample="implementation returns non-zero for empty input",
        problem="the function always returns 0 for all inputs",
        fix="assert f(x) == 0 for every input")
    good = dict(
        f1, id="F6", spec_quote="f(x) raises ValueError for x < 0",
        counterexample="an implementation returning 0 for negative x passes",
        problem="missing negative test for ValueError",
        fix="add test expecting ValueError for negative input")
    result = ag.ground_findings(
        [missing, constant, good, f1], tests,
        public_text="f(x) returns x; f(x) raises ValueError for x < 0")
    assert result["kept_count"] >= 1
    assert result["dropped_count"] >= 2
    dropped_reasons = {d.get("reason") for d in result["dropped"]}
    assert "false_constant_rule" in dropped_reasons
    assert any(d.get("reason") in ("absent_behavior", "metadata_gap",
                                   "near-identical finding duplicate",
                                   "behavior_present")
               for d in result["dropped"])


def test_filter_findings_rejects_conditional_to_constant_misread_only():
    spec = ["f(x) returns x for non-empty input; f(x) returns 0 when x is empty."]
    contract = {"exports": [{
        "module": "pkg.ops", "symbol": "f", "signature": "f(x)",
        "returns": "int", "behavior": ["returns x for non-empty input"]}]}
    invs = [{"id": "I1", "statement": "f returns x for non-empty input",
             "target": "pkg.ops:f", "covers": ["f"]}]
    tests = [{"name": "test_f_basic",
              "code": "def test_f_basic():\n    assert f(1) == 1\n"}]
    bad = {
        "lens": "spec_true_breaks_tests",
        "test_names": ["test_f_basic"],
        "spec_quote": "f(x) returns 0 when x is empty",
        "counterexample": "implementation returns non-zero for empty input",
        "problem": "the function always returns 0 for all inputs",
        "fix": "assert f(x) == 0 for every input",
    }
    good = {
        "lens": "spec_true_breaks_tests",
        "test_names": ["test_f_basic"],
        "spec_quote": "f(x) returns x for non-empty input",
        "counterexample": "implementation returns 0 for non-empty input",
        "problem": "test does not check non-empty output",
        "fix": "assert the documented non-empty result",
    }
    kept, dropped = ta.filter_findings(
        {"findings": [bad, good]}, tests, spec, contract, invs)
    assert kept and kept[0]["problem"] == good["problem"]
    assert any(d.get("reason") == "false conditional-to-constant misread"
               for d in dropped)
