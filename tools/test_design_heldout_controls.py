"""Discriminative paired-control matrix for held-out benchmark grading."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
BUILDCHAIN = TOOLS.parent / "buildchain"
for p in (str(TOOLS), str(BUILDCHAIN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import design_heldout_bench as dh  # noqa: E402
import design_heldout_controls as ctl  # noqa: E402
from design_heldout_more_a import INVALID_STATEMENTS as _MORE_A_INVALID  # noqa: E402
from design_heldout_more_b import INVALID_STATEMENTS as _MORE_B_INVALID  # noqa: E402
from design_heldout_more_c import INVALID_STATEMENTS as _MORE_C_INVALID  # noqa: E402
from design_heldout_more_d import INVALID_STATEMENTS as _MORE_D_INVALID  # noqa: E402

INVALID_INVARIANT_STATEMENTS = {
    "H1_recent_window": "RecentWindow(capacity) is a window; items() returns a "
                        "fresh copy; interval contains int and bool; nonempty none.",
    "H2_discount_cents": "discount_cents returns an int; interval has max floor "
                         "formula; 1000 and nonempty none; str strip.",
    "H3_slugify": "slugify strips interval text into int str; nonempty none; "
                  "1000 max_len 0; bool.",
    "H4_get_with_retries": "get_with_retries uses client.get and sleep; "
                           "RETRYABLE 429 500 502 503 504; BACKOFF 0.1 0.2; "
                           "interval int; nonempty none.",
    "H5_window_limiter": "WindowLimiter has window clock allow reset old; "
                         "interval int bool; str strip; nonempty none.",
    "H6_interval_merge": "merge_intervals turns interval into int; overlapping "
                         "sorted; strip str; 1000 0; nonempty none.",
    "H7_brackets_balanced": "brackets_balanced scans interval str; returns "
                            "True when possible; ignores int brackets; "
                            "nonempty none; empty never checked.",
    "H8_run_length_encode": "encode_runs scans interval str; returns True when "
                            "possible; nonempty none; empty never checked.",
    "H9_transpose_matrix": "transpose returns interval rows; bool valueerror "
                           "maybe; empty? none.",
    "H10_luhn_valid": "luhn_valid validates number str; interval doubles some "
                      "digits; nonempty none; 1000 0.",
    "H11_split_evenly": "split_evenly partitions int groups; interval first "
                        "extra; nonempty none.",
    "H12_edit_distance": "edit_distance strings int minimum; interval "
                         "valueerror; nonempty none; empty 1000 0.",
}
INVALID_INVARIANT_STATEMENTS.update(_MORE_A_INVALID)
INVALID_INVARIANT_STATEMENTS.update(_MORE_B_INVALID)
INVALID_INVARIANT_STATEMENTS.update(_MORE_C_INVALID)
INVALID_INVARIANT_STATEMENTS.update(_MORE_D_INVALID)


def test_valid_paraphrases_pass_strict_rubric():
    controls = ctl.paraphrase_controls()
    assert len(controls) == 84
    for control in controls:
        case = control["case"]
        design_obj = dh.reference_design(case)
        design_obj["invariants"][0]["statement"] = control["statement"]
        grade = dh.grade_invariants(case, design_obj,
                                    design_obj["api_contract"])
        assert grade["ok"] is True, (control["id"], grade)
        assert grade["clauses"]["ratio"] == 1.0, control["id"]
        assert grade["obligations"]["ok"] is True, control["id"]


def test_valid_contract_representations_pass_shared_predicates():
    for control in ctl.contract_positive_variants():
        grade = dh.grade_contract(control["case"], control["contract"])
        assert grade["ok"] is True, (control["id"], grade)
        assert grade["score"] == 1.0, control["id"]
        assert grade["obligations"]["ok"] is True, control["id"]


def test_invalid_contract_controls_fail_with_expected_outcome_class():
    controls = ctl.contract_negative_controls()
    # Every case has at least empty testability, missing export, extra public
    # callable, wrong signature, missing parameter, and vague behavior.
    by_case: dict[str, set[str]] = {}
    for control in controls:
        assert control["expected"] == "rubric_fail_contract"
        assert ctl.expected_outcome_for(control) == "rubric_fail_contract"
        grade = dh.grade_contract(control["case"], control["contract"])
        assert grade["ok"] is False, control["id"]
        assert grade["clauses"] is not None
        label = control["id"].split(":", 1)[1]
        by_case.setdefault(control["case_id"], set()).add(label)
    for case in dh.discover_cases():
        labels = by_case.get(case["id"], set())
        assert {"empty_testability", "missing_export", "extra_public_callable",
                "wrong_signature", "missing_parameter_purpose",
                "vague_behavior"} <= labels, case["id"]


def test_keyword_controls_reject_collision_substrings_and_accept_real_words():
    for term, text in ctl.keyword_false_positive_controls():
        res = dh.match_clauses([{"id": "collision", "all_of": [[term]]}], text)
        assert res["ok"] is False, (term, text)
    positives = [
        ("int", "must be an int;"),
        ("str", "text must be a str"),
        ("0", "minimum defaults to 0"),
        ("none", "returns None"),
        ("bool", "not bool endpoints"),
        ("max_len", "truncates to max_len characters"),
    ]
    for term, text in positives:
        res = dh.match_clauses([{"id": "positive", "all_of": [[term]]}], text)
        assert res["ok"] is True, (term, text)


def test_keyword_rich_but_semantically_incomplete_invariants_fail():
    for case in dh.discover_cases():
        design_obj = dh.reference_design(case)
        design_obj["invariants"][0]["statement"] = \
            INVALID_INVARIANT_STATEMENTS[case["id"]]
        grade = dh.grade_invariants(case, design_obj,
                                    design_obj["api_contract"])
        assert grade["ok"] is False, case["id"]
        assert grade["clauses"]["ok"] is False, case["id"]
        assert not all(o["ok"] for o in grade["obligations"]["items"]), case["id"]


def test_partial_invariant_that_drops_one_obligation_fails():
    # Start from a passing reference statement and remove one required semantic
    # group from the H6 merge/ordering obligation.
    case = next(c for c in dh.discover_cases()
                if c["id"] == "H6_interval_merge")
    design_obj = dh.reference_design(case)
    base_stmt = design_obj["invariants"][0]["statement"]
    assert dh.grade_invariants(case, design_obj,
                               design_obj["api_contract"])["ok"] is True
    broken = copy.deepcopy(design_obj)
    broken["invariants"][0]["statement"] = base_stmt.replace(
        "it never mutates its input and returns a new list",
        "it consumes the input and gives back records")
    grade = dh.grade_invariants(case, broken, broken["api_contract"])
    assert grade["ok"] is False
    assert any(o["id"] == "immutability" and not o["ok"]
               for o in grade["obligations"]["items"])
