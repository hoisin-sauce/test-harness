"""Clarification recovery discrimination tests for held-out benchmark."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
BUILDCHAIN = TOOLS.parent / "buildchain"
for p in (str(TOOLS), str(BUILDCHAIN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import design_heldout_bench as dh  # noqa: E402
import design_heldout_cases as hc  # noqa: E402

ASKED_ALIAS = "Do any extra public names need to be exported beyond slugify?"


def _case(cid: str) -> dict:
    return next(c for c in dh.discover_cases() if c["id"] == cid)


def test_autonomous_clear_case_reports_strict_autonomous_pass(tmp_path):
    case = _case("H2_discount_cents")
    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        test_chat_fn=dh.gold_test_chat(case),
        run_root=tmp_path / "autonomous")
    assert report["pass"] is True
    assert report["strict_pass"] is True
    assert report["scoring_mode"] == "auto"
    assert report["clarification_mode"] == "autonomous"
    summary = dh.summarize_report([report])
    assert summary["autonomous_passed"] == 1
    assert summary["clarification_assisted_passed"] == 0
    assert summary["strict_passed"] == 1
    assert summary["nonstrict_passed"] == 0


def test_unmatched_question_fails_closed_without_injecting_whole_answer_file(
        tmp_path):
    case = _case("H3_slugify")
    prompts: list[str] = []
    base = dh.make_fake_planner(case, prompts)
    answer_file = BUILDCHAIN / "design_heldout_answers" / "H3_slugify.json"

    def planner(ws, task, clarifications=None):
        if not clarifications:
            return {"status": "needs_clarification",
                    "questions": [{"id": "Q1",
                                   "text": "What is your favourite colour?",
                                   "why": "unrelated question"}],
                    "design": {}}
        return base(ws, task, clarifications)

    def provider(c, status, result):
        # Whole oracle file exists, but none of its answers match the asked
        # question, so no answer may be injected.
        return answer_file

    out_root = tmp_path / "unmatched"
    report = dh.run_case(
        case, planner_fn=planner, answer_provider=provider,
        test_chat_fn=dh.gold_test_chat(case), run_root=out_root,
        prompt_sink=prompts)
    assert report["pass"] is False
    assert report["planner_status"] == "needs_clarification"
    assert report["recovery"]["answered"] is False
    unmatched = report["recovery"].get("unmatched_questions") or []
    assert any(u.get("id") == "Q1" for u in unmatched)
    assert [a["status"] for a in report["recovery"]["attempts"]] == [
        "needs_clarification"]
    assert not (out_root / "task" / "answers.json").exists()
    assert not any("RESOLVED CLARIFICATIONS" in p for p in prompts)
    assert report["clarification_mode"] == "autonomous"
    summary = dh.summarize_report([report])
    assert summary["clarification_stops"] == 1
    assert summary["unmatched_question_stops"] == 1
    assert summary["clarification_assisted_passed"] == 0
    assert summary["autonomous_passed"] == 0
    assert report["outcome"] == "unmatched_question"
    assert report["expected_autonomous_status"] == "needs_clarification"
    assert summary["unexpected_failures"] == 1


def test_ambiguous_frozen_case_expected_autonomous_stop_is_labeled(tmp_path):
    case = _case("H3_slugify")
    calls = {"n": 0}

    def planner(ws, task, clarifications=None):
        calls["n"] += 1
        if not clarifications:
            return {"status": "needs_clarification",
                    "questions": [{
                        "id": "Q1",
                        "text": "Is non-alphanumeric ASCII-only or Unicode-aware?",
                        "why": "contract ambiguity"}],
                    "design": {}}
        return dh.make_fake_planner(case)(ws, task, clarifications)

    report = dh.run_case(
        case, planner_fn=planner, mode="autonomous",
        test_chat_fn=dh.gold_test_chat(case),
        run_root=tmp_path / "expected_ambiguity")
    assert report["pass"] is False
    assert report["planner_status"] == "needs_clarification"
    assert report["expected_autonomous_status"] == "needs_clarification"
    assert report["autonomous_outcome_matches"] is True
    assert report["clarification_note"] is None
    assert report["outcome"] == "expected_clarification_stop"
    assert calls["n"] == 1
    summary = dh.summarize_report([report])
    assert summary["expected_clarification_stops"] == 1
    assert summary["clarification_notes"] == 0
    assert summary["unexpected_autonomous_outcomes"] == 0
    assert summary["unexpected_failures"] == 0


def test_ambiguous_case_satisfied_autonomously_is_note_only(tmp_path):
    case = _case("H3_slugify")
    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        test_chat_fn=dh.gold_test_chat(case), mode="autonomous",
        run_root=tmp_path / "ignored_ambiguity")
    assert report["pass"] is True
    assert report["expected_autonomous_status"] == "needs_clarification"
    assert report["autonomous_outcome_matches"] is True
    assert report["clarification_note"]
    assert report["clarification_note"].startswith("clarification expected")
    summary = dh.summarize_report([report])
    assert summary["clarification_notes"] == 1
    assert summary["unexpected_autonomous_outcomes"] == 0
    assert summary["unexpected_failures"] == 0


def test_unnecessary_clarification_on_clear_case_is_note_only(tmp_path):
    case = _case("H2_discount_cents")

    def planner(ws, task, clarifications=None):
        return {"status": "needs_clarification",
                "questions": [{"id": "Q1",
                               "text": "Prefer an explicit note here?"}],
                "design": {}}

    report = dh.run_case(
        case, planner_fn=planner, mode="autonomous",
        test_chat_fn=dh.gold_test_chat(case),
        run_root=tmp_path / "clear_but_clarified")
    assert report["pass"] is False
    assert report["expected_autonomous_status"] == "satisfied"
    assert report["autonomous_outcome_matches"] is True
    assert report["clarification_note"]
    assert "acceptable preference" in report["clarification_note"]
    assert report["outcome"] == "clarification_stop"
    summary = dh.summarize_report([report])
    assert summary["clarification_stops"] == 1
    assert summary["clarification_notes"] == 1
    assert summary["expected_clarification_stops"] == 0
    assert summary["unexpected_autonomous_outcomes"] == 0
    assert summary["unexpected_failures"] == 0


def test_frozen_case_autonomous_expectations_match_ambiguity_profiles():
    cases = {c["id"]: c for c in dh.discover_cases()}
    for cid in ("H3_slugify", "H4_get_with_retries", "H5_window_limiter"):
        assert cases[cid]["expected_autonomous_status"] == "needs_clarification"
    for cid in ("H1_recent_window", "H2_discount_cents",
                "H6_interval_merge", "H7_brackets_balanced",
                "H8_run_length_encode", "H9_transpose_matrix",
                "H10_luhn_valid", "H11_split_evenly",
                "H12_edit_distance"):
        assert cases[cid].get("expected_autonomous_status", "satisfied") == \
            "satisfied"


def test_explicit_autonomous_mode_disables_answer_provider(tmp_path):
    case = _case("H3_slugify")
    base = dh.make_fake_planner(case)

    def planner(ws, task, clarifications=None):
        if not clarifications:
            return {"status": "needs_clarification",
                    "questions": [{"id": "Q1",
                                   "text": "What is your favourite colour?"}],
                    "design": {}}
        return base(ws, task, clarifications)

    called = {"provider": 0}

    def provider(c, status, result):
        called["provider"] += 1
        return []

    report = dh.run_case(
        case, planner_fn=planner, answer_provider=provider,
        mode="autonomous", test_chat_fn=dh.gold_test_chat(case),
        run_root=tmp_path / "forced_autonomous")
    assert called["provider"] == 0
    assert report["scoring_mode"] == "autonomous"
    assert report["recovery"].get("answer_provider_disabled_by_mode") is True
    assert report["pass"] is False


def test_explicit_question_alias_recovers_and_is_reported_as_assisted(
        tmp_path):
    case = _case("H3_slugify")
    prompts: list[str] = []
    base = dh.make_fake_planner(case, prompts)
    oracle = json.loads(
        (BUILDCHAIN / "design_heldout_answers" / "H3_slugify.json").read_text(
            encoding="utf-8"))
    aliased = {
        "schema": oracle.get("schema"),
        "clarifications": oracle.get("clarifications"),
        "question_aliases": {ASKED_ALIAS: "Q4"},
    }

    calls = {"n": 0}

    def planner(ws, task, clarifications=None):
        calls["n"] += 1
        if not clarifications:
            return {"status": "needs_clarification",
                    "questions": [{
                        "id": "Q9",
                        "text": ASKED_ALIAS,
                        "why": "unspecified public surface extras",
                        "options": ["no extras", "add helpers"],
                        "default": "no extras"}],
                    "design": {}}
        return base(ws, task, clarifications)

    def provider(c, status, result):
        return aliased

    out_root = tmp_path / "alias_recovery"
    report = dh.run_case(
        case, planner_fn=planner, answer_provider=provider,
        test_chat_fn=dh.gold_test_chat(case), run_root=out_root,
        prompt_sink=prompts)
    assert report["pass"] is True, report
    assert report["strict_pass"] is True
    assert calls["n"] == 2
    assert report["recovery"]["answered"] is True
    assert report["recovery"].get("unmatched_questions") in (None, [])
    assert report["clarification_mode"] == "clarification_assisted"
    ans_path = out_root / "task" / "answers.json"
    assert ans_path.is_file()
    payload = json.loads(ans_path.read_text(encoding="utf-8"))
    assert ASKED_ALIAS in payload["lookup"]
    assert any("RESOLVED CLARIFICATIONS" in p and ASKED_ALIAS in p
               for p in prompts)
    summary = dh.summarize_report([report])
    assert summary["clarification_assisted_passed"] == 1
    assert summary["autonomous_passed"] == 0
    assert summary["strict_passed"] == 1
    assert summary["unmatched_question_stops"] == 0
