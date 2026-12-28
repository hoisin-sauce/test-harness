"""Regression tests for local CPU semantic clarification lookup."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
BUILDCHAIN = TOOLS.parent / "buildchain"
for _p in (str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design_heldout_bench as dh  # noqa: E402
from harness.design import semantic_lookup as sl  # noqa: E402


class FakeModel:
    """Deterministic 4-axis embedder for plumbing tests (no model download)."""

    def encode(self, texts):
        import numpy as np
        rows = []
        for text in texts:
            low = str(text).lower()
            if "capacity" in low or "recentwindow" in low:
                rows.append([1.0, 0.0, 0.0, 0.0])
            elif "items" in low or "alias" in low:
                rows.append([0.0, 1.0, 0.0, 0.0])
            elif "slug" in low or "alphanumeric" in low or "max_len" in low:
                rows.append([0.0, 0.0, 1.0, 0.0])
            else:
                rows.append([0.0, 0.0, 0.0, 1.0])
        return np.asarray(rows, dtype="float32")


def _case(cid: str) -> dict:
    return next(c for c in dh.discover_cases() if c["id"] == cid)


def test_semantic_match_uses_question_plus_answer_and_cutoff(monkeypatch):
    monkeypatch.setattr(sl, "_MODEL", FakeModel())
    questions = [
        {"id": "Q1", "text": "Can RecentWindow accept capacity as a keyword argument?"},
        {"id": "Q2", "text": "What is your favourite colour?"},
    ]
    candidates = [
        {"id": "D1", "question": "Should capacity also be accepted as a keyword argument?",
         "answer": "Yes: capacity is positional-or-keyword."},
        {"id": "D2", "question": "Should items() have alternative aliases?",
         "answer": "No additional aliases."},
    ]
    assert sl.candidate_text("q?", "a!") == "q?\na!"
    matches = sl.match_questions(questions, candidates, max_distance=0.32)
    assert len(matches) == 1
    assert matches[0]["id"] == "Q1"
    assert matches[0]["matched_id"] == "D1"
    assert matches[0]["distance"] == 0.0
    assert matches[0]["match_method"] == "semantic"
    assert matches[0]["model"] == sl.DEFAULT_MODEL
    assert sl.match_questions(questions, candidates, max_distance=0) == []


def test_run_case_recovers_paraphrased_question_semantically(tmp_path,
                                                              monkeypatch):
    monkeypatch.setattr(sl, "_MODEL", FakeModel())
    monkeypatch.delenv(sl.CUTOFF_ENV, raising=False)
    case = _case("H1_recent_window")
    answer_file = BUILDCHAIN / "design_heldout_answers" / "H1_recent_window.json"
    prompt_sink: list[str] = []
    base = dh.make_fake_planner(case, prompt_sink)

    def planner(ws, task, clarifications=None):
        if not clarifications:
            return {"status": "needs_clarification",
                    "questions": [{
                        "id": "Q1",
                        "text": "Can RecentWindow accept capacity as a keyword argument?",
                        "why": "constructor calling convention"}],
                    "design": {}}
        return base(ws, task, clarifications)

    def provider(c, status, result):
        return answer_file

    report = dh.run_case(
        case, planner_fn=planner, answer_provider=provider,
        test_chat_fn=dh.gold_test_chat(case), run_root=tmp_path / "semantic",
        prompt_sink=prompt_sink)
    assert report["planner_status"] == "satisfied", report
    assert report["pass"] is True
    assert report["clarification_mode"] == "clarification_assisted"
    assert report["recovery"]["answered"] is True
    matches = report["recovery"].get("semantic_matches") or []
    assert matches and matches[0]["matched_id"] == "Q1"
    assert matches[0]["match_method"] == "semantic"
    assert matches[0]["distance"] <= sl.DEFAULT_MAX_DISTANCE
    payload = json.loads((tmp_path / "semantic" / "task" /
                          "answers.json").read_text(encoding="utf-8"))
    asked = "Can RecentWindow accept capacity as a keyword argument?"
    assert payload["lookup"][asked].startswith("Yes")
    assert any("RESOLVED CLARIFICATIONS" in p and asked in p
               for p in prompt_sink)


def test_semantic_lookup_fails_closed_above_cutoff(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "_MODEL", FakeModel())
    case = _case("H3_slugify")
    answer_file = BUILDCHAIN / "design_heldout_answers" / "H3_slugify.json"

    def planner(ws, task, clarifications=None):
        return {"status": "needs_clarification",
                "questions": [{"id": "Q1",
                               "text": "What is your favourite colour?"}],
                "design": {}}

    report = dh.run_case(
        case, planner_fn=planner, answer_provider=lambda c, s, r: answer_file,
        test_chat_fn=dh.gold_test_chat(case), run_root=tmp_path / "nomatch",
        mode="auto")
    assert report["pass"] is False
    assert report["outcome"] == "unmatched_question"
    assert "semantic_matches" not in report["recovery"]
    assert report["recovery"].get("unmatched_questions")
    assert not (tmp_path / "nomatch" / "task" / "answers.json").exists()


def test_semantic_cutoff_calibration_report_has_zero_false_matches():
    p = BUILDCHAIN / "design_heldout_runs" / "semantic-lookup-calibration.json"
    if not p.is_file():
        pytest.skip("calibration report not generated")
    report = json.loads(p.read_text(encoding="utf-8"))
    assert report["model"] == sl.DEFAULT_MODEL
    assert report["chosen_cutoff"] == sl.DEFAULT_MAX_DISTANCE
    assert report["chosen_metrics"]["fp"] == 0
    assert report["chosen_metrics"]["tp"] >= 40
    assert report["min_in_domain_negative_distance"] > sl.DEFAULT_MAX_DISTANCE


def test_h13_h24_answer_oracles_exist_with_question_aliases():
    import design as legacy_design
    expected = [
        "H13_parking_lot", "H14_ledger_totals", "H15_parse_version",
        "H16_to_base", "H17_shopping_cart", "H18_sched_time_slots",
        "H19_topological_order", "H20_parse_cents", "H21_logbook",
        "H22_tokenpkg", "H23_parse_date", "H24_fnv1a32",
    ]
    for cid in expected:
        p = BUILDCHAIN / "design_heldout_answers" / f"{cid}.json"
        assert p.is_file(), p
        data = json.loads(p.read_text(encoding="utf-8"))
        assert len(data.get("clarifications") or []) >= 2
        assert data.get("lookup") and data.get("by_id")
    # Observed stop questions are present as exact aliases via the lookup files.
    h20 = legacy_design.load_clarifications(
        BUILDCHAIN / "design_heldout_answers" / "H20_parse_cents.json")
    keys = {legacy_design._question_key(c.get("question"))
            for c in h20 if c.get("answer")}
    asked = ("Should parse_cents raise ValueError for non-str inputs "
             "(e.g., int, None, bytes, float, list), or should it raise "
             "TypeError for non-str types and ValueError only for empty "
             "strings and grammar violations?")
    assert legacy_design._question_key(asked) in keys
