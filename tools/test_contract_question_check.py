"""Regression tests for the quick contract clarification check."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import design  # noqa: E402
from harness.design import contract_question_check as cqc  # noqa: E402


def _contract() -> dict:
    return {
        "exports": [{
            "module": "pkg.mod", "symbol": "clamp", "kind": "function",
            "signature": "clamp(x, lo=0, hi=10)",
            "parameters": {"x": "int value to clamp", "lo": "int lower bound",
                           "hi": "int upper bound"},
            "returns": "int clamped value",
            "raises": ["ValueError"],
            "behavior": [
                "Raises ValueError for non-int x, lo or hi.",
                "Returns x unchanged when lo <= x <= hi; otherwise returns lo or hi.",
            ],
            "contract_refs": ["R1"],
            "testability": "pure in-memory function",
        }],
        "testability": ["pure in-memory function; no I/O"],
        "open_questions": ["Should non-int inputs raise ValueError or TypeError?"],
    }


def _requirements() -> list[dict]:
    return [{"id": "R1", "text": "clamp clamps x into [lo, hi]",
             "source": "spec:0", "oracle": "contract"}]


def _invariants() -> list[str]:
    return ["clamp(x, lo=0, hi=10) raises ValueError for non-int x and clamps ints"]


def _tests() -> list[dict]:
    return [
        {"id": "W1", "kind": "white", "requirement": "R1",
         "target": "pkg.mod:clamp", "oracle": "contract",
         "assertion": "clamp clamps x", "covers": []},
        {"id": "B1", "kind": "black", "requirement": "R1",
         "target": "pkg.mod:clamp", "oracle": "relation",
         "assertion": "clamp clamps x", "covers": []},
    ]


def _phases() -> list[dict]:
    return [
        {"id": 1, "goal": "surface", "files": ["pkg/mod.py"],
         "clauses": ["R1"], "tests": ["W1"], "depends_on": []},
        {"id": 2, "goal": "bounds", "files": ["pkg/mod.py"],
         "clauses": ["R1"], "tests": ["B1"], "depends_on": [1]},
        {"id": 3, "goal": "verify", "files": ["pkg/mod.py"],
         "clauses": ["R1"], "tests": ["W1", "B1"], "depends_on": [1, 2]},
    ]


def _workspace(tmp_path: Path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text(
        "def clamp(x, lo=0, hi=10):\n    return max(lo, min(hi, x))\n",
        encoding="utf-8")
    task = {"spec": ["clamp(x, lo=0, hi=10) clamps x into [lo, hi]; "
                     "non-int x raises ValueError."],
            "required_files": ["pkg/mod.py"], "visible_test_paths": []}
    return ws, task


def _fake_chat(check_reply: dict | None, *, supervisor_questions=False,
               records: list | None = None):
    state = {"check": 0, "d2": 0, "d3": 0}

    def chat(messages, n):
        system = messages[0]["content"]
        if records is not None:
            records.append((system, messages[1]["content"]))
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": _requirements()}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            return {"content": json.dumps({
                "api_contract": _contract(), "invariants": _invariants()}),
                "timings": {}}
        if "quick consistency check" in system:
            state["check"] += 1
            reply = check_reply if check_reply is not None else {"resolved": []}
            return {"content": json.dumps(reply), "timings": {}}
        if "white-box and black-box" in system:
            state["d2"] += 1
            return {"content": json.dumps({"tests": _tests()}), "timings": {}}
        if "planning the phases" in system:
            state["d3"] += 1
            return {"content": json.dumps({"phases": _phases(),
                                           "invariants": _invariants()}),
                    "timings": {}}
        if "reviewing a design" in system:
            if "genuine ambiguities" in system or supervisor_questions:
                return {"content": json.dumps({
                    "verdict": "questions", "issues": [],
                    "questions": [{
                        "item": "R1",
                        "text": "Should non-int x raise ValueError or TypeError?",
                        "why": "spec ambiguous", "options": []}]}),
                    "timings": {}}
            return {"content": json.dumps(
                {"verdict": "aligned", "issues": [], "questions": []}),
                "timings": {}}
        if "repairing a design" in system:
            return {"content": json.dumps({"invariants": _invariants()}),
                    "timings": {}}
        return {"content": "{}", "timings": {}}

    return chat, state


def test_contract_check_accepts_only_verbatim_contract_evidence():
    contract = _contract()
    questions = [{"id": "Q1", "text":
                  "Should non-int inputs raise ValueError or TypeError?"}]
    # Evidence quoted from behavior resolves the question.
    kept, resolved, rejected = cqc.apply_reply({
        "resolved": [{
            "id": "Q1", "answered": True,
            "answer": "The contract requires ValueError for non-int inputs.",
            "evidence": "Raises ValueError for non-int x, lo or hi."}]},
        questions, contract)
    assert kept == [] and len(resolved) == 1 and not rejected
    assert resolved[0]["evidence"].startswith("Raises ValueError")
    # A question's own open_questions text is not contract evidence.
    kept, resolved, rejected = cqc.apply_reply({
        "resolved": [{
            "id": "Q1", "answered": True, "answer": "ValueError.",
            "evidence": "Should non-int inputs raise ValueError or TypeError?"}]},
        questions, contract)
    assert kept == questions and resolved == [] and rejected
    assert rejected[0]["reason"] == "evidence not found in contract"
    # Paraphrased evidence is rejected; answered=false always keeps the question.
    kept, resolved, rejected = cqc.apply_reply({
        "resolved": [{
            "id": "Q1", "answered": True, "answer": "ValueError.",
            "evidence": "Raises ValueError for invalid inputs."},
            {"id": "Q1", "answered": False, "answer": "",
             "evidence": ""}]}, questions, contract)
    assert kept == questions and resolved == []


def test_contract_check_stage_resolves_self_answered_question_and_runs_tests(
        tmp_path):
    ws, task = _workspace(tmp_path)
    records: list = []
    chat, state = _fake_chat({
        "resolved": [{
            "id": "Q1", "answered": True,
            "answer": "ValueError for non-int inputs.",
            "evidence": "Raises ValueError for non-int x, lo or hi."}]},
        records=records)
    res = design.run_design_stage(ws, task, chat)
    assert res["status"] == "satisfied", res
    assert state == {"check": 1, "d2": 1, "d3": 1}
    check = res["stages"]["contract"]["clarification_check"]
    assert check["called"] is True and check["ok"] is True
    assert [r["id"] for r in check["resolved"]] == ["Q1"]
    ask_prompts = [u for s, u in records
                   if "quick consistency check" in s]
    assert len(ask_prompts) == 1
    assert "Raises ValueError for non-int x, lo or hi." in ask_prompts[0]
    assert "Should non-int inputs raise ValueError" in ask_prompts[0]


def test_contract_check_stage_keeps_unanswered_question_as_stop(tmp_path):
    ws, task = _workspace(tmp_path)
    chat, state = _fake_chat({"resolved": [{
        "id": "Q1", "answered": False, "answer": "", "evidence": ""}]})
    res = design.run_design_stage(ws, task, chat)
    assert res["status"] == "needs_clarification", res
    assert [q["text"] for q in res["questions"]] == [
        "Should non-int inputs raise ValueError or TypeError?"]
    assert state == {"check": 1, "d2": 0, "d3": 0}
    check = res["stages"]["contract"]["clarification_check"]
    assert check["called"] is True and check["resolved"] == []


def test_supervisor_question_already_answered_by_contract_is_resolved(
        tmp_path):
    ws, task = _workspace(tmp_path)
    chat, state = _fake_chat({
        "resolved": [{
            "id": "Q1", "answered": True,
            "answer": "ValueError for non-int inputs.",
            "evidence": "Raises ValueError for non-int x, lo or hi."}]},
        supervisor_questions=True)
    res = design.run_design_stage(ws, task, chat)
    assert res["status"] == "satisfied", res
    assert state["check"] >= 1
    dropped = res["supervisor"]["dropped_detail"]
    assert any(d.get("reason") == "answered by api_contract"
               and d.get("id") == "Q1" for d in dropped)
