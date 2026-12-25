"""Failure-mode tests for every model call site in tools/design.py.

Each generation stage is driven with malformed model output and must either
retry and fail closed or surface a structured tradeoff - never claim
satisfaction, never crash with an uncaught exception, and never accept a
destructive repair.
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import design  # noqa: E402


@pytest.fixture
def ws(tmp_path) -> Path:
    root = tmp_path / "ws"
    (root / "whack26" / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "whack26" / "pkg" / "mod.py").write_text(
        "class Box:\n"
        "    def run(self):\n"
        "        return 1\n\n"
        "def helper(x):\n"
        "    return x\n",
        encoding="utf-8",
    )
    (root / "whack26" / "pkg" / "extra.py").write_text(
        "def known():\n    return 1\n", encoding="utf-8")
    (root / "tests" / "test_ls_visible_demo.py").write_text(
        "def test_one():\n    assert 1\n\n"
        "def test_two():\n    assert 2\n",
        encoding="utf-8",
    )
    return root


@pytest.fixture
def task() -> dict:
    return {
        "spec": [
            "The cache must honour TTL on read and expire stale rows.",
            "Invalidate removes only rows matching the stored source.",
        ],
        "required_files": ["whack26/pkg/mod.py"],
        "visible_test_paths": ["tests/test_ls_visible_demo.py"],
    }


def good_design() -> dict:
    return {
        "requirements": [
            {"id": "R1", "text": "ttl", "source": "spec:0", "oracle": "relation"},
            {"id": "R2", "text": "inv", "source": "spec:1", "oracle": "contract"},
        ],
        "tests": [
            {"id": "W1", "kind": "white", "requirement": "R1",
             "target": "whack26.pkg.mod:helper", "oracle": "naive",
             "assertion": "helper returns x", "covers": []},
            {"id": "B1", "kind": "black", "requirement": "R2",
             "target": "whack26.pkg.mod:Box", "oracle": "relation",
             "assertion": "rows match source", "covers": ["test_one", "test_two"]},
        ],
        "phases": [
            {"id": 1, "goal": "g1", "files": ["whack26/pkg/mod.py"],
             "clauses": ["R1"], "tests": ["W1"], "depends_on": []},
            {"id": 2, "goal": "g2", "files": ["whack26/pkg/mod.py"],
             "clauses": ["R2"], "tests": ["B1"], "depends_on": [1]},
            {"id": 3, "goal": "g3", "files": ["tests/test_ls_visible_demo.py"],
             "clauses": ["R2"], "tests": ["B1"], "depends_on": [1]},
        ],
        "invariants": ["helper(x) returns x", "Box exposes run returning 1"],
        "api_contract": {
            "exports": [
                {"module": "whack26.pkg.mod", "symbol": "helper",
                 "kind": "function", "signature": "helper(x)",
                 "parameters": {"x": "value returned unchanged"},
                 "returns": "x", "raises": [],
                 "behavior": ["returns its argument unchanged"],
                 "contract_refs": ["R1"],
                 "testability": "pure in-memory call"},
                {"module": "whack26.pkg.mod", "symbol": "Box", "kind": "class",
                 "signature": "Box()", "parameters": {},
                 "returns": "Box instance", "raises": [],
                 "behavior": ["run() returns 1"],
                 "contract_refs": ["R2"],
                 "testability": "pure in-memory object"},
            ],
            "testability": ["pure in-memory objects; no I/O"],
        },
    }


def bad_design() -> dict:
    d = good_design()
    d["phases"][2]["files"] = ["whack26/pkg/missing.py"]
    return d


def _stage_of(messages) -> str:
    system = ""
    if messages and isinstance(messages[0], dict):
        system = str(messages[0].get("content") or "")
    if system.startswith(design.REQ_SYS):
        return "d1"
    if system.startswith(design.CONTRACT_SYS):
        return "contract"
    if system.startswith(design.TEST_SYS):
        return "d2"
    if system.startswith(design.PHASE_SYS):
        return "d3"
    if system.startswith(design.SUPERVISOR_SYS):
        return "align"
    if system.startswith(design.REPAIR_SYS):
        return "repair"
    return "other"


def _critic_focus(name: str) -> str:
    return next(focus for critic, focus in design.ALIGN_CRITICS if critic == name)


def make_chat(design_doc: dict, overrides: dict | None = None):
    overrides = dict(overrides or {})
    counts: dict[str, int] = {}

    def chat(messages, n):
        stage = _stage_of(messages)
        counts[stage] = counts.get(stage, 0) + 1
        if stage in overrides:
            spec = overrides[stage]
            value = spec(messages, n) if callable(spec) else spec
        elif stage == "d1":
            value = {"content": json.dumps({"requirements": design_doc["requirements"]}),
                     "timings": {}}
        elif stage == "contract":
            contract = design_doc.get("api_contract") or good_design()["api_contract"]
            invariants = design_doc.get("invariants") or good_design()["invariants"]
            value = {"content": json.dumps({"api_contract": contract,
                                             "invariants": invariants}),
                     "timings": {}}
        elif stage == "d2":
            value = {"content": json.dumps({"tests": design_doc["tests"]}), "timings": {}}
        elif stage == "d3":
            value = {"content": json.dumps({
                "phases": design_doc["phases"],
                "invariants": design_doc["invariants"]}), "timings": {}}
        elif stage == "align":
            value = {"content": json.dumps(
                {"verdict": "aligned", "issues": [], "questions": []}), "timings": {}}
        else:
            # A repair subagent that is called by accident must fail safely.
            value = {"content": "not json", "timings": {}}
        if isinstance(value, BaseException):
            raise value
        if value is None:
            return None
        if isinstance(value, str):
            return {"content": value, "timings": {}}
        return value

    return chat, counts


def run_stage(ws, task, *, design_doc=None, overrides=None, **kwargs):
    doc = design_doc if design_doc is not None else good_design()
    chat, counts = make_chat(doc, overrides)
    result = design.run_design_stage(ws, task, chat, **kwargs)
    return result, counts


def _assigned_ids(messages) -> list[str]:
    user = messages[1]["content"]
    m = re.search(r"REQUIREMENTS ASSIGNED TO THIS SUBAGENT \(([^)]*)\)", user)
    return [x.strip() for x in m.group(1).split(",")] if m else []


# ---------------------------------------------------------------------------
# D1 requirements
# ---------------------------------------------------------------------------

D1_BAD = [
    ("empty_content", ""),
    ("content_none", {"content": None, "timings": {}}),
    ("reply_none", None),
    ("non_json_prose", "Here are the requirements: make it good."),
    ("truncated_json", '{"requirements": [{"id": "R1", "text": "half'),
    ("wrong_type_string", '{"requirements": "R1"}'),
    ("empty_list", '{"requirements": []}'),
    ("missing_text_key", '{"requirements": [{"id": "R1"}]}'),
    ("non_dict_entry", '{"requirements": ["R1"]}'),
    ("top_level_array", json.dumps(good_design()["requirements"])),
]


@pytest.mark.parametrize("label,value", D1_BAD, ids=[x[0] for x in D1_BAD])
def test_d1_malformed_reply_fails_closed(ws, task, label, value):
    res, _ = run_stage(ws, task, overrides={"d1": value})
    assert res["status"] == "failed", (label, res)
    assert "D1" in res["reason"]
    assert res["stages"]["requirements"]["ok"] is False
    assert len(res["stages"]["requirements"]["calls"]) >= 2


def test_d1_chat_fn_exception_is_contained(ws, task):
    def boom(messages, n):
        raise RuntimeError("model server down")

    res, _ = run_stage(ws, task, overrides={"d1": boom})
    assert res["status"] == "failed"
    assert "D1" in res["reason"]
    calls = res["stages"]["requirements"]["calls"]
    assert len(calls) >= 2
    assert "RuntimeError" in calls[-1].get("error", "")


def test_d1_non_dict_reply_is_contained(ws, task):
    res, _ = run_stage(ws, task, overrides={"d1": ["not", "a", "reply"]})
    assert res["status"] == "failed"
    assert "D1" in res["reason"]
    assert res["stages"]["requirements"]["ok"] is False


def test_d1_duplicate_ids_are_not_satisfied(ws, task):
    d = good_design()
    d["requirements"].append(dict(d["requirements"][0]))
    res, counts = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert counts.get("repair", 0) >= 1
    assert any(f["id"] == "requirements_schema" and "duplicate" in f["evidence"]
               for f in res["failures"])


def test_d1_hallucinated_source_fails_validation(ws, task):
    d = good_design()
    d["requirements"][0]["source"] = "spec:999"
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert any(f["id"] == "requirements_source" and f["item"] == "R1"
               for f in res["failures"])


def test_d1_malformed_source_label_fails_validation(ws, task):
    d = good_design()
    d["requirements"][1]["source"] = "invented-source"
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert any(f["id"] == "requirements_source" and f["item"] == "R2"
               for f in res["failures"])


def test_d1_hallucinated_test_source_label_fails_validation(ws, task):
    d = good_design()
    d["requirements"][0]["source"] = "test:test_not_in_visible_suite"
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert any(f["id"] == "requirements_source" and f["item"] == "R1"
               and "visible test" in f["evidence"] for f in res["failures"])


def test_source_problem_accepts_visible_test_and_rejects_hallucinated():
    visible = {"test_one", "test_two"}
    assert design._source_problem("test:test_one", 2, visible) == ""
    assert "visible test" in design._source_problem("test:ghost", 2, visible)
    assert design._source_problem("test:", 2, visible)


def test_d1_markdown_fenced_json_is_parsed_safely(ws, task):
    fenced = ("```json\n"
              + json.dumps({"requirements": good_design()["requirements"]})
              + "\n```")
    res, _ = run_stage(ws, task, overrides={"d1": fenced})
    assert res["status"] == "satisfied", res


def test_d1_transient_malformed_reply_recovers_on_retry(ws, task):
    d = good_design()
    state = {"n": 0}

    def d1_reply(messages, n):
        state["n"] += 1
        if state["n"] == 1:
            return {"content": "not json at all", "timings": {}}
        return {"content": json.dumps({"requirements": d["requirements"]}),
                "timings": {}}

    res, _ = run_stage(ws, task, design_doc=d, overrides={"d1": d1_reply})
    assert res["status"] == "satisfied", res
    calls = res["stages"]["requirements"]["calls"]
    assert len(calls) >= 2
    assert calls[-1]["attempt"] >= 1
    assert res["stages"]["requirements"]["ok"] is True


# ---------------------------------------------------------------------------
# D2 tests (sequential and parallel)
# ---------------------------------------------------------------------------

D2_BAD = [
    ("empty_content", ""),
    ("content_none", {"content": None, "timings": {}}),
    ("reply_none", None),
    ("non_json_prose", "I designed some tests for you."),
    ("truncated_json", '{"tests": [{"id": "W1", "kind": "white"'),
    ("wrong_type_string", '{"tests": "W1"}'),
    ("empty_list", '{"tests": []}'),
    ("missing_fields", '{"tests": [{"id": "W1"}]}'),
    ("non_dict_entry", '{"tests": [42]}'),
]


@pytest.mark.parametrize("label,value", D2_BAD, ids=[x[0] for x in D2_BAD])
def test_d2_malformed_reply_fails_closed(ws, task, label, value):
    res, _ = run_stage(ws, task, overrides={"d2": value})
    assert res["status"] == "failed", (label, res)
    assert "D2" in res["reason"]
    assert res["stages"]["tests"]["ok"] is False
    assert res["stages"]["requirements"]["ok"] is True
    assert len(res["stages"]["tests"]["calls"]) >= 2


def test_d2_chat_fn_exception_is_contained(ws, task):
    def boom(messages, n):
        raise TimeoutError("d2 timed out")

    res, _ = run_stage(ws, task, overrides={"d2": boom})
    assert res["status"] == "failed"
    assert "D2" in res["reason"]
    calls = res["stages"]["tests"]["calls"]
    assert len(calls) >= 2
    assert "TimeoutError" in calls[-1].get("error", "")


def test_d2_markdown_fenced_json_is_parsed_safely(ws, task):
    fenced = ("```json\n"
              + json.dumps({"tests": good_design()["tests"]})
              + "\n```")
    res, _ = run_stage(ws, task, overrides={"d2": fenced})
    assert res["status"] == "satisfied", res


def test_d2_hallucinated_target_fails_validation(ws, task):
    d = good_design()
    d["tests"][0]["target"] = "whack26.pkg.extra:NoSuchSymbol"
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert any(f["id"] == "tests_target" and f["item"] == "W1"
               for f in res["failures"])


def test_d2_duplicate_ids_are_not_satisfied(ws, task):
    d = good_design()
    d["tests"][1]["id"] = "W1"
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert any(f["id"] == "tests_schema" and "duplicate" in f["evidence"]
               for f in res["failures"])


def test_d2_unknown_requirement_reference_fails(ws, task):
    d = good_design()
    d["tests"][0]["requirement"] = "R404"
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert any(f["id"] == "tests_requirement" and f["item"] == "W1"
               for f in res["failures"])


def test_d2_parallel_partial_branch_failure_fails_closed(ws, task):
    d = good_design()

    def d2_partial(messages, n):
        ids = _assigned_ids(messages)
        if ids == ["R1"]:
            return "not json at all"
        tests = [t for t in d["tests"] if t["requirement"] in ids]
        return {"content": json.dumps({"tests": tests}), "timings": {}}

    res, _ = run_stage(ws, task, design_doc=d, overrides={"d2": d2_partial},
                       fanout=2, parallel_ok=lambda: True)
    assert res["status"] == "failed", res
    assert "D2" in res["reason"]
    assert any(s["ok"] is False for s in res["stages"]["tests"]["subagents"])


def test_d2_parallel_out_of_group_tests_are_dropped(ws, task):
    d = good_design()

    def d2_cross_group(messages, n):
        ids = _assigned_ids(messages)
        other = "R2" if "R1" in ids else "R1"
        base = next(t for t in d["tests"] if t["requirement"] == other)
        return {"content": json.dumps({"tests": [dict(base)]}), "timings": {}}

    res, _ = run_stage(ws, task, design_doc=d, overrides={"d2": d2_cross_group},
                       fanout=2, parallel_ok=lambda: True)
    assert res["status"] == "failed", res
    assert "D2" in res["reason"]


def test_d2_parallel_branch_exception_is_contained(ws, task):
    d = good_design()

    def d2_boom(messages, n):
        ids = _assigned_ids(messages)
        if "R2" in ids:
            raise RuntimeError("branch crashed")
        tests = [t for t in d["tests"] if t["requirement"] in ids]
        return {"content": json.dumps({"tests": tests}), "timings": {}}

    res, _ = run_stage(ws, task, design_doc=d, overrides={"d2": d2_boom},
                       fanout=2, parallel_ok=lambda: True)
    assert res["status"] == "failed", res
    assert "D2" in res["reason"]


# ---------------------------------------------------------------------------
# D3 phases
# ---------------------------------------------------------------------------

D3_BAD = [
    ("empty_content", ""),
    ("content_none", {"content": None, "timings": {}}),
    ("reply_none", None),
    ("non_json_prose", "Three phases will do it."),
    ("truncated_json", '{"phases": [{"id": 1, "goal": "half'),
    ("phases_wrong_type", '{"phases": "phase one"}'),
    ("empty_phases", '{"phases": []}'),
    ("missing_goal", '{"phases": [{"id": 1}]}'),
    ("non_dict_entry", '{"phases": [1]}'),
    ("unhashable_phase_id",
     json.dumps({"phases": [{"id": ["bad"], "goal": "g"}]})),
]


@pytest.mark.parametrize("label,value", D3_BAD, ids=[x[0] for x in D3_BAD])
def test_d3_malformed_reply_fails_closed(ws, task, label, value):
    res, _ = run_stage(ws, task, overrides={"d3": value})
    assert res["status"] == "failed", (label, res)
    assert "D3" in res["reason"]
    assert res["stages"]["phases"]["ok"] is False
    assert res["stages"]["tests"]["ok"] is True
    assert len(res["stages"]["phases"]["calls"]) >= 2


def test_d3_chat_fn_exception_is_contained(ws, task):
    def boom(messages, n):
        raise ConnectionError("d3 socket closed")

    res, _ = run_stage(ws, task, overrides={"d3": boom})
    assert res["status"] == "failed"
    assert "D3" in res["reason"]
    calls = res["stages"]["phases"]["calls"]
    assert len(calls) >= 2
    assert "ConnectionError" in calls[-1].get("error", "")


def test_d3_markdown_fenced_json_is_parsed_safely(ws, task):
    d = good_design()
    fenced = ("```json\n"
              + json.dumps({"phases": d["phases"], "invariants": d["invariants"]})
              + "\n```")
    res, _ = run_stage(ws, task, overrides={"d3": fenced})
    assert res["status"] == "satisfied", res


def test_d3_too_few_phases_fails_validation(ws, task):
    d = good_design()
    d["phases"] = d["phases"][:1]
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert any(f["id"] == "phases_schema" and "need >= 3" in f["evidence"]
               for f in res["failures"])


def test_d3_missing_invariants_fails_validation(ws, task):
    d = good_design()
    d["invariants"] = []
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert any(f["id"] == "plan_invariants" for f in res["failures"])


def test_d3_hallucinated_clause_and_test_refs_fail(ws, task):
    d = good_design()
    d["phases"][0]["clauses"] = ["R999"]
    d["phases"][0]["tests"] = ["W999"]
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    ids = {f["id"] for f in res["failures"]}
    assert {"phases_clauses", "phases_tests"} <= ids


def test_d3_hallucinated_file_ref_fails(ws, task):
    d = good_design()
    d["phases"][2]["files"] = ["whack26/pkg/missing.py"]
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert any(f["id"] == "phases_files" and "missing.py" in f["evidence"]
               for f in res["failures"])


def test_d3_duplicate_phase_ids_fail(ws, task):
    d = good_design()
    d["phases"][1]["id"] = 1
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert any(f["id"] == "phases_schema" and "duplicate phase ids" in f["evidence"]
               for f in res["failures"])


def test_d3_non_list_depends_on_does_not_crash(ws, task):
    d = good_design()
    d["phases"][0]["depends_on"] = 5
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert any(f["id"] == "phases_deps" and "must be a list" in f["evidence"]
               for f in res["failures"])


def test_d3_dependency_cycle_fails(ws, task):
    d = good_design()
    d["phases"][0]["depends_on"] = [3]
    d["phases"][2]["depends_on"] = [1]
    res, _ = run_stage(ws, task, design_doc=d)
    assert res["status"] == "tradeoff"
    assert any(f["id"] == "phases_deps" and "cycle" in f["evidence"]
               for f in res["failures"])


# ---------------------------------------------------------------------------
# Alignment / design supervisor
# ---------------------------------------------------------------------------

ALIGN_BAD = [
    ("empty_content", ""),
    ("content_none", {"content": None, "timings": {}}),
    ("reply_none", None),
    ("non_json_prose", "Looks aligned to me."),
    ("truncated_json", '{"issues": [{"item": "W1"'),
    ("empty_object", "{}"),
    ("wrong_issues_type", '{"verdict": "mismatch", "issues": "bad", "questions": []}'),
    ("unknown_verdict", '{"verdict": "maybe", "issues": [], "questions": []}'),
    ("non_dict_reply", ["not", "a", "reply"]),
]


@pytest.mark.parametrize("label,value", ALIGN_BAD, ids=[x[0] for x in ALIGN_BAD])
def test_alignment_malformed_reply_fails_closed(ws, task, label, value):
    res, _ = run_stage(ws, task, overrides={"align": value})
    assert res["status"] == "failed", (label, res)
    assert "supervisor" in res["reason"].lower()
    assert len(res["supervisor"]["calls_meta"]) >= 2


def test_alignment_empty_object_fails_closed_not_satisfied(ws, task):
    res, _ = run_stage(ws, task, overrides={"align": "{}"})
    assert res["status"] == "failed", res
    assert res["status"] != "satisfied"
    assert "supervisor" in res["reason"].lower()
    calls = res["supervisor"]["calls_meta"]
    assert len(calls) >= 2
    assert calls[-1]["attempt"] >= 1
    assert any(c.get("empty_obj") for c in calls)


@pytest.mark.parametrize("reply", [
    {"verdict": "aligned", "issues": [], "questions": []},
    {"issues": [], "questions": []},
], ids=["with_verdict", "lists_only"])
def test_alignment_valid_aligned_reply_still_succeeds(ws, task, reply):
    res, _ = run_stage(ws, task, overrides={"align": json.dumps(reply)})
    assert res["status"] == "satisfied", res
    assert res["supervisor"]["calls"] == 1
    calls = res["supervisor"]["calls_meta"]
    assert len(calls) == 1
    assert calls[0]["attempt"] == 0
    assert calls[0]["empty_obj"] is False


@pytest.mark.parametrize("bad", ["{}", "not json"], ids=["empty_object", "non_json"])
def test_alignment_transient_bad_reply_recovers_on_retry(ws, task, bad):
    state = {"n": 0}

    def align_reply(messages, n):
        state["n"] += 1
        if state["n"] == 1:
            return bad
        return {"content": json.dumps(
            {"verdict": "aligned", "issues": [], "questions": []}), "timings": {}}

    res, _ = run_stage(ws, task, overrides={"align": align_reply})
    assert res["status"] == "satisfied", res
    calls = res["supervisor"]["calls_meta"]
    assert len(calls) >= 2
    assert calls[-1]["attempt"] >= 1
    assert res["supervisor"]["calls"] == 1


def test_alignment_chat_fn_exception_is_contained(ws, task):
    def boom(messages, n):
        raise RuntimeError("supervisor crashed")

    res, _ = run_stage(ws, task, overrides={"align": boom})
    assert res["status"] == "failed"
    assert "supervisor" in res["reason"].lower()
    calls_meta = res["supervisor"]["calls_meta"]
    assert len(calls_meta) >= 2
    assert "RuntimeError" in calls_meta[-1].get("error", "")


def test_alignment_mismatch_without_valid_issue_is_tradeoff(ws, task):
    raw = {"verdict": "mismatch", "issues": [], "questions": []}
    res, _ = run_stage(ws, task, overrides={"align": json.dumps(raw)})
    assert res["status"] == "tradeoff", res
    assert any(f["id"] == "alignment" for f in res["failures"])
    assert res["options"]


def test_alignment_mismatch_with_fabricated_quote_is_tradeoff(ws, task):
    raw = {"verdict": "mismatch", "issues": [{
        "item": "W1", "quote": "a quote that appears nowhere in the spec",
        "why": "fabricated"}], "questions": []}
    res, _ = run_stage(ws, task, overrides={"align": json.dumps(raw)})
    assert res["status"] == "tradeoff", res
    assert res["supervisor"]["issues_dropped"] >= 1
    assert any(f["id"] == "alignment" for f in res["failures"])


def test_alignment_mismatch_with_unknown_item_is_tradeoff(ws, task):
    raw = {"verdict": "mismatch", "issues": [{
        "item": "NOPE", "quote": "The cache must honour TTL on read and expire stale rows.",
        "why": "unknown id"}], "questions": []}
    res, _ = run_stage(ws, task, overrides={"align": json.dumps(raw)})
    assert res["status"] == "tradeoff", res
    assert res["supervisor"]["issues_dropped"] >= 1


def test_alignment_non_dict_questions_do_not_crash_and_fail_closed(ws, task):
    raw = {"verdict": "questions", "issues": [], "questions": ["junk", 7, None]}
    res, _ = run_stage(ws, task, overrides={"align": json.dumps(raw)})
    assert res["status"] == "failed", res
    assert "question" in res["reason"].lower()


def test_alignment_non_list_question_options_do_not_crash(ws, task):
    raw = {"verdict": "questions", "issues": [], "questions": [{
        "item": "R1", "text": "Which TTL boundary should apply?",
        "options": 42, "why": "ambiguous"}]}
    res, _ = run_stage(ws, task, overrides={"align": json.dumps(raw)})
    assert res["status"] == "needs_clarification", res
    assert len(res["questions"]) == 1
    assert res["questions"][0]["options"] == []


def test_alignment_parallel_critic_failure_fails_closed(ws, task):
    d = good_design()

    def align_critic(messages, n):
        system = messages[0]["content"]
        if _critic_focus("coverage") in system:
            return "not json"
        return {"content": json.dumps(
            {"verdict": "aligned", "issues": [], "questions": []}), "timings": {}}

    res, _ = run_stage(ws, task, design_doc=d, overrides={"align": align_critic},
                       fanout=3, parallel_ok=lambda: True)
    assert res["status"] == "failed", res
    assert "supervisor" in res["reason"].lower()
    assert res["supervisor"]["critic_subagents"] == 3


@pytest.mark.parametrize("mode", ["one", "all"])
def test_alignment_parallel_empty_object_fails_closed(ws, task, mode):
    d = good_design()
    phases_focus = _critic_focus("phases")

    def align_critic(messages, n):
        system = messages[0]["content"]
        if mode == "all" or phases_focus in system:
            return "{}"
        return {"content": json.dumps(
            {"verdict": "aligned", "issues": [], "questions": []}), "timings": {}}

    res, _ = run_stage(ws, task, design_doc=d, overrides={"align": align_critic},
                       fanout=3, parallel_ok=lambda: True)
    assert res["status"] == "failed", res
    assert "supervisor" in res["reason"].lower()
    assert res["supervisor"]["critic_subagents"] == 3
    calls = res["supervisor"]["calls_meta"]
    assert calls and any(c.get("empty_obj") for c in calls)


def test_alignment_parallel_branch_exception_is_contained(ws, task):
    d = good_design()

    def align_critic(messages, n):
        system = messages[0]["content"]
        if _critic_focus("phases") in system:
            raise RuntimeError("critic crashed")
        return {"content": json.dumps(
            {"verdict": "aligned", "issues": [], "questions": []}), "timings": {}}

    res, _ = run_stage(ws, task, design_doc=d, overrides={"align": align_critic},
                       fanout=3, parallel_ok=lambda: True)
    assert res["status"] == "failed", res
    assert "supervisor" in res["reason"].lower()


# ---------------------------------------------------------------------------
# Repair (model_repair) - deterministic failures and alignment repairs
# ---------------------------------------------------------------------------

REPAIR_BAD = [
    ("empty_content", ""),
    ("content_none", {"content": None, "timings": {}}),
    ("reply_none", None),
    ("non_json_prose", "I fixed it, trust me."),
    ("truncated_json", '{"phases": [{"id": 1'),
    ("empty_requirements", '{"requirements": []}'),
    ("empty_tests", '{"tests": []}'),
    ("empty_phases", '{"phases": []}'),
    ("empty_invariants", '{"invariants": []}'),
    ("wrong_section_type", '{"requirements": "all fixed"}'),
]


@pytest.mark.parametrize("label,value", REPAIR_BAD, ids=[x[0] for x in REPAIR_BAD])
def test_repair_malformed_or_empty_section_fails_closed(ws, task, label, value):
    res, counts = run_stage(ws, task, design_doc=bad_design(),
                            overrides={"repair": value}, supervisor=False)
    assert res["status"] == "tradeoff", (label, res)
    assert "repair" in res["reason"].lower()
    assert counts.get("repair", 0) >= 2
    # Destructive empty-section repairs are rejected, so the original design survives.
    assert len(res["design"]["requirements"]) == 2
    assert len(res["design"]["tests"]) == 2
    assert len(res["design"]["phases"]) == 3
    assert res["design"]["invariants"] == good_design()["invariants"]


def test_repair_chat_fn_exception_is_contained(ws, task):
    def boom(messages, n):
        raise RuntimeError("repair server error")

    res, counts = run_stage(ws, task, design_doc=bad_design(),
                            overrides={"repair": boom}, supervisor=False)
    assert res["status"] == "tradeoff"
    assert counts.get("repair", 0) >= 2
    assert len(res["repair_calls"]) >= 2
    assert "RuntimeError" in res["repair_calls"][-1].get("error", "")


def test_repair_invariants_only_succeeds_and_preserves_other_sections(ws, task):
    d = good_design()
    d["invariants"] = []
    new_invariants = ["helper(x) keeps existing behavior", "helper(x) returns x"]
    res, counts = run_stage(
        ws, task, design_doc=d,
        overrides={"repair": json.dumps({"invariants": new_invariants})},
        supervisor=False)
    assert res["status"] == "satisfied", res
    assert res["design"]["invariants"] == new_invariants
    assert len(res["design"]["requirements"]) == len(d["requirements"])
    assert len(res["design"]["tests"]) == len(d["tests"])
    assert len(res["design"]["phases"]) == len(d["phases"])
    assert counts.get("repair", 0) >= 1


def test_repair_invariants_only_invalid_still_fails_closed(ws, task):
    d = good_design()
    d["invariants"] = []
    res, _ = run_stage(
        ws, task, design_doc=d,
        overrides={"repair": json.dumps({"invariants": [""]})},
        supervisor=False)
    assert res["status"] == "tradeoff", res
    assert any(f["id"] == "plan_invariants" for f in res["failures"])


def test_repair_transient_bad_reply_then_invariants_only_repair_succeeds(ws, task):
    d = good_design()
    d["invariants"] = []
    state = {"n": 0}

    def repair_reply(messages, n):
        state["n"] += 1
        if state["n"] == 1:
            return "not json"
        return {"content": json.dumps({"invariants": ["helper(x) returns x"]}),
                "timings": {}}

    res, _ = run_stage(ws, task, design_doc=d,
                       overrides={"repair": repair_reply}, supervisor=False)
    assert res["status"] == "satisfied", res
    assert res["design"]["invariants"] == ["helper(x) returns x"]
    assert len(res["repair_calls"]) >= 2
    assert res["repair_calls"][-1]["attempt"] >= 1


def test_repair_no_change_fails_closed(ws, task):
    bad = bad_design()
    res, counts = run_stage(ws, task, design_doc=bad,
                            overrides={"repair": json.dumps(bad)},
                            supervisor=False)
    assert res["status"] == "tradeoff"
    assert "no change" in res["reason"]
    assert counts.get("repair", 0) == 1


def test_repair_destructive_single_phase_does_not_pass_validation(ws, task):
    one_phase = {"phases": [{
        "id": 1, "goal": "only phase", "files": ["whack26/pkg/mod.py"],
        "clauses": ["R1"], "tests": ["W1"], "depends_on": []}]}
    res, counts = run_stage(ws, task, design_doc=bad_design(),
                            overrides={"repair": json.dumps(one_phase)},
                            supervisor=False)
    assert res["status"] == "tradeoff", res
    assert counts.get("repair", 0) >= 1
    assert any(f["id"] == "phases_schema" for f in res["failures"])
    assert not any(f.get("id") == "design_checks" for f in res["failures"])


def test_repair_wrong_entry_types_do_not_pass(ws, task):
    broken = {"requirements": ["not an object"]}
    res, _ = run_stage(ws, task, design_doc=bad_design(),
                       overrides={"repair": json.dumps(broken)},
                       supervisor=False)
    assert res["status"] == "tradeoff", res
    assert any(f["id"] == "requirements_schema" for f in res["failures"])


def test_repair_unhashable_phase_id_does_not_crash(ws, task):
    raw = {"phases": [{
        "id": ["bad"], "goal": "g", "files": ["whack26/pkg/mod.py"],
        "clauses": ["R1"], "tests": ["W1"], "depends_on": []}]}
    res, _ = run_stage(ws, task, design_doc=bad_design(),
                       overrides={"repair": json.dumps(raw)},
                       supervisor=False)
    assert res["status"] == "tradeoff", res
    assert any(f["id"] == "phases_schema" and "scalar" in f["evidence"]
               for f in res["failures"])


def test_repair_non_list_depends_on_does_not_crash(ws, task):
    d = bad_design()
    phases = copy.deepcopy(good_design()["phases"])
    phases[0]["depends_on"] = 5
    res, _ = run_stage(ws, task, design_doc=d,
                       overrides={"repair": json.dumps({"phases": phases})},
                       supervisor=False)
    assert res["status"] == "tradeoff", res
    assert any(f["id"] == "phases_deps" for f in res["failures"])


def _alignment_issue_reply():
    return {
        "verdict": "mismatch",
        "issues": [{
            "item": "W1",
            "quote": "The cache must honour TTL on read and expire stale rows.",
            "why": "W1 does not pin TTL expiry",
        }],
        "questions": [],
    }


def test_alignment_repair_empty_section_fails_closed(ws, task):
    res, _ = run_stage(ws, task,
                       overrides={"align": json.dumps(_alignment_issue_reply()),
                                  "repair": '{"requirements": []}'})
    assert res["status"] == "tradeoff", res
    assert "alignment repair" in res["reason"].lower()
    assert len(res["design"]["requirements"]) == 2


def test_alignment_repair_unparseable_fails_closed(ws, task):
    res, _ = run_stage(ws, task,
                       overrides={"align": json.dumps(_alignment_issue_reply()),
                                  "repair": "not json"})
    assert res["status"] == "tradeoff", res
    assert "alignment repair" in res["reason"].lower()


def test_alignment_repair_no_change_fails_closed(ws, task):
    res, _ = run_stage(ws, task,
                       overrides={"align": json.dumps(_alignment_issue_reply()),
                                  "repair": json.dumps(good_design())})
    assert res["status"] == "tradeoff", res
    assert "alignment repair" in res["reason"].lower()


def test_alignment_repair_destructive_section_breaks_validation(ws, task):
    destructive = {"requirements": [{
        "id": "R1", "text": "x", "source": "invented-source",
        "oracle": "relation"}]}
    res, _ = run_stage(ws, task,
                       overrides={"align": json.dumps(_alignment_issue_reply()),
                                  "repair": json.dumps(destructive)})
    assert res["status"] == "tradeoff", res
    assert "broke deterministic checks" in res["reason"].lower()
    assert any(f["id"] == "requirements_source" for f in res["failures"])


def test_alignment_repair_invariants_only_succeeds(ws, task):
    state = {"n": 0}

    def align_reply(messages, n):
        state["n"] += 1
        if state["n"] == 1:
            return {"content": json.dumps(_alignment_issue_reply()), "timings": {}}
        return {"content": json.dumps(
            {"verdict": "aligned", "issues": [], "questions": []}), "timings": {}}

    new_invariants = ["helper(x) returns x (alignment)", "Box exposes run returning 1 (alignment)"]
    res, _ = run_stage(
        ws, task,
        overrides={"align": align_reply,
                   "repair": json.dumps({"invariants": new_invariants})})
    assert res["status"] == "satisfied", res
    assert res["design"]["invariants"] == new_invariants
    assert len(res["design"]["requirements"]) == 2
    assert len(res["design"]["tests"]) == 2
    assert len(res["design"]["phases"]) == 3


def test_alignment_repair_exception_is_contained(ws, task):
    def boom(messages, n):
        raise RuntimeError("repair crashed")

    res, _ = run_stage(ws, task,
                       overrides={"align": json.dumps(_alignment_issue_reply()),
                                  "repair": boom})
    assert res["status"] == "tradeoff", res
    assert "alignment repair" in res["reason"].lower()


# ---------------------------------------------------------------------------
# shared helper robustness
# ---------------------------------------------------------------------------

def test_parse_lenient_non_string_inputs_return_none():
    for value in (None, 123, {"a": 1}, ["{}"]):
        assert design._parse_lenient(value) is None


def test_stage_ask_contains_chat_fn_failures_and_malformed_replies():
    def boom(messages, n):
        raise ValueError("bad transport")

    obj, calls = design._stage_ask(
        boom,
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}],
        50, lambda o: isinstance(o.get("x"), int))
    assert obj is None
    assert len(calls) >= 2
    assert all(c["raw_head"] == "" for c in calls)
    assert all("ValueError" in c.get("error", "") for c in calls)

    obj2, calls2 = design._stage_ask(
        lambda messages, n: ["not", "dict"],
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}],
        50, lambda o: True)
    assert obj2 is None and len(calls2) >= 2
