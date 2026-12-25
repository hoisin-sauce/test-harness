"""Tests for tools/design.py (design mode) using LS3's task and a fake model.

Run from the tools directory with the gate interpreter (it has pytest):
    python -m pytest -q test_design.py
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import design  # noqa: E402

ROOT = TOOLS.parent
_REAL_BENCH = Path(r"Z:\ivy-harness\research\bench")
REPO = ROOT.parent / "whack-26"
if not REPO.exists():
    REPO = _REAL_BENCH / "whack-26"
_REAL_ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
_TASK_ROOT = ROOT / "buildchain" / "longscope"
if not _TASK_ROOT.exists():
    _TASK_ROOT = _REAL_ROOT / "buildchain" / "longscope"
TASK = _TASK_ROOT / "ls3"


@pytest.fixture(scope="module")
def ws(tmp_path_factory) -> Path:
    dest = tmp_path_factory.mktemp("design-ws")
    shutil.copytree(REPO / "whack26", dest / "whack26",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (dest / "tests").mkdir()
    shutil.copy2(TASK / "visible" / "test_ls3_api.py",
                 dest / "tests" / "test_ls_visible_test_ls3_api.py")
    return dest


@pytest.fixture(autouse=True)
def _isolate_standard_answers(ws):
    """Keep the module-scoped workspace free of answers from earlier tests."""
    p = ws / "tests" / "answers.json"
    if p.exists():
        p.unlink()
    yield
    if p.exists():
        p.unlink()


@pytest.fixture(scope="module")
def task() -> dict:
    t = json.loads((TASK / "task.json").read_text(encoding="utf-8"))
    t["visible_test_paths"] = ["tests/test_ls_visible_test_ls3_api.py"]
    return t


def good_design() -> dict:
    return {
        "requirements": [
            {"id": "R1", "text": "schema namespace isolates get/put", "source": "spec:0",
             "oracle": "relation"},
            {"id": "R2", "text": "TTL expiry is a miss", "source": "spec:1", "oracle": "relation"},
            {"id": "R3", "text": "invalidate matches the stored source", "source": "spec:2",
             "oracle": "relation"},
            {"id": "R4", "text": "pipeline passes the schema version", "source": "spec:3",
             "oracle": "contract"},
            {"id": "R5", "text": "visible API surface is preserved", "source": "spec:3",
             "oracle": "contract"},
        ],
        "tests": [
            {"id": "W1", "kind": "white", "requirement": "R1",
             "target": "whack26.research.cache:ResearchCache.get", "oracle": "relation",
             "assertion": "two schemas never see each other's rows", "covers": []},
            {"id": "B1", "kind": "black", "requirement": "R1",
             "target": "whack26.research.cache:ResearchCache", "oracle": "relation",
             "assertion": "constructing with a schema isolates instances",
             "covers": ["test_constructor_schema_isolates_instances"]},
            {"id": "W2", "kind": "white", "requirement": "R2",
             "target": "whack26.research.cache:ResearchCache.get", "oracle": "naive",
             "assertion": "an expired row is not returned online", "covers": []},
            {"id": "W3", "kind": "white", "requirement": "R3",
             "target": "whack26.research.cache:ResearchCache.invalidate", "oracle": "relation",
             "assertion": "invalidate removes only the matching source", "covers": []},
            {"id": "B2", "kind": "black", "requirement": "R3",
             "target": "whack26.research.cache:ResearchCache.invalidate", "oracle": "relation",
             "assertion": "other sources survive an invalidation",
             "covers": ["test_prefix_invalidation_removes_source_rows"]},
            {"id": "B3", "kind": "black", "requirement": "R4",
             "target": "whack26.research.pipeline:source_catalog", "oracle": "contract",
             "assertion": "the pipeline exposes the schema-wired cache", "covers": []},
            {"id": "B4", "kind": "black", "requirement": "R5",
             "target": "whack26.research.cache:ResearchCache", "oracle": "contract",
             "assertion": "the cache API surface still exists", "covers": ["test_cache_api"]},
        ],
        "phases": [
            {"id": 1, "goal": "schema and TTL", "files": ["whack26/research/cache.py"],
             "clauses": ["R1", "R2"], "tests": ["W1", "B1", "W2"], "depends_on": []},
            {"id": 2, "goal": "prefix invalidation", "files": ["whack26/research/cache.py"],
             "clauses": ["R3"], "tests": ["W3", "B2"], "depends_on": [1]},
            {"id": 3, "goal": "pipeline wiring and API surface",
             "files": ["whack26/research/pipeline.py"],
             "clauses": ["R4", "R5"], "tests": ["B3", "B4"], "depends_on": [1]},
        ],
        "invariants": [
            "ResearchCache.get and ResearchCache.put isolate rows by schema",
            "ResearchCache.get treats expired rows as misses online",
            "ResearchCache.invalidate deletes only rows matching source prefix",
            "source_catalog exposes the schema-wired pipeline surface",
        ],
        "api_contract": {
            "exports": [
                {"module": "whack26.research.cache", "symbol": "ResearchCache",
                 "kind": "class",
                 "signature": "ResearchCache(path, *, schema=None, offline=False, refresh=False, now=None)",
                 "parameters": {
                     "path": "sqlite database path or :memory:",
                     "schema": "schema namespace applied by get and put",
                     "offline": "whether stale rows are served while offline",
                     "refresh": "force a cache miss when online",
                     "now": "injected clock callable returning the current datetime",
                 },
                 "returns": "ResearchCache instance", "raises": [],
                 "behavior": [
                     "schema namespaces isolate get/put rows between instances",
                     "TTL checks use the injected now clock",
                 ],
                 "contract_refs": ["R1", "R2", "R5"],
                 "testability": "use a temporary sqlite path and inject now clock; no network"},
                {"module": "whack26.research.cache", "symbol": "ResearchCache.get",
                 "kind": "method", "signature": "get(self, key)",
                 "parameters": {"key": "cache key to look up"},
                 "returns": "CachedResponse for a live row else None", "raises": [],
                 "behavior": [
                     "expired rows are misses online",
                     "rows are filtered by the instance schema namespace",
                 ],
                 "contract_refs": ["R1", "R2"],
                 "testability": "in-memory sqlite with injected clock"},
                {"module": "whack26.research.cache", "symbol": "ResearchCache.put",
                 "kind": "method",
                 "signature": "put(self, key, *, dataset_id, source, query, status, body, ttl_seconds)",
                 "parameters": {
                     "key": "cache key to store",
                     "dataset_id": "dataset identifier",
                     "source": "source name stored on the row",
                     "query": "query text stored on the row",
                     "status": "upstream HTTP status",
                     "body": "serialized response body",
                     "ttl_seconds": "row time-to-live in seconds",
                 },
                 "returns": "None", "raises": [],
                 "behavior": ["persists a row under the instance schema namespace"],
                 "contract_refs": ["R1"],
                 "testability": "in-memory sqlite; no network"},
                {"module": "whack26.research.cache", "symbol": "ResearchCache.invalidate",
                 "kind": "method", "signature": "invalidate(self, prefix=None)",
                 "parameters": {"prefix": "stored source prefix to delete; None deletes all"},
                 "returns": "None", "raises": [],
                 "behavior": ["deletes rows whose stored source matches the prefix"],
                 "contract_refs": ["R3"],
                 "testability": "in-memory sqlite; no network"},
                {"module": "whack26.research.pipeline", "symbol": "source_catalog",
                 "kind": "function", "signature": "source_catalog()",
                 "parameters": {},
                 "returns": "catalog mapping", "raises": [],
                 "behavior": ["exposes the schema-wired cache surface"],
                 "contract_refs": ["R4"],
                 "testability": "pure dict result; no network"},
            ],
            "testability": ["use temporary sqlite paths, injected clocks, and no real network"],
        },
    }


def _fails(design_doc, task, ws) -> list[dict]:
    return [f for f in design.design_check(design_doc, task, ws) if not f.get("ok", True)]


# ---------------------------------------------------------------------------
# deterministic validator
# ---------------------------------------------------------------------------

def test_good_design_validates(task, ws):
    res = design.design_check(good_design(), task, ws)
    assert res == [{"id": "design_checks", "ok": True}]


def test_uncovered_requirement_fails(task, ws):
    d = good_design()
    d["requirements"].append({"id": "R9", "text": "unmapped requirement", "source": "spec:3",
                              "oracle": "contract"})
    fails = _fails(d, task, ws)
    rules = {(f["id"], f["item"]) for f in fails}
    assert ("requirements_tested", "R9") in rules
    assert ("requirements_phased", "R9") in rules


def test_uncovered_visible_test_fails(task, ws):
    d = good_design()
    for t in d["tests"]:
        t["covers"] = []
    fails = _fails(d, task, ws)
    items = {f["item"] for f in fails if f["id"] == "visible_coverage"}
    assert items == {"test_cache_api", "test_constructor_schema_isolates_instances",
                     "test_prefix_invalidation_removes_source_rows"}


def test_unknown_target_fails(task, ws):
    d = good_design()
    d["tests"][2]["target"] = "whack26.research.arxiv:NoSuchThing"
    fails = _fails(d, task, ws)
    assert any(f["id"] == "tests_target" and f["item"] == "W2" for f in fails)


def test_phase_cycle_fails(task, ws):
    d = good_design()
    d["phases"][0]["depends_on"] = [3]
    d["phases"][2]["depends_on"] = [1]
    fails = _fails(d, task, ws)
    assert any(f["id"] == "phases_deps" and "cycle" in f["evidence"] for f in fails)


def test_missing_required_file_fails(task, ws):
    d = good_design()
    d["phases"][2]["files"] = ["whack26/research/cache.py"]
    fails = _fails(d, task, ws)
    assert any(f["id"] == "phases_files" and "pipeline.py" in f["evidence"] for f in fails)


def test_tautological_or_missing_kind_fails(task, ws):
    d = good_design()
    for t in d["tests"]:
        t["kind"] = "white"
    fails = _fails(d, task, ws)
    assert any(f["id"] == "tests_kinds" and f["item"] == "black" for f in fails)


# ---------------------------------------------------------------------------
# supervisor citation filter
# ---------------------------------------------------------------------------

def test_supervisor_keeps_only_quoted_issues(task, ws):
    d = good_design()
    spec = "\n".join(task["spec"])
    visible = (ws / "tests" / "test_ls_visible_test_ls3_api.py").read_text(encoding="utf-8")
    raw = [
        {"item": "W2", "quote": "Honour TTL on read (entries older than ttl_seconds are misses and are removed or ignored).",
         "why": "W2 does not test offline stale rows"},
        {"item": "W2", "quote": "this text is not in the spec at all", "why": "fabricated"},
        {"item": "NOPE", "quote": "Honour TTL on read", "why": "unknown id"},
        {"item": "W2", "quote": "TTL", "why": "too short to be a citation"},
    ]
    kept, dropped = design.filter_supervisor_issues(raw, spec, visible, d)
    assert [k["item"] for k in kept] == ["W2"]
    assert len(dropped) == 3


# ---------------------------------------------------------------------------
# staged generation with a fake model
# ---------------------------------------------------------------------------

def make_fake(design_doc: dict, *, d1_fail_first: bool = False, d3_fail: bool = False,
              supervisor_issue: bool = False, alignment_fn=None):
    state = {"d1": 0, "supervisor": 0}

    def fake(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            state["d1"] += 1
            if d1_fail_first and state["d1"] == 1:
                return {"content": "not json at all", "timings": {"prompt_n": 10, "predicted_n": 5}}
            return {"content": json.dumps({"requirements": design_doc["requirements"]}),
                    "timings": {"prompt_n": 100, "predicted_n": 200}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            _c = good_design()
            return {"content": json.dumps({"api_contract": _c["api_contract"],
                                            "invariants": _c["invariants"]}),
                    "timings": {"prompt_n": 120, "predicted_n": 180}}
        if "white-box and black-box" in system:
            return {"content": json.dumps({"tests": design_doc["tests"]}),
                    "timings": {"prompt_n": 150, "predicted_n": 300}}
        if "planning the phases" in system:
            if d3_fail:
                return {"content": "nope", "timings": {"prompt_n": 10, "predicted_n": 5}}
            return {"content": json.dumps({"phases": design_doc["phases"],
                                            "invariants": design_doc["invariants"]}),
                    "timings": {"prompt_n": 200, "predicted_n": 250}}
        if "repairing a design" in system:
            state["supervisor"] += 1
            fixed = copy.deepcopy(design_doc)
            fixed["invariants"] = [fixed["invariants"][0] + "-v2"]
            return {"content": json.dumps(fixed),
                    "timings": {"prompt_n": 200, "predicted_n": 300}}
        if "reviewing a design" in system:
            state["supervisor"] += 1
            if alignment_fn is not None:
                return {"content": json.dumps(alignment_fn(messages)),
                        "timings": {"prompt_n": 100, "predicted_n": 60}}
            user = messages[1]["content"]
            if "-v2" in user or not supervisor_issue:
                return {"content": json.dumps({"verdict": "aligned", "issues": [], "questions": []}),
                        "timings": {"prompt_n": 100, "predicted_n": 20}}
            return {"content": json.dumps({"verdict": "mismatch", "issues": [{
                "item": "R2",
                "quote": "Honour TTL on read (entries older than ttl_seconds are misses and are removed or ignored).",
                "why": "the design does not pin the expired-row behaviour"}], "questions": []}),
                "timings": {"prompt_n": 100, "predicted_n": 60}}
        return {"content": "{}", "timings": {}}

    return fake


def test_staged_generation_with_fake_model(task, ws):
    res = design.run_design_stage(ws, task, make_fake(good_design()), supervisor=True)
    assert res["status"] == "satisfied", res
    assert len(res["design"]["requirements"]) == 5
    assert len(res["design"]["tests"]) == 7
    assert len(res["design"]["phases"]) == 3
    assert res["stages"]["requirements"]["ok"]
    assert res["stages"]["tests"]["ok"]
    assert res["stages"]["phases"]["ok"]
    assert res["supervisor"]["calls"] == 1
    assert res["supervisor"]["kept"] == 0


def test_stage_shape_retry(task, ws):
    seen = []
    inner = make_fake(good_design(), d1_fail_first=True)

    def capture(messages, n):
        seen.append(messages[-1]["content"])
        return inner(messages, n)

    res = design.run_design_stage(ws, task, capture)
    assert res["status"] == "satisfied"
    assert len(res["stages"]["requirements"]["calls"]) == 2
    retries = [m for m in seen if "did not match the required JSON shape" in m]
    assert retries, "the retry must carry a shape correction"
    assert "SPEC:" in retries[0], "the retry must keep the original task prompt"
    assert '"requirements"' in retries[0]


def test_unparseable_stage_stops_before_coding(task, ws):
    res = design.run_design_stage(ws, task, make_fake(good_design(), d3_fail=True))
    assert res["status"] == "failed"
    assert "D3" in res["reason"]


def test_supervisor_issue_is_repaired_with_citation(task, ws):
    res = design.run_design_stage(ws, task, make_fake(good_design(), supervisor_issue=True),
                                  supervisor=True)
    assert res["status"] == "satisfied", res
    assert res["supervisor"]["kept"] == 1
    assert res["rounds"] >= 2
    assert res["design"]["invariants"][0].endswith("-v2")


def test_section_only_repair_merges_into_the_design(task, ws):
    bad = good_design()
    bad["phases"][2]["files"] = ["whack26/research/cache.py"]
    fixed_phases = good_design()["phases"]
    calls = {"repair": 0}

    def fake(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": bad["requirements"]}), "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            _c = good_design()
            return {"content": json.dumps({"api_contract": _c["api_contract"],
                                            "invariants": _c["invariants"]}),
                    "timings": {"prompt_n": 120, "predicted_n": 180}}
        if "white-box and black-box" in system:
            return {"content": json.dumps({"tests": bad["tests"]}), "timings": {}}
        if "planning the phases" in system:
            return {"content": json.dumps({"phases": bad["phases"],
                                            "invariants": bad["invariants"]}), "timings": {}}
        if "repairing a design" in system:
            calls["repair"] += 1
            return {"content": json.dumps({"phases": fixed_phases}), "timings": {}}
        return {"content": json.dumps({"issues": []}), "timings": {}}

    res = design.run_design_stage(ws, task, fake, supervisor=False)
    assert res["status"] == "satisfied", res
    assert calls["repair"] == 1
    assert len(res["design"]["requirements"]) == 5
    assert len(res["design"]["tests"]) == 7


def test_invalid_design_escalates_tradeoff(task, ws):
    bad = good_design()
    bad["phases"][2]["files"] = ["whack26/research/cache.py"]  # pipeline.py uncovered

    def fake(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": bad["requirements"]}), "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            _c = good_design()
            return {"content": json.dumps({"api_contract": _c["api_contract"],
                                            "invariants": _c["invariants"]}),
                    "timings": {"prompt_n": 120, "predicted_n": 180}}
        if "white-box and black-box" in system:
            return {"content": json.dumps({"tests": bad["tests"]}), "timings": {}}
        if "planning the phases" in system:
            return {"content": json.dumps({"phases": bad["phases"],
                                            "invariants": bad["invariants"]}), "timings": {}}
        if "repairing a design" in system:
            return {"content": json.dumps(bad), "timings": {}}
        return {"content": json.dumps({"issues": []}), "timings": {}}

    res = design.run_design_stage(ws, task, fake, supervisor=False)
    assert res["status"] == "tradeoff"
    assert res["options"]
    assert res["design"] is not None
    assert any(f["id"] == "phases_files" for f in res["failures"])


# ---------------------------------------------------------------------------
# clarifying questions and the answer round trip
# ---------------------------------------------------------------------------

def test_alignment_question_stops_before_coding(task, ws):
    asks = {"n": 0}

    def alignment(messages):
        asks["n"] += 1
        return {"verdict": "questions", "issues": [], "questions": [{
            "item": "R2",
            "text": "Should invalidate(prefix) match the stored source or the hashed key?",
            "options": ["stored source", "hashed key"],
            "why": "the spec says matching keys but the visible test checks source",
            "quote": "Add ResearchCache.invalidate(prefix=None) that deletes matching keys only."}]}

    res = design.run_design_stage(ws, task, make_fake(good_design(), alignment_fn=alignment))
    assert res["status"] == "needs_clarification", res
    assert asks["n"] == 1
    assert len(res["questions"]) == 1
    q = res["questions"][0]
    assert q["id"] == "Q1" and "stored source" in q["options"]
    assert res["design"]["phases"]
    assert not res["repair_calls"]


def test_clarification_answers_are_injected_into_every_stage(task, ws):
    seen = []
    inner = make_fake(good_design())

    def capture(messages, n):
        seen.append((messages[0]["content"], messages[1]["content"]))
        return inner(messages, n)

    clar = [{"id": "Q1", "question": "What should invalidate match?",
             "answer": "the stored source column, not the hashed key"}]
    res = design.run_design_stage(ws, task, capture, clarifications=clar)
    assert res["status"] == "satisfied", res
    assert res["clarifications"] == clar
    for tag in ("designing a Python change", "designing white-box",
                "planning the phases", "reviewing a design"):
        mine = [user for system, user in seen if tag in system]
        assert mine, tag
        assert all("RESOLVED CLARIFICATIONS" in user for user in mine), tag
        assert all("the stored source column" in user for user in mine), tag


def test_answered_question_is_dropped_not_reasked(task, ws):
    def alignment(messages):
        return {"verdict": "questions", "issues": [], "questions": [{
            "text": "Which column should invalidate match?",
            "options": ["source", "key"]}]}

    clar = [{"id": "Q1", "question": "Which column should invalidate match?",
             "answer": "source"}]
    res = design.run_design_stage(ws, task,
                                  make_fake(good_design(), alignment_fn=alignment),
                                  clarifications=clar)
    assert res["status"] == "satisfied", res
    assert res["supervisor"]["questions_dropped"] >= 1
    assert res["questions"] == []


def test_ask_fn_round_trip(task, ws):
    def alignment(messages):
        if "RESOLVED CLARIFICATIONS" in messages[1]["content"]:
            return {"verdict": "aligned", "issues": [], "questions": []}
        return {"verdict": "questions", "issues": [], "questions": [{
            "text": "Does invalidate match source or cache key?",
            "options": ["source", "key"]}]}

    asked = []

    def ask(questions):
        asked.extend(questions)
        return [{"id": questions[0]["id"], "answer": "source"}]

    res = design.run_design_stage(ws, task,
                                  make_fake(good_design(), alignment_fn=alignment),
                                  ask_fn=ask)
    assert res["status"] == "satisfied", res
    assert asked and asked[0]["text"].startswith("Does invalidate")
    assert any(c["answer"] == "source" for c in res["clarifications"])
    assert res["clarification_rounds"]


def test_filter_questions_rules(task, ws):
    spec = "\n".join(task["spec"])
    vis = (ws / "tests" / "test_ls_visible_test_ls3_api.py").read_text(encoding="utf-8")
    clar = [{"id": "Q1", "question": "Already answered question?", "answer": "yes"}]
    raw = [
        {"text": "Short"},
        {"text": "Already answered question?"},
        {"text": "A valid question about invalidation scope?",
         "quote": "fabricated quote not in spec"},
        {"text": "A valid question about invalidation scope?", "quote": "Honour TTL on read"},
    ]
    kept, dropped = design.filter_questions(raw, spec, vis, clar)
    assert len(kept) == 1 and kept[0]["text"].startswith("A valid question")
    assert len(dropped) == 3


def test_load_clarifications_shapes(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({"clarifications": [
        {"id": "Q1", "question": "Q?", "answer": "A"},
        {"id": "Q2", "question": "", "answer": ""}]}), encoding="utf-8")
    assert design.load_clarifications(p) == [{"id": "Q1", "question": "Q?", "answer": "A"}]
    assert design.load_clarifications({"answers": [{"id": "Q1", "answer": "x"}]}) == [
        {"id": "Q1", "question": "", "answer": "x"}]
    assert design.load_clarifications({"Q1": "y"}) == [
        {"id": "Q1", "question": "Q1", "answer": "y"}]
    assert design.load_clarifications(None) == []


def test_doc_audit_signature_change_is_a_warning():
    import longscope_twoagent as ta
    problems, warnings = ta.doc_audit("def f(a):\n    pass\n", "def f(a, b):\n    pass\n")
    assert not problems
    assert any("signature changed" in w for w in warnings)
    problems2, _ = ta.doc_audit(
        'def f(a, b):\n    """ok\n    :param b: x\n    """\n',
        'def f(a):\n    """ok\n    :param b: x\n    """\n')
    assert problems2


def test_planned_changes_injected_into_every_design_prompt(task, ws):
    seen = []
    inner = make_fake(good_design())

    def capture(messages, n):
        seen.append((messages[0]["content"], messages[1]["content"]))
        return inner(messages, n)

    t = dict(task)
    t["planned_changes"] = "Refactor cache TTL to 600 seconds; keep schema backward compatible."
    res = design.run_design_stage(ws, t, capture)
    assert res["status"] == "satisfied", res
    for tag in ("designing a Python change", "designing white-box",
                "planning the phases", "reviewing a design"):
        mine = [user for system, user in seen if tag in system]
        assert mine, tag
        assert all("USER PLANNED CHANGES" in user for user in mine), tag
        assert all("Refactor cache TTL to 600 seconds" in user for user in mine), tag


def test_design_emits_events_and_publishes_pending_questions(task, ws, tmp_path, monkeypatch):
    import events
    for k in ("HARNESS_EVENTS_PATH", "HARNESS_QUESTIONS_PATH",
              "HARNESS_ALIGN_WAIT_FILE", "HARNESS_ALIGN_WAIT_SEC"):
        monkeypatch.delenv(k, raising=False)
    ep, qp = tmp_path / "e.jsonl", tmp_path / "q.json"
    events.configure(ep, qp)
    try:
        def alignment(messages):
            return {"verdict": "questions", "issues": [], "questions": [{
                "item": "R2",
                "text": "Should invalidate(prefix) match the stored source or the hashed key?",
                "options": ["stored source", "hashed key"],
                "why": "spec says keys but visible test checks source",
                "quote": "Add ResearchCache.invalidate(prefix=None) that deletes matching keys only."}]}
        t = dict(task, planned_changes="Keep the API stable")
        res = design.run_design_stage(ws, t, make_fake(good_design(), alignment_fn=alignment))
        assert res["status"] == "needs_clarification", res
        qdata = json.loads(qp.read_text(encoding="utf-8"))
        assert qdata["status"] == "pending"
        assert qdata["questions"][0]["id"] == "Q1"
        assert "stored source" in qdata["questions"][0]["text"]
        assert qdata["clarifications"][0]["answer"] == ""
        evs = [json.loads(line) for line in ep.read_text(encoding="utf-8").splitlines()
               if line.strip()]
        kinds = [e["event"] for e in evs]
        for k in ("design_start", "design_stage", "alignment", "questions", "design_result"):
            assert k in kinds, (k, kinds)
        assert evs[0]["planned_changes_chars"] > 0
        assert [e for e in evs if e["event"] == "design_result"][-1]["status"] == "needs_clarification"
    finally:
        events.configure(None, None)


def test_live_answers_preanswered_and_disabled(task, ws, tmp_path, monkeypatch):
    questions = [{"id": "Q1", "text": "Which TTL?", "why": "ambiguous",
                  "options": ["60", "300"], "quote": "Honour TTL"}]
    # disabled without env vars
    monkeypatch.delenv("HARNESS_ALIGN_WAIT_FILE", raising=False)
    monkeypatch.delenv("HARNESS_ALIGN_WAIT_SEC", raising=False)
    assert design._wait_for_live_answers(questions, []) is None
    # pre-answered file resumes immediately and is normalised
    ans = tmp_path / "live.json"
    ans.write_text(json.dumps({"clarifications": [
        {"id": "Q1", "question": "Which TTL?", "answer": "300"}]}), encoding="utf-8")
    monkeypatch.setenv("HARNESS_ALIGN_WAIT_FILE", str(ans))
    monkeypatch.setenv("HARNESS_ALIGN_WAIT_SEC", "5")
    merged = design._wait_for_live_answers(questions, [])
    assert merged == [{"id": "Q1", "question": "Which TTL?", "answer": "300"}]
    data = json.loads(ans.read_text(encoding="utf-8"))
    assert data["clarifications"][0]["answer"] == "300"
    # full run resumes with supplied live answers and produces a satisfied design
    seen = []
    asked = {"n": 0}

    def alignment(messages):
        asked["n"] += 1
        if asked["n"] == 1:
            return {"verdict": "questions", "issues": [], "questions": [{
                "item": "R2", "text": "Which TTL?", "options": ["60", "300"],
                "why": "ambiguous",
                "quote": "Honour TTL on read (entries older than ttl_seconds are misses and are removed or ignored)."}]}
        return {"verdict": "aligned", "issues": [], "questions": []}

    inner = make_fake(good_design(), alignment_fn=alignment)

    def capture(messages, n):
        seen.append(messages[1]["content"])
        return inner(messages, n)

    res = design.run_design_stage(ws, dict(task), capture)
    assert res["status"] == "satisfied", res
    assert any("RESOLVED CLARIFICATIONS" in u and "ANSWER: 300" in u for u in seen)


def test_design_stage_logs_every_model_turn_thoughts_and_actions(task, ws, tmp_path):
    import agent_log as alog
    out = tmp_path / "design_log.json"
    alog.configure(out)
    try:
        res = design.run_design_stage(ws, task, make_fake(good_design()))
        assert res["status"] == "satisfied", res
        entries = alog.read_entries(out.with_suffix(".agent_log.jsonl"))
        titles = [e["title"] for e in entries]
        assert any("D1 requirements — output" in t for t in titles)
        assert any("D2 tests — output" in t for t in titles)
        assert any("D3 phases — output" in t for t in titles)
        assert any("alignment / design supervisor — output" in t for t in titles)
        roles = {e["role"] for e in entries}
        assert "planner" in roles and "supervisor" in roles
        assert all("ts" in e and "seq" in e and "text" in e for e in entries)
        thought = next(e for e in entries if "D1 requirements — output" in e["title"])
        assert '"requirements"' in thought["text"]
        assert thought["data"]["stage"] == "D1 requirements"
        assert thought["data"]["shape_ok"] is True
        assert any(e["title"] == "Alignment verdict" for e in entries)
        md = out.with_suffix(".agent_log.md").read_text(encoding="utf-8")
        assert "# Agent activity log" in md and "D1 requirements — output" in md
        assert "Alignment verdict" in md
    finally:
        alog.reset()


def test_design_stage_logs_retry_rejections_and_live_answer_actions(task, ws, tmp_path, monkeypatch):
    import agent_log as alog
    out = tmp_path / "retry_log.json"
    alog.configure(out)
    try:
        res = design.run_design_stage(ws, task, make_fake(good_design(), d1_fail_first=True))
        assert res["status"] == "satisfied", res
        entries = alog.read_entries(out.with_suffix(".agent_log.jsonl"))
        titles = [e["title"] for e in entries]
        assert any("D1 requirements — output" in t for t in titles)
        assert any("D1 requirements — attempt 2 — output" in t for t in titles)
        rejections = [e for e in entries if e["title"].endswith("reply rejected by shape check")]
        assert rejections and rejections[0]["role"] == "validator"
        assert "Attempt 1 output did not match" in rejections[0]["text"]
        # live-answer wait actions
        ans = tmp_path / "live.json"
        ans.write_text(json.dumps({"clarifications": [
            {"id": "Q1", "question": "Which TTL?", "answer": "300"}]}), encoding="utf-8")
        monkeypatch.setenv("HARNESS_ALIGN_WAIT_FILE", str(ans))
        monkeypatch.setenv("HARNESS_ALIGN_WAIT_SEC", "5")
        qs = [{"id": "Q1", "text": "Which TTL?", "options": ["60", "300"]}]
        merged = design._wait_for_live_answers(qs, [])
        assert merged and merged[0]["answer"] == "300"
        entries = alog.read_entries(out.with_suffix(".agent_log.jsonl"))
        titles = [e["title"] for e in entries]
        assert "Waiting for live answers" in titles
        assert "Live answers received" in titles
        assert any("300" in e["text"] for e in entries if e["title"] == "Live answers received")
    finally:
        alog.reset()


# ---------------------------------------------------------------------------
# parallel design subagents (D2 requirement groups + alignment critics)
# ---------------------------------------------------------------------------

def test_merge_tests_renumbers_collisions_dedupes_and_filters():
    branches = [
        (["R1"], [
            {"id": "W1", "kind": "white", "requirement": "R1",
             "target": "whack26.research.cache:ResearchCache.get", "oracle": "relation",
             "assertion": "schema isolation", "covers": []},
            {"id": "W1", "kind": "white", "requirement": "R1",
             "target": "whack26.research.cache:ResearchCache.get", "oracle": "relation",
             "assertion": "schema isolation", "covers": []},
        ]),
        (["R2"], [
            {"id": "W1", "kind": "white", "requirement": "R2",
             "target": "whack26.research.cache:ResearchCache.get", "oracle": "naive",
             "assertion": "ttl expiry", "covers": []},
            {"id": "B9", "kind": "black", "requirement": "R3",
             "target": "whack26.research.cache:ResearchCache", "oracle": "relation",
             "assertion": "out of group", "covers": []},
        ]),
    ]
    merged = design.merge_tests(branches)
    assert [t["id"] for t in merged] == ["W1", "W2"]
    assert [t["requirement"] for t in merged] == ["R1", "R2"]
    assert merged[0]["assertion"] == "schema isolation"
    assert merged[1]["assertion"] == "ttl expiry"


def test_parallel_d2_subagents_merge_into_valid_design(task, ws):
    d = good_design()
    seen_groups = []
    alignment_calls = {"n": 0}

    def fake(messages, n):
        system = messages[0]["content"]
        user = messages[1]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": d["requirements"]}), "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            _c = good_design()
            return {"content": json.dumps({"api_contract": _c["api_contract"],
                                            "invariants": _c["invariants"]}),
                    "timings": {"prompt_n": 120, "predicted_n": 180}}
        if "white-box and black-box" in system:
            import re
            m = re.search(r"REQUIREMENTS ASSIGNED TO THIS SUBAGENT \(([^)]*)\)", user)
            assert m, user[:300]
            ids = [x.strip() for x in m.group(1).split(",")]
            seen_groups.append(tuple(ids))
            selected = [t for t in d["tests"] if t["requirement"] in ids]
            return {"content": json.dumps({"tests": selected}), "timings": {}}
        if "planning the phases" in system:
            return {"content": json.dumps({"phases": d["phases"],
                                            "invariants": d["invariants"]}), "timings": {}}
        if "reviewing a design" in system:
            alignment_calls["n"] += 1
            return {"content": json.dumps({"verdict": "aligned", "issues": [], "questions": []}),
                    "timings": {}}
        return {"content": "{}", "timings": {}}

    res = design.run_design_stage(ws, task, fake, supervisor=True, fanout=3,
                                  parallel_ok=lambda: True)
    assert res["status"] == "satisfied", res
    assert res["parallel_fanout"] == 3
    assert len(seen_groups) == 3
    assert sorted(x for g in seen_groups for x in g) == ["R1", "R2", "R3", "R4", "R5"]
    assert len(res["stages"]["tests"]["subagents"]) == 3
    assert all(x["ok"] for x in res["stages"]["tests"]["subagents"])
    assert len(res["design"]["tests"]) == len(d["tests"])
    assert design.design_check(res["design"], task, ws) == [{"id": "design_checks", "ok": True}]
    # alignment also ran with the three focused critics
    assert res["supervisor"]["critic_subagents"] == 3
    assert len(res["supervisor"]["critics"]) == 3
    assert alignment_calls["n"] == 3


def test_parallel_d2_prime_fn_gets_shared_prefix(task, ws):
    d = good_design()
    prime_calls = []

    def fake(messages, n):
        system = messages[0]["content"]
        user = messages[1]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": d["requirements"]}), "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            _c = good_design()
            return {"content": json.dumps({"api_contract": _c["api_contract"],
                                            "invariants": _c["invariants"]}),
                    "timings": {"prompt_n": 120, "predicted_n": 180}}
        if "white-box and black-box" in system:
            import re
            m = re.search(r"REQUIREMENTS ASSIGNED TO THIS SUBAGENT \(([^)]*)\)", user)
            assert m, user[-300:]
            ids = [x.strip() for x in m.group(1).split(",")]
            return {"content": json.dumps({"tests": [t for t in d["tests"] if t["requirement"] in ids]}),
                    "timings": {}}
        if "planning the phases" in system:
            return {"content": json.dumps({"phases": d["phases"], "invariants": d["invariants"]}),
                    "timings": {}}
        return {"content": json.dumps({"verdict": "aligned", "issues": [], "questions": []}),
                "timings": {}}

    def prime_fn(messages, n_subagents):
        prime_calls.append((messages, n_subagents))
        return {"ok": True, "slots": [1, 2], "template_slot": 0}

    res = design.run_design_stage(ws, task, fake, supervisor=False, fanout=3,
                                  parallel_ok=lambda: True, prime_fn=prime_fn)
    assert res["status"] == "satisfied", res
    assert len(prime_calls) == 1
    msgs, n_sub = prime_calls[0]
    assert n_sub == 3
    assert msgs[0]["content"] == design.TEST_SYS
    assert "SPEC:" in msgs[1]["content"] and "API INDEX:" in msgs[1]["content"]
    assert "REQUIREMENTS ASSIGNED" not in msgs[1]["content"]
    assert res["stages"]["tests"]["primed"]["ok"] is True


def test_parallel_disabled_when_no_free_slot(task, ws):
    seen = []
    inner = make_fake(good_design())

    def fake(messages, n):
        seen.append((messages[0]["content"], messages[1]["content"]))
        return inner(messages, n)

    res = design.run_design_stage(ws, task, fake, supervisor=True, fanout=4,
                                  parallel_ok=lambda: False)
    assert res["status"] == "satisfied"
    assert res["parallel_fanout"] == 1
    assert res["supervisor"]["calls"] == 1
    assert len(res["supervisor"]["calls_meta"]) == 1
    assert len(res["stages"]["tests"]["calls"]) == 1


def test_parallel_alignment_critics_merge_citations_and_questions(task, ws):
    d = good_design()
    quotes = {"n": 0}

    def fake(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": d["requirements"]}), "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            _c = good_design()
            return {"content": json.dumps({"api_contract": _c["api_contract"],
                                            "invariants": _c["invariants"]}),
                    "timings": {"prompt_n": 120, "predicted_n": 180}}
        if "white-box and black-box" in system:
            return {"content": json.dumps({"tests": d["tests"]}), "timings": {}}
        if "planning the phases" in system:
            return {"content": json.dumps({"phases": d["phases"],
                                            "invariants": d["invariants"]}), "timings": {}}
        if "reviewing a design" in system:
            if "requirement/test/visible-test coverage" in system:
                return {"content": json.dumps({"verdict": "mismatch", "issues": [{
                    "item": "R2",
                    "quote": "Honour TTL on read (entries older than ttl_seconds are misses and are removed or ignored).",
                    "why": "expired row behaviour is not pinned"}], "questions": []}),
                    "timings": {}}
            if "phase ordering" in system:
                # same issue from a second critic must be deduplicated
                return {"content": json.dumps({"verdict": "mismatch", "issues": [{
                    "item": "R2",
                    "quote": "Honour TTL on read (entries older than ttl_seconds are misses and are removed or ignored).",
                    "why": "expired row behaviour is not pinned"}], "questions": []}),
                    "timings": {}}
            if "genuine ambiguities" in system:
                return {"content": json.dumps({"verdict": "questions", "issues": [], "questions": [{
                    "item": "R3",
                    "text": "Should invalidate(prefix) match the stored source or the cache key?",
                    "options": ["stored source", "cache key"],
                    "why": "spec and visible test differ",
                    "quote": "Add ResearchCache.invalidate(prefix=None) that deletes matching keys only."}]}),
                    "timings": {}}
        return {"content": "{}", "timings": {}}

    res = design.run_design_stage(ws, task, fake, supervisor=True, fanout=3,
                                  parallel_ok=lambda: True)
    assert res["status"] == "needs_clarification", res
    assert res["supervisor"]["calls"] == 1
    assert res["supervisor"]["critic_subagents"] == 3
    assert len(res["supervisor"]["calls_meta"]) == 3
    assert len(res["supervisor"]["issues"]) == 1
    assert len(res["supervisor"]["critics"]) == 3
    assert len(res["questions"]) == 1
    assert "stored source" in res["questions"][0]["options"]


def test_parallel_d2_subagents_run_concurrently(task, ws):
    import threading
    import time
    d = good_design()
    lock = threading.Lock()
    state = {"active": 0, "max_active": 0}

    def fake(messages, n):
        system = messages[0]["content"]
        user = messages[1]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": d["requirements"]}), "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            _c = good_design()
            return {"content": json.dumps({"api_contract": _c["api_contract"],
                                            "invariants": _c["invariants"]}),
                    "timings": {"prompt_n": 120, "predicted_n": 180}}
        if "white-box and black-box" in system:
            with lock:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            time.sleep(0.15)
            with lock:
                state["active"] -= 1
            import re
            m = re.search(r"REQUIREMENTS ASSIGNED TO THIS SUBAGENT \(([^)]*)\)", user)
            ids = [x.strip() for x in m.group(1).split(",")]
            return {"content": json.dumps({"tests": [t for t in d["tests"]
                                                      if t["requirement"] in ids]}), "timings": {}}
        if "planning the phases" in system:
            return {"content": json.dumps({"phases": d["phases"],
                                            "invariants": d["invariants"]}), "timings": {}}
        return {"content": json.dumps({"verdict": "aligned", "issues": [], "questions": []}),
                "timings": {}}

    res = design.run_design_stage(ws, task, fake, supervisor=False, fanout=3,
                                  parallel_ok=lambda: True)
    assert res["status"] == "satisfied"
    assert state["max_active"] >= 2
