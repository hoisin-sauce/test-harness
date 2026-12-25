"""Extra edge-case tests for oracle/design/repo_index/opencode_model/gui helpers.

Pure CPU, deterministic, synthetic workspaces in ``tmp_path``; no model server,
GPU, network or real subprocess calls.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import design  # noqa: E402
import gui_config as gc  # noqa: E402
import gui_highlight as gh  # noqa: E402
import gui_theme as gt  # noqa: E402
import opencode_model as om  # noqa: E402
import oracle  # noqa: E402
import repo_index as ri  # noqa: E402


def span_texts(text: str, spans) -> list[tuple[str, str]]:
    lines = text.splitlines()
    return [(kind, lines[ln][col:col + length]) for ln, col, length, kind in spans]


# ---------------------------------------------------------------------------
# oracle.py
# ---------------------------------------------------------------------------

def test_tautology_constants_and_real_assertions():
    for src in (
        "def test_a():\n    assert True\n",
        "def test_a():\n    assert not False\n",
        "def test_a():\n    assert 1 == 1\n",
    ):
        issues = oracle.tautology_check(src)
        assert any(i["level"] == "error" for i in issues), src
    clean = "def test_a():\n    assert len(rows) == 3\n    assert result == expected\n"
    assert oracle.tautology_check(clean) == []
    assert oracle.tautology_ok(clean) is True
    assert oracle.tautology_ok("def test_a():\n    assert True\n") is False


def test_tautology_computed_expectation_shared_calls_and_units():
    assert oracle.tautology_check(
        "def test_a():\n    assert score == compute_score(x)\n") == []
    # Same call root with identical args hidden inside a larger expression.
    same = oracle.tautology_check(
        "def test_a():\n    assert get(k) == get(k) + 1\n")
    assert any(i["level"] == "error" and "same call" in i["why"] for i in same)
    diff = oracle.tautology_check(
        "def test_a():\n    assert get(k1) == get(k2)\n")
    assert not [i for i in diff if i["level"] == "error"]
    assert any(i["level"] == "warning" and "both sides call get" in i["why"]
               for i in diff)
    strict = oracle.tautology_check(
        "def test_a():\n    assert get(k1) == get(k2)\n", unit_names={"get"})
    assert any(i["level"] == "error" and "unit under test" in i["why"]
               for i in strict)
    # Unknown call roots on both sides with different args stay warnings too.
    other = oracle.tautology_check("def test_a():\n    assert f(a) == f(b)\n", {"g"})
    assert any(i["level"] == "warning" for i in other)


def test_tautology_async_raises_no_assertion_and_scope_filtering():
    async_issue = oracle.tautology_check(
        "async def relation_async():\n    assert xs[0] == xs[0]\n")
    assert async_issue and async_issue[0]["level"] == "error"
    assert "same expression" in async_issue[0]["why"]
    nested = oracle.tautology_check(
        "def test_a():\n    assert wrap(get(k)) == wrap(get(k))\n")
    assert nested and "same expression" in nested[0]["why"]
    raises = "def relation_r():\n    with pytest.raises(ValueError):\n        f()\n"
    assert oracle.tautology_check(raises) == []
    warn = oracle.tautology_check("def test_a():\n    helper()\n")
    assert len(warn) == 1 and warn[0]["level"] == "warning"
    assert "no assertion" in warn[0]["why"]
    # Non-test/relation functions and module-level assertions are ignored.
    assert oracle.tautology_check(
        "def helper():\n    assert True\nassert True\n") == []


def test_discover_relations_and_run_relations_missing_inputs(tmp_path):
    rel = tmp_path / "rel.py"
    rel.write_text(
        "async def relation_async():\n    pass\n"
        "class relation_Cls:\n    pass\n"
        "def relation_a():\n    pass\n"
        "def not_relation():\n    pass\n", encoding="utf-8")
    assert oracle.discover_relations(rel) == ["relation_async", "relation_a"]
    broken = tmp_path / "broken.py"
    broken.write_text("def x(:\n", encoding="utf-8")
    assert oracle.discover_relations(broken) == []
    with pytest.raises(FileNotFoundError):
        oracle.discover_relations(tmp_path / "missing.py")
    tree = tmp_path / "tree"
    tree.mkdir()
    no_funcs = tmp_path / "empty_rel.py"
    no_funcs.write_text("def helper():\n    pass\n", encoding="utf-8")
    res = oracle.run_relations(tree, no_funcs)
    assert res["__error__"]["status"] == "unclassified"
    assert "no relation_* functions" in res["__error__"]["evidence"]
    missing_tree = oracle.run_relations(tmp_path / "no_tree", rel)
    assert set(missing_tree) == {"relation_async", "relation_a"}
    assert all(v["status"] == "unclassified" and "missing tree" in v["evidence"]
               for v in missing_tree.values())


def test_classify_and_expected_kinds_edges(tmp_path):
    baseline = {
        "i": {"status": "pass"},
        "d1": {"status": "fail", "evidence": "e"},
        "d2": {"status": "error"},
        "u": {"status": "timeout"},
        "x": {"status": "crash"},
    }
    ref = {"i": {"status": "fail"}, "d1": {"status": "pass"}, "d2": {"status": "fail"}}
    cls = oracle.classify(baseline, ref)
    assert cls["i"]["kind"] == "invalid"
    assert "invariant" in cls["i"]["why"]
    assert cls["d1"]["kind"] == "delta" and cls["d1"]["reference"] == "pass"
    assert cls["d2"]["kind"] == "unclassified"
    cls_err = oracle.classify(baseline, ref, allow_error_delta=True)
    assert cls_err["d2"]["kind"] == "invalid"
    assert "does not make the requested delta pass" in cls_err["d2"]["why"]
    assert cls["u"]["kind"] == "unclassified" and cls["u"]["reference"] is None
    assert cls["x"]["kind"] == "unclassified"
    noref = oracle.classify(baseline)
    assert noref["d1"]["kind"] == "delta" and noref["d1"]["reference"] is None
    f = tmp_path / "kinds.py"
    f.write_text('EXPECTED_KIND = {"a": "delta", "b": "invariant"}\n', encoding="utf-8")
    assert oracle.expected_kinds(f) == {"a": "delta", "b": "invariant"}
    for body in ('EXPECTED_KIND = "not a dict"\n', "EXPECTED_KIND = compute()\n"):
        f.write_text(body, encoding="utf-8")
        assert oracle.expected_kinds(f) == {}
    assert oracle.expected_kinds(tmp_path / "missing.py") == {}


def test_classification_gate_and_check_relations_edges():
    gate = oracle.classification_gate(
        {"a": {"status": "pass"}, "b": {"status": "fail"}, "c": {"status": "error"}},
        expected={"a": "delta"})
    assert gate["counts"] == {"invariant": 1, "delta": 1, "invalid": 0, "unclassified": 1}
    assert gate["ok"] is False and gate["mismatches"] == ["a"] and gate["invalid"] == ["c"]
    assert gate["relations"]["a"]["mismatch"] is True
    assert gate["relations"]["b"]["expected"] is None
    gate2 = oracle.classification_gate(
        {"a": {"status": "pass"}}, {"a": {"status": "fail"}},
        expected={"a": "invariant"})
    assert gate2["counts"]["invalid"] == 1 and not gate2["ok"]
    assert gate2["invalid"] == ["a"]

    cls = {"i": {"kind": "invariant"}, "d": {"kind": "delta"},
           "u": {"kind": "unclassified"}}
    results = {"i": {"status": "pass"}, "d": {"status": "fail", "evidence": "nope"}}
    allowed = oracle.check_relations(results, cls, allow_unimplemented=True)
    assert allowed["ok"] is False  # unclassified entry is always invalid
    assert allowed["passed"] == ["i"]
    assert allowed["pending_deltas"] == ["d"]
    assert allowed["invalid"] == ["u"]
    strict = oracle.check_relations(results, cls, allow_unimplemented=False)
    assert strict["delta_failures"] == [
        {"id": "d", "status": "fail", "evidence": "nope"}]
    missing = oracle.check_relations({}, {"i": {"kind": "invariant"},
                                          "d": {"kind": "delta"}})
    assert missing["ok"] is False
    assert missing["invariant_failures"][0]["status"] == "crashed"
    assert missing["invariant_failures"][0]["evidence"] == "not run"
    assert missing["pending_deltas"] == ["d"]


def test_replay_corpus_wildcards_missing_and_setup_error(monkeypatch):
    def fake_corpus_run(tree, spec, py, timeout):
        return ({
            "cases": [
                {"case": "get-hit", "status": "ok", "output": "new"},
                {"case": "get-miss", "status": "error", "error": "boom"},
                {"case": "stats", "status": "ok", "output": "same"},
            ],
            "setup_error": {"message": "new"},
        }, {"rc": 0, "timed_out": False, "tail": []})

    monkeypatch.setattr(oracle, "_corpus_run", fake_corpus_run)
    corpus = {
        "spec": {"boundary": "x"},
        "cases": [
            {"case": "get-hit", "status": "ok", "output": "old"},
            {"case": "get-miss", "status": "ok", "output": "x"},
            {"case": "stats", "status": "ok", "output": "same"},
            {"case": "missing", "status": "ok", "output": "gone"},
        ],
        "setup_error": {"message": "old"},
    }
    rep = oracle.replay_corpus(Path("."), corpus, allow_delta=["get-*", "__setup__"])
    assert rep["cases"]["get-hit"]["status"] == "delta"
    assert rep["cases"]["get-miss"]["status"] == "delta"
    assert rep["cases"]["stats"]["status"] == "unchanged"
    assert rep["cases"]["missing"]["status"] == "missing"
    assert rep["cases"]["__setup__"]["status"] == "delta"
    assert rep["cases"]["missing"]["actual"] is None
    assert rep["deltas"] == ["get-hit", "get-miss", "__setup__"]
    rep2 = oracle.replay_corpus(Path("."), corpus, allow_delta=["get-hit"])
    assert rep2["deltas"] == ["get-hit"]
    assert "get-miss" in rep2["regressions"]
    assert "__setup__" in rep2["regressions"]
    assert rep2["ok"] is False

    def timed_out(tree, spec, py, timeout):
        return ({"cases": [], "setup_error": None},
                {"rc": 0, "timed_out": True, "tail": []})

    monkeypatch.setattr(oracle, "_corpus_run", timed_out)
    rep3 = oracle.replay_corpus(Path("."), {"spec": {}, "cases": []})
    assert rep3["ok"] is False and rep3["regressions"] == []


def test_record_corpus_ok_flags_and_spec_sources(tmp_path, monkeypatch):
    seen = []

    def fake(tree, spec, py, timeout):
        seen.append(spec)
        return ({"cases": [{"case": "c", "status": "ok", "output": 1}]},
                {"rc": 0, "timed_out": False, "tail": []})

    monkeypatch.setattr(oracle, "_corpus_run", fake)
    res = oracle.record_corpus(tmp_path, {"boundary": "b"})
    assert res["ok"] is True and res["version"] == 1
    assert res["boundary"] == "b" and res["cases"] == [
        {"case": "c", "status": "ok", "output": 1}]
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps({"boundary": "file", "steps": []}), encoding="utf-8")
    res2 = oracle.record_corpus(tmp_path, spec_file)
    assert res2["boundary"] == "file" and seen[-1]["boundary"] == "file"
    monkeypatch.setattr(oracle, "_corpus_run", lambda *a: (
        {"cases": []}, {"rc": 0, "timed_out": False, "tail": []}))
    assert oracle.record_corpus(tmp_path, {"boundary": ""})["ok"] is False
    monkeypatch.setattr(oracle, "_corpus_run", lambda *a: (
        {"cases": [{"case": "c"}]}, {"rc": 2, "timed_out": False, "tail": []}))
    assert oracle.record_corpus(tmp_path, {"boundary": ""})["ok"] is False
    monkeypatch.setattr(oracle, "_corpus_run", lambda *a: (
        {"cases": [{"case": "c"}]}, {"rc": 0, "timed_out": True, "tail": []}))
    assert oracle.record_corpus(tmp_path, {"boundary": ""})["ok"] is False


def test_adversarial_helpers_and_loop_edge_states():
    assert oracle._key({"id": "x", "item": "a"}) == "x|a"
    assert oracle._key({"id": "x", "item": ""}) == "x"
    out = oracle._run_checks([
        lambda d: "ok",
        lambda d: {"id": "z"},
        lambda d: [{"id": "a"}, {"ok": False}],
        lambda d: 1 / 0,
    ], {})
    assert out[0] == {"id": "ok", "ok": True}
    assert out[1] == {"id": "z", "ok": True}
    assert out[2]["id"] == "a" and out[2]["ok"] is True
    assert out[3]["ok"] is False and out[3]["id"] == "<lambda>"
    assert "ZeroDivisionError" in out[4]["evidence"]

    opts = oracle._options(
        [{"id": "x", "item": "a"}, {"id": "x", "item": "a"}, {"id": "y"}],
        [{"a": "p", "b": "q"}, {"a": "p", "b": "q"}])
    assert [o["id"] for o in opts] == [
        "repair:x:a", "repair:y", "accept-tradeoff", "relax:q"]
    assert opts[2]["costs"] == ["x", "y"]
    assert opts[3]["fixes"] == ["q"] and opts[3]["costs"] == ["weakens p"]
    assert opts[3]["risk"] == "high"

    no_repair = oracle.adversarial_loop(
        {"n": 0}, [lambda d: {"id": "c", "ok": False, "evidence": "e"}])
    assert no_repair["status"] == "tradeoff"
    assert no_repair["reason"] == "failures remain and no repair is available"
    assert no_repair["best_design"] == {"n": 0}

    def boom(d):
        raise RuntimeError("kaboom")

    raised = oracle.adversarial_loop(
        {"n": 0}, [boom], repair=lambda d, f: {"n": d["n"] + 1}, max_rounds=1)
    assert raised["status"] == "tradeoff"
    assert "check raised RuntimeError: kaboom" in raised["failures"][0]["evidence"]

    checks = [lambda d: [{"id": "a", "ok": d["v"] >= 1},
                         {"id": "b", "ok": d["v"] >= 2},
                         {"id": "c", "ok": d["v"] >= 3}]]
    budget = oracle.adversarial_loop(
        {"v": 0}, checks, repair=lambda d, f: {"v": d["v"] + 1}, max_rounds=2)
    assert budget["status"] == "tradeoff" and "budget" in budget["reason"]
    assert budget["best_design"] == {"v": 1}


# ---------------------------------------------------------------------------
# design.py
# ---------------------------------------------------------------------------

@pytest.fixture
def mini_ws(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26" / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "whack26" / "pkg" / "mod.py").write_text(
        'class Box:\n    def run(self):\n        """Run it."""\n        return 1\n\n'
        'async def fetch():\n    return 2\n\n'
        'def helper(x):\n    return x\n', encoding="utf-8")
    (ws / "whack26" / "pkg" / "broken.py").write_text("def oops(:\n", encoding="utf-8")
    (ws / "whack26" / "pkg" / "extra.py").write_text(
        "def known():\n    return 1\n", encoding="utf-8")
    (ws / "tests" / "test_ls_visible_demo.py").write_text(
        "def test_one():\n    assert 1\n\ndef test_two():\n    assert 2\n\n"
        "def not_a_test():\n    pass\n", encoding="utf-8")
    (ws / "tests" / "test_ls_visible_bad.py").write_text(
        "def test_broken(:\n", encoding="utf-8")
    return ws


@pytest.fixture
def mini_task():
    return {
        "spec": ["The cache must honour TTL on read and expire stale rows.",
                 "Invalidate removes only rows matching the stored source."],
        "required_files": ["whack26/pkg/mod.py"],
        "visible_test_paths": [
            "tests/test_ls_visible_demo.py",
            "tests/test_ls_visible_missing.py",
            "tests/test_ls_visible_bad.py",
        ],
    }


def _good_mini() -> dict:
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


def _fails(doc, task, ws) -> list[dict]:
    return [f for f in design.design_check(doc, task, ws) if not f.get("ok", True)]


def test_norm_kind_and_oracle_aliases():
    assert design.norm_kind("White_Box") == "white"
    assert design.norm_kind(" BLACK-box ") == "black"
    assert design.norm_kind("mystery") == "mystery"
    assert design.norm_kind(None) == ""
    assert design.norm_oracle("Metamorphic") == "relation"
    assert design.norm_oracle("RELATIONS") == "relation"
    assert design.norm_oracle("snapshot") == "example"
    assert design.norm_oracle("naive_model") == "naive"
    assert design.norm_oracle("differential") == "naive"
    assert design.norm_oracle("weird") == "weird"
    assert design.norm_oracle(None) == ""


def test_design_helpers_partition_map_and_ids():
    assert design._partition([1, 2, 3, 4, 5], 3) == [[1, 2], [3, 4], [5]]
    assert design._partition([1, 2], 5) == [[1], [2]]
    assert design._partition([], 3) == []
    assert design._partition([1, 2], 0) == [[1, 2]]
    assert design._partition([1, 2, 3], -4) == [[1, 2, 3]]
    assert design._map_parallel(lambda x: x * x, [1, 2, 3], 4) == [1, 4, 9]
    assert design._map_parallel(lambda x: x + 1, [], 3) == []
    assert design._map_parallel(lambda x: x + 1, [1], 3) == [2]
    with pytest.raises(ValueError):
        design._map_parallel(
            lambda x: (_ for _ in ()).throw(ValueError("bad")), [1, 2], 2)
    assert design._next_test_id("W5", "white", {"W1", "W2"}) == "W3"
    assert design._next_test_id("X9", "black", set()) == "B1"
    assert design._next_test_id("", "white", {"W1"}) == "W2"
    assert design._next_test_id("", "unknown", set()) == "T1"


def test_parse_lenient_fanout_and_clarification_block(monkeypatch):
    assert design._parse_lenient('noise {"a": [1, 2]} trailing') == {"a": [1, 2]}
    assert design._parse_lenient('```json\n{"a": 1}\n```') == {"a": 1}
    assert design._parse_lenient('{"a": 1, "b": [2, 3]') == {"a": 1, "b": [2, 3]}
    assert design._parse_lenient('{"a": [1, 2}') is None
    assert design._parse_lenient("") is None
    assert design._parse_lenient(None) is None
    for raw, want in (("bogus", 8), ("0", 1), ("-2", 1), ("3", 3), ("99", 8)):
        monkeypatch.setenv("HARNESS_DESIGN_FANOUT", raw)
        assert design._default_design_fanout() == want
    monkeypatch.delenv("HARNESS_DESIGN_FANOUT", raising=False)
    assert design._default_design_fanout() == 8
    assert design._clar_block([]) == ""
    assert design._clar_block(None) == ""
    block = design._clar_block([{"id": "Q1", "question": "Q?", "answer": "A"}])
    assert block.startswith("RESOLVED CLARIFICATIONS")
    assert "- Q1: Q? -> ANSWER: A" in block


def test_merge_tests_edge_cases():
    merged = design.merge_tests([
        (["R1"], [
            {"id": "W1", "kind": "white", "requirement": "R1",
             "target": "m:a", "oracle": "relation", "assertion": "x", "covers": []},
            "not a dict",
        ]),
        ([], [
            {"kind": "black-box", "requirement": "R9", "target": "m:b",
             "oracle": "metamorphic", "assertion": "y", "covers": ["t2", "t1"]},
            {"id": "W1", "kind": "white", "requirement": "R1",
             "target": "m:a", "oracle": "relation", "assertion": "x", "covers": []},
        ]),
        (["R2"], [
            {"id": "B1", "kind": "black", "requirement": "R1",
             "target": "m:c", "oracle": "naive", "assertion": "z", "covers": []},
        ]),
    ])
    assert [t["id"] for t in merged] == ["W1", "B1"]
    assert merged[1]["requirement"] == "R9"
    assert design.merge_tests([]) == []


def test_merge_alignment_outputs_and_citation_filters():
    spec = "The cache must honour TTL on read and expire stale rows."
    visible = "def test_one():\n    assert 1\n"
    doc = {"requirements": [{"id": "R1"}], "tests": [{"id": "W1"}],
           "phases": [{"id": 1}]}
    issue = {"item": "R1", "quote": "honour TTL on read", "why": "not pinned"}
    clar = [{"id": "Q1", "question": "Already answered question?", "answer": "yes"}]
    outputs = [
        {"issues": [issue, {"item": "R1", "quote": "not in spec text", "why": "bad"}],
         "questions": [{"text": "Already answered question?", "options": ["a"]}]},
        "not a dict",
        {"issues": [dict(issue), {"item": "NOPE", "quote": "honour TTL on read",
                                  "why": "unknown"}],
         "questions": [{"text": "What scope should invalidate use?",
                        "quote": "expire stale rows"}]},
    ]
    kept_i, kept_q, dropped_i, dropped_q = design.merge_alignment_outputs(
        outputs, spec, visible, doc, clar)
    assert len(kept_i) == 1 and kept_i[0]["item"] == "R1"
    assert len(kept_q) == 1 and kept_q[0]["id"] == "Q2"
    assert "What scope should invalidate use?" == kept_q[0]["text"]
    assert len(dropped_i) == 2 and len(dropped_q) == 1

    raw = [
        "string",
        {"item": "R1", "quote": "short", "why": "x"},
        {"item": "R9", "quote": "Alpha beta gamma", "why": "unknown"},
        {"item": "W1", "quote": "  Alpha   beta\n gamma delta ", "why": "ok"},
        {"item": "1", "quote": "assert alpha == 1", "why": "phase ok"},
        {"item": "R1", "quote": "Alpha beta gamma", "why": ""},
    ]
    kept, dropped = design.filter_supervisor_issues(
        raw, "Alpha beta gamma delta line.",
        "def test_x():\n    assert alpha == 1\n", doc)
    assert [k["item"] for k in kept] == ["W1", "1"]
    assert len(dropped) == 4
    assert design.filter_supervisor_issues("nope", spec, visible, doc) == ([], [])


def test_filter_questions_limit_ids_options_and_bad_quotes():
    spec = "Alpha beta gamma delta line."
    raw = [
        {"id": "Q9", "text": "First  valid question?",
         "options": ["a", 1, " ", "b", "c", "d"], "default": "a"},
        {"text": "First valid question?"},
        {"text": "short"},
        "bad",
        {"id": "Q9", "question": "Second distinct question?",
         "options": ["x"], "quote": "Alpha beta gamma"},
        {"id": "Q8", "text": "Third distinct question?", "quote": "not in spec"},
        {"text": "Fourth distinct question?"},
    ]
    kept, dropped = design.filter_questions(raw, spec, "", limit=2)
    assert [q["id"] for q in kept] == ["Q9", "Q9_2"]
    assert kept[0]["options"] == ["a", "1", "b", "c"]
    assert kept[0]["default"] == "a"
    assert kept[1]["text"] == "Second distinct question?"
    assert kept[1]["quote"] == "Alpha beta gamma"
    reasons = [d["reason"] for d in dropped]
    assert reasons == ["duplicate question", "question too short",
                       "not an object", "question limit reached"]
    bad_quote, dropped_q = design.filter_questions(
        [{"text": "Question with bad quote?", "quote": "not in spec"}], spec, "")
    assert bad_quote == [] and "quote not found" in dropped_q[0]["reason"]
    assert design.filter_questions("nope", spec, "") == ([], [])


def test_load_and_merge_clarifications_variants(tmp_path):
    assert design.load_clarifications(tmp_path / "missing.json") == []
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert design.load_clarifications(bad) == []
    arr = tmp_path / "arr.json"
    arr.write_text(json.dumps([
        {"answer": "only"},
        {"id": "Q5", "response": " yes ", "text": "Q?"},
        {"answer": "  "},
        "skip",
        {"id": "Q3", "answer": "z"},
    ]), encoding="utf-8")
    assert design.load_clarifications(arr) == [
        {"id": "Q1", "question": "", "answer": "only"},
        {"id": "Q5", "question": "Q?", "answer": "yes"},
        {"id": "Q3", "question": "", "answer": "z"},
    ]
    assert design.load_clarifications(
        {"Q1": "a", "Q2": 123, "Q3": "  "}) == [
            {"id": "Q1", "question": "Q1", "answer": "a"}]

    existing = [{"id": "Q1", "question": "Old?", "answer": "a"},
                {"id": "Q2", "question": "Keep?", "answer": "b"}]
    merged = design.merge_clarifications(
        existing, {"Q1": "new", "Q3": "c"}, [{"id": "Q3", "text": "Third?"}])
    by_id = {c["id"]: c for c in merged}
    assert by_id["Q1"]["answer"] == "new"
    assert by_id["Q2"] == {"id": "Q2", "question": "Keep?", "answer": "b"}
    assert by_id["Q3"] == {"id": "Q3", "question": "Third?", "answer": "c"}
    assert existing[0]["answer"] == "a"
    strings = design.merge_clarifications(
        [], ["answer 1", "answer 2", "extra"],
        [{"id": "Q1", "text": "First?"}, {"id": "Q2", "text": "Second?"}])
    assert strings == [
        {"id": "Q1", "question": "First?", "answer": "answer 1"},
        {"id": "Q2", "question": "Second?", "answer": "answer 2"},
    ]
    assert design.merge_clarifications([], [
        {"id": "Q5", "response": " r ", "question": "Q?"},
        {"id": "Q6", "answer": "   "}, 5], None) == [
            {"id": "Q5", "question": "Q?", "answer": "r"}]
    assert design.merge_clarifications(existing, "not a list") == existing


def test_design_check_requirement_and_test_schema_errors(mini_ws, mini_task):
    assert design.design_check(_good_mini(), mini_task, mini_ws) == [
        {"id": "design_checks", "ok": True}]
    assert _fails("not a dict", mini_task, mini_ws)[0]["id"] == "schema"

    d = _good_mini()
    d["requirements"] = []
    d["tests"] = []
    d["phases"] = []
    d["invariants"] = []
    rules = {f["id"] for f in _fails(d, mini_task, mini_ws)}
    assert {"requirements_schema", "tests_schema", "phases_schema",
            "plan_invariants"} <= rules

    d = _good_mini()
    d["requirements"] += [
        "bad",
        {"id": "R1", "text": "dup", "source": "spec:0", "oracle": "relation"},
        {"id": "R3", "text": "", "source": "", "oracle": "bogus"},
    ]
    fails = _fails(d, mini_task, mini_ws)
    assert any(f["id"] == "requirements_schema" and f["item"] == "requirements[2]"
               for f in fails)
    assert any(f["id"] == "requirements_schema" and f["item"] == "R1"
               and "duplicate" in f["evidence"] for f in fails)
    assert any(f["id"] == "requirements_schema" and f["item"] == "R3"
               and "no text" in f["evidence"] for f in fails)
    assert any(f["id"] == "requirements_schema" and f["item"] == "R3"
               and "no source" in f["evidence"] for f in fails)
    assert any(f["id"] == "requirements_oracle" and f["item"] == "R3"
               for f in fails)

    d = _good_mini()
    d["tests"] += [
        "bad",
        {"id": "W1", "kind": "white", "requirement": "R1",
         "target": "whack26.pkg.mod:helper", "oracle": "naive", "assertion": "x"},
        {"id": "X1", "kind": "grey", "requirement": "R9",
         "target": "whack26.pkg.extra:nope", "oracle": "bogus", "assertion": ""},
    ]
    fails = _fails(d, mini_task, mini_ws)
    assert any(f["id"] == "tests_schema" and f["item"] == "tests[2]" for f in fails)
    assert any(f["id"] == "tests_schema" and f["item"] == "W1"
               and "duplicate" in f["evidence"] for f in fails)
    assert any(f["id"] == "tests_schema" and f["item"] == "X1"
               and "white or black" in f["evidence"] for f in fails)
    assert any(f["id"] == "tests_requirement" and f["item"] == "X1" for f in fails)
    assert any(f["id"] == "tests_oracle" and f["item"] == "X1" for f in fails)
    assert any(f["id"] == "tests_schema" and f["item"] == "X1"
               and "no assertion" in f["evidence"] for f in fails)
    assert any(f["id"] == "tests_target" and f["item"] == "X1" for f in fails)


def test_design_check_phase_graph_invariants_and_targets(mini_ws, mini_task):
    d = _good_mini()
    d["phases"] = d["phases"][:2]
    fails = _fails(d, mini_task, mini_ws)
    assert any(f["id"] == "phases_schema" and "need >= 3" in f["evidence"]
               for f in fails)

    d = _good_mini()
    d["phases"][1]["id"] = 1
    fails = _fails(d, mini_task, mini_ws)
    assert any(f["id"] == "phases_schema" and "duplicate phase ids" in f["evidence"]
               for f in fails)

    d = _good_mini()
    d["phases"][0].update({"goal": "", "files": [], "clauses": [], "tests": [],
                           "depends_on": [99]})
    fails = _fails(d, mini_task, mini_ws)
    items = {(f["id"], f["item"]) for f in fails}
    assert ("phases_schema", "1") in items
    assert ("phases_clauses", "1") in items
    assert ("phases_tests", "1") in items
    assert any(f["id"] == "phases_deps" and "unknown dependency 99" in f["evidence"]
               for f in fails)

    d = _good_mini()
    d["phases"][0]["clauses"] = ["R99"]
    d["phases"][0]["tests"] = ["W99"]
    d["phases"][0]["files"] = ["whack26/pkg/missing.py"]
    fails = _fails(d, mini_task, mini_ws)
    assert any(f["id"] == "phases_clauses" and "unknown requirement 'R99'" in f["evidence"]
               for f in fails)
    assert any(f["id"] == "phases_tests" and "unknown test 'W99'" in f["evidence"]
               for f in fails)
    assert any(f["id"] == "phases_files" and "missing.py" in f["evidence"]
               for f in fails)

    d = _good_mini()
    d["invariants"] = ["ok", "   "]
    assert any(f["id"] == "plan_invariants"
               for f in _fails(d, mini_task, mini_ws))

    targets, req_mods = design.collect_symbols(mini_ws, mini_task)
    assert design._target_problem("", targets, req_mods) == "target is empty"
    assert "must be 'module:symbol'" in design._target_problem(
        "no_colon", targets, req_mods)
    assert "not in whack26" in design._target_problem(
        "other.mod:X", targets, req_mods)
    assert "does not exist" in design._target_problem(
        "whack26.missing:X", targets, req_mods)
    assert "symbol is empty" in design._target_problem(
        "whack26.pkg.mod:  ", targets, req_mods)
    assert "not found" in design._target_problem(
        "whack26.pkg.extra:nope", targets, req_mods)
    assert design._target_problem(
        "whack26.pkg.extra:known", targets, req_mods) == ""
    # a required module is permissive even when the file already exists
    assert design._target_problem(
        "whack26.pkg.mod:Anything", targets, req_mods) == ""
    assert design._target_problem(
        "whack26.pkg.newmod:Anything", targets, req_mods | {"whack26.pkg.newmod"}) == ""


def test_collect_symbols_visible_api_and_alias_design(mini_ws, mini_task):
    assert design.visible_test_names(mini_ws, mini_task) == {
        "tests/test_ls_visible_demo.py": ["test_one", "test_two"]}
    targets, req_mods = design.collect_symbols(mini_ws, mini_task)
    assert targets == {
        "whack26.pkg.mod": {"Box", "Box.run", "fetch", "helper"},
        "whack26.pkg.extra": {"known"},
    }
    assert req_mods == {"whack26.pkg.mod"}
    task2 = dict(mini_task, required_files=[
        "whack26/pkg/mod.py", "whack26/pkg/newmod.py", "docs/readme.md"])
    assert design.collect_symbols(mini_ws, task2)[1] == {
        "whack26.pkg.mod", "whack26.pkg.newmod"}
    api = design._api_index(mini_ws, task2)
    assert "whack26.pkg.mod: Box, Box.run, fetch, helper" in api
    assert "whack26.pkg.extra: known" in api
    assert "whack26.pkg.newmod: (new module)" in api
    assert "# tests/test_ls_visible_demo.py" in design._visible_source(mini_ws, mini_task)

    d = _good_mini()
    d["requirements"][0]["oracle"] = "metamorphic"
    d["tests"][0]["kind"] = "white-box"
    d["tests"][0]["oracle"] = "naive-model"
    d["tests"][1]["kind"] = "black-box"
    d["tests"][1]["target"] = "whack26.pkg.newmod:Anything"
    d["invariants"] = ["helper(x) returns x", "Box and Anything expose run returning 1"]
    d["api_contract"]["exports"].append({
        "module": "whack26.pkg.newmod", "symbol": "Anything",
        "kind": "function", "signature": "Anything()", "parameters": {},
        "returns": "value", "raises": [],
        "behavior": ["new module surface"], "contract_refs": ["R2"],
        "testability": "pure in-memory function"})
    d["phases"][0]["files"].extend(["whack26/pkg/newmod.py", "docs/readme.md"])
    assert design.design_check(d, task2, mini_ws) == [
        {"id": "design_checks", "ok": True}]


def test_run_design_stage_malformed_replies(mini_ws, mini_task):
    res = design.run_design_stage(mini_ws, mini_task, lambda messages, n: None)
    assert res["status"] == "failed" and "D1" in res["reason"]
    assert res["stages"]["requirements"]["ok"] is False
    assert len(res["stages"]["requirements"]["calls"]) == 2

    good = _good_mini()

    def bad_d2(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": good["requirements"]}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            return {"content": json.dumps({"api_contract": good["api_contract"],
                                            "invariants": good["invariants"]}),
                    "timings": {}}
        if "white-box and black-box" in system:
            return {"content": "not json", "timings": {}}
        return {"content": "{}", "timings": {}}

    res2 = design.run_design_stage(mini_ws, mini_task, bad_d2)
    assert res2["status"] == "failed" and "D2" in res2["reason"]
    assert res2["stages"]["requirements"]["ok"] is True
    assert res2["stages"]["tests"]["ok"] is False


def test_run_design_stage_unparsed_alignment_and_repair_no_change(mini_ws, mini_task):
    good = _good_mini()

    def base(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": good["requirements"]}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            return {"content": json.dumps({"api_contract": good["api_contract"],
                                            "invariants": good["invariants"]}),
                    "timings": {}}
        if "white-box and black-box" in system:
            return {"content": json.dumps({"tests": good["tests"]}), "timings": {}}
        if "planning the phases" in system:
            return {"content": json.dumps({"phases": good["phases"],
                                           "invariants": good["invariants"]}),
                    "timings": {}}
        return {"content": "{}", "timings": {}}

    res = design.run_design_stage(mini_ws, mini_task, base)
    # An empty JSON object is not a valid alignment verdict: fail closed.
    assert res["status"] == "failed", res
    assert "supervisor" in res["reason"].lower()
    assert res["supervisor"]["calls"] == 1
    assert len(res["supervisor"]["calls_meta"]) >= 2
    assert res["stages"]["requirements"]["ok"]
    assert res["stages"]["phases"]["ok"]

    def issue_and_noop_repair(messages, n):
        system = messages[0]["content"]
        if "reviewing a design" in system:
            return {"content": json.dumps({
                "verdict": "mismatch",
                "issues": [{"item": "W1", "quote": "The cache must honour TTL on read",
                            "why": "W1 is weak"}],
                "questions": []}), "timings": {}}
        if "repairing a design" in system:
            return {"content": json.dumps(good), "timings": {}}
        return base(messages, n)

    res2 = design.run_design_stage(mini_ws, mini_task, issue_and_noop_repair)
    assert res2["status"] == "tradeoff"
    assert res2["reason"] == "the alignment repair produced no change"
    assert res2["failures"][0]["id"] == "alignment"
    assert res2["failures"][0]["item"] == "W1"
    assert any(o["id"] == "accept-tradeoff" for o in res2["options"])


# ---------------------------------------------------------------------------
# repo_index.py
# ---------------------------------------------------------------------------

def _make_repo(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    pkg = ws / "whack26" / "pkg"
    tests = ws / "tests"
    pkg.mkdir(parents=True)
    tests.mkdir(parents=True)
    (pkg / "mod.py").write_text(
        '"""Mod docs."""\n'
        'from functools import wraps\n\n'
        '@wraps\nclass Outer:\n'
        '    """Outer contract."""\n\n'
        '    class Inner:\n'
        '        """Inner contract."""\n\n'
        '        def deep(self):\n'
        '            return 1\n\n'
        '    async def fetch(self, x: int = 1) -> str:\n'
        '        """Fetch contract."""\n'
        '        return str(x)\n\n'
        'async def top_async(a):\n'
        '    return a\n\n'
        'def _private():\n'
        '    return 0\n', encoding="utf-8")
    (pkg / "bad.py").write_text("def broken(:\n", encoding="utf-8")
    (pkg / "empty.py").write_text("", encoding="utf-8")
    (tests / "test_mod.py").write_text(
        "from whack26.pkg.mod import Outer\n\n"
        "def test_a():\n    assert 1\n\n"
        "def test_b():\n    assert 2\n\n"
        "def test_c():\n    assert 3\n\n"
        "def test_d():\n    assert 4\n", encoding="utf-8")
    (tests / "test_bad.py").write_text("def broken(:\n", encoding="utf-8")
    return ws


def test_ast_index_async_nested_decorators_and_syntax_errors(tmp_path):
    ws = _make_repo(tmp_path)
    res = ri.generate_index(ws)
    mod = next(m for m in res["modules"] if m["path"] == "whack26/pkg/mod.py")
    syms = {s["qualname"]: s for s in mod["symbols"]}
    assert syms["Outer"]["kind"] == "class"
    assert syms["Outer"]["decorators"] == ["wraps"]
    assert syms["Outer"]["start_line"] == 4  # includes decorator line
    assert syms["Outer"]["contract"] == "Outer contract."
    assert syms["Outer.Inner"]["kind"] == "class"
    assert syms["Outer.Inner"]["parent"] == "Outer"
    assert syms["Outer.Inner.deep"]["kind"] == "method"
    assert syms["Outer.fetch"]["kind"] == "async_method"
    assert syms["Outer.fetch"]["signature"] == (
        "async def fetch(self, x: int=1) -> str")
    assert syms["top_async"]["kind"] == "async_function"
    assert syms["top_async"]["signature"] == "async def top_async(a)"
    assert syms["_private"]["public"] is False
    assert syms["_private"]["duplicate"] is False
    assert mod["public_exports"] == ["Outer", "top_async"]

    bad = next(m for m in res["modules"] if m["path"] == "whack26/pkg/bad.py")
    assert bad["symbols"] == [] and bad["purpose"] == ""
    assert bad["error"].startswith("SyntaxError:") and "(line 1)" in bad["error"]
    empty = next(m for m in res["modules"] if m["path"] == "whack26/pkg/empty.py")
    assert empty["line_range"] is None and empty["line_count"] == 0
    test_bad = next(t for t in res["tests"] if t["path"] == "tests/test_bad.py")
    assert test_bad["error"].startswith("SyntaxError:")
    assert "ERROR: SyntaxError" in res["skeleton_md"]
    assert "## whack26/pkg/empty.py [lines empty]" in res["skeleton_md"]
    assert "def _private" not in res["skeleton_md"]
    assert "async def top_async(a) [18-19]" in res["skeleton_md"]
    assert "- tests/test_mod.py [lines 1-13] (4 tests)" in res["skeleton_md"]


def test_resolve_ws_path_read_range_and_format_range_edges(tmp_path):
    ws = _make_repo(tmp_path)
    with pytest.raises(ValueError):
        ri._resolve_ws_path(ws, "")
    with pytest.raises(ValueError):
        ri._resolve_ws_path(ws, "a/../b.py")
    with pytest.raises(ValueError):
        ri._resolve_ws_path(ws, "../outside.py")
    assert ri._resolve_ws_path(ws, "whack26\\pkg\\mod.py").name == "mod.py"
    with pytest.raises(ValueError):
        ri.read_range(ws, "whack26/pkg/mod.py", "x", 2)
    r = ri.read_range(ws, "whack26/pkg/mod.py", 10, 3)
    assert r["start"] == 10 and r["end"] == 10 and r["requested"] == [10, 3]
    long_text = "x" * 40 + "\n" + "y" * 40 + "\n"
    (ws / "whack26" / "long.py").write_text(long_text, encoding="utf-8")
    r2 = ri.read_range(ws, "whack26/long.py", 1, 2, max_lines=5, max_chars=20)
    assert r2["truncated"] is True and r2["text"].endswith("# ... truncated ...")
    assert r2["end"] == 2
    empty = ri.format_range(ws, "whack26/pkg/empty.py", 1, 3)
    assert "lines 1-0 (empty file)" in empty
    truncated = ri.format_range(ws, "whack26/pkg/mod.py", 1, 100, max_lines=2)
    assert "(truncated)" in truncated and "lines 1-2" in truncated
    assert "READ RANGE ERROR" in ri.format_range(ws, "../escape.py", 1, 2)


def test_render_skeleton_priority_exclude_truncation_and_lists(tmp_path):
    ws = _make_repo(tmp_path)
    exports = [f"sym{i}" for i in range(15)]
    (ws / "whack26" / "pkg" / "many.py").write_text(
        '"""Many."""\n__all__ = ' + json.dumps(exports) + "\n"
        + "\n".join(f"def sym{i}():\n    return {i}" for i in range(15)) + "\n",
        encoding="utf-8")
    for ti in range(7):
        (ws / "tests" / f"test_many{ti}.py").write_text(
            "from whack26.pkg.many import sym0\n\n"
            "def test_a():\n    pass\n"
            + "".join(f"def test_{j}():\n    pass\n" for j in range(4)),
            encoding="utf-8")
    idx = ri.generate_index(ws)
    sk = idx["skeleton_md"]
    assert "exports: sym0, sym1, sym2, sym3, sym4, sym5, sym6, sym7, sym8, sym9, sym10, sym11, ... (+3 more)" in sk
    assert "tests: tests/test_many0.py, tests/test_many1.py, tests/test_many2.py, tests/test_many3.py, tests/test_many4.py, ... (+2 more)" in sk
    assert "- tests/test_many0.py [lines 1-12] (5 tests)" in sk
    assert "tests/test_many0.py" in next(
        m for m in idx["modules"] if m["path"] == "whack26/pkg/many.py")["related_tests"]

    rendered = ri.render_skeleton(
        idx["symbol_index"],
        priority_paths=["whack26/pkg/many.py"],
        exclude_paths=["whack26/pkg/bad.py"])
    assert "whack26/pkg/bad.py" not in rendered
    assert rendered.index("## whack26/pkg/many.py") < rendered.index("## whack26/pkg/mod.py")
    cut = ri.render_skeleton(idx["symbol_index"], max_chars=200)
    assert "skeleton truncated to fit the context budget" in cut
    assert len(cut) <= 201
    assert cut.endswith("...\n")


def test_find_symbol_ranking_limit_wrapper_and_tests(tmp_path):
    ws = _make_repo(tmp_path)
    res = ri.generate_index(ws)
    hits = ri.find_symbol(res, "fetch")
    assert hits and hits[0]["qualname"] == "Outer.fetch"
    assert hits[0]["kind"] == "async_method" and hits[0]["is_test"] is False
    qual = ri.find_symbol(res, "Outer.Inner.deep", exact=True)
    assert len(qual) == 1 and qual[0]["name"] == "deep"
    assert ri.find_symbol(res, "Outer.Inner.deep", exact=True, kind="class") == []
    assert ri.find_symbol(res, "outer.inner", exact=False, path="pkg\\mod.py")
    assert ri.find_symbol(res, "test_a", include_tests=True)[0]["is_test"] is True
    assert ri.find_symbol(res, "test_a", include_tests=False) == []
    # wrapper result ({"symbol_index": ...}) and limit are accepted
    wrapped = {"symbol_index": res["symbol_index"]}
    assert len(ri.find_symbol(wrapped, "e", limit=2)) == 2
    assert len(ri.find_symbol(res, "e", limit=0)) == 0
    # exact/prefix/contains ranking
    idx = {"modules": [{"path": "a.py", "symbols": [
        {"name": "xyzfoo", "qualname": "xyzfoo", "path": "a.py", "start_line": 1},
        {"name": "foo", "qualname": "foo", "path": "a.py", "start_line": 2},
        {"name": "foobar", "qualname": "foobar", "path": "a.py", "start_line": 3},
    ]}]}
    assert [h["name"] for h in ri.find_symbol(idx, "foo")] == [
        "foo", "foobar", "xyzfoo"]


def test_extract_refs_module_name_and_public_exports():
    env_name = "HARNESS_" + "X"
    env, flags = ri.extract_refs([
        f"{env_name} and POST and --flag and x--bad and --ok", "UNUSED"])
    assert env == [env_name]
    assert flags == ["--flag", "--ok"]
    many_env = " ".join(f"VAR_{i}_X" for i in range(60))
    many_flags = " ".join(f"--flag{i}" for i in range(60))
    env2, flags2 = ri.extract_refs([many_env, many_flags])
    assert len(env2) == ri.MAX_ENV_REFS == 40
    assert len(flags2) == ri.MAX_FLAG_REFS == 40
    assert env2 == sorted(env2) and flags2 == sorted(flags2)
    assert ri._module_name("pkg/__init__.py") == "pkg"
    assert ri._module_name("a\\b\\c.py") == "a.b.c"
    tree = ast.parse(
        '__all__ = ("A", "B")\nclass A: pass\nasync def B(): pass\n'
        'def _p(): pass\nx, y = 1, 2\nz: int = 3\n')
    assert ri._public_exports(tree) == ["A", "B"]
    tree2 = ast.parse('__all__ = ["x"] + ["y"]\ndef f(): pass\ndef f(): pass\n')
    assert ri._public_exports(tree2) == ["f"]
    tree3 = ast.parse('__all__: tuple = ("T",)\ndef g(): pass\n')
    assert ri._public_exports(tree3) == ["T"]


def test_workspace_fingerprint_determinism_and_grep_cli_edges(tmp_path, monkeypatch):
    ws = _make_repo(tmp_path)
    fp = ri.workspace_fingerprint(ws)
    paths = [f["path"] for f in fp["files"]]
    assert paths == sorted(paths) and "tests/test_mod.py" in paths
    assert fp["module_count"] == 3 and fp["test_count"] == 2
    h = ri.workspace_hash(ws)
    (ws / "notes.txt").write_text("not python", encoding="utf-8")
    assert ri.workspace_hash(ws) == h
    assert ri.workspace_hash(ws, include_tests=False) != h
    assert ri.workspace_fingerprint(ws, include_tests=False)["test_count"] == 0
    custom = ws / "vendor_custom"
    custom.mkdir()
    (custom / "noise.py").write_text("def noise():\n    return 1\n", encoding="utf-8")
    assert ri.workspace_hash(ws) != ri.workspace_hash(ws, skip_dirs=["vendor_custom"])
    missing = ri.workspace_fingerprint(tmp_path / "nope")
    assert missing["file_count"] == 0 and missing["hash"] == ri.workspace_hash(tmp_path / "nope")
    assert ri.workspace_fingerprint(tmp_path / "nope")["hash"] == missing["hash"]

    (ws / "whack26" / "pkg" / "sym.py").write_text(
        "TOKEN = '['\nclass FooBar:\n    pass\n", encoding="utf-8")
    res = ri.grep_matches(ws, "[")  # invalid regex falls back to a literal
    assert res["matches"] and res["matches"][0]["path"] == "whack26/pkg/sym.py"
    assert ri.grep_matches(ws, "foobar", case_sensitive=True)["matches"] == []
    assert ri.grep_matches(ws, "foobar", case_sensitive=False)["matches"]
    assert ri.grep_matches(ws, "class", include_tests=False, max_hits=1)["truncated"]
    assert ri.grep_matches(ws, "def ", regex=False)["matches"]

    assert ri._parse_range_spec("C:/x.py:1-2") == ("C:/x.py", 1, 2)
    with pytest.raises(ValueError):
        ri._parse_range_spec("nope")
    monkeypatch.chdir(tmp_path)
    assert ri.main(["--ws", str(tmp_path / "missing")]) == 2
    assert ri.main(["--ws", str(ws), "--read-range", "bad-spec"]) == 2


# ---------------------------------------------------------------------------
# opencode_model.py
# ---------------------------------------------------------------------------

def test_config_loading_paths_and_uninstall_edges(tmp_path, monkeypatch):
    missing = tmp_path / "nope.jsonc"
    assert om.load_open_code_config(missing)["$schema"].endswith("config.json")
    bom = tmp_path / "bom.json"
    bom.write_bytes(b"\xef\xbb\xbf" + json.dumps({"model": "x/y"}).encode("utf-8"))
    assert om.load_open_code_config(bom) == {"model": "x/y"}
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not plain JSON"):
        om.load_open_code_config(bad)
    arr = tmp_path / "arr.json"
    arr.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(RuntimeError, match="JSON object"):
        om.load_open_code_config(arr)

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({
        "model": "local-qwen/qwen4-35b-a3b",
        "providers": {"local-qwen": {"name": "ours"}, "keep": {"name": "other"}},
    }), encoding="utf-8")
    om.uninstall_config(cfg)
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["providers"] == {"keep": {"name": "other"}}
    assert "model" not in data
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps({
        "model": "existing/model", "providers": {"keep": {"name": "other"}}}),
        encoding="utf-8")
    before = custom.read_text(encoding="utf-8")
    om.uninstall_config(custom)
    assert custom.read_text(encoding="utf-8") == before
    provider = om.provider_config(port=9999, host="h", alias="my-alias")
    assert provider["settings"]["baseURL"] == "http://h:9999/v1"
    model = provider["models"][om.MODEL_ID]
    assert model["modelID"] == "my-alias" and model["capabilities"]["tools"] is True

    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    assert om.default_opencode_config_path() == xdg / "opencode" / "opencode.jsonc"
    (xdg / "opencode").mkdir(parents=True)
    (xdg / "opencode" / "opencode.json").write_text("{}", encoding="utf-8")
    assert om.default_opencode_config_path().name == "opencode.json"
    (xdg / "opencode" / "opencode.jsonc").write_text("{}", encoding="utf-8")
    assert om.default_opencode_config_path().name == "opencode.jsonc"
    monkeypatch.delenv("XDG_CONFIG_HOME")
    home = tmp_path / "home"
    monkeypatch.setenv("USERPROFILE", str(home))
    assert om.default_opencode_config_path() == home / ".config" / "opencode" / "opencode.jsonc"


class _FakeResp:
    def __init__(self, body: bytes = b"", status: int = 200):
        self.body = body
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.body


def test_http_health_models_warmup_and_timings_tail(monkeypatch):
    def fake_urlopen(req, timeout=60):
        url = getattr(req, "full_url", req)
        if "/health" in url:
            if "badhost" in url:
                raise OSError("nope")
            return _FakeResp(b"", 200 if ":1/" in url else 500)
        if "/v1/models" in url:
            if "empty" in url:
                return _FakeResp(b"[]", 200)
            if "failhost" in url:
                raise OSError("down")
            return _FakeResp(json.dumps({"data": [{"id": "m1"}]}).encode(), 200)
        if "/chat/completions" in url:
            return _FakeResp(json.dumps({
                "timings": {"prompt_n": 5, "predicted_n": 8}}).encode(), 200)
        return _FakeResp(b"{}", 200)

    monkeypatch.setattr(om.urllib.request, "urlopen", fake_urlopen)
    assert om.health(1) == {"ok": True}
    assert om.health(2) == {"ok": False}
    bad = om.health(1, "badhost")
    assert bad["ok"] is False and "nope" in bad["error"]
    assert om.list_models(1) == [{"id": "m1"}]
    assert om.list_models(1, "empty") == []
    assert om.list_models(1, "failhost") == []
    warm = om.warmup(1, timeout=1)
    assert warm["ok"] is True and warm["prompt_n"] == 5 and warm["predicted_n"] == 8

    assert om.extract_timings_tail(b"no timings here") is None
    assert om.extract_timings_tail(b'data: {"timings": [1, 2]}') is None
    assert om.extract_timings_tail(b'data: {"timings": {"a": 1}}\n'
                                   b'data: {"timings": {"a": 2}}') == {"a": 2}
    # warmup error path
    def fail_urlopen(req, timeout=60):
        raise OSError("connection refused")

    monkeypatch.setattr(om.urllib.request, "urlopen", fail_urlopen)
    err = om.warmup(1)
    assert err["ok"] is False and "connection refused" in err["error"]


def test_classify_turn_and_prompt_hash_variants():
    base = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert om.classify_turn({"messages": []}) == ("normal", "no-messages", [])
    assert om.choose_depth({"messages": []}, 5, 6, 7) == (5, "no-messages")
    block = base + [{"role": "assistant", "content": [
        {"type": "tool_result", "content": "x"}]}]
    assert om.classify_turn({"messages": block}) == (
        "tool_edit", "tool-result:unknown", [])
    unknown_id = base + [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "1", "function": {"name": "edit"}}]},
        {"role": "tool", "tool_call_id": "zzz", "content": "r"}]
    # the unmatched tool result still sees the assistant call's name
    assert om.classify_turn({"messages": unknown_id}) == (
        "tool_edit", "tool-result:edit", ["edit"])
    mixed = base + [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "1", "function": {"name": "Read"}},
            {"id": "2", "name": "grep"}]},
        {"role": "tool", "tool_call_id": "1", "content": "r"},
        {"role": "tool", "tool_call_id": "2", "content": "r"}]
    assert om.classify_turn({"messages": mixed}) == (
        "tool_read", "tool-result:grep,read", ["grep", "read"])
    assert om.choose_depth({"messages": mixed}, 2, 4, 3) == (
        3, "tool-result:grep,read")
    assert om._extract_tool_names({"tool_calls": [
        {"name": "legacy"}, {"function": {"name": ""}}, "bad"]}) == ["legacy", ""]

    body = {"model": "m", "messages": [{"role": "system", "content": "s"}]}
    h = om.system_prompt_hash(body)
    assert h and len(h) == 16
    assert om.system_prompt_hash(dict(body, tool_choice="auto")) != h
    assert om.system_prompt_hash(dict(body, parallel_tool_calls=True)) != h
    assert om.system_prompt_hash(dict(body, chat_template_kwargs={"x": 1})) != h
    assert om.system_prompt_hash({"messages": [{"role": "user", "content": "x"}]}) is None
    two_sys = dict(body, messages=[
        {"role": "system", "content": "s"}, "not a dict",
        {"role": "system", "content": "s2"}])
    assert om.system_prompt_hash(two_sys) != h


def test_adaptive_depth_invalid_timings_disabled_and_snapshot():
    disabled = om.AdaptiveDepth(enabled=False)
    disabled.record("normal", 2, {"predicted_per_second": 10,
                                  "draft_n": 2, "draft_n_accepted": 1})
    assert disabled.choose("normal") == (2, "static")
    assert disabled.choose("unknown") == (2, "static")
    assert disabled.snapshot()["normal"]["depths"]["2"]["n"] == 0

    a = om.AdaptiveDepth(max_depth=1)
    assert a.candidates == {"normal": [1], "tool_read": [1], "tool_edit": [1]}
    assert a.choose("normal") == (1, "base")
    a.record("normal", 2, {"predicted_per_second": 10, "draft_n": 2,
                           "draft_n_accepted": 1})
    a.record("normal", 2, {"predicted_per_second": 20, "draft_n": 2,
                           "draft_n_accepted": 1})
    snap = a.snapshot()["normal"]["depths"]["2"]
    assert snap == {"n": 2, "ewma_tps": 15.0, "last_acc": 0.5}

    b = om.AdaptiveDepth()
    for timings in (
        None, {}, {"predicted_per_second": 0, "draft_n": 1},
        {"predicted_per_second": "x", "draft_n": 1},
        {"predicted_per_second": 10, "draft_n": 0},
        {"predicted_per_second": 10},
    ):
        b.record("normal", 2, timings)
    assert b.snapshot()["normal"]["depths"]["2"]["n"] == 0
    b.record("bogus", 2, {"predicted_per_second": 10, "draft_n": 2,
                          "draft_n_accepted": "1"})
    assert b.snapshot()["normal"]["depths"]["2"] == {
        "n": 1, "ewma_tps": 10.0, "last_acc": 0.5}
    assert set(b.snapshot()) == {"normal", "tool_read", "tool_edit"}


def test_slot_api_prune_cache_and_index_edges(tmp_path, monkeypatch):
    monkeypatch.setattr(om, "OUT_DIR", tmp_path)
    monkeypatch.setattr(om, "SLOT_DIR", tmp_path / "slots")
    monkeypatch.setattr(om, "KV_CACHE_INDEX", tmp_path / "kv_cache_index.json")
    (tmp_path / "slots").mkdir()
    for name in ("sys_a.bin", "sys_b.bin", "other.bin"):
        (tmp_path / "slots" / name).write_bytes(b"x")

    kept, removed = om.prune_kv_cache({}, keep=5)
    assert kept == {} and sorted(removed) == ["sys_a.bin", "sys_b.bin"]
    assert (tmp_path / "slots" / "other.bin").exists()
    entries = {"old": {"filename": "sys_a.bin", "created_at": 1.0},
               "new": {"filename": "sys_b.bin", "created_at": 5.0}}
    kept2, _ = om.prune_kv_cache(entries, keep=0)
    assert list(kept2) == ["new"]  # keep is clamped to at least 1
    monkeypatch.setattr(om.urllib.request, "urlopen",
                        lambda req, timeout=60: _FakeResp(b'{"n_restored": 4, "n_read": 99}'))
    res = om.slot_api(8097, "restore", "f.bin", slot=2)
    assert res["ok"] is True and res["n_tokens"] == 4 and res["n_bytes"] == 99
    monkeypatch.setattr(om.urllib.request, "urlopen",
                        lambda req, timeout=60: _FakeResp(b'{"nope": 1}'))
    failed = om.slot_api(8097, "save", "f.bin")
    assert failed["ok"] is False and failed["n_tokens"] is None
    assert "nope" in failed["error"]

    def boom(req, timeout=60):
        raise OSError("down")

    monkeypatch.setattr(om.urllib.request, "urlopen", boom)
    err = om.slot_api(8097, "save", "f.bin")
    assert err["ok"] is False and err["error"] == "down"

    (tmp_path / "kv_cache_index.json").write_text("not json", encoding="utf-8")
    assert om.load_kv_cache_index() == {}
    assert om.load_kv_cache_index() is not None
    monkeypatch.setattr(om, "OUT_DIR", tmp_path / "blocked")
    (tmp_path / "blocked").write_text("file, not dir", encoding="utf-8")
    om.save_kv_cache_index({"h": {}})  # silently ignored on OSError


def test_state_slot_router_gpuq_and_log_helpers(tmp_path, monkeypatch):
    monkeypatch.setattr(om, "OUT_DIR", tmp_path)
    monkeypatch.setattr(om, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(om, "PROXY_LOG", tmp_path / "proxy.log")
    assert om._read_state() == {}
    om._write_state({"job_id": "job-1", "port": 1})
    assert om._read_state() == {"job_id": "job-1", "port": 1}
    (tmp_path / "state.json").write_text("{bad", encoding="utf-8")
    assert om._read_state() == {}

    monkeypatch.setattr(om, "GPUQ", tmp_path / "missing-gpuq.cmd")
    monkeypatch.setattr(om.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="gpuq not found"):
        om._gpuq_cmd()
    monkeypatch.setattr(om.shutil, "which", lambda name: "found-gpuq")
    assert om._gpuq_cmd() == "found-gpuq"

    om.log_proxy_event("ev", x=1)
    body = {"stream": True, "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "1", "function": {"name": "read"}}]}]}
    om.log_proxy_request("/v1/chat/completions?x=1", body, 3,
                         "tool-result:read", extra={"extra": 2})
    rows = [json.loads(line) for line in
            (tmp_path / "proxy.log").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["event"] == "ev" and rows[0]["x"] == 1
    assert rows[1]["path"] == "/v1/chat/completions" and rows[1]["depth"] == 3
    assert rows[1]["stream"] is True and rows[1]["last_tool_calls"] == ["read"]
    assert rows[1]["n_messages"] == 2 and rows[1]["extra"] == 2

    router = om.SlotRouter(0)
    assert router.snapshot()["n_slots"] == 1
    with pytest.raises(ValueError):
        router.release(5)
    slot = router.acquire("h")
    router.release(slot, syshash="other")
    assert router.active_hash(slot) == "other"
    router.set_hash(slot, "updated")
    assert router.active_hash(slot) == "updated"
    cmd = om.build_server_cmd(np=0, extra_args=["--foo", "bar"], port=9000,
                              host="h", alias="al", model=Path("m.gguf"),
                              ple=Path("p.gguf"))
    assert "-np" in cmd and cmd[cmd.index("-np") + 1] == "1"
    assert cmd[-2:] == ["--foo", "bar"]
    assert "h" in cmd and "9000" in cmd and "m.gguf" in cmd and "p.gguf" in cmd


# ---------------------------------------------------------------------------
# gui_config.py
# ---------------------------------------------------------------------------

NEW_FLAGS = (
    "HARNESS_FAIL_FAST_PHASE", "HARNESS_MAX_WALL_S", "HARNESS_PYTEST_XDIST",
    "HARNESS_GATE_TIMEOUT_S", "HARNESS_FINAL_GATE_TIMEOUT_S",
    "HARNESS_REPAIR_PREFETCH", "HARNESS_NEXT_PHASE_PREFETCH",
    "HARNESS_REPAIR_PREFETCH_FORK", "HARNESS_PREFETCH_WAIT_S",
    "HARNESS_SELF_REVIEW", "HARNESS_SELF_REVIEW_N", "HARNESS_REPAIR_ATTEMPTS",
    "HARNESS_ERROR_ORIGIN_TURN", "HARNESS_ERROR_ORIGIN_MAX",
    "HARNESS_TYPECHECK", "HARNESS_REQUIRE_TYPED",
)


def test_recent_gui_flags_defaults_env_and_task_discovery(tmp_path, monkeypatch):
    expected = {
        "HARNESS_FAIL_FAST_PHASE": ("bool", False),
        "HARNESS_MAX_WALL_S": ("int", 0),
        "HARNESS_PYTEST_XDIST": ("str", "auto"),
        "HARNESS_GATE_TIMEOUT_S": ("int", 600),
        "HARNESS_FINAL_GATE_TIMEOUT_S": ("int", 900),
        "HARNESS_REPAIR_PREFETCH": ("choice", "fork"),
        "HARNESS_NEXT_PHASE_PREFETCH": ("bool", False),
        "HARNESS_REPAIR_PREFETCH_FORK": ("bool", True),
        "HARNESS_PREFETCH_WAIT_S": ("int", 120),
        "HARNESS_SELF_REVIEW": ("bool", False),
        "HARNESS_SELF_REVIEW_N": ("int", 700),
        "HARNESS_ERROR_ORIGIN_TURN": ("bool", False),
        "HARNESS_ERROR_ORIGIN_MAX": ("int", 2),
        "HARNESS_TYPECHECK": ("choice", "fast"),
        "HARNESS_REQUIRE_TYPED": ("bool", False),
        "HARNESS_REPAIR_ATTEMPTS": ("int", 4),
    }
    cfg = gc.default_config()
    env = gc.env_for(cfg)
    for key, (kind, default) in expected.items():
        field = gc.FIELDS_BY_KEY[key]
        assert field["kind"] == kind and field["default"] == default
        assert key in gc.ENV_KEYS and key in env
        if kind == "bool":
            assert env[key] == ("1" if default else "0")
        else:
            assert env[key] == str(default)
    assert gc.FIELDS_BY_KEY["HARNESS_REPAIR_PREFETCH"]["choices"] == [
        "fork", "0", "next_phase"]
    assert gc.FIELDS_BY_KEY["HARNESS_REPAIR_ATTEMPTS"]["max"] == 12
    assert "HARNESS_DEADLINE_TS" in gc.DERIVED_ENV_KEYS
    assert "HARNESS_DEADLINE_TS" not in gc.ENV_KEYS

    tasks = tmp_path / "tasks"
    for name in ("ls2", "ls1", "noise"):
        (tasks / name).mkdir(parents=True)
    (tasks / "ls2" / "task.json").write_text("{}", encoding="utf-8")
    (tasks / "ls1" / "task.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(gc, "TASKS", tasks)
    assert gc.available_tasks() == ["ls1", "ls2"]
    monkeypatch.setattr(gc, "TASKS", tmp_path / "missing")
    assert gc.available_tasks() == []


def test_coerce_config_optional_empty_bool_and_derived_envs():
    cfg = gc.coerce_config({
        "HARNESS_FAIL_FAST_PHASE": "YES",
        "HARNESS_SELF_REVIEW": "off",
        "HARNESS_REPAIR_PREFETCH_FORK": "0",
        "HARNESS_JINJA": 0,
        "HARNESS_GATE_TIMEOUT_S": "30.9",
        "HARNESS_MAX_WALL_S": "bad",
        "HARNESS_SPS": "bad",
        "HARNESS_CHAT_MODEL": None,
        "HARNESS_PYTEST_XDIST": "4",
        "HARNESS_REPAIR_PREFETCH": "full",
        "unknown_key": "ignored",
    })
    assert cfg["HARNESS_FAIL_FAST_PHASE"] is True
    assert cfg["HARNESS_SELF_REVIEW"] is False
    assert cfg["HARNESS_REPAIR_PREFETCH_FORK"] is False
    assert cfg["HARNESS_JINJA"] is False
    assert cfg["HARNESS_GATE_TIMEOUT_S"] == 30
    assert cfg["HARNESS_MAX_WALL_S"] == 0
    assert cfg["HARNESS_SPS"] == 0.5
    assert cfg["HARNESS_CHAT_MODEL"] == ""
    assert cfg["HARNESS_PYTEST_XDIST"] == "4"
    assert cfg["HARNESS_REPAIR_PREFETCH"] == "full"
    assert "unknown_key" not in cfg
    for raw, want in (("true", True), ("no", False), ("", False),
                      ("ON", True), ("0", False)):
        assert gc.coerce_config({"HARNESS_SELF_REVIEW": raw})[
            "HARNESS_SELF_REVIEW"] is want
    env = gc.env_for(cfg)
    assert env["HARNESS_FAIL_FAST_PHASE"] == "1"
    assert env["HARNESS_SELF_REVIEW"] == "0"
    assert env["HARNESS_PYTEST_XDIST"] == "4"

    blank = gc.default_config()
    for key in gc.OPTIONAL_EMPTY_ENVS:
        blank[key] = "   "
    env_blank = gc.env_for(blank)
    assert not (gc.OPTIONAL_EMPTY_ENVS & set(env_blank))
    filled = dict(blank, HARNESS_CTK="q8_0", HARNESS_TOP_P="0.9",
                  HARNESS_PARENT_SLOT="2")
    env_filled = gc.env_for(filled)
    assert env_filled["HARNESS_CTK"] == "q8_0"
    assert env_filled["HARNESS_TOP_P"] == "0.9"
    assert env_filled["HARNESS_PARENT_SLOT"] == "2"
    assert "HARNESS_DEADLINE_TS" not in env_filled

    no_wait = gc.env_for(dict(gc.default_config(), live_wait=False))
    assert "HARNESS_ALIGN_WAIT_FILE" not in no_wait
    assert "HARNESS_ALIGN_WAIT_SEC" not in no_wait
    zero_wait = gc.env_for(dict(gc.default_config(), live_wait_timeout=0))
    assert zero_wait["HARNESS_ALIGN_WAIT_SEC"] == "0"
    assert zero_wait["HARNESS_ALIGN_WAIT_FILE"].endswith(".live_answers.json")


def test_args_for_optional_flags_attempts_and_extra_context():
    cfg = gc.default_config()
    cfg.update({
        "max_phases": 0, "attempts": 2, "parallel": 0, "oracle": False,
        "oracle_strict": True, "answers": "  ", "plan_file": "results/p.json",
        "planned_changes": "   \n", "extra_context": "a.py\n b.py,a.py, c.py\\d.py",
        "python_exe": "",
    })
    args = gc.args_for(cfg)
    assert args[0] == str(gc.PYTHON_EXE)
    assert "--max-phases" not in args
    assert args[args.index("--attempts") + 1] == "2"
    assert "--parallel" not in args
    assert "--no-oracle" in args and "--oracle-strict" in args
    assert "--answers" not in args and "--planned-changes" not in args
    assert args[args.index("--plan-file") + 1].endswith("results\\p.json") or \
        args[args.index("--plan-file") + 1].endswith("results/p.json")
    extras = [args[i + 1] for i, a in enumerate(args) if a == "--extra-context"]
    assert extras == ["a.py", "b.py", "c.py/d.py"]

    cfg2 = gc.default_config()
    cfg2.update({"attempts": 2, "parallel": 3, "max_phases": 4,
                 "answers": "results/a.json", "planned_changes": "Do X",
                 "planned_changes_file": "results/plan.md"})
    args2 = gc.args_for(cfg2)
    assert args2[args2.index("--max-phases") + 1] == "4"
    assert args2[args2.index("--attempts") + 1] == "2"
    assert args2[args2.index("--parallel") + 1] == "3"
    assert args2[args2.index("--answers") + 1].endswith("a.json")
    assert args2[args2.index("--planned-changes") + 1].endswith("plan.md")


def test_launch_command_env_roundtrip_and_preview():
    cfg = gc.default_config()
    cfg.update({"use_gpuq": False, "output": "results/unit.json"})
    assert gc.launch_command(cfg) == gc.args_for(cfg)
    cfg.update({
        "use_gpuq": True, "gpuq_cmd": "Z:/fake/gpuq.cmd", "job_name": "",
        "timeout_s": 0, "vram_mb": 0, "HARNESS_FAIL_FAST_PHASE": True,
        "HARNESS_MAX_WALL_S": 120, "HARNESS_PYTEST_XDIST": "2",
        "HARNESS_REPAIR_PREFETCH": "fork", "HARNESS_SELF_REVIEW": True,
        "HARNESS_REPAIR_ATTEMPTS": 2, "live_wait": True,
    })
    cmd = gc.launch_command(cfg)
    assert cmd[0] == "Z:/fake/gpuq.cmd" and cmd[1] == "submit"
    assert cmd[cmd.index("--name") + 1] == "gui-harness"
    assert cmd[cmd.index("--timeout") + 1] == "5400"
    assert "--vram" not in cmd
    env_pairs = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--env"]
    env = gc.env_for(cfg)
    assert env_pairs == [f"{k}={v}" for k, v in env.items()]
    for needle in ("HARNESS_FAIL_FAST_PHASE=1", "HARNESS_MAX_WALL_S=120",
                   "HARNESS_PYTEST_XDIST=2", "HARNESS_REPAIR_PREFETCH=fork",
                   "HARNESS_SELF_REVIEW=1", "HARNESS_REPAIR_ATTEMPTS=2"):
        assert needle in env_pairs
    sep = cmd.index("--")
    assert cmd[sep + 1] == gc.args_for(cfg)[0]
    assert cmd[sep + 2:] == gc.args_for(cfg)[1:]
    cfg["vram_mb"] = 9000
    assert gc.launch_command(cfg)[gc.launch_command(cfg).index("--vram") + 1] == "9000"
    prev = gc.preview_command(cfg)
    assert prev.startswith("cd /d ")
    assert "set HARNESS_FAIL_FAST_PHASE=1" in prev
    assert "gpuq.cmd" in prev and "submit" in prev


def test_gui_config_paths_split_and_planned_changes_helpers(tmp_path):
    assert gc.split_extra_context(["a.py", "b.py,a.py", "c\\d.py", " ", ""]) == [
        "a.py", "b.py", "c/d.py"]
    assert gc.split_extra_context(None) == []
    assert gc.split_extra_context("x.py\n y.py ") == ["x.py", "y.py"]
    assert gc.live_answers_path({"output": "a.b.json"}).name == "a.b.live_answers.json"
    assert gc.agent_log_path({}).name == "gui_run.agent_log.jsonl"
    assert gc.agent_log_md_path({"output": "out/res.json"}).name == "res.agent_log.md"
    assert gc.planned_changes_path({}).name == "planned_changes.md"
    assert gc.estimate_tokens("") == 0
    assert gc.estimate_tokens("abcd") == 1 and gc.estimate_tokens("abcde") == 2
    cfg = gc.coerce_config({
        "planned_changes_file": str(tmp_path / "sub" / "plan.md"),
        "planned_changes": "# Plan\n- change TTL",
    })
    saved = gc.save_planned_changes(cfg)
    assert saved.read_text(encoding="utf-8") == "# Plan\n- change TTL"


# ---------------------------------------------------------------------------
# gui_highlight.py
# ---------------------------------------------------------------------------

def test_python_spans_empty_async_and_fallback_scanner():
    assert gh.python_spans("") == []
    text = (
        "async def fetch(x):\n"
        "    value = f\"{x} def class\"\n"
        "    return await value\n"
        "@app.route('/x')\n"
        "class Box:\n"
        "    pass\n"
    )
    got = set(span_texts(text, gh.python_spans(text)))
    assert ("keyword", "async") in got and ("keyword", "await") in got
    assert ("defname", "fetch") in got and ("classname", "Box") in got
    assert ("decorator", "@app.route") in got
    # f-string literal words on line 1 are strings, never keywords/names
    line1_spans = [(col, length, kind) for ln, col, length, kind in
                   gh.python_spans(text) if ln == 1]
    assert line1_spans and all(kind == "string" for _, _, kind in line1_spans)
    # fallback scanner handles unterminated strings, multiline triple quotes,
    # comments, self/cls, numbers and decorators without raising.
    broken = (
        "@deco\n"
        "def broken(x):\n"
        "    s = 'unterminated\n"
        "    t = \"\"\"multi\n"
        "still string def\n"
        "\"\"\"\n"
        "    return self.v + 42  # tail def\n"
    )
    spans = gh._fallback_python_spans(broken)
    got2 = set(span_texts(broken, spans))
    assert ("decorator", "@deco") in got2
    assert ("keyword", "def") in got2 and ("keyword", "return") in got2
    assert ("self", "self") in got2 and ("number", "42") in got2
    assert ("comment", "# tail def") in got2
    assert any(kind == "string" and txt == "still string def" for kind, txt in got2)
    assert not any(kind == "keyword" and txt == "def" and "string def" in txt
                   for kind, txt in got2)


def test_json_spans_escaped_keys_nested_and_empty():
    assert gh.json_spans("") == []
    text = '{"a\\"b": {"c": [1, -2.5e3, "true 12"]}, "empty": null, "ok": false}'
    got = gh.json_spans(text)
    texts = [(kind, txt) for kind, txt in span_texts(text, got)]
    assert ("key", '"a\\"b"') in texts
    assert ("key", '"c"') in texts
    assert ("string", '"true 12"') in texts
    assert ("keyword", "null") in texts and ("keyword", "false") in texts
    nums = [(col, length, kind) for ln, col, length, kind in got
            if ln == 0 and kind == "number"]
    assert len(nums) == 2
    # keywords/numbers inside array strings are not extra spans
    assert not any(kind == "keyword" and txt == "true" for kind, txt in texts)
    assert set(span_texts("[\"x\", 1, true]", gh.json_spans("[\"x\", 1, true]"))) == {
        ("string", '"x"'), ("number", "1"), ("keyword", "true")}


def test_markdown_spans_fences_languages_unclosed_and_empty():
    assert gh.markdown_spans("") == []
    text = (
        "~~~python\n"
        "def f():\n"
        "    return 1\n"
        "~~~\n"
        "```json\n"
        "{\"k\": 2}\n"
        "```\n"
        "```yaml\n"
        "a: true\n"
        "```\n"
        "```toml\n"
        "k = 1\n"
        "```\n"
        "```sql\n"
        "SELECT 1\n"
        "```\n"
        "```html\n"
        "<p>x</p>\n"
        "```\n"
        "```sh\n"
        "if true; then :; fi\n"
        "```\n"
    )
    kinds = {kind for *_, kind in gh.markdown_spans(text)}
    assert {"keyword", "defname", "number", "key"} <= kinds
    # unknown/unclosed fence highlights code lines, leaves blanks blank
    unclosed = gh.markdown_spans("```unknown\nline1\n\nline2\n")
    got = span_texts("```unknown\nline1\n\nline2\n", unclosed)
    assert ("code", "```") in got
    assert got.count(("code", "line1")) == 1 and got.count(("code", "line2")) == 1
    assert not any(txt == "" for _, txt in got)
    assert gh.markdown_spans("####### x\n#No\n1. item\n## Head\n") == [
        (2, 0, 2, "bullet"), (3, 0, 7, "heading")]


def test_toml_yaml_spans_tables_scalars_and_comments():
    toml = (
        "[[arr]]\n"
        "name = \"x # y\" # c\n"
        "'lit' = 'a b'\n"
        "dotted.key = TRUE\n"
        "n = -12.5\n"
    )
    tgot = set(span_texts(toml, gh.toml_spans(toml)))
    assert ("label", "[[arr]]") in tgot
    assert ("key", "name") in tgot and ("string", '"x # y"') in tgot
    assert ("comment", "# c") in tgot
    assert ("key", "dotted.key") in tgot and ("keyword", "TRUE") in tgot
    assert ("number", "-12.5") in tgot
    # '#' inside a quoted string is not a comment
    assert not any(kind == "comment" and txt.startswith("# y")
                   for kind, txt in tgot)
    assert gh.toml_spans("") == []
    assert gh._toml_comments_and_strings('k = "a # b" # c') == (
        [(4, 11)], 12)

    yml = (
        "- key: value\n"
        "items:\n"
        "  - one\n"
        "plain: \"a # b\"\n"
        "flag: off\n"
        "num: 3.5\n"
        "empty:\n"
    )
    ygot = set(span_texts(yml, gh.yaml_spans(yml)))
    assert ("key", "key") in ygot and ("bullet", "-") in ygot
    assert ("string", '"a # b"') in ygot
    assert ("keyword", "off") in ygot and ("number", "3.5") in ygot
    assert gh.yaml_spans("") == []


def test_csv_html_sql_shell_spans_edges():
    csv_text = 'name,count\n"x,y","q""z"\n 3.5 ,\n\n"7",8\n'
    cgot = span_texts(csv_text, gh.csv_spans(csv_text))
    assert ("key", "name") in cgot and ("key", "count") in cgot
    assert ("string", '"x,y"') in cgot and ("string", '"q""z"') in cgot
    assert ("number", "3.5") in cgot
    assert ("string", '"7"') in cgot  # quoted numeric stays a string
    assert gh.csv_spans("") == []
    assert gh._csv_cells('"a""b",c,') == [
        (0, 6, '"a""b"'), (7, 8, "c"), (9, 9, "")]

    html = "<div class=x data-y='z'>hi</div><!-- c -->\n"
    hgot = set(span_texts(html, gh.html_spans(html)))
    assert ("keyword", "div") in hgot and ("key", "class") in hgot
    assert ("string", "x") in hgot and ("string", "'z'") in hgot
    assert ("comment", "<!-- c -->") in hgot
    assert gh.html_spans("") == []

    sql = "select id from t where name = 'it''s' -- note\n"
    sgot = set(span_texts(sql, gh.sql_spans(sql)))
    assert ("keyword", "select") in sgot and ("keyword", "from") in sgot
    assert ("string", "'it''s'") in sgot and ("comment", "-- note") in sgot
    assert not any(txt == "it" and kind == "keyword" for kind, txt in sgot)
    assert gh.sql_spans("") == []

    sh = 'echo "a # b" # tail\nREM quiet\n:: colon\n$v = 1\n%PATH%\nif ($v) { true }\n'
    shgot = set(span_texts(sh, gh.shell_spans(sh)))
    assert ("string", '"a # b"') in shgot and ("comment", "# tail") in shgot
    assert ("comment", "REM quiet") in shgot and ("comment", ":: colon") in shgot
    assert ("self", "$v") in shgot and ("self", "%PATH%") in shgot
    assert ("keyword", "if") in shgot and ("keyword", "true") in shgot
    assert ("number", "1") in shgot
    assert gh.shell_spans("") == []


def test_spans_for_file_dispatch_and_prompt_spans_blocks():
    samples = {
        "a.PY": "def x():\n    pass\n",
        "a.pyw": "class X:\n    pass\n",
        "a.jsonl": '{"k": 1}\n',
        "a.markdown": "# H\n",
        "a.rst": "- item\n",
        "a.txt": "**bold**\n",
        "a.ini": "[sec]\nk = 1\n",
        "a.cfg": "k = true\n",
        "a.yaml": "k: true\n",
        "a.yml": "- item\n",
        "a.htm": "<p>x</p>\n",
        "a.xml": "<tag a='b'/>\n",
        "a.svg": "<svg></svg>\n",
        "a.sql": "SELECT 1\n",
        "a.cmd": "if 1==1 echo hi\n",
        "a.bat": "echo hi\n",
        "a.sh": "echo hi\n",
    }
    for name, body in samples.items():
        assert gh.spans_for_file(name, body), name
    assert gh.spans_for_file("unknown.xyz", "def x(): pass") == []
    assert gh.spans_for_file("noext", "def x(): pass") == []

    assert gh.prompt_spans("") == []
    prompt = (
        "API INDEX\n"
        "class Box:\n"
        "def helper(x: int = 2):\n"
        "    async def go():\n"
        "TASK:\n"
        "# Head\n"
        "- item\n"
    )
    blocks = [{"lang": "api", "start": 1, "end": 4}]
    spans = gh.prompt_spans(prompt, blocks=blocks)
    by_line = {}
    for ln, col, length, kind in spans:
        by_line.setdefault(ln, []).append((kind, prompt.splitlines()[ln][col:col + length]))
    assert ("label", "class Box:") in by_line[1]
    assert ("keyword", "def") in by_line[2] and ("defname", "helper") in by_line[2]
    assert ("builtin", "int") in by_line[2] and ("number", "2") in by_line[2]
    assert ("keyword", "async") in by_line[3] and ("defname", "go") in by_line[3]
    assert ("label", "TASK:") in by_line[4]
    # free prose falls back to markdown (heading + bullet), not Python keywords
    assert any(kind == "heading" for kind, _ in by_line.get(5, []))
    assert any(kind == "bullet" for kind, _ in by_line.get(6, []))
    assert not any(kind == "keyword" for ln in (0, 4, 5, 6)
                   for kind, _ in by_line.get(ln, []))
    # block end past EOF is clamped and header is highlighted
    clamped = gh.prompt_spans(
        "hdr\ndef f():\npass\n",
        blocks=[{"path": "a.py", "header": 0, "start": 1, "end": 99}])
    assert clamped[0] == (0, 0, 3, "fileheader")
    assert (1, 0, 3, "keyword") in clamped and (2, 0, 4, "keyword") in clamped
    # md block highlights only inside the block; unknown extension gets no inner spans
    md = gh.prompt_spans("plain\n# Head\n- bullet\n", blocks=[
        {"lang": "md", "start": 1, "end": 3}])
    assert (1, 0, 6, "heading") in md and (2, 0, 1, "bullet") in md


# ---------------------------------------------------------------------------
# gui_theme.py / command_palette.py
# ---------------------------------------------------------------------------

def test_theme_names_colors_editor_palette_and_stylesheets():
    assert gt.theme_name(None) == "dark"
    assert gt.theme_name("  LIGHT ") == "light"
    assert gt.theme_name("contrast") == "contrast"
    assert gt.theme_name("unknown") == "dark"
    assert gt.is_dark("light") is False
    assert gt.is_dark("contrast") is True and gt.is_dark("dark") is True
    assert gt.is_dark("unknown") is True
    dark = gt.theme_colors("dark")
    assert dark == gt.THEMES["dark"] and dark is not gt.THEMES["dark"]
    dark["bg"] = "#000000"
    assert gt.THEMES["dark"]["bg"] == "#1e1e1e"
    assert gt.theme_colors("bogus") == gt.THEMES["dark"]

    keys = {"gutter_bg", "gutter_fg", "gutter_fg_current", "line_sep",
            "current_line_bg", "bg", "fg"}
    for name in ("dark", "light", "contrast"):
        colors = gt.editor_colors(name)
        assert set(colors) == keys
        assert colors["bg"].startswith("#") and colors["fg"].startswith("#")
    assert len({gt.editor_colors(n)["bg"] for n in ("dark", "light", "contrast")}) == 3

    style_dark = gt.stylesheet("dark")
    assert style_dark == gt.STYLESHEET
    assert "#1e1e1e" in style_dark and "#007acc" in style_dark
    assert "#f4f4f4" in gt.stylesheet("light")
    assert "#ffff00" in gt.stylesheet("contrast")
    for style in (style_dark, gt.stylesheet("light"), gt.stylesheet("contrast")):
        assert not re.findall(r"__[A-Z_]+__", style)
    assert gt.stylesheet("unknown") == style_dark
    assert gt.stylesheet(None) == style_dark
    assert gt.apply_theme(None) is False


def test_command_palette_filtering_and_actions():
    pytest.importorskip("PySide6")
    pytest.importorskip("PySide6.QtWidgets")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from command_palette import CommandPalette
    app = QApplication.instance() or QApplication([])
    called = []
    dlg = CommandPalette()
    dlg.set_commands([
        {"category": "Run", "title": "Launch run", "shortcut": "F5",
         "tooltip": "start", "callback": lambda: called.append("launch")},
        {"category": "View", "title": "Theme: Light", "shortcut": "",
         "callback": lambda: called.append("theme")},
        {"category": "Go", "title": "Go to Agent Log", "shortcut": "Ctrl+L"},
    ])
    assert len(dlg.visible_commands()) == 3
    dlg.filter_commands("agent log")
    assert [c["title"] for c in dlg.visible_commands()] == ["Go to Agent Log"]
    assert "1 command(s)" in dlg.palette_hint.text()
    dlg.filter_commands("NOPE")
    assert dlg.visible_commands() == [] and dlg.run_selected() is False
    dlg.filter_commands("theme light")
    assert dlg.run_selected() is True and called == ["theme"]
    dlg.filter_commands("launch")
    assert dlg.run_selected() is True and called[-1] == "launch"
    dlg.close()
    app.processEvents()


def test_mutation_command_palette_parent_margins_labels_hint_and_navigation():
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget
    from command_palette import CommandPalette
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    dlg = CommandPalette(parent)
    assert dlg.parent() is parent
    margins = dlg.layout().contentsMargins()
    assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (10, 10, 10, 10)
    dlg.set_commands([
        {"category": "Run", "title": "Alpha", "shortcut": "F5"},
        {"category": "View", "title": "Beta", "shortcut": "F6"},
        {"category": "Go", "title": "Gamma", "shortcut": ""},
    ])
    dlg.filter_commands("")
    item0 = dlg.palette_list.item(0)
    assert item0 is not None and "Run" in item0.text() and "Alpha" in item0.text()
    assert "F5" in item0.text()
    dlg.filter_commands("alpha")
    hint = dlg.palette_hint.text()
    assert "1 command(s)" in hint and "matching 'alpha'" in hint
    dlg.filter_commands("")
    dlg.palette_list.setCurrentRow(0)
    QTest.keyClick(dlg.palette_search, Qt.Key_Down)
    app.processEvents()
    assert dlg.palette_list.currentRow() == 1
    QTest.keyClick(dlg.palette_search, Qt.Key_Up)
    app.processEvents()
    assert dlg.palette_list.currentRow() == 0
    QTest.keyClick(dlg.palette_search, Qt.Key_Up)
    app.processEvents()
    assert dlg.palette_list.currentRow() == 2
    dlg.close()
    parent.close()
    app.processEvents()


# ---------------------------------------------------------------------------
# Regression tests for bugs found during suite expansion
# ---------------------------------------------------------------------------

def test_replay_corpus_missing_case_is_a_regression(monkeypatch):
    def fake_corpus_run(tree, spec, py, timeout):
        return ({"cases": [], "setup_error": None},
                {"rc": 0, "timed_out": False, "tail": []})

    monkeypatch.setattr(oracle, "_corpus_run", fake_corpus_run)
    rep = oracle.replay_corpus(".", {
        "spec": {},
        "cases": [{"case": "hit", "status": "ok", "output": 1}],
    })
    assert rep["cases"]["hit"]["status"] == "missing"
    assert "hit" in rep["regressions"]
    assert rep["ok"] is False


def test_run_relations_missing_relations_file_returns_unclassified(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    res = oracle.run_relations(tree, tmp_path / "missing_relations.py")
    assert set(res) == {"__error__"}
    assert res["__error__"]["status"] == "unclassified"
    assert "missing relations file" in res["__error__"]["evidence"]


def test_list_models_non_list_or_missing_data_returns_empty(monkeypatch):
    monkeypatch.setattr(om, "_http_json", lambda url: {"object": "list"})
    assert om.list_models(1) == []
    monkeypatch.setattr(om, "_http_json", lambda url: {"data": "not-a-list"})
    assert om.list_models(1) == []
    monkeypatch.setattr(om, "_http_json", lambda url: ["not-a-dict"])
    assert om.list_models(1) == []


def test_sql_spans_do_not_treat_dashes_inside_strings_as_comments():
    sql = "SELECT '--x' FROM t\nSELECT 1 -- real comment\n"
    spans = gh.sql_spans(sql)
    texts = span_texts(sql, spans)
    assert ("string", "'--x'") in texts
    assert not any(kind == "comment" and txt.startswith("--x")
                   for kind, txt in texts)
    assert ("comment", "-- real comment") in texts
    # comments containing a quote after '--' are still comments
    sql2 = "SELECT 1 -- 'not a string'\n"
    texts2 = span_texts(sql2, gh.sql_spans(sql2))
    assert ("comment", "-- 'not a string'") in texts2
    assert not any(kind == "string" for kind, _ in texts2)


def test_toml_spans_no_overlap_for_quoted_keys_and_dates():
    text = '"a.b" = 1\nd = 2024-01-02\n'
    spans = gh.toml_spans(text)
    # quoted key is a key only, not both key and string
    assert ("key", '"a.b"') in span_texts(text, spans)
    assert not any(kind == "string" for kind, _ in span_texts(text, spans))
    # a date is one number span, not overlapping sub-number spans
    date_spans = [s for s in spans if s[0] == 1 and s[1] >= 4]
    assert [(kind, text.splitlines()[ln][col:col + length])
            for ln, col, length, kind in date_spans] == [("number", "2024-01-02")]
    # no two spans overlap on the same line
    for ln in (0, 1):
        line_spans = sorted((col, col + length) for l, col, length, _ in spans if l == ln)
        for (a, b), (c, d) in zip(line_spans, line_spans[1:]):
            assert b <= c, (line_spans,)


def test_mutation_oracle_call_root_nested_and_tautology_unit_names():
    func = ast.parse("outer()(inner)").body[0].value.func
    assert oracle._call_root(func) == "outer"
    src = "def test_x():\n    assert foo(1) == foo(2)\n"
    assert oracle.tautology_ok(src) is True
    assert oracle.tautology_ok(src, {"foo"}) is False
    assert oracle.tautology_ok("def test_y():\n    assert 1 == 2\n") is True
