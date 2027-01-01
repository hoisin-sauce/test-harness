"""Gold white-box and black-box tests for contract+invariant co-design.

White-box tests exercise the deterministic contract/signature/lookup internals.
Black-box tests drive the public planning-agent and task-runner pipeline with a
fake model and a standard test-environment answers lookup file
(``<task_dir>/answers.json`` and ``<workspace>/tests/answers.json``).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import design  # noqa: E402
import design_contract as dc  # noqa: E402
import design_efficacy as de  # noqa: E402
import invariant_tests as it  # noqa: E402
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
import outcome  # noqa: E402


def _workspace(tmp_path: Path, *, task_dir: Path | None = None):
    ws = tmp_path / "ws"
    pkg = ws / "whack26" / "pkg"
    pkg.mkdir(parents=True)
    (ws / "tests").mkdir()
    (pkg / "mod.py").write_text(
        "class Box:\n"
        "    def run(self):\n"
        "        return 1\n\n"
        "def helper(x):\n"
        "    return x\n", encoding="utf-8")
    (ws / "tests" / "test_ls_visible_demo.py").write_text(
        "def test_helper():\n    assert True\n\n"
        "def test_box():\n    assert True\n", encoding="utf-8")
    task = {
        "id": "codesign-mini",
        "spec": ["helper(x) returns x unchanged.",
                 "Box exposes run returning 1."],
        "required_files": ["whack26/pkg/mod.py"],
        "visible_test_paths": ["tests/test_ls_visible_demo.py"],
    }
    if task_dir is not None:
        task["_task_dir"] = str(task_dir)
    return ws, task


def _contract() -> dict:
    return {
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
    }


def _invariants() -> list[str]:
    return ["helper(x) returns x", "Box exposes run returning 1"]


def _requirements() -> list[dict]:
    return [
        {"id": "R1", "text": "helper returns x", "source": "spec:0",
         "oracle": "contract"},
        {"id": "R2", "text": "Box exposes run", "source": "spec:1",
         "oracle": "relation"},
    ]


def _tests() -> list[dict]:
    return [
        {"id": "W1", "kind": "white", "requirement": "R1",
         "target": "whack26.pkg.mod:helper", "oracle": "contract",
         "assertion": "helper returns x", "covers": []},
        {"id": "B1", "kind": "black", "requirement": "R2",
         "target": "whack26.pkg.mod:Box", "oracle": "relation",
         "assertion": "Box exposes run returning 1",
         "covers": ["test_helper", "test_box"]},
    ]


def _phases() -> list[dict]:
    return [
        {"id": 1, "goal": "helper contract", "files": ["whack26/pkg/mod.py"],
         "clauses": ["R1"], "tests": ["W1"], "depends_on": []},
        {"id": 2, "goal": "Box contract", "files": ["whack26/pkg/mod.py"],
         "clauses": ["R2"], "tests": ["B1"], "depends_on": [1]},
        {"id": 3, "goal": "verify both", "files": ["whack26/pkg/mod.py"],
         "clauses": ["R1", "R2"], "tests": ["W1", "B1"], "depends_on": [1]},
    ]


def _design_doc() -> dict:
    return {
        "requirements": _requirements(),
        "api_contract": _contract(),
        "invariants": _invariants(),
        "tests": _tests(),
        "phases": _phases(),
    }


def _fails(doc: dict, task: dict, ws: Path) -> list[dict]:
    return [f for f in design.design_check(doc, task, ws)
            if f.get("ok") is False]


# ===========================================================================
# GOLD WHITE-BOX: deterministic contract / signature / lookup internals
# ===========================================================================

def test_gold_white_normalize_contract_and_signature_parsing():
    raw = {
        "module": "whack26.pkg.mod",
        "exports": [
            {"symbol": "fn", "kind": "func",
             "signature": "fn(a, b=2, *, c=None) -> int",
             "params": [{"name": "a", "purpose": "first"},
                        {"name": "b", "purpose": "second"},
                        {"name": "c", "purpose": "keyword"}],
             "return": "int", "raises": [], "semantics": "adds values",
             "requirements": ["R1"]},
        ],
        "constants": [{"name": "MAX_X", "value": 3, "purpose": "limit"}],
        "exceptions": [{"name": "BadError", "bases": ["Exception"],
                        "when": "bad input"}],
        "protocols": [{"name": "client", "methods": ["get(url)"],
                       "behavior": "returns response"}],
        "testability": ["no network; fake client"],
    }
    norm = dc.normalize_contract(raw)
    kinds = {e["symbol"]: e["kind"] for e in norm["exports"]}
    assert kinds == {"fn": "function", "MAX_X": "constant",
                     "BadError": "exception", "client": "protocol"}
    fn = next(e for e in norm["exports"] if e["symbol"] == "fn")
    assert fn["parameters"] == {"a": "first", "b": "second", "c": "keyword"}
    assert fn["returns"] == "int" and fn["contract_refs"] == ["R1"]
    assert fn["module"] == "whack26.pkg.mod"

    info = dc.signature_info("fn(a, b=2, *, c=None) -> int")
    assert [p["name"] for p in info["params"]] == ["a", "b", "c"]
    assert info["defaults"] == {"b": "2", "c": "None"}
    assert info["keyword_only"] == ["c"] and info["required"] == ["a"]
    meth = dc.signature_info("get(self, key, default=None)")
    assert [p["name"] for p in meth["params"]] == ["key", "default"]
    cls = dc.signature_info("class Cache(path, *, size=10)")
    assert [p["name"] for p in cls["params"]] == ["path", "size"]
    var = dc.signature_info("f(a, *args, **kwargs)")
    assert [p["kind"] for p in var["params"]] == [
        "positional", "varargs", "kwargs"]
    posonly = dc.signature_info("f(a, /, b=2, *, c)")
    assert [p["kind"] for p in posonly["params"]] == [
        "positional-only", "positional", "keyword-only"]
    assert posonly["required"] == ["a", "c"]
    async_sig = dc.signature_info("async def fetch(url, *, timeout=1.5) -> bytes")
    assert [p["name"] for p in async_sig["params"]] == ["url", "timeout"]
    assert async_sig["defaults"] == {"timeout": "1.5"}
    str_default = dc.signature_info('f(label="a (b)", *, mode="o)")')
    assert str_default["defaults"] == {"label": "'a (b)'", "mode": "'o)'"}
    for bad in ("", "name(", "name(a=)", "class (x)", "123bad()"):
        with pytest.raises(ValueError):
            dc.signature_info(bad)


def test_planner_prompts_require_falsifiable_consistent_invariants():
    import design
    text = "\n".join([design.CONTRACT_SYS, design.SUPERVISOR_SYS,
                      design.REPAIR_SYS,
                      dict(design.ALIGN_CRITICS)["contract"]])
    assert "falsifiable" in text
    assert "vague" in text
    assert "duplicate" in text
    assert "rules/formula/examples" in text
    assert "synthetic helper APIs" in text or "private" in text


def test_gold_white_contract_rules_examples_and_duplicate_invariants(tmp_path):
    ws, task = _workspace(tmp_path)
    reqs = _requirements()
    inv = _invariants()
    good = json.loads(json.dumps(_contract()))
    entry = next(e for e in good["exports"] if e["symbol"] == "helper")
    entry["rules"] = {"formula": "x"}
    entry["examples"] = [{"args": [3], "kwargs": {}, "expected": 3}]
    assert dc.contract_check(good, inv, task, ws, requirements=reqs) == [
        {"id": "design_checks", "ok": True}]

    bad_formula = json.loads(json.dumps(good))
    next(e for e in bad_formula["exports"]
         if e["symbol"] == "helper")["rules"] = {"formula": "x +"}
    ev = [f for f in dc.contract_check(
        bad_formula, inv, task, ws, requirements=reqs)
        if f.get("ok") is False]
    assert any(f["id"] == "contract_rule_syntax" for f in ev)

    bad_name = json.loads(json.dumps(good))
    next(e for e in bad_name["exports"]
         if e["symbol"] == "helper")["rules"] = {"formula": "y"}
    ev = [f for f in dc.contract_check(
        bad_name, inv, task, ws, requirements=reqs)
        if f.get("ok") is False]
    assert any(f["id"] == "contract_rule_syntax"
               and "unknown name" in f["evidence"] for f in ev)

    bad_example = json.loads(json.dumps(good))
    next(e for e in bad_example["exports"]
         if e["symbol"] == "helper")["examples"] = [
        {"args": [3], "kwargs": {}, "expected": 4}]
    ev = [f for f in dc.contract_check(
        bad_example, inv, task, ws, requirements=reqs)
        if f.get("ok") is False]
    assert any(f["id"] == "contract_example_mismatch" for f in ev)

    dup = ["helper(x) returns x", "helper(x)   returns x"]
    ev = [f for f in dc.contract_check(
        good, dup, task, ws, requirements=reqs)
        if f.get("ok") is False]
    assert any(f["id"] == "invariant_duplicate" for f in ev)


def test_gold_white_contract_check_rejects_incomplete_or_mismatched_pairs(tmp_path):
    ws, task = _workspace(tmp_path)
    reqs = _requirements()
    good = _contract()
    inv = _invariants()
    assert dc.contract_check(good, inv, task, ws, requirements=reqs)
    # contract_check returns design_checks ok when valid.
    assert dc.contract_check(good, inv, task, ws, requirements=reqs,
                             tests=_tests()) == [{"id": "design_checks", "ok": True}]

    def fails(c, i=None, **kw):
        return [f for f in dc.contract_check(
            c, inv if i is None else i, task, ws, requirements=reqs, **kw)
            if f.get("ok") is False]

    assert any(f["id"] == "contract_schema"
               for f in fails({}, inv))
    bad = json.loads(json.dumps(good))
    del bad["exports"][0]["signature"]
    assert any(f["id"] == "contract_signature" and f["item"] == "helper"
               for f in fails(bad))

    bad = json.loads(json.dumps(good))
    bad["exports"][0]["parameters"] = {"x": ""}
    assert any(f["id"] == "contract_params" and "empty purpose" in f["evidence"]
               for f in fails(bad))

    bad = json.loads(json.dumps(good))
    bad["exports"][0]["parameters"] = {"other": "wrong"}
    ev = fails(bad)
    assert any(f["id"] == "contract_params" and "has no purpose" in f["evidence"]
               for f in ev)
    assert any(f["id"] == "contract_params" and "unknown parameter" in f["evidence"]
               for f in ev)

    bad = json.loads(json.dumps(good))
    bad["exports"][0]["defaults"] = {"x": 1}
    assert any(f["id"] == "contract_signature"
               for f in fails(bad))

    assert any(f["id"] == "invariant_contract_refs"
               for f in fails(good, ["existing tests keep passing"]))
    assert any(f["id"] == "invariant_contract_unknown"
               for f in fails(good, ["missing_api() returns 1"]))
    assert any(f["id"] == "contract_test_target" and f["item"] == "B1"
               for f in fails(good, inv, tests=[
                   {"id": "W1", "kind": "white", "requirement": "R1",
                    "target": "whack26.pkg.mod:helper", "oracle": "contract",
                    "assertion": "x", "covers": []},
                   {"id": "B1", "kind": "black", "requirement": "R2",
                    "target": "whack26.pkg.mod:Missing", "oracle": "relation",
                    "assertion": "x", "covers": []}]))

    bad = json.loads(json.dumps(good))
    bad["exports"][0]["raises"] = ["NoSuchError: when"]
    assert any(f["id"] == "contract_raises" for f in fails(bad))

    bad = json.loads(json.dumps(good))
    bad["testability"] = []
    assert any(f["id"] == "contract_testability" for f in fails(bad))

    bad = json.loads(json.dumps(good))
    bad["exports"][0]["behavior"] = ["uses https://example.invalid and time.sleep(1)"]
    assert any(f["id"] == "contract_testability"
               for f in fails(bad))

    bad = json.loads(json.dumps(good))
    bad["exports"].append({
        "module": "whack26.pkg.mod", "symbol": "MAX_RETRIES",
        "kind": "constant", "behavior": ["max retries"], "contract_refs": ["R1"]})
    assert any(f["id"] == "contract_behavior" and "explicit value" in f["evidence"]
               for f in fails(bad))

    bad = json.loads(json.dumps(good))
    bad["exports"].append({
        "module": "whack26.pkg.mod", "symbol": "unused",
        "kind": "function", "signature": "unused()", "parameters": {},
        "returns": "None", "raises": [], "behavior": ["unused helper"],
        "contract_refs": ["R1"], "testability": "pure"})
    assert any(f["id"] == "contract_unused_api" for f in fails(bad))

    bad = json.loads(json.dumps(good))
    bad["exports"][1]["contract_refs"] = []
    assert any(f["id"] == "contract_requirements"
               and f["item"] == "Box" for f in fails(bad))

    bad = json.loads(json.dumps(good))
    bad["exports"][1]["contract_refs"] = ["R1"]
    fails_req = fails(bad)
    assert any(f["id"] == "contract_requirements"
               and f["item"] == "R2" for f in fails_req)

    # An invariant that is not exercised by any designed test fails closed.
    only_w1 = [_tests()[0]]
    ev = [f for f in fails(good, inv, tests=only_w1)
          if f["id"] == "invariant_tested"]
    assert ev and ev[0]["item"] == "I2"
    # Duplicate export, invalid kind/symbol, unknown module, protocol and
    # exception completeness checks.
    bad = json.loads(json.dumps(good))
    bad["exports"].append(json.loads(json.dumps(good["exports"][0])))
    assert any(f["id"] == "contract_symbol" and "duplicate" in f["evidence"]
               for f in fails(bad))
    bad = json.loads(json.dumps(good))
    bad["exports"][0]["kind"] = "mystery"
    assert any(f["id"] == "contract_schema" and "kind" in f["evidence"]
               for f in fails(bad))
    bad = json.loads(json.dumps(good))
    bad["exports"][0]["symbol"] = "bad symbol"
    assert any(f["id"] == "contract_symbol" for f in fails(bad))
    bad = json.loads(json.dumps(good))
    bad["exports"][0]["module"] = "otherpkg.mod"
    assert any(f["id"] == "contract_module" and "not in whack26" in f["evidence"]
               for f in fails(bad))
    bad = json.loads(json.dumps(good))
    bad["exports"][0]["module"] = "whack26.pkg.missing"
    assert any(f["id"] == "contract_module" and "does not exist" in f["evidence"]
               for f in fails(bad))
    bad = json.loads(json.dumps(good))
    bad["exports"][0]["raises"] = None
    assert any(f["id"] == "contract_raises" for f in fails(bad))
    bad = json.loads(json.dumps(good))
    bad["exports"].append({
        "module": "whack26.pkg.mod", "symbol": "BadError",
        "kind": "exception", "behavior": [], "when": "",
        "contract_refs": ["R1"], "testability": "pure"})
    ev = fails(bad)
    assert any(f["id"] == "contract_behavior" and f["item"] == "BadError"
               for f in ev)
    bad = json.loads(json.dumps(good))
    bad["exports"].append({
        "module": "whack26.pkg.mod", "symbol": "client",
        "kind": "protocol", "behavior": ["protocol behavior"],
        "contract_refs": ["R1"], "testability": "fake"})
    assert any(f["id"] == "contract_signature" and f["item"] == "client"
               for f in fails(bad))
    # Invariant dict form with explicit contract_refs is accepted.
    inv_dict = [{"id": "I1", "statement": "helper preserves its argument",
                 "contract_refs": ["helper"], "oracle": "contract"},
                {"id": "I2", "statement": "Box exposes run returning one",
                 "contract_refs": ["Box"], "oracle": "relation"}]
    assert dc.contract_check(good, inv_dict, task, ws,
                             requirements=reqs, tests=_tests()) == [
        {"id": "design_checks", "ok": True}]


def test_gold_white_design_check_enforces_contract_pair(tmp_path):
    ws, task = _workspace(tmp_path)
    doc = _design_doc()
    assert design.design_check(doc, task, ws) == [
        {"id": "design_checks", "ok": True}]
    bad = json.loads(json.dumps(doc))
    bad["api_contract"]["exports"][0]["parameters"].pop("x")
    fails = _fails(bad, task, ws)
    assert any(f["id"] == "contract_params" for f in fails)
    bad = json.loads(json.dumps(doc))
    bad["api_contract"] = {}
    assert any(f["id"] == "contract_schema" for f in _fails(bad, task, ws))
    bad = json.loads(json.dumps(doc))
    bad["invariants"] = ["helper(x) returns x", "UnknownApi returns 1"]
    assert any(f["id"] == "invariant_contract_unknown"
               for f in _fails(bad, task, ws))


def test_gold_white_standard_answers_lookup_round_trip(tmp_path):
    ws, task = _workspace(tmp_path, task_dir=tmp_path / "task")
    (tmp_path / "task").mkdir()
    clar = [{"id": "Q1", "question": "Which default should apply?",
             "answer": "300"},
            {"id": "Q2", "question": "Which source name?",
             "answer": "arxiv"}]
    written = dc.persist_standard_answers(
        ws=ws, clarifications=clar, task=task,
        task_dir=tmp_path / "task", out_path=tmp_path / "out.json")
    assert len(written) >= 3
    for p in (tmp_path / "task" / "answers.json",
              ws / "tests" / "answers.json",
              tmp_path / "out.answers.json"):
        assert p.is_file(), p
        payload = json.loads(p.read_text(encoding="utf-8"))
        assert payload["schema"] == dc.STANDARD_ANSWERS_SCHEMA
        assert payload["lookup"]["Which default should apply?"] == "300"
        assert payload["by_id"]["Q2"] == "arxiv"
        assert len(payload["clarifications"]) == 2
    loaded = design.load_clarifications(ws / "tests" / "answers.json")
    assert loaded == clar
    merged = dc.load_standard_answers(ws=ws, task=task,
                                      task_dir=tmp_path / "task")
    assert merged == clar
    # Merge updates an existing question and does not duplicate it.
    dc.persist_standard_answers(ws=ws, task=task,
                               task_dir=tmp_path / "task",
                               clarifications=[
                                   {"id": "Q9",
                                    "question": "which default should apply?",
                                    "answer": "600"}])
    merged2 = dc.load_standard_answers(ws=ws, task=task,
                                       task_dir=tmp_path / "task")
    byq = {c["question"].lower().rstrip("?"): c["answer"]
           for c in merged2}
    assert byq["which default should apply"] == "600"
    assert len(merged2) == 2
    # Lookup-only mapping shapes are accepted by load_clarifications.
    lookup = tmp_path / "lookup.json"
    lookup.write_text(json.dumps({"lookup": {"Which source name?": "zenodo"}}),
                      encoding="utf-8")
    assert design.load_clarifications(lookup) == [
        {"id": "Q1", "question": "Which source name?", "answer": "zenodo"}]
    by_id = tmp_path / "by_id.json"
    by_id.write_text(json.dumps({"by_id": {"Q1": "yes"},
                                 "by_question": {"Should Q1 happen?": "yes"}}),
                     encoding="utf-8")
    parsed = design.load_clarifications(by_id)
    assert parsed and parsed[0]["question"] == "Should Q1 happen?"
    assert parsed[0]["answer"] == "yes"


def test_gold_white_gap_questions_are_structured_and_filter_answered(tmp_path):
    fails = [
        {"id": "contract_signature", "item": "helper",
         "ok": False, "evidence": "callable export needs a signature"},
        {"id": "contract_params", "item": "helper",
         "ok": False, "evidence": "parameter 'x' has an empty purpose"},
        {"id": "requirements_tested", "item": "R1",
         "ok": False, "evidence": "not a contract gap"},
        {"id": "contract_signature", "item": "helper",
         "ok": False, "evidence": "callable export needs a signature"},
    ]
    qs = dc.questions_from_failures(fails)
    assert [q["id"] for q in qs] == ["Q1", "Q2"]
    assert all(q["text"].startswith("What should the API contract specify")
               for q in qs)
    spec = "helper(x) returns x unchanged.\nBox exposes run returning 1."
    kept, dropped = design.filter_questions(
        qs, spec, "", [{"id": "Q9", "question": qs[0]["text"],
                        "answer": "helper(x)"}])
    assert [q["item"] for q in kept] == ["helper"]
    assert any(d["reason"] == "already answered" for d in dropped)


def test_gold_white_design_efficacy_extracts_contract_and_recovery_metrics(tmp_path):
    result = {
        "ok": True, "outcome": "success_unverified",
        "two_agent": {
            "protocol": "design",
            "design": {
                "status": "satisfied", "rounds": 3,
                "design": {
                    "requirements": _requirements(),
                    "api_contract": _contract(),
                    "invariants": _invariants(),
                    "tests": _tests(),
                    "phases": _phases(),
                },
                "stages": {
                    "contract": {"ok": True, "repair_rounds": 1},
                    "contract_repair_calls": [{"attempt": 0}],
                },
                "clarifications": [{"id": "Q1", "question": "Q?",
                                    "answer": "A"}],
                "clarification_rounds": [{"questions": [], "answers": []}],
            },
        },
    }
    p = tmp_path / "live_design.json"
    p.write_text(json.dumps(result), encoding="utf-8")
    s = de.summarise(p)["design"]
    assert s["contract_exports"] == 2
    assert s["contract_invariants"] == 2
    assert s["invariants_with_contract_refs"] == 2
    assert s["test_targets_in_contract"] == 2
    assert s["test_targets_total"] == 2
    assert s["contract_stage_ok"] is True
    assert s["contract_repair_rounds"] == 1
    assert s["contract_repair_calls"] == 1
    assert s["needs_contract_spec"] is False
    assert s["clarification_rounds"] == 1
    result["two_agent"]["design"]["status"] = "needs_contract_spec"
    result["two_agent"]["design"]["contract_gaps"] = [{"id": "contract_params"}]
    p.write_text(json.dumps(result), encoding="utf-8")
    s2 = de.summarise(p)["design"]
    assert s2["needs_contract_spec"] is True
    assert s2["contract_gaps"] == 1


# ===========================================================================
# GOLD BLACK-BOX: public planning-agent and task-runner flow
# ===========================================================================

def _fake_chat(records: list, *, contract_reply=None, contract_fn=None,
               emit_question: bool = False):
    contract_reply = contract_reply or _contract()
    state = {"contract": 0, "d2": 0, "d3": 0, "open_fake": emit_question}

    def chat(messages, n):
        system = messages[0]["content"]
        user = messages[1]["content"]
        records.append((system, user))
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": _requirements()}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            state["contract"] += 1
            if contract_fn is not None:
                return contract_fn(messages, n, state)
            if state["open_fake"] and "RESOLVED CLARIFICATIONS" not in user:
                contract = json.loads(json.dumps(contract_reply))
                contract["open_questions"] = [{
                    "item": "helper",
                    "text": "Which exact default helper behavior should apply?",
                    "why": "the spec leaves an ambiguity",
                    "options": ["default-a", "default-b"],
                    "default": "default-a"}]
                return {"content": json.dumps({
                    "api_contract": contract,
                    "invariants": _invariants()}), "timings": {}}
            return {"content": json.dumps({"api_contract": contract_reply,
                                            "invariants": _invariants()}),
                    "timings": {}}
        if "white-box and black-box" in system:
            state["d2"] += 1
            return {"content": json.dumps({"tests": _tests()}), "timings": {}}
        if "planning the phases" in system:
            state["d3"] += 1
            return {"content": json.dumps({"phases": _phases(),
                                            "invariants": _invariants()}),
                    "timings": {}}
        if "reviewing a design" in system:
            return {"content": json.dumps(
                {"verdict": "aligned", "issues": [], "questions": []}),
                "timings": {}}
        if "repairing a design" in system:
            return {"content": json.dumps({"invariants": _invariants()}),
                    "timings": {}}
        return {"content": "{}", "timings": {}}

    return chat, state


def test_gold_black_full_design_stage_co_designs_contract_and_invariants(
        tmp_path, monkeypatch):
    for k in ("HARNESS_EVENTS_PATH", "HARNESS_QUESTIONS_PATH",
              "HARNESS_ALIGN_WAIT_FILE", "HARNESS_ALIGN_WAIT_SEC"):
        monkeypatch.delenv(k, raising=False)
    import events
    ws, task = _workspace(tmp_path, task_dir=tmp_path / "task")
    (tmp_path / "task").mkdir()
    ep, qp = tmp_path / "events.jsonl", tmp_path / "questions.json"
    events.configure(ep, qp)
    try:
        records: list = []
        chat, state = _fake_chat(records)
        res = design.run_design_stage(ws, task, chat)
        assert res["status"] == "satisfied", res
        assert state == {"contract": 1, "d2": 1, "d3": 1, "open_fake": False}
        assert res["design"]["api_contract"]["exports"][0]["signature"] == "helper(x)"
        assert res["design"]["invariants"] == _invariants()
        assert res["stages"]["contract"]["ok"] is True
        d1_prompts = [u for s, u in records if "Extract the requirements" in s]
        c_prompts = [u for s, u in records
                     if "co-designing the PUBLIC API CONTRACT" in s]
        d2_prompts = [u for s, u in records if "white-box and black-box" in s]
        d3_prompts = [u for s, u in records if "planning the phases" in s]
        assert d1_prompts and c_prompts and d2_prompts and d3_prompts
        assert "REQUIREMENTS:" in c_prompts[0]
        for prompt in d2_prompts + d3_prompts:
            assert "API CONTRACT (binding)" in prompt
            assert "INVARIANTS (binding)" in prompt
            assert '"signature":"helper(x)"' in prompt
            assert "helper(x) returns x" in prompt
        evs = [json.loads(line) for line in ep.read_text(encoding="utf-8").splitlines()
               if line.strip()]
        assert any(e.get("event") == "design_stage" and e.get("stage") == "contract"
                   for e in evs)
        # The design pair is directly compatible with the invariant pipeline.
        norm = it.normalize_invariants(res["design"]["invariants"])
        assert [x["statement"] for x in norm] == _invariants()
        # Complete design has no pending questions sidecar written.
        assert not qp.exists() or json.loads(qp.read_text(encoding="utf-8")).get(
            "questions") == []
    finally:
        events.configure(None, None)


def test_gold_black_contract_question_round_trip_and_standard_answers_file(
        tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    ws, task = _workspace(tmp_path, task_dir=task_dir)
    records: list = []
    chat, state = _fake_chat(records, emit_question=True)
    asked: list[dict] = []

    def ask_fn(questions):
        asked.extend(questions)
        return [{"id": q["id"], "answer": "default-b"} for q in questions]

    res = design.run_design_stage(ws, task, chat, ask_fn=ask_fn)
    assert res["status"] == "satisfied", res
    assert len(asked) == 1
    assert "exact default helper" in asked[0]["text"]
    assert state["contract"] == 2
    # D1C question stopped before tests/code on the first pass; the resumed
    # pass injected RESOLVED CLARIFICATIONS into every stage.
    assert any("RESOLVED CLARIFICATIONS" in u and "default-b" in u
               for s, u in records if "Extract the requirements" in s)
    assert any("RESOLVED CLARIFICATIONS" in u and "default-b" in u
               for s, u in records
               if "co-designing the PUBLIC API CONTRACT" in s)
    assert any("RESOLVED CLARIFICATIONS" in u and "default-b" in u
               for s, u in records if "white-box and black-box" in s)
    assert any("RESOLVED CLARIFICATIONS" in u and "default-b" in u
               for s, u in records if "planning the phases" in s)
    # Standard test-environment files were populated with lookup mappings.
    for p in (task_dir / "answers.json", ws / "tests" / "answers.json"):
        assert p.is_file(), p
        payload = json.loads(p.read_text(encoding="utf-8"))
        assert payload["lookup"]["Which exact default helper behavior should apply?"] == "default-b"
        assert payload["by_id"]
    assert res["clarification_rounds"]
    assert any(c["answer"] == "default-b" for c in res["clarifications"])

    # A later run against the same test environment loads the standard file
    # automatically and does not re-ask the answered question.
    records2: list = []
    chat2, state2 = _fake_chat(records2, emit_question=True)
    res2 = design.run_design_stage(ws, task, chat2)
    assert res2["status"] == "satisfied", res2
    assert state2["contract"] == 1  # open question was not re-asked
    assert any("RESOLVED CLARIFICATIONS" in u and "default-b" in u
               for s, u in records2
               if "co-designing the PUBLIC API CONTRACT" in s)
    assert any("default-b" in u for s, u in records2
               if "Extract the requirements" in s)


def test_gold_black_contract_gap_repair_and_fail_closed(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    ws, task = _workspace(tmp_path, task_dir=task_dir)
    bad_contract = _contract()
    del bad_contract["exports"][0]["signature"]

    # One bounded contract repair round fixes the pair before tests run.
    records: list = []
    state = {"repair": 0}

    def contract_fn(messages, n, st):
        return {"content": json.dumps({
            "api_contract": json.loads(json.dumps(bad_contract)),
            "invariants": _invariants()}), "timings": {}}

    def chat_repair_ok(messages, n):
        system = messages[0]["content"]
        user = messages[1]["content"]
        records.append((system, user))
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": _requirements()}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            return contract_fn(messages, n, state)
        if "repairing a design" in system:
            state["repair"] += 1
            return {"content": json.dumps({
                "api_contract": _contract(), "invariants": _invariants()}),
                "timings": {}}
        if "white-box and black-box" in system:
            return {"content": json.dumps({"tests": _tests()}), "timings": {}}
        if "planning the phases" in system:
            return {"content": json.dumps({"phases": _phases(),
                                            "invariants": _invariants()}),
                    "timings": {}}
        return {"content": json.dumps(
            {"verdict": "aligned", "issues": [], "questions": []}), "timings": {}}

    res = design.run_design_stage(ws, task, chat_repair_ok, max_rounds=1)
    assert res["status"] == "satisfied", res
    assert state["repair"] >= 1
    assert res["design"]["api_contract"]["exports"][0]["signature"] == "helper(x)"

    # Unrepairable gap stops with needs_contract_spec before tests/code.
    records2: list = []

    def chat_repair_fail(messages, n):
        system = messages[0]["content"]
        records2.append((system, messages[1]["content"]))
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": _requirements()}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            return {"content": json.dumps({
                "api_contract": json.loads(json.dumps(bad_contract)),
                "invariants": _invariants()}), "timings": {}}
        if "repairing a design" in system:
            return {"content": "not json", "timings": {}}
        if "white-box and black-box" in system or "planning the phases" in system:
            return {"content": json.dumps({"tests": _tests()}), "timings": {}}
        return {"content": "{}", "timings": {}}

    res2 = design.run_design_stage(ws, task, chat_repair_fail, max_rounds=1)
    assert res2["status"] == "needs_contract_spec", res2
    assert res2["contract_gaps"]
    assert any(f["id"] == "contract_signature" for f in res2["contract_gaps"])
    assert res2["questions"]
    assert not any("white-box and black-box" in s for s, _ in records2)
    assert not any("planning the phases" in s for s, _ in records2)
    assert res2["design"]["api_contract"]["exports"]


def test_gold_black_longscope_task_stops_on_contract_spec_and_uses_answers(
        tmp_path, monkeypatch):
    # Build the same minimal attempt fixture longscope_task tests use.
    repo = tmp_path / "repo"
    (repo / "whack26" / "research").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "whack26" / "research" / "x.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "tests" / "test_x.py").write_text(
        "from whack26.research.x import X\n\ndef test_x():\n    assert X == 1\n",
        encoding="utf-8")
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    (task_dir / "visible" / "test_v.py").write_text(
        "def test_v():\n    assert True\n", encoding="utf-8")
    ref = task_dir / "reference" / "whack26" / "research"
    ref.mkdir(parents=True)
    (ref / "x.py").write_text("X = 2\n", encoding="utf-8")
    monkeypatch.setattr(lt, "REPO", repo)
    monkeypatch.setattr(lt, "RUNS", tmp_path / "runs")
    out = tmp_path / "out.json"
    args = argparse.Namespace(**{
        "mode": "agent", "planner": "model", "protocol": "design",
        "plan_file": None, "max_phases": None, "oracle": False,
        "oracle_strict": False, "out": str(out), "planned_changes": None,
        "answers": None, "extra_context": [],
    })

    task = {
        "id": "t", "title": "t", "spec": ["x"],
        "required_files": ["whack26/research/x.py"],
        "phases": [
            {"id": 1, "goal": "x", "files": ["whack26/research/x.py"]},
            {"id": 2, "goal": "y", "files": ["whack26/research/x.py"],
             "depends_on": [1]},
            {"id": 3, "goal": "z", "files": ["whack26/research/x.py"],
             "depends_on": [2]},
        ],
        "visible": True, "reference": True,
        "_task_dir": str(task_dir),
    }
    questions = [{"id": "Q1", "text": "Which exact default applies?",
                  "why": "contract detail missing", "options": ["a", "b"]}]
    seen_kwargs: dict = {}

    def fake_run(ws, task_arg, log, **kwargs):
        seen_kwargs.update(kwargs)
        return {"protocol": "design", "phases": [], "calls": [],
                "design": {"status": "needs_contract_spec",
                           "contract_gaps": [{"id": "contract_signature",
                                              "item": "helper",
                                              "evidence": "missing signature"}],
                           "questions": questions},
                "timings": {}}

    monkeypatch.setattr(ta, "run", fake_run)
    gate_calls: list = []
    monkeypatch.setattr(lt, "run_gates", lambda *a, **k: (
        gate_calls.append(1) or {}))
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert seen_kwargs.get("protocol") == "design"
    assert res["design_status"] == "needs_contract_spec"
    assert res["needs_contract_spec"] is True
    assert res["needs_clarification"] is False
    assert res["design_failed"] is False
    assert res["contract_gaps"] and res["clarification_questions"] == questions
    assert res["outcome"] == "needs_contract_spec"
    assert res["ok"] is False
    assert gate_calls == []
    qf = Path(res["questions_file"])
    assert qf.exists()
    assert json.loads(qf.read_text(encoding="utf-8"))["clarifications"][0]["id"] == "Q1"

    # Store the answer in the standard task answers lookup file and run again:
    # the task runner loads it automatically and forwards it to the design stage.
    dc.persist_standard_answers(task=dict(task), task_dir=task_dir,
                                clarifications=[{
                                    "id": "Q1",
                                    "question": "Which exact default applies?",
                                    "answer": "b"}])
    sub = tmp_path / "second"
    sub.mkdir()
    out2 = sub / "out2.json"
    args2 = argparse.Namespace(**{**vars(args), "out": str(out2)})
    captured: dict = {}

    def fake_run2(ws, task_arg, log, **kwargs):
        captured.update(kwargs)
        return {"protocol": "design", "calls": [],
                "plan": {"phases": task["phases"], "invariants": []},
                "phases": [],
                "design": {"status": "satisfied", "clarifications": [
                    {"id": "Q1",
                     "question": "Which exact default applies?",
                     "answer": "b"}]},
                "timings": {}}

    monkeypatch.setattr(ta, "run", fake_run2)
    monkeypatch.setattr(lt, "check_plan", lambda *a, **k: [])
    monkeypatch.setattr(lt, "run_gates", lambda ws, task_arg, tag, integrity=None: {
        "visible": {"exit": 0, "tail": []},
        "hidden": {"exit": 0, "tail": []}})
    res2 = lt._run_attempt(args2, task, task_dir, "", None, None, None, 0, 1)
    clar = captured.get("clarifications") or []
    assert any(c["answer"] == "b" and c["question"] ==
               "Which exact default applies?" for c in clar)
    assert res2["outcome"] == "success_unverified", res2
    ws2 = Path(res2["workspace"])
    assert (ws2 / "tests" / "answers.json").is_file()
    payload = json.loads((ws2 / "tests" / "answers.json").read_text(
        encoding="utf-8"))
    assert payload["lookup"]["Which exact default applies?"] == "b"


# ---------------------------------------------------------------------------
# expanded failure-mode / parity coverage (malformed stage matrix, repair,
# divergence, parallel fanout, live answers, outcome taxonomy)
# ---------------------------------------------------------------------------

CONTRACT_BAD = [
    ("empty_content", ""),
    ("content_none", {"content": None, "timings": {}}),
    ("reply_none", None),
    ("non_json_prose", "I designed the contract in prose."),
    ("truncated_json", '{"api_contract":{"exports":['),
    ("missing_api_contract", json.dumps({"invariants": _invariants()})),
    ("api_contract_wrong_type", json.dumps({
        "api_contract": "not-an-object", "invariants": _invariants()})),
    ("empty_exports", json.dumps({
        "api_contract": {"exports": [], "testability": ["pure"]},
        "invariants": _invariants()})),
    ("missing_invariants", json.dumps({"api_contract": _contract()})),
    ("wrong_invariants_type", json.dumps({
        "api_contract": _contract(), "invariants": "not-a-list"})),
    ("top_level_array", json.dumps(_requirements())),
]


@pytest.mark.parametrize("label,value", CONTRACT_BAD,
                         ids=[x[0] for x in CONTRACT_BAD])
def test_gold_black_contract_stage_malformed_reply_fails_closed(
        tmp_path, label, value):
    ws, task = _workspace(tmp_path)
    seen = {"d2": 0, "d3": 0}

    def chat(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": _requirements()}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            if value is None:
                return None
            if isinstance(value, str):
                return {"content": value, "timings": {}}
            return value
        if "white-box and black-box" in system:
            seen["d2"] += 1
            return {"content": json.dumps({"tests": _tests()}), "timings": {}}
        if "planning the phases" in system:
            seen["d3"] += 1
            return {"content": json.dumps({"phases": _phases(),
                                            "invariants": _invariants()}),
                    "timings": {}}
        return {"content": "{}", "timings": {}}

    res = design.run_design_stage(ws, task, chat, max_rounds=1)
    assert res["status"] == "failed", (label, res)
    assert "D1C" in res["reason"]
    assert res["stages"]["contract"]["ok"] is False
    assert len(res["stages"]["contract"]["calls"]) >= 2
    assert seen == {"d2": 0, "d3": 0}


def test_gold_black_contract_stage_exception_and_top_level_shape(tmp_path):
    ws, task = _workspace(tmp_path)

    def boom(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": _requirements()}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            raise RuntimeError("contract server down")
        return {"content": "{}", "timings": {}}

    res = design.run_design_stage(ws, task, boom)
    assert res["status"] == "failed" and "D1C" in res["reason"]
    assert any("RuntimeError" in c.get("error", "")
               for c in res["stages"]["contract"]["calls"])

    # Lenient top-level exports shape is accepted when exports are present.
    records: list = []

    def top_level(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": _requirements()}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            contract = _contract()
            return {"content": json.dumps({
                "exports": contract["exports"],
                "testability": contract["testability"],
                "invariants": _invariants()}), "timings": {}}
        if "white-box and black-box" in system:
            return {"content": json.dumps({"tests": _tests()}), "timings": {}}
        if "planning the phases" in system:
            return {"content": json.dumps({"phases": _phases(),
                                            "invariants": _invariants()}),
                    "timings": {}}
        return {"content": json.dumps(
            {"verdict": "aligned", "issues": [], "questions": []}),
            "timings": {}}

    res2 = design.run_design_stage(ws, task, top_level)
    assert res2["status"] == "satisfied", res2
    assert res2["design"]["api_contract"]["exports"]


REPAIR_CONTRACT_BAD = [
    ("empty_content", ""),
    ("content_none", {"content": None, "timings": {}}),
    ("reply_none", None),
    ("non_json_prose", "I fixed it in prose."),
    ("truncated_json", '{"api_contract":{"exports":['),
    ("empty_contract", json.dumps({"api_contract": {}, "invariants": []})),
    ("wrong_sections", json.dumps({"requirements": _requirements()})),
    ("no_change", "NO_CHANGE"),
    ("exception", RuntimeError("repair server down")),
]


@pytest.mark.parametrize("label,value", REPAIR_CONTRACT_BAD,
                         ids=[x[0] for x in REPAIR_CONTRACT_BAD])
def test_gold_black_contract_repair_failure_modes_fail_closed(
        tmp_path, label, value):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    ws, task = _workspace(tmp_path, task_dir=task_dir)
    bad = json.loads(json.dumps(_contract()))
    del bad["exports"][0]["signature"]
    seen = {"d2": 0}

    def chat(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": _requirements()}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            return {"content": json.dumps({"api_contract": bad,
                                            "invariants": _invariants()}),
                    "timings": {}}
        if "repairing a design" in system:
            if isinstance(value, BaseException):
                raise value
            if value == "NO_CHANGE":
                return {"content": json.dumps({"api_contract": bad,
                                                "invariants": _invariants()}),
                        "timings": {}}
            if value is None:
                return None
            if isinstance(value, str):
                return {"content": value, "timings": {}}
            return value
        if "white-box and black-box" in system:
            seen["d2"] += 1
            return {"content": json.dumps({"tests": _tests()}), "timings": {}}
        return {"content": "{}", "timings": {}}

    res = design.run_design_stage(ws, task, chat, max_rounds=1)
    assert res["status"] == "needs_contract_spec", (label, res)
    assert seen["d2"] == 0
    assert res["contract_gaps"]
    assert any(str(f["id"]).startswith("contract_")
               for f in res["contract_gaps"])
    assert res["questions"]
    assert res["stages"]["contract"]["ok"] is False


@pytest.mark.parametrize("repair_ok", [True, False],
                         ids=["repaired", "fail_closed"])
def test_gold_black_d3_invariant_divergence_checks_contract(
        tmp_path, repair_ok):
    ws, task = _workspace(tmp_path)
    counts = {"d2": 0, "d3": 0, "repair": 0}

    def chat(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": _requirements()}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            return {"content": json.dumps({"api_contract": _contract(),
                                            "invariants": _invariants()}),
                    "timings": {}}
        if "white-box and black-box" in system:
            counts["d2"] += 1
            return {"content": json.dumps({"tests": _tests()}), "timings": {}}
        if "planning the phases" in system:
            counts["d3"] += 1
            return {"content": json.dumps({
                "phases": _phases(),
                "invariants": ["helper(x) returns x", "GhostApi returns 1"]}),
                "timings": {}}
        if "repairing a design" in system:
            counts["repair"] += 1
            if repair_ok:
                return {"content": json.dumps({"invariants": _invariants()}),
                        "timings": {}}
            return {"content": "not json", "timings": {}}
        return {"content": "{}", "timings": {}}

    res = design.run_design_stage(ws, task, chat, supervisor=False,
                                  max_rounds=2)
    if repair_ok:
        assert res["status"] == "satisfied", res
        assert counts["repair"] >= 1
        assert res["design"]["invariants"] == _invariants()
    else:
        assert res["status"] == "needs_contract_spec", res
        assert counts["d2"] == 1 and counts["d3"] == 1
        assert counts["repair"] >= 2
        assert any(f["id"].startswith("invariant_contract")
                   for f in res["contract_gaps"])
        assert res["questions"]


def test_gold_black_parallel_design_with_contract_co_design(tmp_path):
    ws, task = _workspace(tmp_path)
    records: list = []

    def chat(messages, n):
        system = messages[0]["content"]
        user = messages[1]["content"]
        records.append((system, user))
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": _requirements()}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            return {"content": json.dumps({"api_contract": _contract(),
                                            "invariants": _invariants()}),
                    "timings": {}}
        if "white-box and black-box" in system:
            m = re.search(r"REQUIREMENTS ASSIGNED TO THIS SUBAGENT \(([^)]*)\)",
                          user)
            assert m, user[-400:]
            ids = [x.strip() for x in m.group(1).split(",")]
            return {"content": json.dumps({"tests": [
                t for t in _tests() if t["requirement"] in ids]}),
                "timings": {}}
        if "planning the phases" in system:
            return {"content": json.dumps({"phases": _phases(),
                                            "invariants": _invariants()}),
                    "timings": {}}
        if "reviewing a design" in system:
            return {"content": json.dumps(
                {"verdict": "aligned", "issues": [], "questions": []}),
                "timings": {}}
        return {"content": "{}", "timings": {}}

    res = design.run_design_stage(ws, task, chat, fanout=4,
                                  parallel_ok=lambda: True)
    assert res["status"] == "satisfied", res
    assert res["parallel_fanout"] == 4
    d2_users = [u for s, u in records if "white-box and black-box" in s]
    assert len(d2_users) == 2
    for u in d2_users:
        assert "API CONTRACT (binding)" in u
        assert "INVARIANTS (binding)" in u
    systems = [s for s, _ in records if "reviewing a design" in s]
    assert len(systems) == 4
    assert any("contract+invariant co-design" in s for s in systems)
    assert res["supervisor"]["critic_subagents"] == 4
    assert len(res["stages"]["tests"]["subagents"]) == 2
    assert all(x["ok"] for x in res["stages"]["tests"]["subagents"])


def test_gold_black_contract_question_live_answers_and_timeout(
        tmp_path, monkeypatch):
    for k in ("HARNESS_EVENTS_PATH", "HARNESS_QUESTIONS_PATH",
              "HARNESS_ALIGN_WAIT_FILE", "HARNESS_ALIGN_WAIT_SEC"):
        monkeypatch.delenv(k, raising=False)
    question_text = "Which exact default helper behavior should apply?"
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    ws, task = _workspace(tmp_path, task_dir=task_dir)
    live = tmp_path / "live_answers.json"
    live.write_text(json.dumps({"clarifications": [{
        "id": "Q1", "question": question_text, "answer": "default-b"}]}),
        encoding="utf-8")
    monkeypatch.setenv("HARNESS_ALIGN_WAIT_FILE", str(live))
    monkeypatch.setenv("HARNESS_ALIGN_WAIT_SEC", "5")
    records: list = []
    chat, state = _fake_chat(records, emit_question=True)
    res = design.run_design_stage(ws, task, chat)
    assert res["status"] == "satisfied", res
    assert state["contract"] == 2
    assert any("RESOLVED CLARIFICATIONS" in u and "default-b" in u
               for s, u in records
               if "co-designing the PUBLIC API CONTRACT" in s)
    for p in (task_dir / "answers.json", ws / "tests" / "answers.json"):
        payload = json.loads(p.read_text(encoding="utf-8"))
        assert payload["lookup"][question_text] == "default-b"

    # Unanswered/wrong live file times out and stops for clarification.
    base = tmp_path / "timeout"
    tdir = base / "task"
    tdir.mkdir(parents=True)
    ws2, task2 = _workspace(base, task_dir=tdir)
    empty_live = tmp_path / "empty_live.json"
    empty_live.write_text(json.dumps({"clarifications": [{
        "id": "Q1", "question": "Different question?",
        "answer": "stale"}]}), encoding="utf-8")
    monkeypatch.setenv("HARNESS_ALIGN_WAIT_FILE", str(empty_live))
    monkeypatch.setenv("HARNESS_ALIGN_WAIT_SEC", "0.02")
    records2: list = []
    chat2, state2 = _fake_chat(records2, emit_question=True)
    res2 = design.run_design_stage(ws2, task2, chat2)
    assert res2["status"] == "needs_clarification", res2
    assert state2["contract"] == 1
    assert res2["questions"] and res2["questions"][0]["text"] == question_text
    assert not any("white-box and black-box" in s for s, _ in records2)


def test_gold_white_standard_answers_extra_shapes_and_outcome(tmp_path):
    ws, task = _workspace(tmp_path, task_dir=tmp_path / "task")
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    # Malformed standard file and a QA-style answer_key.json are ignored.
    (task_dir / "answers.json").write_text("{not json", encoding="utf-8")
    (task_dir / "answer_key.json").write_text(json.dumps([
        {"id": "q1", "file": "whack26/pkg/mod.py", "symbol": "helper",
         "value": ""}]), encoding="utf-8")
    assert dc.load_standard_answers(ws=ws, task=task, task_dir=task_dir) == []
    # Explicit answers_file convention works and is loaded.
    custom_task = dict(task, answers_file="custom_answers.json")
    dc.persist_standard_answers(
        task=custom_task, task_dir=task_dir,
        clarifications=[{"id": "Q1", "question": "Custom question?",
                         "answer": "custom"}])
    assert (task_dir / "custom_answers.json").is_file()
    loaded = dc.load_standard_answers(task=custom_task, task_dir=task_dir)
    assert any(c["question"] == "Custom question?" and c["answer"] == "custom"
               for c in loaded)
    out = outcome.compute_outcome({"design_status": "needs_contract_spec"})
    assert out["outcome"] == "needs_contract_spec"
    assert out["levels"]["L2"] is True and out["levels"]["L5"] is True
    assert outcome.outcome_allows_ok("needs_contract_spec") is False


def test_gold_white_clarification_merge_matches_question_text_not_stale_id():
    questions = [
        {"id": "Q1", "text": "Should max_len=0 raise ValueError?"},
        {"id": "Q2", "text": "What should an empty input return?"},
    ]
    answers = [
        {"id": "Q2", "question": "What should an empty input return?",
         "answer": "The empty string."},
        # Stale answer whose id collides with Q1 but asks a different question.
        {"id": "Q1", "question": "Is alphanumeric ASCII-only?",
         "answer": "Unicode-aware."},
    ]
    merged = design.merge_clarifications([], answers, questions)
    assert merged == [{
        "id": "Q2", "question": "What should an empty input return?",
        "answer": "The empty string."}]
    # The question text wins over a reused id; the plotted question keeps Q1.
    merged2 = design.merge_clarifications([], [
        {"id": "Q9", "question": "Should max_len=0 raise ValueError?",
         "answer": "Yes."}], questions)
    assert merged2 == [{
        "id": "Q1", "question": "Should max_len=0 raise ValueError?",
        "answer": "Yes."}]


def test_gold_white_normalize_contract_set_like_constant_values():
    raw = {"exports": [
        {"module": "netpkg.client", "symbol": "RETRYABLE",
         "kind": "constant", "value": {"429": None, "500": None,
                                       "502": None, "503": None, "504": None},
         "behavior": ["exact status set"], "contract_refs": ["R1"]},
        {"module": "netpkg.client", "symbol": "BACKOFF",
         "kind": "constant", "value": [0.1, 0.2],
         "behavior": ["delay tuple"], "contract_refs": ["R1"]},
    ], "testability": ["no I/O"]}
    norm = dc.normalize_contract(raw)
    vals = {e["symbol"]: e.get("value") for e in norm["exports"]}
    assert vals["RETRYABLE"] == [429, 500, 502, 503, 504]
    assert vals["BACKOFF"] == [0.1, 0.2]
