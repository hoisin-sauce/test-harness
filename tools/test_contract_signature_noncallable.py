"""Regression tests for non-callable contract signature validation."""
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

import design  # noqa: E402
import design_contract as dc  # noqa: E402
import design_heldout_bench as dh  # noqa: E402
from harness.design import contract_eval as ce  # noqa: E402


def _workspace(tmp_path: Path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text(
        "RETRYABLE = {429, 500}\n\n\n"
        "class SourceError(Exception):\n    pass\n\n\n"
        "def helper(x):\n    return x\n",
        encoding="utf-8")
    task = {"spec": ["helper(x) returns x.", "RETRYABLE stores retry statuses.",
                     "SourceError signals failure."],
            "required_files": ["pkg/mod.py"], "visible_test_paths": []}
    return ws, task


def _contract() -> dict:
    return {
        "exports": [
            {"module": "pkg.mod", "symbol": "helper", "kind": "function",
             "signature": "helper(x)", "parameters": {"x": "value"},
             "returns": "x", "raises": [], "behavior": ["returns x"],
             "contract_refs": ["R1"], "testability": "pure in-memory"},
            {"module": "pkg.mod", "symbol": "RETRYABLE", "kind": "constant",
             "signature": "RETRYABLE", "parameters": {},
             "returns": "status set", "raises": [],
             "behavior": ["stores retry statuses"], "contract_refs": ["R2"],
             "testability": "pure constant", "value": [429, 500]},
            {"module": "pkg.mod", "symbol": "SourceError", "kind": "exception",
             "signature": "SourceError", "parameters": {},
             "returns": "exception", "raises": [],
             "behavior": ["raised on failure"], "contract_refs": ["R3"],
             "testability": "plain exception", "bases": ["Exception"],
             "when": "retries exhausted"},
        ],
        "testability": ["pure in-memory; no I/O"],
    }


def _requirements() -> list[dict]:
    return [{"id": "R1", "text": "helper returns x", "source": "spec:0",
             "oracle": "contract"},
            {"id": "R2", "text": "RETRYABLE statuses", "source": "spec:1",
             "oracle": "contract"},
            {"id": "R3", "text": "SourceError failure", "source": "spec:2",
             "oracle": "contract"}]


def _invariants() -> list[dict]:
    return [{
        "id": "I1",
        "statement": "helper returns x; RETRYABLE stores statuses; SourceError is raised on failure",
        "contract_refs": ["helper", "RETRYABLE", "SourceError"],
        "target": "pkg.mod:helper",
        "oracle": "relation",
    }]


def _tests() -> list[dict]:
    return [
        {"id": "W1", "kind": "white", "requirement": "R1",
         "target": "pkg.mod:helper", "oracle": "contract",
         "assertion": "helper returns x", "covers": []},
        {"id": "B1", "kind": "black", "requirement": "R2",
         "target": "pkg.mod:RETRYABLE", "oracle": "relation",
         "assertion": "RETRYABLE contains statuses", "covers": []},
        {"id": "B2", "kind": "black", "requirement": "R3",
         "target": "pkg.mod:SourceError", "oracle": "relation",
         "assertion": "SourceError derives Exception", "covers": []},
    ]


def _phases() -> list[dict]:
    return [
        {"id": 1, "goal": "surface", "files": ["pkg/mod.py"],
         "clauses": ["R1"], "tests": ["W1"], "depends_on": []},
        {"id": 2, "goal": "values", "files": ["pkg/mod.py"],
         "clauses": ["R2", "R3"], "tests": ["B1", "B2"], "depends_on": [1]},
        {"id": 3, "goal": "verify", "files": ["pkg/mod.py"],
         "clauses": ["R1", "R2", "R3"], "tests": ["W1", "B1", "B2"],
         "depends_on": [1, 2]},
    ]


def test_non_callable_signature_predicate_accepts_and_rejects():
    assert ce.non_callable_signature_problem("constant", "RETRYABLE",
                                             "RETRYABLE") == ""
    assert ce.non_callable_signature_problem("constant", "RETRYABLE",
                                             "RETRYABLE: set[int]") == ""
    assert ce.non_callable_signature_problem("constant", "pkg.RETRYABLE",
                                             "RETRYABLE") == ""
    assert ce.non_callable_signature_problem("exception", "SourceError",
                                             "SourceError") == ""
    assert ce.non_callable_signature_problem(
        "exception", "SourceError", "SourceError(*args, **kwargs)") == ""
    assert ce.non_callable_signature_problem(
        "exception", "SourceError", "class SourceError(Exception)") == ""
    assert ce.non_callable_signature_problem("constant", "RETRYABLE", "") == ""
    # Mismatched names and malformed forms stay rejected.
    assert ce.non_callable_signature_problem("constant", "RETRYABLE",
                                             "OTHER")
    assert ce.non_callable_signature_problem("constant", "RETRYABLE",
                                             "RETRYABLE(")
    assert ce.non_callable_signature_problem("constant", "RETRYABLE",
                                             "holds the statuses")
    assert ce.non_callable_signature_problem("constant", "RETRYABLE",
                                             "OTHER: set[int]")
    assert ce.non_callable_signature_problem("exception", "SourceError",
                                             "OtherError(*args)")
    assert ce.non_callable_signature_problem("exception", "SourceError",
                                             "SourceError(")


def test_contract_check_accepts_bare_and_annotated_noncallable_signatures(
        tmp_path):
    ws, task = _workspace(tmp_path)
    fails = [f for f in dc.contract_check(
        _contract(), _invariants(), task, ws, requirements=_requirements(),
        tests=_tests()) if f.get("ok") is False]
    assert not fails, fails
    # Annotation form is also accepted.
    c = _contract()
    c["exports"][1]["signature"] = "RETRYABLE: set[int]"
    fails = [f for f in dc.contract_check(
        c, _invariants(), task, ws, requirements=_requirements(),
        tests=_tests()) if f.get("ok") is False]
    assert not fails, fails


def test_contract_check_still_rejects_malformed_noncallable_signature(
        tmp_path):
    ws, task = _workspace(tmp_path)
    c = _contract()
    c["exports"][1]["signature"] = "RETRYABLE("
    fails = [f for f in dc.contract_check(
        c, _invariants(), task, ws, requirements=_requirements(),
        tests=_tests()) if f.get("ok") is False]
    assert any(f.get("id") == "contract_signature"
               and "non-callable" in f.get("evidence", "") for f in fails)
    c = _contract()
    c["exports"][0]["signature"] = "helper"  # callable kinds stay strict
    fails = [f for f in dc.contract_check(
        c, _invariants(), task, ws, requirements=_requirements(),
        tests=_tests()) if f.get("ok") is False]
    assert any(f.get("id") == "contract_signature"
               and f.get("item") == "helper" for f in fails)


def test_design_stage_accepts_noncallable_signatures_without_repair(
        tmp_path):
    ws, task = _workspace(tmp_path)
    state = {"repair": 0, "d2": 0, "d3": 0}

    def chat(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": _requirements()}),
                    "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            return {"content": json.dumps({
                "api_contract": _contract(),
                "invariants": _invariants()}), "timings": {}}
        if "white-box and black-box" in system:
            state["d2"] += 1
            return {"content": json.dumps({"tests": _tests()}), "timings": {}}
        if "planning the phases" in system:
            state["d3"] += 1
            return {"content": json.dumps({
                "phases": _phases(), "invariants": _invariants()}),
                "timings": {}}
        if "repairing a design" in system or "contract repair" in system:
            state["repair"] += 1
            return {"content": json.dumps({"invariants": _invariants()}),
                    "timings": {}}
        if "reviewing a design" in system:
            return {"content": json.dumps({
                "verdict": "aligned", "issues": [], "questions": []}),
                "timings": {}}
        return {"content": "{}", "timings": {}}

    res = design.run_design_stage(ws, task, chat)
    assert res["status"] == "satisfied", res
    assert state == {"repair": 0, "d2": 1, "d3": 1}
    assert not res.get("repair_calls")
    assert res["stages"]["contract"]["ok"] is True


def test_benchmark_grading_accepts_bare_noncallable_and_rejects_malformed(
        ):
    case = next(c for c in dh.discover_cases()
                if c["id"] == "H4_get_with_retries")
    contract = json.loads(json.dumps(case["gold_contract"]))
    for exp in contract["exports"]:
        if exp.get("symbol") == "RETRYABLE":
            exp["signature"] = "RETRYABLE"
        elif exp.get("symbol") == "SourceError":
            exp["signature"] = "SourceError(*args, **kwargs)"
    res = dh.grade_contract(case, contract)
    assert res["ok"], res
    bad = json.loads(json.dumps(contract))
    for exp in bad["exports"]:
        if exp.get("symbol") == "RETRYABLE":
            exp["signature"] = "RETRYABLE("
    res_bad = dh.grade_contract(case, bad)
    assert not res_bad["ok"], res_bad
