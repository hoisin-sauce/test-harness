"""Regression tests for test-blind held-out evaluation isolation."""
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


def _case(cid: str) -> dict:
    return next(c for c in dh.discover_cases() if c["id"] == cid)


def test_blind_planner_and_invariant_prompts_have_no_test_artifacts(tmp_path):
    case = _case("H2_discount_cents")
    sink: list[str] = []
    base = dh.make_fake_planner(case, sink, include_visible_tests=False)
    captured: dict = {}

    def planner(ws, task, clarifications=None):
        captured["task"] = dict(task)
        captured["files"] = [p.relative_to(ws).as_posix()
                             for p in ws.rglob("*") if p.is_file()]
        return base(ws, task, clarifications)

    out_root = tmp_path / "blind"
    report = dh.run_case(
        case, planner_fn=planner,
        test_chat_fn=dh.gold_test_chat(case, sink),
        evaluation_mode="blind", run_root=out_root, prompt_sink=sink)
    assert report["pass"] is True, report
    assert report["evaluation_mode"] == "blind"
    assert report["planner_workspace_has_tests"] is False
    assert report["generation_feedback_used"] is False
    assert report["salvaged_tests"] == 0
    assert report["leakage"]["ok"] is True
    assert "visible_test_paths" not in captured["task"]
    assert captured["task"].get("test_blind") is True
    assert captured["files"] == []
    assert not any(p.name.startswith("test_")
                   for p in (out_root / "planner_ws").rglob("*.py"))
    prompt_blob = "\n".join(sink)
    for vt in case["visible_tests"]:
        assert vt["code"] not in prompt_blob
    for name in dh._visible_test_names(case):
        assert name not in prompt_blob
    # Visible probes remain evaluation assets: the blind leakage audit fails
    # if they appear in a prompt, while legacy test-aware audit stays intact.
    probe = case["visible_tests"][0]["code"]
    assert dh.audit_leakage(case, [probe], test_blind=True)["ok"] is False
    assert dh.audit_leakage(case, [probe])["ok"] is True


def test_blind_generation_is_one_shot_without_oracle_feedback(tmp_path):
    case = _case("H2_discount_cents")
    bad_payload = json.dumps({"tests": [{
        "name": "test_wrong", "kind": "positive",
        "code": ("from pricetag.pricing import discount_cents\n\n"
                 "def test_wrong():\n"
                 "    assert discount_cents(1000, 25) == 123\n"),
    }], "mutations": []})
    calls: list[str] = []
    prompts: list[str] = []

    def chat(messages, n):
        prompts.append("\n".join(str(m.get("content") or "")
                                for m in messages))
        calls.append(str(messages[-1].get("content") or ""))
        return {"content": bad_payload, "timings": {}}

    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(
            case, include_visible_tests=False),
        test_chat_fn=chat, evaluation_mode="blind",
        run_root=tmp_path / "one_shot")
    assert report["pass"] is False
    assert report["evaluation_mode"] == "blind"
    assert report["generation_feedback_used"] is False
    assert report["salvaged_tests"] == 0
    assert report["generated_tests"]["mode"] == "blind_one_shot"
    # No repair turn / held-out baseline feedback is issued to the model.
    assert len(prompts) == 1
    assert "PYTEST OUTPUT" not in prompts[0]
    assert "failed on the untouched workspace" not in prompts[0]
    assert report["generated_tests"]["per_invariant"][0]["repairs"] == []
    assert report["execution"]["baseline_ok"] is False
    assert report["execution"]["ok"] is False


def test_blind_clarification_stop_skips_downstream_execution(tmp_path):
    case = _case("H2_discount_cents")
    test_calls = {"n": 0}

    def planner(ws, task, clarifications=None):
        return {"status": "needs_clarification",
                "questions": [{"id": "Q1", "text": "A question?"}],
                "design": {}}

    def chat(messages, n):
        test_calls["n"] += 1
        return {"content": "{}", "timings": {}}

    report = dh.run_case(
        case, planner_fn=planner, test_chat_fn=chat,
        evaluation_mode="blind", fail_fast=False, mode="autonomous",
        run_root=tmp_path / "clarification")
    assert report["early_abort"] == "planner_not_satisfied"
    assert report["clarification_downstream_skipped"] is True
    assert test_calls["n"] == 0
    assert report["pass"] is False
    assert report["execution"]["verdict"] == "planner_not_satisfied"


def test_blind_selftest_passes_with_spec_only_reference_design(tmp_path):
    case = _case("H2_discount_cents")
    report = dh.run_selftest(
        [case], run_root=tmp_path / "blind_selftest",
        min_mutation_score=1.0, min_valid_mutants=3,
        evaluation_mode="blind")
    assert report["evaluation_mode"] == "blind"
    assert report["summary"]["cases"] == 1
    assert report["summary"]["passed"] == 1, report
    assert report["summary"]["execution_strict"] == 1
    assert report["summary"]["blind_cases"] == 1
    result = report["cases"][0]
    assert result["evaluation_mode"] == "blind"
    assert result["planner_workspace_has_tests"] is False
    assert result["generation_feedback_used"] is False
    assert result["salvaged_tests"] == 0
    assert result["leakage"]["ok"] is True


def test_requested_eligible_requirement_ids_get_targeted_validator_hint(
        tmp_path):
    # Generic regression for H15-style invariant contract_refs using R ids.
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "mod.py").write_text("def fn(x):\n    return x\n",
                                       encoding="utf-8")
    task = {"spec": ["fn(x) returns x"], "required_files": ["pkg/mod.py"],
            "visible_test_paths": []}
    contract = {
        "exports": [{
            "module": "pkg.mod", "symbol": "fn", "kind": "function",
            "signature": "fn(x)", "parameters": {"x": "value"},
            "returns": "x", "raises": [], "behavior": ["returns x"],
            "contract_refs": ["R1"], "testability": "pure in-memory",
        }],
        "testability": ["pure in-memory; no I/O"],
    }
    invariants = [{"id": "I1", "statement": "fn returns x",
                   "contract_refs": ["R1"], "target": "pkg.mod:fn"}]
    import design_contract as dc
    fails = [f for f in dc.contract_check(
        contract, invariants, task, ws, requirements=[{
            "id": "R1", "text": "fn returns x", "source": "spec:0",
            "oracle": "contract"}]) if f.get("ok") is False]
    assert any(f["id"] == "invariant_contract_unknown"
               and "requirement id" in f["evidence"] for f in fails), fails
