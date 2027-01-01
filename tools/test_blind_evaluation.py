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
from harness.invariant.support import invariant_contract as ic  # noqa: E402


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


def test_leakage_name_matching_requires_identifier_boundaries():
    case = _case("H4_get_with_retries")
    gold_name = ""
    import re
    for t in case.get("gold_tests") or []:
        found = re.findall(r"def\s+(test_[A-Za-z0-9_]+)",
                           str(t.get("code") or ""))
        if found:
            gold_name = found[0]
            break
    assert gold_name
    padded = f"{gold_name}_generated_suffix"
    # A generated test whose name merely contains a gold name as a prefix is
    # not a leak.
    assert dh.audit_leakage(
        case, [f"def {padded}():\n    pass\n"], test_blind=True)["ok"] is True
    # The exact gold identifier still triggers the detector (positive control).
    leak = dh.audit_leakage(
        case, [f"def {gold_name}():\n    pass\n"], test_blind=True)
    assert leak["ok"] is False
    assert any(gold_name in hit for hit in leak["hits"])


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
    assert result["invariant_features"] == {
        name: True for name in dh.INVARIANT_FEATURE_NAMES}
    assert result["execution"]["mutation_score_basis"] == \
        "baseline_passing_tests_only"
    assert result["execution"]["suite_baseline_pass"] is True
    assert result["execution"]["baseline_tests"]["failed"] == 0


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


def test_blind_conformance_rejects_contract_violating_test_before_freeze(tmp_path):
    case = _case("H2_discount_cents")
    invs = dh.it.normalize_invariants(dh.reference_invariants(case))
    clauses = [o["id"] for i in invs
               for o in ic.statement_obligations(i)
               if o.get("kind") == "clause" and o.get("id")]
    payload = json.dumps({"tests": [{
        "name": "test_bad", "kind": "positive",
        "intent": "I1:clause:1", "covers": clauses,
        "group": "conformance-negative",
        "code": ("from pricetag.pricing import missing_symbol\n\n"
                 "def test_bad():\n"
                 "    assert missing_symbol(1) == 0\n"),
    }], "mutations": []})
    calls: list[str] = []

    def chat(messages, n):
        calls.append(str(messages[-1].get("content") or ""))
        return {"content": payload, "timings": {}}

    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(
            case, include_visible_tests=False),
        test_chat_fn=chat, evaluation_mode="blind",
        run_root=tmp_path / "conformance_reject",
        fail_fast=False)
    assert report["pass"] is False
    assert report["early_abort"] == "invariant_conformance_failed"
    assert report["execution"]["verdict"] == "invariant_conformance_failed"
    assert report["execution"]["baseline_ok"] is False
    assert report["execution"]["conformance_ok"] is None or \
        report["execution"]["conformance_ok"] is False
    assert report["generation_feedback_used"] is False
    assert report["salvaged_tests"] == 0
    assert len(calls) == 1
    assert "PYTEST OUTPUT" not in calls[0]
    entry = report["generated_tests"]["per_invariant"][0]
    assert entry["conformance_ok"] is False
    assert entry["conformance_blocking_count"] >= 1
    assert entry["rejected_tests"] == ["test_bad"]
    assert any(item["rule"] == "undeclared_import_symbol"
               for item in entry["conformance"]["blocking"])


def test_blind_conformance_feature_toggle_controls_gate(tmp_path, monkeypatch):
    case = _case("H2_discount_cents")
    invs = dh.it.normalize_invariants(dh.reference_invariants(case))
    clauses = [o["id"] for i in invs
               for o in ic.statement_obligations(i)
               if o.get("kind") == "clause" and o.get("id")]
    payload = json.dumps({"tests": [{
        "name": "test_bad", "kind": "positive",
        "intent": "I1:clause:1", "covers": clauses,
        "group": "conformance-negative",
        "code": ("from pricetag.pricing import missing_symbol\n\n"
                 "def test_bad():\n"
                 "    assert missing_symbol(1) == 0\n"),
    }], "mutations": []})

    def chat(messages, n):
        return {"content": payload, "timings": {}}

    monkeypatch.setenv("DESIGN_HELDOUT_INVARIANT_FEATURES",
                       "prompt,card,obligations,sizing")
    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(
            case, include_visible_tests=False),
        test_chat_fn=chat, evaluation_mode="blind",
        run_root=tmp_path / "conformance_off", fail_fast=False)
    assert report["invariant_features"]["conformance"] is False
    assert report.get("early_abort") != "invariant_conformance_failed"
    first = report["generated_tests"]["per_invariant"][0]
    assert "conformance_ok" not in first

def test_derived_audit_prompt_hidden_gold_name_still_flagged():
    case = _case("H11_split_evenly")
    gold_name = ""
    import re
    for t in case.get("gold_tests") or []:
        found = re.findall(r"def\s+(test_[A-Za-z0-9_]+)",
                           str(t.get("code") or ""))
        if found:
            gold_name = found[0]
            break
    assert gold_name
    derived = ("You are an adversarial test-suite auditor.\\n"
               "GENERATED TESTS: def %s(): pass" % gold_name)
    assert dh.audit_leakage(case, [derived], test_blind=True)["ok"] is False
    generated = [{"name": gold_name,
                  "code": "def %s(): pass" % gold_name}]
    assert dh.audit_leakage(
        case, [derived], test_blind=True,
        generated_tests=generated)["ok"] is True
    external = "Please write def %s(): pass" % gold_name
    assert dh.audit_leakage(case, [external], test_blind=True)["ok"] is False
