"""CPU tests for diagnostic-only evaluation of exhausted static recovery."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
BUILDCHAIN = ROOT / "buildchain"
for _p in (str(ROOT), str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design_heldout_bench as dh  # noqa: E402
import design_heldout_cases as hc  # noqa: E402
from harness.invariant.support import invariant_contract as ic  # noqa: E402


def test_exhausted_recovery_flag_off_skips_evaluation(tmp_path, monkeypatch):
    case = next(c for c in hc.discover_cases()
                if c["id"] == "H2_discount_cents")
    invs = dh.it.normalize_invariants(dh.reference_invariants(case))
    clauses = [o["id"] for inv in invs for o in ic.statement_obligations(inv)
               if o.get("kind") == "clause" and o.get("id")]
    bad = json.dumps({"tests": [{
        "name": "test_bad", "kind": "positive",
        "intent": "H2-I1:clause:1", "covers": clauses, "group": "bad",
        "code": ("from pricetag.pricing import missing_symbol\n\n"
                 "def test_bad():\n    assert missing_symbol(1) == 1\n"),
    }], "mutations": []})
    calls = []

    def chat(messages, n):
        calls.append(messages)
        return {"content": bad, "timings": {}}

    monkeypatch.setenv("DESIGN_HELDOUT_INVARIANT_RECOVERY", "static")
    monkeypatch.delenv("DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY",
                       raising=False)
    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(
            case, include_visible_tests=False),
        test_chat_fn=chat, evaluation_mode="blind",
        run_root=tmp_path / "off", fail_fast=False)
    assert report["diagnostic_only"] is False
    assert report["early_abort"] == "invariant_static_recovery_exhausted"
    assert report["execution"]["baseline_ok"] is False
    assert report["execution"]["baseline_tests"]["total"] == 0
    assert len(calls) == 3  # iterative + fresh fallback only, no eval calls


def test_exhausted_recovery_flag_on_evaluates_diagnostic_only(
        tmp_path, monkeypatch):
    case = next(c for c in hc.discover_cases()
                if c["id"] == "H2_discount_cents")
    invs = dh.it.normalize_invariants(dh.reference_invariants(case))
    clauses = [o["id"] for inv in invs for o in ic.statement_obligations(inv)
               if o.get("kind") == "clause" and o.get("id")]
    bad = json.dumps({"tests": [{
        "name": "test_bad", "kind": "positive",
        "intent": "H2-I1:clause:1", "covers": clauses, "group": "bad",
        "code": ("from pricetag.pricing import missing_symbol\n\n"
                 "def test_bad():\n    assert missing_symbol(1) == 1\n"),
    }], "mutations": []})
    calls = []

    def chat(messages, n):
        calls.append(messages)
        return {"content": bad, "timings": {}}

    monkeypatch.setenv("DESIGN_HELDOUT_INVARIANT_RECOVERY", "static")
    monkeypatch.setenv("DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY", "1")
    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(
            case, include_visible_tests=False),
        test_chat_fn=chat, evaluation_mode="blind",
        run_root=tmp_path / "on", fail_fast=False)
    assert report["diagnostic_only"] is True
    assert report["pass"] is False
    assert report["strict_pass"] is False
    assert report["salvaged_tests"] == 0
    assert report["generation_feedback_used"] is False
    assert report["static_recovery_exhausted"] is True
    ex = report["execution"]
    assert ex["diagnostic_only"] is True
    assert ex["ok"] is False
    assert ex["verdict"] == "invariant_static_recovery_exhausted_diagnostic"
    assert ex["diagnostic_only_failure"] == "invariant_static_recovery_exhausted"
    assert ex["diagnostic_verdict"] in ("invalid", "weak", "enforced")
    assert ex["baseline_tests"]["total"] >= 1
    assert len(calls) == 3  # evaluation never feeds back to model
    summary = dh.summarize_report([report])
    assert summary["diagnostic_only_cases"] == 1
    assert summary["diagnostic_only_baseline_pass"] in (0, 1)
    assert summary["passed"] == 0
