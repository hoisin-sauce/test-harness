"""Offline feature-combination A/B analysis on saved blind live outputs.

This does not run a model or alter task data.  It replays generated tests from
a saved run root through the implemented pre-freeze conformance and sizing
gates to estimate gate effectiveness/no-regression on real prior outputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
BUILDCHAIN = ROOT / "buildchain"
for _p in (str(ROOT), str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design_contract as dc  # noqa: E402
import design_heldout_bench as dh  # noqa: E402
import invariant_tests as it  # noqa: E402
from harness.invariant.support import contract_conformance as cc  # noqa: E402
from harness.invariant.support import test_sizing as ts  # noqa: E402

DEFAULT_RUN_ROOT = BUILDCHAIN / "design_heldout_runs" / "live-20261226-105647"
DEFAULT_REPORT = BUILDCHAIN / "design_heldout_runs" / "live-full-h1-h24-blind.json"


def _cases(report_path: Path) -> dict[str, dict]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    return {c["id"]: c for c in data.get("cases") or []}


def analyze(run_root: Path, report_path: Path) -> dict:
    case_reports = _cases(report_path)
    cases: list[dict] = []
    for cid, case_report in case_reports.items():
        gen_path = run_root / cid / "generated_tests.json"
        if not gen_path.is_file():
            continue
        generated = json.loads(gen_path.read_text(encoding="utf-8"))
        tests = generated.get("combined") or []
        if not tests:
            continue
        planner_path = run_root / cid / "planner_result.json"
        planner = (json.loads(planner_path.read_text(encoding="utf-8"))
                   if planner_path.is_file() else {})
        design = planner.get("design") or {}
        contract = dc.normalize_contract(design.get("api_contract") or {})
        invs = it.normalize_invariants(design.get("invariants") or [])
        conf = cc.check_test_conformance(tests, contract, invs)
        size = ts.check_test_sizing(tests, invs, require_metadata=False)
        execution = case_report.get("execution") or {}
        baseline_failed = {
            str(t.get("name")) for t in (execution.get("tests") or [])
            if isinstance(t, dict) and t.get("baseline_ok") is False}
        conf_tests = {
            str(item.get("test")) for item in (conf.get("blocking") or [])
            if isinstance(item, dict) and item.get("test")}
        size_tests = {
            str(item.get("test")) for item in (size.get("blocking") or [])
            if isinstance(item, dict) and item.get("test")}
        cases.append({
            "id": cid,
            "tests": len(tests),
            "baseline_ok": bool(execution.get("baseline_ok")),
            "baseline_failed": sorted(baseline_failed),
            "conformance_ok": bool(conf.get("ok")),
            "conformance_blocking": len(conf.get("blocking") or []),
            "conformance_tests": sorted(conf_tests),
            "conformance_caught_baseline": sorted(
                baseline_failed & conf_tests),
            "sizing_ok": bool(size.get("ok")),
            "sizing_blocking": len(size.get("blocking") or []),
            "sizing_tests": sorted(size_tests),
            "sizing_caught_baseline": sorted(baseline_failed & size_tests),
            "deduped_tests": int(size.get("deduped_count") or 0),
            "deduped": size.get("deduped") or [],
            "parameterized_functions": int(
                (size.get("stats") or {}).get("parameterized_functions") or 0),
            "sizing_stats": size.get("stats") or {},
        })
    return _summarize(cases)


def _combine_feature_summary(cases: list[dict], *, conformance: bool,
                             sizing: bool) -> dict:
    blocked_cases = []
    blocked_tests = set()
    caught_baseline = set()
    false_blocks = []
    deduped = 0
    kept_tests = 0
    for c in cases:
        gate_blocks = []
        if conformance and not c["conformance_ok"]:
            gate_blocks.append("conformance")
            blocked_tests.update(c["conformance_tests"])
            caught_baseline.update(c["conformance_caught_baseline"])
        if sizing:
            deduped += int(c.get("deduped_tests") or 0)
            kept_tests += max(1, c["tests"] - int(c.get("deduped_tests") or 0))
            if not c["sizing_ok"]:
                gate_blocks.append("sizing")
                blocked_tests.update(c["sizing_tests"])
                caught_baseline.update(c["sizing_caught_baseline"])
        if not sizing:
            kept_tests += c["tests"]
        if gate_blocks:
            blocked_cases.append({"id": c["id"], "gates": gate_blocks})
            if c["baseline_ok"]:
                false_blocks.append(c["id"])
    return {
        "cases": len(cases),
        "baseline_clean_cases": sum(1 for c in cases if c["baseline_ok"]),
        "blocked_cases": len(blocked_cases),
        "blocked_case_ids": blocked_cases,
        "blocked_tests": len(blocked_tests),
        "blocked_test_names": sorted(blocked_tests),
        "caught_baseline_failing_tests": len(caught_baseline),
        "caught_baseline_test_names": sorted(caught_baseline),
        "false_blocked_baseline_clean_cases": len(false_blocks),
        "false_blocked_case_ids": false_blocks,
        "deduped_tests": deduped,
        "kept_tests": kept_tests,
    }


def _summarize(cases: list[dict]) -> dict:
    total_tests = sum(c["tests"] for c in cases)
    total_baseline_failed = sum(len(c["baseline_failed"]) for c in cases)
    combinations = {
        "baseline": _combine_feature_summary(
            cases, conformance=False, sizing=False),
        "conformance": _combine_feature_summary(
            cases, conformance=True, sizing=False),
        "sizing": _combine_feature_summary(
            cases, conformance=False, sizing=True),
        "conformance+sizing": _combine_feature_summary(
            cases, conformance=True, sizing=True),
    }
    return {
        "mode": "offline_saved_blind_outputs",
        "cases_generated": len(cases),
        "total_tests": total_tests,
        "baseline_failing_tests": total_baseline_failed,
        "combinations": combinations,
        "case_details": cases,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    result = analyze(Path(args.run_root), Path(args.report))
    out = Path(args.out) if args.out else (
        BUILDCHAIN / "design_heldout_runs" / "ab-invariant-features-offline.json")
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({
        "cases_generated": result["cases_generated"],
        "total_tests": result["total_tests"],
        "baseline_failing_tests": result["baseline_failing_tests"],
        "combinations": result["combinations"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
