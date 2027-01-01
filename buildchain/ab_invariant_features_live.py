"""Live A/B runner for blind invariant-generator feature combinations.

Starts one local llama-server under gpuq, then runs a small representative case
set across feature combinations via the normal design_heldout_bench path.
Run only inside gpuq; never launch model serving directly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
BUILDCHAIN = ROOT / "buildchain"
for _p in (str(ROOT), str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design_heldout_bench as dh  # noqa: E402
import design_heldout_live_run as lr  # noqa: E402
import longscope_twoagent as ta  # noqa: E402

DEFAULT_CASES = "H1_recent_window,H2_discount_cents,H14_ledger_totals"
DEFAULT_COMBOS = ("baseline=none;grounding=fix1,fix2,fix4;"
                  "no_sizing=fix1,fix2,fix4,fix3;full=all")


def _parse_combos(raw: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in str(raw or "").split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            name, spec = item.split("=", 1)
        else:
            name, spec = item, item
        out.append((name.strip(), spec.strip()))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", default=DEFAULT_CASES)
    ap.add_argument("--combos", default=DEFAULT_COMBOS)
    ap.add_argument("--answers-dir", default=str(BUILDCHAIN / "design_heldout_answers"))
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("HARNESS_LIVE_PORT", "8117")))
    ap.add_argument("--model", default=os.environ.get("HARNESS_CHAT_MODEL",
                                                      "local-model"))
    ap.add_argument("--out-dir", default=str(BUILDCHAIN / "design_heldout_runs"))
    ap.add_argument("--max-cases", type=int, default=0)
    args = ap.parse_args(argv)

    # Resolve the same portable runtime profile as the normal live runner.
    env_args = lr.build_parser().parse_args(["--features", "all"])
    os.environ.update(lr.build_harness_env(env_args))
    if args.model:
        os.environ["HARNESS_CHAT_MODEL"] = args.model
    cases_all = dh.discover_cases()
    cases = dh._select_cases(cases_all, args.cases)
    if args.max_cases > 0:
        cases = cases[:args.max_cases]
    combos = _parse_combos(args.combos)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_root = out_dir / f"ab-live-server-{stamp}"
    answers = Path(args.answers_dir)
    answer_arg = str(answers) if answers.is_dir() else None

    rt = ta.SharedRuntime.from_env(log=log_root, port=args.port)
    aggregate: dict = {
        "mode": "live_ab_feature_combinations",
        "cases": [c["id"] for c in cases],
        "combinations": {},
        "started": stamp,
    }
    try:
        print(f"START ab live server port={args.port} cases={[c['id'] for c in cases]} "
              f"combos={[name for name, _ in combos]}", flush=True)
        rt.start()
        for name, spec in combos:
            os.environ["DESIGN_HELDOUT_INVARIANT_FEATURES"] = spec
            start = time.strftime("%Y%m%d-%H%M%S")
            run_root = out_dir / f"live-ab-{name}-{start}"
            run_root.mkdir(parents=True, exist_ok=True)
            print(f"RUN combo={name} features={spec!r} root={run_root}", flush=True)
            t0 = time.time()
            report = dh.run_live(
                cases, port=rt.port, model=args.model,
                answers_dir=answer_arg, run_root=run_root, mode="auto",
                evaluation_mode="blind",
                min_mutation_score=dh.DEFAULT_MIN_MUTATION_SCORE,
                min_valid_mutants=dh.DEFAULT_MIN_VALID_MUTANTS,
                fail_fast=False)
            elapsed = round(time.time() - t0, 2)
            report["ab_combo"] = name
            report["ab_features_spec"] = spec
            report_path = out_dir / f"live-ab-{name}.json"
            report_path.write_text(json.dumps(report, indent=1),
                                   encoding="utf-8")
            aggregate["combinations"][name] = {
                "features_spec": spec,
                "run_root": str(run_root),
                "report_path": str(report_path),
                "elapsed_s": elapsed,
                "summary": report.get("summary") or {},
                "cases": [{
                    "id": c.get("id"),
                    "outcome": c.get("outcome"),
                    "pass": c.get("pass"),
                    "strict_pass": c.get("strict_pass"),
                    "planner_status": c.get("planner_status"),
                    "early_abort": c.get("early_abort"),
                    "elapsed_s": c.get("elapsed_s"),
                    "contract_ok": c.get("contract", {}).get("ok"),
                    "invariants_ok": c.get("invariants", {}).get("ok"),
                    "baseline_ok": c.get("execution", {}).get("baseline_ok"),
                    "mutation_score": c.get("execution", {}).get("mutation_score"),
                    "conformance_ok": c.get("execution", {}).get("conformance_ok"),
                    "baseline_tests": c.get("execution", {}).get("baseline_tests"),
                    "rejected_tests": c.get("execution", {}).get("rejected_tests"),
                    "generated_tests": c.get("generated_tests", {}).get(
                        "per_invariant"),
                } for c in (report.get("cases") or [])],
            }
            print(f"DONE combo={name} elapsed={elapsed}s "
                  f"summary={json.dumps(report.get('summary') or {})}", flush=True)
        summary_path = out_dir / "ab-live-summary.json"
        summary_path.write_text(json.dumps(aggregate, indent=1),
                                encoding="utf-8")
        print(f"SUMMARY {summary_path}", flush=True)
    finally:
        try:
            rt.stop()
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            print(f"STOP error: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
