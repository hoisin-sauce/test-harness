"""Live A/B for expanded static hardening + static recovery on 3 cases."""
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
COMBOS = (
    ("one_shot", {"DESIGN_HELDOUT_INVARIANT_FEATURES": "all",
                  "DESIGN_HELDOUT_INVARIANT_RECOVERY": "none",
                  "DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY": "0"}),
    ("static_recovery", {
        "DESIGN_HELDOUT_INVARIANT_FEATURES": "all",
        "DESIGN_HELDOUT_INVARIANT_RECOVERY": "static",
        "DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS": "2",
        "DESIGN_HELDOUT_RECOVERY_FRESH_FALLBACK": "1",
        "DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY": "1"}),
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", default=DEFAULT_CASES)
    ap.add_argument("--answers-dir", default=str(BUILDCHAIN / "design_heldout_answers"))
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("HARNESS_LIVE_PORT", "8117")))
    ap.add_argument("--model", default=os.environ.get("HARNESS_CHAT_MODEL",
                                                      "local-model"))
    ap.add_argument("--out-dir", default=str(BUILDCHAIN / "design_heldout_runs"))
    args = ap.parse_args(argv)
    env_args = lr.build_parser().parse_args(["--features", "all"])
    base_env = lr.build_harness_env(env_args)
    os.environ.update(base_env)
    if args.model:
        os.environ["HARNESS_CHAT_MODEL"] = args.model
    cases = dh._select_cases(dh.discover_cases(), args.cases)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    answers = Path(args.answers_dir)
    answer_arg = str(answers) if answers.is_dir() else None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_root = out_dir / f"ab-hardening-server-{stamp}"
    rt = ta.SharedRuntime.from_env(log=log_root, port=args.port)
    aggregate: dict = {"mode": "live_hardening_ab", "cases": [c["id"] for c in cases],
                       "combinations": {}, "started": stamp}
    try:
        print(f"START hardening A/B server port={args.port} "
              f"cases={[c['id'] for c in cases]}", flush=True)
        rt.start()
        for name, env_overrides in COMBOS:
            for key, value in env_overrides.items():
                os.environ[key] = value
            started = time.strftime("%Y%m%d-%H%M%S")
            run_root = out_dir / f"live-ab-hardening-{name}-{started}"
            run_root.mkdir(parents=True, exist_ok=True)
            print(f"RUN combo={name} root={run_root}", flush=True)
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
            report["ab_env_overrides"] = dict(env_overrides)
            report_path = out_dir / f"live-ab-hardening-{name}.json"
            report_path.write_text(json.dumps(report, indent=1),
                                   encoding="utf-8")
            aggregate["combinations"][name] = {
                "env_overrides": dict(env_overrides),
                "run_root": str(run_root),
                "report_path": str(report_path),
                "elapsed_s": elapsed,
                "summary": report.get("summary") or {},
                "cases": [{
                    k: c.get(k) for k in (
                        "id", "outcome", "pass", "strict_pass",
                        "planner_status", "early_abort", "elapsed_s",
                        "invariant_features", "invariant_recovery_mode",
                        "diagnostic_only", "static_recovery_feedback_used",
                        "static_recovery_exhausted", "generated_tests",
                        "target_recovery", "contract", "invariants", "execution")
                } for c in (report.get("cases") or [])],
            }
            print(f"DONE combo={name} elapsed={elapsed}s "
                  f"passed={(report.get('summary') or {}).get('passed')}/"
                  f"{len(cases)}", flush=True)
        summary_path = out_dir / "ab-live-hardening-summary.json"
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
