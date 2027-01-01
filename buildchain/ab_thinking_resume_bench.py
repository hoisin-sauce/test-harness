import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
BUILDCHAIN = ROOT / "buildchain"
TOOLS = ROOT / "tools"
sys.path[:0] = [str(ROOT), str(TOOLS), str(BUILDCHAIN)]
os.chdir(ROOT)

import design_heldout_bench as dh
import design_heldout_live_run as lr
import longscope_twoagent as ta

CASES = ["H2_discount_cents", "H7_brackets_balanced",
         "H14_ledger_totals", "H18_sched_time_slots"]
CONFIGS = [
    ("baseline", {"INVARIANT_THINKING": "0", "INVARIANT_RESUME": "0",
                  "INVARIANT_REASONING_BUDGET": "1600"}),
    ("resume_only", {"INVARIANT_THINKING": "0", "INVARIANT_RESUME": "1",
                     "INVARIANT_REASONING_BUDGET": "1600"}),
    ("thinking_only", {"INVARIANT_THINKING": "1", "INVARIANT_RESUME": "0",
                       "INVARIANT_REASONING_BUDGET": "1600"}),
    ("both", {"INVARIANT_THINKING": "1", "INVARIANT_RESUME": "1",
              "INVARIANT_REASONING_BUDGET": "1600"}),
]
TRUNC_CONFIGS = [
    ("trunc_transcript", {"INVARIANT_THINKING": "0", "INVARIANT_RESUME": "0"}),
    ("trunc_message_id", {"INVARIANT_THINKING": "0", "INVARIANT_RESUME": "1"}),
]

env_args = lr.build_parser().parse_args(["--features", "all"])
os.environ.update(lr.build_harness_env(env_args))
os.environ["HARNESS_CHAT_MODEL"] = os.environ.get("HARNESS_CHAT_MODEL", "local-model")
os.environ["DESIGN_HELDOUT_INVARIANT_FEATURES"] = "all"
os.environ["DESIGN_HELDOUT_TEST_AUDIT"] = "0"
os.environ["DESIGN_HELDOUT_GENERATION_RETRIES"] = "0"

PORT = 8141
try:
    STREAMS = max(1, int(os.environ.get("BENCH_STREAMS", "7")))
except (TypeError, ValueError):
    STREAMS = 7
stamp = time.strftime("%Y%m%d-%H%M%S")
out_dir = Path(os.environ.get("BENCH_DIR") or
               (BUILDCHAIN / "design_heldout_runs" / f"bench-thinking-resume-{stamp}"))
out_dir.mkdir(parents=True, exist_ok=True)
rt = ta.SharedRuntime.from_env(log=out_dir / "server", port=PORT)
results = {
    "mode": "isolated_reference_planner_static_recovery",
    "cases": CASES,
    "configs": [c[0] for c in CONFIGS],
    "out_dir": str(out_dir),
    "matrix": {},
    "truncation": {},
}


def summarize(rows):
    n = len(rows)
    return {
        "n": n,
        "pass": sum(1 for r in rows if r["pass"]),
        "strict_pass": sum(1 for r in rows if r["strict_pass"]),
        "early_abort": sum(1 for r in rows if r.get("early_abort")),
        "wall_s": round(sum(r["wall_s"] for r in rows), 2),
        "mean_wall_s": round(sum(r["wall_s"] for r in rows) / n, 2) if n else None,
        "predicted_n": sum(r["metrics"]["predicted_n"] for r in rows),
        "prompt_n": sum(r["metrics"]["prompt_n"] for r in rows),
        "reasoning_chars": sum(r["metrics"]["reasoning_chars"] for r in rows),
        "continuation_turns": sum(r["metrics"]["continuation_turns"] for r in rows),
        "recovery_attempts": sum(r["metrics"]["recovery_attempts"] for r in rows),
        "recovered_cases": sum(1 for r in rows if r["metrics"]["static_recovery_recovered"]),
        "exhausted_cases": sum(1 for r in rows if r["metrics"]["static_recovery_exhausted"]),
    }


def write_summary():
    results["summary"] = {
        "matrix": {k: summarize(v) for k, v in results["matrix"].items()},
        "truncation": {k: summarize(v) for k, v in results["truncation"].items()},
    }
    results["updated"] = time.strftime("%Y%m%d-%H%M%S")
    path = out_dir / "summary.json"
    path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return path


def config_chat_kwargs(env_overrides):
    thinking = str(env_overrides.get("INVARIANT_THINKING", "1")) != "0"
    resume = str(env_overrides.get("INVARIANT_RESUME", "1")) != "0"
    try:
        budget = max(0, int(env_overrides.get("INVARIANT_REASONING_BUDGET", "1600")))
    except (TypeError, ValueError):
        budget = 1600
    return {"thinking": thinking, "resume": resume,
            "reasoning_budget": budget,
            "reasoning_budget_message":
                env_overrides.get("INVARIANT_REASONING_BUDGET_MESSAGE")}


def run_one(case, config_name, env_overrides):
    run_root = out_dir / config_name / case["id"]
    run_root.mkdir(parents=True, exist_ok=True)
    report_path = run_root / "report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        wall = round(float(report.get("bench_wall_s") or report.get("elapsed_s") or 0), 2)
    else:
        t0 = time.time()
        report = dh.run_case(
            case,
            planner_fn=dh.make_fake_planner(case, include_visible_tests=False),
            test_chat_fn=dh.make_live_test_chat(
                PORT, **config_chat_kwargs(env_overrides)),
            mode="autonomous",
            evaluation_mode="blind",
            run_root=run_root,
            fail_fast=False,
        )
        wall = round(time.time() - t0, 2)
        report["bench_wall_s"] = wall
        report_path.write_text(json.dumps(report, indent=1, default=str),
                               encoding="utf-8")
    metrics = {
        "predicted_n": 0, "prompt_n": 0, "reasoning_chars": 0,
        "continuation_turns": 0, "recovery_attempts": 0,
        "budget_extensions": 0,
        "static_recovery_recovered": False,
        "static_recovery_exhausted": False,
    }
    for p in report.get("generated_tests", {}).get("per_invariant", []):
        if p.get("static_recovery_recovered"):
            metrics["static_recovery_recovered"] = True
        if p.get("static_recovery_exhausted"):
            metrics["static_recovery_exhausted"] = True
    gt_path = run_root / "generated_tests.json"
    if gt_path.is_file():
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        for iid, rec in (gt.get("generated") or {}).items():
            if not isinstance(rec, dict):
                continue
            attempts = ((rec.get("static_recovery") or {}).get("attempts") or [])
            if attempts:
                metrics["recovery_attempts"] += len(attempts) - 1
                for att in attempts:
                    metrics["predicted_n"] += int(att.get("predicted_n") or 0)
                    metrics["prompt_n"] += int(att.get("prompt_n") or 0)
                    metrics["reasoning_chars"] += int(att.get("reasoning_chars") or 0)
                    metrics["continuation_turns"] += int(att.get("continuation_turns") or 0)
            else:
                metrics["predicted_n"] += int(rec.get("predicted_n") or 0)
                metrics["prompt_n"] += int(rec.get("prompt_n") or 0)
                metrics["reasoning_chars"] += int(rec.get("reasoning_chars") or 0)
                metrics["continuation_turns"] += int(rec.get("continuation_turns") or 0)
                metrics["budget_extensions"] += len(rec.get("budget_extensions") or [])
    return {
        "case": case["id"], "config": config_name, "wall_s": wall,
        "pass": bool(report.get("pass")),
        "strict_pass": bool(report.get("strict_pass")),
        "outcome": report.get("outcome"),
        "early_abort": report.get("early_abort"),
        "execution_ok": bool((report.get("execution") or {}).get("ok")),
        "execution_verdict": (report.get("execution") or {}).get("verdict"),
        "mutation_score": (report.get("execution") or {}).get("mutation_score"),
        "baseline_ok": (report.get("execution") or {}).get("baseline_ok"),
        "diagnostic_only": bool(report.get("diagnostic_only")),
        "metrics": metrics,
        "report": str(run_root / "report.json"),
    }


def run_phase(configs, phase_cases, *, bucket, phase_label, streams):
    bucket_rows = {name: [None] * len(phase_cases) for name, _ in configs}
    tasks = {}
    with ThreadPoolExecutor(max_workers=streams) as ex:
        for name, overrides in configs:
            for idx, case in enumerate(phase_cases):
                fut = ex.submit(run_one, case, name, overrides)
                tasks[fut] = (name, idx, case)
        for fut in as_completed(tasks):
            name, idx, case = tasks[fut]
            row = fut.result()
            bucket_rows[name][idx] = row
            results[bucket][name] = [r for r in bucket_rows[name]
                                     if r is not None]
            write_summary()
            print(f"{phase_label} {name} {case['id']} wall={row['wall_s']} "
                  f"pass={row['pass']} strict={row['strict_pass']} "
                  f"early={row['early_abort']} "
                  f"pred={row['metrics']['predicted_n']} "
                  f"reasoning={row['metrics']['reasoning_chars']} "
                  f"cont={row['metrics']['continuation_turns']} "
                  f"rec={row['metrics']['recovery_attempts']}", flush=True)


try:
    t_server = time.time()
    rt.start()
    results["server_start_s"] = round(time.time() - t_server, 2)
    results["server_np"] = rt.npar
    stream_caps = dh.resolve_parallel_streams(
        STREAMS, server_np=rt.npar, ctx=rt.ctx,
        unified_kv=os.environ.get("HARNESS_KV_UNIFIED", "1") != "0")
    streams = stream_caps["effective"]
    results["parallel_streams"] = streams
    results["stream_limits"] = stream_caps
    print(f"SERVER_START_S {results['server_start_s']} "
          f"np={rt.npar} streams={streams} "
          f"requested={stream_caps['requested']} "
          f"ctx={stream_caps.get('ctx')} "
          f"ctx_cap={stream_caps.get('context_cap')} "
          f"reserve={stream_caps.get('stream_token_reserve')}", flush=True)
    if stream_caps.get("capped"):
        print("STREAM_CAP", json.dumps(stream_caps), flush=True)
    cases = dh._select_cases(dh.discover_cases(), ",".join(CASES))
    for name, _ in CONFIGS:
        results["matrix"][name] = []
    for name, _ in TRUNC_CONFIGS:
        results["truncation"][name] = []

    os.environ["DESIGN_HELDOUT_INVARIANT_RECOVERY"] = "static"
    os.environ["DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS"] = "2"
    os.environ["DESIGN_HELDOUT_RECOVERY_FRESH_FALLBACK"] = "1"
    os.environ["DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY"] = "0"
    os.environ.pop("DESIGN_HELDOUT_INVARIANT_N_PREDICT", None)
    os.environ.pop("DESIGN_HELDOUT_INVARIANT_MAX_PREDICT", None)
    t_matrix = time.time()
    run_phase(CONFIGS, cases, bucket="matrix", phase_label="MATRIX",
              streams=streams)
    results["matrix_wall_s"] = round(time.time() - t_matrix, 2)

    os.environ["DESIGN_HELDOUT_INVARIANT_RECOVERY"] = "none"
    os.environ["DESIGN_HELDOUT_INVARIANT_N_PREDICT"] = "120"
    os.environ["DESIGN_HELDOUT_INVARIANT_MAX_PREDICT"] = "1600"
    trunc_cases = dh._select_cases(
        dh.discover_cases(), "H2_discount_cents,H7_brackets_balanced")
    t_trunc = time.time()
    run_phase(TRUNC_CONFIGS, trunc_cases, bucket="truncation",
              phase_label="TRUNC", streams=streams)
    results["truncation_wall_s"] = round(time.time() - t_trunc, 2)
    summary_path = write_summary()
    print("SUMMARY_PATH", summary_path, flush=True)
    print(json.dumps(results["summary"], indent=1), flush=True)
finally:
    try:
        rt.stop()
    except Exception as exc:
        print("STOP_ERROR", exc, flush=True)
