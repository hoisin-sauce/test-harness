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
_only_configs = [x.strip() for x in os.environ.get("BENCH_CONFIGS", "").split(",")
                 if x.strip()]
if _only_configs:
    _known = {name for name, _ in CONFIGS}
    _unknown = [x for x in _only_configs if x not in _known]
    if _unknown:
        raise SystemExit(f"unknown BENCH_CONFIGS entries: {_unknown}")
    CONFIGS = [(name, ov) for name, ov in CONFIGS if name in _only_configs]

env_args = lr.build_parser().parse_args(["--features", "all"])
os.environ.update(lr.build_harness_env(env_args))
os.environ.setdefault("HARNESS_CHAT_MODEL", "local-model")
os.environ["DESIGN_HELDOUT_INVARIANT_FEATURES"] = "all"
os.environ["DESIGN_HELDOUT_TEST_AUDIT"] = os.environ.get(
    "DESIGN_HELDOUT_TEST_AUDIT", "selective")
os.environ["DESIGN_HELDOUT_GENERATION_RETRIES"] = "0"
os.environ["DESIGN_HELDOUT_INVARIANT_RECOVERY"] = "static"
os.environ["DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS"] = "2"
os.environ["DESIGN_HELDOUT_RECOVERY_FRESH_FALLBACK"] = "1"
os.environ["DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY"] = "0"

PORT = 8142
try:
    STREAMS = max(1, int(os.environ.get("BENCH_STREAMS", "7")))
except (TypeError, ValueError):
    STREAMS = 7
stamp = time.strftime("%Y%m%d-%H%M%S")
out_dir = Path(os.environ.get("BENCH_DIR") or
               (BUILDCHAIN / "design_heldout_runs" / f"bench-h1-h24-{stamp}"))
out_dir.mkdir(parents=True, exist_ok=True)
rt = ta.SharedRuntime.from_env(log=out_dir / "server", port=PORT)
all_cases = list(dh.discover_cases())
only_cases = os.environ.get("BENCH_CASES", "").strip()
cases = (list(dh._select_cases(all_cases, only_cases))
         if only_cases else all_cases)
results = {
    "mode": "iso_ref_planner_static_recovery_all_H1_H24",
    "cases": [c["id"] for c in cases],
    "configs": [c[0] for c in CONFIGS],
    "out_dir": str(out_dir),
    "matrix": {name: [] for name, _ in CONFIGS},
    "started": stamp,
}
sweep_t0 = 0.0


def write_summary():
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
            "failure_classes": {
                cls: sum(1 for r in rows if r.get("failure_class") == cls)
                for cls in sorted({r.get("failure_class") for r in rows
                                   if r.get("failure_class")})
            },
        }
    results["summary"] = {k: summarize(v) for k, v in results["matrix"].items()}
    if sweep_t0:
        results["sweep_wall_s"] = round(time.time() - sweep_t0, 2)
    results["updated"] = time.strftime("%Y%m%d-%H%M%S")
    path = out_dir / "summary.json"
    path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return path


def config_chat_kwargs(env_overrides):
    """Resolve per-config invariant chat behaviour without mutating os.environ."""
    thinking = str(env_overrides.get("INVARIANT_THINKING", "1")) != "0"
    resume = str(env_overrides.get("INVARIANT_RESUME", "1")) != "0"
    budget_raw = env_overrides.get("INVARIANT_REASONING_BUDGET", "1600")
    try:
        budget = max(0, int(budget_raw))
    except (TypeError, ValueError):
        budget = 1600
    message = env_overrides.get("INVARIANT_REASONING_BUDGET_MESSAGE")
    return {"thinking": thinking, "resume": resume,
            "reasoning_budget": budget,
            "reasoning_budget_message": message}


def run_one(case, config_name, env_overrides):
    run_root = out_dir / config_name / case["id"]
    run_root.mkdir(parents=True, exist_ok=True)
    report_path = run_root / "report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        wall = round(float(report.get("bench_wall_s") or report.get("elapsed_s") or 0), 2)
    else:
        chat_kwargs = config_chat_kwargs(env_overrides)
        t0 = time.time()
        report = dh.run_case(
            case,
            planner_fn=dh.make_fake_planner(case, include_visible_tests=False),
            test_chat_fn=dh.make_live_test_chat(PORT, **chat_kwargs),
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
        "failure_class": report.get("failure_class"),
        "early_abort": report.get("early_abort"),
        "execution_ok": bool((report.get("execution") or {}).get("ok")),
        "execution_verdict": (report.get("execution") or {}).get("verdict"),
        "mutation_score": (report.get("execution") or {}).get("mutation_score"),
        "baseline_ok": (report.get("execution") or {}).get("baseline_ok"),
        "diagnostic_only": bool(report.get("diagnostic_only")),
        "metrics": metrics,
        "report": str(report_path),
    }


try:
    t_server = time.time()
    rt.start()
    results["server_start_s"] = round(time.time() - t_server, 2)
    results["server_np"] = rt.npar
    stream_caps = dh.resolve_parallel_streams(
        STREAMS, server_np=rt.npar, ctx=rt.ctx,
        unified_kv=os.environ.get("HARNESS_KV_UNIFIED", "1") != "0")
    effective_streams = stream_caps["effective"]
    results["parallel_streams"] = effective_streams
    results["stream_limits"] = stream_caps
    print(f"SERVER_START_S {results['server_start_s']} "
          f"np={rt.npar} streams={effective_streams} "
          f"requested={stream_caps['requested']} "
          f"ctx={stream_caps.get('ctx')} "
          f"ctx_cap={stream_caps.get('context_cap')} "
          f"reserve={stream_caps.get('stream_token_reserve')}", flush=True)
    if stream_caps.get("capped"):
        print("STREAM_CAP", json.dumps(stream_caps), flush=True)
    sweep_t0 = time.time()
    matrix_rows = {name: [None] * len(cases) for name, _ in CONFIGS}
    tasks = {}
    with ThreadPoolExecutor(max_workers=effective_streams) as ex:
        for name, overrides in CONFIGS:
            for idx, case in enumerate(cases):
                fut = ex.submit(run_one, case, name, overrides)
                tasks[fut] = (name, idx, case)
        for fut in as_completed(tasks):
            name, idx, case = tasks[fut]
            row = fut.result()
            matrix_rows[name][idx] = row
            results["matrix"][name] = [r for r in matrix_rows[name]
                                       if r is not None]
            write_summary()
            print(f"{name} {case['id']} wall={row['wall_s']} pass={row['pass']} "
                  f"strict={row['strict_pass']} early={row['early_abort']} "
                  f"pred={row['metrics']['predicted_n']} "
                  f"reasoning={row['metrics']['reasoning_chars']} "
                  f"cont={row['metrics']['continuation_turns']} "
                  f"rec={row['metrics']['recovery_attempts']}",
                  flush=True)
            if len(results["matrix"][name]) == len(cases):
                print("DONE_CONFIG", name,
                      json.dumps(results["summary"].get(name)), flush=True)
    results["sweep_wall_s"] = round(time.time() - sweep_t0, 2)
    summary_path = write_summary()
    print("TOTAL_WALL_S", results["sweep_wall_s"], flush=True)
    print("SUMMARY_PATH", summary_path, flush=True)
finally:
    try:
        rt.stop()
    except Exception as exc:
        print("STOP_ERROR", exc, flush=True)
