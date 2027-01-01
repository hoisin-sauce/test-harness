"""Full H1-H24 single-configuration benchmark with decoupled GPU/CPU pools.

GPU work is bounded by a 7-stream semaphore (VRAM-safe) while case workers
offload validation/mutation/coverage to a separate small CPU executor.  That
keeps generation requests queued on the GPU while other cases evaluate, instead
of workers blocking a GPU stream slot during CPU-heavy evaluation.

Env:
  BENCH_SEEDS       comma list of seeds (default 0)
  BENCH_STREAMS     max concurrent GPU requests (default 7)
  BENCH_WORKERS     case worker threads (default all selected cases)
  BENCH_CPU_WORKERS concurrent validate_one evaluations (default 2)
  INVARIANT_EVAL_FANOUT per-validation pytest fanout (default 2 here)
  BENCH_CASES       optional case filter (comma IDs/globs; default all 24)
  BENCH_DIR         output directory
  BENCH_RESUME_CHECKPOINT_DIR optional prior case/seed dir whose saved
                    generated_tests.json is replayed as the first attempt
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
TOOLS = ROOT / "tools"
import sys
for _p in (str(ROOT), str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design_heldout_bench as dh
import design_heldout_checkpoint as checkpoint_mod
import design_heldout_live_run as lr
import invariant_tests as it
import longscope_twoagent as ta
from fair_stream_limiter import FairStreamLimiter
from harness.invariant.support import execution_quality as _execution_quality

PORT = int(os.environ.get("FEATURE_PORT", "8148"))
STAMP = time.strftime("%Y%m%d-%H%M%S")
OUT_DIR = Path(os.environ.get("BENCH_DIR") or
               (BUILDCHAIN / "design_heldout_runs" /
                f"full-suite-decoupled-{STAMP}"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

env_args = lr.build_parser().parse_args(["--features", "all"])
os.environ.update(lr.build_harness_env(env_args))
os.environ.setdefault("HARNESS_CHAT_MODEL", "local-model")
os.environ["INVARIANT_THINKING"] = "0"
os.environ["INVARIANT_RESUME"] = "1"
os.environ["INVARIANT_REASONING_BUDGET"] = "1600"
os.environ.setdefault("INVARIANT_EVAL_FANOUT", "2")
os.environ["DESIGN_HELDOUT_INVARIANT_FEATURES"] = "all"
os.environ["DESIGN_HELDOUT_TEST_AUDIT"] = os.environ.get(
    "DESIGN_HELDOUT_TEST_AUDIT", "selective")
os.environ["DESIGN_HELDOUT_GENERATION_RETRIES"] = "0"
os.environ["DESIGN_HELDOUT_INVARIANT_RECOVERY"] = "static"
os.environ["DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS"] = "2"
os.environ["DESIGN_HELDOUT_RECOVERY_FRESH_FALLBACK"] = "1"
os.environ["DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY"] = "0"
RESUME_CHECKPOINT = os.environ.get(
    "BENCH_RESUME_CHECKPOINT_DIR", "").strip()


class GpuLimiter:
    def __init__(self, streams: int):
        self.limiter = FairStreamLimiter(streams)
        self.streams = self.limiter.streams
        # Preserve the legacy attribute name for callers that inspect it.
        self.sem = self.limiter
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.requests = 0
        self.busy_s = 0.0
        self.wait_s = 0.0

    def call(self, fn):
        t0 = time.time()
        with self.limiter:
            waited = time.time() - t0
            t1 = time.time()
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
                self.requests += 1
                self.wait_s += waited
            try:
                return fn()
            finally:
                busy = time.time() - t1
                with self.lock:
                    self.active -= 1
                    self.busy_s += busy

    def summary(self, wall_s: float, streams: int) -> dict:
        with self.lock:
            out = {
                "streams": streams,
                "requests": self.requests,
                "peak_active": self.peak,
                "busy_s": round(self.busy_s, 2),
                "wait_s": round(self.wait_s, 2),
                "wall_s": round(wall_s, 2),
            }
        out["stream_occupancy"] = round(
            self.busy_s / max(1e-6, wall_s * max(1, streams)), 3)
        out["occupancy"] = out["stream_occupancy"]
        return out


def _wrap_chat_limiter(chat_fn, limiter: GpuLimiter):
    def chat(messages, n):
        return limiter.call(lambda: chat_fn(messages, n))

    cont = getattr(chat_fn, "continue_message", None)
    if cont is not None:
        def continue_message(mid, n):
            return limiter.call(lambda: cont(mid, n))
        chat.continue_message = continue_message
    phase = getattr(chat_fn, "set_recovery_phase", None)
    if phase is not None:
        chat.set_recovery_phase = phase
    reasoning = getattr(chat_fn, "chat_with_reasoning", None)
    if reasoning is not None:
        def chat_with_reasoning(messages, n, budget_tokens=None,
                                budget_message=None):
            return limiter.call(lambda: reasoning(
                messages, n, budget_tokens=budget_tokens,
                budget_message=budget_message))
        chat.chat_with_reasoning = chat_with_reasoning
    return chat


def _metrics(run_root: Path, report: dict, wall: float) -> dict:
    predicted = prompt = reasoning = cont = rec = 0
    gt_path = run_root / "generated_tests.json"
    if gt_path.is_file():
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        for obj in (gt.get("generated") or {}).values():
            if not isinstance(obj, dict):
                continue
            attempts = ((obj.get("static_recovery") or {}).get("attempts")
                        or [])
            if attempts:
                rec += max(0, len(attempts) - 1)
                rows = attempts
            else:
                rows = [obj]
            for a in rows:
                predicted += int(a.get("predicted_n") or 0)
                prompt += int(a.get("prompt_n") or 0)
                reasoning += int(a.get("reasoning_chars") or 0)
                cont += int(a.get("continuation_turns") or 0)
    ex = report.get("execution") or {}
    audit = (report.get("generated_tests") or {}).get("test_audit") or {}
    guard_rejected = audit.get("guard_rejected") or []
    quality_metrics = _execution_quality.row_quality_metrics(report)
    return {
        "case": report.get("id"),
        "planner_source": report.get("planner_source"),
        "wall_s": round(wall, 2),
        "pass": bool(report.get("pass")),
        "strict_pass": bool(report.get("strict_pass")),
        "early_abort": report.get("early_abort"),
        "failure_class": report.get("failure_class"),
        "verdict": ex.get("verdict"),
        "baseline_ok": ex.get("baseline_ok"),
        "baseline_failure_origin": ex.get("baseline_failure_origin"),
        "audit_introduced_baseline_failure": bool(
            ex.get("audit_introduced_baseline_failure")),
        "audit_changed_failing_tests": ex.get(
            "audit_changed_failing_tests") or [],
        "mutation_score": ex.get("mutation_score"),
        "predicted_n": predicted,
        "prompt_n": prompt,
        "reasoning_chars": reasoning,
        "recovery_attempts": rec,
        "continuation_turns": cont,
        "audit_called": bool(audit.get("called")),
        "audit_selection_reasons": audit.get("selection_reasons") or [],
        "guard_called": bool(audit.get("guard_called")),
        "guard_parse_ok": bool(audit.get("guard_parse_ok")),
        "guard_approved": len(audit.get("patches_applied") or []),
        "guard_rejected": len(guard_rejected),
        "guard_precheck_rejected": len(
            audit.get("guard_precheck_rejected") or []),
        "guard_weakening_rejected": sum(
            1 for r in guard_rejected
            if any(tok in str(r.get("reason") or "").lower()
                   for tok in ("weakening", "removal", "removes existing",
                               "removal justification", "contradicts quoted bound",
                               "not acknowledged"))),
        "guard_quote_rejected": sum(
            1 for r in guard_rejected if "quote" in str(r.get("reason") or "").lower()),
        "guard_derivation_rejected": sum(
            1 for r in guard_rejected
            if "derivation" in str(r.get("reason") or "").lower()),
        "semantic_called": bool(audit.get("semantic_called")),
        "semantic_findings_kept": int(
            audit.get("semantic_findings_kept") or 0),
        "semantic_passes_run": int(audit.get("semantic_passes_run") or 0),
        "semantic_assertions_checked": int(
            audit.get("semantic_assertions_checked") or 0),
        "semantic_assertions_expected": int(
            audit.get("semantic_assertions_expected") or 0),
        "semantic_unverified_tests": len(
            audit.get("semantic_unverified_tests") or []),
        "semantic_trace_contradictions": int(
            audit.get("semantic_trace_contradictions") or 0),
        "guard_reasoning_budget": audit.get("guard_reasoning_budget"),
        "guard_reasoning_chars": int(
            audit.get("guard_reasoning_chars") or 0),
        "revision_repair_called": bool(audit.get("revision_repair_called")),
        "revision_repair_recovered": len(
            audit.get("revision_repair_recovered") or []),
        "completeness_called": bool(audit.get("completeness_called")),
        "completeness_recovered": len(
            audit.get("completeness_recovered") or []),
        "revision_unaddressed_findings": len(
            audit.get("revision_unaddressed_findings") or []),
        "revision_unverified_findings": len(
            audit.get("revision_unverified_findings") or []),
        "tests_changed": list(audit.get("tests_changed") or []),
        **quality_metrics,
    }


def _write_summary(result: dict) -> Path:
    result["updated"] = time.strftime("%Y%m%d-%H%M%S")
    path = OUT_DIR / "summary.json"
    path.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return path


def run_seed(seed: int, cases: list[dict], base: dict) -> None:
    seed_dir = OUT_DIR / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    rt = ta.SharedRuntime.from_env(log=seed_dir / "server", port=PORT)
    cpu_pool = ThreadPoolExecutor(max_workers=int(os.environ.get(
        "BENCH_CPU_WORKERS", "2")), thread_name_prefix="eval")
    try:
        t_start = time.time()
        rt.start()
        stream_caps = dh.resolve_parallel_streams(
            int(os.environ.get("BENCH_STREAMS", "7")),
            server_np=rt.npar, ctx=rt.ctx,
            unified_kv=os.environ.get("HARNESS_KV_UNIFIED", "1") != "0")
        streams = stream_caps["effective"]
        limiter = GpuLimiter(streams)
        seed_result = {
            "seed": seed,
            "server_start_s": round(time.time() - t_start, 2),
            "stream_limits": stream_caps,
            "server_np": rt.npar,
            "cpu_workers": int(os.environ.get("BENCH_CPU_WORKERS", "2")),
            "eval_fanout": int(os.environ.get("INVARIANT_EVAL_FANOUT", "2")),
            "audit_mode": os.environ.get("DESIGN_HELDOUT_TEST_AUDIT"),
            "rows": [],
        }
        base["runs"].append(seed_result)
        print(f"SEED_START {seed} streams={streams} np={rt.npar} "
              f"workers={len(cases)} cpu={seed_result['cpu_workers']} "
              f"eval_fanout={seed_result['eval_fanout']} "
              f"audit={seed_result['audit_mode']}", flush=True)

        def evaluate_fn(rec, ws, work_root, **kwargs):
            fut = cpu_pool.submit(it.validate_one, rec, ws, work_root,
                                  **kwargs)
            return fut.result()

        rows = [None] * len(cases)

        def work(idx, case):
            run_root = seed_dir / case["id"]
            run_root.mkdir(parents=True, exist_ok=True)
            chat = _wrap_chat_limiter(
                dh.make_live_test_chat(
                    PORT, thinking=False, resume=True,
                    reasoning_budget=1600, seed=seed),
                limiter)
            if RESUME_CHECKPOINT:
                cp_dir = checkpoint_mod.resolve_checkpoint_dir(
                    RESUME_CHECKPOINT, case["id"])
                responses = checkpoint_mod.load_checkpoint_responses(cp_dir)
                chat = checkpoint_mod.wrap_chat_with_checkpoint(chat, responses)
            t0 = time.time()
            report = dh.run_case(
                case,
                planner_fn=dh.make_fake_planner(
                    case, include_visible_tests=False),
                test_chat_fn=chat,
                mode="autonomous", evaluation_mode="blind",
                run_root=run_root, fail_fast=False,
                evaluate_fn=evaluate_fn)
            wall = time.time() - t0
            report["bench_wall_s"] = round(wall, 2)
            (run_root / "report.json").write_text(
                json.dumps(report, indent=1, default=str),
                encoding="utf-8")
            return idx, _metrics(run_root, report, wall)

        t_run = time.time()
        workers = max(1, min(len(cases), int(os.environ.get(
            "BENCH_WORKERS", str(len(cases))))))
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="case") as ex:
            futs = {ex.submit(work, idx, case): idx
                    for idx, case in enumerate(cases)}
            for fut in as_completed(futs):
                idx, row = fut.result()
                rows[idx] = row
                seed_result["rows"] = [r for r in rows if r is not None]
                seed_result["elapsed_s"] = round(time.time() - t_run, 2)
                _write_summary(base)
                print("CASE", seed, row["case"],
                      f"wall={row['wall_s']} pass={row['pass']} "
                      f"strict={row['strict_pass']} "
                      f"early={row['early_abort']} "
                      f"audit={row['audit_called']} "
                      f"pred={row['predicted_n']}", flush=True)
        wall_s = time.time() - t_run
        seed_result["wall_s"] = round(wall_s, 2)
        seed_result["summary"] = {
            "n": len(cases),
            "pass": sum(1 for r in rows if r["pass"]),
            "strict_pass": sum(1 for r in rows if r["strict_pass"]),
            "baseline_ok": sum(1 for r in rows if r["baseline_ok"]),
            "early_abort": sum(1 for r in rows if r["early_abort"]),
            "audited": sum(1 for r in rows if r["audit_called"]),
            "guard_called": sum(1 for r in rows if r["guard_called"]),
            "guard_approved": sum(r["guard_approved"] for r in rows),
            "guard_rejected": sum(r["guard_rejected"] for r in rows),
            "guard_precheck_rejected": sum(
                r["guard_precheck_rejected"] for r in rows),
            "guard_weakening_rejected": sum(
                r["guard_weakening_rejected"] for r in rows),
            "guard_quote_rejected": sum(
                r["guard_quote_rejected"] for r in rows),
            "guard_derivation_rejected": sum(
                r["guard_derivation_rejected"] for r in rows),
            "semantic_called": sum(
                1 for r in rows if r["semantic_called"]),
            "semantic_findings_kept": sum(
                r["semantic_findings_kept"] for r in rows),
            "semantic_passes_run": sum(
                r["semantic_passes_run"] for r in rows),
            "semantic_assertions_checked": sum(
                r["semantic_assertions_checked"] for r in rows),
            "semantic_assertions_expected": sum(
                r["semantic_assertions_expected"] for r in rows),
            "semantic_unverified_tests": sum(
                r["semantic_unverified_tests"] for r in rows),
            "semantic_trace_contradictions": sum(
                r["semantic_trace_contradictions"] for r in rows),
            "guard_reasoning_chars": sum(
                r["guard_reasoning_chars"] for r in rows),
            "baseline_failure_origins": {
                str(origin): sum(
                    1 for r in rows
                    if r.get("baseline_failure_origin") == origin)
                for origin in sorted({
                    r.get("baseline_failure_origin") for r in rows
                    if r.get("baseline_failure_origin")
                })
            },
            "audit_introduced_baseline_failures": sum(
                1 for r in rows if r.get("audit_introduced_baseline_failure")),
            "audit_changed_failing_tests": sum(
                len(r.get("audit_changed_failing_tests") or [])
                for r in rows),
            "revision_repair_called": sum(
                1 for r in rows if r["revision_repair_called"]),
            "revision_repair_recovered": sum(
                r["revision_repair_recovered"] for r in rows),
            "completeness_called": sum(
                1 for r in rows if r["completeness_called"]),
            "completeness_recovered": sum(
                r["completeness_recovered"] for r in rows),
            "revision_unaddressed_findings": sum(
                r["revision_unaddressed_findings"] for r in rows),
            "revision_unverified_findings": sum(
                r["revision_unverified_findings"] for r in rows),
            "wall_s": round(wall_s, 2),
            "mean_case_wall_s": round(
                sum(r["wall_s"] for r in rows) / len(rows), 2),
            "predicted_n": sum(r["predicted_n"] for r in rows),
            "prompt_n": sum(r["prompt_n"] for r in rows),
            "recovery_attempts": sum(r["recovery_attempts"] for r in rows),
            "failure_classes": {
                cls: sum(1 for r in rows if r["failure_class"] == cls)
                for cls in sorted({r["failure_class"] for r in rows
                                   if r["failure_class"]})
            },
        }
        seed_result["gpu_limiter"] = limiter.summary(wall_s, streams)
        if getattr(rt, "request_broker", None) is not None:
            seed_result["request_broker"] = rt.request_broker.summary()
        _write_summary(base)
        print("SEED_DONE", seed,
              json.dumps({**seed_result["summary"],
                          "gpu_limiter": seed_result["gpu_limiter"]}),
              flush=True)
    finally:
        cpu_pool.shutdown(wait=True)
        try:
            rt.stop()
        except Exception as exc:
            print("STOP_ERROR", exc, flush=True)


def main() -> int:
    seeds = [int(x.strip()) for x in os.environ.get(
        "BENCH_SEEDS", "0").split(",") if x.strip()]
    only = os.environ.get("BENCH_CASES", "").strip()
    cases = (dh._select_cases(dh.discover_cases(), only) if only
             else list(dh.discover_cases()))
    result = {
        "mode": "full_suite_decoupled_gpu_cpu",
        "settings": {
            "cases": [c["id"] for c in cases],
            "seeds": seeds,
            "thinking": "off",
            "resume": True,
            "reasoning_budget": 1600,
            "recovery": "static",
            "audit": os.environ.get("DESIGN_HELDOUT_TEST_AUDIT"),
            "audit_guard": os.environ.get(
                "DESIGN_HELDOUT_TEST_AUDIT_GUARD", "1"),
            "audit_semantic": os.environ.get(
                "DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC", "1"),
            "revision_completeness": os.environ.get(
                "DESIGN_HELDOUT_TEST_AUDIT_REVISION_COMPLETENESS", "1"),
            "guard_reasoning_budget": os.environ.get(
                "DESIGN_HELDOUT_TEST_AUDIT_GUARD_REASONING_BUDGET", "2048"),
            "semantic_reasoning_budget": os.environ.get(
                "DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC_REASONING_BUDGET",
                "2048"),
            "semantic_passes": os.environ.get(
                "DESIGN_HELDOUT_TEST_AUDIT_SEMANTIC_PASSES", "2"),
            "eval_fanout": int(os.environ.get("INVARIANT_EVAL_FANOUT", "2")),
            "cpu_workers": int(os.environ.get("BENCH_CPU_WORKERS", "2")),
            "workers": int(os.environ.get("BENCH_WORKERS", str(len(cases)))),
            "streams": int(os.environ.get("BENCH_STREAMS", "7")),
            "resume_checkpoint": RESUME_CHECKPOINT or None,
        },
        "out_dir": str(OUT_DIR),
        "runs": [],
    }
    for seed in seeds:
        run_seed(seed, cases, result)
    path = _write_summary(result)
    print("SUMMARY_PATH", path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
