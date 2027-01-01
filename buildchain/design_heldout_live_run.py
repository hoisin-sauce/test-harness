"""GPUQ launcher for a live held-out design benchmark run.

Starts the local llama-server through longscope_twoagent.SharedRuntime, runs
buildchain/design_heldout_bench.run_live against it, and always stops the
server. Run only inside gpuq:

  gpuq run --name design-heldout-live --cwd <whack-arch> -- \\
      python buildchain/design_heldout_live_run.py --only H2_discount_cents

Runtime profiles (override with CLI flags or the matching ``HARNESS_*`` env):
  throughput   unified KV pool, MTP draft depth 8, q8_0 KV cache, 131072 ctx
               (the default profile used for benchmark sweeps)
  custom       pass explicit --exe/--profile/--ctx/--np/--kv cache flags
               (unified KV defaults on; pass --kv-unified 0 to disable)

Executable discovery: ``--exe`` > ``HARNESS_EXE`` > local build candidates
under ``buildchain/`` > ``llama-server`` on PATH.  Nothing is inferred from a
hard-coded port constant: port and profile prefix are explicit flags/env.

Parallel case execution: ``--parallel`` / ``DESIGN_HELDOUT_PARALLEL`` defaults
to 7 streams for full sweeps (``--no-fail-fast``); streams are capped by the
server ``-np`` value and the KV context budget. Fail-fast runs force 1 stream.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
BUILDCHAIN = ROOT / "buildchain"
for _p in (str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PROFILES = ("throughput", "custom")


def _discover_exe() -> str:
    candidates = (
        BUILDCHAIN / "build-hip-kvc-opt" / "bin" / "llama-server.exe",
        BUILDCHAIN / "build-hip-kvc-opt" / "bin" / "llama-server",
        BUILDCHAIN / "build" / "bin" / "llama-server.exe",
        BUILDCHAIN / "build" / "bin" / "llama-server",
    )
    for path in candidates:
        if path.is_file():
            return str(path)
    found = shutil.which("llama-server") or shutil.which("llama-server.exe")
    return str(found or "")


def _pick(cli_value, env_key: str, default: str) -> str:
    if cli_value is not None and str(cli_value).strip() != "":
        return str(cli_value)
    env_value = os.environ.get(env_key)
    if env_value is not None and str(env_value).strip() != "":
        return str(env_value)
    return str(default)


def build_harness_env(args) -> dict[str, str]:
    """Resolve portable server/runtime configuration from CLI + env."""
    exe = _pick(args.exe, "HARNESS_EXE", "")
    if not exe:
        exe = _discover_exe()
    profile = _pick(args.profile, "HARNESS_PROFILE", "throughput")
    if profile not in PROFILES:
        raise ValueError(
            f"unknown profile {profile!r}; choose one of {list(PROFILES)}")
    throughput = profile == "throughput"
    env = {
        "HARNESS_PROFILE": profile,
        "HARNESS_KV_UNIFIED": _pick(
            args.kv_unified, "HARNESS_KV_UNIFIED", "1"),
        "HARNESS_MTP": _pick(args.mtp, "HARNESS_MTP",
                             "1" if throughput else "0"),
        "HARNESS_DRAFT_N": _pick(args.draft_n, "HARNESS_DRAFT_N",
                                 "8" if throughput else "0"),
        "HARNESS_CTX": _pick(args.ctx, "HARNESS_CTX",
                             "131072" if throughput else "32768"),
        "HARNESS_NP": _pick(args.np, "HARNESS_NP",
                            "10" if throughput else "4"),
        "HARNESS_KV": _pick(args.kv, "HARNESS_KV",
                            "q8_0" if throughput else "f16"),
        "HARNESS_CTK": _pick(args.ctk, "HARNESS_CTK",
                             "q8_0" if throughput else "f16"),
        "HARNESS_CTV": _pick(args.ctv, "HARNESS_CTV",
                             "q5_1" if throughput else "f16"),
        "HARNESS_BACKEND_SAMPLING": _pick(
            args.backend_sampling, "HARNESS_BACKEND_SAMPLING",
            "0" if throughput else "1"),
        "HARNESS_REQUEST_QUEUE": _pick(
            args.request_queue, "HARNESS_REQUEST_QUEUE", "1"),
        "HARNESS_BLOCK_TABLE": _pick(
            args.block_table, "HARNESS_BLOCK_TABLE", "0"),
        "HARNESS_LIVE_EVICT_PAGES": _pick(
            args.evict_pages, "HARNESS_LIVE_EVICT_PAGES", "0"),
        "HARNESS_WARMUP": _pick(args.warmup, "HARNESS_WARMUP", "0"),
        "GGML_KVC_ATTN": _pick(args.kvc_attn, "GGML_KVC_ATTN", "1"),
        "HARNESS_DESIGN_REASONING": _pick(
            args.design_reasoning, "HARNESS_DESIGN_REASONING", "1"),
        "HARNESS_DESIGN_REASONING_EXTRA": _pick(
            args.reasoning_extra, "HARNESS_DESIGN_REASONING_EXTRA", "16384"),
        "INVARIANT_THINKING": _pick(None, "INVARIANT_THINKING", "0"),
        "INVARIANT_RESUME": _pick(None, "INVARIANT_RESUME", "1"),
        "INVARIANT_REASONING_BUDGET": _pick(
            None, "INVARIANT_REASONING_BUDGET", "1600"),
        "HARNESS_DESIGN_FANOUT": _pick(
            args.fanout, "HARNESS_DESIGN_FANOUT", "1"),
        "DESIGN_HELDOUT_REPAIR_ROUNDS": _pick(
            args.repair_rounds, "DESIGN_HELDOUT_REPAIR_ROUNDS", "1"),
        "DESIGN_HELDOUT_TEST_AUDIT": (
            "1" if getattr(args, "test_audit", False) else
            _pick(None, "DESIGN_HELDOUT_TEST_AUDIT", "selective")),
        "DESIGN_HELDOUT_INVARIANT_FEATURES": _pick(
            getattr(args, "features", None),
            "DESIGN_HELDOUT_INVARIANT_FEATURES", "all"),
        "DESIGN_HELDOUT_INVARIANT_RECOVERY": _pick(
            getattr(args, "invariant_recovery", None),
            "DESIGN_HELDOUT_INVARIANT_RECOVERY", "none"),
        "DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS": _pick(
            getattr(args, "static_recovery_rounds", None),
            "DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS", "2"),
        "DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY": (
            "1" if getattr(args, "evaluate_exhausted_recovery", False)
            else _pick(None, "DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY", "0")),
    }
    if exe:
        env["HARNESS_EXE"] = exe
    return env


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--answers-dir", default=None)
    ap.add_argument("--mode", choices=("auto", "autonomous", "recovery"),
                    default="auto",
                    help="clarification scoring mode (default: auto)")
    ap.add_argument("--evaluation-mode", choices=("blind", "test_aware"),
                    default=os.environ.get(
                        "DESIGN_HELDOUT_EVALUATION_MODE", "blind"),
                    help="blind (default): no tests/gold/feedback to model; "
                         "test_aware: legacy diagnostic comparison")
    ap.add_argument("--no-fail-fast", action="store_true",
                    help="run every selected case even after an early failure "
                         "(full sweep); default stops at the first early abort")
    ap.add_argument("--parallel", type=int,
                    default=int(os.environ.get("DESIGN_HELDOUT_PARALLEL", "7")),
                    help="parallel cases (default 7; full sweep only; "
                         "fail-fast forces 1) (env DESIGN_HELDOUT_PARALLEL)")
    ap.add_argument("--test-audit", action="store_true",
                    help="run pre-freeze adversarial test audit/revision using "
                         "only public spec+contract+generated tests")
    ap.add_argument("--features", default=None,
                    help="comma list/all/none of blind invariant features: "
                         "prompt,card,obligations,conformance,sizing "
                         "(aliases fix1..fix5); env DESIGN_HELDOUT_INVARIANT_FEATURES")
    ap.add_argument("--invariant-recovery", choices=("none", "static"),
                    default=None,
                    help="blind static-diagnostic test recovery mode "
                         "(env DESIGN_HELDOUT_INVARIANT_RECOVERY)")
    ap.add_argument("--static-recovery-rounds", type=int, default=None,
                    help="max blind static recovery turns "
                         "(env DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS)")
    ap.add_argument("--evaluate-exhausted-recovery", action="store_true",
                    help="evaluate exhausted recovery artifacts for "
                         "diagnostics only (never counts as pass)")
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("HARNESS_LIVE_PORT", "8117")))
    ap.add_argument("--model", default=os.environ.get(
        "HARNESS_CHAT_MODEL", "local-model"))
    ap.add_argument("--exe", default=None, help="llama-server executable")
    ap.add_argument("--profile", default=None,
                    help=f"server profile {list(PROFILES)}; env HARNESS_PROFILE")
    ap.add_argument("--ctx", default=None)
    ap.add_argument("--np", default=None)
    ap.add_argument("--kv", default=None)
    ap.add_argument("--ctk", default=None)
    ap.add_argument("--ctv", default=None)
    ap.add_argument("--mtp", default=None)
    ap.add_argument("--draft-n", default=None)
    ap.add_argument("--kv-unified", default=None)
    ap.add_argument("--backend-sampling", default=None)
    ap.add_argument("--request-queue", default=None)
    ap.add_argument("--block-table", default=None)
    ap.add_argument("--evict-pages", default=None)
    ap.add_argument("--warmup", default=None)
    ap.add_argument("--kvc-attn", default=None)
    ap.add_argument("--design-reasoning", default=None)
    ap.add_argument("--reasoning-extra", default=None)
    ap.add_argument("--fanout", default=None)
    ap.add_argument("--repair-rounds", default=None)
    ap.add_argument("--min-mutation-score", type=float, default=None)
    ap.add_argument("--min-valid-mutants", type=int, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        env = build_harness_env(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    os.environ.update(env)
    if args.model:
        os.environ["HARNESS_CHAT_MODEL"] = args.model
    import design_heldout_bench as dh
    import longscope_twoagent as ta
    try:
        cases = dh._select_cases(dh.discover_cases(), args.only)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not cases:
        print("no held-out cases matched --only", file=sys.stderr)
        return 2
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_root = BUILDCHAIN / "design_heldout_runs" / f"live-{stamp}"
    run_root.mkdir(parents=True, exist_ok=True)
    log = run_root / "server"
    rt = ta.SharedRuntime.from_env(log=log, port=args.port)
    report = None
    try:
        print(f"START server port={args.port} profile={env['HARNESS_PROFILE']} "
              f"cases={[c['id'] for c in cases]} run_root={run_root}",
              flush=True)
        rt.start()
        requested_parallel = max(1, int(args.parallel))
        if not args.no_fail_fast and requested_parallel > 1:
            requested_parallel = 1
        stream_caps = dh.resolve_parallel_streams(
            requested_parallel, server_np=rt.npar, ctx=rt.ctx,
            unified_kv=os.environ.get("HARNESS_KV_UNIFIED", "1") != "0")
        parallel = stream_caps["effective"]
        print(f"SERVER started port={rt.port} np={rt.npar} "
              f"parallel={parallel} requested={stream_caps['requested']} "
              f"ctx_cap={stream_caps.get('context_cap')}", flush=True)
        if stream_caps.get("capped"):
            print("STREAM_CAP", json.dumps(stream_caps), flush=True)
        report = dh.run_live(
            cases, port=rt.port, model=args.model,
            answers_dir=args.answers_dir, run_root=run_root, mode=args.mode,
            evaluation_mode=args.evaluation_mode,
            min_mutation_score=(args.min_mutation_score
                                if args.min_mutation_score is not None
                                else dh.DEFAULT_MIN_MUTATION_SCORE),
            min_valid_mutants=(args.min_valid_mutants
                               if args.min_valid_mutants is not None
                               else dh.DEFAULT_MIN_VALID_MUTANTS),
            fail_fast=not args.no_fail_fast, parallel=parallel)
    finally:
        try:
            rt.stop()
        except Exception as exc:
            print(f"STOP error: {exc}", flush=True)
    out = Path(args.out) if args.out else (run_root / "report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report["summary"], indent=1), flush=True)
    for c in report["cases"]:
        print(f"{c['id']}: pass={c['pass']} status={c['planner_status']} "
              f"contract={c['contract']['ok']} invariants={c['invariants']['ok']} "
              f"execution={c['execution'].get('ok')} "
              f"score={c['execution'].get('mutation_score')} "
              f"strict={c['execution'].get('strict')}", flush=True)
    print("WROTE", out, flush=True)
    unexpected = report["summary"].get(
        "unexpected_failures", report["summary"]["failed"])
    return 0 if unexpected == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
