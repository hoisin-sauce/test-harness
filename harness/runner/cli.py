"""Task-runner CLI entrypoint implementation (Phase 6)."""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from harness.compat import CallProxy

LEGACY_MODULE = "longscope_task"


def _sync_lt_globals() -> None:
    """Refresh module globals from tools/longscope_task (monkeypatch compat)."""
    legacy = sys.modules.get("longscope_task")
    if legacy is None:
        return
    g = globals()
    for k, v in vars(legacy).items():
        if k.startswith("__") or k == "_sync_lt_globals":
            continue
        g[k] = v


def main() -> int:
    _sync_lt_globals()
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--mode", choices=["red", "reference", "agent"], default="red")
    ap.add_argument("--out", default=None)
    ap.add_argument("--plan-file", default=None)
    ap.add_argument("--max-phases", type=int, default=None)
    ap.add_argument("--planner", choices=["scripted", "model"], default="scripted",
                    help="model = Qwen4 two-agent/design planner; scripted = task.json phases")
    ap.add_argument("--protocol", choices=["single", "two-agent", "design"], default="single")
    ap.add_argument("--no-oracle", dest="oracle", action="store_false", default=True)
    ap.add_argument("--oracle-strict", action="store_true",
                    help="deprecated compatibility flag; oracle/corpus failures always fail the outcome")
    ap.add_argument("--record-corpus", action="store_true",
                    help="maintenance: capture checked-in corpus.golden.json for the task corpus spec")
    ap.add_argument("--answers", default=None,
                    help="JSON file with answers to pending design clarification questions")
    ap.add_argument("--extra-context", action="append", default=[],
                    help="extra repo-relative file(s) to pack into the model's cached input")
    ap.add_argument("--planned-changes", default=None,
                    help="text/markdown file with the human's planned changes (injected into prompts)")
    ap.add_argument("--attempts", type=int, default=1,
                    help="run N independent attempts in fresh workspaces (parallel on a shared -np server)")
    ap.add_argument("--parallel", type=int, default=0,
                    help="concurrent attempts: 0/1 = one task at a time (default); "
                         ">1 opts into parallel attempts sharing the slot pool")
    args = ap.parse_args()
    if args.attempts < 1:
        args.attempts = 1
    if args.max_phases is not None and args.max_phases < 0:
        args.max_phases = 0
    t0 = time.time()

    global REPO, PY
    base_task = load_task(args.task)
    task_dir = TASKS / args.task
    base_task["_task_dir"] = str(task_dir.resolve())
    raw_repo = str(base_task.get("repo") or "").strip()
    if raw_repo:
        rp = Path(raw_repo)
        if not rp.is_absolute():
            cands = [ROOT / rp, ROOT.parent / rp]
            rp = next((c for c in cands if c.exists()), cands[0])
        REPO = rp.resolve()
        rpy = REPO / ".venv" / "Scripts" / "python.exe"
        PY = rpy if rpy.exists() else DEFAULT_PY
    else:
        REPO = DEFAULT_REPO
        PY = DEFAULT_PY
    # Legacy facades close over longscope_task globals; propagate the resolved
    # task repo/python so seeding/reference builds never use the default repo.
    try:
        _legacy_lt = sys.modules.get("longscope_task")
        if _legacy_lt is None:
            _main_mod = sys.modules.get("__main__")
            _mf = str(getattr(_main_mod, "__file__", "") or "")
            if Path(_mf).name == "longscope_task.py":
                _legacy_lt = _main_mod
        if _legacy_lt is not None:
            _legacy_lt.REPO = REPO
            _legacy_lt.PY = PY
            _legacy_lt._repo_root = str(REPO)
    except (AttributeError, TypeError):
        pass
    base_task["_repo_root"] = str(REPO)
    if base_task.get("relations"):
        base_task["relations"] = str((task_dir / base_task["relations"]).resolve())
    if base_task.get("corpus"):
        base_task["corpus"] = str((task_dir / base_task["corpus"]).resolve())
    if args.extra_context:
        extra = []
        for item in args.extra_context:
            for f in str(item).split(","):
                f = f.strip().replace("\\", "/")
                if f and f not in extra:
                    extra.append(f)
        base_task["extra_context"] = extra
    planned_text = read_planned_changes(args.planned_changes)
    if planned_text:
        base_task["planned_changes"] = planned_text
    elif args.planned_changes:
        try:
            missing = not Path(args.planned_changes).is_file()
        except OSError:
            missing = True
        if missing:
            print(f"warning: planned changes file not found: {args.planned_changes}",
                  file=sys.stderr, flush=True)
    # Generic per-task model/context selection (no task-id table):
    # HARNESS_MODEL_POLICY=auto estimates this task's prompt footprint and picks
    # the small low-VRAM profile at 65K when it fits, else the large 131K one.
    if (args.mode == "agent" and args.planner == "model"
            and os.environ.get("HARNESS_MODEL_POLICY", "").strip().lower()
            in ("auto", "1", "on", "true", "yes")):
        try:
            import model_policy
            _mp = model_policy.apply_policy(REPO, base_task)
            print("MODEL_POLICY " + json.dumps(_mp, sort_keys=True), flush=True)
        except Exception as _exc:
            print(f"MODEL_POLICY skipped: {_exc}", file=sys.stderr, flush=True)
    # Only visible tests may ever be quoted back to the executor; the hidden
    # tests are copied into tests/ at the final gate, so an allowlist is required.
    vis_src = task_dir / "visible"
    if base_task.get("visible") and vis_src.exists():
        vis_files = [p for p in sorted(vis_src.rglob("*.py")) if p.is_file()]
        vis_rels = [p.relative_to(vis_src).as_posix() for p in vis_files]
        VISIBLE_TESTS.update(_wg.map_test_names(vis_src.name, vis_rels).values())
    hid_src = task_dir / "hidden"
    if hid_src.exists():
        hid_files = [p for p in sorted(hid_src.rglob("*.py")) if p.is_file()]
        hid_rels = [p.relative_to(hid_src).as_posix() for p in hid_files]
        HIDDEN_TESTS.update(_wg.map_test_names(hid_src.name, hid_rels).values())

    oracle_base = None
    corpus_base = None
    _or = None
    if args.oracle and (base_task.get("relations") or base_task.get("corpus")):
        import oracle as _or
    if args.record_corpus:
        if not base_task.get("corpus"):
            print("task has no corpus spec to record")
            return 1
        if _or is None:
            import oracle as _or
        rec = _or.record_corpus(REPO, base_task["corpus"], py=PY)
        golden = Path(base_task["corpus"]).with_name("corpus.golden.json")
        golden.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps({"recorded": str(golden), "ok": rec.get("ok"),
                          "cases": len(rec.get("cases") or []),
                          "meta": rec.get("meta")}, indent=1))
        return 0 if rec.get("ok") else 1
    if args.oracle and base_task.get("relations"):
        ref_tree = None
        ref_root = None
        try:
            ref_tree, ref_root = build_reference_tree(
                task_dir, base_task, repo=REPO, py=PY)
            oracle_base = _or.prepare(
                REPO, base_task["relations"], reference_tree=ref_tree, py=PY,
                allow_error_delta=bool(base_task.get("oracle_allow_error_delta", False)))
        except Exception as exc:
            print(f"oracle reference validation failed: {exc}")
            return 1
        finally:
            if ref_root is not None:
                shutil.rmtree(ref_root, ignore_errors=True)
    if args.oracle and base_task.get("corpus"):
        corpus_base, corpus_err = _load_corpus_for_run(base_task["corpus"])
        if corpus_err:
            raise SystemExit(f"corpus error: {corpus_err}")
        if oracle_base is not None:
            oracle_base["corpus"] = corpus_base

    clarifications = None
    if args.protocol == "design":
        import design as _design
        stored = _dc.load_standard_answers(task=base_task, task_dir=task_dir)
        supplied = (_design.load_clarifications(args.answers)
                    if args.answers else [])
        merged = _dc._merge_lookup(stored, supplied) \
            if (stored or supplied) else []
        clarifications = merged or None
        if args.answers and merged:
            # Persist answers in the standard test-environment lookup file so
            # later runs read them without needing --answers again.
            _dc.persist_standard_answers(clarifications=merged,
                                         task=base_task, task_dir=task_dir)

    total = args.attempts
    can_share = (args.mode == "agent"
                 and args.protocol in ("two-agent", "design")
                 and (args.planner == "model"
                      or os.environ.get("HARNESS_ATTEMPT_PARENT_FORK", "0") == "1"))
    runtime = None
    if can_share and total > 1:
        import longscope_twoagent as _ta
        runtime = _ta.SharedRuntime.from_env(
            log=ROOT / "buildchain" / f"ls2a-{base_task['id']}-shared")
    # Default policy: one longscope task/attempt at a time, with all 8 slots
    # available to that attempt's internal fan-out (design subagents etc.).
    # Parallel attempts are opt-in via --parallel > 1.
    par = args.parallel if args.parallel > 1 else 1
    if not can_share:
        par = 1
    elif runtime is not None:
        par = min(par, runtime.max_workers)
    par = max(1, min(par, total))

    results: list[dict | None] = [None] * total
    attempt_sync = None
    if (runtime is not None and par > 1 and par >= total
            and os.environ.get("HARNESS_ATTEMPT_SYNC", "1") != "0"):
        import longscope_twoagent as _sync_ta
        attempt_sync = _sync_ta.AttemptPhaseSync(
            total, timeout=float(os.environ.get("HARNESS_ATTEMPT_SYNC_TIMEOUT", "600")))
    try:
        if runtime is not None:
            runtime.start()
        if par <= 1:
            for i in range(total):
                results[i] = _run_attempt(args, base_task, task_dir, planned_text,
                                          clarifications, oracle_base, corpus_base,
                                          i, total, runtime=runtime)
        else:
            with ThreadPoolExecutor(max_workers=par) as ex:
                futs = {}
                for i in range(total):
                    fut = ex.submit(_run_attempt, args, base_task, task_dir, planned_text,
                                    clarifications, oracle_base, corpus_base, i, total,
                                    runtime, attempt_sync)
                    futs[fut] = i
                for fut in as_completed(futs):
                    results[futs[fut]] = fut.result()
    finally:
        if runtime is not None:
            runtime.stop()

    final_results = [r for r in results if isinstance(r, dict)]
    if total == 1:
        res = final_results[0]
        text = json.dumps(res, indent=1)
        print(text)
        return 0 if res.get("ok") else 1

    import attempts as _attempts
    agg = _attempts.aggregate_attempts(final_results)
    batch = {
        "task": base_task["id"], "mode": args.mode,
        "attempts": total, "parallel": par,
        "runtime_np": getattr(runtime, "npar", None),
        "aggregate": agg,
        "results": [
            {"attempt": r.get("attempt", i + 1), "outcome": r.get("outcome"),
             "ok": r.get("ok"), "elapsed_s": r.get("elapsed_s"),
             "workspace": r.get("workspace"),
             "out": r.get("out")}
            for i, r in enumerate(final_results)
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    if attempt_sync is not None:
        batch["attempt_sync"] = attempt_sync.summary()
    text = json.dumps(batch, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if agg["passed"] > 0 else 1

# --- late-bound compatibility proxies (honour lt.* monkeypatches) ---
_main_impl = main
main = CallProxy('main', _main_impl, legacy_name=LEGACY_MODULE)
