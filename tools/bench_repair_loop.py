"""Targeted benchmark of the real final-repair path on saved workspaces.

Mimics longscope_task's pre-repair deterministic fixer + repair_once flow:
  * ls2 saved workspace (missing module exports; fixer should solve it)
  * unseen-ledger-budget-rollover saved workspace (logic bug; model repair)
Also supports running model repair on ls2 without the deterministic fixer to
measure raw model repair behaviour.

Usage: python tools/bench_repair_loop.py [--out PATH] [--dry]
Must run under gpuq unless --dry.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
os.environ.setdefault("HARNESS_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
os.environ.setdefault("HARNESS_CTX", "262144")
os.environ.setdefault("HARNESS_NP", "8")
os.environ.setdefault("HARNESS_KV_UNIFIED", "1")
os.environ.setdefault("HARNESS_MTP", "1")
os.environ.setdefault("HARNESS_BLOCK_TABLE", "1")
os.environ.setdefault("HARNESS_REQUEST_QUEUE", "0")
os.environ.setdefault("HARNESS_WARMUP", "0")

import longscope_twoagent as ta  # noqa: E402
import longscope_task as lt  # noqa: E402
import oracle as _oracle  # noqa: E402
import replay_workspace as rw  # noqa: E402

LS2_WS = ROOT / "agent" / "runs" / "lsls2-20261222-065041"
UNSEEN_WS = ROOT / "agent" / "runs" / "lsunseen-ledger-budget-rollover-20261222-082404"


def _copy_ws(src: Path, tag: str) -> Path:
    root = Path(tempfile.mkdtemp(prefix=f"repair-bench-{tag}-",
                                 dir=str(ROOT / "agent" / "runs")))
    ws = root / "ws"
    shutil.copytree(src, ws, ignore=shutil.ignore_patterns(
        "__pycache__", ".pytest_cache", ".gate-*", "*.pyc"))
    return ws


def _setup(tid: str) -> tuple[dict, Path, dict | None]:
    lt.VISIBLE_TESTS.clear()
    lt.HIDDEN_TESTS.clear()
    task, task_dir = rw._setup_task(tid)
    oracle_base = None
    if task.get("relations"):
        ref_tree, ref_root = lt.build_reference_tree(task_dir, task)
        try:
            oracle_base = _oracle.prepare(
                lt.REPO, task["relations"], reference_tree=ref_tree, py=lt.PY,
                allow_error_delta=bool(task.get("oracle_allow_error_delta", False)))
        finally:
            if ref_root is not None:
                shutil.rmtree(ref_root, ignore_errors=True)
    return task, task_dir, oracle_base


def _gates(ws: Path, task: dict) -> dict:
    """Phase-gate targets wrapped in the visible/hidden shape used by repair."""
    pg = lt.run_phase_gate(ws, lt._phase_gate_targets(ws, task))
    return {"visible": pg, "hidden": {"exit": 0, "tail": []}}


def _oracle_eval(ws: Path, oracle: dict | None) -> dict | None:
    if oracle is None:
        return None
    return _oracle.evaluate(ws, oracle, py=lt.PY, allow_unimplemented=False)


def _build_fix_text(ws: Path, gates: dict, final_oracle: dict | None,
                    oracle: dict | None) -> str:
    fix_text = ""
    for k in ("visible", "hidden"):
        gk = gates.get(k) or {}
        fix_text += "\n".join(str(x) for x in (gk.get("tail") or [])) + "\n"
        if gk.get("failed_test_src"):
            fix_text += str(gk.get("failed_test_src")) + "\n"
    if final_oracle is not None:
        fv = final_oracle.get("verdict") or {}
        fix_text += json.dumps(fv, default=str)
        fix_text += ta.oracle_relation_api_hint(ws, oracle, fv)
    return fix_text


def _build_repair_hint(ws: Path, gates: dict, final_oracle: dict | None,
                       oracle: dict | None) -> str:
    hint = lt.hidden_failure_summary(gates.get("hidden"))
    if (gates.get("visible") or {}).get("exit", 0) != 0:
        hint += lt.failing_test_source(ws, gates["visible"].get("tail") or [],
                                       allow_repo_tests=True)
        # include the failing assertion/tail lines too
        hint += "\nFAILING GATE TAIL:\n" + "\n".join(
            str(x) for x in (gates["visible"].get("tail") or [])[-8:])
    if final_oracle is not None and not final_oracle["verdict"].get("ok", True):
        v = final_oracle["verdict"]
        rel = [f"- invariant {f['id']} failed: {f.get('evidence', '')}"
               for f in v.get("invariant_failures") or []]
        rel += [f"- delta {f['id']} failed: {f.get('evidence', '')}"
                for f in v.get("delta_failures") or []]
        if rel:
            hint += "\n\nPRODUCTION RELATIONS (metamorphic oracle):\n" + "\n".join(rel)
        hint += lt.oracle_failed_relation_sources(oracle, v)
        hint += ta.oracle_relation_api_hint(ws, oracle, v)
    return hint


def _run_scenario(name: str, tid: str, src_ws: Path, *, skip_deterministic: bool,
                  dry: bool, timeout: int) -> dict:
    ws = _copy_ws(src_ws, name)
    root = ws.parent
    try:
        task, _task_dir, oracle_base = _setup(tid)
        t0 = time.time()
        gates = _gates(ws, task)
        final_oracle = _oracle_eval(ws, oracle_base)
        out: dict = {
            "task": tid, "name": name, "dry": dry,
            "pre_gate_exit": (gates.get("visible") or {}).get("exit"),
            "pre_oracle_ok": None if final_oracle is None else final_oracle["verdict"].get("ok"),
            "deterministic_fixed": [],
            "deterministic_pass_after": None,
        }
        if not skip_deterministic:
            fix_text = _build_fix_text(ws, gates, final_oracle, oracle_base)
            fixed = (list(ta.fix_missing_local_imports(ws, fix_text) or [])
                     + list(ta.fix_missing_module_exports(ws, fix_text) or []))
            out["deterministic_fixed"] = fixed
            if fixed:
                gates = _gates(ws, task)
                final_oracle = _oracle_eval(ws, oracle_base)
                out["deterministic_pass_after"] = {
                    "gate_exit": (gates.get("visible") or {}).get("exit"),
                    "oracle_ok": None if final_oracle is None else final_oracle["verdict"].get("ok"),
                }
        gate_failed = ((gates.get("visible") or {}).get("exit", 0) != 0)
        oracle_failed = bool(final_oracle is not None
                             and not final_oracle["verdict"].get("ok", True))
        hint = _build_repair_hint(ws, gates, final_oracle, oracle_base)
        out["hint_chars"] = len(hint)
        out["hint_head"] = hint[:400]
        out["needs_repair"] = bool(gate_failed or oracle_failed)
        if dry:
            out["wall_s"] = round(time.time() - t0, 2)
            return out
        if not out["needs_repair"]:
            out["wall_s"] = round(time.time() - t0, 2)
            out["repair"] = None
            out["post_gate_exit"] = (gates.get("visible") or {}).get("exit")
            out["post_oracle_ok"] = None if final_oracle is None else final_oracle["verdict"].get("ok")
            out["success"] = True
            return out
        log = ROOT / "buildchain" / f"repair-bench-{name}"
        t_rep = time.time()
        try:
            rep = ta.repair_once(
                ws, task, log, hint,
                gate=lambda w: lt.run_phase_gate(w, lt._phase_gate_targets(w, task)),
                n_act=2500, runtime=None)
            out["repair"] = rep
        except Exception as exc:
            out["repair_error"] = repr(exc)
        out["repair_wall_s"] = round(time.time() - t_rep, 2)
        # post repair: full phase targets + oracle
        post_gates = _gates(ws, task)
        post_oracle = _oracle_eval(ws, oracle_base)
        out["post_gate_exit"] = (post_gates.get("visible") or {}).get("exit")
        out["post_oracle_ok"] = None if post_oracle is None else post_oracle["verdict"].get("ok")
        out["post_gate_tail"] = ((post_gates.get("visible") or {}).get("tail") or [])[-6:]
        out["success"] = bool(out["post_gate_exit"] == 0
                              and (post_oracle is None or post_oracle["verdict"].get("ok", True)))
        out["wall_s"] = round(time.time() - t0, 2)
        return out
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "buildchain" / "repair_loop_bench.json"))
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if not args.dry and not os.environ.get("GPUQ_JOB_ID"):
        print("run through gpuq (or pass --dry)", file=sys.stderr)
        return 2
    results: dict = {"scenarios": {}}
    # ls2: with deterministic fixer (real harness path)
    results["scenarios"]["ls2_with_fixer"] = _run_scenario(
        "ls2-fixer", "ls2", LS2_WS, skip_deterministic=False, dry=args.dry, timeout=1800)
    # ls2: model repair only (skip deterministic fixer)
    if not args.dry:
        results["scenarios"]["ls2_model_only"] = _run_scenario(
            "ls2-model", "ls2", LS2_WS, skip_deterministic=True, dry=args.dry, timeout=1800)
    # unseen rollover: deterministic fixer + model repair
    results["scenarios"]["unseen_with_fixer"] = _run_scenario(
        "unseen-fixer", "unseen-ledger-budget-rollover", UNSEEN_WS,
        skip_deterministic=False, dry=args.dry, timeout=1800)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
