"""Benchmark primed-base KV reuse on an actual harness implementation context.

Builds the same full context the ls3 executor receives: EXECUTOR_SYS + module
manifest + packed repository files + API index + TASK/spec + design plan, then
compares K branches with independent prefill (baseline) against one primed
slot state saved/restored into the other slots (primed), for K=2,4,7.

Run under gpuq:
    gpuq run --name harness-primed-bench --timeout 1200 -- python tools/bench_harness_primed.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
from radix_prefix_bench import KV_BYTES_PER_TOKEN, run_branch  # noqa: E402


def build_harness_prefix():
    """Return (prompt_prefix, metadata) matching longscope_twoagent's executor base."""
    runs = ROOT / "agent" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix="harness-ctx-bench-", dir=str(runs)))
    ws = td / "ws"
    shutil.copytree(lt.REPO, ws, ignore=shutil.ignore_patterns(*lt.EXCLUDE))
    task = lt.load_task("ls3")
    task_dir = lt.TASKS / "ls3"
    vis_src = task_dir / "visible"
    (ws / "tests").mkdir(exist_ok=True)
    for f in vis_src.glob("*.py"):
        shutil.copy2(f, ws / "tests" / f"test_ls_{vis_src.name}_{f.name}")
    task["visible_test_paths"] = [f"tests/test_ls_{vis_src.name}_{f.name}"
                                  for f in sorted(vis_src.glob("*.py"))]
    prefix = ta.pack(ws, ta.pack_list(task))
    manifest = ta.module_manifest(ws)
    api_idx = ta.api_index(ws, ta.pack_list(task))
    spec = "\n".join(task.get("spec", []))
    planned = {"phases": task.get("phases", []), "invariants": ["registry/adapter agreement"]}
    try:
        v5 = json.loads((ROOT / "results" / "ls3_design_v5.json").read_text(
            encoding="utf-8", errors="replace"))
        plan = (v5.get("two_agent") or {}).get("plan")
        if isinstance(plan, dict) and plan.get("phases"):
            planned = plan
    except Exception:
        pass
    common = (f"You are working in a Python repository. The context below is the current source.\n"
              f"{manifest}{prefix}\n{api_idx}\nTASK:\n{spec}\n\n{planned}")
    prompt_prefix = (ta.EXECUTOR_SYS.strip() + "\n\n" + common).strip()
    meta = {"task": "ls3", "prefix_chars": len(prompt_prefix),
            "packed_files": ta.pack_list(task),
            "pack_chars": len(prefix), "manifest_chars": len(manifest),
            "api_index_chars": len(api_idx), "planned_phases": len((planned or {}).get("phases") or []),
            "workspace": str(ws)}
    return prompt_prefix, meta, td


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--branches", default="2,4,7")
    ap.add_argument("--decode", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "buildchain" / "primed_harness_bench" / "results.json"))
    ap.add_argument("--log", default=str(ROOT / "buildchain" / "primed_harness_bench" / "server"))
    args = ap.parse_args(argv)
    ks = [int(x) for x in str(args.branches).split(",") if x.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prefix, meta, td = build_harness_prefix()
    print("HARNESS CONTEXT", json.dumps(meta), flush=True)
    rt = ta.SharedRuntime.from_env(log=Path(args.log))
    print(f"starting server ctx={rt.ctx} np={rt.npar}", flush=True)
    rt.start()
    results = []
    try:
        for k in ks:
            for arm in ("baseline", "primed"):
                salt = f"{arm}-{k}-{int(time.time() * 1000)}"
                # Put the arm salt at the START so no LCP can reuse a previous
                # arm's KV state (appending it at the end would let the primed
                # arm reuse the baseline arm's already-prefilled slots).
                arm_prefix = f"BENCH-ARM {salt}. " + prefix
                suffix_base = "Implement the assigned phase edits for this benchmark branch."
                t_all = time.time()
                prime_info = None
                restore_infos = []
                save_file_size = None
                if arm == "baseline":
                    from concurrent.futures import ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=k) as ex:
                        rows = list(ex.map(
                            lambda i: run_branch(rt.port, i, arm_prefix,
                                                 f"{suffix_base} id={i}", args.decode),
                            range(k)))
                else:
                    basefile = f"harness_base_{hashlib.sha256(arm_prefix.encode()).hexdigest()[:16]}.bin"
                    prime_info = ta.prime_base_slot(rt.port, 0, arm_prefix, basefile)
                    if prime_info.get("ok"):
                        for slot in range(1, k):
                            restore_infos.append({"slot": slot,
                                                  **ta.restore_base_slot(rt.port, slot, basefile)})
                    save_path = rt.slot_save_dir / basefile
                    if save_path.exists():
                        save_file_size = save_path.stat().st_size
                    from concurrent.futures import ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=k) as ex:
                        rows = list(ex.map(
                            lambda i: run_branch(rt.port, i, arm_prefix,
                                                 f"{suffix_base} id={i}", args.decode),
                            range(k)))
                    try:
                        save_path.unlink()
                    except OSError:
                        pass
                wall = time.time() - t_all
                prompt_ns = [r.get("prompt_n") for r in rows if r.get("prompt_n") is not None]
                prompt_ms = [float(r.get("prompt_ms") or 0.0) for r in rows]
                prefix_n = (int(prime_info.get("prompt_n") or 0)
                            if arm == "primed" and isinstance(prime_info, dict) else
                            (max(prompt_ns) if prompt_ns else 0))
                rec = {"arm": arm, "branches": k, "wall_s": round(wall, 3),
                       "prime": prime_info, "restores": restore_infos,
                       "slot_file_mb": round(save_file_size / (1024 * 1024), 2)
                       if save_file_size else None,
                       "rows": rows, "prefix_tokens_measured": prefix_n,
                       "prompt_n_sum": sum(prompt_ns) if prompt_ns else None,
                       "prompt_ms_sum": round(sum(prompt_ms), 2),
                       "estimated_prefix_kv_saved_mb": round(
                           max(0, k - 1) * prefix_n * KV_BYTES_PER_TOKEN / (1024 * 1024), 2)
                       if arm == "primed" and prefix_n else None}
                results.append(rec)
                if arm == "primed" and isinstance(prime_info, dict):
                    base_row = next((r for r in results if r["arm"] == "baseline"
                                     and r["branches"] == k), None)
                    base_n = (max((x.get("prompt_n") or 0 for x in (base_row or {}).get("rows") or []),
                                  default=0))
                    if base_n and prime_info.get("prompt_n") and \
                            prime_info["prompt_n"] < 0.9 * base_n:
                        print(f"WARNING: primed prompt_n {prime_info['prompt_n']} is much smaller "
                              f"than baseline {base_n}; LCP contamination?", flush=True)
                print(json.dumps({kk: rec[kk] for kk in
                                  ("arm", "branches", "wall_s", "prompt_n_sum",
                                   "prompt_ms_sum", "slot_file_mb", "prefix_tokens_measured")},
                                 default=str), flush=True)
        for k in ks:
            base = next((r for r in results if r["arm"] == "baseline" and r["branches"] == k), None)
            prim = next((r for r in results if r["arm"] == "primed" and r["branches"] == k), None)
            if not base or not prim or not (prim.get("prime") or {}).get("ok"):
                continue
            prime_s = float(prim["prime"].get("prime_s") or 0.0)
            branch_max = max((float(r.get("wall_s") or 0.0) for r in prim["rows"]), default=0.0)
            results.append({"arm": "radix", "branches": k, "projection": True,
                            "wall_s_projected": round(prime_s + branch_max, 3),
                            "baseline_wall_s": base["wall_s"], "primed_wall_s": prim["wall_s"],
                            "speedup_primed_vs_baseline": round(base["wall_s"] / prim["wall_s"], 2),
                            "prefix_tokens_measured": prim.get("prefix_tokens_measured"),
                            "estimated_prefix_kv_saved_mb": prim.get("estimated_prefix_kv_saved_mb"),
                            "suffix_prompt_tokens_est": [int(r["prompt_n"]) for r in prim["rows"]
                                                         if r.get("prompt_n") is not None]})
        out_path.write_text(json.dumps({"context": meta, "results": results}, indent=1),
                            encoding="utf-8")
        print(f"wrote {out_path}", flush=True)
        return 0
    finally:
        rt.stop()
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
