"""Interleaved benchmark of agent/server levers on a real code task (ls1).

Groups share server flags; within each group arms are run interleaved across
reps.  Prompt = EXECUTOR_SYS + harness build_common_context(ls1 phase 1),
legacy or skeleton mode; each agent gets a short unique branch suffix and
generates 512 tokens.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("HARNESS_EXE", str(ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"))


def build_code_prefix(context_mode: str) -> tuple[str, dict]:
    import longscope_task as lt
    import longscope_twoagent as ta
    task = copy.deepcopy(lt.load_task("ls1"))
    ws = ROOT.parent / "whack-26"
    planned = {"phases": task.get("phases") or []}
    ph = (task.get("phases") or [None])[0]
    spec = "\n".join(task.get("spec") or [])
    old = os.environ.get("HARNESS_SKELETON")
    os.environ["HARNESS_SKELETON"] = "1" if context_mode == "skeleton" else "0"
    t0 = time.time()
    try:
        common = ta.build_common_context(ws, task, spec, planned, phase=ph)
    finally:
        if old is None:
            os.environ.pop("HARNESS_SKELETON", None)
        else:
            os.environ["HARNESS_SKELETON"] = old
    prefix = ta.EXECUTOR_SYS.strip() + "\n\n" + common
    if ph:
        prefix += f"\n\nPHASE {ph.get('id')}: {ph.get('goal')}\n"
    return prefix, {"context_mode": context_mode, "context_chars": len(prefix),
                     "context_build_s": round(time.time() - t0, 3)}


def run_group(group: dict) -> list[dict]:
    import longscope_twoagent as ta
    os.environ["HARNESS_PROFILE"] = "throughput"
    os.environ["HARNESS_KV_UNIFIED"] = "1"
    os.environ["HARNESS_MTP"] = "1"
    os.environ["HARNESS_CTX"] = str(group.get("ctx", 262144))
    os.environ["HARNESS_NP"] = str(group.get("npar", 10))
    os.environ["HARNESS_REQUEST_QUEUE"] = "1" if group.get("queue", True) else "0"
    os.environ["HARNESS_BACKEND_SAMPLING"] = "1" if group.get("backend_sampling", False) else "0"
    os.environ["HARNESS_BLOCK_TABLE"] = "1" if group.get("block_table", False) else "0"
    os.environ["HARNESS_LIVE_EVICT_PAGES"] = str(group.get("live_evict_pages", 0))
    prefix, meta = build_code_prefix(group.get("context_mode", "legacy"))
    np = int(os.environ.get("HARNESS_NP", "10"))
    label = group["label"]
    log = ROOT / "buildchain" / "agents_code_bench" / f"server_{label}"
    rt = ta.SharedRuntime.from_env(log=log)
    results = []
    try:
        rt.start()
        warm = ta.prime_base_for_slots(rt.port, 0, [], prefix, f"code_warm_{label}.bin", use_fork=True)
        try:
            (rt.slot_save_dir / f"code_warm_{label}.bin").unlink()
        except OSError:
            pass
        ta.slot_action(rt.port, 0, "erase", "", timeout=60.0)
        warm_n = (warm.get("prime") or {}).get("prompt_n")
        for rep in range(int(group.get("reps", 1))):
            for arm in group["arms"]:
                for slot in range(np):
                    try:
                        ta.slot_action(rt.port, slot, "erase", "", timeout=60.0)
                    except Exception:
                        pass
                k = int(arm["agents"])
                draft = int(arm.get("draft_n", 8))
                decode = int(arm.get("decode", group.get("decode", 512)))
                slots = list(range(k))
                basefile = f"code_{label}_{rep}_{arm['label']}_{hashlib.sha256(prefix.encode()).hexdigest()[:10]}.bin"
                t_prime = time.time()
                fan = ta.prime_base_for_slots(rt.port, 0, slots[1:], prefix, basefile, use_fork=True)
                prime_wall = time.time() - t_prime
                t_gen = time.time()
                def branch(i):
                    prompt = prefix + f"\n\nBRANCH {i}: implement the phase edits for this branch. Return the JSON edit batch."
                    t0 = time.time()
                    res = ta._post(rt.port, prompt, decode, timeout=1800.0, slot=slots[i], draft_n=draft)
                    tm = res.get("timings") or {}
                    return {"slot": slots[i], "wall_s": round(time.time() - t0, 3),
                            "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
                            "predicted_n": tm.get("predicted_n"),
                            "predicted_per_second": tm.get("predicted_per_second"),
                            "draft_n": tm.get("draft_n"),
                            "draft_n_accepted": tm.get("draft_n_accepted")}
                with ThreadPoolExecutor(max_workers=k) as ex:
                    rows = list(ex.map(branch, range(k)))
                gen_wall = time.time() - t_gen
                pred_ns = [r.get("predicted_n") or 0 for r in rows]
                dec_rates = [float(r.get("predicted_per_second") or 0.0) for r in rows]
                dec_ms = [float(r.get("predicted_n") or 0.0) / max(float(r.get("predicted_per_second") or 1.0), 1e-9) * 1000.0 for r in rows]
                dec_wall = max(dec_ms) / 1000.0 if dec_ms else 0.0
                arm_out = {"group": label, "rep": rep, "arm": arm["label"],
                           "context_mode": meta["context_mode"], "context_chars": meta["context_chars"],
                           "context_build_s": meta["context_build_s"],
                           "agents": k, "draft_n": draft, "decode": decode,
                           "warmup_prompt_n": warm_n,
                           "prime_prompt_n": (fan.get("prime") or {}).get("prompt_n"),
                           "prime_wall_s": round(prime_wall, 3),
                           "gen_wall_s": round(gen_wall, 3),
                           "fork_mode": fan.get("mode"),
                           "fork_ok": [f.get("ok") for f in fan.get("fork") or []],
                           "prompt_n_sum": sum((r.get("prompt_n") or 0) for r in rows),
                           "predicted_n_sum": sum(pred_ns),
                           "mean_agent_decode_tok_s": round(sum(dec_rates) / len(dec_rates), 2) if dec_rates else None,
                           "aggregate_decode_tok_s": round(sum(pred_ns) / dec_wall, 2) if dec_wall > 0 else None,
                           "aggregate_wall_tok_s": round(sum(pred_ns) / gen_wall, 2) if gen_wall > 0 else None,
                           "draft_n_sum": sum((r.get("draft_n") or 0) for r in rows),
                           "draft_accepted_sum": sum((r.get("draft_n_accepted") or 0) for r in rows),
                           "request_queue": rt.request_broker.summary() if rt.request_broker is not None else None,
                           "rows": rows}
                results.append(arm_out)
                print("ARM", json.dumps({kk: arm_out[kk] for kk in
                                         ("group", "rep", "arm", "context_mode", "prime_prompt_n",
                                          "prime_wall_s", "gen_wall_s", "predicted_n_sum",
                                          "mean_agent_decode_tok_s", "aggregate_decode_tok_s",
                                          "aggregate_wall_tok_s", "draft_accepted_sum")}), flush=True)
                try:
                    (rt.slot_save_dir / basefile).unlink()
                except OSError:
                    pass
    finally:
        rt.stop()
    return results


def main():
    groups = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_name = sys.argv[2] if len(sys.argv) > 2 else "result.json"
    res = {"groups": []}
    for g in groups:
        res["groups"].append({"config": g, "arms": run_group(g)})
    out = ROOT / "buildchain" / "agents_code_bench" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
