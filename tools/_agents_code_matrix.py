"""Interleaved matrix benchmark on real code tasks with a shared parent slot.

Per task the context is primed once into parent slot 9; every arm/rep forks
the clean parent into K branch slots, generates, then erases branch slots.
Queue on/off can be toggled per arm without restarting the server; block table
is a server group flag.  Arms are interleaved across reps.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("HARNESS_EXE", str(ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"))


def build_prefix(task_id: str, context_mode: str) -> tuple[str, dict]:
    import longscope_task as lt
    import longscope_twoagent as ta
    task = copy.deepcopy(lt.load_task(task_id))
    ws = ROOT.parent / "whack-26"
    planned = {"phases": task.get("phases") or []}
    ph = (task.get("phases") or [None])[0]
    spec = "\n".join(task.get("spec") or [])
    old = os.environ.get("HARNESS_SKELETON")
    if context_mode == "auto":
        os.environ["HARNESS_SKELETON"] = "auto"
    else:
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
    return prefix, {"task": task_id, "context_mode": context_mode,
                    "context_chars": len(prefix), "context_build_s": round(time.time() - t0, 3)}


def set_broker(rt, enabled: bool) -> None:
    import longscope_twoagent as ta
    if rt.request_broker is not None:
        ta.unregister_request_broker(rt.port)
        rt.request_broker.close()
        rt.request_broker = None
    if enabled:
        rt.request_broker = ta.register_request_broker(
            rt.port, ta.RequestBroker(rt.port, max_batch=rt.npar, window_ms=8.0))


def erase_slots(port, slots):
    import longscope_twoagent as ta
    for slot in slots:
        try:
            ta.slot_action(port, slot, "erase", "", timeout=60.0)
        except Exception:
            pass


def run_group(group: dict) -> list[dict]:
    import longscope_twoagent as ta
    os.environ["HARNESS_PROFILE"] = group.get("profile", "throughput")
    os.environ["HARNESS_KV_UNIFIED"] = "1" if group.get("kv_unified", True) else "0"
    if group.get("b") is not None:
        os.environ["HARNESS_B"] = str(group["b"])
    else:
        os.environ.pop("HARNESS_B", None)
    os.environ["HARNESS_MTP"] = "1"
    os.environ["HARNESS_CTX"] = str(group.get("ctx", 262144))
    os.environ["HARNESS_NP"] = str(group.get("npar", 10))
    os.environ["HARNESS_PARENT_SLOT"] = "9"
    os.environ["HARNESS_REQUEST_QUEUE"] = "0"  # managed per arm below
    os.environ["HARNESS_BACKEND_SAMPLING"] = "1" if group.get("backend_sampling", False) else "0"
    os.environ["HARNESS_BLOCK_TABLE"] = "1" if group.get("block_table", False) else "0"
    os.environ["HARNESS_LIVE_EVICT_PAGES"] = str(group.get("live_evict_pages", 0))
    label = group["label"]
    log = ROOT / "buildchain" / "agents_code_matrix" / f"server_{label}"
    rt = ta.SharedRuntime.from_env(log=log)
    results = []
    parent = 9
    try:
        rt.start()
        for task_id in group.get("tasks", ["ls1"]):
            prefix, meta = build_prefix(task_id, group.get("context_mode", "skeleton"))
            erase_slots(rt.port, list(range(9)))
            set_broker(rt, False)
            t0 = time.time()
            prime = ta._post(rt.port, prefix, 0, timeout=1800.0, slot=parent)
            prime_wall = time.time() - t0
            prime_n = (prime.get("timings") or {}).get("prompt_n")
            print("PRIME", json.dumps({"group": label, **meta, "prime_prompt_n": prime_n,
                                        "prime_wall_s": round(prime_wall, 3)}), flush=True)
            for rep in range(int(group.get("reps", 1))):
                for arm in group["arms"]:
                    k = int(arm["agents"])
                    draft = int(arm.get("draft_n", 8))
                    decode = int(arm.get("decode", 512))
                    set_broker(rt, bool(arm.get("queue", True)))
                    erase_slots(rt.port, list(range(k)))
                    t_fork = time.time()
                    fork_infos = [{"slot": s, **ta.slot_fork(rt.port, s, parent, timeout=600.0)}
                                  for s in range(k)]
                    fork_wall = time.time() - t_fork
                    t_gen = time.time()
                    def branch(i):
                        prompt = prefix + f"\n\nBRANCH {i}: implement the phase edits for this branch. Return the JSON edit batch."
                        t1 = time.time()
                        res = ta._post(rt.port, prompt, decode, timeout=1800.0, slot=i, draft_n=draft)
                        tm = res.get("timings") or {}
                        return {"slot": i, "wall_s": round(time.time() - t1, 3),
                                "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
                                "predicted_n": tm.get("predicted_n"),
                                "predicted_per_second": tm.get("predicted_per_second"),
                                "draft_n": tm.get("draft_n"),
                                "draft_n_accepted": tm.get("draft_n_accepted")}
                    with ThreadPoolExecutor(max_workers=k) as ex:
                        rows = list(ex.map(branch, range(k)))
                    gen_wall = time.time() - t_gen
                    erase_slots(rt.port, list(range(k)))
                    pred_ns = [r.get("predicted_n") or 0 for r in rows]
                    dec_rates = [float(r.get("predicted_per_second") or 0.0) for r in rows]
                    dec_ms = [float(r.get("predicted_n") or 0.0) / max(float(r.get("predicted_per_second") or 1.0), 1e-9) * 1000.0 for r in rows]
                    dec_wall = max(dec_ms) / 1000.0 if dec_ms else 0.0
                    arm_out = {"group": label, "task": task_id, "context_mode": meta["context_mode"],
                               "context_chars": meta["context_chars"], "rep": rep,
                               "arm": arm["label"], "agents": k, "draft_n": draft,
                               "decode": decode, "queue": bool(arm.get("queue", True)),
                               "block_table": bool(group.get("block_table", False)),
                               "backend_sampling": bool(group.get("backend_sampling", False)),
                               "prime_prompt_n": prime_n, "prime_wall_s": round(prime_wall, 3),
                               "fork_wall_s": round(fork_wall, 3),
                               "fork_ok": [f.get("ok") for f in fork_infos],
                               "gen_wall_s": round(gen_wall, 3),
                               "prompt_n_sum": sum((r.get("prompt_n") or 0) for r in rows),
                               "predicted_n_sum": sum(pred_ns),
                               "mean_agent_decode_tok_s": round(sum(dec_rates) / len(dec_rates), 2) if dec_rates else None,
                               "aggregate_decode_tok_s": round(sum(pred_ns) / dec_wall, 2) if dec_wall > 0 else None,
                               "aggregate_wall_tok_s": round(sum(pred_ns) / gen_wall, 2) if gen_wall > 0 else None,
                               "draft_n_sum": sum((r.get("draft_n") or 0) for r in rows),
                               "draft_accepted_sum": sum((r.get("draft_n_accepted") or 0) for r in rows),
                               "rows": rows}
                    results.append(arm_out)
                    print("ARM", json.dumps({kk: arm_out[kk] for kk in
                                             ("group", "task", "rep", "arm", "agents", "decode",
                                              "queue", "block_table", "prime_prompt_n", "fork_wall_s",
                                              "gen_wall_s", "predicted_n_sum",
                                              "mean_agent_decode_tok_s", "aggregate_decode_tok_s",
                                              "aggregate_wall_tok_s", "draft_accepted_sum")}), flush=True)
            erase_slots(rt.port, [parent])
        set_broker(rt, False)
    finally:
        rt.stop()
    return results


def main():
    groups = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_name = sys.argv[2] if len(sys.argv) > 2 else "result.json"
    res = {"groups": []}
    for g in groups:
        res["groups"].append({"config": g, "arms": run_group(g)})
    out = ROOT / "buildchain" / "agents_code_matrix" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
