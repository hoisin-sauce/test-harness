"""Aggregate decode throughput sweep at context-length boundaries.

Creates one named base context per boundary (prefix tokens fixed once), forks
K branch contexts, and runs concurrent suffix completions via
/completion {context_id, suffix}.  Server config comes from AGG_* environment
variables; arms are K:draft:queue triples.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"

os.environ.setdefault("HARNESS_EXE", str(BUILDCHAIN / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
os.environ["HARNESS_PROFILE"] = "throughput"
os.environ["HARNESS_KV_UNIFIED"] = "1"
os.environ["HARNESS_MTP"] = "1"
os.environ["HARNESS_DRAFT_N"] = os.environ.get("AGG_DRAFT_MAX", "8")
os.environ["HARNESS_BACKEND_SAMPLING"] = "0"
os.environ["HARNESS_REQUEST_QUEUE"] = "0"  # broker toggled per arm
os.environ["HARNESS_CTX"] = os.environ.get("AGG_CTX", "262144")
os.environ["HARNESS_NP"] = os.environ.get("AGG_NP", "10")
os.environ["HARNESS_KV"] = os.environ.get("AGG_KV", "q8_0")
os.environ["HARNESS_CTK"] = os.environ.get("AGG_CTK", "q8_0")
os.environ["HARNESS_CTV"] = os.environ.get("AGG_CTV", "q5_1")
os.environ["GGML_KVC_ATTN"] = os.environ.get("AGG_KVC", "1")
os.environ["HARNESS_SERVER_ARGS"] = os.environ.get("AGG_SERVER_ARGS", "--ctx-checkpoints 0")
os.environ["LLAMA_RADIX_TAIL_CKPT"] = "0"
bt = os.environ.get("AGG_BT", "0")
os.environ["HARNESS_BLOCK_TABLE"] = "1" if bt == "1" else "0"
if bt == "1":
    os.environ["LLAMA_KV_BLOCK_TABLE"] = "1"
    os.environ["LLAMA_KV_BLOCK_TABLE_DEBUG"] = "0"
else:
    os.environ.pop("LLAMA_KV_BLOCK_TABLE", None)
    os.environ.pop("LLAMA_KV_BLOCK_TABLE_DEBUG", None)

sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402
from radix_prefix_bench import make_prefix  # noqa: E402


def parse_arms(text: str):
    arms = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        k = int(parts[0])
        draft = int(parts[1]) if len(parts) > 1 and parts[1] else 8
        queue = int(parts[2]) if len(parts) > 2 and parts[2] else 0
        arms.append({"k": k, "draft": draft, "queue": queue})
    return arms


def _call(port, path, body, timeout):
    def do():
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    broker = ta.request_broker_for(port)
    if broker is not None:
        return broker.submit(do)
    return do()


def ctx_create(port, cid, prompt, timeout=3600.0):
    t0 = time.time()
    d = _call(port, "/contexts", {"action": "create", "context_id": cid, "prompt": prompt, "radix": False}, timeout)
    return {"wall_s": round(time.time() - t0, 3), "json": d}


def ctx_fork(port, src, dst, timeout=600.0):
    t0 = time.time()
    d = _call(port, "/contexts", {"action": "fork", "from_context": src, "context_id": dst}, timeout)
    return {"wall_s": round(time.time() - t0, 3), "json": d}


def ctx_delete(port, cid, timeout=600.0):
    t0 = time.time()
    d = _call(port, "/contexts", {"action": "delete", "context_id": cid}, timeout)
    return {"wall_s": round(time.time() - t0, 3), "json": d}


def ctx_complete(port, cid, suffix, decode, draft_n, timeout=3600.0):
    t0 = time.time()
    body = {"context_id": cid, "suffix": suffix, "n_predict": decode,
            "temperature": 0.0, "top_k": 1, "stream": False,
            "speculative.n_max": draft_n}
    try:
        d = _call(port, "/completion", body, timeout)
        tm = d.get("timings") or {}
        return {"wall_s": round(time.time() - t0, 3),
                "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
                "predicted_n": tm.get("predicted_n"),
                "predicted_per_second": tm.get("predicted_per_second"),
                "draft_n": tm.get("draft_n"),
                "draft_n_accepted": tm.get("draft_n_accepted"),
                "error": None}
    except Exception as exc:
        return {"wall_s": round(time.time() - t0, 3), "prompt_n": None, "prompt_ms": None,
                "predicted_n": 0, "predicted_per_second": 0.0, "draft_n": 0,
                "draft_n_accepted": 0, "error": str(exc)[:240]}


def run_boundary(port, rt, prefix_tokens, arms, decode, reps, out_state, boundary_idx, requested_boundary):
    # make_prefix tokenizes at ~0.92 tokens per target-unit for long prompts;
    # divide by 0.925 so the actual prompt stays below the requested target.
    target = int(round(prefix_tokens / 0.925))
    prefix = make_prefix(target, f"agg-max-{boundary_idx}-{prefix_tokens}")
    results = {"boundary": requested_boundary, "actual_prefix_target": prefix_tokens,
               "target_prefix_tokens": target, "prefix_chars": len(prefix), "arms": []}
    base_id = f"agg_base_{boundary_idx}"
    create = ctx_create(port, base_id, prefix)
    cj = create["json"]
    ctim = cj.get("timings") or {}
    prime_prompt_n = cj.get("prompt_n", ctim.get("prompt_n"))
    results["prime"] = {
        "wall_s": create["wall_s"],
        "prompt_n": prime_prompt_n,
        "prompt_ms": ctim.get("prompt_ms"),
        "prompt_per_second": ctim.get("prompt_per_second"),
        "n_tokens": cj.get("n_tokens"),
        "error": cj.get("error"),
    }
    print("PRIME", json.dumps(results["prime"]), flush=True)

    branch_ids = []
    try:
        for rep in range(reps):
            for arm_idx, arm in enumerate(arms):
                k = arm["k"]
                draft = arm["draft"]
                queue = arm["queue"]
                # delete any previous branch contexts from the prior arm
                for cid in branch_ids:
                    ctx_delete(port, cid)
                branch_ids = []
                if k > rt.npar - 1:
                    continue
                t_fork = time.time()
                fork_ok = []
                for i in range(k):
                    cid = f"agg_{boundary_idx}_{rep}_{arm_idx}_{i}"
                    try:
                        f = ctx_fork(port, base_id, cid)
                        fj = f["json"]
                        fork_ok.append(bool(fj.get("shared_tokens", 0) > 0 or fj.get("n_tokens")))
                        branch_ids.append(cid)
                    except Exception as exc:
                        fork_ok.append(False)
                        print("FORK_ERROR", cid, str(exc)[:160], flush=True)
                        break
                fork_wall = time.time() - t_fork
                broker = None
                if queue:
                    broker = ta.RequestBroker(port, max_batch=k, window_ms=8.0)
                    ta.register_request_broker(port, broker)
                try:
                    t_gen = time.time()

                    def branch(i):
                        cid = branch_ids[i]
                        suffix = ("\n\nBRANCH " + str(i) + ":\nAgent " + str(i) +
                                  ": explain one benefit of shared cached prefixes.\n\n"
                                  "Reply with ONE short sentence. {")
                        return ctx_complete(port, cid, suffix, decode, draft)

                    with ThreadPoolExecutor(max_workers=k) as ex:
                        rows = list(ex.map(branch, range(k)))
                    gen_wall = time.time() - t_gen
                finally:
                    if broker is not None:
                        ta.unregister_request_broker(port)
                        broker.close()

                pred_ns = [r.get("predicted_n") or 0 for r in rows]
                dec_rates = [float(r.get("predicted_per_second") or 0.0) for r in rows]
                dec_ms = [float(r.get("predicted_n") or 0.0) / max(float(r.get("predicted_per_second") or 1.0), 1e-9) * 1000.0
                          for r in rows]
                dec_wall = max(dec_ms) / 1000.0 if dec_ms else 0.0
                arm_out = {
                    "rep": rep, "k": k, "draft_n": draft, "queue": queue, "decode": decode,
                    "fork_wall_s": round(fork_wall, 3), "fork_ok": fork_ok,
                    "gen_wall_s": round(gen_wall, 3), "total_wall_s": round(fork_wall + gen_wall, 3),
                    "prompt_n_sum": sum((r.get("prompt_n") or 0) for r in rows),
                    "predicted_n_sum": sum(pred_ns),
                    "mean_agent_decode_tok_s": round(sum(dec_rates) / len(dec_rates), 2) if dec_rates else None,
                    "aggregate_decode_tok_s": round(sum(pred_ns) / dec_wall, 2) if dec_wall > 0 else None,
                    "aggregate_wall_tok_s": round(sum(pred_ns) / gen_wall, 2) if gen_wall > 0 else None,
                    "draft_n_sum": sum((r.get("draft_n") or 0) for r in rows),
                    "draft_accepted_sum": sum((r.get("draft_n_accepted") or 0) for r in rows),
                    "queue_summary": broker.summary() if broker is not None else None,
                    "rows": rows,
                }
                results["arms"].append(arm_out)
                print("ARM", json.dumps({"boundary": requested_boundary, **{kk: arm_out[kk] for kk in
                      ("rep", "k", "draft_n", "queue", "gen_wall_s", "prompt_n_sum", "predicted_n_sum",
                       "mean_agent_decode_tok_s", "aggregate_decode_tok_s", "aggregate_wall_tok_s",
                       "draft_accepted_sum", "fork_wall_s")}}), flush=True)
                out_state["boundaries"][boundary_idx] = results
                out_state["path"].write_text(json.dumps(out_state["boundaries"], indent=2), encoding="utf-8")
    finally:
        for cid in branch_ids:
            try:
                ctx_delete(port, cid)
            except Exception:
                pass
        try:
            ctx_delete(port, base_id)
        except Exception:
            pass
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boundaries", default="8192")
    ap.add_argument("--arms", default="4:8:0,5:8:0,6:8:0,7:8:0,8:8:0")
    ap.add_argument("--decode", type=int, default=256)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--fit-ctx", action="store_true",
                    help="leave room in the configured ctx for K branches + decode tokens")
    ap.add_argument("--out", default="boundary_result.json")
    args = ap.parse_args()

    boundaries = [int(x) for x in args.boundaries.split(",") if x.strip()]
    arms = parse_arms(args.arms)
    np = int(os.environ["HARNESS_NP"])
    out_path = BUILDCHAIN / "agents_aggregate_probe" / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log = BUILDCHAIN / "agents_aggregate_probe" / ("server_" + out_path.stem)
    rt = ta.SharedRuntime.from_env(log=log)
    state = {"boundaries": [None] * len(boundaries), "path": out_path}
    try:
        rt.start()
        print("SERVER", json.dumps({"port": rt.port, "ctx": rt.ctx, "np": rt.npar,
                                    "exe": os.environ["HARNESS_EXE"], "kv": os.environ["HARNESS_KV"],
                                    "ctk": os.environ["HARNESS_CTK"], "ctv": os.environ["HARNESS_CTV"],
                                    "kvc": os.environ["GGML_KVC_ATTN"], "bt": bt,
                                    "server_args": os.environ["HARNESS_SERVER_ARGS"]}), flush=True)
        for idx, b in enumerate(boundaries):
            actual_target = b
            if args.fit_ctx:
                max_k = max(a["k"] for a in arms)
                room = max_k * (args.decode + 40) + 256
                actual_target = min(b, max(512, int(os.environ["HARNESS_CTX"]) - room))
            run_boundary(rt.port, rt, actual_target, arms, args.decode, args.reps, state, idx, b)
        out_path.write_text(json.dumps(state["boundaries"], indent=2), encoding="utf-8")
        print("WROTE", out_path, flush=True)
    finally:
        rt.stop()


if __name__ == "__main__":
    main()
