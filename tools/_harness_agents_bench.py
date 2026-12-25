"""Benchmark full generation speed for 6/8/10 agents sharing one context.

Primes the harness executor prefix once into slot 0, forks the shared KV state
to the other agent slots, then runs K agents concurrently with unique short
suffixes and a full decode budget.  Reports prime/fork wall, generation wall,
aggregate predicted tokens/s, and per-agent prompt/decode timings.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HARNESS_EXE", str(ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"))
os.environ.setdefault("HARNESS_PROFILE", "throughput")
os.environ.setdefault("HARNESS_KV_UNIFIED", "1")
os.environ.setdefault("HARNESS_MTP", "1")
os.environ["HARNESS_CTX"] = os.environ.get("AGENT_CTX", "262144")
os.environ["HARNESS_NP"] = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("AGENT_NP", "10")
os.environ.setdefault("HARNESS_REQUEST_QUEUE", "1")

sys.path.insert(0, str(ROOT / "tools"))
import bench_harness_primed as B  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
from radix_prefix_bench import run_branch  # noqa: E402


def main():
    prefix, meta, _ = B.build_harness_prefix()
    decode = int(sys.argv[2]) if len(sys.argv) > 2 else int(os.environ.get("AGENT_DECODE", "64"))
    log = ROOT / "buildchain" / "harness_agents_bench" / "server"
    rt = ta.SharedRuntime.from_env(log=log)
    res = {"prefix_chars": len(prefix), "decode": decode, "npar": rt.npar,
           "arms": []}
    try:
        rt.start()
        # one untimed prime+erase warms the large-prefill path before K=6
        warm = ta.prime_base_for_slots(rt.port, 0, [], prefix, "agents_warm.bin", use_fork=True)
        try:
            (rt.slot_save_dir / "agents_warm.bin").unlink()
        except OSError:
            pass
        ta.slot_action(rt.port, 0, "erase", "", timeout=60.0)
        res["warmup_prime_prompt_n"] = (warm.get("prime") or {}).get("prompt_n")
        ks = tuple(int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("AGENT_KS", "6,8,10")).split(",") if x.strip())
        for k in ks:
            for slot in range(int(os.environ.get("AGENT_NP", "10"))):
                try:
                    ta.slot_action(rt.port, slot, "erase", "", timeout=60.0)
                except Exception:
                    pass
            basefile = f"agents_bench_{k}_{hashlib.sha256(prefix.encode()).hexdigest()[:12]}.bin"
            slots = list(range(k))
            t_prime = time.time()
            fan = ta.prime_base_for_slots(rt.port, 0, slots[1:], prefix, basefile, use_fork=True)
            prime_wall = time.time() - t_prime
            t_gen = time.time()
            with ThreadPoolExecutor(max_workers=k) as ex:
                rows = list(ex.map(
                    lambda i: run_branch(rt.port, slots[i], prefix,
                                         f"Agent {i}: explain one benefit of shared cached prefixes.", decode),
                    range(k)))
            gen_wall = time.time() - t_gen
            prompt_ns = [r.get("prompt_n") for r in rows if r.get("prompt_n") is not None]
            pred_ns = [r.get("predicted_n") for r in rows if r.get("predicted_n") is not None]
            prompt_ms = sum(float(r.get("prompt_ms") or 0.0) for r in rows)
            pred_ms = sum(float(r.get("predicted_n") or 0) / max(float(r.get("predicted_per_second") or 1.0), 1e-9)
                          for r in rows) * 1000.0
            arm = {"agents": k, "prime_wall_s": round(prime_wall, 3),
                   "gen_wall_s": round(gen_wall, 3),
                   "total_wall_s": round(prime_wall + gen_wall, 3),
                   "prime_prompt_n": (fan.get("prime") or {}).get("prompt_n"),
                   "fork_mode": fan.get("mode"),
                   "fork_ok": [f.get("ok") for f in fan.get("fork") or []],
                   "prompt_n_sum": sum(prompt_ns) if prompt_ns else None,
                   "predicted_n_sum": sum(pred_ns) if pred_ns else None,
                   "aggregate_predicted_tok_s": round(sum(pred_ns) / gen_wall, 2) if pred_ns and gen_wall > 0 else None,
                   "aggregate_prompt_tok_s": round(sum(prompt_ns) / gen_wall, 2) if prompt_ns and gen_wall > 0 else None,
                   "rows": rows}
            res["arms"].append(arm)
            print("ARM", json.dumps({kk: arm[kk] for kk in
                                     ("agents", "prime_wall_s", "gen_wall_s", "total_wall_s",
                                      "prime_prompt_n", "fork_mode", "prompt_n_sum",
                                      "predicted_n_sum", "aggregate_predicted_tok_s")}), flush=True)
            try:
                (rt.slot_save_dir / basefile).unlink()
            except OSError:
                pass
        out = ROOT / "buildchain" / "harness_agents_bench" / os.environ.get("AGENT_OUT", "result.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("WROTE", out, flush=True)
    finally:
        rt.stop()


if __name__ == "__main__":
    main()
