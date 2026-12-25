"""Parallel-attempt parent prefill/fork probe.

Two concurrent attempts share one reserved parent slot; the first primes the
shared executor prefix, the second hits the runtime base cache, and both fork
into their own leased slots before prefilling only their short phase suffix.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["HARNESS_PROFILE"] = "throughput"
os.environ["HARNESS_EXE"] = str(ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe")
os.environ["HARNESS_KV_UNIFIED"] = "1"
os.environ["HARNESS_ATTEMPT_PARENT_FORK"] = "1"
os.environ["HARNESS_NP"] = "4"
os.environ["HARNESS_MTP"] = "1"

sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402


def main():
    common = ("You are working in a Python repository. The context below is the current source.\n"
              + "SOURCE:\n"
              + "\n".join(f"def symbol_{i}(x):\n    return x + {i}" for i in range(220))
              + "\n\nTASK:\nImplement the cache changes.\n")
    prime_prompt = (ta.EXECUTOR_SYS.strip() + "\n\n" + common).strip()
    log = ROOT / "buildchain" / "harness_attempt_fork_probe" / "server"
    rt = ta.SharedRuntime.from_env(log=log)
    res = {"parent_slot": rt.parent_slot, "max_workers": rt.max_workers,
           "pool_available": rt.pool.available, "common_chars": len(common)}
    try:
        rt.start()
        barrier = threading.Barrier(2)

        def attempt(i):
            lease = rt.pool.acquire()
            try:
                barrier.wait(timeout=30)
                fname = f"attempt_probe_{i}.bin"
                t0 = time.time()
                fan = rt.prime_and_fork_from_parent([lease.slot], prime_prompt, fname)
                fan_s = round(time.time() - t0, 3)
                prompt = prime_prompt + f"\n\nPHASE {i + 1}: edit phase {i + 1}\nSURVEY: what do you need? JSON:"
                t1 = time.time()
                reply = ta._post(rt.port, prompt, 1, slot=lease.slot)
                tail_s = round(time.time() - t1, 3)
                tim = reply.get("timings") or {}
                return {"attempt": i + 1, "slot": lease.slot, "fan_s": fan_s,
                        "mode": fan.get("mode"), "cache_hit": fan.get("cache_hit"),
                        "prime_prompt_n": (fan.get("prime") or {}).get("prompt_n"),
                        "tail_prompt_n": tim.get("prompt_n"), "tail_s": tail_s}
            finally:
                lease.release()

        t_all = time.time()
        with ThreadPoolExecutor(max_workers=2) as ex:
            rows = list(ex.map(attempt, range(2)))
        res["attempts"] = rows
        res["wall_s"] = round(time.time() - t_all, 3)
        res["prime_ns"] = [(r.get("prime_prompt_n") or 0) for r in rows]
        res["tail_ns"] = [(r.get("tail_prompt_n") or 0) for r in rows]
        res["cache_hits"] = sum(1 for r in rows if r.get("cache_hit"))
        print("RESULT", json.dumps(res), flush=True)
        out = ROOT / "buildchain" / "harness_attempt_fork_probe" / "result.json"
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("WROTE", out, flush=True)
    finally:
        rt.stop()


if __name__ == "__main__":
    main()
