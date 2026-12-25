"""Verify design fan-out priming: one shared prefix prefill + slot forks.

Mirrors `design_prime_fn` in longscope_twoagent: prime the identical TEST_SYS +
d2_common chat prompt on the template slot, fork the free slots, then run the
parallel subagent chat requests with only a short group-specific tail.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["HARNESS_PROFILE"] = "throughput"
os.environ["HARNESS_EXE"] = str(ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe")
os.environ["HARNESS_KV_UNIFIED"] = "1"
os.environ["HARNESS_NP"] = "5"
os.environ["HARNESS_MTP"] = "1"

sys.path.insert(0, str(ROOT / "tools"))
import design as D  # noqa: E402
import longscope_twoagent as ta  # noqa: E402


def main():
    common = ("SPEC:\n" + "\n".join(
        f"Requirement R{i}: the cache must preserve key isolation, TTL expiry, prefix invalidation and deterministic ordering."
        for i in range(120)) + "\n\nAPI INDEX:\n" + "\n".join(
        f"module{i}.symbol_{j}(arg)" for i in range(20) for j in range(8)))
    log = ROOT / "buildchain" / "harness_design_prime_probe" / "server"
    rt = ta.SharedRuntime.from_env(log=log)
    res = {"slots": 5, "common_chars": len(common)}
    try:
        rt.start()
        t0 = time.time()
        reply = ta.chat_reasoning(rt.port, [{"role": "system", "content": D.TEST_SYS},
                                           {"role": "user", "content": common}],
                                  1, slot=0)
        res["prime"] = {"prompt_n": (reply.get("timings") or {}).get("prompt_n"),
                        "elapsed_s": round(time.time() - t0, 3)}
        forks = []
        for slot in range(1, 5):
            forks.append({"slot": slot, **ta.slot_fork(rt.port, slot, 0)})
        res["forks"] = forks
        res["fork_ok"] = all(f.get("ok") for f in forks)

        def worker(i):
            tail = f"\n\nREQUIREMENTS ASSIGNED TO THIS SUBAGENT (R{i}):\n[group {i}]\nEmit tests only for these requirements."
            r = ta.chat_reasoning(rt.port, [{"role": "system", "content": D.TEST_SYS},
                                           {"role": "user", "content": common + tail}],
                                  1, slot=i + 1)
            return {"slot": i + 1, "prompt_n": (r.get("timings") or {}).get("prompt_n"),
                    "predicted_n": (r.get("timings") or {}).get("predicted_n")}

        t1 = time.time()
        with ThreadPoolExecutor(max_workers=4) as ex:
            rows = list(ex.map(worker, range(4)))
        res["workers"] = rows
        res["workers_wall_s"] = round(time.time() - t1, 3)
        res["prompt_n_sum"] = sum((r.get("prompt_n") or 0) for r in rows)
        print("RESULT", json.dumps(res), flush=True)
        out = ROOT / "buildchain" / "harness_design_prime_probe" / "result.json"
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("WROTE", out, flush=True)
    finally:
        rt.stop()


if __name__ == "__main__":
    main()
