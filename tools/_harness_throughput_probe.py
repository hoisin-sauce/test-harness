"""Throughput-profile harness probe: warmup + shared parent prefill + slot forks.

Runs K=7 parallel branch requests sharing a ~9.8k-token harness executor prefix
against the recorded `buildchain/primed_harness_bench/results.json` baseline.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent.parent
PROFILE_MODE = sys.argv[2] if len(sys.argv) > 2 else "throughput"
if PROFILE_MODE == "off":
    os.environ.pop("HARNESS_PROFILE", None)
    os.environ["HARNESS_UB"] = "256"
    os.environ["HARNESS_B"] = "8192"
    os.environ["HARNESS_WARMUP"] = "0"
else:
    os.environ.setdefault("HARNESS_PROFILE", "throughput")
if len(sys.argv) > 3:
    os.environ["HARNESS_UB"] = str(sys.argv[3])
if len(sys.argv) > 4:
    os.environ["HARNESS_B"] = str(sys.argv[4])
os.environ.setdefault("HARNESS_EXE", str(ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"))
os.environ.setdefault("HARNESS_KV_UNIFIED", "1")
os.environ.setdefault("HARNESS_MTP", "1")
# prove _env() hygiene even if the caller shell has block-table debug enabled
os.environ["LLAMA_KV_BLOCK_TABLE"] = "1"
os.environ["LLAMA_KV_BLOCK_TABLE_DEBUG"] = "1"

sys.path.insert(0, str(ROOT / "tools"))
import bench_harness_primed as B  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
from radix_prefix_bench import run_branch  # noqa: E402


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    prefix, meta, td = B.build_harness_prefix()
    print("HARNESS CONTEXT", json.dumps({k: meta[k] for k in ("prefix_chars", "planned_phases")}), flush=True)
    log = ROOT / "buildchain" / "harness_throughput_probe" / "server"
    rt = ta.SharedRuntime.from_env(log=log)
    res = {"k": k, "profile_mode": PROFILE_MODE,
           "env": {"HARNESS_PROFILE": os.environ.get("HARNESS_PROFILE"),
                   "HARNESS_KV_UNIFIED": os.environ.get("HARNESS_KV_UNIFIED"),
                   "HARNESS_UB": os.environ.get("HARNESS_UB"),
                   "HARNESS_B": os.environ.get("HARNESS_B"),
                   "HARNESS_EXE": os.environ.get("HARNESS_EXE")}}
    try:
        t_start = time.time()
        rt.start()
        res["start_s"] = round(time.time() - t_start, 3)
        res["warmup"] = rt.warmup_result
        print("WARMUP", json.dumps(res["warmup"]), flush=True)

        salt = f"tput-{int(time.time() * 1000)}"
        arm_prefix = f"BENCH-ARM {salt}. " + prefix
        suffix = "Implement the assigned phase edits for this benchmark branch."
        basefile = f"harness_tput_{hashlib.sha256(arm_prefix.encode()).hexdigest()[:16]}.bin"
        slots = list(range(k))
        t0 = time.time()
        fan = ta.prime_base_for_slots(rt.port, 0, slots[1:], arm_prefix, basefile, use_fork=True)
        prime_s = time.time() - t0
        print("FAN", json.dumps({"mode": fan.get("mode"), "ok": fan.get("ok"),
                                 "prime_s": fan.get("prime", {}).get("prime_s"),
                                 "prompt_n": fan.get("prime", {}).get("prompt_n"),
                                 "fork": [f.get("ok") for f in fan.get("fork") or []],
                                 "fork_s": [f.get("elapsed_s") for f in fan.get("fork") or []]}), flush=True)
        with ThreadPoolExecutor(max_workers=k) as ex:
            rows = list(ex.map(lambda i: run_branch(rt.port, slots[i], arm_prefix,
                                                    f"{suffix} id={i}", 8), range(k)))
        total_s = time.time() - t0
        prompt_ns = [r.get("prompt_n") for r in rows if r.get("prompt_n") is not None]
        res.update({"fan": fan, "prime_wall_s": round(prime_s, 3),
                    "fan_total_wall_s": round(total_s, 3),
                    "prompt_n_sum": sum(prompt_ns) if prompt_ns else None,
                    "rows": rows})
        print("RESULT", json.dumps({kk: res[kk] for kk in
                                    ("prime_wall_s", "fan_total_wall_s", "prompt_n_sum")}), flush=True)
        try:
            (rt.slot_save_dir / basefile).unlink()
        except OSError:
            pass
        for slot in slots:
            try:
                ta.slot_action(rt.port, slot, "erase", "", timeout=60.0)
            except Exception:
                pass
        out = ROOT / "buildchain" / "harness_throughput_probe" / f"result_{PROFILE_MODE}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("WROTE", out, flush=True)
    finally:
        rt.stop()
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    main()
