"""A/B probe: backend sampling (-bs) and coalescing request broker.

Runs 4 concurrent pinned-slot requests (shared prefix + unique tail, MTP on)
through SharedRuntime for each arm and records wall/token timings plus broker
batch statistics.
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
sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("HARNESS_EXE", str(ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"))


def run_arm(label: str, backend_sampling: bool, queue: bool) -> dict:
    os.environ["HARNESS_BACKEND_SAMPLING"] = "1" if backend_sampling else "0"
    os.environ["HARNESS_REQUEST_QUEUE"] = "1" if queue else "0"
    os.environ["HARNESS_REQUEST_QUEUE_WINDOW_MS"] = "8"
    os.environ["HARNESS_PROFILE"] = "throughput"
    os.environ["HARNESS_CTX"] = "32768"
    os.environ["HARNESS_NP"] = "4"
    os.environ["HARNESS_MTP"] = "1"
    os.environ["HARNESS_KV_UNIFIED"] = "1"
    os.environ["HARNESS_WARMUP"] = "0"
    import longscope_twoagent as ta
    log = ROOT / "buildchain" / "vram_request_queue_probe" / f"server_{label}"
    rt = ta.SharedRuntime.from_env(log=log)
    prefix = "BENCH-PREFIX " + "\n".join(
        f"Module {i:02d}: the shared prefix cache keeps this preamble in VRAM for all branch requests."
        for i in range(180)) + "\n\nTASK:\n"
    out = {"label": label, "backend_sampling": backend_sampling, "queue": queue}
    try:
        t_start = time.time()
        rt.start()
        out["start_s"] = round(time.time() - t_start, 3)
        barrier = threading.Barrier(4)
        def one(i):
            barrier.wait(timeout=30)
            prompt = prefix + f"\nBranch {i}: write one short sentence naming branch {i}."
            t0 = time.time()
            r = ta._post(rt.port, prompt, 32, timeout=300, slot=i)
            tim = r.get("timings") or {}
            return {"i": i, "wall_s": round(time.time() - t0, 3),
                    "prompt_n": tim.get("prompt_n"), "predicted_n": tim.get("predicted_n"),
                    "draft_n": tim.get("draft_n"), "draft_n_accepted": tim.get("draft_n_accepted"),
                    "predicted_per_second": tim.get("predicted_per_second"),
                    "content": (r.get("content") or "")[:80]}
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=4) as ex:
            rows = list(ex.map(one, range(4)))
        out["wall_s"] = round(time.time() - t0, 3)
        out["rows"] = rows
        out["predicted_n_sum"] = sum((r.get("predicted_n") or 0) for r in rows)
        out["draft_accepted_sum"] = sum((r.get("draft_n_accepted") or 0) for r in rows)
        out["broker"] = rt.request_broker.summary() if rt.request_broker is not None else None
        print(label, json.dumps({k: out[k] for k in ("wall_s", "predicted_n_sum", "draft_accepted_sum", "broker")}), flush=True)
    finally:
        rt.stop()
    return out


def main():
    arms = [
        run_arm("old", False, False),
        run_arm("bs_only", True, False),
        run_arm("queue_only", False, True),
        run_arm("bs_queue", True, True),
    ]
    res = {"arms": arms}
    out = ROOT / "buildchain" / "vram_request_queue_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
