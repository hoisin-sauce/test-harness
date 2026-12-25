"""CPU probe: StageGate re-synchronizes parallel branches at each request stage.

Simulates 4 branches whose stage durations drift apart (50/150/250/350 ms) and
measures the per-stage start skew with and without the barrier.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402

STAGES = ["survey", "plan", "act", "tests"]
DUR = [0.05, 0.15, 0.25, 0.35]


def run_arm(use_gate: bool) -> dict:
    gate = ta.StageGate(4, timeout=5.0) if use_gate else None
    lock = threading.Lock()
    starts: dict[str, list[float]] = {s: [] for s in STAGES}
    t_all = time.time()

    def branch(i):
        for stage in STAGES:
            if gate is not None:
                gate.wait(stage)
            with lock:
                starts[stage].append(time.time())
            time.sleep(DUR[i])

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(branch, range(4)))
    wall = time.time() - t_all
    skew = {s: round(max(v) - min(v), 4) for s, v in starts.items()}
    return {"use_gate": use_gate, "wall_s": round(wall, 3),
            "start_skew_s": skew, "max_skew_s": max(skew.values()),
            "gate": gate.summary() if gate is not None else None}


def main():
    res = {"arms": [run_arm(False), run_arm(True)]}
    out = ROOT / "buildchain" / "harness_stage_group_probe" / "result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print("WROTE", out)


if __name__ == "__main__":
    main()
