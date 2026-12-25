"""CPU probe: cross-attempt phase-wave and inner-stage synchronization.

Phase arm: 3 attempts with phase plans of 4/3/2 phases and different durations.
Stage arm: 2 attempts with differing branch counts per wave (attempt 0: 2,1;
attempt 1: 1,2) and differing survey/plan/act/tests durations.  Compares
stage-start skew without and with AttemptPhaseSync.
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

# differing phase counts and per-attempt phase durations
PLANS = {
    0: [0.04, 0.18, 0.07, 0.05],
    1: [0.12, 0.04, 0.15],
    2: [0.20, 0.03],
}
BRANCH_PLANS = {0: [2, 1], 1: [1, 2]}
STAGES = ("survey", "plan", "act", "tests")


def run_arm(use_sync: bool) -> dict:
    sync = ta.AttemptPhaseSync(len(PLANS), timeout=5.0) if use_sync else None
    lock = threading.Lock()
    starts: dict[str, dict[int, float]] = {}
    t_all = time.time()

    def attempt(i: int, durations: list[float]):
        try:
            for wave, dur in enumerate(durations):
                if sync is not None:
                    sync.wait(i, wave)
                with lock:
                    starts.setdefault(str(wave), {})[i] = time.time()
                time.sleep(dur)
        finally:
            if sync is not None:
                sync.done(i)

    with ThreadPoolExecutor(max_workers=len(PLANS)) as ex:
        list(ex.map(lambda kv: attempt(*kv), PLANS.items()))
    wall = time.time() - t_all
    skew = {}
    for wave, vals in starts.items():
        skew[wave] = round(max(vals.values()) - min(vals.values()), 4)
    return {"use_sync": use_sync, "wall_s": round(wall, 3),
            "active_attempts_per_wave": {w: sorted(v) for w, v in starts.items()},
            "start_skew_s": skew,
            "max_skew_s": max(skew.values()) if skew else 0.0,
            "sync": sync.summary() if sync is not None else None}


def run_stage_arm(use_sync: bool) -> dict:
    sync = ta.AttemptPhaseSync(len(BRANCH_PLANS), timeout=5.0) if use_sync else None
    lock = threading.Lock()
    starts: dict[str, dict[str, list[float]]] = {}
    t_all = time.time()

    def branch(attempt: int, bi: int, wave: int):
        for si, stage in enumerate(STAGES):
            if sync is not None:
                assert sync.stage_wait(attempt, wave, stage) is True
            with lock:
                starts.setdefault(str(wave), {}).setdefault(stage, []).append(time.time())
            # attempt 0 branch 1 is deliberately slow in survey to expose drift
            if attempt == 0 and bi == 1 and stage == "survey":
                dur = 0.12
            else:
                dur = 0.015 + 0.01 * ((attempt + bi + si) % 3)
            time.sleep(dur)

    def attempt(i: int, waves: list[int]):
        try:
            for wave, n in enumerate(waves):
                if sync is not None:
                    sync.begin_wave(i, wave, n)
                with ThreadPoolExecutor(max_workers=n) as ex:
                    list(ex.map(lambda b: branch(i, b, wave), range(n)))
        finally:
            if sync is not None:
                sync.done(i)

    with ThreadPoolExecutor(max_workers=len(BRANCH_PLANS)) as ex:
        list(ex.map(lambda kv: attempt(*kv), BRANCH_PLANS.items()))
    wall = time.time() - t_all
    skew = {}
    for wave, by_stage in starts.items():
        skew[wave] = {}
        for stage, vals in by_stage.items():
            skew[wave][stage] = round(max(vals) - min(vals), 4)
    max_skew = max((v for by_stage in skew.values() for v in by_stage.values()), default=0.0)
    return {"use_sync": use_sync, "wall_s": round(wall, 3),
            "branches_per_wave": {str(w): sum(BRANCH_PLANS[a][w] for a in BRANCH_PLANS
                                               if w < len(BRANCH_PLANS[a]))
                                  for w in range(2)},
            "stage_start_skew_s": skew,
            "max_skew_s": max_skew,
            "sync": sync.summary() if sync is not None else None}


def main():
    res = {"arms": [run_arm(False), run_arm(True)],
           "stage_arms": [run_stage_arm(False), run_stage_arm(True)]}
    out = ROOT / "buildchain" / "harness_attempt_sync_probe" / "result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print("WROTE", out)


if __name__ == "__main__":
    main()
