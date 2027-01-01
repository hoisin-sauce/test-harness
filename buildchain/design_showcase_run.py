"""Launcher for a fresh design-protocol showcase run (through gpuq only).

Mirrors the e2e runner's environment, raises the wall budget so the design
stage cannot be cut off by execution, and runs one task with the design
protocol. Writes artifacts under buildchain/design_showcase/.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = Path(r"Z:\ivy-harness\research\.venv314\Scripts\python.exe")
OUT_DIR = ROOT / "buildchain" / "design_showcase"

TASK = os.environ.get("SHOWCASE_TASK", "ls3")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for k in ("HARNESS_MODEL", "HARNESS_PLE", "HARNESS_MODEL_POLICY",
              "HARNESS_CTX", "HARNESS_NP", "HARNESS_DRAFT_N", "HARNESS_MTP"):
        env.pop(k, None)
    env.update({
        "HARNESS_EXE": str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"),
        "HARNESS_PROFILE": "throughput",
        "HARNESS_KV_UNIFIED": "1",
        "HARNESS_MTP": "1",
        "HARNESS_DRAFT_N": "8",
        "HARNESS_CTX": "131072",
        "HARNESS_NP": "10",
        "HARNESS_CTK": "q8_0",
        "HARNESS_CTV": "q5_1",
        "HARNESS_BACKEND_SAMPLING": "0",
        "HARNESS_REQUEST_QUEUE": "1",
        "HARNESS_BLOCK_TABLE": "0",
        "HARNESS_LIVE_EVICT_PAGES": "0",
        "HARNESS_SKELETON": "auto",
        "HARNESS_REPAIR_PREFETCH": "0",
        "HARNESS_PARALLEL_REPAIR": "0",
        "HARNESS_MUTATION": "0",
        "HARNESS_FAIL_FAST_PHASE": "1",
        "HARNESS_MAX_WALL_S": os.environ.get("SHOWCASE_MAX_WALL_S", "2700"),
        "HARNESS_WARMUP": "0",
        "GGML_KVC_ATTN": "1",
    })
    out_json = OUT_DIR / f"{TASK}.design.json"
    cmd = [str(PY), str(ROOT / "tools" / "longscope_task.py"),
           "--task", TASK, "--mode", "agent", "--planner", "model",
           "--protocol", "design", "--out", str(out_json)]
    print("SHOWCASE_CMD", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(ROOT), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
