"""Run the ls3 harness task end-to-end with the optimal throughput config."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
out_dir = ROOT / "buildchain" / "ls3_e2e_bench"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "ls3.json"
log_path = out_dir / "ls3.stdout.txt"
os.environ.update({
    "HARNESS_EXE": str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"),
    "HARNESS_PROFILE": "throughput",
    "HARNESS_KV_UNIFIED": "1",
    "HARNESS_CTK": "q8_0",
    "HARNESS_CTV": "q5_1",
    "GGML_KVC_ATTN": "1",
    "HARNESS_MTP": "1",
    "HARNESS_DRAFT_N": "6",
    "HARNESS_BACKEND_SAMPLING": "0",
    "HARNESS_REQUEST_QUEUE": "1",
    "HARNESS_BLOCK_TABLE": "0",
    "HARNESS_DETERMINISTIC_FIXERS": "1",
    "HARNESS_ERROR_ORIGIN_TURN": "1",
    "HARNESS_TYPECHECK": "mypy",
    "HARNESS_REQUIRE_TYPED": "1",
    "HARNESS_LRU_HIGH_WATER": "0.70",
    "HARNESS_LRU_LOW_WATER": "0.55",
    "LLAMA_CTX_CHECKPOINT_RAM_MAX": "8",
    "HARNESS_LIVE_EVICT_PAGES": "0",
    "HARNESS_SKELETON": "auto",
    "HARNESS_CTX": "131072",
    "HARNESS_NP": "10",
    "HARNESS_WARMUP": "0",
    "HARNESS_PARALLEL_REPAIR": "1",
    "HARNESS_REPAIR_PREFETCH": "fork",
})
# ls3 e2e defaults: fail fast on unresolved phases and leave headroom under the
# gpuq 1800 s timeout.  Callers may override either variable via the environment.
os.environ.setdefault("HARNESS_FAIL_FAST_PHASE", "1")
os.environ.setdefault("HARNESS_MAX_WALL_S", "1500")
sys.argv = ["longscope_task.py", "--task", "ls3", "--mode", "agent",
            "--planner", "model", "--protocol", "two-agent", "--out", str(out_path)]
import longscope_task
t0 = time.time()
buf = io.StringIO()
rc = 1
err = None
try:
    with contextlib.redirect_stdout(buf):
        rc = longscope_task.main()
except BaseException as exc:
    err = repr(exc)
    raise
finally:
    wall = round(time.time() - t0, 2)
    log_path.write_text(buf.getvalue(), encoding="utf-8")
    summary = {"rc": rc, "wall_s": wall, "error": err, "out": str(out_path)}
    if out_path.exists():
        try:
            d = json.loads(out_path.read_text(encoding="utf-8"))
            ta = d.get("two_agent") or {}
            summary.update({
                "ok": d.get("ok"), "outcome": d.get("outcome"),
                "elapsed_s": d.get("elapsed_s"), "plan_valid": d.get("plan_valid"),
                "visible": ((d.get("gates") or {}).get("visible") or {}).get("exit") if isinstance(d.get("gates"), dict) else None,
                "hidden": ((d.get("gates") or {}).get("hidden") or {}).get("exit") if isinstance(d.get("gates"), dict) else None,
                "agent_wall_s": (ta.get("timings") or {}).get("run_wall_s"),
                "phases": len(ta.get("phases") or []),
                "phase_waves": ta.get("phase_waves"),
                "request_queue": ta.get("request_queue"),
                "outcome_detail": d.get("outcome_detail"),
                "max_wall_exceeded": d.get("max_wall_exceeded"),
                "unresolved_phase": d.get("unresolved_phase_reason") or d.get("unresolved_phase"),
            })
        except Exception as exc:
            summary["summary_error"] = repr(exc)
    print("E2E", json.dumps(summary), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
