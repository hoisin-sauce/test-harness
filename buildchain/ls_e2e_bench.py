"""Run a longscope task end-to-end with the tuned harness config.

Usage:
    python buildchain/ls_e2e_bench.py <task-id>

Artifacts go to buildchain/<task-id>_e2e_bench/<task-id>.json + summary.json.
The wrapper refuses direct runs outside the local gpuq scheduler unless
HARNESS_ALLOW_DIRECT=1 is set, removes stale outputs before starting, streams
the log incrementally and writes summary.json atomically with provenance.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
TASK = sys.argv[1] if len(sys.argv) > 1 else "ls1"
out_dir = ROOT / "buildchain" / f"{TASK}_e2e_bench"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / f"{TASK}.json"
log_path = out_dir / f"{TASK}.stdout.txt"
summary_path = out_dir / "summary.json"

def _sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _provenance() -> dict:
    task_json = ROOT / "buildchain" / "longscope" / TASK / "task.json"
    tool_names = ("longscope_task.py", "longscope_twoagent.py", "oracle.py",
                  "outcome.py", "integrity.py", "workspace_guard.py",
                  "design.py", "mutation.py", "repo_index.py")
    env = {k: v for k, v in sorted(os.environ.items())
           if k.startswith("HARNESS_") or k.startswith("GGML_KVC")}
    exe = Path(os.environ.get("HARNESS_EXE", "")) if os.environ.get("HARNESS_EXE") else None
    return {
        "harness_version": "1.0",
        "task": TASK,
        "task_json_sha256": _sha256_file(task_json),
        "tools": {name: _sha256_file(TOOLS / name) for name in tool_names},
        "model_exe": str(exe) if exe else None,
        "model_exe_sha256": _sha256_file(exe) if exe else None,
        "env": env,
        "gpuq_job_id": os.environ.get("GPUQ_JOB_ID"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "started_ts": time.time(),
    }


# Remove stale outputs before starting so a crash can never leave an old success.
for stale in (out_path, summary_path, log_path):
    try:
        stale.unlink()
    except OSError:
        pass

if not os.environ.get("GPUQ_JOB_ID") and os.environ.get("HARNESS_ALLOW_DIRECT") != "1":
    msg = ("preflight error: run this wrapper through gpuq (GPUQ_JOB_ID is not set); "
           "set HARNESS_ALLOW_DIRECT=1 only for explicit non-GPU testing")
    print(msg, file=sys.stderr)
    raise SystemExit(2)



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
    "HARNESS_MUTATION": "0",
})
os.environ.setdefault("HARNESS_FAIL_FAST_PHASE", "1")
os.environ.setdefault("HARNESS_MAX_WALL_S", "1500")
sys.argv = ["longscope_task.py", "--task", TASK, "--mode", "agent",
            "--planner", "model", "--protocol", "two-agent", "--out", str(out_path)]
import longscope_task  # noqa: E402


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            try:
                stream.write(data)
                stream.flush()
            except Exception:
                pass
        return len(data)

    def flush(self):
        for stream in self.streams:
            try:
                stream.flush()
            except Exception:
                pass


t0 = time.time()
prov = _provenance()
buf = io.StringIO()
rc = 1
err = None
try:
    with open(log_path, "w", encoding="utf-8") as log_fh:
        with contextlib.redirect_stdout(_Tee(buf, log_fh)):
            rc = longscope_task.main()
except BaseException as exc:
    err = repr(exc)
    raise
finally:
    wall = round(time.time() - t0, 2)
    summary = {"task": TASK, "rc": rc, "wall_s": wall, "error": err,
               "out": str(out_path), "provenance": prov}
    if out_path.exists():
        try:
            d = json.loads(out_path.read_text(encoding="utf-8"))
            ta = d.get("two_agent") or {}
            summary.update({
                "ok": d.get("ok"), "outcome": d.get("outcome"),
                "mode_ok": d.get("mode_ok"),
                "schema_version": d.get("schema_version"),
                "harness_version": d.get("harness_version"),
                "elapsed_s": d.get("elapsed_s"),
                "plan_valid": d.get("plan_valid"),
                "visible": ((d.get("gates") or {}).get("visible") or {}).get("exit")
                if isinstance(d.get("gates"), dict) else None,
                "hidden": ((d.get("gates") or {}).get("hidden") or {}).get("exit")
                if isinstance(d.get("gates"), dict) else None,
                "gates_complete": (d.get("gates") or {}).get("complete")
                if isinstance(d.get("gates"), dict) else None,
                "agent_wall_s": (ta.get("timings") or {}).get("run_wall_s"),
                "phases": len(ta.get("phases") or []),
                "phase_waves": ta.get("phase_waves"),
                "request_queue": ta.get("request_queue"),
                "outcome_detail": d.get("outcome_detail"),
                "max_wall_exceeded": d.get("max_wall_exceeded"),
                "unresolved_phase": d.get("unresolved_phase_reason")
                or d.get("unresolved_phase"),
            })
        except Exception as exc:
            summary["summary_error"] = repr(exc)
    print("E2E", json.dumps(summary), flush=True)
    _atomic_write(summary_path, json.dumps(summary, indent=2))
