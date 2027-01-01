"""Measure recurrent-state spill/restore latency via named-context parking.

Server: NP=2, LLAMA_CTX_SEQ_MAX=6, LLAMA_CTX_RS_ROWS=2 (hot parked rows=0).
Creates named contexts until one is parked, then attaches parked contexts and
parses the server log timings for seq_recurrent_spill/restore.

Output: buildchain/rs_spill_time_probe/result.json
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

OUT_DIR = ROOT / "buildchain" / "rs_spill_time_probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "result.json"
RUNTIME_BASE = OUT_DIR / "runtime"

os.environ.update({
    "HARNESS_EXE": str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"),
    "HARNESS_PROFILE": "throughput",
    "HARNESS_KV_UNIFIED": "1",
    "HARNESS_CTK": "q8_0",
    "HARNESS_CTV": "q5_1",
    "GGML_KVC_ATTN": "1",
    "HARNESS_MTP": "0",
    "HARNESS_BACKEND_SAMPLING": "0",
    "HARNESS_REQUEST_QUEUE": "0",
    "HARNESS_BLOCK_TABLE": "0",
    "HARNESS_SKELETON": "auto",
    "HARNESS_CTX": "32768",
    "HARNESS_NP": "2",
    "HARNESS_WARMUP": "0",
    "LLAMA_CTX_SEQ_MAX": "6",
    "LLAMA_CTX_RS_ROWS": "2",
    "HARNESS_SERVER_ARGS": "-lv 4 --ctx-checkpoints 0",
})

import longscope_twoagent as ta  # noqa: E402


def build_corpus(chars: int) -> str:
    parts = []
    for rel in ("tools/oracle.py", "tools/integrity.py", "tools/design.py"):
        p = ROOT / rel
        if p.exists():
            parts.append(p.read_text(encoding="utf-8", errors="replace"))
    corpus = "\n\n".join(parts) or "def placeholder():\n    return 1\n"
    return (corpus * ((chars // max(1, len(corpus))) + 1))[:chars]


def parse_log(log_path: Path) -> dict:
    spills, restores, other = [], [], []
    if not log_path.exists():
        return {"spills": spills, "restores": restores, "other": other}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"parked recurrent row spilled: seq=(\d+) resident=(\d+) hot=(\d+) elapsed_ms=([0-9.]+)", line)
        if m:
            spills.append({"seq": int(m.group(1)), "resident": int(m.group(2)),
                           "hot": int(m.group(3)), "elapsed_ms": float(m.group(4))})
            continue
        m = re.search(r"parked recurrent row restored: seq=(\d+) elapsed_ms=([0-9.]+)", line)
        if m:
            restores.append({"seq": int(m.group(1)), "elapsed_ms": float(m.group(2))})
            continue
        if "parked" in line or "recurrent" in line and "spill" in line:
            other.append(line.strip()[:200])
    return {"spills": spills, "restores": restores, "other": other}


def main() -> int:
    prompt_base = build_corpus(5000)
    log_base = RUNTIME_BASE / "rs_probe"
    log_path = log_base.with_name(log_base.name + "-exec.log")
    result: dict = {"arms": [], "notes": []}
    rt = ta.SharedRuntime.from_env(log=log_base)
    rt.slot_save_dir = OUT_DIR / "slots"
    rt.slot_save_dir.mkdir(parents=True, exist_ok=True)
    try:
        rt.start()
        result["server_pid"] = int(rt.exec_proc.pid)
        ctx_ids = []
        # Create NP+1 contexts: the 3rd parks the LRU context (and spills its RS row).
        for i in range(3):
            cid = f"c{i}"
            prompt = prompt_base + f"\n\nContext {i} unique tail.\n"
            t0 = time.time()
            r = ta._http_json(rt.port, "/contexts", {
                "action": "create", "context_id": cid, "prompt": prompt,
            }, timeout=600)
            result["arms"].append({
                "step": "create", "context_id": cid,
                "wall_s": round(time.time() - t0, 3),
                "prompt_n": r.get("prompt_n") if isinstance(r, dict) else None,
                "error": r.get("error") if isinstance(r, dict) else str(r)[:200],
            })
            ctx_ids.append(cid)
        result["log_after_create"] = parse_log(log_path)
        # Attach a parked context repeatedly by completing on the oldest context id.
        for i in range(4):
            cid = ctx_ids[i % len(ctx_ids)]
            t0 = time.time()
            r = ta._http_json(rt.port, "/completion", {
                "context_id": cid, "suffix": " Reply with one word.",
                "n_predict": 1, "temperature": 0.0, "stream": False,
            }, timeout=600)
            result["arms"].append({
                "step": "completion_context", "context_id": cid,
                "wall_s": round(time.time() - t0, 3),
                "predicted_n": (r.get("timings") or {}).get("predicted_n") if isinstance(r, dict) else None,
                "prompt_n": (r.get("timings") or {}).get("prompt_n") if isinstance(r, dict) else None,
                "error": r.get("error") if isinstance(r, dict) else str(r)[:200],
            })
        result["log_final"] = parse_log(log_path)
        # pool stats
        try:
            result["pool"] = (ta.contexts_list(rt.port).get("context_pool") or {})
        except Exception as exc:
            result["pool_error"] = str(exc)[:200]
        print(json.dumps({
            "arms": result["arms"],
            "spills": result["log_final"]["spills"],
            "restores": result["log_final"]["restores"],
            "pool": result.get("pool"),
        }, default=str), flush=True)
    finally:
        try:
            rt.stop()
        except Exception as exc:
            result["stop_error"] = str(exc)[:200]
        OUT_PATH.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print("WROTE", OUT_PATH, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
