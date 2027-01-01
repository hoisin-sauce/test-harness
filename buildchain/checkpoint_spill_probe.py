"""Probe checkpoint disk spilling: keep the most recent N checkpoints in RAM.

Runs two llama-server arms with --ctx-checkpoints 24 --checkpoint-min-step 1024
and a ~21k-token prompt:
  * cap=0: spilling disabled (all checkpoints stay in RAM)
  * cap=8: keep 8 most recently used checkpoints in RAM, spill the rest to
    temporary files; verify partial fork, slot save and cleanup after erase.

Output: buildchain/checkpoint_spill_probe/result.json
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

OUT_DIR = ROOT / "buildchain" / "checkpoint_spill_probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "result.json"
RUNTIME_BASE = OUT_DIR / "runtime"
SPILL_BASE = OUT_DIR / "spill"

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
    "HARNESS_REQUEST_QUEUE": "0",
    "HARNESS_BLOCK_TABLE": "0",
    "HARNESS_LIVE_EVICT_PAGES": "0",
    "HARNESS_SKELETON": "auto",
    "HARNESS_CTX": "131072",
    "HARNESS_NP": "4",
    "HARNESS_WARMUP": "0",
    "HARNESS_SERVER_ARGS": "-lv 4 --ctx-checkpoints 24 --checkpoint-min-step 1024",
})

import longscope_twoagent as ta  # noqa: E402


_PS_SAMPLE = r"""
$pid_ = [int]$env:PROBE_PID
$p = Get-Process -Id $pid_ -ErrorAction SilentlyContinue
$out = @{
  ws_mb = if ($p) { [math]::Round($p.WorkingSet64/1MB,1) } else { $null }
  private_mb = if ($p) { [math]::Round($p.PrivateMemorySize64/1MB,1) } else { $null }
}
$out | ConvertTo-Json -Compress
"""


def ps_sample(pid: int, timeout: float = 30.0) -> dict:
    env = dict(os.environ)
    env["PROBE_PID"] = str(int(pid))
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", _PS_SAMPLE],
            capture_output=True, text=True, timeout=timeout, env=env)
        if r.returncode != 0 or not r.stdout.strip():
            return {"error": (r.stderr or r.stdout or "no output")[:200]}
        return json.loads(r.stdout.strip())
    except Exception as exc:
        return {"error": str(exc)[:200]}


def build_corpus(chars: int) -> str:
    parts = []
    for rel in ("tools/longscope_twoagent.py", "tools/longscope_task.py",
                "tools/oracle.py", "tools/design.py", "tools/integrity.py"):
        p = ROOT / rel
        if p.exists():
            parts.append(p.read_text(encoding="utf-8", errors="replace"))
    corpus = "\n\n".join(parts) or "def placeholder():\n    return 1\n"
    return (corpus * ((chars // max(1, len(corpus))) + 1))[:chars]


def pool_stats(port: int) -> dict:
    ci = ta.contexts_list(port)
    pool = ci.get("context_pool") or {}
    return {
        "ok": bool(ci.get("ok")),
        "kv_used_cells": pool.get("kv_used_cells"),
        "kv_capacity_cells": pool.get("kv_capacity_cells"),
        "checkpoint_ram_max": pool.get("checkpoint_ram_max"),
        "checkpoint_ram_resident": pool.get("checkpoint_ram_resident"),
        "checkpoint_spilled": pool.get("checkpoint_spilled"),
        "error": ci.get("error"),
    }


def spill_files(spill_dir: Path) -> list[dict]:
    if not spill_dir.exists():
        return []
    rows = []
    for p in sorted(spill_dir.glob("llama-ckpt-*.bin")):
        try:
            rows.append({"name": p.name, "bytes": p.stat().st_size})
        except OSError:
            pass
    return rows


def parse_log(log_path: Path) -> dict:
    created, spilled, failed, restored, appended = [], [], [], [], []
    if not log_path.exists():
        return {"created": created, "spilled": spilled, "failed_spill": failed,
                "restored": restored, "appended": appended}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "created context checkpoint" in line:
            m = re.search(r"created context checkpoint (\d+) of (\d+)"
                          r".*?n_tokens = (\d+).*?size = ([0-9.]+) MiB", line)
            if m:
                created.append({"index": int(m.group(1)), "of": int(m.group(2)),
                                "n_tokens": int(m.group(3)),
                                "size_mib": float(m.group(4))})
        elif "spilled context checkpoint" in line:
            m = re.search(r"n_tokens = (\d+), size = ([0-9.]+) MiB", line)
            spilled.append({"n_tokens": int(m.group(1)) if m else None,
                            "size_mib": float(m.group(2)) if m else None})
        elif "failed to spill context checkpoint" in line:
            failed.append(line.strip()[:240])
        elif "restored context checkpoint" in line:
            m = re.search(r"n_tokens = (\d+)", line)
            restored.append({"n_tokens": int(m.group(1)) if m else None})
        elif "appended" in line and "context checkpoint" in line:
            m = re.search(r"appended (\d+) context checkpoint\(s\) \(([0-9.]+) MiB\)", line)
            if m:
                appended.append({"count": int(m.group(1)),
                                 "size_mib": float(m.group(2))})
    return {"created": created, "spilled": spilled, "failed_spill": failed,
            "restored": restored, "appended": appended}


def run_arm(name: str, cap: int, prompt: str, test_partial_fork: bool) -> dict:
    spill_dir = SPILL_BASE / f"cap{cap}"
    if spill_dir.exists():
        shutil.rmtree(spill_dir, ignore_errors=True)
    spill_dir.mkdir(parents=True, exist_ok=True)
    os.environ["LLAMA_CTX_CHECKPOINT_RAM_MAX"] = str(cap)
    os.environ["LLAMA_CTX_CHECKPOINT_SPILL_DIR"] = str(spill_dir)
    log_base = RUNTIME_BASE / f"cap{cap}"
    log_file = log_base.with_name(log_base.name + "-exec.log")
    arm: dict = {"name": name, "cap": cap, "spill_dir": str(spill_dir)}
    rt = ta.SharedRuntime.from_env(log=log_base)
    rt.slot_save_dir = OUT_DIR / f"slots_cap{cap}"
    rt.slot_save_dir.mkdir(parents=True, exist_ok=True)
    try:
        rt.start()
        pid = int(rt.exec_proc.pid)
        arm["server_pid"] = pid
        arm["idle_ps"] = ps_sample(pid)
        t0 = time.time()
        reply = ta._post(rt.port, prompt, 4, timeout=900, slot=0)
        tm = reply.get("timings") or {}
        arm["prefill"] = {
            "wall_s": round(time.time() - t0, 3),
            "prompt_n": tm.get("prompt_n"),
            "cache_n": tm.get("cache_n"),
            "predicted_n": tm.get("predicted_n"),
            "error": reply.get("error"),
        }
        arm["after_prefill_ps"] = ps_sample(pid)
        arm["pool_after_prefill"] = pool_stats(rt.port)
        arm["files_after_prefill"] = spill_files(spill_dir)
        arm["log_after_prefill"] = parse_log(log_file)
        if test_partial_fork:
            # Partial fork to a boundary below the prompt end; the nearest
            # checkpoint may be spilled and must load back from disk.
            fork = ta.slot_fork(rt.port, 1, 0, n_tokens=8192, timeout=300)
            arm["partial_fork"] = fork
            arm["pool_after_fork"] = pool_stats(rt.port)
            tail = prompt[:36000] + "\n\nDIVERGENT TAIL: reply with one word.\n"
            t1 = time.time()
            reply2 = ta._post(rt.port, tail, 2, timeout=600, slot=1)
            tm2 = reply2.get("timings") or {}
            arm["fork_tail"] = {
                "wall_s": round(time.time() - t1, 3),
                "prompt_n": tm2.get("prompt_n"),
                "cache_n": tm2.get("cache_n"),
                "predicted_n": tm2.get("predicted_n"),
                "error": reply2.get("error"),
            }
            arm["pool_after_fork_tail"] = pool_stats(rt.port)
            arm["after_fork_tail_ps"] = ps_sample(pid)
            fn = "ckpt_spill_probe_slot0.bin"
            save = ta.slot_action(rt.port, 0, "save", fn, timeout=600)
            fp = rt.slot_save_dir / fn
            arm["save_slot"] = {
                "result": save,
                "file_bytes": fp.stat().st_size if fp.exists() else None,
            }
            try:
                fp.unlink()
            except OSError:
                pass
            arm["log_after_save"] = parse_log(log_file)
            # Erase both slots: their checkpoints should release spill files.
            erase = [ta.slot_action(rt.port, sid, "erase", "", timeout=60)
                     for sid in (0, 1)]
            arm["erase"] = erase
            time.sleep(0.5)
            arm["files_after_erase"] = spill_files(spill_dir)
            arm["pool_after_erase"] = pool_stats(rt.port)
        arm["final_log"] = parse_log(log_file)
        print(json.dumps({"arm": name, "cap": cap,
                          "prefill": arm["prefill"],
                          "after_prefill_ps": arm["after_prefill_ps"],
                          "pool_after_prefill": arm["pool_after_prefill"],
                          "spill_files": len(arm["files_after_prefill"]),
                          "spilled_events": len(arm["log_after_prefill"]["spilled"])},
                         default=str), flush=True)
    finally:
        try:
            rt.stop()
        except Exception as exc:
            arm["stop_error"] = str(exc)[:200]
    return arm


def main() -> int:
    result: dict = {
        "config": {k: v for k, v in sorted(os.environ.items())
                   if k.startswith(("HARNESS_", "LLAMA_CTX_CHECKPOINT_"))},
        "arms": [],
    }
    prompt = build_corpus(82000) + "\n\nCHECKPOINT SPILL PROBE TAIL\n"
    try:
        result["arms"].append(run_arm("cap0_no_spill", 0, prompt,
                                      test_partial_fork=False))
        result["arms"].append(run_arm("cap8_spill", 8, prompt,
                                      test_partial_fork=True))
    finally:
        OUT_PATH.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print("WROTE", OUT_PATH, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
