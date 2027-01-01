"""Measure VRAM, unified-KV fullness and checkpoint storage for concurrency headroom.

Runs one llama-server with the carried-over e2e kernel config and a representative
~22k-token prompt (built from harness source), then records:
  * process/adapter VRAM via Windows GPU performance counters
  * /contexts context_pool kv_used_cells / kv_capacity_cells and /slots state
  * sequential 1/2/3 resident slots, slot save/erase, fork sharing
  * concurrent 2/3/4 requests through the coalescing RequestBroker
  * context-checkpoint creation sizes from trace logging (host RAM) and the
    checkpoint appendix written when a slot is saved to disk

Output: buildchain/vram_kv_headroom_probe/result.json
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

OUT_DIR = ROOT / "buildchain" / "vram_kv_headroom_probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "result.json"
LOG_BASE = OUT_DIR / "runtime"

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
    "HARNESS_LIVE_EVICT_PAGES": "0",
    "HARNESS_SKELETON": "auto",
    "HARNESS_CTX": "131072",
    "HARNESS_NP": "10",
    "HARNESS_WARMUP": "0",
    # Trace logging emits "created context checkpoint ... size = X MiB".
    "HARNESS_SERVER_ARGS": "-lv 4",
})

import longscope_twoagent as ta  # noqa: E402


_PS_SAMPLE = r"""
$pid_ = [int]$env:PROBE_PID
$p = Get-Process -Id $pid_ -ErrorAction SilentlyContinue
$proc = @()
try { $proc = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples | Where-Object { $_.InstanceName -like "pid_${pid_}_*" } | ForEach-Object { [int64]$_.CookedValue } } catch {}
$shared = @()
try { $shared = (Get-Counter '\GPU Process Memory(*)\Shared Usage' -ErrorAction Stop).CounterSamples | Where-Object { $_.InstanceName -like "pid_${pid_}_*" } | ForEach-Object { [int64]$_.CookedValue } } catch {}
$adapter = @()
try { $adapter = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples | Where-Object { $_.InstanceName -like 'luid_*' } | ForEach-Object { [int64]$_.CookedValue } } catch {}
$ashared = @()
try { $ashared = (Get-Counter '\GPU Adapter Memory(*)\Shared Usage' -ErrorAction Stop).CounterSamples | Where-Object { $_.InstanceName -like 'luid_*' } | ForEach-Object { [int64]$_.CookedValue } } catch {}
$out = @{
  ws_mb = if ($p) { [math]::Round($p.WorkingSet64/1MB,1) } else { $null }
  private_mb = if ($p) { [math]::Round($p.PrivateMemorySize64/1MB,1) } else { $null }
  proc_dedicated_mb = [math]::Round((($proc | Measure-Object -Sum).Sum)/1MB,1)
  proc_shared_mb = [math]::Round((($shared | Measure-Object -Sum).Sum)/1MB,1)
  adapter_dedicated_mb = [math]::Round((($adapter | Measure-Object -Sum).Sum)/1MB,1)
  adapter_shared_mb = [math]::Round((($ashared | Measure-Object -Sum).Sum)/1MB,1)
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


def kv_sample(port: int) -> dict:
    ci = ta.contexts_list(port)
    pool = ci.get("context_pool") or {}
    used = pool.get("kv_used_cells")
    cap = pool.get("kv_capacity_cells")
    frac = None
    if isinstance(used, (int, float)) and isinstance(cap, (int, float)) and cap:
        frac = round(float(used) / float(cap), 4)
    sl = ta.slots_info(port)
    slots = []
    for s in sl.get("slots") or []:
        slots.append({k: s.get(k) for k in (
            "id", "n_prompt_tokens", "n_prompt_tokens_processed",
            "n_prompt_tokens_cache", "is_processing", "n_ctx")})
    return {
        "ok": bool(ci.get("ok") and sl.get("ok")),
        "kv_used_cells": used,
        "kv_capacity_cells": cap,
        "kv_full_frac": frac,
        "radix": ci.get("radix") or {},
        "context_pool": pool,
        "slots": slots,
        "error": ci.get("error") or sl.get("error"),
    }


def build_corpus(chars: int) -> str:
    parts = []
    for rel in ("tools/longscope_twoagent.py", "tools/longscope_task.py",
                "tools/oracle.py", "tools/design.py", "tools/integrity.py"):
        p = ROOT / rel
        if p.exists():
            parts.append(p.read_text(encoding="utf-8", errors="replace"))
    corpus = "\n\n".join(parts)
    if not corpus:
        corpus = "def placeholder():\n    return 1\n"
    return (corpus * ((chars // max(1, len(corpus))) + 1))[:chars]


def timed_post(port: int, prompt: str, n_predict: int, slot: int) -> dict:
    t0 = time.time()
    r = ta._post(port, prompt, n_predict, timeout=600, slot=slot)
    wall = round(time.time() - t0, 3)
    tm = r.get("timings") or {}
    return {
        "slot": slot,
        "wall_s": wall,
        "prompt_n": tm.get("prompt_n"),
        "cache_n": tm.get("cache_n"),
        "prompt_ms": tm.get("prompt_ms"),
        "predicted_n": tm.get("predicted_n"),
        "predicted_ms": tm.get("predicted_ms"),
        "error": r.get("error"),
    }


def erase_slots(port: int, slots) -> list[dict]:
    out = []
    for sid in slots:
        out.append({"slot": sid, **ta.slot_action(port, sid, "erase", "", timeout=60)})
    return out


def concurrent_requests(port: int, prompts: list[str], slots: list[int],
                        n_predict: int, pid: int, kv_probe_port: int) -> dict:
    barrier = threading.Barrier(len(prompts))
    samples: list[dict] = []
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            s = {"ps": ps_sample(pid), "kv": kv_sample(kv_probe_port)}
            samples.append(s)

    mon = threading.Thread(target=monitor, daemon=True)
    mon.start()

    def one(idx: int):
        barrier.wait(timeout=60)
        return timed_post(port, prompts[idx], n_predict, slots[idx])

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        rows = list(ex.map(one, range(len(prompts))))
    wall = round(time.time() - t0, 3)
    stop.set()
    mon.join(timeout=10)
    return {"wall_s": wall, "rows": rows, "mid_samples": samples}


def parse_checkpoints(log_path: Path) -> dict:
    created = []
    appended = []
    restored = []
    if not log_path.exists():
        return {"created": created, "appended": appended, "restored": restored}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "created context checkpoint" in line:
            m = re.search(r"id\s+(\d+).*?created context checkpoint (\d+) of (\d+)"
                          r".*?n_tokens = (\d+).*?size = ([0-9.]+) MiB", line)
            if m:
                created.append({"slot": int(m.group(1)), "index": int(m.group(2)),
                                "of": int(m.group(3)), "n_tokens": int(m.group(4)),
                                "size_mib": float(m.group(5))})
        elif "appended" in line and "context checkpoint" in line:
            m = re.search(r"appended (\d+) context checkpoint\(s\) \(([0-9.]+) MiB\)", line)
            if m:
                appended.append({"count": int(m.group(1)), "size_mib": float(m.group(2))})
        elif "restored" in line and "context checkpoint" in line:
            m = re.search(r"restored (\d+) context checkpoint\(s\)", line)
            if m:
                restored.append({"count": int(m.group(1))})
    return {"created": created, "appended": appended, "restored": restored}


def main() -> int:
    result: dict = {
        "config": {k: v for k, v in sorted(os.environ.items())
                   if k.startswith("HARNESS_") or k.startswith("GGML_KVC")},
        "samples": [],
        "steps": [],
        "checkpoints": {},
        "cleanup": {},
    }
    rt = ta.SharedRuntime.from_env(log=LOG_BASE)
    t_start = time.time()
    try:
        rt.start()
        pid = int(rt.exec_proc.pid)
        result["server_pid"] = pid
        result["server_start_s"] = round(time.time() - t_start, 2)
        result["server_cmd"] = ta.server_cmd(
            rt.port, rt.ctx, ta.EXEC_MODEL, ta.EXEC_PLE, kv=rt.kv,
            mtp=rt.mtp, npar=rt.npar, slot_save_path=rt.slot_save_dir)

        def snap(label: str, extra: dict | None = None) -> dict:
            s = {"label": label, "t": round(time.time() - t_start, 2),
                 "ps": ps_sample(pid), "kv": kv_sample(rt.port)}
            if extra:
                s["extra"] = extra
            result["samples"].append(s)
            print(json.dumps({"snap": label, **s}, default=str), flush=True)
            return s

        def step(name: str, payload: dict) -> None:
            result["steps"].append({"name": name, **payload})
            print(json.dumps({"step": name, **payload}, default=str), flush=True)

        snap("idle_after_start")

        prefix = build_corpus(82000) + "\n\nSHARED PREFIX END\n"
        n_predict = 8
        slot_save_dir = Path(rt.slot_save_dir)

        # Sequential resident slots: 1, 2, 3.
        for sid in (0, 1, 2):
            prompt = prefix + f"\nUnique tail for slot {sid}: answer briefly.\n"
            row = timed_post(rt.port, prompt, n_predict, sid)
            step(f"seq_slot{sid}", row)
            snap(f"after_seq_slot{sid}")

        # Save slot 0 to disk: checkpoints are appended to the slot file.
        fn = "probe_vram_kv_headroom_0.bin"
        save = ta.slot_action(rt.port, 0, "save", fn, timeout=600)
        fp = slot_save_dir / fn
        size_disk = fp.stat().st_size if fp.exists() else None
        step("save_slot0", {"result": save, "file": str(fp), "file_bytes": size_disk})
        snap("after_save_slot0")
        try:
            fp.unlink()
        except OSError:
            pass

        # Fork slot 0 into slot 3 and append a divergent tail.
        fork = ta.slot_fork(rt.port, 3, 0, timeout=600)
        step("fork_slot3_from_slot0", fork)
        snap("after_fork_slot3")
        row = timed_post(rt.port, prefix + "\nUnique tail for slot 3: answer briefly.\n",
                         n_predict, 3)
        step("fork_slot3_tail", row)
        snap("after_fork_slot3_tail")

        # Clear KV before concurrency runs.
        erased = erase_slots(rt.port, [0, 1, 2, 3, 4, 5])
        step("erase_all", {"results": erased})
        snap("after_erase")

        # Concurrent 2, 3, 4 requests (each full prefill of the shared prefix).
        for k in (2, 3, 4):
            prompts = [prefix + f"\nConcurrent {k} branch {i}: answer briefly.\n"
                       for i in range(k)]
            slots = list(range(k))
            broker_before = rt.request_broker.summary() if rt.request_broker else None
            res = concurrent_requests(rt.port, prompts, slots, n_predict, pid, rt.port)
            broker_after = rt.request_broker.summary() if rt.request_broker else None
            peak = {}
            for ms in res["mid_samples"]:
                for key in ("proc_dedicated_mb", "proc_shared_mb",
                            "adapter_dedicated_mb", "adapter_shared_mb"):
                    v = (ms.get("ps") or {}).get(key)
                    if isinstance(v, (int, float)):
                        peak[key] = max(peak.get(key, 0), v)
            step(f"concurrent_{k}", {
                "wall_s": res["wall_s"],
                "rows": res["rows"],
                "broker_before": broker_before,
                "broker_after": broker_after,
                "mid_sample_count": len(res["mid_samples"]),
                "peak": peak,
            })
            snap(f"after_concurrent_{k}")
            erase_slots(rt.port, slots)
            snap(f"after_erase_concurrent_{k}")

        log_path = LOG_BASE.with_name(LOG_BASE.name + "-exec.log")
        result["checkpoints"] = parse_checkpoints(log_path)
        snap("final_idle")
    finally:
        try:
            rt.stop()
        except Exception as exc:
            result["stop_error"] = str(exc)[:200]
        # Ensure our probe slot file is gone; keep slot_cache clean.
        fn = "probe_vram_kv_headroom_0.bin"
        fp = Path(rt.slot_save_dir) / fn
        try:
            if fp.exists():
                fp.unlink()
        except OSError:
            pass
        result["cleanup"] = {
            "slot_cache_probe_file_exists": fp.exists(),
            "slot_cache_files": sorted(p.name for p in Path(rt.slot_save_dir).glob("*"))
            if Path(rt.slot_save_dir).exists() else [],
            "elapsed_s": round(time.time() - t_start, 2),
        }
        OUT_PATH.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print("WROTE", OUT_PATH, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
