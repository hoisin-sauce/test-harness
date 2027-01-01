"""Measure VRAM/shared-memory fit and speed for MTP-on configurations.

Tests whether lowering ctx, -b, draft KV quantization and draft ubatch can
keep MTP on without spilling to Windows shared GPU memory.

Output: buildchain/vram_mtp_fit_probe/result.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

OUT_DIR = ROOT / "buildchain" / "vram_mtp_fit_probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "result3.json"
RUNTIME_BASE = OUT_DIR / "runtime"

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
    "HARNESS_NP": "4",
    "HARNESS_WARMUP": "0",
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


def build_corpus(chars: int) -> str:
    parts = []
    for rel in ("tools/longscope_twoagent.py", "tools/longscope_task.py",
                "tools/oracle.py", "tools/design.py", "tools/integrity.py"):
        p = ROOT / rel
        if p.exists():
            parts.append(p.read_text(encoding="utf-8", errors="replace"))
    corpus = "\n\n".join(parts) or "def placeholder():\n    return 1\n"
    return (corpus * ((chars // max(1, len(corpus))) + 1))[:chars]


def run_arm(arm: dict, prompt: str) -> dict:
    name = arm["name"]
    for k in ("HARNESS_CTX", "HARNESS_B", "HARNESS_SERVER_ARGS", "HARNESS_NP",
              "HARNESS_DRAFT_N"):
        os.environ.pop(k, None)
    os.environ["HARNESS_CTX"] = str(arm["ctx"])
    os.environ["HARNESS_NP"] = str(arm.get("np", 4))
    os.environ["HARNESS_DRAFT_N"] = str(arm.get("draft_n", 6))
    if arm.get("b"):
        os.environ["HARNESS_B"] = str(arm["b"])
    args = ["-lv", "4", "--ctx-checkpoints", "0"]
    if arm.get("draft_kv"):
        args += ["--spec-draft-type-k", arm["draft_kv"][0],
                 "--spec-draft-type-v", arm["draft_kv"][1]]
    if arm.get("draft_ubatch"):
        args += ["--spec-draft-n-ubatch", str(arm["draft_ubatch"])]
    os.environ["HARNESS_SERVER_ARGS"] = " ".join(args)
    log_base = RUNTIME_BASE / name
    rt = ta.SharedRuntime.from_env(log=log_base)
    rt.slot_save_dir = OUT_DIR / f"slots_{name}"
    rt.slot_save_dir.mkdir(parents=True, exist_ok=True)
    out = dict(arm)
    try:
        rt.start()
        pid = int(rt.exec_proc.pid)
        out["server_pid"] = pid
        out["after_load_ps"] = ps_sample(pid)
        t0 = time.time()
        reply = ta._post(rt.port, prompt, 32, timeout=600, slot=0)
        tm = reply.get("timings") or {}
        out["prefill_decode"] = {
            "wall_s": round(time.time() - t0, 3),
            "prompt_n": tm.get("prompt_n"),
            "prompt_ms": tm.get("prompt_ms"),
            "prompt_per_second": tm.get("prompt_per_second"),
            "predicted_n": tm.get("predicted_n"),
            "predicted_ms": tm.get("predicted_ms"),
            "predicted_per_second": tm.get("predicted_per_second"),
            "draft_n": tm.get("draft_n"),
            "draft_n_accepted": tm.get("draft_n_accepted"),
            "error": reply.get("error"),
        }
        out["after_request_ps"] = ps_sample(pid)
        out["log_file"] = str(log_base.with_name(log_base.name + "-exec.log"))
        print(json.dumps({"arm": name, **{k: out[k] for k in (
            "after_load_ps", "prefill_decode", "after_request_ps")}}, default=str),
            flush=True)
    finally:
        try:
            rt.stop()
        except Exception as exc:
            out["stop_error"] = str(exc)[:200]
    return out


def main() -> int:
    prompt = build_corpus(50000) + "\n\nAnswer with one short sentence.\n"
    arms = [
        {"name": "E_ctx131k_b4096_draftq_np10", "ctx": 131072, "b": 4096,
         "draft_kv": ("q8_0", "q5_1"), "draft_ubatch": 64, "np": 10},
        {"name": "F_ctx131k_b4096_draftq_np6", "ctx": 131072, "b": 4096,
         "draft_kv": ("q8_0", "q5_1"), "draft_ubatch": 64, "np": 6},
        {"name": "G_ctx65k_b4096_draftq_np10", "ctx": 65536, "b": 4096,
         "draft_kv": ("q8_0", "q5_1"), "draft_ubatch": 64, "np": 10},
    ]
    result = {"arms": []}
    try:
        for arm in arms:
            result["arms"].append(run_arm(arm, prompt))
    finally:
        OUT_PATH.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print("WROTE", OUT_PATH, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
