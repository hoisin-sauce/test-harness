"""Measure NP=7/8/10 with shared target/draft compute buffers.

All arms: IQ2_XXS, ctx 131072, -b 16384, draft depth 6, draft KV q8_0/q5_1,
draft ubatch 64, MTP on, GGML_KVC_ATTN=1, kv-unified. Compares
LLAMA_MTP_SHARE_COMPUTE=0 vs 1.

Output: buildchain/vram_mtp_share_probe/result.json
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

OUT_DIR = ROOT / "buildchain" / "vram_mtp_share_probe"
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
    "HARNESS_CTX": "131072",
    "HARNESS_B": "16384",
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


def parse_log(log_path: Path) -> dict:
    out = {"compute_buffers": [], "sharing": [], "mtp_share": [],
           "h_nextn": [], "kvc_dispatch": 0, "errors": []}
    if not log_path.exists():
        return out
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "compute buffer size" in line:
            m = re.search(r"(ROCm\S*|ROCm_Host)\s+compute buffer size =\s+([0-9.]+) MiB", line)
            if m:
                out["compute_buffers"].append({"name": m.group(1),
                                               "size_mib": float(m.group(2))})
        if "sharing" in line and "compute buffer" in line:
            out["sharing"].append(line.strip()[:220])
        if "MTP context will share" in line:
            out["mtp_share"].append(line.strip()[:220])
        if "h_nextn buffer size" in line:
            m = re.search(r"h_nextn buffer size =\s+([0-9.]+) MiB", line)
            if m:
                out["h_nextn"].append(float(m.group(1)))
        if "KVC_ATTN: dispatched unified kernel" in line:
            out["kvc_dispatch"] += 1
        if " error: " in line or "failed" in line.lower() and "compute buffer" in line.lower():
            out["errors"].append(line.strip()[:220])
    return out


def run_arm(arm: dict, prompt: str) -> dict:
    name = arm["name"]
    for k in ("HARNESS_CTX", "HARNESS_B", "HARNESS_SERVER_ARGS", "HARNESS_NP",
              "HARNESS_DRAFT_N", "LLAMA_MTP_SHARE_COMPUTE", "HARNESS_MODEL",
              "HARNESS_PLE"):
        os.environ.pop(k, None)
    os.environ["HARNESS_CTX"] = str(arm.get("ctx", 131072))
    os.environ["HARNESS_B"] = "16384"
    os.environ["HARNESS_NP"] = str(arm["np"])
    os.environ["HARNESS_DRAFT_N"] = "6"
    if arm.get("model_dir"):
        mdir = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / arm["model_dir"]
        os.environ["HARNESS_MODEL"] = str(mdir / f"{arm['model_stem']}-00001-of-00002.gguf")
        os.environ["HARNESS_PLE"] = str(mdir / f"{arm['model_stem']}-00002-of-00002.gguf")
    os.environ["LLAMA_MTP_SHARE_COMPUTE"] = "1" if arm.get("share") else "0"
    os.environ["HARNESS_SERVER_ARGS"] = (
        "-lv 4 --ctx-checkpoints 0 --spec-draft-type-k q8_0 "
        "--spec-draft-type-v q5_1 --spec-draft-n-ubatch 64")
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
        reply = ta._post(rt.port, prompt, 32, timeout=900, slot=0)
        tm = reply.get("timings") or {}
        content = reply.get("content") or ""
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
            "content_sha256": hashlib.sha256(content.encode("utf-8", "replace")).hexdigest()[:16],
            "content_len": len(content),
            "content_head": content[:120],
            "error": reply.get("error"),
        }
        out["after_request_ps"] = ps_sample(pid)
        log_path = log_base.with_name(log_base.name + "-exec.log")
        out["log"] = parse_log(log_path)
        print(json.dumps({"arm": name, "np": arm["np"], "share": arm.get("share", False),
                          "after_load_ps": out["after_load_ps"],
                          "prefill_decode": out["prefill_decode"],
                          "after_request_ps": out["after_request_ps"],
                          "log": {k: out["log"][k] for k in (
                              "compute_buffers", "sharing", "mtp_share",
                              "h_nextn", "kvc_dispatch")}},
                         default=str), flush=True)
    finally:
        try:
            rt.stop()
        except Exception as exc:
            out["stop_error"] = str(exc)[:200]
    return out


def main() -> int:
    prompt = build_corpus(50000) + "\n\nAnswer with one short sentence.\n"
    arms = [
        {"name": "np7_xs_96k_share1", "np": 7, "share": True, "ctx": 98304,
         "model_dir": "UD-IQ2_XS", "model_stem": "Qwen4-35B-A3B-UD-IQ2_XS"},
        {"name": "np8_xs_96k_share1", "np": 8, "share": True, "ctx": 98304,
         "model_dir": "UD-IQ2_XS", "model_stem": "Qwen4-35B-A3B-UD-IQ2_XS"},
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
