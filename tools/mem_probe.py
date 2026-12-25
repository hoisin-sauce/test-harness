"""Is the PLE table actually resident in host RAM, or is it being re-read from disk?

Measures, for one warm request:
  - bytes the server process reads from disk (psutil io counters)
  - working set / private bytes
  - system available memory

If disk reads are ~0 during a 3K-token prefill, the mapped PLE pages are being
served from the OS page cache in DRAM, not from the SSD.

Note: literal CPU cache is 96 MiB L3 on this box, so a 10.7 GiB table can never
live there -- "cached" can only mean the OS page cache.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
EXE = ROOT / "tools" / "llama-b13077-rocm" / "llama-server.exe"
MDIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
SRC = [ROOT.parent / "whack-26" / "whack26" / "research" / "pipeline.py",
       ROOT.parent / "whack-26" / "whack26" / "research" / "errors.py"]
PORT = 8088
URL = f"http://127.0.0.1:{PORT}"


def corpus(n):
    chunk = "\n\n".join(p.read_text(encoding="utf-8", errors="replace")
                        for p in SRC if p.exists())
    return (chunk * ((n // max(1, len(chunk))) + 1))[:n]


def wait_health(timeout=360):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(URL + "/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def request(prompt, n_predict=32):
    req = urllib.request.Request(
        URL + "/completion",
        data=json.dumps({"prompt": prompt, "n_predict": n_predict,
                         "temperature": 0.0, "top_k": 1, "stream": False,
                         "cache_prompt": False}).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    return time.time() - t, d.get("timings", {})


def run(mode, lazy):
    cmd = [str(EXE), "-m", str(MODEL), "--ple", str(PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-c", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "-ub", "256", "-b", "8192", "-np", "1", "--jinja",
           "--cache-ram", "0", "--spec-type", "draft-mtp",
           "--spec-draft-n-max", "3", "--host", "127.0.0.1", "--port", str(PORT)]
    if lazy is not None:
        cmd += ["--lazy-mode", lazy]
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    log = ROOT / "buildchain" / f"mem-{mode}.log"
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh,
                                stderr=subprocess.STDOUT, env=env)
        try:
            if not wait_health():
                return {"mode": mode, "ok": False}
            p = psutil.Process(proc.pid)
            prompt = corpus(12000)
            # warm
            request(prompt, 32)
            io0 = p.io_counters()
            mem0 = p.memory_info()
            avail0 = psutil.virtual_memory().available
            wall, tm = request(prompt, 32)
            io1 = p.io_counters()
            mem1 = p.memory_info()
            avail1 = psutil.virtual_memory().available
            return {
                "mode": mode, "ok": True,
                "wall_s": round(wall, 2),
                "prompt_n": tm.get("prompt_n"),
                "prefill_tok_s": round(tm.get("prompt_per_second") or 0, 1),
                "disk_read_MB": round((io1.read_bytes - io0.read_bytes) / 2**20, 1),
                "disk_read_count": io1.read_count - io0.read_count,
                "ws_MB": round(mem1.rss / 2**20),
                "private_MB": round(mem1.private / 2**20),
                "sys_avail_MB_before": round(avail0 / 2**20),
                "sys_avail_MB_after": round(avail1 / 2**20),
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    for mode, lazy in (("lazy", None), ("eager", "off")):
        print(json.dumps(run(mode, lazy)), flush=True)
