"""Does prefix reuse work at long context?

A planner that holds one large context and appends small deltas only pays for
the delta if the KV prefix is reused. Measured neutral at 3K; this tests 50K.

Sequence on one server:
  1. request: big_prefix + suffix_A
  2. request: big_prefix + suffix_B   (same prefix, different tail)
  3. request: suffix_A again          (different prefix -> should re-prefill)

If call 2 reports ~prefix-length fewer prompt tokens / much lower prefill time
than call 1, reuse works. Call 3 is the control that must NOT be fast.
"""
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
EXE = ROOT / "tools" / "llama-b13077-rocm" / "llama-server.exe"
MDIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
SRC = [ROOT.parent / "whack-26" / "whack26" / "research" / "pipeline.py",
       ROOT.parent / "whack-26" / "whack26" / "research" / "errors.py"]
PORT = 8087
URL = f"http://127.0.0.1:{PORT}"
PREFIX_CHARS = int(os.environ.get("PFX_CHARS", "200000"))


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


def ask(prompt, cache=True):
    req = urllib.request.Request(
        URL + "/completion",
        data=json.dumps({"prompt": prompt, "n_predict": 8, "temperature": 0.0,
                         "top_k": 1, "stream": False,
                         "cache_prompt": cache}).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    tm = d.get("timings", {})
    return {"wall_s": round(time.time() - t, 2),
            "prompt_n": tm.get("prompt_n"),
            "prefill_tok_s": round(tm.get("prompt_per_second") or 0, 1)}


def main():
    cmd = [str(EXE), "-m", str(MODEL), "--ple", str(PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-c", "131072", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "-ub", "256", "-b", "8192", "-np", "1", "--jinja",
           "--cache-ram", "2048", "--spec-type", "draft-mtp",
           "--spec-draft-n-max", "3", "--host", "127.0.0.1", "--port", str(PORT)]
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    log = ROOT / "buildchain" / "prefix-probe.log"
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh,
                                stderr=subprocess.STDOUT, env=env)
        try:
            if not wait_health():
                print(json.dumps({"ok": False, "err": "server failed"}))
                return 1
            prefix = corpus(PREFIX_CHARS)
            a = "\n\n# TASK A: explain the pipeline stage order.\n"
            b = "\n\n# TASK B: list the error classes.\n"
            out = {"prefix_chars": len(prefix), "calls": []}
            out["calls"].append({"label": "prefix+A", **ask(prefix + a)})
            out["calls"].append({"label": "prefix+B", **ask(prefix + b)})
            out["calls"].append({"label": "A-only(control)", **ask(a)})
            print(json.dumps(out), flush=True)
            return 0
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
