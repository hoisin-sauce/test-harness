"""Phase 0 of the QSA kernel project: how bad is dense attention at long context,
and does the unified-KV / kv_rows path change anything on this backend?

Runs a configurable matrix of (binary, ctx, prompt length, kv flags) and reports
prefill/decode plus the flash-attention placement lines from the server log.
"""
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
MODEL_DIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MODEL_DIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MODEL_DIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"

OURS = ROOT / "buildchain" / "build-hip-9b2-bundle-mmq" / "llama-server.exe"
BASE = ROOT / "tools" / "llama-b13077-rocm" / "llama-server.exe"

PORT = 8091
URL = f"http://127.0.0.1:{PORT}"

SRC_FILES = [
    ROOT.parent / "whack-26" / "whack26" / "research" / "pipeline.py",
    ROOT.parent / "whack-26" / "whack26" / "research" / "errors.py",
    ROOT.parent / "whack-26" / "whack26" / "research" / "scrape" / "classify.py",
    ROOT.parent / "whack-26" / "whack26" / "research" / "datacite.py",
]


def corpus(n_chars):
    chunk = "\n\n".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in SRC_FILES if p.exists())
    reps = (n_chars // max(1, len(chunk))) + 1
    return (chunk * reps)[:n_chars]


def wait_health(proc, log_path, timeout=360):
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            try:
                return False, open(log_path, encoding="utf-8", errors="replace").read()[-600:]
            except OSError:
                return False, "process exited"
        try:
            with urllib.request.urlopen(URL + "/health", timeout=3) as r:
                if r.status == 200:
                    return True, ""
        except Exception:
            time.sleep(1)
    return False, "health timeout"


def fa_lines(log_path):
    out = []
    try:
        txt = open(log_path, encoding="utf-8", errors="replace").read()
    except OSError:
        return out
    for line in txt.splitlines():
        if ("Flash Attention" in line or "fused_ops" in line
                or "kv_unified" in line):
            out.append(line.split("I ", 1)[-1].split("W ", 1)[-1].strip())
    return out[:6]


def run(label, exe, ctx, n_chars, kv_unified=False, cache_ram=0, n_predict=32):
    cmd = [
        str(exe), "-m", str(MODEL), "--ple", str(PLE),
        "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
        "-c", str(ctx), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-ub", "2048", "-b", "8192", "-np", "1", "--jinja",
        "--alias", "qwen4-p0", "--cache-ram", str(cache_ram),
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    if kv_unified:
        cmd.append("--kv-unified")
    log_path = ROOT / "buildchain" / f"p0-{label}.log"
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    with open(log_path, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(exe.parent), stdout=fh,
                                stderr=subprocess.STDOUT, env=env)
        try:
            t0 = time.time()
            ok, err = wait_health(proc, log_path)
            if not ok:
                return {"label": label, "ok": False, "error": err[-300:]}
            load_s = round(time.time() - t0, 2)
            req = urllib.request.Request(
                URL + "/completion",
                data=json.dumps({
                    "prompt": corpus(n_chars), "n_predict": n_predict,
                    "temperature": 0.0, "top_k": 1, "stream": False,
                    "cache_prompt": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t = time.time()
            with urllib.request.urlopen(req, timeout=3600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            tm = data.get("timings", {})
            return {
                "label": label, "ok": True, "load_s": load_s,
                "wall_s": round(time.time() - t, 1),
                "prompt_n": tm.get("prompt_n"),
                "prefill_tok_s": round(tm.get("prompt_per_second") or 0, 1),
                "decode_tok_s": round(tm.get("predicted_per_second") or 0, 2),
                "fa": fa_lines(log_path),
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


CONFIGS = json.loads(os.environ.get("P0_CONFIGS", "[]"))
_cf = os.environ.get("P0_CONFIGS_FILE")
if _cf:
    CONFIGS = json.loads(Path(_cf).read_text(encoding="utf-8"))

if __name__ == "__main__":
    for c in CONFIGS:
        label = c["label"]
        exe = OURS if c.get("exe", "ours") == "ours" else BASE
        res = run(label, exe, c["ctx"], c["chars"],
                  kv_unified=c.get("kvu", False),
                  cache_ram=c.get("cram", 0),
                  n_predict=c.get("n_predict", 32))
        print(json.dumps(res), flush=True)
