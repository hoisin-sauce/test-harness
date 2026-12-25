"""Prefill/decode parity probe: run the same 2,969-token code prompt through
two llama-server builds and print timings side by side.

Usage (inside a gpuq job):
    python bench_parity.py <exe> [label]
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
MODEL_DIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MODEL_DIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MODEL_DIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
PROMPT = (Path(r"Z:\ivy-harness\research\bench\whack-26\whack26\research\pipeline.py")
          .read_text(encoding="utf-8", errors="replace")[:int(os.environ.get("PARITY_PROMPT_CHARS", "12000"))])
PORT = 8097
BASE = f"http://127.0.0.1:{PORT}"


def wait_health(proc, log_path, timeout=300):
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            tail = ""
            try:
                tail = open(log_path, encoding="utf-8", errors="replace").read()[-800:]
            except OSError:
                pass
            return False, tail
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                if r.status == 200:
                    return True, ""
        except Exception:
            time.sleep(1)
    return False, "timeout"


def probe(exe, label):
    cmd = [
        str(exe), "-m", str(MODEL), "--ple", str(PLE),
        "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
        "-c", "32768", "-fa", os.environ.get("PARITY_FA", "on"),
        "-ctk", os.environ.get("PARITY_CTK", "q8_0"),
        "-ctv", os.environ.get("PARITY_CTV", "q8_0"),
        "-ub", "2048", "-b", "8192", "-np", "1", "--jinja",
        "--alias", "qwen4-parity", "--cache-ram", "0",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    if os.environ.get("PARITY_MTP", "1") == "1":
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    log_path = ROOT / "buildchain" / f"parity-{label}.log"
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
                BASE + "/completion",
                data=json.dumps({
                    "prompt": PROMPT, "n_predict": 128,
                    "temperature": 0.2, "top_k": 20, "top_p": 0.95,
                    "stream": False, "cache_prompt": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t = time.time()
            with urllib.request.urlopen(req, timeout=900) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            tm = data.get("timings", {})
            return {
                "label": label, "ok": True, "load_s": load_s,
                "wall_s": round(time.time() - t, 2),
                "prompt_n": tm.get("prompt_n"),
                "prefill_tok_s": round(tm.get("prompt_per_second") or 0, 1),
                "decode_tok_s": round(tm.get("predicted_per_second") or 0, 2),
                "generated": data.get("tokens_predicted"),
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    exe = Path(sys.argv[1])
    label = sys.argv[2] if len(sys.argv) > 2 else exe.parent.parent.name
    print(json.dumps(probe(exe, label)), flush=True)
