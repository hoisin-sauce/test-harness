"""Settle whether the PLE tensor read is on the critical path.

Runs the same prompt three times at two lazy-mode settings:

  lazy  : PLE shard read on demand from disk/page cache (production profile)
  eager : whole PLE table resident in RAM (--lazy-mode off)

If prefill tok/s is the same after the first call, PLE I/O is not a bottleneck
at this context size, and a GPU hot-row cache has nothing to recover.
"""
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
EXE = Path(os.environ.get(
    "BENCH_EXE",
    ROOT / "buildchain" / "build-hip-9b2-bundle-mmq" / "llama-server.exe"))
MODEL_DIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MODEL_DIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MODEL_DIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
PROMPT = (Path(r"Z:\ivy-harness\research\bench\whack-26\whack26\research\pipeline.py")
          .read_text(encoding="utf-8", errors="replace")[:int(os.environ.get("BENCH_CHARS", "12000"))])
CTX = os.environ.get("BENCH_CTX", "32768")
PORT = 8094
BASE = f"http://127.0.0.1:{PORT}"


def wait_health(proc, log_path, timeout=300):
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            try:
                return False, open(log_path, encoding="utf-8",
                                   errors="replace").read()[-600:]
            except OSError:
                return False, "process died"
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                if r.status == 200:
                    return True, ""
        except Exception:
            time.sleep(1)
    return False, "health timeout"


def run(mode, lazy_mode=None):
    cmd = [
        str(EXE), "-m", str(MODEL), "--ple", str(PLE),
        "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
        "-c", CTX, "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-ub", "2048", "-b", "8192", "-np", "1", "--jinja",
        "--alias", "qwen4-ple", "--cache-ram", "0",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    if lazy_mode:
        cmd += ["--lazy-mode", lazy_mode]
    log_path = ROOT / "buildchain" / f"ple-{mode}.log"
    with open(log_path, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh,
                                stderr=subprocess.STDOUT)
        try:
            t0 = time.time()
            ok, err = wait_health(proc, log_path)
            if not ok:
                return {"mode": mode, "ok": False, "error": err[-300:]}
            load_s = round(time.time() - t0, 2)
            out = {"mode": mode, "ok": True, "load_s": load_s, "calls": []}
            for i in range(3):
                req = urllib.request.Request(
                    BASE + "/completion",
                    data=json.dumps({
                        "prompt": PROMPT + "\n# run %d\n" % i, "n_predict": 64,
                        "temperature": 0.2, "top_k": 20, "top_p": 0.95,
                        "stream": False, "cache_prompt": False,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                t = time.time()
                with urllib.request.urlopen(req, timeout=900) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                tm = data.get("timings", {})
                out["calls"].append({
                    "wall_s": round(time.time() - t, 2),
                    "prompt_n": tm.get("prompt_n"),
                    "prefill_tok_s": round(tm.get("prompt_per_second") or 0, 1),
                    "decode_tok_s": round(tm.get("predicted_per_second") or 0, 2),
                })
            return out
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    for mode, lm in (("lazy", None), ("eager", "off")):
        print(json.dumps(run(mode, lm)), flush=True)
