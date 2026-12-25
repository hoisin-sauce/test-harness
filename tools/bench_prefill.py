import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
EXE = ROOT / "tools" / "llama-b13077-rocm" / "llama-server.exe"
MODEL = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
SRC = Path(r"Z:\ivy-harness\research\bench\whack-26\whack26\research\pipeline.py")
PROMPT = SRC.read_text(encoding="utf-8", errors="replace")[:16000]
PORT = 8099
BASE = f"http://127.0.0.1:{PORT}"

CONFIGS = [
    ("baseline q8 1024/4096", [], {}),
    ("ub2048 b8192", ["-ub", "2048", "-b", "8192"], {}),
    ("f16 KV", ["-ctk", "f16", "-ctv", "f16"], {}),
    ("mlock PLE", ["--load-mode", "mlock"], {}),
    ("hip MMQ + queues", [], {
        "GGML_HIP_MMQ": "1",
        "HSA_ENABLE_SDMA": "0",
        "GPU_MAX_HW_QUEUES": "4",
        "AMD_DIRECT_DISPATCH": "1",
    }),
]


def health(proc, timeout=300):
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def run_config(name, extra, env_extra):
    cmd = [
        str(EXE), "-m", str(MODEL), "--ple", str(PLE),
        "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
        "-c", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-ub", "1024", "-b", "4096", "-np", "1", "--jinja",
        "--alias", "qwen4-iq2xxs",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
        "--host", "127.0.0.1", "--port", str(PORT),
    ] + extra
    env = os.environ.copy()
    env.update(env_extra)
    log = ROOT / "results" / f"prefill_{name.replace(' ', '_').replace('/', '-')}.log"
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        t0 = time.time()
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), env=env,
                                stdout=fh, stderr=subprocess.STDOUT)
        try:
            ok = health(proc)
            load = time.time() - t0
            if not ok:
                return {"config": name, "ok": False, "load_s": load,
                        "error": f"exit {proc.poll()}"}
            t = time.time()
            req = urllib.request.Request(
                BASE + "/completion",
                data=json.dumps({
                    "prompt": PROMPT, "n_predict": 1,
                    "temperature": 0, "stream": False,
                    "cache_prompt": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            timings = body.get("timings", {})
            return {
                "config": name, "ok": True, "load_s": round(load, 1),
                "wall_s": round(time.time() - t, 2),
                "prompt_n": timings.get("prompt_n"),
                "prompt_tok_s": timings.get("prompt_per_second"),
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()


for name, extra, env_extra in CONFIGS:
    print(json.dumps(run_config(name, extra, env_extra), ensure_ascii=False), flush=True)

