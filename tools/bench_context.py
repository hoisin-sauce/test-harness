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
PORT = 8099
BASE = f"http://127.0.0.1:{PORT}"
CONTEXTS = [32768, 65536, 131072, 262144, 524288]


def wait_health(proc, timeout=180):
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


for ctx in CONTEXTS:
    cmd = [
        str(EXE), "-m", str(MODEL), "--ple", str(PLE),
        "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
        "-c", str(ctx), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-ub", "2048", "-b", "8192", "-np", "1", "--jinja",
        "--fit", "off", "--alias", "qwen4-ctx",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    log = ROOT / "results" / f"qwen4_ctx_{ctx}.log"
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh,
                                stderr=subprocess.STDOUT)
        try:
            ok = wait_health(proc)
            load = time.time() - t0
            info = {"ctx": ctx, "ok": ok, "load_s": round(load, 1)}
            if ok:
                try:
                    with urllib.request.urlopen(BASE + "/props", timeout=10) as r:
                        props = json.loads(r.read().decode("utf-8"))
                    info["n_ctx"] = props.get("default_generation_settings", {}).get("n_ctx") or props.get("n_ctx")
                except Exception as exc:
                    info["props_error"] = str(exc)[:120]
            else:
                info["exit"] = proc.poll()
            print(json.dumps(info), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
