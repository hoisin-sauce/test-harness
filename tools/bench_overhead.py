"""Where does per-request time actually go?

For a range of prompt sizes, compares client-measured wall time against the
server's own reported model time (prompt eval + eval). The difference is
request overhead: template render, tokenisation, slot setup, graph alloc.

Also reports prefill ms/token vs prompt size, which shows whether "fixed cost"
is real overhead or just lower throughput on small batches.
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
MODEL_DIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MODEL_DIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MODEL_DIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
SRC = [ROOT.parent / "whack-26" / "whack26" / "research" / "pipeline.py",
       ROOT.parent / "whack-26" / "whack26" / "research" / "errors.py"]
PORT = 8089
URL = f"http://127.0.0.1:{PORT}"


def corpus(n):
    chunk = "\n\n".join(p.read_text(encoding="utf-8", errors="replace")
                        for p in SRC if p.exists())
    return (chunk * ((n // max(1, len(chunk))) + 1))[:n]


def wait_health(proc, timeout=360):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(URL + "/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def run(ub, sizes, n_predict=16):
    cmd = [str(EXE), "-m", str(MODEL), "--ple", str(PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-c", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "-ub", str(ub), "-b", "8192", "-np", "1", "--jinja",
           "--cache-ram", "0", "--spec-type", "draft-mtp",
           "--spec-draft-n-max", "3", "--host", "127.0.0.1", "--port", str(PORT)]
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    log = ROOT / "buildchain" / f"overhead-ub{ub}.log"
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh,
                                stderr=subprocess.STDOUT, env=env)
        try:
            if not wait_health(proc):
                return {"ub": ub, "ok": False}
            out = {"ub": ub, "ok": True, "rows": []}
            for nchars in sizes:
                req = urllib.request.Request(
                    URL + "/completion",
                    data=json.dumps({"prompt": corpus(nchars),
                                     "n_predict": n_predict,
                                     "temperature": 0.0, "top_k": 1,
                                     "stream": False, "cache_prompt": False}
                                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"})
                t = time.time()
                with urllib.request.urlopen(req, timeout=1800) as resp:
                    d = json.loads(resp.read().decode("utf-8"))
                wall = time.time() - t
                tm = d.get("timings", {})
                pn = tm.get("prompt_n") or 0
                pps = tm.get("prompt_per_second") or 0
                gen = d.get("tokens_predicted") or 0
                tps = tm.get("predicted_per_second") or 0
                model_s = (pn / pps if pps else 0) + (gen / tps if tps else 0)
                out["rows"].append({
                    "chars": nchars, "prompt_n": pn, "gen": gen,
                    "wall_s": round(wall, 2),
                    "model_s": round(model_s, 2),
                    "overhead_s": round(wall - model_s, 2),
                    "prefill_ms_per_tok": round(1000 / pps, 2) if pps else None,
                    "prefill_tok_s": round(pps, 1),
                    "decode_tok_s": round(tps, 2),
                })
            return out
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sizes = [int(x) for x in os.environ.get("OVER_SIZES", "512,2048,4096,8192,12000").split(",")]
    for ub in [int(x) for x in os.environ.get("OVER_UBS", "256,2048").split(",")]:
        print(json.dumps(run(ub, sizes)), flush=True)
