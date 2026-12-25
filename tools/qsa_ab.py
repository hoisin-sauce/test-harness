"""QSA vs dense: identical prompt, identical flags, one job, alternated arms.

Reports prefill/decode from the server's own timings plus answer text, and
keeps each arm's server log so the QSA_KERNEL diag lines (dense vs sparse path)
are visible per arm.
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
MDIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
ARMS = {
    "dense": ROOT / "buildchain" / "build-hip-9b2-bundle-mmq" / "llama-server.exe",
    "qsa":   ROOT / "buildchain" / "build-hip-qsa-bundle" / "llama-server.exe",
}
PORT = 8087
URL = f"http://127.0.0.1:{PORT}"


def corpus(n):
    srcs = [ROOT.parent / "whack-26" / "whack26" / "research" / "pipeline.py",
            ROOT.parent / "whack-26" / "whack26" / "research" / "errors.py"]
    chunk = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in srcs if p.exists())
    return (chunk * ((n // max(1, len(chunk))) + 1))[:n]


def wait_health(timeout=420):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(URL + "/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def run_arm(name, exe, chars, ctx, n_predict, ctk, ctv, extra):
    log = ROOT / "buildchain" / f"qsa-ab-{name}.log"
    cmd = [str(exe), "-m", str(MODEL), "--ple", str(PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-c", str(ctx), "-fa", "on", "-ctk", ctk, "-ctv", ctv,
           "-ub", "256", "-b", "8192", "-np", "1", "--jinja",
           "--cache-ram", "0", "--host", "127.0.0.1", "--port", str(PORT)]
    cmd += extra
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(exe.parent), stdout=fh,
                               stderr=subprocess.STDOUT, env=env)
        try:
            if not wait_health():
                return {"arm": name, "ok": False, "err": "server failed"}
            prompt = corpus(chars)
            req = urllib.request.Request(
                URL + "/completion",
                data=json.dumps({"prompt": prompt, "n_predict": n_predict,
                                 "temperature": 0.0, "top_k": 1,
                                 "stream": False, "cache_prompt": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"})
            t = time.time()
            with urllib.request.urlopen(req, timeout=7200) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            tm = d.get("timings", {})
            fa = [l.split(" I ", 1)[-1].strip() for l in
                  open(log, encoding="utf-8", errors="replace").read().splitlines()
                  if "QSA_KERNEL" in l]
            return {"arm": name, "ok": True,
                    "wall_s": round(time.time() - t, 2),
                    "prompt_n": tm.get("prompt_n"),
                    "prefill_tok_s": round(tm.get("prompt_per_second") or 0, 1),
                    "decode_tok_s": round(tm.get("predicted_per_second") or 0, 2),
                    "sample": (d.get("content") or "")[:160].replace("\n", " "),
                    "qsa_diag": fa[:4]}
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(2)


def main():
    ctx = int(os.environ.get("QSA_CTX", "61440"))
    chars = int(os.environ.get("QSA_CHARS", "210000"))
    n_predict = int(os.environ.get("QSA_NPREDICT", "48"))
    ctk = os.environ.get("QSA_CTK", "f16")
    ctv = os.environ.get("QSA_CTV", "f16")
    extra = []
    if os.environ.get("QSA_KVU", "1") == "1":
        extra.append("--kv-unified")
    arms = os.environ.get("QSA_ARMS", "dense,qsa").split(",")
    reps = int(os.environ.get("QSA_REPS", "1"))
    out = []
    for r in range(reps):
        for i in range(0, len(arms), 2):
            pair = arms[i:i + 2]
            for a in pair:
                out.append({**run_arm(f"{a}-r{r}", ARMS[a], chars, ctx, n_predict, ctk, ctv, extra), "rep": r})
            if len(pair) == 2:
                pair.reverse()
                for a in pair:
                    out.append({**run_arm(f"{a}-r{r}b", ARMS[a], chars, ctx, n_predict, ctk, ctv, extra), "rep": r})
    print(json.dumps(out, indent=None), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
