"""Does an expanded context get stored?

Three calls on one server, each extending the previous prompt by a small tail:
  P            -> process the base
  P + t1       -> should process only t1
  P + t1 + t2  -> should process only t2 if the *expanded* state was cached,
                  ~|t1|+|t2| if only the base was cached, or the whole prompt
                  if nothing was stored.
Reads llama.cpp's own prompt_n (tokens actually processed) per call.
"""
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
EXE = Path(os.environ.get("AP_EXE", str(ROOT / "tools" / "llama-b13077-rocm" / "llama-server.exe")))
MDIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
SRC = [ROOT.parent / "whack-26" / "whack26" / "research" / "pipeline.py",
       ROOT.parent / "whack-26" / "whack26" / "research" / "errors.py"]
PORT = 8085
URL = f"http://127.0.0.1:{PORT}"
BASE_CHARS = int(os.environ.get("AP_BASE_CHARS", "160000"))


def corpus(n):
    chunk = "\n\n".join(p.read_text(encoding="utf-8", errors="replace")
                        for p in SRC if p.exists())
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


def ask(prompt):
    req = urllib.request.Request(
        URL + "/completion",
        data=json.dumps({"prompt": prompt, "n_predict": 8, "temperature": 0.0,
                         "top_k": 1, "stream": False,
                         "cache_prompt": True}).encode("utf-8"),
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
           "-c", "65536", "-fa", "on",
           "-ctk", os.environ.get("AP_CTK", "f16"),
           "-ctv", os.environ.get("AP_CTV", "f16"),
           "-ub", "256", "-b", "8192", "-np", "1", "--jinja",
           "--cache-ram", "4096",
           "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
           "--host", "127.0.0.1", "--port", str(PORT)]
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    log = ROOT / "buildchain" / "append-probe.log"
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh,
                                stderr=subprocess.STDOUT, env=env)
        try:
            if not wait_health():
                print(json.dumps({"ok": False, "err": "server failed"}))
                return 1
            base = corpus(BASE_CHARS)
            t1 = "\n\n# STEP ONE: list the pipeline stages.\n"
            t2 = "\n\n# STEP TWO: name the error classes.\n"
            out = {"base_chars": len(base), "calls": []}
            out["calls"].append({"label": "base", **ask(base)})
            out["calls"].append({"label": "base+t1", **ask(base + t1)})
            out["calls"].append({"label": "base+t1+t2", **ask(base + t1 + t2)})
            out["calls"].append({"label": "base+t1+t2 again", **ask(base + t1 + t2)})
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
