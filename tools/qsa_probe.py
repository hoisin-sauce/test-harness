"""Does QSA actually engage on HIP for the decode shape?

The mma-f16 kernel has no RDNA code, but decode with quantized K/V takes the
VEC kernel (Q->ne[1] == 1), which may support kv_rows. This probe runs the
patched build at 115K with a unified KV cache and reports both the timings and
whatever resolve_fused_ops says about 'Flash Attention over K/V rows'.

Compare decode against the dense baseline: 13.76 tok/s (72.7 ms/token).
"""
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
EXE = Path(os.environ.get(
    "QSA_EXE",
    ROOT / "buildchain" / "build-hip-qsa-bundle" / "llama-server.exe"))
MDIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
SRC = [ROOT.parent / "whack-26" / "whack26" / "research" / "pipeline.py",
       ROOT.parent / "whack-26" / "whack26" / "research" / "errors.py"]
PORT = 8086
URL = f"http://127.0.0.1:{PORT}"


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


def fa_lines(path):
    out = []
    try:
        txt = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return out
    for line in txt.splitlines():
        if ("Flash Attention over K/V rows" in line or "resolve_fused_ops" in line
                or "kv_unified" in line):
            out.append(line.split(" I ", 1)[-1].split(" W ", 1)[-1].strip())
    return out[:8]


def main():
    if not EXE.exists():
        print(json.dumps({"ok": False, "err": "bundle missing: %s" % EXE}))
        return 2
    cmd = [str(EXE), "-m", str(MODEL), "--ple", str(PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-c", os.environ.get("QSA_CTX", "131072"), "-fa", "on",
           "-ctk", os.environ.get("QSA_CTK", "f16"),
           "-ctv", os.environ.get("QSA_CTV", "f16"),
           "-ub", "256", "-b", "8192", "-np", "1", "--jinja",
           "--cache-ram", "8192",
           "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
           "--host", "127.0.0.1", "--port", str(PORT)]
    if os.environ.get("QSA_KVU", "1") == "1":
        cmd += ["--kv-unified"]
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    log = ROOT / "buildchain" / "qsa-probe.log"
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh,
                                stderr=subprocess.STDOUT, env=env)
        try:
            if not wait_health():
                print(json.dumps({"ok": False, "err": "server failed",
                                  "fa": fa_lines(log)}))
                return 3
            req = urllib.request.Request(
                URL + "/completion",
                data=json.dumps({"prompt": corpus(int(os.environ.get("QSA_CHARS", "472000"))), "n_predict": 64,
                                 "temperature": 0.0, "top_k": 1,
                                 "stream": False, "cache_prompt": False}
                                ).encode("utf-8"),
                headers={"Content-Type": "application/json"})
            t = time.time()
            with urllib.request.urlopen(req, timeout=3600) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            tm = d.get("timings", {})
            print(json.dumps({
                "ok": True,
                "wall_s": round(time.time() - t, 1),
                "prompt_n": tm.get("prompt_n"),
                "prefill_tok_s": round(tm.get("prompt_per_second") or 0, 1),
                "decode_tok_s": round(tm.get("predicted_per_second") or 0, 2),
                "fa": fa_lines(log),
            }), flush=True)
            return 0
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
