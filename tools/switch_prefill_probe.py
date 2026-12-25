"""How expensive is switching between different large prefills?

Sequence: A, B, A, C, A, D, A  where every context shares a common preamble
and differs afterwards. Records llama.cpp's prompt_n per call, so:

  first A          -> full prefill
  B, C, D          -> full prefill (different tails, preamble reused)
  returning to A   -> small if the previous A state was retained (host cache),
                      full if only the last slot state survives

Runs twice: without and with --cache-ram, to show whether the host cache makes
switching back cheap.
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
FSRC = ROOT.parent / "whack-26" / "whack26" / "research"
PORT = 8081
URL = f"http://127.0.0.1:{PORT}"
PREAMBLE_CHARS = int(os.environ.get("SW_PREAMBLE", "8000"))
BODY_CHARS = int(os.environ.get("SW_BODY", "40000"))


def body(name):
    p = FSRC / name
    try:
        t = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        t = name
    reps = (BODY_CHARS // max(1, len(t))) + 1
    return (t * reps)[:BODY_CHARS]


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
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read().decode("utf-8"))
    tm = d.get("timings", {})
    return {"wall_s": round(time.time() - t, 2),
            "prompt_n": tm.get("prompt_n"),
            "prefill_tok_s": round(tm.get("prompt_per_second") or 0, 1)}


def run(tag, cram):
    cmd = [str(EXE), "-m", str(MODEL), "--ple", str(PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-c", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "-ub", "256", "-b", "512", "-np", "1", "--jinja",
           "--cache-ram", str(cram),
           "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
           "--host", "127.0.0.1", "--port", str(PORT)]
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    log = ROOT / "buildchain" / f"switch-{tag}.log"
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh, stderr=subprocess.STDOUT, env=env)
        try:
            if not wait_health():
                return {"tag": tag, "ok": False}
            pre = (FSRC / "base.py").read_text(encoding="utf-8", errors="replace")[:PREAMBLE_CHARS]
            ctxs = {n: body(n) for n in ("pipeline.py", "cache.py", "metrics.py", "catalog.py")}
            order = ["pipeline.py", "cache.py", "pipeline.py", "metrics.py",
                     "pipeline.py", "catalog.py", "pipeline.py"]
            calls = []
            for name in order:
                r = ask(pre + "\n\n" + ctxs[name])
                r["ctx"] = name
                calls.append(r)
                print(json.dumps({"tag": tag, **r}), flush=True)
            return {"tag": tag, "ok": True, "calls": calls,
                    "preamble_tokens_est": len(pre) // 4,
                    "body_tokens_est": len(ctxs["pipeline.py"]) // 4}
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    out = []
    for tag, cram in (("cram0", 0), ("cram4096", 4096)):
        r = run(tag, cram)
        out.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "calls"}), flush=True)
    Path(ROOT / "results" / "switch_prefill.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
