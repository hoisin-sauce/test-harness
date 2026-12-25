"""Does the OpenAI chat endpoint honour cache_prompt?

Sends the same payload twice on each endpoint and compares wall time:
  /v1/chat/completions  with extra_body cache_prompt=true
  /completion           with cache_prompt=true
A cache hit should make the second call dramatically faster (single-digit
hundreds of ms vs seconds for a few-thousand-token prompt).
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
SRC = ROOT.parent / "whack-26" / "whack26" / "research" / "pipeline.py"
PORT = 8084
URL = f"http://127.0.0.1:{PORT}"


def corpus(n):
    t = SRC.read_text(encoding="utf-8", errors="replace")
    return (t * ((n // max(1, len(t))) + 1))[:n]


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


def post(path, payload, timeout=1200):
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    wall = round(time.time() - t, 2)
    usage = d.get("usage") or {}
    timings = d.get("timings") or {}
    return {"wall_s": wall,
            "prompt_tokens": usage.get("prompt_tokens") or timings.get("prompt_n"),
            "processed": timings.get("prompt_n"),
            "prefill_tok_s": round(timings.get("prompt_per_second") or 0, 1)}


def main():
    cmd = [str(EXE), "-m", str(MODEL), "--ple", str(PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-c", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "-ub", "256", "-b", "8192", "-np", "1", "--jinja",
           "--cache-ram", "2048",
           "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
           "--host", "127.0.0.1", "--port", str(PORT)]
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    log = ROOT / "buildchain" / "chat-probe.log"
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh, stderr=subprocess.STDOUT, env=env)
        try:
            if not wait_health():
                print(json.dumps({"ok": False, "err": "server failed"}))
                return 1
            body = corpus(12000)
            chat = {"model": "qwen4",
                    "messages": [{"role": "system", "content": "You are terse."},
                                 {"role": "user", "content": body + "\n\nReturn OK."}],
                    "max_tokens": 8, "temperature": 0, "cache_prompt": True}
            comp = {"prompt": body + "\n\nReturn OK.", "n_predict": 8,
                    "temperature": 0, "cache_prompt": True}
            out = {"chat": [post("/v1/chat/completions", chat) for _ in range(2)],
                   "completion": [post("/completion", comp) for _ in range(2)]}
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
