import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
EXE = ROOT / "tools" / "llama-b13077-rocm" / "llama-server.exe"
MODEL = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
MTP = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "MTP" / "mtp-Qwen4-35B-A3B-Q4_K.gguf"
LOG = ROOT / "results" / "qwen4_iq2xxs_server.log"
PORT = 8099
BASE = f"http://127.0.0.1:{PORT}"


def post(path, payload, timeout=600):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_health(proc, timeout=900):
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def main():
    cmd = [
        str(EXE),
        "-m", str(MODEL),
        "--ple", str(PLE),
        "-ngl", "99",
        "-c", "8192",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-ub", "1024",
        "-b", "4096",
        "-np", "1",
        "--jinja",
        "--host", "127.0.0.1",
        "--port", str(PORT),
    ]
    if os.environ.get("QWEN4_MTP", "1") != "0":
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    # Unsloth's main shard carries the MTP block; do not pass -md unless the
    # built-in draft is unavailable.
    print("CMD", " ".join(cmd), flush=True)
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=log,
                            stderr=subprocess.STDOUT)
    try:
        ok = wait_health(proc)
        print("HEALTH", ok, "load_s", round(time.time() - t0, 1), flush=True)
        if not ok:
            print("SERVER_EXIT", proc.poll(), flush=True)
            return 1
        real = (ROOT.parent / "whack-26" / "whack26" / "research" / "pipeline.py")
        real_text = real.read_text(encoding="utf-8", errors="replace")[:12000] if real.is_file() else ""
        prompts = {
            "short": "Write a Python function that returns the sum of two integers.",
            "code_real": real_text or "print('hello')",
            "code2k": ("def process(rows):\n    total = 0\n    for row in rows:\n"
                       "        total += row['value']\n    return total\n\n") * 60,
        }
        for name, prompt in prompts.items():
            t = time.time()
            result = post("/completion", {
                "prompt": prompt,
                "n_predict": 128,
                "temperature": 0.2,
                "top_k": 20,
                "top_p": 0.95,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "stream": False,
            })
            wall = time.time() - t
            timings = result.get("timings", {})
            print(json.dumps({
                "case": name,
                "wall_s": round(wall, 2),
                "prompt_tokens": timings.get("prompt_n"),
                "predicted_tokens": timings.get("predicted_n"),
                "prompt_tok_s": timings.get("prompt_per_second"),
                "decode_tok_s": timings.get("predicted_per_second"),
                "draft_n": timings.get("draft_n"),
                "draft_n_accepted": timings.get("draft_n_accepted"),
                "text_head": (result.get("content") or "")[:160].replace("\n", " "),
            }, ensure_ascii=False), flush=True)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        print("LOG_TAIL", flush=True)
        lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        print("\n".join(lines[-30:]), flush=True)


if __name__ == "__main__":
    sys.exit(main())
