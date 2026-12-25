import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
EXE = ROOT / "tools" / "llama-b13077-rocm" / "llama-server.exe"
MODEL = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
PROMPT = (Path(r"Z:\ivy-harness\research\bench\whack-26\whack26\research\pipeline.py")
          .read_text(encoding="utf-8", errors="replace")[:12000])
PORT = 8099
BASE = f"http://127.0.0.1:{PORT}"


def wait_health(proc, timeout=240):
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


for topk in (8, 6, 4):
    cmd = [
        str(EXE), "-m", str(MODEL), "--ple", str(PLE),
        "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
        "-c", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-ub", "2048", "-b", "8192", "-np", "1", "--jinja",
        "--alias", "qwen4-topk",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
        "--cache-ram", "0",
        "--override-kv", f"qwen4exp.expert_used_count=int:{topk}",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    log = ROOT / "results" / f"topk_{topk}.log"
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh,
                                stderr=subprocess.STDOUT)
        try:
            ok = wait_health(proc)
            if not ok:
                print(json.dumps({"topk": topk, "ok": False,
                                  "error": "server failed"}), flush=True)
                continue
            req = urllib.request.Request(
                BASE + "/completion",
                data=json.dumps({
                    "prompt": PROMPT, "n_predict": 128,
                    "temperature": 0.2, "top_k": 20, "top_p": 0.95,
                    "min_p": 0.0, "stream": False, "cache_prompt": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t = time.time()
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            timings = data.get("timings", {})
            print(json.dumps({
                "topk": topk,
                "wall_s": round(time.time() - t, 2),
                "prompt_n": timings.get("prompt_n"),
                "prefill_tok_s": timings.get("prompt_per_second"),
                "decode_tok_s": timings.get("predicted_per_second"),
                "draft_acceptance": (
                    round(timings.get("draft_n_accepted", 0) / timings["draft_n"], 3)
                    if timings.get("draft_n") else None),
            }), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
