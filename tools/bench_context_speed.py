import json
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

# A varied corpus, not a single repeated function, so MTP acceptance is realistic.
parts = []
for p in sorted((ROOT.parent / "whack-26" / "whack26").rglob("*.py")):
    try:
        parts.append(p.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        pass
    if sum(len(x) for x in parts) > 800_000:
        break
corpus = "\n".join(parts)

cmd = [
    str(EXE), "-m", str(MODEL), "--ple", str(PLE),
    "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
    "-c", "131072", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
    "-ub", "2048", "-b", "8192", "-np", "1", "--jinja",
    "--fit", "off", "--alias", "qwen4-speed",
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
    "--host", "127.0.0.1", "--port", str(PORT),
]
log = open(ROOT / "results" / "qwen4_context_speed.log", "w", encoding="utf-8", errors="replace")
proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=log, stderr=subprocess.STDOUT)
try:
    start = time.time()
    ok = False
    while time.time() - start < 180:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                if r.status == 200:
                    ok = True
                    break
        except Exception:
            time.sleep(1)
    print("HEALTH", ok, "load_s", round(time.time() - start, 1), flush=True)
    if not ok:
        raise SystemExit(1)
    for target_chars in (32_000, 128_000, 480_000):
        prompt = corpus[:target_chars]
        body = json.dumps({
            "prompt": prompt, "n_predict": 16,
            "temperature": 0, "stream": False, "cache_prompt": False,
        }).encode("utf-8")
        req = urllib.request.Request(BASE + "/completion", data=body,
                                     headers={"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=1200) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        timings = data.get("timings", {})
        print(json.dumps({
            "target_chars": target_chars,
            "wall_s": round(time.time() - t, 1),
            "prompt_n": timings.get("prompt_n"),
            "prompt_tok_s": timings.get("prompt_per_second"),
            "decode_tok_s": timings.get("predicted_per_second"),
            "draft_accept": timings.get("draft_n_accepted"),
            "draft_n": timings.get("draft_n"),
        }), flush=True)
finally:
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
    log.close()
