import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
AGENT = ROOT / "agent"
EXE = ROOT / "tools" / "llama-b13077-rocm" / "llama-server.exe"
MODEL = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
LOG = ROOT / "results" / "qwen4_t240_server.log"
PORT = 8099
BASE = f"http://127.0.0.1:{PORT}"

cmd = [
    str(EXE), "-m", str(MODEL), "--ple", str(PLE),
    "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
    "-c", "32768", "-fa", "on",
    "-ctk", "q8_0", "-ctv", "q8_0", "-ub", os.environ.get("QWEN4_UB", "256"), "-b", os.environ.get("QWEN4_B", "8192"),
    "-np", os.environ.get("QWEN4_SLOTS", "1"), "--jinja", "--alias", "qwen4-iq2xxs",
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
    "--cache-ram", "0",
    "--host", "127.0.0.1", "--port", str(PORT),
]
if os.environ.get("QWEN4_LZM"):
    cmd += ["--lazy-mode", os.environ["QWEN4_LZM"]]
if os.environ.get("QWEN4_TOPK"):
    cmd += ["--override-kv",
            f"qwen4exp.expert_used_count=int:{os.environ['QWEN4_TOPK']}"]
print("CMD", " ".join(cmd), flush=True)
if os.environ.get("QWEN4_DRYRUN") == "1":
    sys.exit(0)
log = open(LOG, "w", encoding="utf-8", errors="replace")
proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=log,
                        stderr=subprocess.STDOUT)
try:
    start = time.time()
    ok = False
    while time.time() - start < 300:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                if r.status == 200:
                    ok = True
                    break
        except Exception:
            time.sleep(2)
    print("HEALTH", ok, "load_s", round(time.time() - start, 1), flush=True)
    if not ok:
        print("SERVER_EXIT", proc.poll(), flush=True)
        sys.exit(1)
    # Preflight: confirm the chat template accepts a normal request without
    # reasoning, so the t240 harness does not fail on a template mismatch.
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps({
            "model": "qwen4-iq2xxs",
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 8,
            "temperature": 0,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    print("PREFLIGHT", body.get("choices", [{}])[0].get("message", {}).get("content", "")[:40], flush=True)

    env = os.environ.copy()
    env["AGENT_COMPACT_TARGETS"] = "1"
    env["AGENT_CACHE_PROMPT"] = "0"
    env["AGENT_NO_PLAN"] = "1"
    env["AGENT_ASYNC_TESTS"] = "1"
    task_name = os.environ.get("TASK", "t240_semantic_fast")
    out_name = f"results/seeds_{task_name}_qwen4_iq2xxs_seed0.json"
    cmd2 = [
        sys.executable, str(AGENT / "run_seeds.py"),
        "--task", task_name,
        "--model", "qwen4-iq2xxs",
        "--seeds", "0",
        "--temperature", "0.2",
        "--max-turns", "0",
        "--max-tokens", "1024",
        "--timeout", "14400",
        "--out", out_name,
    ]
    print("RUN", " ".join(cmd2), flush=True)
    p = subprocess.run(cmd2, cwd=str(AGENT), env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout[-12000:], flush=True)
    print("TASK_EXIT", p.returncode, flush=True)
finally:
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    log.close()

