import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
AGENT = ROOT / "agent"
EXE = Path(os.environ.get("QWEN4_EXE") or (ROOT / "tools" / "llama-b13077-rocm" / "llama-server.exe"))
MODEL = Path(os.environ.get("QWEN4_MODEL") or (ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"))
PLE = Path(os.environ.get("QWEN4_PLE") or (ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"))
LOG = ROOT / "results" / "qwen4_task_server.log"
PORT = 8099
BASE = f"http://127.0.0.1:{PORT}"

cmd = [
    str(EXE), "-m", str(MODEL),
    "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
    "-c", "32768", "-fa", "on",
    "-ctk", "q8_0", "-ctv", "q8_0",
    "-ub", os.environ.get("QWEN4_UB", "256"),
    "-b", os.environ.get("QWEN4_B", "8192"),
    "-np", os.environ.get("QWEN4_SLOTS", "1"), "--jinja", "--alias", "qwen4-iq2xxs",
    "--cache-ram", os.environ.get("QWEN4_CRAM", "0"),
    "--host", "127.0.0.1", "--port", str(PORT),
]
if PLE.is_file():
    cmd += ["--ple", str(PLE)]
if os.environ.get("QWEN4_SPEC", "draft-mtp") != "none":
    cmd += ["--spec-type", os.environ.get("QWEN4_SPEC", "draft-mtp"),
            "--spec-draft-n-max", os.environ.get("QWEN4_DRAFT_N", "3")]
if os.environ.get("QWEN4_LZM"):
    cmd += ["--lazy-mode", os.environ["QWEN4_LZM"]]
if os.environ.get("QWEN4_TOPK"):
    cmd += ["--override-kv",
            f"qwen4exp.expert_used_count=int:{os.environ['QWEN4_TOPK']}"]
reuse = os.environ.get("QWEN4_CACHE_REUSE", "0")
if reuse not in ("", "0"):
    cmd += ["--cache-reuse", reuse]
if os.environ.get("QWEN4_CACHE_IDLE") == "1":
    cmd += ["--cache-idle-slots"]
print("CMD", " ".join(cmd), flush=True)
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
        sys.exit(1)
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(AGENT.parent.parent / "whack-26"),
        "WHACK26_LLM_PROVIDER": "mock",
        "WHACK26_EMBED_PROVIDER": "mock",
        "WHACK26_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    cmd2 = [
        sys.executable, str(AGENT / "run_task.py"),
        "--task", os.environ.get("TASK", "t1_infer_target_boundary"),
        "--model", "qwen4-iq2xxs",
        "--base-url", BASE + "/v1",
        "--temperature", os.environ.get("TEMP", "0"),
        "--max-tokens", "2048",
        "--seed", "0",
    ]
    p = subprocess.run(cmd2, cwd=str(AGENT), env=env,
                       capture_output=True, text=True, timeout=600)
    print(p.stdout[-4000:], flush=True)
    print(p.stderr[-1000:], flush=True)
    print("TASK_EXIT", p.returncode, flush=True)
    out = AGENT / "results" / f"repo_{os.environ.get('TASK', 't1_infer_target_boundary')}_low.jsonl"
    if out.exists():
        row = json.loads(out.read_text(encoding="utf-8").splitlines()[-1])
        print("ROW", json.dumps({k: row.get(k) for k in ("tests_passed", "tests_total", "resolved", "wall_s", "tokens_in", "tokens_out")}), flush=True)
finally:
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    log.close()




