import argparse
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
PORT = 8099
BASE = f"http://127.0.0.1:{PORT}"


def wait_health(proc, timeout=300):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--task", default="")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    task = args.task or profile["task"]
    model_path = ROOT / profile["model_file"]
    ple_path = ROOT / profile["ple_file"]
    model_alias = profile.get("model", "qwen4-fast")
    server = profile["server"]
    harness = profile["harness"]

    cmd = [
        str(EXE), "-m", str(model_path), "--ple", str(ple_path),
        "-ngl", str(server.get("ngl", 99)),
        "-dev", server.get("device", "ROCm0"),
        "-mg", str(server.get("main_gpu", 0)),
        "--fit", server.get("fit", "off"),
        "-c", str(server.get("ctx", 32768)),
        "-fa", server.get("flash_attn", "on"),
        "-ctk", server.get("cache_type_k", "q8_0"),
        "-ctv", server.get("cache_type_v", "q8_0"),
        "-ub", str(server.get("ubatch", 2048)),
        "-b", str(server.get("batch", 8192)),
        "-np", str(server.get("slots", 1)),
        "--jinja", "--alias", model_alias,
        "--spec-type", server.get("spec_type", "draft-mtp"),
        "--spec-draft-n-max", str(server.get("spec_draft_n_max", 3)),
        "--cache-ram", str(server.get("cache_ram", 0)),
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    if int(server.get("cache_reuse", 0) or 0) > 0:
        cmd += ["--cache-reuse", str(server["cache_reuse"])]

    log = ROOT / "results" / f"{task}_profile_server.log"
    print("CMD", " ".join(cmd), flush=True)
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh,
                                stderr=subprocess.STDOUT)
        try:
            ok = wait_health(proc)
            print("HEALTH", ok, flush=True)
            if not ok:
                return 1
            env = os.environ.copy()
            env["AGENT_COMPACT_TARGETS"] = "1" if harness.get("compact_targets") else "0"
            env["AGENT_CACHE_PROMPT"] = "1" if harness.get("cache_prompt") else "0"
            env["AGENT_FAST_TESTS"] = "1" if harness.get("fast_tests") else "0"
            env["AGENT_SKIP_PLAN_TESTS"] = "1" if harness.get("skip_plan_tests") else "0"
            env["AGENT_NO_PLAN"] = "1" if harness.get("no_plan") else "0"
            env["AGENT_ASYNC_TESTS"] = "1" if harness.get("async_tests") else "0"
            out = args.out or f"results/seeds_{task}_{model_alias}_seed0.json"
            cmd2 = [
                sys.executable, str(AGENT / "run_seeds.py"),
                "--task", task, "--model", model_alias,
                "--seeds", args.seeds, "--temperature", "0.2",
                "--max-turns", "0", "--max-tokens", "1024",
                "--timeout", "14400", "--out", out,
            ]
            p = subprocess.run(cmd2, cwd=str(AGENT), env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            print(p.stdout[-12000:], flush=True)
            return p.returncode
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
