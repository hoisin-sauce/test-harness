#!/usr/bin/env python3
"""Minimal MTP/DFlash2 draft-acceptance probe: one server, one short request.

Prints the draft_n / draft_n_accepted timings so tree-vs-drafter questions
(answered by acceptance rate) can be probed in minutes instead of full
matrix runs.

Usage: python tools/probe_mtp_acceptance.py --exe PATH --draft PATH [--spec draft-mtp] [--depth 7]
Env GPU work: run under `gpuq run --deferred-gpu`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = (ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
         / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--spec", default="draft-mtp")
    ap.add_argument("--depth", type=int, default=7)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--tokens", type=int, default=96)
    args = ap.parse_args()

    tag = os.environ.get("PROBE_TAG", "")
    suffix = f"_{tag}" if tag else ""
    log_path = ROOT / "buildchain" / "basalt_bench" / "server" / f"probe_{Path(args.exe).parent.name}_{args.spec}{suffix}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    cmd = [args.exe, "-m", str(MODEL), "-ngl", "99", "-dev", "ROCm0", "-c", "8192", "-b", "512",
           "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja",
           "--port", str(args.port), "--host", "127.0.0.1",
           "--spec-type", args.spec, "--spec-draft-n-max", str(args.depth), "-md", args.draft]
    env = dict(os.environ)
    rocm = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
    env["PATH"] = f"{rocm / 'bin'};{rocm / 'lib' / 'llvm' / 'bin'};{env.get('PATH', '')}"
    print("starting server:", " ".join(cmd[:2]), "...", args.spec, args.depth, flush=True)
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(Path(args.exe).parent), env=env)
    ok = False
    try:
        for _ in range(300):
            time.sleep(2)
            if p.poll() is not None:
                print("SERVER EXITED early, code", p.returncode)
                log.close()
                print(open(log_path, encoding="utf-8", errors="replace").read()[-2000:])
                return
            try:
                st = json.load(urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2))
                if st.get("status") == "ok" or st.get("slots_idle"):
                    ok = True
                    break
            except Exception:
                pass
        print("listening:", ok)
        if ok:
            body = json.dumps({"messages": [{"role": "user", "content": "List the numbers 1 to 20 separated by spaces."}],
                               "max_tokens": args.tokens, "temperature": 0, "cache_prompt": False}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                         data=body, headers={"Content-Type": "application/json"})
            t0 = time.time()
            out = json.load(urllib.request.urlopen(req, timeout=1200))
            wall = time.time() - t0
            tm = out.get("timings") or {}
            print(json.dumps({"wall_s": round(wall, 2),
                              "prompt_n": tm.get("prompt_n"), "predicted_n": tm.get("predicted_n"),
                              "predicted_per_second": tm.get("predicted_per_second"),
                              "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted")}))
            acc = tm.get("draft_n_accepted") or 0
            tot = tm.get("draft_n") or 0
            print(f"ACCEPTANCE: {acc}/{tot} = {acc / tot if tot else 0:.4f}")
    finally:
        p.terminate()
        time.sleep(3)
        p.kill()


if __name__ == "__main__":
    main()
