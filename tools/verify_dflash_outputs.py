#!/usr/bin/env python3
"""Verify speculative outputs are token-identical to no-spec greedy outputs.

Starts the server with optional spec config, sends fixed greedy prompts, returns
the generated content + token ids. Run once per arm in the same GPU job and
compare the JSON files.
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

PROMPTS = [
    "List the numbers 1 to 20 separated by spaces.",
    "Write a Python function that returns the nth Fibonacci number, with a short docstring.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--draft", default="")
    ap.add_argument("--spec", default="")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    log_path = ROOT / "buildchain" / "basalt_bench" / "server" / f"verify_{args.tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    cmd = [args.exe, "-m", str(MODEL), "-ngl", "99", "-dev", "ROCm0", "-c", "8192", "-b", "512",
           "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja",
           "--port", str(args.port), "--host", "127.0.0.1"]
    if args.spec:
        cmd += ["--spec-type", args.spec, "--spec-draft-n-max", str(args.depth), "-md", args.draft]
    env = dict(os.environ)
    rocm = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
    env["PATH"] = f"{rocm / 'bin'};{rocm / 'lib' / 'llvm' / 'bin'};{env.get('PATH', '')}"
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(Path(args.exe).parent), env=env)
    results = []
    try:
        ok = False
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
        print("listening:", ok, flush=True)
        if ok:
            for i, prompt in enumerate(PROMPTS):
                body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                                   "max_tokens": args.tokens, "temperature": 0, "cache_prompt": False}).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                             data=body, headers={"Content-Type": "application/json"})
                out = json.load(urllib.request.urlopen(req, timeout=1200))
                tm = out.get("timings") or {}
                results.append({
                    "prompt": i,
                    "content": out["choices"][0]["message"]["content"],
                    "predicted_n": tm.get("predicted_n"),
                    "predicted_per_second": tm.get("predicted_per_second"),
                    "draft_n": tm.get("draft_n"),
                    "draft_n_accepted": tm.get("draft_n_accepted"),
                })
                print("PROMPT", i, "n=", tm.get("predicted_n"), "tok/s=", tm.get("predicted_per_second"),
                      "draft=", tm.get("draft_n"), "acc=", tm.get("draft_n_accepted"), flush=True)
    finally:
        p.terminate()
        time.sleep(3)
        p.kill()
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
