"""Correctness check for DFlash2 drafting under --kv-unified:
same prompt, greedy, generate N tokens with spec off vs draft-dflash2 depth 7;
verification is lossless only if the token streams match.

One gpuq job (GPU work); starts both servers sequentially on the same port.
Usage: python tools/probe_unified_dflash2.py [--exe PATH] [--tokens 96]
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
PLE = MODEL.with_name("Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf")
DFLASH2 = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "DFlash2" / "Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
BUNDLE = ROOT / "buildchain" / "build-hip-basalt-bundle"
PROMPT = "List the numbers 1 to 20 separated by spaces."


def run_once(exe: Path, tag: str, spec: str | None, port: int, tokens: int):
    log = ROOT / "buildchain" / "basalt_bench" / "server" / f"probe_unified_{tag}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    lf = open(log, "w", encoding="utf-8", errors="replace")
    cmd = [str(exe), "-m", str(MODEL), "--ple", str(PLE), "-ngl", "99", "-dev", "ROCm0",
           "-c", "8192", "-b", "1024", "-fa", "on", "-ctk", "q8_0", "-ctv", "q5_1",
           "--kv-unified", "--cache-ram", "0", "--jinja",
           "--port", str(port), "--host", "127.0.0.1"]
    if spec:
        cmd += ["--spec-type", "draft-dflash2", "--spec-draft-n-max", "7", "-md", str(DFLASH2)]
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(exe.parent))
    try:
        ok = False
        for _ in range(300):
            time.sleep(2)
            if p.poll() is not None:
                raise RuntimeError(f"server exited {p.returncode}")
            try:
                st = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2))
                if st.get("status") == "ok" or st.get("slots_idle"):
                    ok = True
                    break
            except Exception:
                pass
        if not ok:
            raise RuntimeError("server did not become healthy")
        body = json.dumps({"messages": [{"role": "user", "content": PROMPT}],
                           "max_tokens": tokens, "temperature": 0, "top_k": 1,
                           "seed": 1, "cache_prompt": False}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data=body, headers={"Content-Type": "application/json"})
        t0 = time.time()
        out = json.load(urllib.request.urlopen(req, timeout=1200))
        wall = time.time() - t0
        tm = out.get("timings") or {}
        content = (out.get("choices") or [{}])[0].get("message", {}).get("content", "")
        print(f"[{tag}] wall {wall:.1f}s agg {tm.get('predicted_per_second')} draft_n {tm.get('draft_n')} "
              f"accepted {tm.get('draft_n_accepted')}", flush=True)
        return content, tm
    finally:
        p.terminate()
        time.sleep(3)
        p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--exe", default=str(BUNDLE / "llama-server.exe"))
    args = ap.parse_args()
    exe = Path(args.exe)
    print("exe:", exe)
    txt_no, tm_no = run_once(exe, "nospec", None, 8095, args.tokens)
    txt_df, tm_df = run_once(exe, "dflash27", "dflash2", 8095, args.tokens)
    print("--- nospec text ---")
    print(txt_no[:400])
    print("--- dflash27 text ---")
    print(txt_df[:400])
    same = txt_no == txt_df
    print("TEXTS IDENTICAL:", same)
    if not same:
        # find first differing char
        for i, (a, b) in enumerate(zip(txt_no, txt_df)):
            if a != b:
                print(f"first diff at char {i}: {txt_no[max(0,i-30):i+30]!r} vs {txt_df[max(0,i-30):i+30]!r}")
                break


if __name__ == "__main__":
    main()
