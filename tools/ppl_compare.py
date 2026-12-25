"""Perplexity comparison for Qwen4 quants on a fixed code corpus.

llama-perplexity accepts --ple (llama-bench does not), so this is the only
objective quality signal we can get without the full task harness.

Usage: python ppl_compare.py <variant-dir-name> [corpus]
  e.g. python ppl_compare.py UD-IQ2_XXS
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
PPL = ROOT / "tools" / "llama-b13077-rocm" / "llama-perplexity.exe"
MODEL_ROOT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs"
PLE = MODEL_ROOT / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
CORPUS = ROOT / "results" / "ppl_corpus.txt"


def build_corpus(target_bytes=262144):
    if CORPUS.exists() and CORPUS.stat().st_size >= target_bytes:
        return CORPUS
    srcs = sorted((ROOT.parent / "whack-26" / "whack26").rglob("*.py"))
    buf = []
    size = 0
    for p in srcs:
        try:
            t = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        buf.append(t)
        size += len(t)
        if size >= target_bytes:
            break
    CORPUS.parent.mkdir(parents=True, exist_ok=True)
    CORPUS.write_text("".join(buf)[:target_bytes], encoding="utf-8")
    return CORPUS


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "UD-IQ2_XXS"
    model = MODEL_ROOT / variant / f"Qwen4-35B-A3B-{variant}-00001-of-00002.gguf"
    if not model.exists():
        print(json.dumps({"variant": variant, "ok": False, "error": "model missing"}))
        return 2
    corpus = build_corpus()
    cmd = [str(PPL), "-m", str(model), "--ple", str(PLE),
           "-f", str(corpus), "-c", "4096", "--chunks", "32",
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-b", "2048", "-ub", "256", "-fa", "on",
           "-ctk", "q8_0", "-ctv", "q8_0"]
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    p = subprocess.run(cmd, cwd=str(PPL.parent), env=env, text=True,
                       capture_output=True, timeout=7200)
    out = (p.stdout or "") + (p.stderr or "")
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", out)
    res = {"variant": variant, "ok": bool(m)}
    if m:
        res["ppl"] = float(m.group(1))
        res["ppl_err"] = float(m.group(2))
    else:
        res["tail"] = out[-600:]
    print(json.dumps(res), flush=True)
    return 0 if m else 3


if __name__ == "__main__":
    raise SystemExit(main())
