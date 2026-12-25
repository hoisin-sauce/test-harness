"""Raw engine numbers with llama-bench (no server, no harness).

Isolates prefill/decode from the agent so we can compare MoE vs dense on the
same build and hardware.
"""
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
BENCH = ROOT / "buildchain" / "build-hip-9b2-bundle-mmq" / "llama-bench.exe"
MODEL_DIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
QWEN4 = MODEL_DIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MODEL_DIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
QWEN9 = ROOT / "models" / "qwen35-9b" / "Qwen3.5-9B-UD-Q4_K_XL.gguf"

env = dict(os.environ)
env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"

CASES = [
    ("qwen4-35b-moe", QWEN4, [str(PLE)]),
    ("qwen35-9b-dense", QWEN9, []),
]

for label, model, ple in CASES:
    cmd = [str(BENCH), "-m", str(model), "-ngl", "99", "-dev", "ROCm0",
           "-p", "512", "-n", "128", "-r", "2", "-o", "json"]
    if ple:
        cmd += ["--ple", ple[0]]
    proc = subprocess.run(cmd, cwd=str(BENCH.parent), env=env,
                          capture_output=True, text=True, timeout=1800)
    out = proc.stdout.strip()
    try:
        rows = json.loads(out[out.index("["):])
    except Exception:
        print(json.dumps({"label": label, "ok": False,
                          "stderr": proc.stderr[-400:] or out[-400:]}), flush=True)
        continue
    for r in rows:
        print(json.dumps({
            "label": label,
            "test": r.get("n_prompt") and "pp" or "tg",
            "n": r.get("n_prompt") or r.get("n_gen"),
            "tok_s": round(r.get("avg_ts", 0), 1),
            "backend": r.get("backend"),
            "model": r.get("model_filename"),
        }), flush=True)
