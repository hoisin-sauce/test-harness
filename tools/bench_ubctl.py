"""Is the ubatch cliff MoE-specific or global?

llama-bench on the dense 9B at -ub 256 vs -ub 2048. If the dense model is flat,
the cliff belongs to the MoE (MUL_MAT_ID) path, not to batching in general.
llama-bench cannot load Qwen4 because it rejects --ple.
"""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
BENCH = ROOT / "buildchain" / "build-hip-9b2-bundle-mmq" / "llama-bench.exe"
QWEN9 = ROOT / "models" / "qwen35-9b" / "Qwen3.5-9B-UD-Q4_K_XL.gguf"

env = dict(os.environ)
env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"

for ub in (256, 512, 2048):
    cmd = [str(BENCH), "-m", str(QWEN9), "-ngl", "99", "-dev", "ROCm0",
           "-p", "512", "-n", "64", "-ub", str(ub), "-b", "8192",
           "-r", "2", "-o", "json"]
    p = subprocess.run(cmd, cwd=str(BENCH.parent), env=env,
                       capture_output=True, text=True, timeout=1800)
    try:
        rows = json.loads(p.stdout[p.stdout.index("["):])
    except Exception:
        print(json.dumps({"ub": ub, "ok": False,
                          "err": (p.stderr or p.stdout)[-300:]}), flush=True)
        continue
    for r in rows:
        print(json.dumps({
            "ub": ub,
            "test": "pp" if r.get("n_prompt") else "tg",
            "n": r.get("n_prompt") or r.get("n_gen"),
            "tok_s": round(r.get("avg_ts", 0), 1),
        }), flush=True)
