"""Reversed A/B (Q4K, Q8, nospec) with preserved logs + functional output check."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
BENCH = ROOT / "tools" / "bench_basalt_aggregate.py"
VERIFY = ROOT / "tools" / "verify_dflash_outputs.py"
PROMPT = ROOT / "results" / "prompt_dumps_t20" / "prompt_00003.json"
EXE = ROOT / "buildchain" / "build-hip-basalt-bundle" / "llama-server.exe"
Q8 = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "DFlash2" / "Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
Q4K = ROOT / "buildchain" / "stq_bench" / "dflash2_q4k.gguf"
SRV = ROOT / "buildchain" / "basalt_bench" / "server"

CASES = [
    ("ab2_q4k", "dflash23", Q4K),
    ("ab2_q8", "dflash23", Q8),
    ("ab2_nospec", "nospec", Q8),
]

for name, arm, drafter in CASES:
    env = dict(os.environ)
    env["PROMPT_FILE"] = str(PROMPT)
    env["ARMS"] = arm
    env["WITH_BASELINE"] = "0"
    env["DFLASH2_DRAFT_GGUF"] = str(drafter)
    env["LLAMA_SPEC_TIMING"] = "1"
    out = f"{name}.json"
    print(f"=== RUN {name} arm={arm} drafter={drafter.name} ===", flush=True)
    r = subprocess.run([PY, str(BENCH), "7800", "512", "1", "2", out], env=env)
    print(f"=== {name} rc={r.returncode} ===", flush=True)
    log = SRV / f"basalt_{arm}-exec.log"
    if log.exists():
        shutil.copyfile(log, SRV / f"{name}-exec.log")
    p = ROOT / "buildchain" / "basalt_bench" / out
    if p.exists():
        d = json.loads(p.read_text())
        for row in d.get("rows", []):
            print("RESULT", name, row.get("rep"),
                  row.get("mean_agent_decode_tok_s"), row.get("draft_n_sum"),
                  row.get("draft_accepted_sum"), flush=True)

# functional check: same greedy outputs as nospec
VS = [
    ("nospec", "", ""),
    ("q8", "draft-dflash2", Q8),
    ("q4k", "draft-dflash2", Q4K),
]
for i, (tag, spec, drafter) in enumerate(VS):
    out = ROOT / "buildchain" / "basalt_bench" / f"verify_{tag}.json"
    cmd = [PY, str(VERIFY), "--exe", str(EXE), "--tag", tag, "--port", str(8090 + i),
           "--tokens", "128", "--out", str(out)]
    if spec:
        cmd += ["--spec", spec, "--draft", str(drafter), "--depth", "3"]
    print("=== VERIFY", tag, "===", flush=True)
    subprocess.run(cmd)
    if out.exists():
        print("VERIFY_RESULT", tag, out.read_text(encoding="utf-8")[:1200], flush=True)
