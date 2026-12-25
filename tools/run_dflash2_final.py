"""Final paired A/B: nospec vs dflash22 vs dflash23 (Q4_K drafter), 3 reps each."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
BENCH = ROOT / "tools" / "bench_basalt_aggregate.py"
PROMPT = ROOT / "results" / "prompt_dumps_t20" / "prompt_00003.json"
Q4K = ROOT / "buildchain" / "stq_bench" / "dflash2_q4k.gguf"
SRV = ROOT / "buildchain" / "basalt_bench" / "server"

CASES = [
    ("final_nospec", "nospec"),
    ("final_dflash22_q4k", "dflash22"),
    ("final_dflash23_q4k", "dflash23"),
]

for name, arm in CASES:
    env = dict(os.environ)
    env["PROMPT_FILE"] = str(PROMPT)
    env["ARMS"] = arm
    env["WITH_BASELINE"] = "0"
    env["DFLASH2_DRAFT_GGUF"] = str(Q4K)
    env["LLAMA_SPEC_TIMING"] = "1"
    out = f"{name}.json"
    print(f"=== RUN {name} arm={arm} ===", flush=True)
    subprocess.run([PY, str(BENCH), "7800", "512", "1", "3", out], env=env)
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
