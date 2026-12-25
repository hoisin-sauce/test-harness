"""Single-stream real-prompt depth sweep for DFlash2 (Q4_K drafter)."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
BENCH = ROOT / "tools" / "bench_basalt_aggregate.py"
PROMPT = ROOT / "results" / "prompt_dumps_t20" / "prompt_00003.json"
Q4K = ROOT / "buildchain" / "stq_bench" / "dflash2_q4k.gguf"

CASES = ["dflash21", "dflash22", "dflash24", "dflash25"]

for arm in CASES:
    env = dict(os.environ)
    env["PROMPT_FILE"] = str(PROMPT)
    env["ARMS"] = arm
    env["WITH_BASELINE"] = "0"
    env["DFLASH2_DRAFT_GGUF"] = str(Q4K)
    env["LLAMA_SPEC_TIMING"] = "1"
    out = f"ab_{arm}_q4k.json"
    print(f"=== RUN {arm} q4k ===", flush=True)
    r = subprocess.run([PY, str(BENCH), "7800", "512", "1", "2", out], env=env)
    print(f"=== {arm} rc={r.returncode} ===", flush=True)
    p = ROOT / "buildchain" / "basalt_bench" / out
    if p.exists():
        d = json.loads(p.read_text())
        for row in d.get("rows", []):
            print("RESULT", arm, row.get("rep"),
                  row.get("mean_agent_decode_tok_s"), row.get("draft_n_sum"),
                  row.get("draft_accepted_sum"), flush=True)
