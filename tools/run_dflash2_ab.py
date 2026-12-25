"""Single-stream real-prompt A/B: nospec vs dflash2 depth 3 (Q8 drafter vs Q4_K drafter).

Runs bench_basalt_aggregate.py for each arm in one GPU job so clock/thermal are comparable.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
BENCH = ROOT / "tools" / "bench_basalt_aggregate.py"
PROMPT = ROOT / "results" / "prompt_dumps_t20" / "prompt_00003.json"
Q8 = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "DFlash2" / "Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
Q4K = ROOT / "buildchain" / "stq_bench" / "dflash2_q4k.gguf"

CASES = [
    ("ab_nospec", "nospec", Q8),
    ("ab_dflash23_q8", "dflash23", Q8),
    ("ab_dflash23_q4k", "dflash23", Q4K),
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
    p = ROOT / "buildchain" / "basalt_bench" / out
    if p.exists():
        d = json.loads(p.read_text())
        for row in d.get("rows", []):
            print("RESULT", name, row.get("arm"), row.get("rep"),
                  row.get("mean_agent_decode_tok_s"), row.get("draft_n_sum"),
                  row.get("draft_accepted_sum"), flush=True)
