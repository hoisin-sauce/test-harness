"""Parameter sweep for IQ2_S at ctx=65536 on the functional harness bench.

Each arm runs tools/_quant_harness_bench.py in a fresh subprocess so all
env-derived globals are re-read.  Outputs are written under
buildchain/quant_harness_bench/ with distinct names.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "_quant_harness_bench.py"
PY = ROOT / "buildchain" / "gui-venv" / "Scripts" / "python.exe"

ARMS = [
    ("d6", {"QBENCH_DRAFT": "6", "QBENCH_NP": "10"}),
    ("d3", {"QBENCH_DRAFT": "3", "QBENCH_NP": "10"}),
    ("d4", {"QBENCH_DRAFT": "4", "QBENCH_NP": "10"}),
    ("d8", {"QBENCH_DRAFT": "8", "QBENCH_NP": "10"}),
    ("d8_np8", {"QBENCH_DRAFT": "8", "QBENCH_NP": "8"}),
]


def main() -> int:
    ok = True
    for name, extra in ARMS:
        env = dict(os.environ)
        env.update({
            "QBENCH_VARIANTS": "iq2_s",
            "QBENCH_CTX": "65536",
            "QBENCH_OUT": f"quant_params_s_ctx65k_{name}.json",
        })
        env.update(extra)
        print(f"SWEEP_START {name} {extra}", flush=True)
        t0 = time.time()
        r = subprocess.run([str(PY), str(SCRIPT)], cwd=str(ROOT), env=env)
        print(f"SWEEP_DONE {name} rc={r.returncode} wall_s={time.time()-t0:.1f}",
              flush=True)
        if r.returncode != 0:
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
