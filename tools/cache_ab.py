"""Run the T20 harness under three cache settings and decompose each run into
prefill / decode / other, so the offset against the prefill saving is explicit.

  A  no cache
  B  --cache-ram 2048
  C  --cache-ram 2048 --cache-idle-slots

Each run's server log is copied aside, then parsed for the exact prefill and
decode aggregates and for how many prompt tokens were actually processed.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
LOG = ROOT / "results" / "qwen4_task_server.log"
PY = r"Z:\ivy-harness\research\.venv314\Scripts\python.exe"
GPUQ = r"Z:\gpu-schedule\bin\gpuq.cmd"

BASE_ENV = {
    "TASK": "t20_errors_simple", "TEMP": "0.2",
    "AGENT_COMPACT_TARGETS": "1", "AGENT_FAST_TESTS": "1",
    "AGENT_SKIP_PLAN_TESTS": "1", "AGENT_NO_PLAN": "1",
    "AGENT_ASYNC_TESTS": "1", "QWEN4_UB": "256", "QWEN4_B": "512",
}

ARMS = [
    ("A-nocache", {"AGENT_CACHE_PROMPT": "0", "QWEN4_CRAM": "0"}),
    ("B-cache",   {"AGENT_CACHE_PROMPT": "1", "QWEN4_CRAM": "2048"}),
    ("C-idle",    {"AGENT_CACHE_PROMPT": "1", "QWEN4_CRAM": "2048", "QWEN4_CACHE_IDLE": "1"}),
]


def parse(log_path):
    txt = Path(log_path).read_text(encoding="utf-8", errors="replace")
    p = re.findall(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", txt)
    e = re.findall(r"\|\s{2,}eval time =\s*([\d.]+) ms /\s*(\d+) tokens", txt)
    pt = sum(float(a) for a, _ in p) / 1000.0
    pn = sum(int(b) for _, b in p)
    et = sum(float(a) for a, _ in e) / 1000.0
    en = sum(int(b) for _, b in e)
    return {"prefill_s": round(pt, 1), "prefill_tok": pn,
            "decode_s": round(et, 1), "decode_tok": en,
            "decode_tok_s": round(en / et, 1) if et else 0,
            "model_s": round(pt + et, 1),
            "requests": len(p)}


def main():
    out = {}
    for name, extra in ARMS:
        env = {**BASE_ENV, **extra}
        cmd = [GPUQ, "run", "--name", f"cache-ab-{name}", "--timeout", "2400"]
        for k, v in env.items():
            cmd += ["--env", f"{k}={v}"]
        cmd += ["--", PY, str(ROOT / "tools" / "qwen4_task.py")]
        t0 = time.time()
        p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        wall = round(time.time() - t0, 1)
        row = None
        for line in p.stdout.splitlines():
            if line.startswith("ROW "):
                row = json.loads(line[4:])
        saved = ROOT / "results" / f"cache_ab_{name}.log"
        if LOG.exists():
            shutil.copy2(LOG, saved)
        d = parse(saved) if saved.exists() else {}
        d.update({"wall_s": wall, "row": row})
        if row and d.get("model_s"):
            d["other_s"] = round(row["wall_s"] - d["model_s"], 1)
        out[name] = d
        print(json.dumps({name: d}), flush=True)
    (ROOT / "results" / "cache_ab.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
