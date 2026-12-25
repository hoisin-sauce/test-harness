"""Interleaved A/B of two or more engines.

Repeats are alternated within a single job (ours, base, ours, base, ...) so
machine-state drift affects all arms equally. Cross-job drift is much larger
than within-job variance on this box, so interleaving is the only clean way to
compare builds.

Config entries may carry {"arms": {"tag": "path/to/llama-server.exe", ...}}.
"""
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bench_model as bm  # noqa: E402

REPS = int(os.environ.get("AB_REPS", "3"))
DEFAULT_ARMS = {"ours": str(bm.OURS), "base": str(bm.BASE)}


def run_once(cfg, tag, exe_path):
    r = bm.run({**cfg, "exe_path": exe_path, "label": f"{cfg['label']}-{tag}"})
    if not r.get("ok"):
        return None
    return {"prefill": r["prefill_tok_s"], "decode": r["decode_tok_s"],
            "wall": r["wall_s"]}


if __name__ == "__main__":
    cfgs = json.loads(Path(os.environ["AB_CONFIGS"]).read_text(encoding="utf-8"))
    for cfg in cfgs:
        arms = cfg.get("arms", DEFAULT_ARMS)
        rows = {tag: [] for tag in arms}
        for rep in range(REPS):
            for tag, exe_path in arms.items():
                r = run_once(cfg, tag, exe_path)
                if r:
                    rows[tag].append(r)
        out = {"label": cfg["label"], "reps": REPS, "arms": {}}
        for tag, vals in rows.items():
            if not vals:
                out["arms"][tag] = {"n": 0}
                continue
            out["arms"][tag] = {
                "n": len(vals),
                "prefill": round(statistics.mean(v["prefill"] for v in vals), 1),
                "decode": round(statistics.mean(v["decode"] for v in vals), 2),
                "wall": round(statistics.mean(v["wall"] for v in vals), 2),
            }
        ref = next(iter(rows))
        if all(rows[t] for t in rows) and len(rows) > 1:
            n = min(len(v) for v in rows.values())
            deltas = {}
            for tag in rows:
                if tag == ref:
                    continue
                deltas[tag + "_vs_" + ref] = {
                    "prefill": round(100 * statistics.mean(
                        (rows[tag][i]["prefill"] - rows[ref][i]["prefill"]) / rows[ref][i]["prefill"]
                        for i in range(n)), 1),
                    "decode": round(100 * statistics.mean(
                        (rows[tag][i]["decode"] - rows[ref][i]["decode"]) / rows[ref][i]["decode"]
                        for i in range(n)), 1),
                    "wall": round(100 * statistics.mean(
                        (rows[tag][i]["wall"] - rows[ref][i]["wall"]) / rows[ref][i]["wall"]
                        for i in range(n)), 1),
                }
            out["paired_delta_pct"] = deltas
        print(json.dumps(out), flush=True)
