"""Repeated-run variance study.

Same config, fresh server each repeat, so the spread matches how we actually
run A/B experiments. Reports mean / sd / cv / min / max for prefill, decode and
wall, which is the noise floor every future comparison has to clear.
"""
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bench_model as bm  # noqa: E402

REPEATS = int(os.environ.get("VAR_REPEATS", "5"))


def one(cfg):
    res = bm.run(cfg)
    if not res.get("ok"):
        return res
    return {
        "ok": True,
        "prefill": res["prefill_tok_s"],
        "decode": res["decode_tok_s"],
        "wall": res["wall_s"],
        "content_sha": res.get("content_sha"),
        "content_head": res.get("content_head"),
    }


def stats(vals):
    if len(vals) < 2:
        return {"n": len(vals), "mean": vals[0] if vals else None}
    m = statistics.mean(vals)
    sd = statistics.stdev(vals)
    med = statistics.median(vals)
    return {
        "n": len(vals),
        "mean": round(m, 1),
        "median": round(med, 1),
        "sd": round(sd, 2),
        "cv_pct": round(100 * sd / m, 1) if m else None,
        "min": min(vals),
        "max": max(vals),
        "spread_pct": round(100 * (max(vals) - min(vals)) / m, 1) if m else None,
    }


if __name__ == "__main__":
    cfgs = json.loads(Path(os.environ["VAR_CONFIGS"]).read_text(encoding="utf-8"))
    # round-robin: job-level variance is +-4 %, larger than the effects measured,
    # so runs of one arm must not be clustered together
    acc = {cfg["label"]: {"pre": [], "dec": [], "wall": [], "failures": 0, "errors": [], "shas": []}
           for cfg in cfgs}
    for i in range(REPEATS):
        for cfg in cfgs:
            a = acc[cfg["label"]]
            r = one({**cfg, "label": f"{cfg['label']}-r{i}"})
            if not r.get("ok"):
                a["failures"] += 1
                a["errors"].append(str(r.get('error'))[:200])
                continue
            a["pre"].append(r["prefill"])
            a["dec"].append(r["decode"])
            a["wall"].append(r["wall"])
            a["shas"].append(r.get("content_sha"))
    for cfg in cfgs:
        a = acc[cfg["label"]]
        pre, dec, wall = a["pre"], a["dec"], a["wall"]
        failures, errors, shas = a["failures"], a["errors"], a["shas"]
        out = {
            "label": cfg["label"],
            "failures": failures,
            "errors": errors[:2],
            "prefill": stats(pre),
            "decode": stats(dec),
            "wall": stats(wall),
            "content_sha": shas[0] if shas else None,
            "sha_match_all_reps": len(set(shas)) == 1 if shas else None,
        }
        print(json.dumps(out), flush=True)
