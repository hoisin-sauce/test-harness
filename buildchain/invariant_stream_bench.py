"""Benchmark: does a separate mutant stream (same prefix, different sampling)
produce better counterexample mutations for invariant tests?

For every invariant the SAME generation prompt is forked into four parallel
streams on shared KV (same prefix), each with its own temperature/top-k/seed.
Tests for validation always come from the `base` stream; mutations come from
each stream in turn, so we can measure mutant diversity and whether the base
tests still catch them.

Run through gpuq only:
  gpuq submit --name inv-stream-bench --notify --cwd ... -- <py> -X utf8 buildchain/invariant_stream_bench.py
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
OUT_DIR = BUILDCHAIN / "adaptive_plan_probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TOOLS = ROOT / "tools"
MODEL_ROOT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs"

os.environ.update({
    "HARNESS_EXE": str(BUILDCHAIN / "build-hip-kvc-opt" / "bin" / "llama-server.exe"),
    "HARNESS_PROFILE": "throughput",
    "HARNESS_KV_UNIFIED": "1",
    "HARNESS_KV": "q8_0",
    "HARNESS_CTK": "q8_0",
    "HARNESS_CTV": "q5_1",
    "GGML_KVC_ATTN": "1",
    "HARNESS_MTP": "1",
    "HARNESS_DRAFT_N": "6",
    "HARNESS_BACKEND_SAMPLING": "0",
    "HARNESS_REQUEST_QUEUE": "1",
    "HARNESS_BLOCK_TABLE": "0",
    "HARNESS_LIVE_EVICT_PAGES": "0",
    "HARNESS_NP": "10",
    "HARNESS_B": "16384",
    "HARNESS_WARMUP": "0",
    "LLAMA_MTP_SHARE_COMPUTE": "1",
    "HARNESS_EXEC_PORT": "8094",
    "HARNESS_SERVER_ARGS": (
        "-lv 4 --ctx-checkpoints 0 --spec-draft-type-k q8_0 "
        "--spec-draft-type-v q5_1 --spec-draft-n-ubatch 64"
    ),
})

sys.path.insert(0, str(TOOLS))
import invariant_tests as it  # noqa: E402
import longscope_twoagent as ta  # noqa: E402

VARIANT = ("xxs_131k", ("UD-IQ2_XXS", "Qwen4-35B-A3B-UD-IQ2_XXS", 131072))
CONFIGS = [
    ("base", {"temperature": 0.3, "top_k": 20, "seed": 0}),
    ("hot", {"temperature": 0.9, "top_k": 40, "seed": 1}),
    ("cold", {"temperature": 0.1, "top_k": 10, "seed": 2}),
    ("wide", {"temperature": 0.6, "top_k": 64, "seed": 3}),
]
CONFIG_MAP = dict(CONFIGS)
INV_PATH = OUT_DIR / "inv_ls3_relations.json"
OUT_PATH = OUT_DIR / "invariant_stream_bench.json"
N_PREDICT = 2400
MAX_N_PREDICT = 4000
FANOUT = 4
START = time.time()


def progress(entry: dict) -> None:
    entry = {"t_s": round(time.time() - START, 1), **entry}
    print(json.dumps(entry, default=str), flush=True)


GPUQ = Path(os.environ.get("GPUQ_BIN", r"Z:\gpu-schedule\bin\gpuq.cmd"))


def gpuq_cmd(*args, timeout: int = 1800) -> bool:
    """Yield/acquire the GPU reservation of the surrounding gpuq job."""
    if not os.environ.get("GPUQ_JOB_ID"):
        progress({"stage": "gpuq_skip", "cmd": list(args),
                  "reason": "not inside a gpuq job"})
        return False
    exe = str(GPUQ) if GPUQ.exists() else "gpuq"
    try:
        r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout)
        ok = r.returncode == 0
        detail = ((r.stdout or "") + (r.stderr or "")).strip()[-300:]
    except Exception as exc:
        ok, detail = False, str(exc)[:300]
    progress({"stage": "gpuq", "cmd": list(args), "ok": ok, "detail": detail})
    return ok


def mut_sig(m: dict) -> str:
    return json.dumps(m.get("edits"), sort_keys=True, default=str)


def chat_with_extension(port: int, msgs: list[dict], cfg: dict) -> dict:
    cap = N_PREDICT
    ext: list[int] = []
    while True:
        res = it.http_chat(port, msgs, cap, **cfg)
        if res.get("finish_reason") == "length" and cap < MAX_N_PREDICT:
            cap = min(MAX_N_PREDICT, cap + 1600)
            ext.append(cap)
            continue
        res["budget_extensions"] = ext
        return res


def main() -> int:
    name, (model_dir, stem, ctx) = VARIANT
    for key in ("HARNESS_CTX", "HARNESS_MODEL", "HARNESS_PLE"):
        os.environ.pop(key, None)
    os.environ["HARNESS_CTX"] = str(ctx)
    mdir = MODEL_ROOT / model_dir
    os.environ["HARNESS_MODEL"] = str(mdir / f"{stem}-00001-of-00002.gguf")
    os.environ["HARNESS_PLE"] = str(mdir / f"{stem}-00002-of-00002.gguf")

    ws = (ROOT.parent / "whack-26").resolve()
    invs = it.normalize_invariants(json.loads(INV_PATH.read_text(encoding="utf-8")))
    result: dict = {
        "started_at": START, "variant": name, "configs": CONFIGS,
        "invariants": [x["id"] for x in invs], "generations": {}, "validation": {},
        "aggregate": {},
    }

    rt = ta.SharedRuntime.from_env(log=OUT_DIR / "stream_bench_runtime")
    rt.slot_save_dir = OUT_DIR / "stream_bench_slots"
    rt.slot_save_dir.mkdir(parents=True, exist_ok=True)
    stopped = False
    try:
        t0 = time.time()
        rt.start()
        progress({"stage": "loaded", "load_s": round(time.time() - t0, 2),
                  "pid": rt.exec_proc.pid})
        # warm once with the first prompt so all four streams share its KV
        msgs0 = it.build_generation_prompt(invs[0], ws, 2)
        it.http_chat(rt.port, msgs0, 16, temperature=0.0, top_k=1, seed=0)

        for inv in invs:
            msgs = it.build_generation_prompt(inv, ws, 2)

            def work(cfg_item):
                cname, cfg = cfg_item
                t = time.time()
                res = chat_with_extension(rt.port, msgs, cfg)
                gen = it.parse_generation(res.get("content") or "")
                tm = res.get("timings") or {}
                return cname, {
                    "generation": gen,
                    "wall_s": round(time.time() - t, 2),
                    "predicted_n": int(tm.get("predicted_n") or 0),
                    "prompt_n": int(tm.get("prompt_n") or 0),
                    "budget_extensions": res.get("budget_extensions") or [],
                    "raw_head": (res.get("content") or "")[:800],
                }

            with ThreadPoolExecutor(max_workers=FANOUT) as ex:
                for cname, rec in ex.map(work, CONFIGS):
                    result["generations"][f"{inv['id']}:{cname}"] = rec
            counts = {}
            for cname, _cfg in CONFIGS:
                g = (result["generations"].get(f"{inv['id']}:{cname}") or {}).get("generation") or {}
                counts[cname] = len(g.get("mutations") or [])
            progress({"stage": "generated", "invariant": inv["id"], "counts": counts})
            (OUT_PATH).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")

        # ---- Release the GPU before CPU-only validation ----
        rt.stop()
        stopped = True
        gpuq_cmd("yield")

        work_root = OUT_DIR / "stream_bench_work"
        work_root.mkdir(parents=True, exist_ok=True)
        for inv in invs:
            base = result["generations"].get(f"{inv['id']}:base", {}).get("generation") or {}
            base_tests = base.get("tests") or []
            for cname, _cfg in CONFIGS:
                gen = result["generations"].get(f"{inv['id']}:{cname}", {}).get("generation") or {}
                muts = gen.get("mutations") or []
                entry = {"n_mutants": len(muts),
                         "n_unique": len({mut_sig(m) for m in muts})}
                if not base_tests or not muts:
                    entry.update({"skipped": True,
                                  "reason": "no base tests" if not base_tests else "no mutants"})
                    result["validation"][f"{inv['id']}:{cname}"] = entry
                    continue
                rec = {"invariant": inv,
                       "generation": {"tests": base_tests, "mutations": muts}}
                vr = it.validate_one(rec, ws, work_root, min_valid_mutants=1)
                entry.update({
                    "valid_mutants": vr["valid_mutants"],
                    "caught_mutants": vr["caught_mutants"],
                    "mutation_score": vr["mutation_score"],
                    "unique_valid": len({mut_sig(m) for m in vr["mutations"] if m["valid"]}),
                })
                result["validation"][f"{inv['id']}:{cname}"] = entry
                progress({"stage": "validated", "key": f"{inv['id']}:{cname}", **entry})
            (OUT_PATH).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")

        # aggregates per config
        agg = {}
        for cname, _cfg in CONFIGS:
            rows = [v for k, v in result["validation"].items()
                    if k.endswith(f":{cname}") and not v.get("skipped")]
            gen_rows = [v for k, v in result["generations"].items()
                        if k.endswith(f":{cname}")]
            pred = sum(int(r.get("predicted_n") or 0) for r in gen_rows)
            wall = sum(float(r.get("wall_s") or 0.0) for r in gen_rows)
            scores = [r["mutation_score"] for r in rows
                      if isinstance(r.get("mutation_score"), (int, float))]
            agg[cname] = {
                "runs": len(rows),
                "mean_unique_valid": round(statistics.mean([r["unique_valid"] for r in rows]), 2) if rows else None,
                "mean_mutation_score": round(statistics.mean(scores), 3) if scores else None,
                "caught_total": sum(r["caught_mutants"] for r in rows),
                "valid_total": sum(r["valid_mutants"] for r in rows),
                "predicted_tokens": pred,
                "wall_s": round(wall, 1),
                "agg_tok_s": round(pred / wall, 2) if wall else None,
            }
        result["aggregate"] = agg
        result["finished_at"] = time.time()
        result["elapsed_s"] = round(time.time() - START, 1)
        OUT_PATH.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        progress({"stage": "all_done", "aggregate": agg})
        print("WROTE", OUT_PATH, flush=True)
    finally:
        if not stopped:
            try:
                rt.stop()
            except Exception as exc:  # pragma: no cover
                progress({"stage": "stop_error", "error": str(exc)[:200]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
