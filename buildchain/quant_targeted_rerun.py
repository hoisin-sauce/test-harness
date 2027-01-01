"""Targeted rerun: fixed retrieval prompt + repeated code k8 aggregate arms.

Runs all four quant/context variants with the same server settings as
quant_xs_96k_bench.py:
  - single-stream fixed retrieval (short exact tag + long tag list)
  - aggregate code k8 g256 and g512, 3 repeats each
  - records branch acceptance, decode-step timing, and max-wall aggregate

Output:
  buildchain/quant_targeted_rerun/result.json
  buildchain/quant_targeted_rerun/progress.jsonl
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "buildchain"))
sys.path.insert(0, str(ROOT / "tools"))

OUT_DIR = ROOT / "buildchain" / "quant_targeted_rerun"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "result.json"
PROGRESS_PATH = OUT_DIR / "progress.jsonl"
RUNTIME_BASE = OUT_DIR / "runtime"
RUNTIME_BASE.mkdir(parents=True, exist_ok=True)

BUDGET_S = float(os.environ.get("RERUN_BUDGET_S", "1500"))
REPEATS = int(os.environ.get("RERUN_REPEATS", "3"))
START_TIME = time.time()

import quant_xs_96k_bench as qb  # noqa: E402
import longscope_twoagent as ta  # noqa: E402


def budget_left() -> float:
    return BUDGET_S - (time.time() - START_TIME)


def save_partial(result: dict) -> None:
    tmp = OUT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    tmp.replace(OUT_PATH)


def progress(entry: dict) -> None:
    entry = {"t_s": round(time.time() - START_TIME, 1), **entry}
    with open(PROGRESS_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")
    print(json.dumps(entry, default=str), flush=True)


def make_retrieval_prompt(kind: str, chars: int = 32000) -> tuple[str, str]:
    lines = ["You are reading a structured record log. Answer the question at the end.", ""]
    i = 0
    while sum(len(x) + 1 for x in lines) < chars:
        lines.append(
            f"Record {i:04d}: asset tag ALPHA-{i:04d} belongs to module {i % 8} "
            f"and was checked on day {i % 28}."
        )
        i += 1
    if kind == "short":
        lines += [
            "",
            "Question: What is the asset tag for module 3 in record 0395?",
            "Answer with the exact tag only.",
        ]
        expected = "ALPHA-0395"
    else:
        lines += [
            "",
            "Question: List the asset tags for records 0300 through 0395, one per line.",
            "Answer with the exact tags only.",
        ]
        expected = "ALPHA-0300 ... ALPHA-0395"
    return "\n".join(lines)[:chars + 600], expected


def single_request(port: int, prompt: str, gen: int, label: str, expected: str) -> dict:
    try:
        ta.slot_action(port, 0, "erase", "", timeout=60.0)
    except Exception:
        pass
    t0 = time.time()
    reply = ta._post(port, prompt, gen, timeout=1200, slot=0)
    wall = time.time() - t0
    tm = reply.get("timings") or {}
    return {
        "prompt_type": label,
        "gen_tokens": gen,
        "expected": expected,
        **qb._timing_row(tm, wall),
        "error": reply.get("error"),
        "text_tail": (reply.get("tail") or "")[:800],
    }


def add_aggregate_stats(arm: dict) -> None:
    rows = arm.get("rows") or []
    ms_steps = []
    decode_rates = []
    max_decode_ms = 0.0
    for row in rows:
        try:
            dn = float(row.get("draft_n") or 0)
            pms = float(row.get("predicted_ms") or 0)
            if dn > 0 and pms > 0:
                ms_steps.append(pms / (dn / 6.0))
                max_decode_ms = max(max_decode_ms, pms)
            decode_rates.append(float(row.get("predicted_per_second") or 0.0))
        except (TypeError, ValueError):
            continue
    arm["ms_per_step_est_mean"] = round(statistics.mean(ms_steps), 2) if ms_steps else None
    arm["ms_per_step_est_max"] = round(max(ms_steps), 2) if ms_steps else None
    arm["max_decode_ms"] = round(max_decode_ms, 1) if max_decode_ms else None
    arm["min_branch_decode_tok_s"] = round(min(decode_rates), 2) if decode_rates else None


def run_variant(name: str, model_dir: str, model_stem: str, ctx: int, result: dict) -> dict:
    for key in ("HARNESS_CTX", "HARNESS_MODEL", "HARNESS_PLE"):
        os.environ.pop(key, None)
    os.environ["HARNESS_CTX"] = str(ctx)
    mdir = qb.MODEL_ROOT / model_dir
    os.environ["HARNESS_MODEL"] = str(mdir / f"{model_stem}-00001-of-00002.gguf")
    os.environ["HARNESS_PLE"] = str(mdir / f"{model_stem}-00002-of-00002.gguf")

    log_base = RUNTIME_BASE / name
    rt = ta.SharedRuntime.from_env(log=log_base)
    rt.slot_save_dir = OUT_DIR / f"slots_{name}"
    rt.slot_save_dir.mkdir(parents=True, exist_ok=True)
    out: dict = {
        "variant": name,
        "ctx": ctx,
        "model_dir": model_dir,
        "status": "starting",
        "single_stream": [],
        "aggregate": [],
    }
    result["variants"].append(out)
    save_partial(result)
    try:
        rt.start()
        pid = int(rt.exec_proc.pid)
        out["server_pid"] = pid
        out["after_load_ps"] = qb.ps_sample(pid)
        out["status"] = "running"
        save_partial(result)
        progress({"variant": name, "stage": "loaded", "after_load_ps": out["after_load_ps"]})

        # Warm up graph allocation and one short decode before the measured retrieval requests.
        try:
            ta.slot_action(rt.port, 0, "erase", "", timeout=60.0)
        except Exception:
            pass
        try:
            warm = ta._post(rt.port, "Write one short sentence about caching.", 32,
                            timeout=600, slot=0)
            out["warmup"] = {"timings": warm.get("timings"), "error": warm.get("error")}
        except Exception as exc:
            out["warmup"] = {"error": str(exc)[:200]}
        save_partial(result)

        for label, kind in (("retrieval_fixed_short", "short"),
                            ("retrieval_fixed_list", "list")):
            if budget_left() < 60:
                out.setdefault("budget_skipped", []).append(label)
                break
            prompt, expected = make_retrieval_prompt(kind)
            row = single_request(rt.port, prompt, 256, label, expected)
            out["single_stream"].append(row)
            save_partial(result)
            progress({
                "variant": name,
                "stage": "single",
                "name": label,
                "prompt_n": row.get("prompt_n"),
                "prompt_per_second": row.get("prompt_per_second"),
                "predicted_n": row.get("predicted_n"),
                "predicted_per_second": row.get("predicted_per_second"),
                "draft_acceptance": row.get("draft_acceptance"),
                "text_tail": row.get("text_tail"),
            })

        out["after_single_ps"] = qb.ps_sample(pid)
        save_partial(result)

        specs = qb.aggregate_specs()
        code_base = next(base for tag, _k, base, _decode in specs if tag == "code_k8_g256")
        for arm_name, decode in (("code_k8_g256", 256), ("code_k8_g512", 512)):
            for rep in range(REPEATS):
                if budget_left() < 90:
                    out.setdefault("budget_skipped", []).append(f"{arm_name}:rep{rep}")
                    break
                tag = f"{name}_{arm_name}_{rep}"
                arm = qb.aggregate_arm(rt.port, tag, 8, code_base, decode=decode, draft_n=6)
                arm["name"] = arm_name
                arm["rep"] = rep
                add_aggregate_stats(arm)
                out["aggregate"].append(arm)
                out["after_aggregate_ps"] = qb.ps_sample(pid)
                save_partial(result)
                progress({
                    "variant": name,
                    "stage": "aggregate",
                    "name": arm_name,
                    "rep": rep,
                    "prime_n": arm.get("prime", {}).get("prompt_n"),
                    "predicted_n_sum": arm.get("predicted_n_sum"),
                    "mean_agent_decode_tok_s": arm.get("mean_agent_decode_tok_s"),
                    "aggregate_decode_tok_s": arm.get("aggregate_decode_tok_s"),
                    "aggregate_wall_tok_s": arm.get("aggregate_wall_tok_s"),
                    "draft_acceptance": arm.get("draft_acceptance"),
                    "ms_per_step_est_mean": arm.get("ms_per_step_est_mean"),
                    "max_decode_ms": arm.get("max_decode_ms"),
                })

        out["status"] = "done"
        out["elapsed_s"] = round(time.time() - START_TIME, 1)
        save_partial(result)
        progress({"variant": name, "stage": "variant_done", "elapsed_s": out["elapsed_s"]})
    except Exception as exc:
        out["status"] = "error"
        out["error"] = str(exc)[:400]
        save_partial(result)
        progress({"variant": name, "stage": "error", "error": out["error"]})
    finally:
        try:
            rt.stop()
        except Exception as exc:
            out["stop_error"] = str(exc)[:200]
        save_partial(result)
    return out


def main() -> int:
    variants = [
        ("xxs_131k", "UD-IQ2_XXS", "Qwen4-35B-A3B-UD-IQ2_XXS", 131072),
        ("xxs_96k", "UD-IQ2_XXS", "Qwen4-35B-A3B-UD-IQ2_XXS", 98304),
        ("xs_96k", "UD-IQ2_XS", "Qwen4-35B-A3B-UD-IQ2_XS", 98304),
        ("xs_65k", "UD-IQ2_XS", "Qwen4-35B-A3B-UD-IQ2_XS", 65536),
    ]
    result: dict = {
        "started_at": time.time(),
        "budget_s": BUDGET_S,
        "repeats": REPEATS,
        "variants": [],
    }
    PROGRESS_PATH.write_text("", encoding="utf-8")
    save_partial(result)
    try:
        for name, model_dir, model_stem, ctx in variants:
            if budget_left() < 120:
                result.setdefault("budget_skipped_variants", []).append(name)
                save_partial(result)
                break
            run_variant(name, model_dir, model_stem, ctx, result)
    finally:
        result["finished_at"] = time.time()
        result["elapsed_s"] = round(time.time() - START_TIME, 1)
        save_partial(result)
        progress({"stage": "all_done", "elapsed_s": result["elapsed_s"]})
        print("WROTE", OUT_PATH, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
