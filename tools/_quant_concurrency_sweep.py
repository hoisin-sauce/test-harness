"""Concurrency sweep for generation speed on the real LS3 harness prompt.

Starts the server once per model, then for each k (concurrent branch streams)
erases all slots and runs one harness-act phase with n_act generated tokens per
branch.  Writes buildchain/quant_harness_bench/quant_concurrency_sweep.json and
prints concise CONC_ARM lines.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

# Defaults before importing the benchmark module (which reads env at import).
os.environ.setdefault("QBENCH_CTX", "131072")
os.environ.setdefault("QBENCH_NP", "10")
os.environ.setdefault("QBENCH_DRAFT", "8")
os.environ.setdefault("QBENCH_ACT_N", "600")

import _quant_harness_bench as qb  # noqa: E402

ta = qb.ta
lt = qb.lt

KS = [int(x) for x in os.environ.get(
    "QCONC_KS", "1,2,3,4,5,6,8,10").split(",") if x.strip()]
VARIANTS = [x.strip() for x in os.environ.get(
    "QCONC_VARIANTS", "iq2_xxs,iq2_s").split(",") if x.strip()]
N_ACT = int(os.environ.get("QBENCH_ACT_N", "600"))
CTX = int(os.environ.get("QBENCH_CTX", "131072"))


def erase_all(port: int, np_: int) -> None:
    for s in range(np_):
        try:
            ta.slot_action(port, s, "erase", "", timeout=120.0)
        except Exception:
            pass


def main() -> int:
    out_dir = qb.BUILDCHAIN / "quant_harness_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    ws = qb.ROOT.parent / "whack-26"
    task = lt.load_task("ls3")
    phases = sorted(task.get("phases") or [], key=lambda p: int(p.get("id", 0)))[:1]
    port = int(os.environ.get("HARNESS_EXEC_PORT", "8091"))
    all_out = {"ks": KS, "n_act": N_ACT, "ctx": CTX, "variants": {}}

    for variant in VARIANTS:
        model, ple = qb.VARIANTS[variant]
        npar = int(os.environ.get("QBENCH_NP", "10"))
        mtp_on = os.environ.get("QCONC_MTP", "1") != "0"
        draft = int(os.environ.get("QBENCH_DRAFT", "8")) if mtp_on else 0
        if variant == "iq2_s":
            vctx = int(os.environ.get("QCONC_S_CTX", "65536"))
        else:
            vctx = CTX
        os.environ["HARNESS_CTX"] = str(vctx)
        os.environ["HARNESS_NP"] = str(npar)
        os.environ["HARNESS_DRAFT_N"] = str(draft)
        log = out_dir / f"concurrency_{variant}.log"
        print(f"CONC_VARIANT_START {variant} ctx={vctx} np={npar} draft={draft} "
              f"n_act={N_ACT} ks={KS}", flush=True)
        proc = None
        try:
            t0 = time.time()
            proc = ta.start(port, vctx, model, ple, log, npar=npar, mtp=mtp_on)
            load_s = round(time.time() - t0, 2)
            res = {
                "variant": variant, "ctx": vctx, "np": npar, "draft": draft,
                "mtp": mtp_on, "n_act": N_ACT, "load_s": load_s,
                "vram_after_load": qb.ps_sample(proc.pid), "arms": [],
            }
            for k in KS:
                erase_all(port, npar)
                try:
                    out = qb.run_harness_act_bench(port, ws, task, phases, N_ACT,
                                                   k=k, pid=proc.pid)
                except BaseException as exc:
                    arm = {"k": k, "error": repr(exc)[:400]}
                    res["arms"].append(arm)
                    print("CONC_ARM", json.dumps({"variant": variant, "k": k,
                                                  "error": arm["error"]}),
                          flush=True)
                    if proc.poll() is not None:
                        break
                    continue
                ph = out["phases"][0]
                s = ph["summary"]
                rows = [{
                    "branch": r.get("branch"), "slot": r.get("slot"),
                    "predicted_n": r.get("predicted_n"),
                    "predicted_per_second": r.get("predicted_per_second"),
                    "prompt_n": r.get("prompt_n"),
                    "prompt_per_second": r.get("prompt_per_second"),
                    "elapsed_s": r.get("elapsed_s"),
                    "draft_n": r.get("draft_n"),
                    "draft_n_accepted": r.get("draft_n_accepted"),
                    "valid_applicable_edits": r.get("valid_applicable_edits"),
                    "applied": r.get("applied"), "rejected": r.get("rejected"),
                    "error": r.get("error"),
                } for r in ph["rows"]]
                arm = {
                    "k": k, "summary": s, "wall_s": ph["wall_s"],
                    "prime": ph["prime"], "fork_ok": ph.get("fork_ok"),
                    "vram": out.get("vram_samples"),
                    "rows": rows,
                }
                res["arms"].append(arm)
                print("CONC_ARM", json.dumps({
                    "variant": variant, "k": k, "agg": s.get("aggregate_decode_tok_s"),
                    "mean": s.get("mean_decode_tok_s"),
                    "prefill": s.get("mean_prompt_tok_s"),
                    "wall_s": ph["wall_s"],
                    "prime_s": ph["prime"].get("wall_s"),
                    "pred": s.get("total_predicted_n"),
                    "valid_rows": s.get("valid_edit_rows"),
                    "rows": s.get("rows"),
                    "errors": sum(1 for r in rows if r.get("error")),
                    "vram": out.get("vram_samples"),
                }), flush=True)
            res["vram_after"] = qb.ps_sample(proc.pid)
            all_out["variants"][variant] = res
        finally:
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except Exception:
                    proc.kill()
                time.sleep(2)
            print(f"CONC_VARIANT_DONE {variant}", flush=True)
    path = out_dir / os.environ.get("QCONC_OUT", "quant_concurrency_sweep.json")
    path.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
