"""Summarize buildchain/quant_harness_prompt_bench/result.json."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT = ROOT / "buildchain" / "quant_harness_prompt_bench" / "result.json"


def fmt(v, digits=1):
    if v is None:
        return "-"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def main() -> int:
    d = json.loads(RESULT.read_text(encoding="utf-8"))
    print("elapsed_s", d.get("elapsed_s"), "budget_s", d.get("budget_s"),
          "n_act", d.get("n_act"), "branches", d.get("branches"))
    for v in d.get("variants", []):
        name = v.get("variant")
        print(f"\n=== {name} ctx={v.get('ctx')} status={v.get('status')} elapsed={v.get('elapsed_s')}")
        prompts = v.get("prompts", [])
        if not prompts:
            print(" no prompts", v.get("error"))
            continue
        print(" task/phase                      valid exp hit applied syn visPass visPassTot pred   pureDec meanDec acc    wall")
        for p in prompts:
            s = p.get("summary", {})
            print(
                f" {p.get('task'):4s} p{p.get('phase')} {str(p.get('goal'))[:22]:22s}"
                f" {s.get('valid_edit_rows',0)}/{s.get('rows',0)}"
                f"  {s.get('expected_file_rows',0)}/{s.get('rows',0)}"
                f"  {s.get('applied_edits',0):3d}"
                f"  {s.get('syntax_error_rows',0)}"
                f"  {s.get('visible_test_pass_rows',0)}/{s.get('visible_test_run_rows',0)}"
                f"  {s.get('visible_test_passed_total',0):3d}"
                f"  {s.get('total_predicted_n',0):5d}"
                f"  {fmt(s.get('pure_decode_agg_tok_s')):7s}"
                f"  {fmt(s.get('mean_decode_tok_s')):6s}"
                f"  {fmt((s.get('mean_acceptance') or 0)*100):5s}%"
                f"  {fmt(p.get('wall_s')):6s}"
            )
        rows = [p.get("summary", {}) for p in prompts]
        total_rows = sum(int(s.get("rows", 0)) for s in rows)
        valid = sum(int(s.get("valid_edit_rows", 0)) for s in rows)
        exp = sum(int(s.get("expected_file_rows", 0)) for s in rows)
        applied = sum(int(s.get("applied_edits", 0)) for s in rows)
        syn = sum(int(s.get("syntax_error_rows", 0)) for s in rows)
        vp = sum(int(s.get("visible_test_pass_rows", 0)) for s in rows)
        vrun = sum(int(s.get("visible_test_run_rows", 0)) for s in rows)
        vpt = sum(int(s.get("visible_test_passed_total", 0)) for s in rows)
        dec = [float(s["pure_decode_agg_tok_s"]) for s in rows if s.get("pure_decode_agg_tok_s")]
        mdec = [float(s["mean_decode_tok_s"]) for s in rows if s.get("mean_decode_tok_s")]
        acc = [float(s["mean_acceptance"]) for s in rows if s.get("mean_acceptance") is not None]
        print(
            f" TOTAL rows={total_rows} valid={valid}/{total_rows} exp={exp}/{total_rows}"
            f" applied={applied} syn_err={syn} vis_pass_rows={vp}/{vrun} vis_tests={vpt}"
            f" pureDec_med={fmt(statistics.median(dec)) if dec else '-'}"
            f" meanDec_med={fmt(statistics.median(mdec)) if mdec else '-'}"
            f" acc_med={fmt((statistics.median(acc) or 0)*100) if acc else '-'}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
