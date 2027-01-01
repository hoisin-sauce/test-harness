"""Summarize buildchain/plan_quality_bench/result.json (or PQB_RESULT)."""
from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT = ROOT / "buildchain" / "plan_quality_bench" / os.environ.get("PQB_RESULT", "result.json")


def fmt(v, digits=2):
    if v is None:
        return "-"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def mean(xs):
    return statistics.mean(xs) if xs else None


def main() -> int:
    d = json.loads(RESULT.read_text(encoding="utf-8"))
    print("path", d.get("path"), "task_set", d.get("task_set"), "tag", d.get("tag"),
          "elapsed_s", d.get("elapsed_s"), "budget_s", d.get("budget_s"),
          "n_best", d.get("n_best"), "repeats", d.get("repeats"),
          "temp", d.get("temperature"), "top_p", d.get("top_p"), "top_k", d.get("top_k"),
          "n_predict", d.get("n_predict"))
    for v in d.get("variants", []):
        name = v.get("variant")
        print(f"\n=== {name} ctx={v.get('ctx')} status={v.get('status')} elapsed={v.get('elapsed_s')}")
        tasks = v.get("tasks", [])
        if not tasks:
            print(" no tasks", v.get("error"))
            continue
        print(" H=harness structural valid; Q=strict plan quality; C=complex success "
              "(Q + 3/4 phase count + all task-phase files + order + task deps)")
        print(" task                         nbat greedy(H/Q/C) pass1(H/Q/C) "
              "best8(H/Q/C) best7C sel(H/Q/C) wall_s dec_tps acc caps")
        keys = ("g_h", "g_q", "g_c", "p1_h", "p1_q", "p1_c", "b8_h", "b8_q", "b8_c",
                "b7_c", "sel_h", "sel_q", "sel_c", "wall", "dec", "acc", "caps", "errs", "uniq")
        agg = {k: [] for k in keys}
        for t in tasks:
            g = t.get("greedy") or {}
            g_h = bool(g.get("harness_ok"))
            g_q = bool(g.get("success"))
            g_c = bool(g.get("complex_success"))
            if g:
                agg["g_h"].append(g_h)
                agg["g_q"].append(g_q)
                agg["g_c"].append(g_c)
            batches = t.get("batches") or []
            b_summ = [b.get("summary") or {} for b in batches]
            p1_h = [s.get("harness_pass1") for s in b_summ if s.get("harness_pass1") is not None]
            p1_q = [s.get("pass1_success") for s in b_summ if s.get("pass1_success") is not None]
            p1_c = [s.get("pass1_complex") for s in b_summ if s.get("pass1_complex") is not None]
            b8_h = [bool(s.get("best_of_n_oracle_harness")) for s in b_summ]
            b8_q = [bool(s.get("best_of_n_oracle_success")) for s in b_summ]
            b8_c = [bool(s.get("best_of_n_oracle_complex")) for s in b_summ]
            b7_c = [s.get("best_of_7_oracle_complex_rate") for s in b_summ
                    if s.get("best_of_7_oracle_complex_rate") is not None]
            sel_h = [bool(s.get("best_of_n_selected_harness")) for s in b_summ]
            sel_q = [bool(s.get("best_of_n_selected_success")) for s in b_summ]
            sel_c = [bool(s.get("best_of_n_selected_complex")) for s in b_summ]
            walls = [b.get("wall_s") for b in batches if b.get("wall_s") is not None]
            decs = [s.get("mean_decode_tok_s") for s in b_summ if s.get("mean_decode_tok_s") is not None]
            accs = [s.get("mean_acceptance") for s in b_summ if s.get("mean_acceptance") is not None]
            uniq = [s.get("unique_plans") for s in b_summ if s.get("unique_plans") is not None]
            caps = [s.get("length_cap_count") or 0 for s in b_summ]
            errs = [s.get("error_count") or 0 for s in b_summ]
            for key, xs in (("p1_h", p1_h), ("p1_q", p1_q), ("p1_c", p1_c),
                            ("b8_h", b8_h), ("b8_q", b8_q), ("b8_c", b8_c),
                            ("b7_c", b7_c), ("sel_h", sel_h), ("sel_q", sel_q), ("sel_c", sel_c),
                            ("wall", walls), ("dec", decs), ("acc", accs),
                            ("caps", caps), ("errs", errs), ("uniq", uniq)):
                agg[key].extend(xs)
            print(
                f" {t.get('task'):34s} {len(batches):2d}"
                f" {int(g_h)}/{int(g_q)}/{int(g_c)}/{fmt(g.get('score'),0):>2s}"
                f" {fmt(mean(p1_h),2):>5s}/{fmt(mean(p1_q),2):>5s}/{fmt(mean(p1_c),2):>5s}"
                f" {fmt(mean([float(x) for x in b8_h]),2):>4s}/{fmt(mean([float(x) for x in b8_q]),2):>4s}/{fmt(mean([float(x) for x in b8_c]),2):>4s}"
                f" {fmt(mean(b7_c),2):>5s}"
                f" {fmt(mean([float(x) for x in sel_h]),2):>4s}/{fmt(mean([float(x) for x in sel_q]),2):>4s}/{fmt(mean([float(x) for x in sel_c]),2):>4s}"
                f" {fmt(mean(walls),1):>5s} {fmt(mean(decs),1):>5s} {fmt(mean(accs),3):>5s} {sum(caps)}"
            )
        print(
            f" TOTAL greedy H={sum(agg['g_h'])}/{len(agg['g_h'])}"
            f" Q={sum(agg['g_q'])}/{len(agg['g_q'])} C={sum(agg['g_c'])}/{len(agg['g_c'])}"
            f" | batches={len(agg['p1_h'])}"
            f" pass1 H={fmt(mean(agg['p1_h']),3)} Q={fmt(mean(agg['p1_q']),3)} C={fmt(mean(agg['p1_c']),3)}"
            f" | best8 H={fmt(mean([float(x) for x in agg['b8_h']]),3)}"
            f" Q={fmt(mean([float(x) for x in agg['b8_q']]),3)}"
            f" C={fmt(mean([float(x) for x in agg['b8_c']]),3)}"
            f" selH={fmt(mean([float(x) for x in agg['sel_h']]),3)}"
            f" selQ={fmt(mean([float(x) for x in agg['sel_q']]),3)}"
            f" selC={fmt(mean([float(x) for x in agg['sel_c']]),3)}"
            f" | best7C={fmt(mean(agg['b7_c']),3)}"
            f" | wall={fmt(mean(agg['wall']),1)}s dec={fmt(mean(agg['dec']),1)}"
            f" acc={fmt(mean(agg['acc']),3)} uniq={fmt(mean(agg['uniq']),2)}"
            f" caps={sum(agg['caps'])} errs={sum(agg['errs'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
