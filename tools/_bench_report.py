import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8", errors="replace"))


def f(x):
    return float(x or 0.0)


def report(batch_path):
    batch = load_json(batch_path)
    print("BATCH", batch.get("task"), "attempts", batch.get("attempts"),
          "parallel", batch.get("parallel"), "runtime_np", batch.get("runtime_np"),
          "batch_elapsed_s", batch.get("elapsed_s"))
    agg = batch.get("aggregate") or {}
    print("AGGREGATE", json.dumps(agg, indent=1))
    rows = []
    for row in batch.get("results") or []:
        out_p = row.get("out")
        if not out_p or not Path(out_p).exists():
            print("missing result", row)
            continue
        d = load_json(out_p)
        ta = d.get("two_agent") or {}
        t = ta.get("timings") or {}
        totals = t.get("totals") or {}
        subs = t.get("subtotals") or {}
        top = d.get("timings") or {}
        wall = f(d.get("elapsed_s")) or f(top.get("attempt_wall_s"))
        print("\n=== ATTEMPT", d.get("attempt"), "outcome", d.get("outcome"),
              "ok", d.get("ok"), "elapsed_s", d.get("elapsed_s"),
              "attempt_wall_s", top.get("attempt_wall_s"))
        print(" top timings:", json.dumps(top))
        print(" two_agent wall", t.get("run_wall_s"), "totals", json.dumps(totals))
        print(" subtotals", json.dumps(subs))
        phases = t.get("phases") or []
        for pt in phases:
            print("  phase", pt.get("phase"),
                  "elapsed", pt.get("elapsed_s"),
                  "ctx", pt.get("context_build_s"),
                  "survey", pt.get("survey_s"),
                  "planner", pt.get("planner_s"),
                  "act", pt.get("act_s"),
                  "retry", pt.get("act_retry_s"),
                  "apply", pt.get("apply_s"),
                  "tests_wall", pt.get("tests_wall_s"),
                  "gate_pytest", pt.get("gate_pytest_s"),
                  "agent_tests", pt.get("agent_tests_s"),
                  "oracle", pt.get("oracle_corpus_s"),
                  "mut", pt.get("mutation_s"),
                  "mut_chk", pt.get("mutation_check_s"),
                  "mut_str", pt.get("mutation_strengthen_s"),
                  "repair", pt.get("repair_s"))
        rows.append({"id": d.get("attempt"), "wall": wall, "totals": totals,
                     "subs": subs, "top": top, "ta_wall": t.get("run_wall_s"),
                     "outcome": d.get("outcome"), "ok": d.get("ok")})
    # aggregate table
    keys = ["design", "planning", "context_build", "survey", "planner", "act",
            "act_retry", "apply", "tests_block", "oracle_corpus", "mutation", "repair"]
    print("\n=== AGGREGATE PER-ATTEMPT AVERAGES / TOTALS ===")
    n = len(rows)
    total_wall = sum(r["wall"] for r in rows)
    print(f"attempts={n} sum_attempt_wall={total_wall:.1f}s batch_elapsed={batch.get('elapsed_s')}s")
    if n:
        print(f"{'bucket':18s} {'sum_s':>9s} {'avg_s':>9s} {'pct_wall':>9s}")
        for k in keys:
            v = sum(f(r["totals"].get(k)) for r in rows)
            print(f"{k:18s} {v:9.1f} {v/n:9.1f} {100*v/total_wall if total_wall else 0:8.1f}%")
        subkeys = ["agent_tests", "gate_pytest", "oracle_eval", "corpus_replay",
                   "mutation_check", "mutation_strengthen", "mutation_strengthen_apply"]
        print("subtotals:")
        for k in subkeys:
            v = sum(f(r["subs"].get(k)) for r in rows)
            print(f"  {k:24s} sum={v:9.1f} avg={v/n:9.1f}")
        for k in ["setup_s", "agent_run_s", "final_gates_s", "final_oracle_eval_s",
                  "final_corpus_replay_s", "final_repair_model_s",
                  "final_gates_after_repair_s"]:
            v = sum(f(r["top"].get(k)) for r in rows)
            print(f"  top {k:24s} sum={v:9.1f} avg={v/n:9.1f}")
        # macro breakdown per attempt (disjoint where possible)
        print("\n=== MACRO BREAKDOWN (sum across attempts) ===")
        def s_total(name):
            return sum(f(r["totals"].get(name)) for r in rows)
        def s_top(name):
            return sum(f(r["top"].get(name)) for r in rows)
        model_plan = s_total("design") + s_total("planning") + s_total("survey") + s_total("planner")
        write_code = s_total("act") + s_total("act_retry") + s_total("apply")
        tests = s_total("tests_block") + s_total("oracle_corpus") + s_total("mutation")
        final_gates = s_top("final_gates_s") + s_top("final_gates_after_repair_s")
        final_oracle = s_top("final_oracle_eval_s") + s_top("final_corpus_replay_s")
        repair = s_total("repair") + s_top("final_repair_model_s")
        setup = s_top("setup_s") + s_total("context_build")
        accounted = model_plan + write_code + tests + final_gates + final_oracle + repair + setup
        other = total_wall - accounted
        for name, v in [("design/survey/planner model calls", model_plan),
                        ("executor act+retry+apply (write code)", write_code),
                        ("per-phase tests block+oracle+mutation", tests),
                        ("final gates (visible+hidden pytest)", final_gates),
                        ("final oracle+corpus replay", final_oracle),
                        ("per-phase+final repair", repair),
                        ("setup+phase context build", setup),
                        ("unaccounted/overhead", other)]:
            print(f"{name:42s} {v:9.1f}s {100*v/total_wall if total_wall else 0:8.1f}%")
        outcomes = {}
        for r in rows:
            outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
        print("outcomes:", outcomes, "ok:", sum(1 for r in rows if r["ok"]))


if __name__ == "__main__":
    report(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "results" / "parallel8_ls3_bench.json"))
