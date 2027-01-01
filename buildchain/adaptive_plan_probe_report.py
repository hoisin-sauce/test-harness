"""Summarize adaptive_plan_probe results for manual grading.

Usage:
  python buildchain/adaptive_plan_probe_report.py buildchain/adaptive_plan_probe/level1_result.json
  ... --plans  # also dump greedy/first-batch plans
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _fmt_vec(v) -> str:
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def candidate_line(c: dict, label: str) -> str:
    h = c.get("hidden") or {}
    chk = c.get("checks") or {}
    missing = h.get("invariant_concepts_missing") or []
    return (
        f"  {label:8s} slot={c.get('slot')} seed={c.get('seed')} "
        f"success={c.get('success')} strong={c.get('strong_success')} "
        f"complex={c.get('complex_success')} base={c.get('score')} "
        f"diag={c.get('diagnostic_score')} order={h.get('strict_layer_order_ok')} "
        f"dep={h.get('explicit_dep_ok')} dep_complete={h.get('explicit_dep_complete_ok')} "
        f"concepts={h.get('concept_coverage')} missing={missing} "
        f"dup={h.get('duplicate_file_assignments')} "
        f"phases={h.get('phase_count')} goals<=10={chk.get('goals_short_ok')} "
        f"raw_chars={c.get('content_full_chars')} finish={c.get('finish_reason')} "
        f"wall={c.get('wall_s')}s tps={c.get('decode_tok_s')}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="levelN_result.json")
    ap.add_argument("--plans", action="store_true")
    args = ap.parse_args()
    path = Path(args.path)
    data = json.loads(path.read_text(encoding="utf-8"))
    pm = data.get("prompt_meta") or {}
    print(f"task={data.get('task_id')} level={data.get('level')} repo={data.get('repo')}")
    print(f"prompt_chars={pm.get('prompt_chars')} system={pm.get('system_chars')} "
          f"user={pm.get('user_chars')} files={pm.get('required_files')} "
          f"spec_bullets={pm.get('spec_bullets')} show_files={data.get('show_files')}")
    print(f"elapsed_s={data.get('elapsed_s')} budget_s={data.get('budget_s')} "
          f"variants_requested={data.get('variants_requested')}")
    for v in data.get("variants", []):
        print("\n" + "=" * 100)
        print(f"VARIANT {v.get('variant')} status={v.get('status')} load_s={v.get('load_s')} "
              f"elapsed_s={v.get('elapsed_s')} error={v.get('error')}")
        if v.get("error"):
            print(v.get("traceback", "")[:1000])
        s = v.get("all_summary") or {}
        if s:
            print("ALL SUMMARY:", json.dumps(s, sort_keys=True))
        for t in v.get("tasks", []):
            prime = t.get("prime") or {}
            print(f" task={t.get('task')} prompt_chars={t.get('prompt_chars')} "
                  f"prime_wall={prime.get('wall_s')}s prime_tokens={prime.get('prompt_n')} "
                  f"prime_tps={prime.get('prompt_per_second')} prime_err={prime.get('error')}")
            g = t.get("greedy")
            if g:
                print(" GREEDY:")
                print(candidate_line(g, "greedy"))
                plan = g.get("plan")
                if plan:
                    print("   plan phases:", [
                        {"id": p.get("id"), "goal": p.get("goal"),
                         "n_files": len(p.get("files") or []),
                         "depends_on": p.get("depends_on")}
                        for p in (plan.get("phases") or []) if isinstance(p, dict)
                    ])
                    print("   invariants:", json.dumps(plan.get("invariants"), ensure_ascii=False))
            for b in t.get("batches", []):
                print(f" BATCH rep={b.get('rep')} wall={b.get('wall_s')}s fork_ok={b.get('fork_ok')}")
                print("  BATCH SUMMARY:", json.dumps(b.get("summary"), sort_keys=True))
                for c in b.get("candidates", []):
                    print(candidate_line(c, f"c{c.get('candidate')}"))
            if args.plans:
                print("\n--- PLANS ---")
                if g and g.get("plan"):
                    print("GREEDY PLAN:", json.dumps(g["plan"], indent=2, ensure_ascii=False))
                for b in t.get("batches", []):
                    for c in b.get("candidates", []):
                        print(f"--- CAND {c.get('candidate')} success={c.get('success')} "
                              f"complex={c.get('complex_success')} ---")
                        if c.get("plan"):
                            print(json.dumps(c["plan"], indent=2, ensure_ascii=False))
                        else:
                            print("RAW:", c.get("raw_content", "")[:1000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
