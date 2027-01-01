"""Summarize buildchain/quant_targeted_rerun/result.json."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT = ROOT / "buildchain" / "quant_targeted_rerun" / "result.json"


def fmt(v, digits=1):
    if v is None:
        return "-"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def main() -> int:
    d = json.loads(RESULT.read_text(encoding="utf-8"))
    print("elapsed_s", d.get("elapsed_s"), "repeats", d.get("repeats"))
    for v in d.get("variants", []):
        name = v.get("variant")
        print(f"\n=== {name} ctx={v.get('ctx')} status={v.get('status')} elapsed={v.get('elapsed_s')}")
        for r in v.get("single_stream", []):
            text = (r.get("text_tail") or "").replace("\n", "\\n")
            print(
                " S", r.get("prompt_type"),
                "prompt_n", r.get("prompt_n"),
                "prefill", fmt(r.get("prompt_per_second")),
                "pred", r.get("predicted_n"),
                "decode", fmt(r.get("predicted_per_second")),
                "acc", fmt((r.get("draft_acceptance") or 0) * 100),
                "ms", fmt(r.get("predicted_ms")),
                "expected", r.get("expected"),
                "text", text[:160],
            )
        arms: dict[str, list[dict]] = {}
        for a in v.get("aggregate", []):
            arms.setdefault(a.get("name", "?"), []).append(a)
        for arm_name, rows in arms.items():
            dec = [float(a["aggregate_decode_tok_s"]) for a in rows if a.get("aggregate_decode_tok_s") is not None]
            wall = [float(a["aggregate_wall_tok_s"]) for a in rows if a.get("aggregate_wall_tok_s") is not None]
            acc = [float(a["draft_acceptance"]) * 100 for a in rows if a.get("draft_acceptance") is not None]
            ms = [float(a["ms_per_step_est_mean"]) for a in rows if a.get("ms_per_step_est_mean") is not None]
            max_ms = [float(a["max_decode_ms"]) for a in rows if a.get("max_decode_ms") is not None]
            branch_accs = []
            for a in rows:
                for rr in a.get("rows", []):
                    if rr.get("draft_acceptance") is not None:
                        branch_accs.append(float(rr["draft_acceptance"]) * 100)
            print(
                f" A {arm_name} n={len(rows)}"
                f" decode={[fmt(x) for x in dec]} median={fmt(statistics.median(dec)) if dec else '-'}"
                f" range={fmt(min(dec)) + '-' + fmt(max(dec)) if dec else '-'}"
                f" wall_med={fmt(statistics.median(wall)) if wall else '-'}"
                f" acc={[fmt(x) for x in acc]} acc_med={fmt(statistics.median(acc)) if acc else '-'}"
                f" ms_step={[fmt(x) for x in ms]} ms_step_med={fmt(statistics.median(ms)) if ms else '-'}"
                f" max_decode_ms_med={fmt(statistics.median(max_ms)) if max_ms else '-'}"
                f" branch_acc_min={fmt(min(branch_accs)) if branch_accs else '-'}"
                f" branch_acc_max={fmt(max(branch_accs)) if branch_accs else '-'}"
            )
            for a in rows:
                print(
                    f"    rep={a.get('rep')} decode={fmt(a.get('aggregate_decode_tok_s'))}"
                    f" wall={fmt(a.get('aggregate_wall_tok_s'))}"
                    f" mean={fmt(a.get('mean_agent_decode_tok_s'))}"
                    f" acc={fmt((a.get('draft_acceptance') or 0) * 100)}"
                    f" ms_step={fmt(a.get('ms_per_step_est_mean'))}"
                    f" max_ms={fmt(a.get('max_decode_ms'))}"
                    f" branch_acc={[fmt((r.get('draft_acceptance') or 0) * 100) for r in a.get('rows', [])]}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
