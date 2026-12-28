"""CPU-only cutoff calibration for semantic clarification lookup.

Reads buildchain/semantic_lookup_calibration.json and the fixed answer-document
questions in buildchain/design_heldout_answers, embeds questions locally with
the cached model (no GPU/network), and reports precision/recall over cutoffs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
TOOLS = ROOT / "tools"
for _p in (str(ROOT), str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harness.design import semantic_lookup as sl  # noqa: E402

DATASET = BUILDCHAIN / "semantic_lookup_calibration.json"
ANSWERS = BUILDCHAIN / "design_heldout_answers"
OUT = BUILDCHAIN / "design_heldout_runs" / "semantic-lookup-calibration.json"


def _docs_by_case() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for p in sorted(ANSWERS.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        out[p.stem] = [c for c in (data.get("clarifications") or [])
                       if isinstance(c, dict) and c.get("question") and c.get("answer")]
    return out


def main() -> int:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    docs = _docs_by_case()
    model = sl._get_model()
    vec_cache: dict[str, object] = {}

    def vec(text: str):
        if text not in vec_cache:
            vec_cache[text] = sl._encode(model, [text])[0]
        return vec_cache[text]

    def dist(a: str, b: str) -> float:
        dot = float(vec(a) @ vec(b))
        return 1.0 - max(-1.0, min(1.0, dot))

    positives = []
    for item in dataset.get("positives") or []:
        expected = list(item.get("expected") or [])
        if not expected:
            continue
        case = expected[0].split(":", 1)[0]
        qs = docs.get(case) or []
        ids = [f"{case}:{c.get('id')}" for c in qs]
        allowed = set(expected)
        distances = [dist(item["query"],
                          sl.candidate_text(c.get("question"), c.get("answer")))
                     for c in qs]
        best_idx = min(range(len(ids)), key=lambda i: distances[i])
        allowed_dist = min(distances[i] for i in range(len(ids))
                           if ids[i] in allowed)
        positives.append({
            "query": item["query"], "case": case, "expected": sorted(allowed),
            "top_id": ids[best_idx], "top_ok": ids[best_idx] in allowed,
            "distance": round(distances[best_idx], 6),
            "allowed_distance": round(allowed_dist, 6),
        })

    negatives = []
    for item in dataset.get("negatives") or []:
        case = item.get("case")
        if not case or case not in docs:
            continue
        qs = docs[case]
        ids = [f"{case}:{c.get('id')}" for c in qs]
        distances = [dist(item["query"],
                          sl.candidate_text(c.get("question"), c.get("answer")))
                     for c in qs]
        best_idx = min(range(len(ids)), key=lambda i: distances[i])
        negatives.append({
            "query": item["query"], "case": case, "top_id": ids[best_idx],
            "distance": round(distances[best_idx], 6),
        })

    sweep = []
    for cutoff in [round(0.20 + 0.01 * i, 2) for i in range(31)]:
        tp = sum(1 for p in positives if p["top_ok"] and p["distance"] <= cutoff)
        fp = sum(1 for n in negatives if n["distance"] <= cutoff)
        fn = len(positives) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / len(positives) if positives else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        sweep.append({"cutoff": cutoff, "tp": tp, "fn": fn, "fp": fp,
                      "precision": round(precision, 4),
                      "recall": round(recall, 4), "f1": round(f1, 4)})
    min_neg = min((n["distance"] for n in negatives), default=None)
    chosen = sl.DEFAULT_MAX_DISTANCE
    chosen_row = next((r for r in sweep
                       if abs(r["cutoff"] - chosen) < 1e-9), None)
    report = {
        "schema": "harness-semantic-lookup-calibration-report-v1",
        "model": sl.DEFAULT_MODEL,
        "metric": "cosine_distance=1-dot(normalized query, normalized question+answer)",
        "candidate_text": "question + newline + answer",
        "dataset": str(DATASET.relative_to(ROOT)),
        "chosen_cutoff": chosen,
        "chosen_metrics": chosen_row,
        "min_in_domain_negative_distance": min_neg,
        "positive_count": len(positives),
        "negative_count": len(negatives),
        "top1_accuracy": round(
            sum(1 for p in positives if p["top_ok"]) / max(1, len(positives)), 4),
        "sweep": sweep,
        "missed_paraphrases_at_cutoff": [
            {"query": p["query"], "case": p["case"],
             "allowed_distance": p["allowed_distance"],
             "expected": p["expected"], "top_id": p["top_id"]}
            for p in positives
            if not (p["top_ok"] and p["distance"] <= chosen)
        ],
        "false_matches_at_cutoff": [
            n for n in negatives if n["distance"] <= chosen
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "model", "chosen_cutoff", "chosen_metrics",
        "min_in_domain_negative_distance", "positive_count",
        "negative_count", "top1_accuracy")}, indent=2))
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
