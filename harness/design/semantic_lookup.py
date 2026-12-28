"""Local CPU semantic lookup for fixed-document clarification answers.

Uses the cached ``minishlab/potion-base-8M`` static embedding model through
``model2vec``.  Candidate documents are embedded as ``question + answer``;
an asked question is matched only when its cosine distance to the nearest
candidate is at most ``DEFAULT_MAX_DISTANCE``.

Calibration (buildchain/semantic_lookup_calibration.json, local CPU) chose
cutoff 0.32: on per-case calibration paraphrases this gave 41/52 matches with
0/28 false matches; the nearest in-domain negative was 0.345.
"""
from __future__ import annotations

import math
import os

DEFAULT_MODEL = "minishlab/potion-base-8M"
DEFAULT_MAX_DISTANCE = 0.32
CUTOFF_ENV = "HARNESS_SEMANTIC_LOOKUP_CUTOFF"

_MODEL = None


def _get_model():
    """Load and cache the static embedding model (CPU-bound, no GPU)."""
    global _MODEL
    if _MODEL is None:
        from model2vec import StaticModel
        _MODEL = StaticModel.from_pretrained(
            DEFAULT_MODEL, force_download=False)
    return _MODEL


def configured_max_distance(default: float = DEFAULT_MAX_DISTANCE) -> float:
    raw = os.environ.get(CUTOFF_ENV, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _encode(model, texts: list[str]):
    import numpy as np
    if not texts:
        return np.zeros((0, 1), dtype="float32")
    vecs = np.asarray(model.encode(texts), dtype="float32")
    if vecs.ndim == 1:
        vecs = vecs.reshape(1, -1)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def candidate_text(question: object, answer: object) -> str:
    return (str(question or "").strip() + "\n" + str(answer or "").strip()).strip()


def match_questions(questions: list[dict], candidates: list[dict],
                    max_distance: float = DEFAULT_MAX_DISTANCE) -> list[dict]:
    """Return semantic matches for questions at or below the distance cutoff.

    ``questions`` entries need ``id`` and ``text`` (or ``question``);
    ``candidates`` entries need ``question`` (or ``text``) and ``answer``.
    Exact-ID/normalized-question matching is intentionally not done here.
    """
    if max_distance <= 0:
        return []
    q_items = []
    for q in questions or []:
        if not isinstance(q, dict):
            continue
        text = str(q.get("text") or q.get("question") or "").strip()
        if text:
            q_items.append((q, text))
    c_items = []
    for c in candidates or []:
        if not isinstance(c, dict):
            continue
        c_q = str(c.get("question") or c.get("text") or "").strip()
        ans = str(c.get("answer") or "").strip()
        if c_q and ans:
            c_items.append((c, c_q, ans))
    if not q_items or not c_items:
        return []
    model = _get_model()
    q_vecs = _encode(model, [text for _, text in q_items])
    c_vecs = _encode(model, [candidate_text(qt, ans)
                             for _, qt, ans in c_items])
    matches: list[dict] = []
    for i, (q, text) in enumerate(q_items):
        best_j = None
        best_dist = float("inf")
        for j in range(len(c_items)):
            dot = float(q_vecs[i] @ c_vecs[j])
            dist = 1.0 - max(-1.0, min(1.0, dot))
            if dist < best_dist:
                best_j = j
                best_dist = dist
        if best_j is None or not math.isfinite(best_dist):
            continue
        if best_dist <= max_distance:
            cand, c_q, ans = c_items[best_j]
            matches.append({
                "id": str(q.get("id") or ""),
                "text": text,
                "matched_id": str(cand.get("id") or ""),
                "matched_question": c_q,
                "answer": ans,
                "distance": round(best_dist, 6),
                "match_method": "semantic",
                "model": DEFAULT_MODEL,
                "cutoff": max_distance,
            })
    return matches
