"""CPU-only tests for tools/invariant_selection.py.

Run: python -m pytest tools/test_invariant_selection.py -q
"""
from __future__ import annotations

import invariant_selection as sel


def _r(verdict="weak", score=None, cov=None, problems=None):
    return {"verdict": verdict, "mutation_score": score,
            "coverage": cov, "problems": problems or []}


def test_select_best_prefers_enforced():
    results = [_r("weak", 0.9, {"ratio": 0.9}), _r("enforced", 0.5, {"ratio": 0.2}),
               _r("invalid")]
    assert sel.select_best(results) == 1


def test_select_best_uses_score_then_coverage():
    results = [_r("weak", 0.3, {"ratio": 0.9}), _r("weak", 0.7, {"ratio": 0.1}),
               _r("weak", 0.7, {"ratio": 0.5})]
    assert sel.select_best(results) == 2


def test_select_best_ties_keep_first():
    results = [_r("weak", 0.5), _r("weak", 0.5)]
    assert sel.select_best(results) == 0


def test_select_best_empty():
    assert sel.select_best([]) is None
    assert sel.best_of_n([], []) is None


def test_best_of_n_pairs_generation_and_validation():
    gens = [{"tests": ["a"]}, {"tests": ["b"]}]
    vals = [_r("invalid"), _r("enforced", 1.0)]
    out = sel.best_of_n(gens, vals)
    assert out["index"] == 1
    assert out["generation"] == {"tests": ["b"]}

def test_run_best_of_n_generates_validates_and_selects():
    counter = {"n": 0}

    def generate():
        counter["n"] += 1
        return {"tests": [f"t{counter['n']}"]}

    scores = {"t1": 0.1, "t2": 0.9, "t3": 0.5}

    def validate(gen):
        return {"verdict": "weak", "mutation_score": scores[gen["tests"][0]],
                "coverage": None, "problems": []}

    out = sel.run_best_of_n(generate, validate, 3)
    assert out["index"] == 1
    assert out["selected_score"] == 0.9
    assert out["best_score"] == 0.9
    assert out["mean_score"] == 0.5
    assert len(out["generations"]) == 3

def test_baseline_selection_key():
    r = {"tests": [{"baseline": {"ok": True}}, {"baseline": {"ok": False}}],
         "coverage": {"ratio": 0.5}}
    assert sel.baseline_selection_key(r) == (1, 2, 0.5)
    assert sel.baseline_selection_key({}) == (0, 0, 0.0)
