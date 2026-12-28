"""Candidate selection for invariant tests (experimental A/B candidate).

Given several validated candidate test sets for the same invariant, pick the
best one by observable criteria only - never by the hidden gold rubric:

  1. more `enforced` verdicts,
  2. higher mutation score against the candidate's own mutants,
  3. higher target coverage,
  4. fewer recorded problems.

The selector never weakens a candidate: it only chooses among them.
"""
from __future__ import annotations


def selection_key(r: dict) -> tuple:
    """Sort key for one validated candidate (higher is better)."""
    cov = r.get("coverage")
    cov_ratio = float(cov.get("ratio") or 0.0) if isinstance(cov, dict) else 0.0
    score = r.get("mutation_score")
    return (
        1 if r.get("verdict") == "enforced" else 0,
        1 if isinstance(score, (int, float)) else 0,
        float(score or 0.0),
        cov_ratio,
        -len(r.get("problems") or []),
    )


def select_best(results: list[dict]) -> int | None:
    """Index of the best candidate, or None for an empty list (ties: first)."""
    if not results:
        return None
    best = 0
    best_key = selection_key(results[0])
    for i, r in enumerate(results[1:], start=1):
        k = selection_key(r)
        if k > best_key:
            best, best_key = i, k
    return best


def best_of_n(generated: list[dict], validated: list[dict]) -> dict | None:
    """Pair generated test sets with their validation and return the best."""
    if not generated or len(generated) != len(validated):
        return None
    idx = select_best(validated)
    if idx is None:
        return None
    return {"index": idx, "generation": generated[idx], "validation": validated[idx]}


def baseline_selection_key(r: dict) -> tuple:
    """Observable-only key: baseline-passing tests, test count, target coverage.

    Used when the candidate's own-mutation score is not available.
    """
    tests = r.get("tests") or []
    n_ok = sum(1 for t in tests if (t.get("baseline") or {}).get("ok"))
    cov = r.get("coverage") if isinstance(r.get("coverage"), dict) else {}
    return (n_ok, len(tests), float(cov.get("ratio") or 0.0))


def run_best_of_n(generate_fn, validate_fn, k: int, select_fn=None) -> dict:
    """Generate k candidates in parallel, validate them in parallel, pick best.

    generate_fn() -> candidate; validate_fn(candidate) -> validation dict.
    select_fn(validation) -> sort key (default selection_key).
    """
    from concurrent.futures import ThreadPoolExecutor

    k = max(1, int(k))
    key = select_fn or selection_key
    with ThreadPoolExecutor(max_workers=k) as ex:
        gens = list(ex.map(lambda _: generate_fn(), range(k)))
    with ThreadPoolExecutor(max_workers=k) as ex:
        vals = list(ex.map(validate_fn, gens))
    idx = max(range(len(vals)), key=lambda i: key(vals[i]))
    scores = [v.get("mutation_score") for v in vals
              if isinstance(v.get("mutation_score"), (int, float))]
    return {
        "index": idx,
        "generations": gens,
        "validations": vals,
        "selected_score": vals[idx].get("mutation_score"),
        "best_score": max(scores) if scores else None,
        "mean_score": round(sum(scores) / len(scores), 3) if scores else None,
    }

