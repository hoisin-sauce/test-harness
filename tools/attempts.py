"""Aggregate independent harness attempts (pass@1, pass^k, token cost).

This module is deliberately free of GPU/model dependencies so the aggregation
rules can be unit-tested in isolation.  ``longscope_task --attempts N`` feeds
the per-attempt result dicts into :func:`aggregate_attempts`.
"""
from __future__ import annotations

from statistics import median


def _outcome(result: dict) -> str:
    outcome = result.get("outcome")
    if outcome:
        return str(outcome)
    return "success_unverified" if result.get("ok") else "failed"


def _count_tokens(node, totals: dict[str, int]) -> None:
    """Recursively sum ``prompt_n`` / ``predicted_n`` timing fields once each."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "prompt_n" and isinstance(value, (int, float)):
                totals["prompt"] += int(value)
            elif key == "predicted_n" and isinstance(value, (int, float)):
                totals["predicted"] += int(value)
            else:
                _count_tokens(value, totals)
    elif isinstance(node, list):
        for value in node:
            _count_tokens(value, totals)


def aggregate_attempts(results: list[dict]) -> dict:
    """Return pass@1/pass^k, outcome counts and token totals for attempts.

    ``pass_at_1`` is true when any attempt succeeded (success_verified or
    success_unverified); ``pass_hat_k`` is true only when every attempt
    succeeded.  ``verified_successes`` counts only ``success_verified`` runs so
    cost per verified success cannot be inflated by unverified green gates.
    """
    results = [r for r in (results or []) if isinstance(r, dict)]
    n = len(results)
    outcomes: dict[str, int] = {}
    elapsed: list[float] = []
    total_prompt = 0
    total_predicted = 0
    passed = 0
    verified = 0
    for res in results:
        outcome = _outcome(res)
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        ok = outcome in ("success_verified", "success_unverified")
        if ok:
            passed += 1
        if outcome == "success_verified":
            verified += 1
        try:
            if res.get("elapsed_s") is not None:
                elapsed.append(float(res.get("elapsed_s")))
        except (TypeError, ValueError):
            pass
        totals = {"prompt": 0, "predicted": 0}
        _count_tokens(res, totals)
        total_prompt += totals["prompt"]
        total_predicted += totals["predicted"]
    total_tokens = total_prompt + total_predicted
    return {
        "attempts": n,
        "passed": passed,
        "verified_successes": verified,
        "pass_at_1": bool(n and passed > 0),
        "pass_hat_k": bool(n and passed == n),
        "outcomes": outcomes,
        "elapsed_s": elapsed,
        "median_elapsed_s": round(median(elapsed), 2) if elapsed else None,
        "total_elapsed_s": round(sum(elapsed), 2) if elapsed else 0.0,
        "total_prompt_tokens": total_prompt,
        "total_predicted_tokens": total_predicted,
        "total_tokens": total_tokens,
        "tokens_per_success": round(total_tokens / passed, 1) if passed else None,
        "tokens_per_verified_success": round(total_tokens / verified, 1) if verified else None,
    }
