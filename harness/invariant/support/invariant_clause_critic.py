"""Clause-level critic for invariant tests (experimental A/B candidate).

The critic splits an invariant into clauses and checks, for every clause,
which generated test would fail if that clause were violated - or that the
clause is uncovered.  Uncovered clauses are the natural repair target.

Not wired into the default pipeline; the frozen default path is untouched.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import invariant_tests as it

CRITIC_SYS = (
    "You verify that a set of pytest tests fully covers ONE invariant. Split "
    "the invariant into its clauses (one per obligation: state, return value, "
    "boundary, ordering, idempotence, negative behavior) and for each clause "
    "name the test that would FAIL if that clause were violated. If no test "
    "would fail, leave covered_by empty and say what is missing. Reply with "
    "ONLY JSON: "
    '{"clauses": [{"clause": "short obligation", '
    '"covered_by": "test name or empty string", '
    '"why": "how the test would catch it, or what is missing"}]}'
)

N_PREDICT = 900


def build_critic_prompt(inv: dict, tests: list[dict]) -> list[dict]:
    body = "\n\n".join(
        f"TEST {t.get('name')} ({t.get('kind')}):\n{t.get('code')}"
        for t in tests if isinstance(t, dict))
    user = (f"INVARIANT {inv['id']}: {inv['statement']}\n\n"
            f"GENERATED TESTS:\n{body}\n\n"
            "Reply with the clause-by-clause JSON now.")
    return [{"role": "system", "content": CRITIC_SYS},
            {"role": "user", "content": user}]


def parse_critique(text: object) -> list[dict] | None:
    obj = it.json_obj_lenient(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("clauses"), list):
        return None
    out = []
    for c in obj["clauses"]:
        if not isinstance(c, dict):
            continue
        clause = str(c.get("clause") or "").strip()
        if not clause:
            continue
        out.append({"clause": clause,
                    "covered_by": str(c.get("covered_by") or "").strip(),
                    "why": str(c.get("why") or "").strip()})
    return out or None


def uncovered(clauses: list[dict]) -> list[str]:
    return [c["clause"] for c in clauses if not c.get("covered_by")]


def critique_tests(chat_fn, inv: dict, tests: list[dict], ws: Path | None = None,
                   n_predict: int = N_PREDICT) -> dict:
    """One critic call; returns parsed clauses, uncovered list and raw reply."""
    try:
        res = chat_fn(build_critic_prompt(inv, tests), n_predict)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, TimeoutError, ConnectionError) as exc:  # pragma: no cover - defensive
        return {"invariant": inv.get("id"), "clauses": None,
                "uncovered": None, "raw": "", "timings": {},
                "error": str(exc)[:200]}
    clauses = parse_critique(res.get("content") or "")
    return {
        "invariant": inv["id"],
        "clauses": clauses,
        "uncovered": uncovered(clauses) if clauses else None,
        "raw": (res.get("content") or "")[:4000],
        "timings": res.get("timings") or {},
    }


def critique_many(chat_fn, items: list[tuple[dict, list[dict]]],
                  fanout: int = 8, n_predict: int = N_PREDICT) -> list[dict]:
    """Critique several (invariant, tests) pairs in one parallel wave."""
    with ThreadPoolExecutor(max_workers=max(1, int(fanout))) as ex:
        return list(ex.map(lambda p: critique_tests(chat_fn, p[0], p[1], n_predict=n_predict),
                           items))

REPAIR_SYS = (
    "You extend a pytest test set so that every uncovered clause of the invariant "
    "is tested. Keep all existing tests unchanged and add ONLY the new tests. "
    "Reply with ONLY JSON: "
    '{"tests": [{"name": "test_...", "kind": "positive|negative|property", '
    '"code": "def test_...(): ..."}]}'
)

REPAIR_N_PREDICT = 1800


def build_repair_prompt(inv: dict, tests: list[dict], uncovered: list[str]) -> list[dict]:
    existing = "\n".join(f"- {t.get('name')}" for t in tests if isinstance(t, dict))
    user = (f"INVARIANT {inv['id']}: {inv['statement']}\n\n"
            f"EXISTING TESTS (keep unchanged):\n{existing}\n\n"
            "UNCOVERED CLAUSES:\n" + "\n".join(f"- {c}" for c in uncovered)
            + "\n\nWrite the additional tests as JSON now.")
    return [{"role": "system", "content": REPAIR_SYS},
            {"role": "user", "content": user}]


def critique_and_repair(chat_fn, inv: dict, tests: list[dict], *,
                        rounds: int = 1, n_predict: int = N_PREDICT,
                        repair_n_predict: int = REPAIR_N_PREDICT) -> dict:
    """Critique, add tests for uncovered clauses, re-critique (bounded)."""
    cur = list(tests)
    history: list[dict] = []
    for k in range(max(0, int(rounds)) + 1):
        critique = critique_tests(chat_fn, inv, cur, n_predict=n_predict)
        uncovered = critique["uncovered"]
        history.append({"round": k, "clauses": len(critique["clauses"] or []),
                        "uncovered": uncovered})
        if uncovered is None or not uncovered or k == rounds:
            break
        res = chat_fn(build_repair_prompt(inv, cur, uncovered), repair_n_predict)
        new = it.parse_generation(res.get("content") or "")
        if not new:
            history[-1]["repair"] = "unparsed"
            break
        cur = cur + new["tests"]
        history[-1]["repair"] = f"added {len(new['tests'])} test(s)"
    return {"tests": cur, "history": history,
            "final_uncovered": history[-1]["uncovered"] if history else None}
