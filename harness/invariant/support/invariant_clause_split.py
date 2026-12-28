"""Per-clause invariant generation (experimental A/B candidate).

The measured reliability boundary tracks clause count: the single-mechanism
store invariant was enforced 12/12, the four-clause retry invariant 0/12.
This module splits a multi-clause invariant into one prompt per clause, runs
the kept pipeline on each clause independently, and merges the resulting tests
back into one candidate for grading.

Not wired into the default pipeline; the bench enables it with
CAP_BENCH_CLAUSE_SPLIT=1.
"""
from __future__ import annotations

import invariant_tests as it


def split_clauses(inv: dict) -> list[str]:
    """Clauses from an explicit `clauses` list, else split on ';' / ', and '."""
    explicit = inv.get("clauses")
    if isinstance(explicit, list):
        out = [str(c).strip() for c in explicit if str(c or "").strip()]
        if out:
            return out
    stmt = str(inv.get("statement") or "").strip()
    if not stmt:
        return []
    parts = [p.strip().rstrip(".") for p in stmt.split(";") if p.strip().rstrip(".")]
    if len(parts) == 1:
        parts = [p.strip().rstrip(".") for p in stmt.split(", and ") if p.strip()]
    return parts or [stmt]


def clause_invariants(inv: dict) -> list[dict]:
    """One sub-invariant per clause, sharing target/covers/source context."""
    clauses = split_clauses(inv)
    n = len(clauses)
    if n <= 1:
        return [dict(inv)]
    out: list[dict] = []
    for i, clause in enumerate(clauses):
        sub = dict(inv)
        sub["id"] = f"{inv['id']}__c{i}"
        sub["statement"] = (f"[clause {i + 1} of {n} of invariant {inv['id']}] "
                            f"{clause}. Write tests for THIS clause only.")
        sub["clauses"] = [clause]
        out.append(sub)
    return out


def merge_clause_records(inv: dict, records: list[dict]) -> dict:
    """Merge per-clause generation records into one combined candidate."""
    tests: list[dict] = []
    mutations: list[dict] = []
    repairs: list[dict] = []
    critic: list[dict] = []
    predicted = 0
    for i, rec in enumerate(records):
        gen = rec.get("generation") or {}
        for t in gen.get("tests") or []:
            tt = dict(t)
            tt["clause"] = i
            tests.append(tt)
        for m in gen.get("mutations") or []:
            mutations.append(m)
        repairs.extend(rec.get("repairs") or [])
        critic.extend(rec.get("critic") or [])
        predicted += int(rec.get("predicted_n") or 0)
    return {
        "invariant": inv,
        "generation": {"tests": tests, "mutations": mutations},
        "repairs": repairs,
        "critic": critic or None,
        "predicted_n": predicted,
        "raw": "",
    }


def generate_clause_records(chat_fn, inv: dict, ws, *, n_predict: int = 2400,
                            max_n_predict: int = 4800, include_source: bool = True,
                            include_exemplar: bool = False,
                            tests_per_invariant: int = 2,
                            repair_rounds: int = 1, repair_fn=None,
                            prompt_fn=None) -> dict:
    """Run the kept pipeline per clause (all clauses in one parallel wave)."""
    subs = clause_invariants(inv)
    out = it.generate_validated(
        chat_fn, subs, ws, fanout=min(max(len(subs), 1), 8),
        n_predict=n_predict, max_n_predict=max_n_predict,
        tests_per_invariant=tests_per_invariant,
        include_source=include_source, include_exemplar=include_exemplar,
        repair_rounds=repair_rounds, repair_fn=repair_fn, prompt_fn=prompt_fn)
    records = [out[s["id"]] for s in subs]
    return merge_clause_records(inv, records)
