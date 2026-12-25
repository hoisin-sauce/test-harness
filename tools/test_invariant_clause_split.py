"""CPU-only tests for tools/invariant_clause_split.py.

Run: python -m pytest tools/test_invariant_clause_split.py -q
"""
from __future__ import annotations

import invariant_clause_split as cs


RETRY = {
    "id": "I1", "target": "netpkg.client:get_with_retries", "covers": [],
    "statement": (
        "get_with_retries retries only retryable statuses (429/5xx) using the "
        "backoff sequence clamped to the last delay, returns the first success, "
        "raises SourceError immediately on 4xx without retrying, and raises "
        "SourceError after the last attempt"),
}


def test_split_explicit_clauses_win():
    inv = {"statement": "one; two", "clauses": ["a", "b", "c"]}
    assert cs.split_clauses(inv) == ["a", "b", "c"]


def test_split_on_semicolons():
    inv = {"statement": "deletes matching rows; leaves others intact; returns count"}
    assert len(cs.split_clauses(inv)) == 3


def test_split_falls_back_to_and_comma():
    inv = {"statement": "does a, and does b"}
    assert cs.split_clauses(inv) == ["does a", "does b"]


def test_clause_invariants_ids_and_target_preserved():
    subs = cs.clause_invariants(RETRY)
    assert len(subs) == 2  # ';' absent, ', and ' splits into 2
    assert [s["id"] for s in subs] == ["I1__c0", "I1__c1"]
    assert all(s["target"] == RETRY["target"] for s in subs)
    assert all("clause 1 of 2" in subs[0]["statement"] or
               "clause 2 of 2" in subs[1]["statement"] for _ in [0])


def test_single_clause_stays_unmodified():
    inv = {"id": "I1", "statement": "simple invariant without separators",
           "target": "", "covers": []}
    subs = cs.clause_invariants(inv)
    assert len(subs) == 1 and subs[0]["id"] == "I1"


def test_merge_concatenates_tests_mutations_and_records():
    inv = {"id": "I1", "statement": "a; b"}
    records = [
        {"generation": {"tests": [{"name": "t1", "code": "x"}],
                        "mutations": [{"description": "m1"}]},
         "repairs": [{"round": 0, "status": "ok"}], "predicted_n": 100},
        {"generation": {"tests": [{"name": "t2", "code": "y"}],
                        "mutations": [{"description": "m2"}]},
         "repairs": [{"round": 0, "status": "repaired"}], "predicted_n": 50},
    ]
    merged = cs.merge_clause_records(inv, records)
    assert [t["name"] for t in merged["generation"]["tests"]] == ["t1", "t2"]
    assert [t["clause"] for t in merged["generation"]["tests"]] == [0, 1]
    assert [m["description"] for m in merged["generation"]["mutations"]] == ["m1", "m2"]
    assert len(merged["repairs"]) == 2
    assert merged["predicted_n"] == 150

def test_generate_clause_records_runs_each_clause(monkeypatch):
    calls = []

    def fake_generate_validated(chat_fn, subs, ws, **kw):
        calls.append([s["id"] for s in subs])
        out = {}
        for s in subs:
            out[s["id"]] = {"generation": {"tests": [{"name": s["id"], "code": "c"}],
                                           "mutations": []}, "repairs": [],
                            "predicted_n": 1}
        return out

    monkeypatch.setattr(cs.it, "generate_validated", fake_generate_validated)
    inv = {"id": "I1", "statement": "a; b; c", "target": "t", "covers": []}
    rec = cs.generate_clause_records(lambda m, n: None, inv, "/ws")
    assert calls == [["I1__c0", "I1__c1", "I1__c2"]]
    assert len(rec["generation"]["tests"]) == 3

def test_generate_clause_records_threads_exemplar(monkeypatch):
    seen = {}

    def fake_generate_validated(chat_fn, subs, ws, **kw):
        seen.update(kw)
        return {s["id"]: {"generation": {"tests": [{"name": s["id"], "code": "c"}],
                                         "mutations": []}, "repairs": [], "predicted_n": 1}
                for s in subs}

    monkeypatch.setattr(cs.it, "generate_validated", fake_generate_validated)
    inv = {"id": "I1", "statement": "a; b", "target": "t", "covers": []}
    cs.generate_clause_records(lambda m, n: None, inv, "/ws", include_exemplar=True)
    assert seen["include_exemplar"] is True
