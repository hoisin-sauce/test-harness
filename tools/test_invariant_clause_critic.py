"""CPU-only tests for tools/invariant_clause_critic.py.

Run: python -m pytest tools/test_invariant_clause_critic.py -q
"""
from __future__ import annotations

import json

import invariant_clause_critic as cc

INV = {"id": "I1", "statement": "invalidate deletes only matching rows and returns the count",
       "target": "", "covers": [], "oracle": "relation"}
TESTS = [{"name": "test_match", "kind": "positive",
          "code": "def test_match():\n    assert True\n"}]


def test_build_prompt_contains_invariant_and_tests():
    msgs = cc.build_critic_prompt(INV, TESTS)
    content = msgs[1]["content"]
    assert "I1" in content
    assert "test_match" in content
    assert "clause-by-clause" in content


def test_parse_critique_and_uncovered():
    reply = json.dumps({"clauses": [
        {"clause": "only matching rows", "covered_by": "test_match", "why": "asserts"},
        {"clause": "returns the count", "covered_by": "", "why": "no test checks it"},
    ]})
    clauses = cc.parse_critique(reply)
    assert len(clauses) == 2
    assert cc.uncovered(clauses) == ["returns the count"]
    assert cc.parse_critique("no json") is None


def test_critique_tests_roundtrip():
    reply = json.dumps({"clauses": [
        {"clause": "only matching rows", "covered_by": "test_match", "why": "asserts"}]})

    def chat(msgs, n):
        return {"content": reply, "timings": {"predicted_n": 7}}

    out = cc.critique_tests(chat, INV, TESTS)
    assert out["invariant"] == "I1"
    assert out["uncovered"] == []
    assert out["timings"]["predicted_n"] == 7


def test_critique_many_runs_in_parallel():
    def chat(msgs, n):
        return {"content": json.dumps({"clauses": [
            {"clause": "c", "covered_by": "t", "why": "w"}]}), "timings": {}}

    items = [(dict(INV, id=f"I{i}"), TESTS) for i in range(4)]
    out = cc.critique_many(chat, items, fanout=4)
    assert [o["invariant"] for o in out] == ["I0", "I1", "I2", "I3"]

def test_build_repair_prompt_lists_uncovered_and_existing():
    msgs = cc.build_repair_prompt(INV, TESTS, ["returns the count"])
    content = msgs[1]["content"]
    assert "returns the count" in content
    assert "test_match" in content
    assert "UNCOVERED CLAUSES" in content


def test_critique_and_repair_adds_tests_for_uncovered():
    state = {"critiques": [
        json.dumps({"clauses": [
            {"clause": "only matching rows", "covered_by": "test_match", "why": "ok"},
            {"clause": "returns the count", "covered_by": "", "why": "missing"}]}),
        json.dumps({"clauses": [
            {"clause": "only matching rows", "covered_by": "test_match", "why": "ok"},
            {"clause": "returns the count", "covered_by": "test_count", "why": "ok"}]}),
    ]}

    def chat(msgs, n):
        joined = "\n".join(m["content"] for m in msgs)
        if "UNCOVERED CLAUSES" in joined:
            return {"content": json.dumps({"tests": [
                {"name": "test_count", "kind": "positive",
                 "code": "def test_count():\n    assert 1 == 1\n"}]}), "timings": {}}
        return {"content": state["critiques"].pop(0), "timings": {}}

    out = cc.critique_and_repair(chat, INV, TESTS, rounds=1)
    assert len(out["tests"]) == 2
    assert out["history"][0]["uncovered"] == ["returns the count"]
    assert out["history"][0]["repair"] == "added 1 test(s)"
    assert out["final_uncovered"] == []


def test_critique_and_repair_noop_when_covered():
    def chat(msgs, n):
        return {"content": json.dumps({"clauses": [
            {"clause": "c", "covered_by": "t", "why": "w"}]}), "timings": {}}

    out = cc.critique_and_repair(chat, INV, TESTS, rounds=1)
    assert out["tests"] == TESTS
    assert out["final_uncovered"] == []
    assert len(out["history"]) == 1
