"""CPU-only tests for tools/invariant_repair_think.py.

Run: python -m pytest tools/test_invariant_repair_think.py -q
"""
from __future__ import annotations

import json

import invariant_repair_think as rt

MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "inv"}]
FAILURES = [{"name": "test_a", "tail": "assert 1 == 2"}]
GOOD = {"tests": [{"name": "test_a", "kind": "positive",
                   "code": "def test_a():\n    assert 1 == 1\n"}],
        "mutations": []}


def test_analysis_prompt_contains_failures_and_no_json_demand():
    msgs = rt.build_analysis_prompt(MSGS, '{"tests": []}', FAILURES)
    content = msgs[-1]["content"]
    assert "test_a" in content and "assert 1 == 2" in content
    assert "no JSON yet" in content


def test_coercion_prompt_contains_analysis():
    msgs = rt.build_coercion_prompt(MSGS, "{}", "fix the comparison")
    content = msgs[-1]["content"]
    assert "fix the comparison" in content
    assert "ONLY the final JSON" in content


def test_two_stage_calls_analysis_then_coercion():
    calls = []

    def chat(msgs, n):
        calls.append(n)
        return {"content": "plan: fix it", "timings": {"predicted_n": 5}}

    def thinking(msgs, n):
        calls.append(("think", n))
        return {"content": "plan: fix it", "timings": {"predicted_n": 7}}

    def grammar(msgs, n):
        calls.append(("grammar", n))
        return {"content": json.dumps(GOOD), "timings": {"predicted_n": 9}}

    out = rt.repair_two_stage(chat, MSGS, "{}", FAILURES,
                              thinking_chat_fn=thinking, grammar_fn=grammar,
                              thinking_budget=123, n_predict=456)
    assert calls == [("think", 123), ("grammar", 456)]
    assert out["analysis"] == "plan: fix it"
    assert out["generation"]["tests"][0]["name"] == "test_a"
    assert out["analysis_predicted_n"] == 7
    assert out["coercion_predicted_n"] == 9


def test_two_stage_falls_back_to_chat_fn():
    def chat(msgs, n):
        if "no JSON yet" in msgs[-1]["content"]:
            return {"content": "plan", "timings": {}}
        return {"content": json.dumps(GOOD), "timings": {}}

    out = rt.repair_two_stage(chat, MSGS, "{}", FAILURES)
    assert out["generation"] is not None


def test_json_grammar_is_a_gbnf_string():
    g = rt.JSON_GBNF
    assert "root" in g and "object" in g and "string" in g
    assert '"{"' in g and '"}"' in g
