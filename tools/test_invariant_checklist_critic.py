"""CPU-only tests for tools/invariant_checklist_critic.py."""
from __future__ import annotations

import json
from pathlib import Path

import invariant_checklist_critic as icc
import invariant_tests as it


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "class MyError(ValueError):\n    pass\n\n\n"
        "def neg(x):\n    if x < 0:\n        raise MyError('neg')\n"
        "    return x\n", encoding="utf-8")
    return ws


def _inv() -> dict:
    return it.normalize_invariants([{
        "id": "I1",
        "statement": "neg returns x for non-negative ints and raises MyError for negative x",
        "target": "mypkg.core:neg"}])[0]


TESTS = [{"name": "test_pos", "kind": "positive",
          "code": "from mypkg.core import neg\n\n\ndef test_pos():\n"
                  "    assert neg(1) == 1\n"}]


def test_checklist_prompt_includes_source_and_tests(tmp_path):
    ws = _ws(tmp_path)
    msgs = icc.build_checklist_prompt(_inv(), TESTS, ws)
    assert "mutation-aware" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "TARGET SOURCE" in user
    assert "def neg(x):" in user
    assert "class MyError" in user
    assert "test_pos" in user
    assert "assert neg(1) == 1" in user


def test_critique_parses_uncovered(tmp_path):
    ws = _ws(tmp_path)

    def chat(msgs, n):
        assert "def neg(x):" in msgs[1]["content"]
        return {"content": json.dumps({"clauses": [
            {"clause": "positive returns x", "covered_by": "test_pos",
             "why": "assert neg(1) == 1"},
            {"clause": "negative raises MyError", "covered_by": "",
             "why": "no pytest.raises or negative input"}]})}

    out = icc.critique_tests(chat, _inv(), TESTS, ws)
    assert len(out["clauses"]) == 2
    assert out["uncovered"] == ["negative raises MyError"]


def test_checklist_critic_and_repair_adds_tests(tmp_path):
    ws = _ws(tmp_path)
    calls = {"n": 0, "prompts": []}

    def chat(msgs, n):
        calls["n"] += 1
        calls["prompts"].append(msgs[1]["content"])
        if calls["n"] == 1:
            return {"content": json.dumps({"clauses": [
                {"clause": "positive returns x", "covered_by": "test_pos", "why": ""},
                {"clause": "negative raises MyError", "covered_by": "", "why": "missing"}]})}
        if calls["n"] == 2:
            assert "UNCOVERED OBLIGATIONS" in msgs[1]["content"]
            assert "def neg(x):" in msgs[1]["content"]
            return {"content": json.dumps({"tests": [{
                "name": "test_neg", "kind": "negative",
                "code": "import pytest\nfrom mypkg.core import MyError, neg\n\n\n"
                        "def test_neg():\n    with pytest.raises(MyError):\n"
                        "        neg(-1)\n"}]})}
        return {"content": json.dumps({"clauses": [
            {"clause": "positive returns x", "covered_by": "test_pos", "why": ""},
            {"clause": "negative raises MyError", "covered_by": "test_neg", "why": ""}]})}

    out = icc.critique_and_repair(chat, _inv(), TESTS, ws, rounds=1)
    assert [t["name"] for t in out["tests"]] == ["test_pos", "test_neg"]
    assert out["history"][0]["uncovered"] == ["negative raises MyError"]
    assert out["history"][0]["repair"] == "added 1 test(s)"
    assert out["final_uncovered"] == []
    assert calls["n"] == 3


def test_checklist_repair_unparsed(tmp_path):
    ws = _ws(tmp_path)
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"content": json.dumps({"clauses": [
                {"clause": "x", "covered_by": "", "why": "missing"}]})}
        return {"content": "not json"}

    out = icc.critique_and_repair(chat, _inv(), TESTS, ws, rounds=1)
    assert out["tests"] == TESTS
    assert out["history"][0]["repair"] == "unparsed"
