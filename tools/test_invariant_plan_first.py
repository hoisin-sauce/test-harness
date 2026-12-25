"""CPU-only tests for tools/invariant_plan_first.py.

Run: python -m pytest tools/test_invariant_plan_first.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import invariant_plan_first as pf
import invariant_tests as it

GOOD = {
    "test_name": "test_add_returns_sum",
    "code": ("from mypkg.core import add\n\n\n"
             "def test_add_returns_sum():\n    assert add(2, 3) == 5\n"),
}


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8")
    return ws


def test_parse_classes_normalizes_and_rejects():
    assert pf.parse_classes('{"classes": ["a", " b ", ""]}') == ["a", "b"]
    assert pf.parse_classes('{"classes": []}') is None
    assert pf.parse_classes("no json") is None


def test_planned_prompt_contains_classes(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                   "target": "mypkg.core:add"}])[0]
    msgs = pf.build_planned_test_prompt(inv, ws, ["positive", "negative"])
    content = msgs[1]["content"]
    assert "EQUIVALENCE CLASSES" in content
    assert "- positive" in content and "- negative" in content
    assert content.index("EQUIVALENCE CLASSES") < content.index("Reply with the tests")


def test_generate_plan_first_two_stage(tmp_path):
    ws = _ws(tmp_path)
    seen: list[str] = []

    def chat(msgs, n):
        joined = "\n".join(m["content"] for m in msgs)
        if "equivalence classes" in joined.lower() and "classes" in joined:
            if "EQUIVALENCE CLASSES" in joined:
                seen.append("tests")
                return {"content": json.dumps({"tests": [dict(GOOD, name="t",
                                                              kind="positive")],
                                               "mutations": []}), "timings": {}}
            seen.append("classes")
            return {"content": json.dumps({"classes": ["positive", "negative"]}),
                    "timings": {}}
        seen.append("tests")
        return {"content": json.dumps({"tests": [dict(GOOD, name="t",
                                                      kind="positive")],
                                       "mutations": []}), "timings": {}}

    invs = it.normalize_invariants(["add sums"])
    out = pf.generate_plan_first(chat, invs, ws, fanout=1)
    rec = out["I1"]
    assert rec["classes"] == ["positive", "negative"]
    assert rec["generation"] is not None
    assert seen[0] == "classes" and seen[-1] == "tests"


def test_generate_plan_first_no_classes(tmp_path):
    ws = _ws(tmp_path)
    invs = it.normalize_invariants(["add sums"])
    out = pf.generate_plan_first(
        lambda m, n: {"content": "not json", "timings": {}}, invs, ws, fanout=1)
    assert out["I1"]["classes"] is None
    assert out["I1"]["generation"] is None
    assert "no equivalence classes" in out["I1"]["error"]
