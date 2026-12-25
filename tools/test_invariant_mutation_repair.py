"""CPU-only tests for tools/invariant_mutation_repair.py.

Run: python -m pytest tools/test_invariant_mutation_repair.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import invariant_mutation_repair as mr
import invariant_tests as it


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8")
    return ws


def test_surviving_mutations_only_valid_and_not_caught():
    vr = {"mutations": [
        {"description": "m1", "valid": True, "caught": False},
        {"description": "m2", "valid": True, "caught": True},
        {"description": "m3", "valid": False, "caught": False},
        {"description": "m4", "valid": True, "caught": False},
    ]}
    assert mr.surviving_mutations(vr) == ["m1", "m4"]


def test_repair_prompt_lists_survivors_and_names():
    inv = {"id": "I1", "statement": "add sums", "target": "mypkg.core:add"}
    msgs = mr.build_repair_prompt(inv, [{"name": "test_a"}, {"name": "test_b"}],
                                  ["return a - b"])
    content = msgs[1]["content"]
    assert "test_a, test_b" in content
    assert "return a - b" in content
    assert "FAIL under each" in content


def test_mutation_guided_repair_adds_tests_when_weak(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                   "target": "mypkg.core:add"}])[0]
    weak_test = {"name": "test_weak", "kind": "positive",
                 "code": ("from mypkg.core import add\n\n\n"
                          "def test_weak():\n    assert add(2, 3) is not None\n")}
    strong_test = {"name": "test_strong", "kind": "positive",
                   "code": ("from mypkg.core import add\n\n\n"
                            "def test_strong():\n    assert add(2, 3) == 5\n")}
    mutation = {"description": "subtract instead of add",
                "edits": [{"path": "mypkg/core.py", "find": "return a + b",
                           "replace": "return a - b"}]}
    gen = {"tests": [weak_test], "mutations": [mutation]}
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        assert "subtract instead of add" in msgs[1]["content"]
        return {"content": json.dumps({"tests": [strong_test]}), "timings": {}}

    out = mr.mutation_guided_repair(chat, inv, gen, ws, rounds=1)
    assert calls["n"] == 1
    assert [t["name"] for t in out["generation"]["tests"]] == ["test_weak", "test_strong"]
    assert out["history"][0]["score"] == 0.0
    assert out["history"][0]["survivors"] == 1
    assert out["final_score"] == 1.0


def test_mutation_guided_repair_stops_when_enforced(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                   "target": "mypkg.core:add"}])[0]
    test = {"name": "test_strong", "kind": "positive",
            "code": ("from mypkg.core import add\n\n\n"
                     "def test_strong():\n    assert add(2, 3) == 5\n")}
    mutation = {"description": "subtract", "edits": [
        {"path": "mypkg/core.py", "find": "return a + b", "replace": "return a - b"}]}
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        return {"content": "{}", "timings": {}}

    out = mr.mutation_guided_repair(chat, inv,
                                    {"tests": [test], "mutations": [mutation]},
                                    ws, rounds=1)
    assert calls["n"] == 0
    assert out["final_score"] == 1.0
