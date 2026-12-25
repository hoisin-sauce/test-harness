"""CPU tests for repair_partial in generate_validated."""
from __future__ import annotations

import json
from pathlib import Path

import invariant_tests as it


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8")
    return ws


GOOD = {"name": "test_good", "kind": "positive",
        "code": "from mypkg.core import add\n\n\ndef test_good():\n"
                "    assert add(1, 2) == 3\n"}
BAD = {"name": "test_bad", "kind": "positive",
       "code": "from mypkg.core import add\n\n\ndef test_bad():\n"
               "    assert add(1, 2) == 99\n"}
FIXED = {"name": "test_fixed", "kind": "positive",
         "code": "from mypkg.core import add\n\n\ndef test_fixed():\n"
                 "    assert add(2, 3) == 5\n"}


def _make_chat(repair_reply_tests, calls):
    def chat(msgs, n):
        calls["n"] += 1
        user = msgs[-1]["content"]
        if "PYTEST OUTPUT" in user:
            return {"content": json.dumps({"tests": repair_reply_tests,
                                           "mutations": []})}
        return {"content": json.dumps({"tests": [GOOD, BAD], "mutations": []})}
    return chat


def test_partial_failures_not_repaired_by_default(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                    "target": "mypkg.core:add"}])[0]
    calls = {"n": 0}
    out = it.generate_validated(_make_chat([GOOD, FIXED], calls), [inv], ws,
                                fanout=1, repair_rounds=1)
    rec = out["I1"]
    assert calls["n"] == 1
    assert rec["repairs"] == [{"round": 0, "status": "ok"}]
    assert [t["name"] for t in rec["generation"]["tests"]] == ["test_good", "test_bad"]


def test_partial_failures_repaired_when_enabled(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                    "target": "mypkg.core:add"}])[0]
    calls = {"n": 0}
    out = it.generate_validated(_make_chat([GOOD, FIXED], calls), [inv], ws,
                                fanout=1, repair_rounds=1, repair_partial=True)
    rec = out["I1"]
    assert calls["n"] == 2
    assert rec["repairs"][0]["status"] == "repaired"
    # repaired suite (2 baseline-passing tests) replaces partial original (1 ok)
    names = [t["name"] for t in rec["generation"]["tests"]]
    assert names == ["test_good", "test_fixed"]


def test_partial_repair_salvages_passing_tests_when_repair_still_fails(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                    "target": "mypkg.core:add"}])[0]
    calls = {"n": 0}
    # Repair returns the same failing test and never fixes it.
    out = it.generate_validated(_make_chat([GOOD, BAD], calls), [inv], ws,
                                fanout=1, repair_rounds=1, repair_partial=True)
    rec = out["I1"]
    assert calls["n"] == 2
    names = [t["name"] for t in rec["generation"]["tests"]]
    assert names == ["test_good"]
    assert rec.get("salvaged_tests") == 1
    assert rec["repairs"][0]["status"] == "repaired"
