"""CPU tests for post-critic baseline salvage in all-fixtures bench."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import invariant_tests as it

BENCH = (Path(__file__).resolve().parent.parent / "buildchain" /
         "invariant_allfixtures_bench.py")


def _load():
    spec = importlib.util.spec_from_file_location("allfix_salvage_test", BENCH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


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


def test_salvage_repairs_failing_test(tmp_path):
    m = _load()
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                    "target": "mypkg.core:add"}])[0]
    root = tmp_path / "work"
    root.mkdir()
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        assert "PYTEST OUTPUT" in msgs[-1]["content"]
        return {"content": json.dumps({"tests": [FIXED], "mutations": []})}

    tests, hist = m.salvage_suite(chat, inv, [GOOD, BAD], ws, root, None,
                                  n_predict=200, max_n_predict=300, tests_per=2)
    assert calls["n"] == 1
    assert hist["status"] == "repaired"
    assert hist["before_passing"] == 1
    assert hist["after_passing"] == 2
    # originally-passing test retained; repaired replacement appended
    assert [t["name"] for t in tests] == ["test_good", "test_fixed"]


def test_salvage_keeps_original_when_repair_not_better(tmp_path):
    m = _load()
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                    "target": "mypkg.core:add"}])[0]
    root = tmp_path / "work"
    root.mkdir()

    def chat(msgs, n):
        return {"content": json.dumps({"tests": [BAD], "mutations": []})}

    tests, hist = m.salvage_suite(chat, inv, [GOOD, BAD], ws, root, None,
                                  n_predict=100, max_n_predict=100)
    assert hist["status"] == "kept_original"
    # monotonic admission keeps the original passing test only
    assert [t["name"] for t in tests] == ["test_good"]


def test_salvage_noop_when_all_pass(tmp_path):
    m = _load()
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                    "target": "mypkg.core:add"}])[0]
    root = tmp_path / "work"
    root.mkdir()
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        return {"content": "{}"}

    tests, hist = m.salvage_suite(chat, inv, [GOOD], ws, root, None)
    assert calls["n"] == 0
    assert hist["status"] == "all_ok"
    assert tests[0]["name"] == "test_good"
