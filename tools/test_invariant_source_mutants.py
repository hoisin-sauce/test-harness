"""CPU tests for deterministic source mutants."""
from __future__ import annotations

import json
from pathlib import Path

import invariant_source_mutants as sm
import invariant_tests as it


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def sign(x):\n"
        "    if x < 0:\n"
        "        return -1\n"
        "    if x == 0:\n"
        "        return 0\n"
        "    return 1\n\n\n"
        "def label(s):\n"
        "    return s.strip().lower()\n", encoding="utf-8")
    return ws


def _inv() -> dict:
    return it.normalize_invariants([{
        "id": "I1", "statement": "sign returns sign of x; label trims/lowercases",
        "target": "mypkg.core:sign"}])[0]


def test_generate_source_mutants_compile_and_vary(tmp_path):
    ws = _ws(tmp_path)
    src = (ws / "mypkg" / "core.py").read_text(encoding="utf-8")
    mutants = sm.generate_source_mutants(src, max_mutants=12)
    assert mutants
    assert len(mutants) <= 12
    for m in mutants:
        assert isinstance(m["source"], str)
        assert m["source"] != src
        compile(m["source"], "<m>", "exec")
    ops = {m.get("operation", "") for m in mutants}
    assert any("comparison" in o or "if condition" in o or "constant" in o for o in ops), ops


def test_evaluate_source_mutants_scores_weak_and_strong(tmp_path):
    ws = _ws(tmp_path)
    inv = _inv()
    weak = [{"name": "test_pos", "kind": "positive",
             "code": "from mypkg.core import sign\n\n\ndef test_pos():\n"
                     "    assert sign(2) == 1\n"}]
    strong = [{"name": "test_all", "kind": "positive",
               "code": "from mypkg.core import sign\n\n\ndef test_all():\n"
                       "    assert sign(-3) == -1\n"
                       "    assert sign(0) == 0\n"
                       "    assert sign(5) == 1\n"}]
    ev_weak = sm.evaluate_source_mutants(inv, weak, ws, max_mutants=12)
    ev_strong = sm.evaluate_source_mutants(inv, strong, ws, max_mutants=12)
    assert ev_weak["valid"] > 0
    assert ev_weak["caught"] < ev_strong["caught"]
    assert ev_strong["score"] > ev_weak["score"]
    assert ev_weak["survivors"]


def test_repair_with_source_mutants_adds_killing_test(tmp_path):
    ws = _ws(tmp_path)
    inv = _inv()
    initial = [{"name": "test_neg", "kind": "positive",
                "code": "from mypkg.core import sign\n\n\ndef test_neg():\n"
                        "    assert sign(-3) == -1\n"}]
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        assert "SURVIVED" in msgs[1]["content"]
        return {"content": json.dumps({"tests": [{
            "name": "test_zero_and_pos", "kind": "positive",
            "code": "from mypkg.core import sign\n\n\ndef test_zero_and_pos():\n"
                    "    assert sign(0) == 0\n"
                    "    assert sign(5) == 1\n"}]})}

    out = sm.repair_with_source_mutants(chat, inv, initial, ws,
                                        max_mutants=8, rounds=1)
    assert calls["n"] == 1
    assert out["added"] >= 1
    assert any(t["name"] == "test_zero_and_pos" for t in out["tests"])
    assert out["history"][0]["survivors"] > 0
