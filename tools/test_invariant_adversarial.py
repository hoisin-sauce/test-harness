"""CPU-only tests for tools/invariant_adversarial.py.

Run: python -m pytest tools/test_invariant_adversarial.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import invariant_adversarial as adv
import invariant_tests as it


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8")
    return ws


def _test(name: str, code: str, kind: str = "positive") -> dict:
    return {"name": name, "kind": kind, "code": code}


GENERATED = [
    _test("test_add_positive",
          "from mypkg.core import add\n\n\ndef test_add_positive():\n"
          "    assert add(2, 3) == 5\n"),
]

GOLD = [
    _test("test_gold_positive",
          "from mypkg.core import add\n\n\ndef test_gold_positive():\n"
          "    assert add(2, 3) == 5\n"),
    _test("test_gold_negative",
          "from mypkg.core import add\n\n\ndef test_gold_negative():\n"
          "    assert add(-1, 2) == 1\n"),
]

ADVERSARIAL_SRC = (
    "def add(a, b):\n"
    "    if a < 0 or b < 0:\n"
    "        return 0\n"
    "    return a + b\n"
)

CORRECT_SRC = "def add(a, b):\n    return a + b\n"

WRONG_ON_TEST_SRC = "def add(a, b):\n    return 0\n"


def test_parse_adversarial_json_and_fences():
    payload = {"source": "```python\ndef add(a, b):\n    return a + b\n```",
               "violation": "returns 0 for negatives"}
    parsed = adv.parse_adversarial(json.dumps(payload))
    assert parsed is not None
    assert parsed["source"] == "def add(a, b):\n    return a + b"
    assert parsed["violation"] == "returns 0 for negatives"
    assert adv.parse_adversarial("not json") is None
    assert adv.parse_adversarial(json.dumps({"violation": "x"})) is None


def test_prompt_includes_invariant_tests_and_source(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums two ints",
                                    "target": "mypkg.core:add"}])[0]
    msgs = adv.build_adversarial_prompt(inv, GENERATED, ws, include_source=True)
    assert adv.ADVERSARIAL_SYS in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "add sums two ints" in user
    assert "test_add_positive" in user
    assert "assert add(2, 3) == 5" in user
    assert "def add(a, b):" in user
    assert "mypkg/core.py" in user


def test_evaluate_adversarial_reports_survivor(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums two ints",
                                    "target": "mypkg.core:add"}])[0]
    ev = adv.evaluate_adversarial(inv, GENERATED, GOLD, ws, ADVERSARIAL_SRC)
    assert ev["verdict"] == "survivor", ev
    assert ev["survivor"] is True
    assert ev["passes_generated"] is True
    assert ev["violates_invariant"] is True
    assert ev["generated_baseline_passing"] == 1
    assert ev["generated_passed"] == 1
    assert ev["gold_failed"] == ["test_gold_negative"]


def test_evaluate_adversarial_caught_by_tests(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums two ints",
                                    "target": "mypkg.core:add"}])[0]
    ev = adv.evaluate_adversarial(inv, GENERATED, GOLD, ws, CORRECT_SRC)
    assert ev["verdict"] == "caught", ev
    assert ev["survivor"] is False
    assert ev["passes_generated"] is True
    assert ev["violates_invariant"] is False
    assert ev["identical_to_reference"] is True


def test_evaluate_adversarial_candidate_fails_generated_test(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums two ints",
                                    "target": "mypkg.core:add"}])[0]
    ev = adv.evaluate_adversarial(inv, GENERATED, GOLD, ws, WRONG_ON_TEST_SRC)
    assert ev["verdict"] == "does_not_pass_tests", ev
    assert ev["survivor"] is False
    assert ev["passes_generated"] is False
    assert len(ev["generated_failures"]) == 1


def test_generate_adversarial_parses_model_reply(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums two ints",
                                    "target": "mypkg.core:add"}])[0]
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        assert "test_add_positive" in msgs[1]["content"]
        return {"content": json.dumps({"source": ADVERSARIAL_SRC,
                                       "violation": "negative inputs return 0"}),
                "timings": {"predicted_n": 42}}

    out = adv.generate_adversarial(chat, inv, GENERATED, ws, n_candidates=2)
    assert calls["n"] == 2
    assert len(out) == 2
    for c in out:
        assert c["parse"] == "ok"
        assert c["source"].strip() == ADVERSARIAL_SRC.strip()
        assert "negative" in c["violation"]
        assert c["predicted_n"] == 42


def test_generate_adversarial_handles_unparsed_reply(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums two ints",
                                    "target": "mypkg.core:add"}])[0]
    out = adv.generate_adversarial(lambda m, n: {"content": "no json here"},
                                   inv, GENERATED, ws, n_candidates=1)
    assert out[0]["parse"] == "unparsed"
    assert out[0]["source"] == ""


def test_evaluate_adversarial_bounds_hanging_candidate(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums two ints",
                                    "target": "mypkg.core:add"}])[0]
    hang = "def add(a, b):\n    while True:\n        pass\n"
    import time
    t0 = time.time()
    ev = adv.evaluate_adversarial(inv, GENERATED, GOLD, ws, hang,
                                  pytest_timeout=0.5)
    assert time.time() - t0 < 10
    assert ev["passes_generated"] is False
    assert ev["verdict"] == "does_not_pass_tests"
