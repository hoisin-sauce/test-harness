"""CPU-only tests for tools/invariant_adversarial_repair.py."""
from __future__ import annotations

import json
from pathlib import Path

import invariant_adversarial_repair as ar
import invariant_tests as it


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8")
    return ws


def _inv() -> dict:
    return it.normalize_invariants([{
        "id": "I1", "statement": "add returns a+b",
        "target": "mypkg.core:add"}])[0]


EXISTING = [{"name": "test_pos", "kind": "positive",
             "code": "from mypkg.core import add\n\n\ndef test_pos():\n"
                     "    assert add(2, 3) == 5\n"}]

CANDIDATE = ("def add(a, b):\n"
             "    if a < 0 or b < 0:\n"
             "        return 0\n"
             "    return a + b\n")


def test_prompt_has_reference_candidate_and_violation(tmp_path):
    ws = _ws(tmp_path)
    msgs = ar.build_adversarial_repair_prompt(
        _inv(), EXISTING, CANDIDATE, "negative inputs return 0", ws)
    assert ar.ADV_REPAIR_SYS in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "REFERENCE IMPLEMENTATION" in user
    assert "CANDIDATE INCORRECT IMPLEMENTATION" in user
    assert CANDIDATE.strip() in user
    assert "negative inputs return 0" in user
    assert "test_pos" in user
    assert "Reply with the additional tests as JSON now." in user


def test_evaluate_new_tests_accepts_only_catching_tests(tmp_path):
    ws = _ws(tmp_path)
    good = {"name": "test_neg", "kind": "negative",
            "code": "from mypkg.core import add\n\n\ndef test_neg():\n"
                    "    assert add(-1, 2) == 1\n"}
    passes_both = {"name": "test_pass_both", "kind": "positive",
                   "code": "from mypkg.core import add\n\n\ndef test_pass_both():\n"
                           "    assert add(1, 2) == 3\n"}
    fails_ref = {"name": "test_bad", "kind": "positive",
                 "code": "from mypkg.core import add\n\n\ndef test_bad():\n"
                         "    assert add(1, 2) == 99\n"}
    ev = ar.evaluate_new_tests(_inv(), [good, passes_both, fails_ref], ws, CANDIDATE)
    assert [t["name"] for t in ev["accepted"]] == ["test_neg"]
    rej = {r["name"]: r["reason"] for r in ev["rejected"]}
    assert rej == {"test_pass_both": "passes_candidate",
                   "test_bad": "fails_reference"}


def test_adversarial_guided_repair_appends_accepted_test(tmp_path):
    ws = _ws(tmp_path)
    inv = _inv()
    good = {"name": "test_neg", "kind": "negative",
            "code": "from mypkg.core import add\n\n\ndef test_neg():\n"
                    "    assert add(-1, 2) == 1\n"}
    useless = {"name": "test_useless", "kind": "positive",
               "code": "from mypkg.core import add\n\n\ndef test_useless():\n"
                       "    assert add(1, 2) == 3\n"}
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        assert "negative inputs return 0" in msgs[1]["content"]
        return {"content": json.dumps({"tests": [good, useless]}),
                "timings": {"predicted_n": 10}}

    out = ar.adversarial_guided_repair(
        chat, inv, {"tests": EXISTING, "mutations": []},
        CANDIDATE, "negative inputs return 0", ws, rounds=1)
    assert calls["n"] == 1
    names = [t["name"] for t in out["generation"]["tests"]]
    assert names == ["test_pos", "test_neg"]
    assert out["n_added"] == 1
    assert out["history"][0]["accepted"] == 1
    assert out["history"][0]["proposed"] == 2
    assert out["history"][0]["rejected"][0]["reason"] == "passes_candidate"


def test_adversarial_guided_repair_unparsed_reply(tmp_path):
    ws = _ws(tmp_path)
    out = ar.adversarial_guided_repair(
        lambda m, n: {"content": "not json"},
        _inv(), {"tests": EXISTING, "mutations": []},
        CANDIDATE, "x", ws, rounds=1)
    assert out["n_added"] == 0
    assert out["history"][0]["status"] == "unparsed"
