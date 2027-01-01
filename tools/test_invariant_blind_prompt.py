"""Regression tests for the source-blind invariant generation prompt."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
BUILDCHAIN = ROOT / "buildchain"
for _p in (str(ROOT), str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import invariant_tests as it  # noqa: E402
import design_heldout_bench as dh  # noqa: E402

CONTRACT = {
    "exports": [{
        "module": "tpkg.mod", "symbol": "fn", "kind": "function",
        "signature": "fn(x, *, limit=5)", "returns": "int",
        "parameters": {"x": "value", "limit": "maximum"},
        "raises": ["ValueError: invalid limit"], "behavior": ["returns x"],
        "contract_refs": [],
    }],
    "testability": ["pure in-memory"],
}


def _inv(statement: str = "fn(x, limit=5) returns x; invalid limit raises ValueError"):
    return {"id": "I1", "statement": statement,
            "target": "tpkg.mod:fn", "covers": ["fn"]}


def test_blind_prompt_uses_public_contract_only_not_source_rules():
    msgs = it.build_blind_generation_prompt(
        _inv(), 2,
        contract_card="BINDING PUBLIC API CONTRACT (binding card)\n",
        contract_json=json.dumps(CONTRACT),
        obligation_card="INVARIANT CLAUSES AND EDGE-CLASS OBLIGATIONS\n")
    system = msgs[0]["content"]
    user = msgs[1]["content"]
    text = system + "\n" + user
    assert "SOURCE OF THE TARGET MODULE" not in text
    assert "Use exactly the module" not in system  # sourced prompt wording removed
    assert "Cover every public callable in the source" not in text
    assert "API card" not in system
    assert "BINDING PUBLIC API CONTRACT" in user
    assert "PUBLIC API CONTRACT JSON" in user
    assert "INVARIANT CLAUSES AND EDGE-CLASS OBLIGATIONS" in user
    assert "Require a negative/expected-failure test ONLY when" in system
    assert "Assertion priority" in system
    assert "public contract formula" in system
    assert "Use typed Python" in system
    assert "type hints" in system
    assert "at least one negative test" not in text
    assert "Write at least 2 test function(s)" in user
    assert "Add more test functions only when" in user
    assert "at most 2" not in user and "maximum of 2" not in user


def test_blind_prompt_allows_additional_tests_without_fixed_cap():
    user = it.build_blind_generation_prompt(_inv(), 2)[1]["content"]
    assert "Write at least 2 test function(s)" in user
    assert "minimum number needed to cover every REQUIRED clause" in user
    assert "Do not write standalone tests for OPTIONAL hint obligations" in user
    assert "Prefer relational/invariant assertions" in user
    assert "Add more test functions only when distinct stated clauses" in user
    assert "consolidate repetitive input matrices" in user
    assert "at most" not in user.lower()


def test_sourced_prompt_keeps_legacy_source_shape(tmp_path):
    ws = tmp_path / "ws"
    (ws / "tpkg").mkdir(parents=True)
    (ws / "tpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "tpkg" / "mod.py").write_text(
        "def fn(x, *, limit=5):\n    return x\n", encoding="utf-8")
    inv = it.normalize_invariants([_inv()])[0]
    msgs = it.build_generation_prompt(
        inv, ws, 1, include_source=True, include_api_card=True)
    text = msgs[0]["content"] + "\n" + msgs[1]["content"]
    assert "SOURCE OF THE TARGET MODULE" in text
    assert "Cover every public callable in the source" in msgs[0]["content"]


def test_benchmark_prompt_feature_combinations():
    inv = it.normalize_invariants([_inv()])[0]
    ws = Path(".")
    all_off = {name: False for name in dh.INVARIANT_FEATURE_NAMES}
    legacy = dh.build_invariant_prompt_fn(CONTRACT, features=all_off)
    legacy_text = "\n".join(m["content"] for m in legacy(inv, ws, 2))
    assert "Cover every public callable in the source" in legacy_text
    assert "BINDING PUBLIC API CONTRACT" not in legacy_text
    assert "INVARIANT CLAUSES AND EDGE-CLASS OBLIGATIONS" not in legacy_text

    prompt_only = dh.build_invariant_prompt_fn(
        CONTRACT, features=dict(all_off, prompt=True))
    prompt_text = "\n".join(m["content"] for m in prompt_only(inv, ws, 2))
    assert "BINDING PUBLIC API CONTRACT" not in prompt_text  # card off
    assert "PUBLIC API CONTRACT JSON" in prompt_text
    assert "Cover every public callable in the source" not in prompt_text

    with_card = dh.build_invariant_prompt_fn(
        CONTRACT, features=dict(all_off, prompt=True, card=True))
    card_text = "\n".join(m["content"] for m in with_card(inv, ws, 2))
    assert "BINDING PUBLIC API CONTRACT" in card_text
    assert "module tpkg.mod:" in card_text
    assert "signature: fn(x, *, limit=5)" in card_text
    assert "INVARIANT CLAUSES AND EDGE-CLASS OBLIGATIONS" not in card_text

    with_obligations = dh.build_invariant_prompt_fn(
        CONTRACT, features=dict(all_off, prompt=True, obligations=True))
    obligation_text = "\n".join(m["content"] for m in with_obligations(inv, ws, 2))
    assert "INVARIANT CLAUSES AND EDGE-CLASS OBLIGATIONS" in obligation_text
    assert "I1:clause:" in obligation_text
    assert "BINDING PUBLIC API CONTRACT" not in obligation_text


def test_invariant_feature_flag_parser_defaults_and_aliases():
    import os
    old = os.environ.pop("DESIGN_HELDOUT_INVARIANT_FEATURES", None)
    try:
        assert dh.invariant_features() == {
            name: True for name in dh.INVARIANT_FEATURE_NAMES}
        assert dh.invariant_features("none") == {
            name: False for name in dh.INVARIANT_FEATURE_NAMES}
        assert dh.invariant_features("all") == {
            name: True for name in dh.INVARIANT_FEATURE_NAMES}
        parsed = dh.invariant_features("fix1, fix2,fix5")
        assert parsed == {"prompt": True, "card": True, "obligations": False,
                          "conformance": False, "sizing": True}
    finally:
        if old is not None:
            os.environ["DESIGN_HELDOUT_INVARIANT_FEATURES"] = old
