"""CPU tests for deterministic public-contract API cards."""
from __future__ import annotations

from harness.invariant.support import contract_card


CONTRACT = {
    "exports": [
        {
            "module": "tpkg.mod", "symbol": "fn", "kind": "function",
            "signature": "fn(items, *, limit=5)", "returns": "tuple",
            "parameters": {"items": "input values", "limit": "maximum rows"},
            "raises": ["ValueError: when limit is invalid"],
            "behavior": ["returns a sorted snapshot", "does not mutate items"],
            "contract_refs": ["R1"],
        },
        {
            "module": "tpkg.mod", "symbol": "RANKS", "kind": "constant",
            "value": ["alpha", "beta"], "value_kind": "set",
            "parameters": {}, "returns": "", "raises": [],
            "behavior": ["exact rank members"], "contract_refs": ["R2"],
        },
        {
            "module": "tpkg.mod", "symbol": "Box", "kind": "class",
            "signature": "Box(size)", "parameters": {"size": "capacity"},
            "returns": "Box instance", "raises": [],
            "behavior": ["stateful box"], "contract_refs": ["R3"],
        },
        {
            "module": "tpkg.mod", "symbol": "Box.add", "kind": "method",
            "signature": "add(self, item)", "parameters": {"item": "item"},
            "returns": "None", "raises": [],
            "behavior": ["stores item"], "contract_refs": ["R3"],
        },
        {
            "module": "tpkg.mod", "symbol": "Runner", "kind": "protocol",
            "signature": "Runner()", "methods": ["run()"],
            "attributes": ["status"], "bases": ["object"],
            "parameters": {}, "returns": "", "raises": [],
            "behavior": ["transport protocol"], "contract_refs": [],
        },
    ],
    "testability": ["pure in-memory", "inject fake transport"],
}


def _inv():
    return {"id": "I1", "statement": "fn returns a sorted snapshot",
            "target": "tpkg.mod:fn", "covers": ["fn"]}


def test_contract_card_is_deterministic_and_contains_public_metadata():
    first = contract_card.render_contract_api_card(CONTRACT, _inv())
    second = contract_card.render_contract_api_card(CONTRACT, _inv())
    assert first == second
    assert "BINDING PUBLIC API CONTRACT" in first
    assert "module tpkg.mod:" in first
    assert "[referenced by invariant]" in first
    assert "function fn" in first
    assert "signature: fn(items, *, limit=5)" in first
    assert "parameter items: input values" in first
    assert "parameter limit: maximum rows" in first
    assert "raises: ValueError: when limit is invalid" in first
    assert "returns: tuple" in first
    assert "behavior: returns a sorted snapshot" in first
    assert "constant RANKS" in first
    assert "value: [\"alpha\", \"beta\"]" in first
    assert "value_kind: set" in first
    assert "class Box" in first
    assert "signature: Box(size)" in first
    assert "method Box.add" in first
    assert "signature: add(self, item)" in first
    assert "protocol Runner" in first
    assert "methods: [\"run()\"]" in first
    assert "attributes: [\"status\"]" in first
    assert "bases: [\"object\"]" in first
    assert "testability: pure in-memory; inject fake transport" in first
    assert "R1" not in first  # contract_refs are not prompt behavior facts


def test_contract_card_renders_formula_and_assertion_guidance():
    contract = {"exports": [{
        "module": "tpkg.mod", "symbol": "fn", "kind": "function",
        "signature": "fn(x, scale=1)", "returns": "int",
        "parameters": {"x": "amount", "scale": "multiplier"},
        "raises": [], "behavior": ["returns x * scale"],
        "contract_refs": [],
        "rules": {"formula": "x * scale"},
        "examples": [{"args": [3], "kwargs": {"scale": 2}, "expected": 6}],
    }]}
    text = contract_card.render_contract_api_card(contract, _inv())
    assert "public formula: x * scale" in text
    assert "example check:" in text
    assert "derive expected values from the public formula" in text


def test_contract_card_empty_or_malformed_is_safe():
    assert "no contract exports declared" in contract_card.render_contract_api_card({})
    assert "no contract exports declared" in contract_card.render_contract_api_card(None)
    assert contract_card.render_contract_api_card("not-a-contract") == \
        contract_card.render_contract_api_card({})


def test_contract_card_has_no_workspace_or_hidden_data_dependency():
    # The helper signature accepts only public contract + invariant metadata;
    # no workspace/source/gold parameter exists.
    import inspect
    params = list(inspect.signature(
        contract_card.render_contract_api_card).parameters)
    assert params == ["contract", "invariant"]
    text = contract_card.render_contract_api_card(CONTRACT, _inv())
    for forbidden in ("gold_files", "visible_tests", "gold_tests",
                      "mutations", "test_plan"):
        assert forbidden not in text
    stats = contract_card.contract_api_card_stats(CONTRACT, _inv())
    assert stats["exports"] == 5
    assert stats["modules"] == ["tpkg.mod"]
    assert stats["card_chars"] == len(text)
