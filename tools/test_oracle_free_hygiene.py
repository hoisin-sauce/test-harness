"""Hygiene guard: no held-out fixture tailoring in blind prompt builders.

This test is intentionally strict about *string constants and prompt text*
in the modules that build source-blind prompts/obligations. It is the
automated defense against re-introducing gold-fixture conventions (masks,
constants, signatures, schema fields, ordering rules, examples) into the
generic oracle-free constructor.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

# Fixture-specific vocabulary/literals that must not appear in prompt
# builders. Generic English words are deliberately not included.
FORBIDDEN_BLIND_TERMS = (
    "SECRET_KEYS",
    "SOURCE_RANK",
    "CAPABILITIES",
    "BACKOFF_SEQUENCE",
    "RETRYABLE_STATUSES",
    "api_key",
    "redact_text",
    "rank_records",
    "identity_key",
    "WindowLimiter",
    "PaginationError",
    "QueryError",
    "PathTraversal",
    "LRUCache",
    "TTLCache",
    "RingBuffer",
    "BudgetExceeded",
    "window_index",
    "next_cursor",
    "after_seq",
    "safe_join",
    "canonicalize",
    "select_sources",
    "invalidate",
    "refresh=True",
    "default ttl",
    "cursor=0",
    "limit=5",
    "ttl=60",
    "prefix None",
    "client, url",
    "sleep=<",
    "retries=<",
    "sk-",
    "bearer",
    "arxiv",
    "DOI",
    "'***'",
)

BLIND_PROMPT_MODULES = (
    "invariant_synthetic_reference.py",
    "invariant_contract.py",
    "invariant_tests.py",
    "invariant_checklist_critic.py",
    "invariant_obligations.py",
)


def _string_constants(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append(node.value)
    return out


def test_blind_prompt_builders_have_no_fixture_tailoring_terms():
    hits: list[tuple[str, str]] = []
    for name in BLIND_PROMPT_MODULES:
        path = TOOLS / name
        if not path.exists():
            continue
        # Inspect string constants only: identifiers/comments are code, while
        # prompts/caveats/cards are built from string constants.
        for s in _string_constants(path):
            low = s.lower()
            for term in FORBIDDEN_BLIND_TERMS:
                if term.lower() in low:
                    hits.append((name, term))
    assert not hits, f"fixture-specific tailoring terms in prompt strings: {hits}"
    # No fixture IDs in prompt-builder string constants.
    for name in BLIND_PROMPT_MODULES:
        path = TOOLS / name
        if not path.exists():
            continue
        for s in _string_constants(path):
            import re
            assert not re.search(r"\bG(?:[1-9]|1[0-4])\b", s), (
                f"fixture ID in prompt string of {name}: {s[:120]!r}")


def test_neutral_blind_prompts_contain_no_fixture_terms(tmp_path):
    import invariant_checklist_critic as cc
    import invariant_contract as ic
    import invariant_obligations as ob
    import invariant_synthetic_reference as sr
    import invariant_tests as it

    ws = tmp_path / "ws"
    (ws / "demopkg").mkdir(parents=True)
    (ws / "demopkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "demopkg" / "clamp.py").write_text(
        "def clamp(x, lo=0, hi=10):\n"
        "    if lo > hi:\n        raise ValueError('lo>hi')\n"
        "    return max(lo, min(x, hi))\n", encoding="utf-8")
    inv = it.normalize_invariants([{
        "id": "NEUTRAL1",
        "statement": "clamp(x, lo, hi) returns x clamped into [lo, hi]; "
                     "lo > hi raises ValueError",
        "target": "demopkg.clamp:clamp",
        "covers": ["clamp"],
    }])[0]
    ref = sr.parse_reference(json.dumps({
        "semantics": "clamp x to bounds", "public_contract": ["clamp(x, lo, hi)"],
        "state_model": "none",
        "edge_cases": [{"input": "clamp(5,0,10)", "expected": "5", "why": "in"}],
        "uncertainties": [],
    }))
    prompts = []
    prompts.append(("synth", sr.build_synthesis_prompt(inv, None, include_source=False,
                                                       include_api_card=False)))
    prompts.append(("code", sr.build_implementation_prompt(inv, ref, None,
                                                           include_source=False,
                                                           include_api_card=False)))
    prompts.append(("code_critic", sr.build_implementation_critic_prompt(
        inv, ref, "def clamp(x, lo=0, hi=10):\n    return x\n", None,
        include_source=False, include_api_card=False)))
    prompts.append(("gen", it.build_generation_prompt(
        inv, ws, 2, include_source=False, include_api_card=False,
        synthetic_source=True)))
    prompts.append(("contract", ic.build_statement_obligation_prompt(
        inv, ws, 2, include_source=False, include_api_card=False,
        synthetic_source=True)))
    prompts.append(("obligations", ob.build_obligation_prompt(
        inv, ws, 2, include_source=False, include_api_card=False,
        synthetic_source=True)))
    prompts.append(("checklist", cc.build_checklist_prompt(
        inv, [{"name": "test_clamp", "kind": "positive",
               "code": "def test_clamp():\n    assert True\n"}],
        ws, include_source=False, synthetic_source=True)))
    blob = "\n".join(m.get("content", "") for _, msgs in prompts for m in msgs)
    low = blob.lower()
    hits = [t for t in FORBIDDEN_BLIND_TERMS if t.lower() in low]
    assert not hits, f"fixture terms in neutral blind prompt: {hits}"
    # Gold test/mutant function names must not appear either.
    assert "test_prefix_deletes_only_matching_rows" not in blob
    assert "lowest source rank wins" not in low
