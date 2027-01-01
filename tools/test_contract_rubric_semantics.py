"""CPU tests for rubric-only semantic normalization and matching."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
for _p in (str(ROOT), str(ROOT / "tools"), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design_heldout_bench as dh  # noqa: E402
from harness.design import contract_eval as ce  # noqa: E402


def test_default_semantics_match_generic_omitted_literal_phrasing():
    text = "when minimum is omitted it is 0; omitting minimum is equivalent to passing minimum=0"
    expanded = dh._rubric_expand_text(text)
    assert "default" in expanded and "defaults" in expanded
    assert ce.normalize_semantic_text(text) == text.lower()
    assert dh.match_clauses([{"id": "d", "all_of": [["default", "defaults"]]}],
                            text)["ok"] is True
    # Near-miss: omitted parameter raising an error does not establish a default.
    bad = "when minimum is omitted it raises ValueError"
    assert dh.match_clauses([{"id": "d", "all_of": [["default", "defaults"]]}],
                            bad)["ok"] is False


def test_charset_range_matching_uses_explicit_clause_alternatives():
    text = "every character must be in 'A'..'Z' or '0'..'9'"
    clause = {"id": "c", "all_of": [
        ["'a'..'z'", "'0'..'9'", "a-z", "0-9"]]}
    assert dh.match_clauses([clause], text)["ok"] is True
    bad = "accepts all characters without restriction"
    assert dh.match_clauses([clause], bad)["ok"] is False


def test_zero_retention_concept_and_negation_control():
    text = "amounts sum to zero are still present as a key with value 0"
    clause = {"id": "z", "all_of": [
        ["zero total", "zero sum", "sum to zero", "total is zero"],
        ["still present", "present", "included", "retained", "kept"],
    ]}
    assert dh.match_clauses([clause], text)["ok"] is True
    bad = "zero totals are not included in the result"
    assert dh.match_clauses([clause], bad)["ok"] is False
