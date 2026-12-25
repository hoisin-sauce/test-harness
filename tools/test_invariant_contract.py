"""CPU tests for statement-derived oracle-free obligations."""
from __future__ import annotations

from pathlib import Path

import invariant_contract as ic


def _inv(statement: str) -> dict:
    return {"id": "I1", "statement": statement,
            "target": "tpkg.mod:fn", "covers": ["fn"]}


def test_statement_obligations_cover_clauses_and_hints():
    inv = _inv("fn(items, *, limit=5) returns a tuple; limit must be an int "
               ">= 1 and not bool otherwise ValueError; items are never mutated; "
               "output order is sorted ascending; repeated calls are idempotent")
    obs = ic.statement_obligations(inv)
    text = " | ".join(o["text"] for o in obs)
    assert any(o["kind"] == "clause" for o in obs)
    assert "type-validation matrix" in text
    assert "copy/alias isolation" in text
    assert "order discriminator" in text
    assert "idempotence" in text
    assert "boundary/off-by-one" in text
    assert "synthetic-only" in ic.statement_obligation_card(obs)


def test_statement_obligation_prompt_keeps_blind_caveat(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "tpkg").mkdir(parents=True)
    (ws / "tpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "tpkg" / "mod.py").write_text(
        "def wrong_synthetic_helper():\n    return 1\n", encoding="utf-8")
    inv = _inv("fn(x) returns x; raises ValueError when x is None")
    msgs = ic.build_statement_obligation_prompt(
        inv, ws, 2, include_source=True, include_api_card=False,
        synthetic_source=True)
    assert "BLIND-MODE CAVEAT" in msgs[0]["content"]
    assert "SYNTHETIC REFERENCE MODULE SOURCE" in msgs[1]["content"]
    assert "INVARIANT CLAUSES AND EDGE-CLASS OBLIGATIONS" in msgs[1]["content"]
    obs_part = msgs[1]["content"].split("INVARIANT CLAUSES AND EDGE-CLASS OBLIGATIONS", 1)[1]
    assert "wrong_synthetic_helper" not in obs_part
    # Default grounded builder still includes ordinary source obligations text.
    assert "SYNTHETIC-SOURCE OBLIGATIONS" not in msgs[1]["content"]
