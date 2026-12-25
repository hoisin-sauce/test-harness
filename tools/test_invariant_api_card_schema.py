"""CPU tests for enriched API card (constants, data keys, raises)."""
from __future__ import annotations

from pathlib import Path

import invariant_tests as it


def test_api_card_lists_constants_fields_raises(tmp_path):
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "RANKS = {'arxiv': 2, 'zenodo': 1}\n\n\n"
        "class MyError(ValueError):\n    pass\n\n\n"
        "def rank(rec, *, key='doi'):\n"
        "    if rec.get('doi'):\n"
        "        return rec['doi']\n"
        "    if rec.get('bad'):\n"
        "        raise MyError('bad')\n"
        "    return rec[key]\n", encoding="utf-8")
    inv = it.normalize_invariants([{
        "id": "I1", "statement": "rank uses doi", "target": "mypkg.core:rank"}])[0]
    card = it.api_card(inv, ws)
    assert "PUBLIC API of mypkg/core.py" in card
    assert "module constants: RANKS=" in card
    assert "'arxiv'" in card and "'zenodo'" in card
    assert "data keys/fields referenced" in card
    for k in ("'doi'", "'bad'"):
        assert k in card, (k, card)
    assert "raises: MyError" in card
    assert "rank(rec, *, key='doi')" in card
