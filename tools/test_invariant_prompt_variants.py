"""CPU-only tests for tools/invariant_prompt_variants.py.

Run: python -m pytest tools/test_invariant_prompt_variants.py -q
"""
from __future__ import annotations

from pathlib import Path

import invariant_prompt_variants as v


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "class Store:\n"
        "    def add(self, key, source):\n"
        "        self.rows = []\n\n"
        "    def _private(self):\n"
        "        pass\n\n\n"
        "class Resp:\n"
        "    def __init__(self, status_code, headers=None):\n"
        "        self.status_code = status_code\n\n\n"
        "def add(a, b):\n"
        "    return a + b\n", encoding="utf-8")
    return ws


def _inv(target: str = "mypkg.core:add") -> dict:
    return {"id": "I1", "statement": "add sums", "target": target,
            "covers": [], "oracle": "relation"}


def test_api_card_lists_public_signatures(tmp_path):
    ws = _ws(tmp_path)
    card = v.api_card(_inv(), ws)
    assert "PUBLIC API of mypkg/core.py" in card
    assert "add(a, b)" in card
    assert "class Store" in card
    assert "add(self, key, source)" in card
    assert "_private" not in card
    # constructor parameters are rendered without self, including kw-only
    assert "class Resp(status_code, headers)" in card


def test_api_card_empty_without_target(tmp_path):
    ws = _ws(tmp_path)
    assert v.api_card(_inv(target=""), ws) == ""


def test_prompt_with_api_card_inserts_before_reply_instruction(tmp_path):
    ws = _ws(tmp_path)
    msgs = v.build_prompt_with_api_card(_inv(), ws)
    content = msgs[1]["content"]
    assert "MINIMAL CORRECT API USAGE" in content
    assert content.index("MINIMAL CORRECT API USAGE") < content.index("Reply with the tests")


def test_prompt_without_card_is_unchanged(tmp_path):
    ws = _ws(tmp_path)
    msgs = v.build_prompt_with_api_card(_inv(target=""), ws)
    assert "MINIMAL CORRECT API USAGE" not in msgs[1]["content"]

def test_single_scenario_prompt_rules(tmp_path):
    ws = _ws(tmp_path)
    msgs = v.build_prompt_single_scenario(_inv(), ws)
    content = msgs[1]["content"]
    assert "SMALL, INDEPENDENT tests" in content
    assert "one scenario per test function" in content
    assert content.index("SMALL, INDEPENDENT tests") < content.index("Reply with the tests")
