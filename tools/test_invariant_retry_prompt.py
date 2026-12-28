"""CPU-only tests for tools/invariant_retry_prompt.py."""
from __future__ import annotations

from pathlib import Path

import invariant_retry_prompt as rp
import invariant_tests as it


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "netpkg").mkdir(parents=True)
    (ws / "netpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "netpkg" / "client.py").write_text(
        "RETRYABLE = {429, 500, 502, 503, 504}\n"
        "BACKOFF = (0.1, 0.2)\n\n"
        "class SourceError(Exception):\n    pass\n\n"
        "class FakeResp:\n    def __init__(self, status_code):\n"
        "        self.status_code = status_code\n\n"
        "def get_with_retries(client, url, *, sleep=lambda s: None, retries=2):\n"
        "    return client.get(url)\n", encoding="utf-8")
    return ws


def test_retry_prompt_contains_example_and_rules(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{
        "id": "G2", "statement": "retries retryable statuses with clamped backoff",
        "target": "netpkg.client:get_with_retries"}])[0]
    msgs = rp.build_retry_prompt(inv, ws, 2, include_source=True)
    assert msgs[0]["content"] == it.GENERATOR_SYS
    user = msgs[1]["content"]
    assert "injected interface object" in user
    assert "recording callable" in user
    assert "pytest.raises" in user
    assert "assert False" in user  # mentioned as forbidden, not used as test
    assert "def get_with_retries(client, url" in user  # source grounding kept
    assert "BACKOFF[0]" not in user
    assert user.rstrip().endswith("Reply with the tests and counterexample mutations as JSON now.")


def test_retry_prompt_without_source_omits_source(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{
        "id": "G2", "statement": "retries retryable statuses with clamped backoff",
        "target": "netpkg.client:get_with_retries"}])[0]
    msgs = rp.build_retry_prompt(inv, ws, 2, include_source=False)
    user = msgs[1]["content"]
    assert "injected interface object" in user
    assert "recording callable" in user
    assert "SOURCE OF THE TARGET MODULE" not in user
