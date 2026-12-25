"""CPU test: pytest subprocess decoding survives non-UTF-8 locale output."""
from __future__ import annotations

import invariant_tests as it


def test_run_pytest_decodes_utf8_output_safely(tmp_path):
    (tmp_path / "tests").mkdir()
    f = tmp_path / "tests" / "test_utf8.py"
    f.write_text(
        "def test_fail_with_unicode():\n"
        "    print('caf\u00e9 \u2713')\n"
        "    assert 1 == 2\n", encoding="utf-8")
    r = it.run_pytest(tmp_path, f, timeout=30)
    assert r["ok"] is False
    assert "assert 1 == 2" in r["tail"] or "AssertionError" in r["tail"]
