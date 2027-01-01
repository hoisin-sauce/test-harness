"""Manifest/availability checks for tools/run_cpu_checks.py test lists."""
from __future__ import annotations

import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import run_cpu_checks as rcc  # noqa: E402


def test_registered_cpu_test_files_all_exist():
    listed = list(rcc.CORE_TESTS) + list(rcc.INVARIANT_TESTS)
    assert len(listed) == len(set(listed))
    assert rcc.missing_listed_test_files(listed) == []
    assert "test_invariant_guard_fallback.py" in rcc.INVARIANT_TESTS
    assert "test_invariant_logic_verifier.py" in rcc.INVARIANT_TESTS


def test_missing_listed_test_files_reports_missing_and_allows_optional():
    synthetic = "__missing_neutral_test__.py"
    assert rcc.missing_listed_test_files([synthetic]) == [synthetic]
    optional = frozenset({synthetic})
    assert rcc.missing_listed_test_files([synthetic], optional=optional) == []
    try:
        rcc._existing([synthetic])
    except FileNotFoundError as exc:
        assert synthetic in str(exc)
    else:
        raise AssertionError("missing required test file must fail closed")
