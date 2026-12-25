"""Visible tests for LS2: the retry policy API."""
from __future__ import annotations

import importlib


def test_retry_module_exists():
    r = importlib.import_module("whack26.research.retry")
    for name in ("RetryPolicy", "DEFAULT_RETRY", "SOURCE_RETRY", "policy_for", "with_retry"):
        assert hasattr(r, name), name


def test_policy_for_default_and_override():
    r = importlib.import_module("whack26.research.retry")
    p = r.policy_for("openalex")
    assert p.attempts >= 1
    assert isinstance(r.SOURCE_RETRY, dict)


def test_metrics_retry_api_exists():
    m = importlib.import_module("whack26.research.metrics")
    assert isinstance(getattr(m, "RETRY_COUNTS", None), dict)
    assert callable(getattr(m, "record_retry", None))
    counts = m.retry_counts()
    assert isinstance(counts, dict)
