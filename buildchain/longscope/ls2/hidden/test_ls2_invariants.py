"""Hidden tests for LS2: retry semantics through the shared helper."""
from __future__ import annotations

import importlib

import httpx


class FakeClient:
    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.calls = 0

    def get(self, url, params=None, headers=None):
        self.calls += 1
        code = self.statuses.pop(0) if self.statuses else 200
        return httpx.Response(code, json={"ok": code == 200}, request=httpx.Request("GET", url))


def _base():
    return importlib.import_module("whack26.research.base")


def test_5xx_is_retried_policy_attempts():
    r = importlib.import_module("whack26.research.retry")
    b = _base()
    p = r.policy_for("openalex")
    c = FakeClient([503] * (p.attempts + 2))
    slept = []
    try:
        b.request_with_retries(c, "https://x", source="openalex", query="q", sleep=slept.append)
    except Exception:
        pass
    assert c.calls == p.attempts, (c.calls, p.attempts)


def test_4xx_is_not_retried():
    b = _base()
    c = FakeClient([400, 200])
    try:
        b.request_with_retries(c, "https://x", source="openalex", query="q", sleep=lambda s: None)
    except Exception:
        pass
    assert c.calls == 1


def test_per_source_override_changes_backoff():
    r = importlib.import_module("whack26.research.retry")
    b = _base()
    assert r.policy_for("websearch") != r.policy_for("openalex")
    c = FakeClient([503] * 10)
    slept = []
    try:
        b.request_with_retries(c, "https://x", source="websearch", query="q", sleep=slept.append)
    except Exception:
        pass
    assert c.calls == r.policy_for("websearch").attempts
    assert slept and slept[0] == r.policy_for("websearch").backoff[0]


def test_metrics_exposes_retry_counts():
    m = importlib.import_module("whack26.research.metrics")
    assert hasattr(m, "retry_counts") or hasattr(m, "record_retry") or hasattr(m, "RETRY_COUNTS")
