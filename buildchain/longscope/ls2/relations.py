"""Metamorphic relations for LS2: retry policy with per-source overrides.

Run against the untouched tree: the semantics that already exist (4xx is not
retried, 5xx costs three attempts, transport errors are retried) must pass, and
everything the requirement adds (the policy module, the per-source backoff and
the metrics counter) must fail until it is implemented.
"""
from __future__ import annotations

import importlib

import httpx

EXPECTED_KIND = {
    "relation_success_is_a_single_call": "invariant",
    "relation_4xx_is_not_retried": "invariant",
    "relation_5xx_uses_the_default_three_attempts": "invariant",
    "relation_transport_error_is_retried": "invariant",
    "relation_retry_module_exposes_the_policy_api": "delta",
    "relation_policy_overrides_differ_by_source": "delta",
    "relation_websearch_uses_its_own_backoff": "delta",
    "relation_metrics_records_retries": "delta",
    "relation_with_retry_is_bounded_and_returns": "delta",
}


class _FakeClient:
    """A client whose calls return a scripted status sequence."""

    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.calls = 0

    def get(self, url, params=None, headers=None):
        self.calls += 1
        code = self.statuses.pop(0) if self.statuses else 200
        return httpx.Response(code, json={"ok": code == 200},
                              request=httpx.Request("GET", url))


class _ErrorClient:
    def __init__(self, errors: int = 99):
        self.errors = errors
        self.calls = 0

    def get(self, url, params=None, headers=None):
        self.calls += 1
        raise httpx.ConnectError("transport down")


def _base():
    return importlib.import_module("whack26.research.base")


def _retry(statuses, source: str = "openalex"):
    client = _FakeClient(statuses)
    slept: list[float] = []
    error = None
    try:
        _base().request_with_retries(client, "https://x", source=source,
                                     query="q", sleep=slept.append)
    except Exception as exc:  # noqa: BLE001 - the relation inspects the failure
        error = exc
    return client, slept, error


def relation_success_is_a_single_call():
    """A 200 is returned on the first request and never slept on."""
    client, slept, error = _retry([200])
    assert error is None
    assert client.calls == 1
    assert slept == []


def relation_4xx_is_not_retried():
    """A 400 is a final answer, returned without consuming another attempt."""
    client, _, error = _retry([400, 200])
    assert error is None, "a non-retryable status must be returned, not retried to exhaustion"
    assert client.calls == 1, f"a 400 was retried ({client.calls} calls)"
    assert client.statuses == [200], "the retry consumed a status it should not have"


def relation_5xx_uses_the_default_three_attempts():
    """A persistently retryable status costs exactly three attempts."""
    client, slept, error = _retry([503] * 10)
    assert error is not None
    assert client.calls == 3, f"expected 3 attempts, saw {client.calls}"
    assert slept == [1.0, 4.0], f"default backoff changed: {slept}"


def relation_transport_error_is_retried():
    """A connection failure is retried and then surfaced as an error."""
    client = _ErrorClient()
    slept: list[float] = []
    error = None
    try:
        _base().request_with_retries(client, "https://x", source="openalex",
                                     query="q", sleep=slept.append)
    except Exception as exc:  # noqa: BLE001
        error = exc
    assert error is not None
    assert client.calls == 3, f"transport retries changed: {client.calls}"
    assert slept == [1.0, 4.0]


def relation_retry_module_exposes_the_policy_api():
    """The requirement's public surface exists and is callable."""
    r = importlib.import_module("whack26.research.retry")
    for name in ("RetryPolicy", "DEFAULT_RETRY", "SOURCE_RETRY", "policy_for", "with_retry"):
        assert hasattr(r, name), f"retry.{name} is missing"
    policy = r.policy_for("openalex")
    assert policy.attempts >= 1
    assert isinstance(r.SOURCE_RETRY, dict)


def relation_policy_overrides_differ_by_source():
    """A source with an override must resolve a different policy."""
    r = importlib.import_module("whack26.research.retry")
    assert r.policy_for("websearch") != r.policy_for("openalex"), \
        "websearch must not inherit the default policy"


def relation_websearch_uses_its_own_backoff():
    """The per-source override reaches the shared HTTP helper."""
    r = importlib.import_module("whack26.research.retry")
    policy = r.policy_for("websearch")
    client, slept, error = _retry([503] * 10, source="websearch")
    assert error is not None
    assert client.calls == policy.attempts, (client.calls, policy.attempts)
    assert slept and slept[0] == policy.backoff[0], \
        f"expected the websearch backoff {policy.backoff[0]}, saw {slept[:1]}"


def relation_metrics_records_retries():
    """Retries are counted per source and exposed as retry_counts()."""
    m = importlib.import_module("whack26.research.metrics")
    getattr(m, "RETRY_COUNTS", {}).clear()
    _retry([503, 503, 200], source="openalex")
    counts = m.retry_counts()
    assert counts.get("openalex", 0) == 2, f"expected 2 recorded retries, saw {counts}"


def relation_with_retry_is_bounded_and_returns():
    """with_retry returns the first success and sleeps between attempts."""
    r = importlib.import_module("whack26.research.retry")
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("transient")
        return "ok"

    slept: list[float] = []
    assert r.with_retry(flaky, source="websearch", sleep=slept.append) == "ok"
    assert calls["n"] == 3
    assert slept and slept[0] == r.policy_for("websearch").backoff[0]
