"""Expanded hidden tests for LS2: retry policy, helper routing, metrics."""
from __future__ import annotations

import importlib

import httpx
import pytest


class FakeClient:
    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.calls = 0
        self.seen = []

    def get(self, url, params=None, headers=None):
        self.calls += 1
        self.seen.append((url, params, headers))
        code = self.statuses.pop(0) if self.statuses else 200
        return httpx.Response(
            code,
            json={"ok": code == 200},
            request=httpx.Request("GET", url),
        )


class ErrorClient:
    def __init__(self, exc_cls, errors=10):
        self.exc_cls = exc_cls
        self.errors = errors
        self.calls = 0

    def get(self, url, params=None, headers=None):
        self.calls += 1
        raise self.exc_cls("transport down")


class FlakyErrorClient:
    def __init__(self, failures, exc_cls=httpx.ConnectError):
        self.failures = failures
        self.exc_cls = exc_cls
        self.calls = 0

    def get(self, url, params=None, headers=None):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc_cls("transport down")
        return httpx.Response(
            200, json={"ok": True}, request=httpx.Request("GET", url)
        )


@pytest.fixture(autouse=True)
def _clean_retry_counts():
    m = importlib.import_module("whack26.research.metrics")
    if isinstance(getattr(m, "RETRY_COUNTS", None), dict):
        m.RETRY_COUNTS.clear()
    yield
    if isinstance(getattr(m, "RETRY_COUNTS", None), dict):
        m.RETRY_COUNTS.clear()


def _retry_module():
    return importlib.import_module("whack26.research.retry")


def _base():
    return importlib.import_module("whack26.research.base")


def _metrics():
    return importlib.import_module("whack26.research.metrics")


def _call(statuses, source="openalex", params=None, headers=None):
    base = _base()
    client = FakeClient(statuses)
    slept = []
    response = None
    error = None
    try:
        response = base.request_with_retries(
            client,
            "https://example.test",
            source=source,
            query="q",
            sleep=slept.append,
            params=params,
            headers=headers,
        )
    except Exception as exc:  # noqa: BLE001 - captured for inspection
        error = exc
    return client, slept, response, error


def _expected_sleeps(policy, count):
    if not policy.backoff:
        return [0.0] * count
    last = len(policy.backoff) - 1
    return [policy.backoff[min(i, last)] for i in range(count)]


# --- retry policy module surface -------------------------------------------

@pytest.mark.parametrize(
    "name",
    ["RetryPolicy", "DEFAULT_RETRY", "SOURCE_RETRY", "policy_for", "with_retry"],
)
def test_retry_module_exposes_name(name):
    r = _retry_module()
    assert hasattr(r, name), f"retry.{name} is missing"


def test_default_retry_is_retrypolicy_instance():
    r = _retry_module()
    assert isinstance(r.DEFAULT_RETRY, r.RetryPolicy)


def test_default_retry_attempts_is_three():
    r = _retry_module()
    assert r.DEFAULT_RETRY.attempts == 3


def test_default_retry_backoff_sequence():
    r = _retry_module()
    assert tuple(r.DEFAULT_RETRY.backoff) == (1.0, 4.0)


def test_retry_backoff_is_sequence_not_scalar():
    r = _retry_module()
    backoff = r.DEFAULT_RETRY.backoff
    assert not isinstance(backoff, (int, float, str, bytes))
    assert hasattr(backoff, "__getitem__")
    assert len(backoff) >= 1


def test_retrypolicy_custom_fields():
    r = _retry_module()
    policy = r.RetryPolicy(
        attempts=5, backoff=(0.25, 0.5), retry_statuses=frozenset({429})
    )
    assert policy.attempts == 5
    assert tuple(policy.backoff) == (0.25, 0.5)
    assert frozenset(policy.retry_statuses) == frozenset({429})


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_default_retry_statuses_include(status):
    r = _retry_module()
    assert status in frozenset(r.DEFAULT_RETRY.retry_statuses)


def test_source_retry_is_a_dict():
    r = _retry_module()
    assert isinstance(r.SOURCE_RETRY, dict)


def test_source_retry_contains_websearch_policy():
    r = _retry_module()
    assert "websearch" in r.SOURCE_RETRY
    assert isinstance(r.SOURCE_RETRY["websearch"], r.RetryPolicy)


def test_policy_for_websearch_returns_override():
    r = _retry_module()
    assert r.policy_for("websearch") == r.SOURCE_RETRY["websearch"]


DEFAULT_SOURCES = [
    "openalex", "arxiv", "semantic_scholar", "huggingface", "zenodo",
    "kaggle", "dataverse", "openml", "datagov", "datacite", "wikipedia",
    "catalog",
]


@pytest.mark.parametrize("source", DEFAULT_SOURCES)
def test_policy_for_non_overridden_sources_use_default(source):
    r = _retry_module()
    assert r.policy_for(source) == r.DEFAULT_RETRY


def test_websearch_override_differs_from_default():
    r = _retry_module()
    ws = r.policy_for("websearch")
    assert ws != r.DEFAULT_RETRY
    assert tuple(ws.backoff) != tuple(r.DEFAULT_RETRY.backoff)
    assert len(ws.backoff) >= 1


# --- with_retry -------------------------------------------------------------

def test_with_retry_success_first_call():
    r = _retry_module()
    calls = {"n": 0}

    def ok():
        calls["n"] += 1
        return "value"

    slept = []
    assert r.with_retry(ok, source="openalex", sleep=slept.append) == "value"
    assert calls["n"] == 1
    assert slept == []


@pytest.mark.parametrize("fail_count", [0, 1, 2])
def test_with_retry_returns_first_success_default_source(fail_count):
    r = _retry_module()
    calls = {"n": 0}

    def _flaky():
        calls["n"] += 1
        if calls["n"] <= fail_count:
            raise RuntimeError(f"fail {calls['n']}")
        return f"ok-{calls['n']}"

    slept = []
    policy = r.policy_for("openalex")
    assert r.with_retry(_flaky, source="openalex", sleep=slept.append) == (
        f"ok-{fail_count + 1}"
    )
    assert calls["n"] == fail_count + 1
    assert slept == _expected_sleeps(policy, fail_count)


def test_with_retry_uses_websearch_backoff_sequence():
    r = _retry_module()
    calls = {"n": 0}

    def _flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient")
        return "ok"

    slept = []
    policy = r.policy_for("websearch")
    assert r.with_retry(_flaky, source="websearch", sleep=slept.append) == "ok"
    assert calls["n"] == 2
    assert slept == _expected_sleeps(policy, 1)
    assert slept and slept[0] == policy.backoff[0]


@pytest.mark.parametrize("source", ["openalex", "websearch"])
def test_with_retry_exhausts_policy_attempts_and_reraises_last(source):
    r = _retry_module()
    policy = r.policy_for(source)
    calls = {"n": 0}

    def always_fails():
        calls["n"] += 1
        raise RuntimeError(f"fail {calls['n']}")

    slept = []
    with pytest.raises(RuntimeError) as info:
        r.with_retry(always_fails, source=source, sleep=slept.append)
    assert calls["n"] == policy.attempts
    assert str(info.value) == f"fail {policy.attempts}"
    assert slept == _expected_sleeps(policy, policy.attempts - 1)


@pytest.mark.parametrize(
    "exc_cls", [ValueError, RuntimeError, httpx.ConnectError]
)
def test_with_retry_retries_any_exception_type(exc_cls):
    r = _retry_module()
    calls = {"n": 0}

    def _flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise exc_cls("transient")
        return "recovered"

    slept = []
    assert r.with_retry(_flaky, source="openalex", sleep=slept.append) == "recovered"
    assert calls["n"] == 2
    assert len(slept) == 1


def test_with_retry_unknown_source_uses_default_backoff():
    r = _retry_module()
    calls = {"n": 0}

    def _flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient")
        return "ok"

    slept = []
    assert r.with_retry(_flaky, source="unknown-source", sleep=slept.append) == "ok"
    assert slept and slept[0] == r.DEFAULT_RETRY.backoff[0]
    assert calls["n"] == 2


# --- base.request_with_retries ---------------------------------------------

@pytest.mark.parametrize("status", [200, 201, 202])
def test_success_on_first_attempt_returns_and_records_no_retry(status):
    client, slept, response, error = _call([status])
    assert error is None
    assert response is not None and response.status_code == status
    assert client.calls == 1
    assert slept == []
    assert _metrics().retry_counts() == {}


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retryable_status_then_success(status):
    r = _retry_module()
    policy = r.policy_for("openalex")
    client, slept, response, error = _call([status, 200])
    assert error is None
    assert response.status_code == 200
    assert client.calls == 2
    assert slept == _expected_sleeps(policy, 1)
    assert _metrics().retry_counts().get("openalex", 0) == 1


@pytest.mark.parametrize(
    "statuses",
    [(503, 429, 200), (502, 500, 200)],
)
def test_two_retryable_failures_then_success_sequence(statuses):
    r = _retry_module()
    policy = r.policy_for("openalex")
    client, slept, response, error = _call(list(statuses))
    assert error is None
    assert response.status_code == 200
    assert client.calls == 3
    assert slept == _expected_sleeps(policy, 2)
    assert _metrics().retry_counts().get("openalex", 0) == 2


def test_websearch_retryable_status_then_success():
    r = _retry_module()
    policy = r.policy_for("websearch")
    client, slept, response, error = _call([503, 200], source="websearch")
    assert error is None
    assert response.status_code == 200
    assert client.calls == 2
    assert slept == _expected_sleeps(policy, 1)
    assert slept[0] == policy.backoff[0]
    assert _metrics().retry_counts().get("websearch", 0) == 1


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_persistent_retryable_status_raises_source_error(status):
    r = _retry_module()
    policy = r.policy_for("openalex")
    client, slept, response, error = _call([status] * 10)
    assert response is None
    assert error is not None
    assert error.__class__.__name__ == "SourceError"
    assert error.source == "openalex"
    assert error.query == "q"
    assert error.status_code == status
    assert f"HTTP {status}" in str(error)
    assert client.calls == policy.attempts
    assert slept == _expected_sleeps(policy, policy.attempts - 1)
    assert _metrics().retry_counts().get("openalex", 0) == policy.attempts - 1


def test_persistent_5xx_default_sleep_sequence_exact():
    client, slept, response, error = _call([503] * 10, source="openalex")
    assert error is not None
    assert client.calls == 3
    assert slept == [1.0, 4.0]


def test_persistent_5xx_websearch_uses_override_policy():
    r = _retry_module()
    policy = r.policy_for("websearch")
    client, slept, response, error = _call([503] * 10, source="websearch")
    assert error is not None
    assert client.calls == policy.attempts
    assert slept == _expected_sleeps(policy, policy.attempts - 1)
    assert slept and slept[0] == policy.backoff[0]
    assert _metrics().retry_counts().get("websearch", 0) == policy.attempts - 1


@pytest.mark.parametrize(
    "status", [400, 401, 403, 404, 405, 418, 422, 451]
)
def test_4xx_returned_immediately_without_retry(status):
    client, slept, response, error = _call([status, 200])
    assert error is None
    assert response is not None and response.status_code == status
    assert client.calls == 1
    assert slept == []
    assert client.statuses == [200]
    assert _metrics().retry_counts() == {}


def test_4xx_websearch_returned_immediately_without_retry():
    client, slept, response, error = _call([404, 200], source="websearch")
    assert error is None
    assert response.status_code == 404
    assert client.calls == 1
    assert slept == []
    assert _metrics().retry_counts() == {}


@pytest.mark.parametrize(
    "exc_cls",
    [httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError,
     httpx.ConnectTimeout],
)
def test_transport_errors_retried_then_source_error(exc_cls):
    base = _base()
    client = ErrorClient(exc_cls)
    slept = []
    with pytest.raises(Exception) as info:
        base.request_with_retries(
            client,
            "https://example.test",
            source="openalex",
            query="my query",
            sleep=slept.append,
        )
    error = info.value
    assert error.__class__.__name__ == "SourceError"
    assert error.source == "openalex"
    assert error.query == "my query"
    assert error.status_code is None
    assert "transport down" in str(error)
    assert client.calls == 3
    assert slept == [1.0, 4.0]
    assert _metrics().retry_counts().get("openalex", 0) == 2


@pytest.mark.parametrize("failures", [1, 2])
def test_transport_error_then_success(failures):
    r = _retry_module()
    base = _base()
    policy = r.policy_for("openalex")
    client = FlakyErrorClient(failures)
    slept = []
    response = base.request_with_retries(
        client,
        "https://example.test",
        source="openalex",
        query="q",
        sleep=slept.append,
    )
    assert response.status_code == 200
    assert client.calls == failures + 1
    assert slept == _expected_sleeps(policy, failures)
    assert _metrics().retry_counts().get("openalex", 0) == failures


def test_transport_error_websearch_then_success():
    r = _retry_module()
    base = _base()
    policy = r.policy_for("websearch")
    client = FlakyErrorClient(1)
    slept = []
    response = base.request_with_retries(
        client,
        "https://example.test",
        source="websearch",
        query="q",
        sleep=slept.append,
    )
    assert response.status_code == 200
    assert client.calls == 2
    assert slept == _expected_sleeps(policy, 1)
    assert slept[0] == policy.backoff[0]
    assert _metrics().retry_counts().get("websearch", 0) == 1


def test_metrics_accumulate_across_calls_same_source():
    _call([503, 200])
    _call([503, 200])
    counts = _metrics().retry_counts()
    assert counts.get("openalex", 0) == 2


def test_metrics_track_sources_independently():
    _call([503, 200], source="openalex")
    _call([503, 200], source="websearch")
    _call([503, 200], source="websearch")
    counts = _metrics().retry_counts()
    assert counts.get("openalex", 0) == 1
    assert counts.get("websearch", 0) == 2


def test_params_and_headers_are_forwarded():
    client, slept, response, error = _call(
        [200], params={"q": "x"}, headers={"X-Test": "1"}
    )
    assert error is None
    assert response.status_code == 200
    assert client.seen == [
        ("https://example.test", {"q": "x"}, {"X-Test": "1"})
    ]


# --- metrics module ---------------------------------------------------------

def test_retry_counts_module_dict_exists():
    m = _metrics()
    assert isinstance(getattr(m, "RETRY_COUNTS", None), dict)


def test_record_retry_is_callable():
    m = _metrics()
    assert callable(getattr(m, "record_retry", None))


def test_retry_counts_is_callable():
    m = _metrics()
    assert callable(getattr(m, "retry_counts", None))


def test_record_retry_default_increments_by_one():
    m = _metrics()
    m.record_retry("openalex")
    assert m.RETRY_COUNTS.get("openalex") == 1
    assert m.retry_counts().get("openalex") == 1


@pytest.mark.parametrize("n", [2, 3, 5, 10])
def test_record_retry_increments_by_n(n):
    m = _metrics()
    m.record_retry("source-a", n=n)
    assert m.RETRY_COUNTS.get("source-a") == n
    assert m.retry_counts().get("source-a") == n


def test_record_retry_repeated_calls_accumulate():
    m = _metrics()
    m.record_retry("arxiv")
    m.record_retry("arxiv")
    m.record_retry("arxiv")
    assert m.retry_counts().get("arxiv") == 3


def test_record_retry_multiple_sources_independent():
    m = _metrics()
    m.record_retry("openalex", 2)
    m.record_retry("websearch")
    counts = m.retry_counts()
    assert counts.get("openalex") == 2
    assert counts.get("websearch") == 1


@pytest.mark.parametrize(
    "source", ["openalex", "arxiv", "huggingface", "wikipedia"]
)
def test_record_retry_single_source_only(source):
    m = _metrics()
    m.record_retry(source)
    assert m.retry_counts() == {source: 1}


def test_retry_counts_returns_copy_on_mutation():
    m = _metrics()
    m.record_retry("openalex", 2)
    snapshot = m.retry_counts()
    snapshot["openalex"] = 999
    snapshot["extra"] = 5
    assert m.retry_counts() == {"openalex": 2}


def test_retry_counts_survives_copied_dict_clear():
    m = _metrics()
    m.record_retry("arxiv")
    snapshot = m.retry_counts()
    snapshot.clear()
    assert m.retry_counts() == {"arxiv": 1}
    assert m.RETRY_COUNTS == {"arxiv": 1}


def test_retry_counts_matches_module_dict():
    m = _metrics()
    m.record_retry("openalex", 3)
    m.record_retry("websearch", 2)
    assert m.retry_counts() == dict(m.RETRY_COUNTS)


def test_retry_counts_empty_after_clear():
    m = _metrics()
    m.RETRY_COUNTS.clear()
    assert m.retry_counts() == {}


@pytest.mark.parametrize(
    "name", ["metrics_metadata", "merge_document_metrics", "enrich_records"]
)
def test_existing_metrics_helpers_intact(name):
    m = _metrics()
    assert callable(getattr(m, name, None))
