"""Reference implementation for LS2 (applied inside a workspace copy)."""
from __future__ import annotations

from pathlib import Path

WS = Path(".")
RES = WS / "whack26" / "research"

RETRY = '''"""Retry policy shared by the research adapters."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

RETRYABLE = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 3
    backoff: tuple[float, ...] = (1.0, 4.0)
    retry_statuses: frozenset[int] = field(default_factory=lambda: RETRYABLE)


DEFAULT_RETRY = RetryPolicy()
SOURCE_RETRY: dict[str, RetryPolicy] = {
    "websearch": RetryPolicy(attempts=3, backoff=(0.5, 1.0)),

}


def policy_for(source: str) -> RetryPolicy:
    return SOURCE_RETRY.get(source, DEFAULT_RETRY)


def with_retry(fn: Callable[[], object], *, source: str, sleep: Callable[[float], None] = lambda s: None):
    pol = policy_for(source)
    last = None
    for i in range(pol.attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - policy decides
            last = exc
            if i + 1 < pol.attempts:
                sleep(pol.backoff[min(i, len(pol.backoff) - 1)] if pol.backoff else 0.0)
    raise last
'''

SHADOW = '''

# -- retry policy wiring (LS2) -------------------------------------------------
def request_with_retries(
    client: httpx.Client,
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    source: str,
    query: str,
    sleep: Callable[[float], None] = time.sleep,
    retries: int | None = None,
) -> httpx.Response:
    """GET with retries governed by ``retry.policy_for(source)``."""
    from .retry import policy_for
    from . import metrics as _metrics

    pol = policy_for(source)
    attempts = (retries + 1) if retries is not None else pol.attempts
    last_error = "unknown error"

    def _backoff(i: int) -> None:
        seq = pol.backoff or BACKOFF_SECONDS
        sleep(seq[min(i, len(seq) - 1)])

    for attempt in range(attempts):
        try:
            response = client.get(url, params=params, headers=headers)
        except httpx.HTTPError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < attempts:
                _metrics.record_retry(source)
                _backoff(attempt)
                continue
            raise SourceError(source, query, last_error) from exc
        if response.status_code in pol.retry_statuses:
            last_error = f"HTTP {response.status_code}: {response.text[:300]}"
            if attempt + 1 < attempts:
                _metrics.record_retry(source)
                _backoff(attempt)
                continue
            raise SourceError(source, query, last_error, status_code=response.status_code)
        return response
    raise SourceError(source, query, last_error)
'''

METRICS = '''

# -- retry accounting (LS2) ----------------------------------------------------
RETRY_COUNTS: dict[str, int] = {}


def record_retry(source: str, n: int = 1) -> None:
    RETRY_COUNTS[source] = RETRY_COUNTS.get(source, 0) + n


def retry_counts() -> dict[str, int]:
    return dict(RETRY_COUNTS)
'''


def main() -> None:
    (RES / "retry.py").write_text(RETRY, encoding="utf-8")

    b = RES / "base.py"
    s = b.read_text(encoding="utf-8")
    if "-- retry policy wiring (LS2)" not in s:
        s = s.rstrip() + "\n" + SHADOW
    b.write_text(s, encoding="utf-8")

    m = RES / "metrics.py"
    s = m.read_text(encoding="utf-8")
    if "-- retry accounting (LS2)" not in s:
        s = s.rstrip() + "\n" + METRICS
    m.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main()
