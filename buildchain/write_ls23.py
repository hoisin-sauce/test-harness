from pathlib import Path

base = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\longscope")
base.mkdir(parents=True, exist_ok=True)

# ---------------- LS2 ----------------
ls2 = base / "ls2"
(ls2 / "visible").mkdir(parents=True, exist_ok=True)
(ls2 / "hidden").mkdir(parents=True, exist_ok=True)

(ls2 / "task.json").write_text('''{
  "id": "ls2",
  "title": "Retry policy with per-source overrides (cross-cutting behaviour)",
  "difficulty": "hard",
  "why_long_scope": "A new policy module, an override table, the shared HTTP helper and the metrics surface must all agree; the per-source override only shows up when a source is exercised through the shared helper, so a per-file edit that looks right still fails the invariant tests.",
  "required_files": [
    "whack26/research/retry.py",
    "whack26/research/base.py",
    "whack26/research/metrics.py"
  ],
  "spec": [
    "Create whack26/research/retry.py with RetryPolicy(attempts, backoff, retry_statuses), DEFAULT_RETRY, SOURCE_RETRY overrides, policy_for(source) and with_retry(fn, *, source, sleep).",
    "Route base.request_with_retries through the policy so the retry count and backoff come from retry.policy_for(source).",
    "Record attempts per source in metrics (e.g. retry_counts) and expose it from the pipeline result.",
    "429 and 5xx retried, 4xx not retried, success records zero retries."
  ],
  "phases": [
    {"id": 1, "goal": "policy module", "files": ["whack26/research/retry.py"]},
    {"id": 2, "goal": "route the HTTP helper", "files": ["whack26/research/base.py"], "depends_on": [1]},
    {"id": 3, "goal": "metrics surface", "files": ["whack26/research/metrics.py"], "depends_on": [2]}
  ],
  "visible": true,
  "hidden": true
}
''', encoding="utf-8")

(ls2 / "visible" / "test_ls2_api.py").write_text('''"""Visible tests for LS2: the retry policy API."""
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
''', encoding="utf-8")

(ls2 / "hidden" / "test_ls2_invariants.py").write_text('''"""Hidden tests for LS2: retry semantics through the shared helper."""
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


def test_per_source_override_changes_count():
    r = importlib.import_module("whack26.research.retry")
    b = _base()
    c = FakeClient([503] * 10)
    try:
        b.request_with_retries(c, "https://x", source="websearch", query="q", sleep=lambda s: None)
    except Exception:
        pass
    assert c.calls == r.policy_for("websearch").attempts


def test_metrics_exposes_retry_counts():
    m = importlib.import_module("whack26.research.metrics")
    assert hasattr(m, "retry_counts") or hasattr(m, "record_retry") or hasattr(m, "RETRY_COUNTS")
''', encoding="utf-8")

# ---------------- LS3 ----------------
ls3 = base / "ls3"
(ls3 / "visible").mkdir(parents=True, exist_ok=True)
(ls3 / "hidden").mkdir(parents=True, exist_ok=True)

(ls3 / "task.json").write_text('''{
  "id": "ls3",
  "title": "Cache schema versioning, TTL and prefix invalidation (stateful)",
  "difficulty": "hard",
  "why_long_scope": "Cache keys, the persisted rows, the pipeline write path and the schema version must move together; a schema bump that is not applied to keys leaves stale hits, which only a later run can detect.",
  "required_files": [
    "whack26/research/cache.py",
    "whack26/research/pipeline.py"
  ],
  "spec": [
    "Add a schema namespace to cache keys (ResearchCache(schema=...) or a module-level SCHEMA_VERSION) so entries written under one schema are not returned under another.",
    "Honour TTL on read (entries older than ttl_seconds are misses and are removed or ignored).",
    "Add ResearchCache.invalidate(prefix=None) that deletes matching keys only.",
    "Wire the pipeline to pass the schema version so a bump misses old entries."
  ],
  "phases": [
    {"id": 1, "goal": "schema + TTL in the cache", "files": ["whack26/research/cache.py"]},
    {"id": 2, "goal": "prefix invalidation", "files": ["whack26/research/cache.py"], "depends_on": [1]},
    {"id": 3, "goal": "pipeline wiring", "files": ["whack26/research/pipeline.py"], "depends_on": [1]}
  ],
  "visible": true,
  "hidden": true
}
''', encoding="utf-8")

(ls3 / "visible" / "test_ls3_api.py").write_text('''"""Visible tests for LS3: cache schema/TTL/invalidate API."""
from __future__ import annotations

import importlib
import inspect


def test_cache_api():
    c = importlib.import_module("whack26.research.cache")
    assert hasattr(c, "ResearchCache")
    rc = c.ResearchCache
    src = inspect.getsource(rc)
    assert "invalidate" in src, "ResearchCache.invalidate missing"
    assert any(k in src for k in ("schema", "SCHEMA")), "schema namespace missing"
''', encoding="utf-8")

(ls3 / "hidden" / "test_ls3_invariants.py").write_text('''"""Hidden tests for LS3: schema bump, TTL and prefix invalidation."""
from __future__ import annotations

import importlib
import tempfile
from pathlib import Path


def _cache(tmp, **kw):
    c = importlib.import_module("whack26.research.cache")
    return c, c.ResearchCache(Path(tmp), **kw)


def test_schema_bump_misses_old_entries():
    with tempfile.TemporaryDirectory() as d:
        c, a = _cache(d, schema="v1")
        a.put(dataset_id="ds", source="arxiv", query="q", status=200, body={"x": 1}, headers={}, ttl_seconds=600)
        assert a.get(dataset_id="ds", source="arxiv", query="q") is not None
        c2, b = _cache(d, schema="v2")
        assert b.get(dataset_id="ds", source="arxiv", query="q") is None


def test_ttl_expiry():
    with tempfile.TemporaryDirectory() as d:
        c, a = _cache(d, schema="v1")
        a.put(dataset_id="ds", source="arxiv", query="q", status=200, body={"x": 1}, headers={}, ttl_seconds=0)
        assert a.get(dataset_id="ds", source="arxiv", query="q") is None


def test_prefix_invalidation_scope():
    with tempfile.TemporaryDirectory() as d:
        c, a = _cache(d, schema="v1")
        a.put(dataset_id="ds", source="arxiv", query="a", status=200, body={}, headers={}, ttl_seconds=600)
        a.put(dataset_id="ds", source="zenodo", query="b", status=200, body={}, headers={}, ttl_seconds=600)
        a.invalidate("arxiv")
        assert a.get(dataset_id="ds", source="arxiv", query="a") is None
        assert a.get(dataset_id="ds", source="zenodo", query="b") is not None
''', encoding="utf-8")

print("LS2/LS3 specs and fixtures written")
