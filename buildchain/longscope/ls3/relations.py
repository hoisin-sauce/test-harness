"""Metamorphic relations for LS3: cache schema, TTL and prefix invalidation.

Each function is self-contained: it imports the module it needs, uses a fresh
temporary database and closes it.  Run this file against the untouched tree to
classify each relation (pass = invariant, fail = the requested delta).
"""
from __future__ import annotations

import importlib
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

T0 = datetime(2020, 1, 1, tzinfo=timezone.utc)

EXPECTED_KIND = {
    "relation_put_get_roundtrip": "invariant",
    "relation_cache_key_is_stable_and_normalised": "invariant",
    "relation_ttl_expiry_is_a_miss": "invariant",
    "relation_offline_returns_stale_row": "invariant",
    "relation_refresh_forces_a_miss": "invariant",
    "relation_schema_namespace_isolates_get": "delta",
    "relation_invalidate_matches_stored_source_only": "delta",
    "relation_invalidate_is_idempotent_and_scoped": "delta",
    "relation_invalidate_all_clears_every_row": "delta",
}


class _Clock:
    """A fixed, monotonic clock so TTL relations never depend on wall time."""

    def __init__(self, start: datetime = T0) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now += timedelta(seconds=seconds)


def _mod():
    return importlib.import_module("whack26.research.cache")


def _open(directory: str, clock: _Clock | None = None, **kwargs):
    cache = _mod()
    return cache.ResearchCache(Path(directory) / "cache.db", now=clock or _Clock(), **kwargs)


def _put(cache, key: str, *, source: str = "arxiv", query: str = "q",
         ttl: int = 600, body: str = '{"ok":true}') -> None:
    cache.put(key, dataset_id="ds", source=source, query=query, status=200,
              body=body, ttl_seconds=ttl)


def relation_put_get_roundtrip():
    """A stored response comes back with the same stable fields."""
    with tempfile.TemporaryDirectory() as d:
        c = _mod()
        cache = _open(d)
        try:
            key = c.cache_key("ds", "arxiv", "q")
            _put(cache, key, query="  Q  ", body='{"value": 1}')
            row = cache.get(key)
            assert row is not None, "put then get returned no row"
            assert row.dataset_id == "ds"
            assert row.source == "arxiv"
            assert row.query == "q", "the query must be stored normalised"
            assert row.body == '{"value": 1}', "the whole body must survive"
            assert row.status == 200
        finally:
            cache.close()


def relation_cache_key_is_stable_and_normalised():
    """Whitespace/case normalisation is part of the key contract."""
    c = _mod()
    assert c.cache_key("ds", "arxiv", "A  B") == c.cache_key("ds", "arxiv", "a b")
    assert c.cache_key("ds", "arxiv", "q") != c.cache_key("ds", "zenodo", "q")
    assert c.cache_key("ds", "arxiv", "q", {"k": "v"}) != c.cache_key("ds", "arxiv", "q")


def relation_ttl_expiry_is_a_miss():
    """An entry older than its ttl is not returned online."""
    with tempfile.TemporaryDirectory() as d:
        c = _mod()
        clock = _Clock()
        cache = _open(d, clock)
        try:
            key = c.cache_key("ds", "arxiv", "q")
            _put(cache, key, ttl=10)
            clock.advance(5)
            assert cache.get(key) is not None, "a fresh entry must hit"
            clock.advance(10)
            assert cache.get(key) is None, "an expired entry must miss"
        finally:
            cache.close()


def relation_offline_returns_stale_row():
    """Offline mode is allowed to return an expired row, marked stale."""
    with tempfile.TemporaryDirectory() as d:
        c = _mod()
        clock = _Clock()
        online = _open(d, clock)
        try:
            key = c.cache_key("ds", "arxiv", "q")
            _put(online, key, ttl=1)
        finally:
            online.close()
        clock.advance(60)
        offline = _open(d, clock, offline=True)
        try:
            row = offline.get(key)
            assert row is not None, "offline must return the stale row"
            assert row.stale is True, "an expired offline hit must be marked stale"
        finally:
            offline.close()


def relation_refresh_forces_a_miss():
    """refresh=True never serves an existing row."""
    with tempfile.TemporaryDirectory() as d:
        c = _mod()
        cache = _open(d, refresh=True)
        try:
            key = c.cache_key("ds", "arxiv", "q")
            _put(cache, key, ttl=600)
            assert cache.get(key) is None, "refresh must force a miss"
        finally:
            cache.close()


def relation_schema_namespace_isolates_get():
    """Two schemas on one database never see each other's rows."""
    with tempfile.TemporaryDirectory() as d:
        c = _mod()
        key = c.cache_key("ds", "arxiv", "q")
        a = _open(d, schema="v1")
        b = None
        try:
            _put(a, key)
            assert a.get(key) is not None, "the writer must see its own row"
            b = _open(d, schema="v2")
            assert b.get(key) is None, "a different schema must miss at the get level"
        finally:
            if b is not None:
                b.close()
            a.close()


def relation_invalidate_matches_stored_source_only():
    """invalidate(prefix) removes rows whose source matches and nothing else."""
    with tempfile.TemporaryDirectory() as d:
        c = _mod()
        cache = _open(d)
        try:
            ka = c.cache_key("ds", "arxiv", "a")
            kz = c.cache_key("ds", "zenodo", "b")
            _put(cache, ka, source="arxiv", query="a")
            _put(cache, kz, source="zenodo", query="b")
            cache.invalidate("arxiv")
            assert cache.get(ka) is None, "rows whose source matches the prefix must be removed"
            assert cache.get(kz) is not None, "rows from another source must survive"
        finally:
            cache.close()


def relation_invalidate_is_idempotent_and_scoped():
    """A second invalidation removes nothing that the first one kept."""
    with tempfile.TemporaryDirectory() as d:
        c = _mod()
        cache = _open(d)
        try:
            ka = c.cache_key("ds", "arxiv", "a")
            kz = c.cache_key("ds", "zenodo", "b")
            _put(cache, ka, source="arxiv", query="a")
            _put(cache, kz, source="zenodo", query="b")
            cache.invalidate("arxiv")
            cache.invalidate("arxiv")
            assert cache.get(ka) is None
            assert cache.get(kz) is not None, "a repeated invalidation must not widen its scope"
        finally:
            cache.close()


def relation_invalidate_all_clears_every_row():
    """invalidate(None) is the only call that removes everything."""
    with tempfile.TemporaryDirectory() as d:
        c = _mod()
        cache = _open(d)
        try:
            for source in ("arxiv", "zenodo"):
                _put(cache, c.cache_key("ds", source, "q"), source=source)
            cache.invalidate(None)
            assert cache.get(c.cache_key("ds", "arxiv", "q")) is None
            assert cache.get(c.cache_key("ds", "zenodo", "q")) is None
        finally:
            cache.close()
