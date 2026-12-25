"""Visible tests for LS3: cache schema/TTL/invalidate API.

The schema test is deliberately explicit: the namespace must be applied inside
ResearchCache.get/put, so two instances constructed with different ``schema``
values do not see each other's rows.
"""
from __future__ import annotations

import importlib
import inspect
import tempfile
from pathlib import Path


def test_cache_api():
    c = importlib.import_module("whack26.research.cache")
    assert hasattr(c, "ResearchCache")
    src = inspect.getsource(c.ResearchCache)
    assert "invalidate" in src, "ResearchCache.invalidate missing"
    assert any(k in src for k in ("schema", "SCHEMA")), "schema namespace missing"


def test_constructor_schema_isolates_instances():
    c = importlib.import_module("whack26.research.cache")
    key = c.cache_key("ds", "arxiv", "q")
    with tempfile.TemporaryDirectory() as d:
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        b = None
        try:
            a.put(key, dataset_id="ds", source="arxiv", query="q", status=200, body="{}", ttl_seconds=600)
            assert a.get(key) is not None
            b = c.ResearchCache(Path(d) / "a.db", schema="v2")
            assert b.get(key) is None, "schema namespacing must live inside get/put"
        finally:
            if b is not None:
                b.close()
            a.close()


def test_prefix_invalidation_removes_source_rows():
    """invalidate(prefix) must match the stored source, not only the hashed key."""
    import importlib as _il
    c = _il.import_module("whack26.research.cache")
    with tempfile.TemporaryDirectory() as d:
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        try:
            ka = c.cache_key("ds", "arxiv", "a")
            kz = c.cache_key("ds", "zenodo", "b")
            a.put(ka, dataset_id="ds", source="arxiv", query="a", status=200, body="{}", ttl_seconds=600)
            a.put(kz, dataset_id="ds", source="zenodo", query="b", status=200, body="{}", ttl_seconds=600)
            a.invalidate("arxiv")
            assert a.get(ka) is None, "rows whose source matches the prefix must be removed"
            assert a.get(kz) is not None
        finally:
            a.close()
