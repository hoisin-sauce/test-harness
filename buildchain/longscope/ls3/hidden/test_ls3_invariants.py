"""Hidden tests for LS3: schema bump, TTL and prefix invalidation."""
from __future__ import annotations

import importlib
import tempfile
from pathlib import Path


def _mod():
    return importlib.import_module("whack26.research.cache")


def test_schema_bump_misses_old_entries():
    c = _mod()
    with tempfile.TemporaryDirectory() as d:
        key = c.cache_key("ds", "arxiv", "q")
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        b = None
        try:
            a.put(key, dataset_id="ds", source="arxiv", query="q", status=200, body="{}", ttl_seconds=600)
            assert a.get(key) is not None
            a.close()
            b = c.ResearchCache(Path(d) / "a.db", schema="v2")
            assert b.get(key) is None
        finally:
            if b is not None:
                b.close()
            else:
                a.close()


def test_ttl_expiry():
    c = _mod()
    with tempfile.TemporaryDirectory() as d:
        key = c.cache_key("ds", "arxiv", "q")
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        try:
            a.put(key, dataset_id="ds", source="arxiv", query="q", status=200, body="{}", ttl_seconds=0)
            assert a.get(key) is None
        finally:
            a.close()


def test_prefix_invalidation_scope():
    c = _mod()
    with tempfile.TemporaryDirectory() as d:
        a = c.ResearchCache(Path(d) / "a.db", schema="v1")
        try:
            ka = c.cache_key("ds", "arxiv", "a")
            kz = c.cache_key("ds", "zenodo", "b")
            a.put(ka, dataset_id="ds", source="arxiv", query="a", status=200, body="{}", ttl_seconds=600)
            a.put(kz, dataset_id="ds", source="zenodo", query="b", status=200, body="{}", ttl_seconds=600)
            a.invalidate("arxiv")
            assert a.get(ka) is None
            assert a.get(kz) is not None
        finally:
            a.close()
