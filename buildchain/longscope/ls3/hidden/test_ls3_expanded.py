"""Expanded hidden tests for LS3: cache schema namespace, TTL and invalidation.

All TTL tests use a fake clock so they are fast and deterministic.  Every test
uses its own temporary database via pytest's ``tmp_path`` fixture.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _c():
    import importlib

    return importlib.import_module("whack26.research.cache")


class _Clock:
    def __init__(self, start: datetime = T0) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int | float) -> None:
        self.now += timedelta(seconds=seconds)


def _open(tmp_path, clock=None, **kwargs):
    c = _c()
    return c.ResearchCache(tmp_path / "cache.db", now=clock or _Clock(), **kwargs)


def _put(
    cache,
    key: str,
    *,
    source: str = "arxiv",
    query: str = "q",
    ttl: int = 600,
    body: str = '{"ok": true}',
    status: int = 200,
    headers=None,
    fetched_at: str | None = None,
) -> None:
    cache.put(
        key,
        dataset_id="ds",
        source=source,
        query=query,
        status=status,
        body=body,
        ttl_seconds=ttl,
        headers=headers,
        fetched_at=fetched_at,
    )


# ---------------------------------------------------------------------------
# Schema namespace isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "first,second",
    [("v1", "v2"), ("v1", "v10"), ("alpha", "beta")],
)
def test_schema_instances_isolated_get(tmp_path, first, second):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path, schema=first)
    b = None
    try:
        _put(a, key, body="first")
        assert a.get(key) is not None
        b = _open(tmp_path, schema=second)
        assert b.get(key) is None
        assert b.stats()["misses"] == 1
    finally:
        if b is not None:
            b.close()
        a.close()


@pytest.mark.parametrize("schema", ["v1", "v2"])
def test_schema_reopen_same_schema_sees_row(tmp_path, schema):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path, schema=schema)
    try:
        _put(a, key, body="persisted")
    finally:
        a.close()
    b = _open(tmp_path, schema=schema)
    try:
        row = b.get(key)
        assert row is not None
        assert row.body == "persisted"
    finally:
        b.close()


def test_default_schema_does_not_see_namespaced_row(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path, schema="v1")
    b = None
    try:
        _put(a, key)
        b = _open(tmp_path)
        assert b.get(key) is None
    finally:
        if b is not None:
            b.close()
        a.close()


def test_namespaced_schema_does_not_see_default_row(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path)
    b = None
    try:
        _put(a, key)
        b = _open(tmp_path, schema="v1")
        assert b.get(key) is None
    finally:
        if b is not None:
            b.close()
        a.close()


@pytest.mark.parametrize("first,second", [("v1", "v2"), ("a", "b")])
def test_two_schemas_coexist_same_key(tmp_path, first, second):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path, schema=first)
    b = _open(tmp_path, schema=second)
    try:
        _put(a, key, body="body-a")
        _put(b, key, body="body-b")
        assert a.get(key).body == "body-a"
        assert b.get(key).body == "body-b"
    finally:
        b.close()
        a.close()


def test_explicit_empty_schema_matches_default(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path)
    b = None
    try:
        _put(a, key, body="shared")
        b = _open(tmp_path, schema="")
        assert b.get(key) is not None
        assert b.get(key).body == "shared"
    finally:
        if b is not None:
            b.close()
        a.close()


@pytest.mark.parametrize("schema", ["schema-1", "ns:sub"])
def test_namespace_unusual_schema_values(tmp_path, schema):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path, schema=schema)
    b = None
    try:
        _put(a, key, body="mine")
        assert a.get(key).body == "mine"
        b = _open(tmp_path, schema="other")
        assert b.get(key) is None
    finally:
        if b is not None:
            b.close()
        a.close()


# ---------------------------------------------------------------------------
# cache_key behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query_a,query_b",
    [
        ("A  B", "a b"),
        ("  housing   prices ", "housing prices"),
        ("Tab\tSeparated", "tab separated"),
        ("Many\nWhitespace  Here", "many whitespace here"),
    ],
)
def test_cache_key_normalization_equivalence(query_a, query_b):
    c = _c()
    assert c.cache_key("ds", "arxiv", query_a) == c.cache_key("ds", "arxiv", query_b)


@pytest.mark.parametrize(
    "left,right",
    [
        (("ds1", "arxiv", "q", None), ("ds2", "arxiv", "q", None)),
        (("ds", "arxiv", "q", None), ("ds", "zenodo", "q", None)),
        (("ds", "arxiv", "q", {"limit": 5}), ("ds", "arxiv", "q", {"limit": 6})),
    ],
)
def test_cache_key_distinguishes_fields(left, right):
    c = _c()
    assert c.cache_key(*left) != c.cache_key(*right)


def test_cache_key_none_and_empty_params_equal():
    c = _c()
    assert c.cache_key("ds", "arxiv", "q") == c.cache_key("ds", "arxiv", "q", {})
    assert c.cache_key("ds", "arxiv", "q", None) == c.cache_key(
        "ds", "arxiv", "q", {}
    )


def test_cache_key_param_dict_order_insensitive():
    c = _c()
    assert c.cache_key(
        "ds", "arxiv", "q", {"a": 1, "b": 2, "c": 3}
    ) == c.cache_key("ds", "arxiv", "q", {"c": 3, "a": 1, "b": 2})


def test_cache_key_nested_param_order_insensitive():
    c = _c()
    assert c.cache_key(
        "ds", "arxiv", "q", {"nested": {"x": 1, "y": 2}}
    ) == c.cache_key("ds", "arxiv", "q", {"nested": {"y": 2, "x": 1}})


def test_cache_key_nested_value_change_differs():
    c = _c()
    assert c.cache_key(
        "ds", "arxiv", "q", {"nested": {"x": 1}}
    ) != c.cache_key("ds", "arxiv", "q", {"nested": {"x": 2}})


def test_cache_key_list_order_changes_key():
    c = _c()
    assert c.cache_key(
        "ds", "arxiv", "q", {"items": [1, 2]}
    ) != c.cache_key("ds", "arxiv", "q", {"items": [2, 1]})


def test_cache_key_deterministic_and_hex():
    c = _c()
    key = c.cache_key("ds", "arxiv", "A  Q", {"k": "v"})
    assert key == c.cache_key("ds", "arxiv", "a q", {"k": "v"})
    assert len(key) == 64
    int(key, 16)


def test_cache_key_unicode_query_normalized():
    c = _c()
    assert c.cache_key("ds", "arxiv", "Über  Daten") == c.cache_key(
        "ds", "arxiv", "über daten"
    )


def test_cache_key_empty_query_and_nested_params():
    c = _c()
    key = c.cache_key("ds", "queries", "", {"nested": {"empty": "", "n": None}})
    assert key == c.cache_key(
        "ds", "queries", "", {"nested": {"n": None, "empty": ""}}
    )
    assert key != c.cache_key("ds", "queries", "", {"nested": {"n": "set"}})


# ---------------------------------------------------------------------------
# get/put behavior across schemas and values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("schema", ["", "v1", "ns:sub"])
def test_roundtrip_fields_across_schemas(tmp_path, schema):
    c = _c()
    key = c.cache_key("ds", "arxiv", "  Q  ", {"limit": 5})
    cache = _open(tmp_path, schema=schema)
    try:
        _put(
            cache,
            key,
            query="  Q  ",
            status=201,
            body='{"unicode": "héllo"}',
            ttl=120,
            headers={"X-One": "1", "X-Two": "2"},
        )
        row = cache.get(key)
        assert row is not None
        assert row.dataset_id == "ds"
        assert row.source == "arxiv"
        assert row.query == "q"
        assert row.status == 201
        assert row.body == '{"unicode": "héllo"}'
        assert row.ttl_seconds == 120
        assert row.headers == {"X-One": "1", "X-Two": "2"}
        assert row.stale is False
    finally:
        cache.close()


def test_put_overwrites_same_key(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path)
    try:
        _put(cache, key, body="old", status=200, ttl=10)
        _put(cache, key, body="new", status=500, ttl=99)
        row = cache.get(key)
        assert row.body == "new"
        assert row.status == 500
        assert row.ttl_seconds == 99
        assert cache.stats()["writes"] == 2
    finally:
        cache.close()


def test_put_headers_snapshot_isolated(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path)
    headers = {"X-Test": "before"}
    try:
        _put(cache, key, headers=headers)
        headers["X-Test"] = "after"
        headers["X-New"] = "nope"
        row = cache.get(key)
        assert row.headers == {"X-Test": "before"}
    finally:
        cache.close()


def test_get_headers_mutation_isolated(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path)
    try:
        _put(cache, key, headers={"X-Test": "v"})
        first = cache.get(key)
        first.headers["X-Test"] = "mutated"
        first.headers["X-Extra"] = "1"
        second = cache.get(key)
        assert second.headers == {"X-Test": "v"}
    finally:
        cache.close()


def test_body_unicode_and_large_preserved(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    body = "{\"text\": \"" + ("héllo-世界-" * 4000) + "\"}"
    cache = _open(tmp_path, schema="v2")
    try:
        _put(cache, key, body=body)
        row = cache.get(key)
        assert row is not None
        assert row.body == body
    finally:
        cache.close()


def test_put_normalizes_query_with_unicode_whitespace(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path)
    try:
        _put(cache, key, query="  ÜBER\tDaten \n here ")
        row = cache.get(key)
        assert row.query == "über daten here"
    finally:
        cache.close()


def test_get_missing_key_miss(tmp_path):
    cache = _open(tmp_path)
    try:
        assert cache.get("no-such-key") is None
        assert cache.stats()["misses"] == 1
        assert cache.stats()["hits"] == 0
    finally:
        cache.close()


@pytest.mark.parametrize("schema", ["", "v1"])
def test_empty_string_key_roundtrip(tmp_path, schema):
    cache = _open(tmp_path, schema=schema)
    try:
        _put(cache, "", body="empty-key")
        assert cache.get("").body == "empty-key"
    finally:
        cache.close()


@pytest.mark.parametrize("schema", ["", "v1"])
def test_unicode_key_roundtrip(tmp_path, schema):
    cache = _open(tmp_path, schema=schema)
    try:
        key = "键-😀-ключ"
        _put(cache, key, body="unicode-key")
        assert cache.get(key).body == "unicode-key"
    finally:
        cache.close()


@pytest.mark.parametrize("schema", ["", "v1"])
def test_colon_nested_looking_key(tmp_path, schema):
    cache = _open(tmp_path, schema=schema)
    try:
        key = "a:b:c"
        _put(cache, key, body="nested-looking")
        assert cache.get(key).body == "nested-looking"
    finally:
        cache.close()


def test_special_char_key_roundtrip(tmp_path):
    cache = _open(tmp_path)
    try:
        key = "quote'\"percent%_slash\\newline\n"
        _put(cache, key, body="special")
        assert cache.get(key).body == "special"
    finally:
        cache.close()


@pytest.mark.parametrize("schema", ["", "v1"])
def test_refresh_forces_miss_online(tmp_path, schema):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, schema=schema, refresh=True)
    try:
        _put(cache, key)
        assert cache.get(key) is None
        assert cache.stats()["misses"] == 1
    finally:
        cache.close()


def test_refresh_does_not_affect_offline(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, refresh=True, offline=True)
    try:
        _put(cache, key, body="offline-row")
        row = cache.get(key)
        assert row is not None
        assert row.body == "offline-row"
    finally:
        cache.close()


def test_offline_fresh_row_not_stale(tmp_path):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock, offline=True)
    try:
        _put(cache, key, ttl=600)
        row = cache.get(key)
        assert row is not None
        assert row.stale is False
        assert cache.stats()["stale_hits"] == 0
    finally:
        cache.close()


def test_offline_expired_row_stale_and_counter(tmp_path):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock, offline=True)
    try:
        _put(cache, key, ttl=10)
        clock.advance(3600)
        row = cache.get(key)
        assert row is not None
        assert row.stale is True
        stats = cache.stats()
        assert stats["hits"] == 1
        assert stats["stale_hits"] == 1
        assert stats["misses"] == 0
    finally:
        cache.close()


def test_offline_missing_key_miss(tmp_path):
    cache = _open(tmp_path, offline=True)
    try:
        assert cache.get("absent") is None
        assert cache.stats()["misses"] == 1
    finally:
        cache.close()


def test_default_headers_empty_dict(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path)
    try:
        _put(cache, key)
        assert cache.get(key).headers == {}
    finally:
        cache.close()


def test_context_manager_roundtrip(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    with _open(tmp_path, schema="v1") as cache:
        _put(cache, key, body="ctx")
        assert cache.get(key).body == "ctx"


def test_initial_stats_zero(tmp_path):
    cache = _open(tmp_path)
    try:
        stats = cache.stats()
        assert stats == {
            "hits": 0,
            "misses": 0,
            "writes": 0,
            "stale_hits": 0,
            "hit_rate": 0.0,
        }
        assert cache.hit_rate == 0.0
    finally:
        cache.close()


def test_stats_after_hits_and_misses(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path)
    try:
        _put(cache, key)
        _put(cache, key, body="again")
        assert cache.get(key) is not None
        assert cache.get("missing") is None
        stats = cache.stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["writes"] == 2
        assert stats["hit_rate"] == 0.5
    finally:
        cache.close()


# ---------------------------------------------------------------------------
# TTL expiry on read
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ttl,age",
    [(10, 0), (10, 5), (600, 599)],
)
def test_ttl_fresh_hit_within_window(tmp_path, ttl, age):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock)
    try:
        _put(cache, key, ttl=ttl)
        clock.advance(age)
        row = cache.get(key)
        assert row is not None
        assert row.stale is False
    finally:
        cache.close()


@pytest.mark.parametrize("ttl", [0, 1, 10, 600])
def test_ttl_boundary_equal_is_hit(tmp_path, ttl):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock)
    try:
        _put(cache, key, ttl=ttl)
        clock.advance(ttl)
        assert cache.get(key) is not None
    finally:
        cache.close()


@pytest.mark.parametrize("ttl", [0, 1, 10, 600])
def test_ttl_expired_one_second_past_boundary(tmp_path, ttl):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock)
    try:
        _put(cache, key, ttl=ttl)
        clock.advance(ttl + 1)
        assert cache.get(key) is None
    finally:
        cache.close()


def test_ttl_zero_immediate_hit_then_miss(tmp_path):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock)
    try:
        _put(cache, key, ttl=0)
        assert cache.get(key) is not None
        clock.advance(1)
        assert cache.get(key) is None
    finally:
        cache.close()


def test_expired_get_miss_increments_and_repeat(tmp_path):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock)
    try:
        _put(cache, key, ttl=5)
        clock.advance(10)
        assert cache.get(key) is None
        assert cache.get(key) is None
        stats = cache.stats()
        assert stats["misses"] == 2
        assert stats["hits"] == 0
    finally:
        cache.close()


def test_expired_online_then_offline_stale(tmp_path):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    online = _open(tmp_path, clock)
    offline = None
    try:
        _put(online, key, ttl=5, body="stale-body")
        clock.advance(10)
        assert online.get(key) is None
        offline = c.ResearchCache(tmp_path / "cache.db", now=clock, offline=True)
        row = offline.get(key)
        assert row is not None
        assert row.stale is True
        assert row.body == "stale-body"
    finally:
        if offline is not None:
            offline.close()
        online.close()


def test_explicit_old_fetched_at_miss(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path)
    try:
        _put(cache, key, ttl=60, fetched_at="2025-01-01T00:00:00Z")
        assert cache.get(key) is None
    finally:
        cache.close()


def test_explicit_fresh_fetched_at_hit(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path)
    try:
        _put(cache, key, ttl=3600, fetched_at="2026-01-01T00:00:00Z")
        assert cache.get(key) is not None
    finally:
        cache.close()


def test_invalid_fetched_at_is_miss(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path)
    try:
        _put(cache, key, ttl=600, fetched_at="not-a-timestamp")
        assert cache.get(key) is None
    finally:
        cache.close()


def test_naive_fetched_at_treated_utc(tmp_path):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock)
    try:
        _put(cache, key, ttl=60, fetched_at="2026-01-01T00:00:00")
        clock.advance(30)
        assert cache.get(key) is not None
        clock.advance(31)
        assert cache.get(key) is None
    finally:
        cache.close()


def test_future_fetched_at_not_expired(tmp_path):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock)
    try:
        _put(cache, key, ttl=1, fetched_at="2026-01-02T00:00:00Z")
        assert cache.get(key) is not None
    finally:
        cache.close()


def test_overwrite_extends_ttl(tmp_path):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock)
    try:
        _put(cache, key, ttl=5, body="short")
        clock.advance(4)
        _put(cache, key, ttl=600, body="long")
        clock.advance(10)
        row = cache.get(key)
        assert row is not None
        assert row.body == "long"
    finally:
        cache.close()


def test_ttl_independent_per_schema(tmp_path):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path, clock, schema="v1")
    b = _open(tmp_path, clock, schema="v2")
    try:
        _put(a, key, ttl=5, body="a")
        _put(b, key, ttl=600, body="b")
        clock.advance(10)
        assert a.get(key) is None
        row = b.get(key)
        assert row is not None
        assert row.body == "b"
    finally:
        b.close()
        a.close()


def test_expired_entry_refreshed_by_put(tmp_path):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock)
    try:
        _put(cache, key, ttl=1, body="old")
        clock.advance(5)
        assert cache.get(key) is None
        _put(cache, key, ttl=60, body="fresh")
        assert cache.get(key).body == "fresh"
    finally:
        cache.close()


# ---------------------------------------------------------------------------
# invalidate(prefix=None)
# ---------------------------------------------------------------------------

SOURCES = ["arxiv", "zenodo", "openalex", "huggingface"]


@pytest.mark.parametrize(
    "prefix,removed",
    [
        ("arxiv", {"arxiv"}),
        ("zenodo", {"zenodo"}),
        ("openalex", {"openalex"}),
        ("hugg", {"huggingface"}),
    ],
)
def test_invalidate_prefix_removes_matching_source(
    tmp_path, prefix, removed
):
    c = _c()
    cache = _open(tmp_path)
    try:
        keys = {}
        for source in SOURCES:
            key = c.cache_key("ds", source, "q")
            keys[source] = key
            _put(cache, key, source=source)
        count = cache.invalidate(prefix)
        assert count == len(removed)
        for source in SOURCES:
            if source in removed:
                assert cache.get(keys[source]) is None
            else:
                assert cache.get(keys[source]) is not None
    finally:
        cache.close()


def test_invalidate_nonmatching_prefix_returns_zero_keeps_rows(tmp_path):
    c = _c()
    cache = _open(tmp_path, schema="v1")
    try:
        ka = c.cache_key("ds", "arxiv", "a")
        kz = c.cache_key("ds", "zenodo", "b")
        _put(cache, ka, source="arxiv", query="a")
        _put(cache, kz, source="zenodo", query="b")
        assert cache.invalidate("opensource") == 0
        assert cache.get(ka) is not None
        assert cache.get(kz) is not None
    finally:
        cache.close()


def test_invalidate_prefix_idempotent_second_zero(tmp_path):
    c = _c()
    cache = _open(tmp_path)
    try:
        ka = c.cache_key("ds", "arxiv", "a")
        kz = c.cache_key("ds", "zenodo", "b")
        _put(cache, ka, source="arxiv", query="a")
        _put(cache, kz, source="zenodo", query="b")
        assert cache.invalidate("arxiv") == 1
        assert cache.invalidate("arxiv") == 0
        assert cache.get(ka) is None
        assert cache.get(kz) is not None
    finally:
        cache.close()


def test_invalidate_returns_row_count_multiple(tmp_path):
    cache = _open(tmp_path)
    try:
        for index in range(4):
            key = f"arxiv-key-{index}"
            _put(cache, key, source="arxiv", query=f"q{index}")
        _put(cache, "zenodo-key", source="zenodo", query="z")
        assert cache.invalidate("arxiv") == 4
    finally:
        cache.close()


@pytest.mark.parametrize("schema", ["", "v1"])
def test_invalidate_matches_custom_key_prefix(tmp_path, schema):
    cache = _open(tmp_path, schema=schema)
    try:
        _put(cache, "custom-prefix-one", source="manual", query="a")
        _put(cache, "custom-prefix-two", source="manual", query="b")
        _put(cache, "other-key", source="manual", query="c")
        assert cache.invalidate("custom-prefix") == 2
        assert cache.get("custom-prefix-one") is None
        assert cache.get("custom-prefix-two") is None
        assert cache.get("other-key") is not None
    finally:
        cache.close()


def test_invalidate_prefix_with_source_prefix_family(tmp_path):
    cache = _open(tmp_path)
    try:
        _put(cache, "k1", source="arxiv", query="a")
        _put(cache, "k2", source="arxiv-extra", query="b")
        _put(cache, "k3", source="zenodo", query="c")
        assert cache.invalidate("arxiv") == 2
        assert cache.get("k1") is None
        assert cache.get("k2") is None
        assert cache.get("k3") is not None
    finally:
        cache.close()


def test_invalidate_none_clears_all_returns_count(tmp_path):
    cache = _open(tmp_path)
    try:
        for source in SOURCES:
            _put(cache, c_key := _c().cache_key("ds", source, "q"), source=source)
        assert cache.invalidate(None) == len(SOURCES)
        for source in SOURCES:
            assert cache.get(_c().cache_key("ds", source, "q")) is None
    finally:
        cache.close()


def test_invalidate_none_deletes_across_schemas(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path, schema="v1")
    b = _open(tmp_path, schema="v2")
    try:
        _put(a, key, body="a")
        _put(b, key, body="b")
        assert a.invalidate() == 2
        assert a.get(key) is None
        assert b.get(key) is None
    finally:
        b.close()
        a.close()


def test_invalidate_none_on_empty_returns_zero(tmp_path):
    cache = _open(tmp_path)
    try:
        assert cache.invalidate(None) == 0
    finally:
        cache.close()


def test_invalidate_all_then_reuse(tmp_path):
    c = _c()
    cache = _open(tmp_path)
    try:
        key = c.cache_key("ds", "arxiv", "q")
        _put(cache, key, body="before")
        assert cache.invalidate(None) == 1
        assert cache.get(key) is None
        _put(cache, key, body="after")
        assert cache.get(key).body == "after"
    finally:
        cache.close()


def test_invalidate_none_explicit_and_default_equivalent(tmp_path):
    cache = _open(tmp_path)
    try:
        _put(cache, "a", source="arxiv")
        _put(cache, "b", source="zenodo")
        assert cache.invalidate(None) == 2
        _put(cache, "c", source="arxiv")
        assert cache.invalidate() == 1
        assert cache.get("c") is None
    finally:
        cache.close()


def test_invalidate_prefix_preserves_other_sources_and_custom(tmp_path):
    cache = _open(tmp_path)
    try:
        _put(cache, "k1", source="arxiv", query="a")
        _put(cache, "k2", source="zenodo", query="b")
        _put(cache, "manual-key", source="manual", query="c")
        cache.invalidate("arxiv")
        assert cache.get("k1") is None
        assert cache.get("k2") is not None
        assert cache.get("manual-key") is not None
    finally:
        cache.close()


def test_invalidate_prefix_unicode_source(tmp_path):
    cache = _open(tmp_path)
    try:
        _put(cache, "k1", source="来源-arxiv", query="a")
        _put(cache, "k2", source="来源-zenodo", query="b")
        assert cache.invalidate("来源-arxiv") == 1
        assert cache.get("k1") is None
        assert cache.get("k2") is not None
    finally:
        cache.close()


def test_invalidate_prefix_expired_row(tmp_path):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock)
    try:
        _put(cache, key, ttl=1)
        clock.advance(5)
        assert cache.get(key) is None
        assert cache.invalidate("arxiv") == 1
        offline = c.ResearchCache(tmp_path / "cache.db", now=clock, offline=True)
        try:
            assert offline.get(key) is None
        finally:
            offline.close()
    finally:
        cache.close()


# ---------------------------------------------------------------------------
# Persistence and instance interactions
# ---------------------------------------------------------------------------


def test_persist_reopen_same_schema_with_fake_clock(tmp_path):
    c = _c()
    clock = _Clock()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path, clock, schema="v1")
    try:
        _put(a, key, ttl=600, body="persisted")
        clock.advance(10)
    finally:
        a.close()
    b = _open(tmp_path, clock, schema="v1")
    try:
        row = b.get(key)
        assert row is not None
        assert row.body == "persisted"
    finally:
        b.close()


def test_persist_reopen_different_schema_miss(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path, schema="v1")
    try:
        _put(a, key)
    finally:
        a.close()
    b = _open(tmp_path, schema="v2")
    try:
        assert b.get(key) is None
    finally:
        b.close()


def test_persist_default_does_not_see_schema(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path)
    try:
        _put(a, key)
    finally:
        a.close()
    b = _open(tmp_path, schema="v1")
    try:
        assert b.get(key) is None
    finally:
        b.close()


def test_two_live_instances_same_schema_see_write(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path, schema="v1")
    b = _open(tmp_path, schema="v1")
    try:
        _put(a, key, body="from-a")
        row = b.get(key)
        assert row is not None
        assert row.body == "from-a"
    finally:
        b.close()
        a.close()


def test_put_queries_persists_across_instances(tmp_path):
    c = _c()
    key = c.cache_key("ds", "queries", "", {"summary_sha256": "abc"})
    queries = [
        {"source": "openalex", "query": "q1", "rationale": "r1"},
        {"source": "arxiv", "query": "q2", "rationale": "r2"},
    ]
    a = _open(tmp_path, schema="v1")
    try:
        a.put_queries(key, dataset_id="ds", queries=queries)
    finally:
        a.close()
    b = _open(tmp_path, schema="v1")
    try:
        assert b.get_queries(key) == queries
    finally:
        b.close()


def test_fetched_at_from_clock_formatted_z(tmp_path):
    c = _c()
    clock = _Clock(datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc))
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path, clock)
    try:
        _put(cache, key)
        row = cache.get(key)
        assert row.fetched_at == "2026-03-04T05:06:07Z"
    finally:
        cache.close()


def test_explicit_fetched_at_preserved(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    cache = _open(tmp_path)
    try:
        stamp = "2026-01-01T12:34:56Z"
        _put(cache, key, fetched_at=stamp)
        assert cache.get(key).fetched_at == stamp
    finally:
        cache.close()


def test_stats_reset_on_reopen(tmp_path):
    c = _c()
    key = c.cache_key("ds", "arxiv", "q")
    a = _open(tmp_path)
    try:
        _put(a, key)
        assert a.get(key) is not None
        assert a.stats()["hits"] == 1
    finally:
        a.close()
    b = _open(tmp_path)
    try:
        assert b.stats()["hits"] == 0
        assert b.stats()["writes"] == 0
        assert b.get(key) is not None
    finally:
        b.close()


# ---------------------------------------------------------------------------
# Pipeline integration regressions (default schema path)
# ---------------------------------------------------------------------------


def _make_profile():
    from whack26.profile import DatasetProfile, TargetChoice

    return DatasetProfile(
        dataset_id="ds_pipeline",
        source_path="data/housing.csv",
        sha256="a" * 64,
        format="csv",
        rows=100,
        columns=[],
        description="Housing prices.",
        target=TargetChoice(name="target", source="user", confidence=1.0),
        time_column=None,
        warnings=[],
    )


def _query_payload():
    return {
        "queries": [
            {"source": "openalex", "query": "housing prices", "rationale": "p"},
            {"source": "arxiv", "query": "housing prediction", "rationale": "p"},
            {"source": "huggingface", "query": "housing dataset", "rationale": "d"},
            {"source": "zenodo", "query": "housing survey", "rationale": "d"},
            {"source": "wikipedia", "query": "housing market", "rationale": "w"},
        ]
    }


class _ScriptedLLM:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def generate_json(self, **kwargs):
        import copy

        self.calls += 1
        return copy.deepcopy(self.payload)


def test_pipeline_query_cache_key_stable_and_field_path_sensitive():
    from whack26.research.pipeline import _query_cache_key

    profile = _make_profile()
    first = _query_cache_key(profile, "summary", ["Housing", "Prices"])
    second = _query_cache_key(profile, "summary", ["Housing", "Prices"])
    assert first == second
    changed_summary = _query_cache_key(profile, "other", ["Housing", "Prices"])
    changed_path = _query_cache_key(profile, "summary", ["Housing", "Market"])
    assert changed_summary != first
    assert changed_path != first


def test_pipeline_generate_queries_without_cache_calls_llm():
    from whack26.research.pipeline import generate_queries

    llm = _ScriptedLLM(_query_payload())
    queries, warnings = generate_queries(
        summary="summary",
        path_names=["Housing"],
        profile=_make_profile(),
        llm=llm,
    )
    assert warnings == []
    assert llm.calls == 1
    assert [query.source for query in queries] == [
        "openalex",
        "arxiv",
        "huggingface",
        "zenodo",
        "wikipedia",
    ]


def test_pipeline_generate_queries_reuses_cache(tmp_path):
    from whack26.research.pipeline import generate_queries

    cache = _open(tmp_path)
    try:
        first_llm = _ScriptedLLM(_query_payload())
        first, warnings = generate_queries(
            summary="summary",
            path_names=["Housing"],
            profile=_make_profile(),
            llm=first_llm,
            cache=cache,
        )
        assert warnings == []
        assert first_llm.calls == 1
        second_llm = _ScriptedLLM(_query_payload())
        second, warnings = generate_queries(
            summary="summary",
            path_names=["Housing"],
            profile=_make_profile(),
            llm=second_llm,
            cache=cache,
        )
        assert warnings == []
        assert second == first
        assert second_llm.calls == 0
    finally:
        cache.close()


def test_pipeline_generate_queries_misses_when_field_path_changes(tmp_path):
    from whack26.research.pipeline import generate_queries

    cache = _open(tmp_path)
    try:
        generate_queries(
            summary="summary",
            path_names=["Housing"],
            profile=_make_profile(),
            llm=_ScriptedLLM(_query_payload()),
            cache=cache,
        )
        second_llm = _ScriptedLLM(_query_payload())
        generate_queries(
            summary="summary",
            path_names=["Property"],
            profile=_make_profile(),
            llm=second_llm,
            cache=cache,
        )
        assert second_llm.calls == 1
    finally:
        cache.close()
