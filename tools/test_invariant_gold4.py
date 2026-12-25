"""Sixth gold white-box fixture: TTL cache with an injected clock.

Self-contained (does not import the other gold modules).  Same standard: the
white-box tests must be `enforced` against the hand-written mutant set, with
mutation score 1.0 and target coverage reached.

Run: python -m pytest tools/test_invariant_gold4.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import invariant_tests as it

TTL_SRC = '''\
"""TTL cache with an injected clock.

The clock is a zero-argument callable returning the current time in seconds
(int or float); callers advance it by hand.  ttl defaults to 60 seconds.

Exact semantics:
- put(key, value) stores (value, clock()) under key, overwriting any previous
  row (so the age restarts) and returns None.
- get(key, *, offline=False, refresh=False):
  * a missing key returns None;
  * age = clock() - stored_at and a row is expired iff age > ttl, so a row
    that is exactly ttl seconds old is still fresh;
  * refresh=True always forces a miss: the row is removed whether it is fresh
    or expired, offline is ignored, and None is returned;
  * offline=True serves stale data: an expired row is returned;
  * offline=False returns None for an expired row;
  * a fresh row returns its value in both modes;
  * plain reads never evict a row.
"""


class TTLCache:
    def __init__(self, clock, ttl=60):
        self._clock = clock
        self._ttl = ttl
        self._rows = {}

    def put(self, key, value):
        self._rows[key] = (value, self._clock())

    def get(self, key, *, offline=False, refresh=False):
        row = self._rows.get(key)
        if row is None:
            return None
        value, stored_at = row
        age = self._clock() - stored_at
        expired = age > self._ttl
        if refresh:
            del self._rows[key]
            return None
        if expired and not offline:
            return None
        return value
'''

TTL_INVARIANT = {
    "id": "G6",
    "statement": (
        "TTLCache(clock, ttl): put stores (value, now) and overwrites (age "
        "restarts); get returns None for a missing key; a row is expired iff "
        "age > ttl so age == ttl is still fresh; online get returns None for "
        "expired rows while offline get serves the stale value; refresh=True "
        "always evicts the row (fresh or expired), ignores offline and returns "
        "None; fresh rows return their value; plain reads never evict; the "
        "default ttl is 60"
    ),
    "target": "ttlpkg.ttl:TTLCache.get",
    "covers": ["TTLCache.put", "TTLCache.get"],
}

_TTL_HELPERS = '''\
from ttlpkg.ttl import TTLCache


class Clock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, dt):
        self.now += dt
'''

TTL_CODE_A = _TTL_HELPERS + '''

def test_put_get_roundtrip_and_missing_key():
    clock = Clock()
    cache = TTLCache(clock, ttl=10)
    assert cache.get("a") is None
    assert cache.put("a", 1) is None
    assert cache.get("a") == 1
    assert cache.get("a", offline=True) == 1
    assert cache.get("b", offline=True) is None


def test_overwrite_restarts_the_age():
    clock = Clock()
    cache = TTLCache(clock, ttl=10)
    cache.put("a", 1)
    clock.advance(9)
    cache.put("a", 2)
    clock.advance(9)
    assert cache.get("a") == 2
    clock.advance(1)
    assert cache.get("a") == 2
    clock.advance(0.5)
    assert cache.get("a") is None


def test_default_ttl_is_sixty_seconds():
    clock = Clock()
    cache = TTLCache(clock)
    cache.put("k", "v")
    clock.advance(60)
    assert cache.get("k") == "v"
    assert cache.get("k", offline=True) == "v"
    clock.advance(1)
    assert cache.get("k") is None
    assert cache.get("k", offline=True) == "v"
'''

TTL_CODE_B = _TTL_HELPERS + '''

def test_expiry_boundary_is_strictly_greater_than_ttl():
    clock = Clock(100.0)
    cache = TTLCache(clock, ttl=5)
    cache.put("k", "v")
    clock.advance(5)
    assert cache.get("k") == "v"
    clock.advance(0.25)
    assert cache.get("k") is None


def test_offline_serves_stale_without_evicting():
    clock = Clock()
    cache = TTLCache(clock, ttl=2)
    cache.put("k", "v")
    clock.advance(3)
    assert cache.get("k") is None
    assert cache.get("k", offline=True) == "v"
    clock.advance(10)
    assert cache.get("k", offline=True) == "v"
    assert cache.get("k") is None


def test_refresh_always_evicts_and_beats_offline():
    clock = Clock()
    cache = TTLCache(clock, ttl=10)
    cache.put("fresh", 1)
    assert cache.get("fresh", refresh=True) is None
    assert cache.get("fresh", offline=True) is None
    cache.put("old", 2)
    clock.advance(11)
    assert cache.get("old", refresh=True, offline=True) is None
    assert cache.get("old", offline=True) is None
    assert cache.get("old", refresh=True) is None
'''

TTL_CODE_C = _TTL_HELPERS + '''

def _ref_get(rows, key, now, ttl, offline, refresh):
    if key not in rows:
        return None
    value, stored_at = rows[key]
    if refresh:
        rows.pop(key)
        return None
    if now - stored_at <= ttl or offline:
        return value
    return None


def test_matrix_property():
    script = [
        ("put", "a", 1, 0),
        ("get", "a", {}, 0),
        ("get", "b", {}, 0),
        ("tick", None, None, 4),
        ("get", "a", {"offline": True}, 0),
        ("tick", None, None, 1),
        ("get", "a", {}, 0),
        ("tick", None, None, 1),
        ("get", "a", {}, 0),
        ("get", "a", {"offline": True}, 0),
        ("put", "a", 2, 0),
        ("get", "a", {}, 0),
        ("get", "a", {"refresh": True}, 0),
        ("get", "a", {"offline": True}, 0),
        ("put", "c", 3, 0),
        ("tick", None, None, 10),
        ("get", "c", {"refresh": True, "offline": True}, 0),
        ("get", "c", {"offline": True}, 0),
        ("put", "d", 4, 0),
        ("tick", None, None, 2),
        ("get", "d", {"offline": True}, 0),
        ("get", "d", {}, 0),
    ]
    for ttl in (0, 1, 5, 60):
        clock = Clock()
        cache = TTLCache(clock, ttl=ttl)
        rows = {}
        for op, key, extra, dt in script:
            clock.advance(dt)
            if op == "put":
                cache.put(key, extra)
                rows[key] = (extra, clock.now)
                continue
            got = cache.get(key, **extra)
            want = _ref_get(rows, key, clock.now, ttl,
                            extra.get("offline", False),
                            extra.get("refresh", False))
            assert got == want, (ttl, op, key, extra, got, want)
'''

TTL_MUTATIONS = [
    {"description": "expiry off-by-one: age == ttl treated as expired",
     "edits": [{"path": "ttlpkg/ttl.py", "find": "expired = age > self._ttl",
                "replace": "expired = age >= self._ttl"}]},
    {"description": "clock ignored when computing age",
     "edits": [{"path": "ttlpkg/ttl.py", "find": "age = self._clock() - stored_at",
                "replace": "age = 0"}]},
    {"description": "absolute clock compared to ttl instead of age",
     "edits": [{"path": "ttlpkg/ttl.py", "find": "expired = age > self._ttl",
                "replace": "expired = self._clock() > self._ttl"}]},
    {"description": "stale rows served online (offline guard dropped)",
     "edits": [{"path": "ttlpkg/ttl.py", "find": "if expired and not offline:",
                "replace": "if False:"}]},
    {"description": "offline flag ignored (stale never served)",
     "edits": [{"path": "ttlpkg/ttl.py", "find": "if expired and not offline:",
                "replace": "if expired:"}]},
    {"description": "offline flag inverted",
     "edits": [{"path": "ttlpkg/ttl.py", "find": "if expired and not offline:",
                "replace": "if expired and offline:"}]},
    {"description": "refresh ignored",
     "edits": [{"path": "ttlpkg/ttl.py", "find": "if refresh:",
                "replace": "if False:"}]},
    {"description": "refresh only evicts expired rows",
     "edits": [{"path": "ttlpkg/ttl.py", "find": "if refresh:",
                "replace": "if refresh and expired:"}]},
    {"description": "refresh returns the value and keeps the row",
     "edits": [{"path": "ttlpkg/ttl.py",
                "find": "        if refresh:\n            del self._rows[key]\n            return None",
                "replace": "        if refresh:\n            return value"}]},
    {"description": "offline bypasses refresh",
     "edits": [{"path": "ttlpkg/ttl.py", "find": "if refresh:",
                "replace": "if refresh and not offline:"}]},
    {"description": "online read evicts the expired row",
     "edits": [{"path": "ttlpkg/ttl.py",
                "find": "        if expired and not offline:\n            return None",
                "replace": "        if expired and not offline:\n            del self._rows[key]\n            return None"}]},
    {"description": "put does not overwrite (first write wins)",
     "edits": [{"path": "ttlpkg/ttl.py",
                "find": "self._rows[key] = (value, self._clock())",
                "replace": "self._rows.setdefault(key, (value, self._clock()))"}]},
    {"description": "put ignores the clock (stores timestamp 0)",
     "edits": [{"path": "ttlpkg/ttl.py",
                "find": "self._rows[key] = (value, self._clock())",
                "replace": "self._rows[key] = (value, 0)"}]},
    {"description": "ttl doubled",
     "edits": [{"path": "ttlpkg/ttl.py", "find": "self._ttl = ttl",
                "replace": "self._ttl = ttl * 2"}]},
    {"description": "missing key returns False instead of None",
     "edits": [{"path": "ttlpkg/ttl.py",
                "find": "        if row is None:\n            return None",
                "replace": "        if row is None:\n            return False"}]},
    {"description": "get returns the stored timestamp instead of the value",
     "edits": [{"path": "ttlpkg/ttl.py", "find": "        return value",
                "replace": "        return stored_at"}]},
    {"description": "default ttl changed (60 -> 61)",
     "edits": [{"path": "ttlpkg/ttl.py",
                "find": "def __init__(self, clock, ttl=60):",
                "replace": "def __init__(self, clock, ttl=61):"}]},
]


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def test_gold_ttl(tmp_path):
    ws = tmp_path / "ttlws"
    (ws / "ttlpkg").mkdir(parents=True)
    (ws / "ttlpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "ttlpkg" / "ttl.py").write_text(TTL_SRC, encoding="utf-8")
    invs = it.normalize_invariants([TTL_INVARIANT])
    payload = {"tests": [
        {"name": "test_ttl_behavior", "kind": "positive", "code": TTL_CODE_A},
        {"name": "test_ttl_boundaries", "kind": "negative", "code": TTL_CODE_B},
        {"name": "test_ttl_matrix", "kind": "property", "code": TTL_CODE_C},
    ], "mutations": TTL_MUTATIONS}
    gen = it.generate_tests(_chat(payload), invs, ws)
    r = it.validate_generated(gen, ws, coverage=True, min_valid_mutants=3)[0]
    assert r["verdict"] == "enforced", r
    assert r["mutation_score"] == 1.0, [m for m in r["mutations"] if not m["caught"]]
    assert r["valid_mutants"] >= 8
    assert len(r["mutations"]) == len(TTL_MUTATIONS)
    assert all(m["applied"] for m in r["mutations"]), [
        m for m in r["mutations"] if not m["applied"]]
    assert all(m["caught"] for m in r["mutations"]), [
        m for m in r["mutations"] if not m["caught"]]
    assert len(r["tests"]) == 3
    assert r["coverage"]["target_reached"] is True
