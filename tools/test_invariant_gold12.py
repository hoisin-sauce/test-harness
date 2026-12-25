"""Fourteenth gold white-box fixture: fixed-capacity LRU cache semantics.

Self-contained (does not import the other gold modules).  Same standard: the
white-box tests must be `enforced` against the hand-written mutant set, with
mutation score 1.0 and target coverage reached.

Run: python -m pytest tools/test_invariant_gold12.py -q
"""
import json
from pathlib import Path

import invariant_tests as it

LRU_SRC = '''\
"""Fixed-capacity least-recently-used (LRU) cache."""


class LRUCache:
    """Fixed-capacity LRU cache with exact recency semantics.

    ``capacity`` must be an ``int`` (not ``bool``) and at least 1; otherwise
    ``ValueError`` is raised.  Capacity is fixed at construction and the cache
    starts empty.

    - ``get(key, default=None)``: on a hit returns the stored value and marks
      ``key`` most-recently-used; on a miss returns ``default`` and leaves the
      recency order completely unchanged.
    - ``put(key, value)``: inserts or updates; an update marks ``key``
      most-recently-used without growing the cache or evicting anything.  A new
      key inserted into a full cache first evicts exactly the
      least-recently-used existing key; the inserted/updated key is never
      evicted.  Returns ``None``; ``len(cache) <= capacity`` always holds.
    - ``keys()``: returns a new list copy ordered least-recently-used first to
      most-recently-used last; mutating it does not affect the cache.
    - ``__len__()``: returns the number of stored keys.
    """

    def __init__(self, capacity):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be an int >= 1")
        self.capacity = capacity
        self._items = {}

    def get(self, key, default=None):
        if key not in self._items:
            return default
        value = self._items.pop(key)
        self._items[key] = value
        return value

    def put(self, key, value):
        if key in self._items:
            self._items.pop(key)
        elif len(self._items) >= self.capacity:
            oldest = next(iter(self._items))
            del self._items[oldest]
        self._items[key] = value
        return None

    def keys(self):
        return list(self._items.keys())

    def __len__(self):
        return len(self._items)
'''

LRU_INVARIANT = {
    "id": "G14",
    "statement": (
        "LRUCache(capacity) is a fixed-capacity LRU cache: capacity must be an "
        "int (not bool) >= 1 else ValueError; get(key, default=None) returns "
        "the stored value and promotes key to most-recently-used on a hit, and "
        "on a miss returns default and leaves recency order unchanged; put(key, "
        "value) inserts or updates, marks key most-recently-used, does not grow "
        "or evict on update, evicts exactly the least-recently-used existing "
        "key first when inserting a new key into a full cache, never evicts the "
        "inserted/updated key, returns None, and keeps len <= capacity; keys() "
        "returns a fresh list copy ordered least-recently-used first to "
        "most-recently-used last; len() returns the number of stored keys"
    ),
    "target": "lrupkg.cache:LRUCache.put",
    "covers": [
        "LRUCache",
        "put",
        "get",
        "keys",
        "__len__",
        "ValueError",
    ],
}

LRU_CODE_A = '''\
from lrupkg.cache import LRUCache


def _raises_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_basic_put_get_len_keys_and_return_none():
    c = LRUCache(3)
    assert len(c) == 0
    assert c.keys() == []
    assert c.put("a", 1) is None
    assert c.put("b", 2) is None
    assert c.put("c", 3) is None
    assert len(c) == 3
    assert c.keys() == ["a", "b", "c"]
    assert c.get("a") == 1
    assert c.get("b") == 2
    assert c.get("c") == 3
    assert c.get("missing") is None
    assert len(c) == 3


def test_capacity_one_evicts_on_next_put():
    c = LRUCache(1)
    c.put("a", 1)
    assert c.get("a") == 1
    c.put("b", 2)
    assert c.keys() == ["b"]
    assert c.get("a") is None
    assert c.get("b") == 2
    assert len(c) == 1
    c.put("b", 20)
    assert c.keys() == ["b"]
    assert c.get("b") == 20
    assert len(c) == 1
    c.put("c", 3)
    assert c.keys() == ["c"]
    assert c.get("b") is None
    assert len(c) == 1


def test_get_hit_promotes_and_changes_eviction_order():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1
    assert c.keys() == ["b", "a"]
    c.put("c", 3)
    assert c.keys() == ["a", "c"]
    assert c.get("b") is None
    assert c.get("a") == 1
    assert c.get("c") == 3
    assert len(c) == 2


def test_update_promotes_without_eviction_or_growth():
    c = LRUCache(3)
    c.put("a", 1)
    c.put("b", 2)
    c.put("c", 3)
    assert c.put("b", 20) is None
    assert c.keys() == ["a", "c", "b"]
    assert len(c) == 3
    assert c.get("a") == 1
    assert c.keys() == ["c", "b", "a"]
    assert c.put("a", 10) is None
    assert c.keys() == ["c", "b", "a"]
    assert len(c) == 3
    assert c.get("b") == 20
    assert c.get("c") == 3
    assert len(c) == 3


def test_missing_get_returns_default_and_leaves_order_unchanged():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("z") is None
    assert c.keys() == ["a", "b"]
    assert c.get("z", "fallback") == "fallback"
    assert c.keys() == ["a", "b"]
    assert c.get("a", "fallback") == 1
    assert c.keys() == ["b", "a"]
    c.put("c", 3)
    assert c.keys() == ["a", "c"]
    assert c.get("b", "gone") == "gone"


def test_keys_is_new_list_copy_in_lru_to_mru_order():
    c = LRUCache(3)
    c.put("a", 1)
    c.put("b", 2)
    c.put("c", 3)
    c.get("a")
    assert c.keys() == ["b", "c", "a"]
    ks = c.keys()
    assert isinstance(ks, list)
    ks.append("zzz")
    ks[0] = "mutated"
    other = c.keys()
    assert other == ["b", "c", "a"]
    assert other is not ks
    assert c.keys() is not c.keys()


def test_capacity_validation_rejects_bool_zero_negative_and_non_int():
    for bad in [True, False, 0, -1, -7, 1.0, 1.5, "2", None, [2], (2,)]:
        assert _raises_value_error(lambda bad=bad: LRUCache(bad)), bad
    assert len(LRUCache(1)) == 0
    assert len(LRUCache(2)) == 0


def test_fill_then_evict_sequence():
    c = LRUCache(3)
    for k in ("a", "b", "c"):
        c.put(k, k.upper())
    assert c.keys() == ["a", "b", "c"]
    assert c.get("a") == "A"
    assert c.keys() == ["b", "c", "a"]
    c.put("d", "D")
    assert c.keys() == ["c", "a", "d"]
    assert c.get("b") is None
    c.put("c", "C2")
    assert c.keys() == ["a", "d", "c"]
    assert c.get("c") == "C2"
    assert c.get("d") == "D"
    assert len(c) == 3
    c.put("e", "E")
    assert c.keys() == ["c", "d", "e"]
    assert c.get("a") is None
    assert len(c) == 3


def test_update_oldest_and_non_oldest_in_full_cache():
    c = LRUCache(3)
    c.put("a", 1)
    c.put("b", 2)
    c.put("c", 3)
    c.put("a", 10)
    assert c.keys() == ["b", "c", "a"]
    assert len(c) == 3
    assert c.get("a") == 10
    c.put("b", 20)
    assert c.keys() == ["c", "a", "b"]
    assert len(c) == 3
    assert c.get("a") == 10
    assert c.get("b") == 20
'''

LRU_CODE_B = '''\
from collections import OrderedDict

from lrupkg.cache import LRUCache


class _RefLRU:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key, default=None):
        if key not in self.data:
            return default
        self.data.move_to_end(key, last=True)
        return self.data[key]

    def put(self, key, value):
        if key in self.data:
            self.data[key] = value
            self.data.move_to_end(key, last=True)
        else:
            if len(self.data) == self.capacity:
                self.data.popitem(last=False)
            self.data[key] = value
        return None

    def keys(self):
        return list(self.data.keys())


_SCRIPTS = [
    [("put", "a", 1), ("put", "b", 2), ("put", "c", 3)],
    [("put", "a", 1), ("put", "b", 2), ("get", "a", None),
     ("put", "c", 3), ("put", "d", 4)],
    [("put", "a", 1), ("put", "b", 2), ("put", "a", 10),
     ("put", "b", 20), ("put", "c", 3), ("get", "a", None),
     ("put", "d", 4)],
    [("get", "x", "def"), ("put", "x", 1), ("get", "missing", None),
     ("get", "x", "def"), ("put", "y", 2), ("put", "z", 3),
     ("put", "w", 4)],
    [("put", "k1", 1), ("put", "k2", 2), ("put", "k3", 3),
     ("get", "k1", None), ("get", "k2", None), ("put", "k4", 4),
     ("put", "k1", 11), ("put", "k5", 5)],
    [("put", "a", 1), ("put", "b", 2), ("put", "c", 3),
     ("put", "d", 4), ("put", "e", 5), ("put", "f", 6)],
    [("put", "a", 1), ("get", "a", None), ("put", "b", 2),
     ("get", "a", None), ("put", "c", 3), ("get", "b", None),
     ("put", "d", 4), ("get", "c", None), ("put", "e", 5)],
    [("put", "b", 1), ("put", "a", 2), ("put", "c", 3),
     ("put", "a", 20), ("put", "d", 4)],
    [("put", "a", 1), ("put", "b", 2), ("get", "zzz", None),
     ("put", "c", 3)],
    [("put", "a", 1), ("put", "b", 2), ("put", "c", 3),
     ("put", "b", 20), ("put", "d", 4)],
]


def test_reference_matrix_over_capacities_and_scripts():
    for capacity in (1, 2, 3, 4):
        for script in _SCRIPTS:
            cache = LRUCache(capacity)
            ref = _RefLRU(capacity)
            assert cache.keys() == ref.keys() == []
            assert len(cache) == len(ref) == 0
            for op in script:
                if op[0] == "put":
                    got = cache.put(op[1], op[2])
                    expected = ref.put(op[1], op[2])
                    assert got is None, (capacity, script, op, got)
                    assert expected is None
                else:
                    got = cache.get(op[1], op[2])
                    expected = ref.get(op[1], op[2])
                    assert got == expected, (capacity, script, op, got, expected)
                assert cache.keys() == ref.keys(), (capacity, script, op)
                assert len(cache) == len(ref), (capacity, script, op)
                assert len(cache) <= capacity, (capacity, script, op)


def test_keys_snapshots_are_fresh_copies():
    for capacity in (1, 2, 3):
        cache = LRUCache(capacity)
        ref = _RefLRU(capacity)
        for i in range(capacity + 2):
            cache.put("k%d" % i, i)
            ref.put("k%d" % i, i)
            snap = cache.keys()
            assert snap == ref.keys()
            assert isinstance(snap, list)
            before = list(snap)
            snap.append("junk")
            snap.reverse()
            assert cache.keys() == before
            assert len(cache) == len(ref)
            assert len(cache) <= capacity


def _expect_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_invalid_capacities_raise_value_error_and_valid_ones_start_empty():
    for bad in (True, False, 0, -1, -3, 1.0, 2.5, "3", None, [1], (1,)):
        assert _expect_value_error(lambda bad=bad: LRUCache(bad)), bad
    for good in (1, 2, 5):
        cache = LRUCache(good)
        assert len(cache) == 0
        assert cache.keys() == []
'''

LRU_MUTATIONS = [
    {"description": "put evicts the most-recently-used key instead of the "
                    "least-recently-used",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "oldest = next(iter(self._items))",
                "replace": "oldest = next(reversed(self._items))"}]},
    {"description": "put evicts the alphabetically first key instead of the "
                    "least-recently-used",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "oldest = next(iter(self._items))",
                "replace": "oldest = sorted(self._items)[0]"}]},
    {"description": "put update does not promote the updated key (leaves it in "
                    "its old position)",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        if key in self._items:\n"
                        "            self._items.pop(key)\n"
                        "        elif len(self._items) >= self.capacity:",
                "replace": "        if key in self._items:\n"
                           "            self._items[key] = value\n"
                           "            return None\n"
                           "        elif len(self._items) >= self.capacity:"}]},
    {"description": "put treats an existing key as a new insertion and skips "
                    "the update branch (can evict when full)",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        if key in self._items:",
                "replace": "        if False:"}]},
    {"description": "put update evicts the updated key itself when the cache is "
                    "full",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        if key in self._items:\n"
                        "            self._items.pop(key)\n"
                        "        elif len(self._items) >= self.capacity:",
                "replace": "        if key in self._items:\n"
                           "            self._items.pop(key)\n"
                           "            if len(self._items) >= self.capacity - 1:\n"
                           "                return None\n"
                           "        elif len(self._items) >= self.capacity:"}]},
    {"description": "put inserts a new key into a full cache without evicting "
                    "(cache grows beyond capacity)",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        elif len(self._items) >= self.capacity:",
                "replace": "        elif False:"}]},
    {"description": "capacity off-by-one: evicts when the cache has "
                    "capacity-1 items",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        elif len(self._items) >= self.capacity:",
                "replace": "        elif len(self._items) >= self.capacity - 1:"}]},
    {"description": "capacity off-by-one: allows capacity+1 items before "
                    "evicting",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        elif len(self._items) >= self.capacity:",
                "replace": "        elif len(self._items) > self.capacity:"}]},
    {"description": "get hit does not promote the key to most-recently-used",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        value = self._items.pop(key)\n"
                        "        self._items[key] = value\n"
                        "        return value",
                "replace": "        return self._items[key]"}]},
    {"description": "get miss rotates the oldest key to most-recently-used "
                    "(changes recency order)",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        if key not in self._items:\n"
                        "            return default",
                "replace": "        if key not in self._items:\n"
                           "            if self._items:\n"
                           "                oldest = next(iter(self._items))\n"
                           "                self._items[oldest] = self._items.pop(oldest)\n"
                           "            return default"}]},
    {"description": "get miss ignores the supplied default and returns None",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "            return default",
                "replace": "            return None"}]},
    {"description": "keys returns most-recently-used first (order reversed)",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        return list(self._items.keys())",
                "replace": "        return list(reversed(list(self._items.keys())))"}]},
    {"description": "keys returns a live view alias instead of a fresh list "
                    "copy",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        return list(self._items.keys())",
                "replace": "        return self._items.keys()"}]},
    {"description": "capacity 0 accepted instead of rejected",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:",
                "replace": "        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:"}]},
    {"description": "negative capacity accepted instead of rejected",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:",
                "replace": "        if isinstance(capacity, bool) or not isinstance(capacity, int):"}]},
    {"description": "bool capacity accepted instead of rejected",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:",
                "replace": "        if not isinstance(capacity, int) or capacity < 1:"}]},
    {"description": "non-int capacity accepted instead of rejected (e.g. "
                    "float or string)",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:",
                "replace": "        if isinstance(capacity, bool) or capacity < 1:"}]},
    {"description": "put returns the stored value instead of None",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        self._items[key] = value\n        return None",
                "replace": "        self._items[key] = value\n        return value"}]},
    {"description": "__len__ returns the fixed capacity instead of the number "
                    "of stored keys",
     "edits": [{"path": "lrupkg/cache.py",
                "find": "        return len(self._items)",
                "replace": "        return self.capacity"}]},
]


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def test_gold_lru(tmp_path):
    ws = tmp_path / "lruws"
    (ws / "lrupkg").mkdir(parents=True)
    (ws / "lrupkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "lrupkg" / "cache.py").write_text(LRU_SRC, encoding="utf-8")
    invs = it.normalize_invariants([LRU_INVARIANT])
    payload = {"tests": [
        {"name": "test_lru_white_box", "kind": "positive",
         "code": LRU_CODE_A},
        {"name": "test_lru_matrix", "kind": "property",
         "code": LRU_CODE_B},
    ], "mutations": LRU_MUTATIONS}
    gen = it.generate_tests(_chat(payload), invs, ws)
    r = it.validate_generated(gen, ws, coverage=True, min_valid_mutants=3)[0]
    assert r["verdict"] == "enforced", r
    assert r["mutation_score"] == 1.0, [
        m for m in r["mutations"] if not m["caught"]]
    assert r["valid_mutants"] >= 8
    assert all(m["applied"] for m in r["mutations"]), [
        m for m in r["mutations"] if not m["applied"]]
    assert all(m["valid"] and m["caught"] for m in r["mutations"]), [
        m for m in r["mutations"] if not (m["valid"] and m["caught"])]
    assert r["coverage"]["target_reached"] is True
