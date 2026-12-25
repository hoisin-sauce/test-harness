"""Eleventh gold white-box fixture: bounded FIFO ring buffer.

Self-contained (does not import the other gold modules).  Same standard: the
white-box tests must be `enforced` against the hand-written mutant set, with
mutation score 1.0 and target coverage reached.

Run: python -m pytest tools/test_invariant_gold9.py -q
"""
import json
from pathlib import Path

import invariant_tests as it

RING_SRC = '''\
"""Bounded FIFO ring buffer."""


class RingBuffer:
    """A fixed-capacity FIFO ring buffer.

    Semantics:
    - capacity must be an int >= 1 and not a bool, otherwise ValueError is
      raised; capacity is fixed at construction and immutable for the
      lifetime of the buffer.
    - the buffer starts empty; len(buffer) is always 0 <= len <= capacity.
    - push(item) appends item at the newest end. If the buffer is full it
      evicts the OLDEST item first, then appends item. push always returns
      None; items() order is oldest -> newest.
    - pop() removes and returns the oldest item; on an empty buffer it raises
      IndexError.
    - items() returns a NEW list copy in oldest -> newest order; mutating the
      returned list never changes the buffer.
    - repeated push/pop sequences behave like a bounded collections.deque
      with maxlen=capacity: newest pushes survive and oldest items leave.
    """

    def __init__(self, capacity):
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise ValueError("capacity must be an int >= 1 and not a bool")
        if capacity < 1:
            raise ValueError("capacity must be an int >= 1 and not a bool")
        self._capacity = capacity
        self._items = []

    def push(self, item):
        if len(self._items) == self._capacity:
            self._items.pop(0)
        self._items.append(item)
        return None

    def pop(self):
        if not self._items:
            raise IndexError("pop from an empty RingBuffer")
        return self._items.pop(0)

    def items(self):
        return list(self._items)

    def __len__(self):
        return len(self._items)
'''

RING_INVARIANT = {
    "id": "G11",
    "statement": (
        "RingBuffer(capacity) is a bounded FIFO buffer: capacity must be an "
        "int >= 1 and not a bool, otherwise ValueError is raised, and capacity "
        "is immutable for the buffer's lifetime; it starts empty and len() is "
        "always 0 <= len <= capacity; push(item) returns None and appends item "
        "as newest, evicting the OLDEST item first when full so push after "
        "overflow keeps the newest items; pop() removes and returns the oldest "
        "item and raises IndexError when empty; items() returns a NEW list copy "
        "oldest -> newest whose mutation never changes the buffer; repeated "
        "push/pop sequences behave like a bounded deque with maxlen=capacity"
    ),
    "target": "ringpkg.ring:RingBuffer.push",
    "covers": [
        "RingBuffer",
        "RingBuffer.__init__",
        "RingBuffer.push",
        "RingBuffer.pop",
        "RingBuffer.items",
        "RingBuffer.__len__",
    ],
}

RING_CODE_A = '''\
from ringpkg.ring import RingBuffer


def _raises_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def _raises_index_error(fn):
    try:
        fn()
    except IndexError:
        return True
    except Exception:
        return False
    return False


def test_basic_fifo_push_pop_len():
    buf = RingBuffer(3)
    assert len(buf) == 0
    assert buf.items() == []
    assert buf.push("a") is None
    assert buf.push("b") is None
    assert len(buf) == 2
    assert buf.items() == ["a", "b"]
    assert buf.pop() == "a"
    assert len(buf) == 1
    assert buf.items() == ["b"]
    assert buf.pop() == "b"
    assert len(buf) == 0
    assert buf.items() == []


def test_capacity_one():
    buf = RingBuffer(1)
    assert buf.push(1) is None
    assert len(buf) == 1
    assert buf.items() == [1]
    assert buf.push(2) is None
    assert len(buf) == 1
    assert buf.items() == [2]
    assert buf.pop() == 2
    assert len(buf) == 0
    assert buf.items() == []


def test_evicts_oldest_when_full_and_keeps_order():
    buf = RingBuffer(3)
    for value in [10, 20, 30]:
        assert buf.push(value) is None
    assert buf.items() == [10, 20, 30]
    assert len(buf) == 3
    assert buf.push(40) is None
    assert buf.items() == [20, 30, 40]
    assert len(buf) == 3
    assert buf.push(50) is None
    assert buf.items() == [30, 40, 50]
    assert len(buf) == 3
    assert buf.pop() == 30
    assert buf.items() == [40, 50]
    assert len(buf) == 2


def test_push_after_overflow_keeps_newest():
    buf = RingBuffer(2)
    assert buf.push("a") is None
    assert buf.push("b") is None
    assert buf.push("c") is None
    assert buf.items() == ["b", "c"]
    assert len(buf) == 2
    assert buf.pop() == "b"
    assert buf.push("d") is None
    assert buf.items() == ["c", "d"]
    assert len(buf) == 2
    assert buf.push("e") is None
    assert buf.items() == ["d", "e"]
    assert len(buf) == 2


def test_pop_empty_raises_index_error():
    buf = RingBuffer(2)
    assert _raises_index_error(buf.pop)
    assert buf.push(1) is None
    assert buf.pop() == 1
    assert _raises_index_error(buf.pop)
    assert buf.push(2) is None
    assert buf.push(3) is None
    assert buf.pop() == 2
    assert buf.pop() == 3
    assert _raises_index_error(buf.pop)


def test_items_returns_new_copy_not_alias():
    buf = RingBuffer(3)
    assert buf.push("x") is None
    assert buf.push("y") is None
    view = buf.items()
    assert view == ["x", "y"]
    assert view is not buf.items()
    second = buf.items()
    assert second == ["x", "y"]
    assert second is not view
    view.append("bogus")
    view[0] = "changed"
    assert buf.items() == ["x", "y"]
    assert len(buf) == 2


def test_capacity_validation_rejects_bool_zero_negative_non_int():
    for bad in [0, -1, -7, True, False, 1.0, 2.5, "2", None, [1]]:
        assert _raises_value_error(lambda bad=bad: RingBuffer(bad)), bad
    assert _raises_value_error(lambda: RingBuffer(0))
    assert _raises_value_error(lambda: RingBuffer(-3))
    assert _raises_value_error(lambda: RingBuffer(True))
    assert _raises_value_error(lambda: RingBuffer(False))
    assert _raises_value_error(lambda: RingBuffer(1.5))
    assert _raises_value_error(lambda: RingBuffer("3"))
    assert _raises_value_error(lambda: RingBuffer(None))
    good = RingBuffer(2)
    assert good.push("ok") is None
    assert good.items() == ["ok"]


def test_mixed_push_pop_sequence():
    buf = RingBuffer(3)
    assert buf.push(1) is None
    assert buf.push(2) is None
    assert buf.pop() == 1
    assert buf.push(3) is None
    assert buf.push(4) is None
    assert buf.items() == [2, 3, 4]
    assert buf.push(5) is None
    assert buf.items() == [3, 4, 5]
    assert buf.pop() == 3
    assert buf.pop() == 4
    assert buf.push(6) is None
    assert buf.items() == [5, 6]
    assert len(buf) == 2
    assert buf.pop() == 5
    assert buf.pop() == 6
    assert len(buf) == 0
    assert _raises_index_error(buf.pop)
'''

RING_CODE_B = '''\
from ringpkg.ring import RingBuffer


class _InvalidCapacity(Exception):
    pass


class _RefRing:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = []

    def push(self, item):
        if len(self.data) == self.capacity:
            self.data.pop(0)
        self.data.append(item)
        return None

    def pop(self):
        if not self.data:
            raise IndexError("empty")
        return self.data.pop(0)

    def snapshot(self):
        return list(self.data)


def _reference(capacity):
    if (isinstance(capacity, bool) or not isinstance(capacity, int)
            or capacity < 1):
        raise _InvalidCapacity
    return _RefRing(capacity)


def _expect_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_matrix_matches_reference_over_operation_scripts():
    scripts = [
        [],
        [("push", 1)],
        [("push", 1), ("push", 2), ("push", 3)],
        [("push", i) for i in range(8)],
        [("pop",)],
        [("push", 1), ("pop",), ("pop",)],
        [("push", 1), ("push", 2), ("pop",), ("push", 3),
         ("push", 4), ("push", 5), ("pop",), ("pop",)],
        ([("push", i) for i in range(5)]
         + [("pop",), ("pop",), ("push", 10), ("push", 11),
            ("push", 12), ("pop",)]),
    ]
    for capacity in [1, 2, 3, 4, 5]:
        for ops in scripts:
            buf = RingBuffer(capacity)
            ref = _reference(capacity)
            assert len(buf) == 0 == len(ref.data)
            assert buf.items() == []
            for op in ops:
                if op[0] == "push":
                    assert buf.push(op[1]) is None
                    assert ref.push(op[1]) is None
                elif op[0] == "pop":
                    try:
                        got = buf.pop()
                    except IndexError:
                        got = ("IndexError",)
                    try:
                        expected = ref.pop()
                    except IndexError:
                        expected = ("IndexError",)
                    assert got == expected, (capacity, ops, op, got, expected)
                else:
                    raise AssertionError(("unknown op", op))
                assert buf.items() == ref.snapshot(), (capacity, ops, op)
                assert len(buf) == len(ref.data), (capacity, ops, op)
                assert len(buf) <= capacity, (capacity, ops, op, len(buf))
                assert len(buf) == len(buf.items())
            first = buf.items()
            second = buf.items()
            assert first is not second
            assert first == second == ref.snapshot()
            first.append("__mutated__")
            assert buf.items() == ref.snapshot(), (capacity, ops)


def test_matrix_invalid_capacities_raise_value_error():
    bad_caps = [0, -1, -2, -100, True, False, 1.0, 2.5, "1", None,
                [1], (1,), {}]
    for cap in bad_caps:
        assert _expect_value_error(lambda cap=cap: RingBuffer(cap)), cap
        try:
            _reference(cap)
        except _InvalidCapacity:
            continue
        raise AssertionError(("reference accepted invalid capacity", cap))
'''

RING_MUTATIONS = [
    {"description": "evicts newest instead of oldest when full",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        if len(self._items) == self._capacity:\n"
                        "            self._items.pop(0)",
                "replace": "        if len(self._items) == self._capacity:\n"
                           "            self._items.pop()"}]},
    {"description": "allows unlimited capacity (no eviction when full)",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        if len(self._items) == self._capacity:",
                "replace": "        if False:"}]},
    {"description": "pop removes newest item (LIFO instead of FIFO)",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        return self._items.pop(0)",
                "replace": "        return self._items.pop()"}]},
    {"description": "popping an empty buffer returns None instead of IndexError",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "            raise IndexError(\"pop from an empty RingBuffer\")",
                "replace": "            return None"}]},
    {"description": "items returns the internal list alias",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        return list(self._items)",
                "replace": "        return self._items"}]},
    {"description": "items returns reversed (newest -> oldest) order",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        return list(self._items)",
                "replace": "        return list(reversed(self._items))"}]},
    {"description": "capacity 0 accepted",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        if capacity < 1:",
                "replace": "        if capacity < 0:"}]},
    {"description": "negative capacity accepted",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        if capacity < 1:",
                "replace": "        if capacity == 0:"}]},
    {"description": "bool accepted as an int capacity",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        if isinstance(capacity, bool) or not isinstance(capacity, int):",
                "replace": "        if not isinstance(capacity, int):"}]},
    {"description": "len includes evicted items via an eviction counter",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        if len(self._items) == self._capacity:\n"
                        "            self._items.pop(0)\n"
                        "        self._items.append(item)",
                "replace": "        if len(self._items) == self._capacity:\n"
                           "            self._items.pop(0)\n"
                           "            self._evicted = getattr(self, \"_evicted\", 0) + 1\n"
                           "        self._items.append(item)"},
               {"path": "ringpkg/ring.py",
                "find": "        return len(self._items)",
                "replace": "        return len(self._items) + getattr(self, \"_evicted\", 0)"}]},
    {"description": "push when full refuses instead of evicting oldest",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        if len(self._items) == self._capacity:\n"
                        "            self._items.pop(0)\n"
                        "        self._items.append(item)",
                "replace": "        if len(self._items) == self._capacity:\n"
                           "            return None\n"
                           "        self._items.append(item)"}]},
    {"description": "off-by-one capacity evicts only at capacity + 1 (len > capacity)",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        if len(self._items) == self._capacity:",
                "replace": "        if len(self._items) == self._capacity + 1:"}]},
    {"description": "pop does not remove the oldest item",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        return self._items.pop(0)",
                "replace": "        return self._items[0]"}]},
    {"description": "empty pop raises ValueError instead of IndexError",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "            raise IndexError(\"pop from an empty RingBuffer\")",
                "replace": "            raise ValueError(\"pop from an empty RingBuffer\")"}]},
    {"description": "capacity grows by one on every push",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        self._items.append(item)\n"
                        "        return None",
                "replace": "        self._items.append(item)\n"
                           "        self._capacity += 1\n"
                           "        return None"}]},
    {"description": "push returns the item instead of None",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        self._items.append(item)\n"
                        "        return None",
                "replace": "        self._items.append(item)\n"
                           "        return item"}]},
    {"description": "non-int capacity accepted (type check removed)",
     "edits": [{"path": "ringpkg/ring.py",
                "find": "        if isinstance(capacity, bool) or not isinstance(capacity, int):",
                "replace": "        if False:"}]},
]


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def test_gold_ring(tmp_path):
    ws = tmp_path / "ringws"
    (ws / "ringpkg").mkdir(parents=True)
    (ws / "ringpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "ringpkg" / "ring.py").write_text(RING_SRC, encoding="utf-8")
    invs = it.normalize_invariants([RING_INVARIANT])
    payload = {"tests": [
        {"name": "test_ring_white_box", "kind": "positive",
         "code": RING_CODE_A},
        {"name": "test_ring_matrix", "kind": "property",
         "code": RING_CODE_B},
    ], "mutations": RING_MUTATIONS}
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
