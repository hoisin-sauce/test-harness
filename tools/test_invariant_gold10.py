"""Twelfth gold white-box fixture: fixed-window rate limiter with injected clock.

Self-contained (does not import the other gold modules).  Same standard: the
white-box tests must be `enforced` against the hand-written mutant set, with
mutation score 1.0 and target coverage reached.

Run: python -m pytest tools/test_invariant_gold10.py -q
"""
import json
from pathlib import Path

import invariant_tests as it

WINDOW_SRC = '''\
"""Fixed-window rate limiter with an injected clock."""


class WindowLimiter:
    """Fixed-window rate limiter.

    Semantics:
    - limit must be an int >= 1 and not a bool; window must be an int >= 1 and
      not a bool; otherwise ValueError is raised. clock must be callable.
    - clock is a zero-argument callable returning the current time in seconds
      as an int or float.
    - allow(key) computes the window index as int(clock() // window); counts
      are tracked per (key, window_index).
    - allow(key) returns True and increments that (key, window_index) count when
      its count is < limit; otherwise it returns False without incrementing or
      consuming quota.
    - entering a new window resets that key's count; keys are independent and
      old window counts are discarded. A reading exactly at window * index
      starts the new window.
    - repeated calls in the same window are idempotent: at most limit allows
      are granted per key per window.
    """

    def __init__(self, limit, window, clock):
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an int >= 1 and not a bool")
        if isinstance(window, bool) or not isinstance(window, int):
            raise ValueError("window must be an int >= 1 and not a bool")
        if limit < 1:
            raise ValueError("limit must be an int >= 1 and not a bool")
        if window < 1:
            raise ValueError("window must be an int >= 1 and not a bool")
        if not callable(clock):
            raise ValueError("clock must be callable")
        self._limit = limit
        self._window = window
        self._clock = clock
        self._counts = {}

    def allow(self, key):
        now = self._clock()
        index = int(now // self._window)
        slot = (key, index)
        count = self._counts.get(slot, 0)
        if count < self._limit:
            self._counts[slot] = count + 1
            return True
        return False
'''

WINDOW_INVARIANT = {
    "id": "G12",
    "statement": (
        "WindowLimiter(limit, window, clock) is a fixed-window rate limiter: "
        "limit and window must be ints >= 1 and not bools, otherwise ValueError "
        "is raised, and clock must be a zero-argument callable returning the "
        "current time in seconds (int or float); window index is "
        "int(clock() // window) and counts are per (key, window_index); allow(key) "
        "returns True and increments the count when count < limit, otherwise "
        "returns False without incrementing or consuming quota; at most limit "
        "allows are granted per key per window; denied calls do not consume "
        "quota; entering a new window resets that key's count and a reading "
        "exactly at window * index starts the new window; keys are independent; "
        "old window counts are discarded; repeated calls in the same window "
        "follow the same quota"
    ),
    "target": "windowpkg.limiter:WindowLimiter.allow",
    "covers": [
        "WindowLimiter",
        "WindowLimiter.__init__",
        "WindowLimiter.allow",
    ],
}

WINDOW_CODE_A = '''\
from windowpkg.limiter import WindowLimiter


class Clock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now


def _raises_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_allows_up_to_limit_then_denies():
    c = Clock(0)
    lim = WindowLimiter(3, 10, c)
    assert lim.allow("k") is True
    assert lim.allow("k") is True
    assert lim.allow("k") is True
    assert lim.allow("k") is False
    assert lim.allow("k") is False
    c.now = 3.5
    assert lim.allow("k") is False


def test_denied_calls_do_not_consume_quota():
    c = Clock(0)
    lim = WindowLimiter(1, 5, c)
    assert lim.allow("a") is True
    assert lim.allow("a") is False
    assert lim.allow("a") is False
    c.now = 5
    assert lim.allow("a") is True
    assert lim.allow("a") is False
    c.now = 10
    assert lim.allow("a") is True


def test_exact_window_boundary_resets():
    c = Clock(0.0)
    lim = WindowLimiter(1, 5, c)
    assert lim.allow("k") is True
    c.now = 4.999
    assert lim.allow("k") is False
    c.now = 5.0
    assert lim.allow("k") is True
    c.now = 5.0
    assert lim.allow("k") is False
    c.now = 9.999
    assert lim.allow("k") is False
    c.now = 10.0
    assert lim.allow("k") is True


def test_float_clock_within_window_and_at_integer_boundary():
    c = Clock(0.25)
    lim = WindowLimiter(2, 2, c)
    assert lim.allow("x") is True
    c.now = 1.5
    assert lim.allow("x") is True
    assert lim.allow("x") is False
    c.now = 1.999
    assert lim.allow("x") is False
    c.now = 2.0
    assert lim.allow("x") is True
    c.now = 3.75
    assert lim.allow("x") is True
    assert lim.allow("x") is False
    c.now = 4.0
    assert lim.allow("x") is True


def test_keys_are_independent():
    c = Clock(1)
    lim = WindowLimiter(1, 10, c)
    assert lim.allow("a") is True
    assert lim.allow("a") is False
    assert lim.allow("b") is True
    assert lim.allow("b") is False
    assert lim.allow("c") is True
    assert lim.allow("a") is False
    c.now = 11
    assert lim.allow("a") is True


def test_counts_reset_across_many_windows():
    c = Clock(0)
    lim = WindowLimiter(2, 3, c)
    for w in range(6):
        c.now = w * 3
        assert lim.allow("k") is True
        assert lim.allow("k") is True
        assert lim.allow("k") is False
        c.now = w * 3 + 2.5
        assert lim.allow("k") is False


def test_same_window_repeated_calls_idempotent_and_clock_consulted():
    times = [0.0, 0.0, 4.9, 4.9, 5.0]
    idx = [0]

    def clock():
        return times[idx[0]]

    lim = WindowLimiter(2, 5, clock)
    assert lim.allow("q") is True
    idx[0] = 1
    assert lim.allow("q") is True
    assert lim.allow("q") is False
    idx[0] = 2
    assert lim.allow("q") is False
    idx[0] = 3
    assert lim.allow("q") is False
    idx[0] = 4
    assert lim.allow("q") is True


def test_validation_rejects_bad_limit_window_and_clock():
    c = Clock(0)
    for bad in [0, -1, -5, True, False, 1.0, 2.5, "1", None, [1]]:
        assert _raises_value_error(lambda bad=bad: WindowLimiter(bad, 5, c)), bad
    for bad in [0, -1, -5, True, False, 1.0, 2.5, "1", None, [2]]:
        assert _raises_value_error(lambda bad=bad: WindowLimiter(2, bad, c)), bad
    assert _raises_value_error(lambda: WindowLimiter(2, 5, None))
    assert _raises_value_error(lambda: WindowLimiter(2, 5, 7))
    lim = WindowLimiter(1, 1, c)
    assert lim.allow("ok") is True
'''

WINDOW_CODE_B = '''\
from windowpkg.limiter import WindowLimiter


class Clock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now


class _InvalidConfig(Exception):
    pass


class _RefLimiter:
    def __init__(self, limit, window, clock):
        self.limit = limit
        self.window = window
        self.clock = clock
        self.counts = {}

    def allow(self, key):
        index = int(self.clock() // self.window)
        slot = (key, index)
        count = self.counts.get(slot, 0)
        if count < self.limit:
            self.counts[slot] = count + 1
            return True
        return False


def _is_bad_dimension(value):
    return isinstance(value, bool) or not isinstance(value, int) or value < 1


def _reference(limit, window, clock):
    if _is_bad_dimension(limit) or _is_bad_dimension(window):
        raise _InvalidConfig
    if not callable(clock):
        raise _InvalidConfig
    return _RefLimiter(limit, window, clock)


def _expect_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_matrix_matches_reference_over_clock_and_operation_scripts():
    scripts = [
        [],
        [("allow", "a")],
        [("allow", "a"), ("allow", "a"), ("allow", "a")],
        [("allow", "a"), ("allow", "b"), ("allow", "a"), ("allow", "b"),
         ("allow", "a")],
        [("time", 4.999), ("allow", "a"), ("time", 5.0), ("allow", "a"),
         ("time", 5.0), ("allow", "a"), ("time", 9.999), ("allow", "a"),
         ("time", 10.0), ("allow", "a")],
        [("time", 0.25), ("allow", "k"), ("time", 1.5), ("allow", "k"),
         ("time", 1.999), ("allow", "k"), ("time", 2.0), ("allow", "k"),
         ("time", 3.75), ("allow", "k"), ("time", 4.0), ("allow", "k")],
        [("allow", "a"), ("allow", "a"), ("allow", "b"), ("time", 3),
         ("allow", "a"), ("allow", "b"), ("allow", "a"), ("time", 6),
         ("allow", "a"), ("allow", "a"), ("time", 9), ("allow", "a")],
        [("time", 1), ("allow", "x"), ("allow", "y"), ("time", 2),
         ("allow", "x"), ("allow", "x"), ("allow", "y"), ("time", 3),
         ("allow", "x"), ("allow", "y"), ("allow", "x"), ("allow", "y"),
         ("time", 4.5), ("allow", "x"), ("time", 5.0), ("allow", "x"),
         ("allow", "y")],
    ]
    for limit in [1, 2, 3, 4]:
        for window in [1, 2, 3, 5]:
            for script in scripts:
                clock = Clock(0.0)
                lim = WindowLimiter(limit, window, clock)
                ref = _reference(limit, window, clock)
                for op in script:
                    if op[0] == "time":
                        clock.now = op[1]
                    elif op[0] == "allow":
                        got = lim.allow(op[1])
                        expected = ref.allow(op[1])
                        assert isinstance(got, bool), (limit, window, op, got)
                        assert got == expected, (limit, window, script, op,
                                                 got, expected)
                    else:
                        raise AssertionError(("unknown op", op))


def test_matrix_invalid_limits_windows_and_clock_raise_value_error():
    clock = Clock(0.0)
    bad_values = [0, -1, -3, True, False, 1.0, 2.5, "2", None, [2], (2,), {}]
    for bad in bad_values:
        assert _expect_value_error(
            lambda bad=bad: WindowLimiter(bad, 3, clock)), ("limit", bad)
        try:
            _reference(bad, 3, clock)
        except _InvalidConfig:
            pass
        else:
            raise AssertionError(("reference accepted invalid limit", bad))
        assert _expect_value_error(
            lambda bad=bad: WindowLimiter(3, bad, clock)), ("window", bad)
        try:
            _reference(3, bad, clock)
        except _InvalidConfig:
            pass
        else:
            raise AssertionError(("reference accepted invalid window", bad))
    for bad_clock in [None, 7, "clock", object()]:
        assert _expect_value_error(
            lambda bad_clock=bad_clock: WindowLimiter(3, 3, bad_clock))
        try:
            _reference(3, 3, bad_clock)
        except _InvalidConfig:
            pass
        else:
            raise AssertionError(("reference accepted bad clock", bad_clock))
'''

WINDOW_MUTATIONS = [
    {"description": "allow at count <= limit (off-by-one grants limit + 1)",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        if count < self._limit:",
                "replace": "        if count <= self._limit:"}]},
    {"description": "denied call increments count (consumes next window quota)",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        if count < self._limit:\n"
                        "            self._counts[slot] = count + 1\n"
                        "            return True\n"
                        "        return False",
                "replace": "        if count < self._limit:\n"
                           "            self._counts[slot] = count + 1\n"
                           "            return True\n"
                           "        self._counts[slot] = count + 1\n"
                           "        next_slot = (key, index + 1)\n"
                           "        self._counts[next_slot] = "
                           "self._counts.get(next_slot, 0) + 1\n"
                           "        return False"}]},
    {"description": "shared count across keys (key omitted from slot)",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        slot = (key, index)",
                "replace": "        slot = index"}]},
    {"description": "counts all calls regardless of key (global sum used)",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        count = self._counts.get(slot, 0)",
                "replace": "        count = sum(self._counts.values())"}]},
    {"description": "no reset between windows (counts keyed by key only)",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        slot = (key, index)",
                "replace": "        slot = (key,)"}]},
    {"description": "resets counts on every allow call",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        now = self._clock()",
                "replace": "        self._counts = {}\n"
                           "        now = self._clock()"}]},
    {"description": "denied call resets quota (count discarded on denial)",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "            return True\n        return False",
                "replace": "            return True\n"
                           "        self._counts.pop(slot, None)\n"
                           "        return False"}]},
    {"description": "window index uses modulo (now % window)",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        index = int(now // self._window)",
                "replace": "        index = int(now % self._window)"}]},
    {"description": "window boundary off-by-one: (now - 1) // window",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        index = int(now // self._window)",
                "replace": "        index = int((now - 1) // self._window)"}]},
    {"description": "window boundary off-by-one: (now + 1) // window",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        index = int(now // self._window)",
                "replace": "        index = int((now + 1) // self._window)"}]},
    {"description": "float clock window index rounded up (ceil)",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        index = int(now // self._window)",
                "replace": "        index = int(-(-now // self._window))"}]},
    {"description": "limit 0 accepted",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        if limit < 1:",
                "replace": "        if limit < 0:"}]},
    {"description": "window 0 accepted",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        if window < 1:",
                "replace": "        if window < 0:"}]},
    {"description": "bool accepted as an int limit",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        if isinstance(limit, bool) or not isinstance(limit, int):",
                "replace": "        if not isinstance(limit, int):"}]},
    {"description": "bool accepted as an int window",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        if isinstance(window, bool) or not isinstance(window, int):",
                "replace": "        if not isinstance(window, int):"}]},
    {"description": "non-int limit accepted (type check removed)",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        if isinstance(limit, bool) or not isinstance(limit, int):",
                "replace": "        if False:"}]},
    {"description": "non-int window accepted (type check removed)",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        if isinstance(window, bool) or not isinstance(window, int):",
                "replace": "        if False:"}]},
    {"description": "returns inverted booleans (allow denies, deny allows)",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "            return True\n        return False",
                "replace": "            return False\n        return True"}]},
    {"description": "raises TypeError instead of ValueError for bool/non-int limit",
     "edits": [{"path": "windowpkg/limiter.py",
                "find": "        if isinstance(limit, bool) or not isinstance(limit, int):\n"
                        "            raise ValueError(\"limit must be an int >= 1 "
                        "and not a bool\")",
                "replace": "        if isinstance(limit, bool) or not isinstance(limit, int):\n"
                           "            raise TypeError(\"limit must be an int >= 1 "
                           "and not a bool\")"}]},
]


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def test_gold_window(tmp_path):
    ws = tmp_path / "windowws"
    (ws / "windowpkg").mkdir(parents=True)
    (ws / "windowpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "windowpkg" / "limiter.py").write_text(WINDOW_SRC, encoding="utf-8")
    invs = it.normalize_invariants([WINDOW_INVARIANT])
    payload = {"tests": [
        {"name": "test_window_white_box", "kind": "positive",
         "code": WINDOW_CODE_A},
        {"name": "test_window_matrix", "kind": "property",
         "code": WINDOW_CODE_B},
    ], "mutations": WINDOW_MUTATIONS}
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
