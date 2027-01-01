"""Additional held-out design cases H21-H24 (public specs + grading-only data).

This module intentionally does not import design_heldout_cases at top level;
callers attach contract/invariant clauses with design_heldout_cases._finalize_case.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
BUILDCHAIN = ROOT / "buildchain"
for _p in (str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _clauses(*items):
    out = []
    for cid, groups in items:
        out.append({"id": cid, "all_of": groups})
    return out


# ---------------------------------------------------------------------------
# H21: stateful logbook class with validation, snapshots and multiple methods
# ---------------------------------------------------------------------------
_H21_VISIBLE = '''\
from logpkg.journal import LogBook


def test_logbook_probe():
    book = LogBook()
    assert book.append("info", "started") is None
    assert book.append("warn", "slow") is None
    assert book.recent() == [("info", "started"), ("warn", "slow")]
    assert book.recent(1) == [("warn", "slow")]
    assert book.count("warn") == 1
    assert book.clear() is None
    assert book.recent() == []
'''

_H21_SRC = '''\
"""In-memory logbook with level validation and snapshot queries."""

_LEVELS = ("info", "warn", "error")


class LogBook:
    def __init__(self):
        self._entries = []

    def append(self, level, message):
        if level not in _LEVELS:
            raise ValueError("level must be one of info, warn, error")
        if not isinstance(message, str):
            raise ValueError("message must be a str")
        self._entries.append((level, message))
        return None

    def recent(self, limit=None):
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise ValueError("limit must be None or an int >= 0")
            if limit == 0:
                return []
            return list(self._entries[-limit:])
        return list(self._entries)

    def count(self, level=None):
        if level is None:
            return len(self._entries)
        if level not in _LEVELS:
            raise ValueError("level must be one of info, warn, error")
        return sum(1 for entry_level, _ in self._entries if entry_level == level)

    def clear(self):
        self._entries.clear()
        return None
'''

_H21_CONTRACT = {
    "exports": [
        {"module": "logpkg.journal", "symbol": "LogBook",
         "kind": "class", "signature": "LogBook()",
         "parameters": {},
         "returns": "LogBook instance with an empty log",
         "raises": [],
         "behavior": [
             "constructs an empty logbook with no entries and takes no arguments (positional or keyword)",
             "append, recent, count and clear operate on the internal entry list",
         ],
         "testability": "pure in-memory object"},
        {"module": "logpkg.journal", "symbol": "LogBook.append",
         "kind": "method", "signature": "append(self, level, message)",
         "parameters": {
             "level": "one of the exact strings 'info', 'warn' or 'error'",
             "message": "log message; must be a str (str subclasses are accepted)",
         },
         "returns": "None",
         "raises": [
             "ValueError: level not one of 'info', 'warn', 'error' or message is not a str",
         ],
         "behavior": [
             "validates level is one of info, warn, error and message is a str (str subclasses accepted), raising ValueError without changing state on invalid input",
             "appends the (level, message) tuple record in insertion order and returns None",
             "returns None",
         ],
         "testability": "pure in-memory call"},
        {"module": "logpkg.journal", "symbol": "LogBook.recent",
         "kind": "method", "signature": "recent(self, limit=None)",
         "parameters": {
             "limit": "None or int (not bool) >= 0 maximum number of newest entries",
         },
         "returns": "new list snapshot of (level, message) tuples ordered oldest to newest",
         "raises": [
             "ValueError: limit is not None and not an int (not bool) >= 0",
         ],
         "behavior": [
             "validates limit is None or an int (not bool) >= 0, raising ValueError otherwise",
             "returns a fresh list snapshot of (level, message) tuples in insertion order containing the most recent limit entries",
             "limit 0 returns [] and limit None returns all entries",
             "mutating the returned list never affects the logbook internal state",
         ],
         "testability": "pure in-memory call"},
        {"module": "logpkg.journal", "symbol": "LogBook.count",
         "kind": "method", "signature": "count(self, level=None)",
         "parameters": {
             "level": "None for total or one of 'info', 'warn', 'error'",
         },
         "returns": "int number of matching entries (exact int, not bool)",
         "raises": [
             "ValueError: level is not None and not one of 'info', 'warn', 'error'",
         ],
         "behavior": [
             "returns the total number of entries as an exact int (not bool) when level is None",
             "returns the number of entries with that level as an exact int (not bool) for a valid level",
             "raises ValueError for a level not one of info, warn, error",
         ],
         "testability": "pure in-memory call"},
        {"module": "logpkg.journal", "symbol": "LogBook.clear",
         "kind": "method", "signature": "clear(self)",
         "parameters": {},
         "returns": "None",
         "raises": [],
         "behavior": [
             "removes all entries and returns None including on an already-empty logbook",
             "after clear, recent returns [] and count returns 0",
         ],
         "testability": "pure in-memory call"},
    ],
    "testability": ["pure in-memory objects; no I/O"],
}

_H21_INVARIANT = (
    "LogBook() constructs an empty logbook with no entries and takes no "
    "arguments (positional or keyword); append(level, message) accepts only "
    "level in info, warn, error and a str message (str subclasses accepted), "
    "otherwise raising ValueError without changing state, and appends a "
    "(level, message) tuple record returning None; recent(limit=None) requires "
    "limit to be None or an int (not bool) >= 0 else ValueError, and returns a "
    "fresh list snapshot of (level, message) tuples in insertion order "
    "containing the most recent limit entries, where limit 0 returns [] and "
    "limit None returns all entries; count(level=None) returns the total "
    "number of entries as an exact int (not bool) for None or the number of "
    "entries with that level as an exact int (not bool), raising ValueError "
    "for an invalid level; clear() removes all entries and returns None even "
    "when the log is already empty, making recent return [] and count return "
    "0; mutating a list returned by recent never affects the logbook."
)

_H21_GOLD_TESTS = [{
    "name": "test_logbook_black_box",
    "kind": "property",
    "code": '''\
import itertools

from logpkg.journal import LogBook


class _Model:
    def __init__(self):
        self.entries = []

    def append(self, level, message):
        self.entries.append((level, message))

    def recent(self, limit=None):
        if limit is None:
            return list(self.entries)
        if limit == 0:
            return []
        return list(self.entries[-limit:])

    def count(self, level=None):
        if level is None:
            return len(self.entries)
        return sum(1 for lv, _ in self.entries if lv == level)

    def clear(self):
        self.entries.clear()


def _raises_valueerror(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def _raises_typeerror(fn):
    try:
        fn()
    except TypeError:
        return True
    except Exception:
        return False
    return False


def _exact_int(value):
    return type(value) is int and not isinstance(value, bool)


def test_logbook_examples_state_and_snapshots():
    book = LogBook()
    # Clearing an already-empty log is a no-op returning None.
    assert book.clear() is None
    assert book.clear() is None
    assert book.recent() == []
    assert book.count() == 0
    assert book.recent(3) == []
    assert book.recent(99) == []
    assert book.count("info") == 0
    assert _exact_int(book.count())
    assert _exact_int(book.count("info"))
    assert book.append("info", "started") is None
    assert book.append("warn", "slow") is None
    assert book.append("error", "boom") is None
    assert book.append("info", "") is None
    assert book.recent() == [
        ("info", "started"), ("warn", "slow"), ("error", "boom"),
        ("info", ""),
    ]
    assert book.recent(2) == [("error", "boom"), ("info", "")]
    assert book.recent(99) == book.recent()
    assert book.recent(4) == book.recent()
    assert book.recent(5) == book.recent()
    assert book.recent(0) == []
    assert _exact_int(book.count())
    assert _exact_int(book.count("info"))
    assert book.count() == 4
    assert book.count("info") == 2
    assert book.count("warn") == 1
    assert book.count("error") == 1
    # Returned snapshots are fresh lists containing exact tuple records.
    snap = book.recent()
    assert type(snap) is list
    assert all(type(record) is tuple and len(record) == 2
               for record in snap)
    assert all(type(lv) is str and type(msg) is str
               for lv, msg in snap)
    assert book.recent(2) is not book.recent(2)
    snap.append(("warn", "injected"))
    assert len(snap) == 5
    assert book.recent() == [
        ("info", "started"), ("warn", "slow"), ("error", "boom"),
        ("info", ""),
    ]
    out = book.recent(3)
    out[0] = ("info", "mutated")
    out.clear()
    assert book.recent(3) == [
        ("warn", "slow"), ("error", "boom"), ("info", ""),
    ]
    assert book.clear() is None
    assert book.recent() == []
    assert book.recent(0) == []
    assert book.recent(2) == []
    assert book.recent(99) == []
    assert book.count() == 0
    assert _exact_int(book.count())
    assert book.count("error") == 0
    # clear() returns None even on an already-empty log.
    assert book.clear() is None
    assert book.append("error", "again") is None
    assert book.recent() == [("error", "again")]
    assert _exact_int(book.count("error"))


def test_logbook_validation_and_atomicity():
    # Constructor takes no arguments (positional or keyword).
    for bad_call in (lambda: LogBook(1), lambda: LogBook("x"),
                     lambda: LogBook(capacity=1),
                     lambda: LogBook(1, 2)):
        assert _raises_typeerror(bad_call)
    book = LogBook()
    assert book.append("info", "ok") is None
    assert _exact_int(book.count())
    before = book.recent()
    bad_levels = (None, "", "debug", "INFO", "Info", "warning", 1, True,
                  ["info"], {"level": "info"}, "info ")
    for bad in bad_levels:
        assert _raises_valueerror(lambda b=bad: book.append(b, "msg")), repr(bad)
        assert book.recent() == before
        assert book.count() == 1
    bad_messages = (None, 123, 1.5, True, b"text", ["msg"], {"m": 1}, ("m",))
    for bad in bad_messages:
        assert _raises_valueerror(lambda b=bad: book.append("warn", b)), repr(bad)
        assert book.recent() == before
        assert book.count() == 1
    bad_limits = (True, False, -1, -10, 2.0, 2.5, "1", [1], (1,), {"n": 1})
    for bad in bad_limits:
        assert _raises_valueerror(lambda b=bad: book.recent(b)), repr(bad)
        assert book.recent() == before
    assert book.recent(None) == before
    assert _raises_valueerror(lambda: book.recent(True))
    assert _raises_valueerror(lambda: book.recent(False))
    bad_count_levels = ("debug", "", "INFO", "warn ", 1, True, ["info"])
    for bad in bad_count_levels:
        assert _raises_valueerror(lambda b=bad: book.count(b)), repr(bad)
    assert book.count(None) == 1
    assert _exact_int(book.count())
    for lv in ("info", "warn", "error"):
        assert _exact_int(book.count(lv))
    # Str subclasses are accepted as message strings.
    class _Msg(str):
        pass

    assert book.append("warn", _Msg("sub")) is None
    assert book.recent()[-1] == ("warn", "sub")
    assert book.clear() is None
    assert book.append("warn", "only") is None
    assert book.count() == 1
    assert book.count("warn") == 1
    assert book.count("info") == 0


def test_logbook_property_matrix():
    levels = ("info", "warn", "error")
    messages = ("a", "b", "")
    for n in range(5):
        for seq in itertools.product(levels, repeat=n):
            book = LogBook()
            model = _Model()
            for idx, level in enumerate(seq):
                msg = messages[idx % len(messages)]
                assert book.append(level, msg) is None
                model.append(level, msg)
                for limit in range(len(model.entries) + 3):
                    assert book.recent(limit) == model.recent(limit), (seq, limit)
                assert book.recent() == model.recent()
                assert book.count() == model.count()
                assert _exact_int(book.count())
                for lv in levels:
                    assert book.count(lv) == model.count(lv)
                    assert _exact_int(book.count(lv))
            assert book.clear() is None
            model.clear()
            assert book.recent() == model.recent() == []
            assert book.count() == model.count() == 0
            assert book.recent(2) == []
    # Ordering and interleaved operations across instances remain independent.
    first = LogBook()
    second = LogBook()
    m1 = _Model()
    m2 = _Model()
    script = (
        (first, m1, "info", "one"),
        (second, m2, "error", "two"),
        (first, m1, "warn", "three"),
        (second, m2, "info", "four"),
        (first, m1, "error", "five"),
        (second, m2, "warn", "six"),
    )
    for book, model, lv, msg in script:
        assert book.append(lv, msg) is None
        model.append(lv, msg)
        assert book.recent() == model.recent()
        assert book.recent(1) == model.recent(1)
        assert book.recent(2) == model.recent(2)
        assert book.recent(99) == model.recent(99)
        assert book.count() == model.count()
        assert _exact_int(book.count())
        for level in levels:
            assert book.count(level) == model.count(level)
    assert first.recent() == [("info", "one"), ("warn", "three"),
                              ("error", "five")]
    assert second.recent() == [("error", "two"), ("info", "four"),
                               ("warn", "six")]
    assert first.clear() is None
    m1.clear()
    assert first.recent() == [] and first.count() == 0
    assert second.recent() == m2.recent()
    assert second.count() == m2.count() == 3
    assert first.append("info", "seven") is None
    m1.append("info", "seven")
    assert first.recent() == [("info", "seven")]
    assert second.recent() == m2.recent()
''',
}]

_H21_MUTATIONS = [
    {"description": "accept any level in append",
     "edits": [{"path": "logpkg/journal.py",
                "find": "    def append(self, level, message):\n        if level not in _LEVELS:",
                "replace": "    def append(self, level, message):\n        if False:"}]},
    {"description": "accept non-str messages in append",
     "edits": [{"path": "logpkg/journal.py",
                "find": "if not isinstance(message, str):",
                "replace": "if False:"}]},
    {"description": "raise TypeError for non-str message",
     "edits": [{"path": "logpkg/journal.py",
                "find": "raise ValueError(\"message must be a str\")",
                "replace": "raise TypeError(\"message must be a str\")"}]},
    {"description": "store entry before validating message so invalid append mutates state",
     "edits": [{"path": "logpkg/journal.py",
                "find": "        if not isinstance(message, str):\n            raise ValueError(\"message must be a str\")\n        self._entries.append((level, message))\n        return None",
                "replace": "        self._entries.append((level, message))\n        if not isinstance(message, str):\n            raise ValueError(\"message must be a str\")\n        return None"}]},
    {"description": "store list records instead of tuples",
     "edits": [{"path": "logpkg/journal.py",
                "find": "self._entries.append((level, message))",
                "replace": "self._entries.append([level, message])"}]},
    {"description": "append returns the stored record instead of None",
     "edits": [{"path": "logpkg/journal.py",
                "find": "        self._entries.append((level, message))\n        return None",
                "replace": "        self._entries.append((level, message))\n        return self._entries[-1]"}]},
    {"description": "recent() without limit leaks the internal list",
     "edits": [{"path": "logpkg/journal.py",
                "find": "        return list(self._entries)",
                "replace": "        return self._entries"}]},
    {"description": "recent(0) returns every entry instead of an empty list",
     "edits": [{"path": "logpkg/journal.py",
                "find": "            if limit == 0:\n                return []",
                "replace": "            if False:\n                return []"}]},
    {"description": "recent returns oldest prefix instead of newest suffix",
     "edits": [{"path": "logpkg/journal.py",
                "find": "return list(self._entries[-limit:])",
                "replace": "return list(self._entries[:limit])"}]},
    {"description": "recent ignores a non-None limit",
     "edits": [{"path": "logpkg/journal.py",
                "find": "return list(self._entries[-limit:])",
                "replace": "return list(self._entries)"}]},
    {"description": "recent accepts negative limits",
     "edits": [{"path": "logpkg/journal.py",
                "find": "if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:",
                "replace": "if isinstance(limit, bool) or not isinstance(limit, int):"}]},
    {"description": "recent accepts bool limits as integers",
     "edits": [{"path": "logpkg/journal.py",
                "find": "if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:",
                "replace": "if not isinstance(limit, int) or limit < 0:"}]},
    {"description": "recent returns newest-first order",
     "edits": [{"path": "logpkg/journal.py",
                "find": "return list(self._entries[-limit:])",
                "replace": "return list(reversed(self._entries[-limit:]))"}]},
    {"description": "count ignores the level filter",
     "edits": [{"path": "logpkg/journal.py",
                "find": "return sum(1 for entry_level, _ in self._entries if entry_level == level)",
                "replace": "return len(self._entries)"}]},
    {"description": "count accepts invalid levels as zero counts",
     "edits": [{"path": "logpkg/journal.py",
                "find": "    def count(self, level=None):\n        if level is None:\n            return len(self._entries)\n        if level not in _LEVELS:",
                "replace": "    def count(self, level=None):\n        if level is None:\n            return len(self._entries)\n        if False:"}]},
    {"description": "clear leaves entries in place",
     "edits": [{"path": "logpkg/journal.py",
                "find": "        self._entries.clear()",
                "replace": "        pass"}]},
    {"description": "clear returns 0 instead of None",
     "edits": [{"path": "logpkg/journal.py",
                "find": "        self._entries.clear()\n        return None",
                "replace": "        self._entries.clear()\n        return 0"}]},
    {"description": "swap level and message order in stored records",
     "edits": [{"path": "logpkg/journal.py",
                "find": "self._entries.append((level, message))",
                "replace": "self._entries.append((message, level))"}]},
    {"description": "recent returns a tuple snapshot instead of a list",
     "edits": [{"path": "logpkg/journal.py",
                "find": "        return list(self._entries)",
                "replace": "        return tuple(self._entries)"}]},
    {"description": "raise TypeError for invalid recent limits",
     "edits": [{"path": "logpkg/journal.py",
                "find": "raise ValueError(\"limit must be None or an int >= 0\")",
                "replace": "raise TypeError(\"limit must be None or an int >= 0\")"}]},
    {"description": "recent with limit None drops the oldest entry",
     "edits": [{"path": "logpkg/journal.py",
                "find": "            return list(self._entries[-limit:])\n        return list(self._entries)",
                "replace": "            return list(self._entries[-limit:])\n        return list(self._entries[1:])"}]},
    {"description": "count returns zero for the total when no level filter is given",
     "edits": [{"path": "logpkg/journal.py",
                "find": "    def count(self, level=None):\n        if level is None:\n            return len(self._entries)\n        if level not in _LEVELS:",
                "replace": "    def count(self, level=None):\n        if level is None:\n            return 0\n        if level not in _LEVELS:"}]},
    {"description": "raise TypeError for invalid count levels",
     "edits": [{"path": "logpkg/journal.py",
                "find": "        if level not in _LEVELS:\n            raise ValueError(\"level must be one of info, warn, error\")\n        return sum",
                "replace": "        if level not in _LEVELS:\n            raise TypeError(\"level must be one of info, warn, error\")\n        return sum"}]},
    {"description": "count returns float occurrence counts",
     "edits": [{"path": "logpkg/journal.py",
                "find": "    def count(self, level=None):\n        if level is None:\n            return len(self._entries)\n        if level not in _LEVELS:\n            raise ValueError(\"level must be one of info, warn, error\")\n        return sum(1 for entry_level, _ in self._entries if entry_level == level)",
                "replace": "    def count(self, level=None):\n        if level is None:\n            return float(len(self._entries))\n        if level not in _LEVELS:\n            raise ValueError(\"level must be one of info, warn, error\")\n        return sum(1.0 for entry_level, _ in self._entries if entry_level == level)"}]},
    {"description": "count returns bool values instead of counts",
     "edits": [{"path": "logpkg/journal.py",
                "find": "    def count(self, level=None):\n        if level is None:\n            return len(self._entries)\n        if level not in _LEVELS:\n            raise ValueError(\"level must be one of info, warn, error\")\n        return sum(1 for entry_level, _ in self._entries if entry_level == level)",
                "replace": "    def count(self, level=None):\n        if level is None:\n            return bool(len(self._entries))\n        if level not in _LEVELS:\n            raise ValueError(\"level must be one of info, warn, error\")\n        return bool(sum(1 for entry_level, _ in self._entries if entry_level == level))"}]},
    {"description": "append mutates state with invalid level before raising",
     "edits": [{"path": "logpkg/journal.py",
                "find": "    def append(self, level, message):\n        if level not in _LEVELS:\n            raise ValueError(\"level must be one of info, warn, error\")",
                "replace": "    def append(self, level, message):\n        if level not in _LEVELS:\n            self._entries.append((level, message))\n            raise ValueError(\"level must be one of info, warn, error\")"}]},
    {"description": "remove error from the accepted levels",
     "edits": [{"path": "logpkg/journal.py",
                "find": "_LEVELS = (\"info\", \"warn\", \"error\")",
                "replace": "_LEVELS = (\"info\", \"warn\")"}]},
    {"description": "clear returns 1 on an already-empty logbook",
     "edits": [{"path": "logpkg/journal.py",
                "find": "        self._entries.clear()\n        return None",
                "replace": "        if not self._entries:\n            return 1\n        self._entries.clear()\n        return None"}]},
    {"description": "clear returns the number of removed entries instead of None",
     "edits": [{"path": "logpkg/journal.py",
                "find": "        self._entries.clear()\n        return None",
                "replace": "        removed = len(self._entries)\n        self._entries.clear()\n        return removed"}]},
    {"description": "recent returns an empty list when limit exceeds the entry count",
     "edits": [{"path": "logpkg/journal.py",
                "find": "return list(self._entries[-limit:])",
                "replace": "return list(self._entries[-limit:]) if limit <= len(self._entries) else []"}]},
    {"description": "constructor accepts arbitrary arguments instead of taking none",
     "edits": [{"path": "logpkg/journal.py",
                "find": "class LogBook:\n    def __init__(self):\n        self._entries = []",
                "replace": "class LogBook:\n    def __init__(self, *args, **kwargs):\n        self._entries = []"}]},
    {"description": "store each record as a formatted string instead of a tuple",
     "edits": [{"path": "logpkg/journal.py",
                "find": "self._entries.append((level, message))",
                "replace": "self._entries.append(f\"{level}: {message}\")"}]},
    {"description": "share one internal entry list across all LogBook instances",
     "edits": [{"path": "logpkg/journal.py",
                "find": "class LogBook:\n    def __init__(self):\n        self._entries = []",
                "replace": "class LogBook:\n    _shared_entries = []\n\n    def __init__(self):\n        self._entries = self._shared_entries"}]},
]

CASES = []

CASES.append({
    "id": "H21_logbook",
    "title": "Validated logbook class with bounded recent snapshots",
    "expected_autonomous_status": "satisfied",
    "package": "logpkg",
    "rel": "logpkg/journal.py",
    "target": "logpkg.journal:LogBook",
    "required_files": ["logpkg/journal.py"],
    "spec": [
        "Create package logpkg with logpkg/__init__.py (which may be empty) and logpkg/journal.py exposing class LogBook().",
        "LogBook() takes no arguments (positional or keyword) and starts with no entries; append(level, message) validates that level is one of \"info\", \"warn\", \"error\" and message is a str (str subclasses are accepted), otherwise raises ValueError without changing state, then appends the (level, message) tuple record and returns None.",
        "recent(limit=None) validates limit as None or an int (not bool) >= 0 and otherwise raises ValueError; it returns a new list of (level, message) tuples in insertion order containing the most recent limit entries, with limit 0 returning [] and limit None returning all entries.",
        "count(level=None) returns the total number of entries as an exact int (not bool) when level is None, otherwise returns the number of entries with that level as an exact int (not bool); a level that is not one of \"info\", \"warn\", \"error\" raises ValueError.",
        "clear() deletes all entries and returns None including when the log is already empty, after which recent() returns [] and count() returns 0; mutating a list returned by recent() never changes the logbook.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h21_logbook.py",
                       "code": _H21_VISIBLE}],
    "gold_files": {"logpkg/__init__.py": "",
                   "logpkg/journal.py": _H21_SRC},
    "gold_contract": _H21_CONTRACT,
    "reference_invariants": [{
        "id": "H21-I1", "statement": _H21_INVARIANT,
        "target": "logpkg.journal:LogBook",
        "contract_refs": ["LogBook", "LogBook.append", "LogBook.recent",
                          "LogBook.count", "LogBook.clear"],
        "covers": ["LogBook", "LogBook.append", "LogBook.recent",
                   "LogBook.count", "LogBook.clear", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": _H21_GOLD_TESTS,
    "gold_mutations": _H21_MUTATIONS,
    "clauses": _clauses(
        ("level_message_validation",
         [["level"], ["message"], ["valueerror"],
          ["info"], ["warn"], ["error"],
          ["without changing state", "does not change state",
           "leaving state unchanged", "leaves state unchanged",
           "state is unchanged", "state unchanged", "no state change",
           "without mutating", "unchanged", "atomically", "atomic",
           "does not mutate", "not mutate", "no mutation",
           "leaves the logbook", "state unchanged"]]),
        ("recent_validation",
         [["recent"], ["limit"], ["valueerror"],
          ["bool", "bools"],
          ["int", "ints", "integer", "integers"],
          ["non-negative", "nonnegative", "non negative", "at least 0",
           "at least zero", "0 or more", "zero or more", ">= 0", ">=0",
           "not negative", "positive or zero"]]),
        ("recent_result",
         [["recent"],
          ["fresh", "new list", "new copy", "new snapshot", "copy",
           "snapshot", "newly constructed", "newly constructed list"],
          ["tuple", "tuples"],
          ["insertion order", "oldest", "chronological", "in order",
           "ordered", "order"],
          ["most recent", "newest", "last", "limit"]]),
        ("snapshot_immutability",
         [["mutating", "mutate", "mutates", "mutation", "mutations",
           "modifying", "modify", "editing", "edit", "changes", "change"],
          ["returned list", "returned", "snapshot", "copy", "fresh list",
           "output list", "resulting list", "list returned"],
          ["does not affect", "never affects", "never changes",
           "does not change", "no effect", "independent", "decoupled",
           "not affect", "changes nothing", "affect the logbook",
           "affect internal", "affects internal"]]),
        ("count_behavior",
         [["count"], ["total", "number of entries", "all entries", "length",
           "len"], ["level"], ["none"], ["valueerror"],
          ["with that level", "for that level", "matching that level",
           "given level", "same level", "of that level",
           "entries with that level", "per level", "per-level",
           "each level", "for a valid level", "matching one of the three levels",
           "matching one of the levels", "matching a level", "matching levels",
           "whose level", "level equals", "level matches", "that string",
           "given string", "specific level", "valid level"]]),
        ("clear_behavior",
         [["clear"],
          ["removes all", "removes every", "deletes all", "deletes every",
           "empties", "clears", "clears the", "remove all", "cleared"],
          ["returns none", "return none", "returning none", "yields none",
           "none"],
          ["recent", "count", "subsequent", "after", "making"]]),
        ("boundary_limits",
         [["0"], ["[]", "empty list", "empty"],
          ["none", "no argument", "omitted", "default"]]),
    ),
    "obligation_domains": {
        "level_message_validation": "invalid_input",
        "recent_validation": "invalid_input",
        "recent_result": "transformation",
        "snapshot_immutability": "state_transition",
        "count_behavior": "return_contract",
        "clear_behavior": "state_transition",
        "boundary_limits": "boundary_condition",
    },
    "obligation_facts": {
        "level_message_validation": [
            {"op": "export_present", "module": "logpkg.journal",
             "symbol": "LogBook"},
            {"op": "export_kind", "module": "logpkg.journal",
             "symbol": "LogBook", "kind": "class"},
            {"op": "signature_matches", "module": "logpkg.journal",
             "symbol": "LogBook", "signature": "LogBook()"},
            {"op": "export_present", "module": "logpkg.journal",
             "symbol": "LogBook.append"},
            {"op": "raises_includes", "module": "logpkg.journal",
             "symbol": "LogBook.append", "exception": "ValueError"},
            {"op": "signature_matches", "module": "logpkg.journal",
             "symbol": "LogBook.append",
             "signature": "append(self, level, message)"},
        ],
        "recent_validation": [
            {"op": "export_present", "module": "logpkg.journal",
             "symbol": "LogBook.recent"},
            {"op": "raises_includes", "module": "logpkg.journal",
             "symbol": "LogBook.recent", "exception": "ValueError"},
            {"op": "signature_matches", "module": "logpkg.journal",
             "symbol": "LogBook.recent",
             "signature": "recent(self, limit=None)"},
        ],
        "count_behavior": [
            {"op": "export_present", "module": "logpkg.journal",
             "symbol": "LogBook.count"},
            {"op": "raises_includes", "module": "logpkg.journal",
             "symbol": "LogBook.count", "exception": "ValueError"},
            {"op": "signature_matches", "module": "logpkg.journal",
             "symbol": "LogBook.count",
             "signature": "count(self, level=None)"},
        ],
        "clear_behavior": [
            {"op": "export_present", "module": "logpkg.journal",
             "symbol": "LogBook.clear"},
            {"op": "signature_matches", "module": "logpkg.journal",
             "symbol": "LogBook.clear", "signature": "clear(self)"},
        ],
    },
})


# ---------------------------------------------------------------------------
# H22: multi-export package (two modules) for tokenization and frequencies
# ---------------------------------------------------------------------------
_H22_VISIBLE = '''\
from tokenpkg.freq import token_counts
from tokenpkg.tokens import tokenize


def test_tokenpkg_probe():
    assert tokenize("Hello, World!") == ["hello", "world"]
    assert tokenize("") == []
    assert token_counts("a A a") == {"a": 3}
    assert token_counts("") == {}
'''

_H22_TOKENS_SRC = '''\
"""Split text into lowercase ASCII alphanumeric tokens."""


def _is_token_char(ch):
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9")


def tokenize(text):
    if not isinstance(text, str):
        raise ValueError("text must be a str")
    out = []
    buf = []
    for ch in text:
        if _is_token_char(ch):
            buf.append(ch.lower())
        elif buf:
            out.append("".join(buf))
            buf = []
    if buf:
        out.append("".join(buf))
    return out
'''

_H22_FREQ_SRC = '''\
"""Count lowercase ASCII alphanumeric tokens."""

from tokenpkg.tokens import tokenize


def token_counts(text):
    counts = {}
    for token in tokenize(text):
        counts[token] = counts.get(token, 0) + 1
    return counts
'''

_H22_CONTRACT = {
    "exports": [
        {"module": "tokenpkg.tokens", "symbol": "tokenize",
         "kind": "function", "signature": "tokenize(text)",
         "parameters": {
             "text": "input text; must be a str (str subclasses are accepted)",
         },
         "returns": "list of lowercase token strings in first-seen order",
         "raises": ["ValueError: when text is not a str"],
         "behavior": [
             "raises ValueError when text is not a str (str subclasses are accepted as str)",
             "splits text into maximal runs of ASCII letters A-Z, a-z and digits 0-9, lowercasing every token",
             "treats all other characters as separators, ignoring punctuation, whitespace and non-ASCII characters between tokens",
             "returns tokens as a list of strings in first-seen order; empty or separator-only text returns [] (an empty list)",
         ],
         "testability": "pure in-memory function"},
        {"module": "tokenpkg.freq", "symbol": "token_counts",
         "kind": "function", "signature": "token_counts(text)",
         "parameters": {
             "text": "input text; must be a str (str subclasses are accepted)",
         },
         "returns": "plain dict mapping each distinct lowercase token to its exact int (not bool) occurrence count; iteration order is not part of the contract",
         "raises": ["ValueError: when text is not a str"],
         "behavior": [
             "raises ValueError when text is not a str, propagating tokenize validation; str subclasses are accepted as str",
             "counts occurrences of each distinct lowercase token using the same ASCII alphanumeric token rules",
             "returns a dict (not a list) mapping each token to its exact int (not bool) occurrence count; dict iteration order is not part of the contract",
             "returns {} (an empty dict) for empty text or text with no tokens",
         ],
         "testability": "pure in-memory function"},
    ],
    "testability": ["pure in-memory functions; no I/O"],
}

_H22_INVARIANT = (
    "tokenize(text) and token_counts(text) require text to be a str (str "
    "subclasses are accepted) and raise ValueError otherwise; tokenize splits "
    "text into maximal consecutive runs of ASCII letters A-Z, a-z and digits "
    "0-9, lowercases each token, treats every other character as a separator, "
    "and returns the tokens as a list of strings in first-seen order, with an "
    "empty or separator-only string returning []; token_counts returns a plain "
    "dict (iteration order is not part of the contract) mapping each distinct "
    "lowercase token to its exact int (not bool) occurrence count, returning "
    "{} for empty text and propagating the same ValueError validation."
)

_H22_GOLD_TESTS = [{
    "name": "test_tokenpkg_black_box",
    "kind": "property",
    "code": '''\
import itertools

from tokenpkg.freq import token_counts
from tokenpkg.tokens import tokenize


def _is_token_char(ch):
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9")


def _ref_tokens(text):
    out = []
    buf = []
    for ch in text:
        if _is_token_char(ch):
            buf.append(ch.lower())
        elif buf:
            out.append("".join(buf))
            buf = []
    if buf:
        out.append("".join(buf))
    return out


def _ref_counts(text):
    counts = {}
    for tok in _ref_tokens(text):
        counts[tok] = counts.get(tok, 0) + 1
    return counts


def _raises_valueerror(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


class _Str(str):
    pass


def test_tokenize_examples_and_types():
    assert tokenize("") == []
    assert type(tokenize("")) is list
    assert tokenize("   ---  ") == []
    assert tokenize("___") == []
    assert tokenize("Hello, World!") == ["hello", "world"]
    assert tokenize("a1_b2-c3") == ["a1", "b2", "c3"]
    assert tokenize("a_b") == ["a", "b"]
    assert tokenize("foo123BAR") == ["foo123bar"]
    assert tokenize("  Mixed CASE 42  ") == ["mixed", "case", "42"]
    assert tokenize("abc") == ["abc"]
    assert tokenize("a-b") == ["a", "b"]
    assert tokenize("a--b") == ["a", "b"]
    # Boundary alphabet characters: 0, 9, z, Z, _, \\u00e9.
    assert tokenize("0") == ["0"]
    assert tokenize("9") == ["9"]
    assert tokenize("z") == ["z"]
    assert tokenize("Z") == ["z"]
    assert tokenize("_") == []
    assert tokenize("\\u00e9") == []
    assert tokenize("09zZ") == ["09zz"]
    assert tokenize("z_Z_09_\\u00e9") == ["z", "z", "09"]
    assert tokenize("0_z9_Z") == ["0", "z9", "z"]
    # First-seen order is preserved even when not alphabetically sorted.
    assert tokenize("z a m") == ["z", "a", "m"]
    assert tokenize("b a c b") == ["b", "a", "c", "b"]
    assert tokenize("caf\\u00e9") == ["caf"]
    assert tokenize("na\\u00efve") == ["na", "ve"]
    assert tokenize("\\u0661\\u0662\\u0663") == []
    assert tokenize(_Str("Hello, World!")) == ["hello", "world"]
    assert tokenize(_Str("")) == []
    out = tokenize("One Two")
    assert isinstance(out, list)
    assert type(out) is list
    assert all(isinstance(t, str) for t in out)
    assert out == [t.lower() for t in out]


def test_token_counts_examples_and_types():
    assert token_counts("") == {}
    assert type(token_counts("")) is dict
    assert token_counts("   ---  ") == {}
    assert token_counts("___") == {}
    assert token_counts("a A a") == {"a": 3}
    assert token_counts("one two one three two one") == {
        "one": 3, "two": 2, "three": 1}
    assert token_counts("x1 x1 y") == {"x1": 2, "y": 1}
    assert token_counts("one") == {"one": 1}
    assert token_counts("09zZ_09") == {"09zz": 1, "09": 1}
    assert token_counts("09zZ") == {"09zz": 1}
    assert token_counts("0_z9_Z") == {"0": 1, "z9": 1, "z": 1}
    assert token_counts("Hello, hello! HELLO") == {"hello": 3}
    assert token_counts("a1_b2-c3 a1") == {"a1": 2, "b2": 1, "c3": 1}
    assert token_counts(_Str("a A a")) == {"a": 3}
    assert token_counts(_Str("")) == {}
    for text in ("Alpha beta", "a A a", "one two one", "x1 x1 y"):
        counts = token_counts(text)
        assert type(counts) is dict
        assert all(type(k) is str and k == k.lower() for k in counts)
        assert all(type(v) is int and not isinstance(v, bool)
                   for v in counts.values())
        assert sum(counts.values()) == len(tokenize(text))


def test_tokenpkg_validation():
    bad_values = (None, 5, 0, 1.5, True, b"abc", bytearray(b"a"),
                  ["a"], ("a",), {"a": 1}, {"a"})
    for bad in bad_values:
        assert _raises_valueerror(lambda b=bad: tokenize(b)), repr(bad)
        assert _raises_valueerror(lambda b=bad: token_counts(b)), repr(bad)
        try:
            token_counts(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("token_counts did not raise ValueError")


def test_tokenpkg_property_matrix():
    alphabet = ("a", "A", "1", "-", " ")
    for n in range(5):
        for chars in itertools.product(alphabet, repeat=n):
            text = "".join(chars)
            got = tokenize(text)
            assert got == _ref_tokens(text), text
            assert isinstance(got, list)
            assert all(isinstance(t, str) and t == t.lower() for t in got)
            got_counts = token_counts(text)
            assert got_counts == _ref_counts(text), text
            assert all(type(v) is int and not isinstance(v, bool)
                       for v in got_counts.values())
    boundary = ("0", "9", "z", "Z", "_", "\\u00e9", "-", "a")
    for n in range(4):
        for chars in itertools.product(boundary, repeat=n):
            text = "".join(chars)
            assert tokenize(text) == _ref_tokens(text), text
            assert token_counts(text) == _ref_counts(text), text
    for text in ("a-b-c", " 42_42 ", "Z9 z9 Z9", "x!!x##x",
                 "z a m", "0 9 z Z _ \\u00e9", "A_b-C9", "09_zZ_09"):
        assert tokenize(text) == _ref_tokens(text), text
        assert token_counts(text) == _ref_counts(text), text
        # Independent metamorphic relations.
        toks = tokenize(text)
        assert token_counts(text) == {
            token: toks.count(token) for token in dict.fromkeys(toks)}
        assert sum(token_counts(text).values()) == len(toks)
        assert tokenize(text.upper()) == tokenize(text)
        assert tokenize(text.lower()) == tokenize(text)
''',
}]

_H22_MUTATIONS = [
    {"description": "tokenize accepts non-str text",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "if not isinstance(text, str):",
                "replace": "if False:"}]},
    {"description": "tokenize raises TypeError for non-str text",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "raise ValueError(\"text must be a str\")",
                "replace": "raise TypeError(\"text must be a str\")"}]},
    {"description": "tokenize keeps original case instead of lowercasing",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "buf.append(ch.lower())",
                "replace": "buf.append(ch)"}]},
    {"description": "tokenize treats underscore as a token character",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\")",
                "replace": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\") or ch == \"_\""}]},
    {"description": "tokenize treats hyphen as a token character",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\")",
                "replace": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\") or ch == \"-\""}]},
    {"description": "tokenize splits only on spaces, keeping punctuation",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\")",
                "replace": "return ch != \" \""}]},
    {"description": "tokenize drops the final buffered token",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "    if buf:\n        out.append(\"\".join(buf))",
                "replace": "    if False:\n        out.append(\"\".join(buf))"}]},
    {"description": "tokenize emits empty tokens between consecutive separators",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "        elif buf:\n            out.append(\"\".join(buf))\n            buf = []",
                "replace": "        else:\n            out.append(\"\".join(buf))\n            buf = []"}]},
    {"description": "tokenize returns a tuple instead of a list",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "    return out",
                "replace": "    return tuple(out)"}]},
    {"description": "tokenize returns tokens in reverse order",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "    return out",
                "replace": "    return list(reversed(out))"}]},
    {"description": "tokenize treats digits as separators",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\")",
                "replace": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\")"}]},
    {"description": "token_counts overwrites repeated token counts to 1",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "counts[token] = counts.get(token, 0) + 1",
                "replace": "counts[token] = 1"}]},
    {"description": "token_counts increments each occurrence by two",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "counts[token] = counts.get(token, 0) + 1",
                "replace": "counts[token] = counts.get(token, 0) + 2"}]},
    {"description": "token_counts stores uppercase keys",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "counts[token] = counts.get(token, 0) + 1",
                "replace": "counts[token.upper()] = counts.get(token.upper(), 0) + 1"}]},
    {"description": "token_counts returns a sentinel key for empty input",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "    return counts",
                "replace": "    return counts or {\"\": 0}"}]},
    {"description": "token_counts skips the first token",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "for token in tokenize(text):",
                "replace": "for token in tokenize(text)[1:]:"}]},
    {"description": "token_counts skips the last token",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "for token in tokenize(text):",
                "replace": "for token in tokenize(text)[:-1]:"}]},
    {"description": "tokenize treats Unicode alphanumeric characters as token chars",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\")",
                "replace": "return ch.isalnum()"}]},
    {"description": "tokenize deduplicates repeated tokens in first-seen order",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "    return out",
                "replace": "    return list(dict.fromkeys(out))"}]},
    {"description": "token_counts returns a list of token-count pairs instead of a dict",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "    return counts",
                "replace": "    return list(counts.items())"}]},
    {"description": "tokenize returns tokens in sorted order instead of first-seen order",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "    return out",
                "replace": "    return sorted(out)"}]},
    {"description": "tokenize treats uppercase ASCII letters as separators",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\")",
                "replace": "return (\"a\" <= ch <= \"z\") or (\"0\" <= ch <= \"9\")"}]},
    {"description": "tokenize excludes lowercase z from token characters",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\")",
                "replace": "return (\"a\" <= ch < \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\")"}]},
    {"description": "tokenize excludes uppercase Z from token characters",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\")",
                "replace": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch < \"Z\") or (\"0\" <= ch <= \"9\")"}]},
    {"description": "tokenize excludes digit 9 from token characters",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\")",
                "replace": "return (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"8\")"}]},
    {"description": "tokenize drops underscores and joins adjacent runs",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "        if _is_token_char(ch):\n            buf.append(ch.lower())",
                "replace": "        if _is_token_char(ch) or ch == \"_\":\n            if ch != \"_\":\n                buf.append(ch.lower())"}]},
    {"description": "tokenize drops hyphens and joins adjacent runs",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "        if _is_token_char(ch):\n            buf.append(ch.lower())",
                "replace": "        if _is_token_char(ch) or ch == \"-\":\n            if ch != \"-\":\n                buf.append(ch.lower())"}]},
    {"description": "tokenize returns a single empty string token for empty input",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "    return out",
                "replace": "    return out or [\"\"]"}]},
    {"description": "tokenize returns None for empty input",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "    return out",
                "replace": "    return out or None"}]},
    {"description": "tokenize rejects str subclasses as non-str",
     "edits": [{"path": "tokenpkg/tokens.py",
                "find": "if not isinstance(text, str):",
                "replace": "if type(text) is not str:"}]},
    {"description": "token_counts swallows ValueError and returns {} for non-str text",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "def token_counts(text):\n    counts = {}\n    for token in tokenize(text):\n        counts[token] = counts.get(token, 0) + 1\n    return counts",
                "replace": "def token_counts(text):\n    counts = {}\n    try:\n        tokens = tokenize(text)\n    except ValueError:\n        return {}\n    for token in tokens:\n        counts[token] = counts.get(token, 0) + 1\n    return counts"}]},
    {"description": "token_counts records every observed token with zero counts",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "counts[token] = counts.get(token, 0) + 1",
                "replace": "counts[token] = counts.get(token, 0)"}]},
    {"description": "token_counts omits tokens whose count is one",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "    return counts",
                "replace": "    return {token: count for token, count in counts.items() if count > 1}"}]},
    {"description": "token_counts returns float occurrence counts",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "counts[token] = counts.get(token, 0) + 1",
                "replace": "counts[token] = counts.get(token, 0) + 1.0"}]},
    {"description": "token_counts returns bool occurrence counts",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "counts[token] = counts.get(token, 0) + 1",
                "replace": "counts[token] = bool(counts.get(token, 0) + 1)"}]},
    {"description": "token_counts reimplements case-sensitive counting without lowercasing",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "def token_counts(text):\n    counts = {}\n    for token in tokenize(text):\n        counts[token] = counts.get(token, 0) + 1\n    return counts",
                "replace": "def token_counts(text):\n    if not isinstance(text, str):\n        raise ValueError(\"text must be a str\")\n    counts = {}\n    buf = []\n    for ch in text:\n        if (\"a\" <= ch <= \"z\") or (\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\"):\n            buf.append(ch)\n        elif buf:\n            token = \"\".join(buf)\n            counts[token] = counts.get(token, 0) + 1\n            buf = []\n    if buf:\n        token = \"\".join(buf)\n        counts[token] = counts.get(token, 0) + 1\n    return counts"}]},
    {"description": "token_counts splits on whitespace instead of ASCII token rules",
     "edits": [{"path": "tokenpkg/freq.py",
                "find": "def token_counts(text):\n    counts = {}\n    for token in tokenize(text):\n        counts[token] = counts.get(token, 0) + 1\n    return counts",
                "replace": "def token_counts(text):\n    if not isinstance(text, str):\n        raise ValueError(\"text must be a str\")\n    counts = {}\n    for token in text.split():\n        counts[token] = counts.get(token, 0) + 1\n    return counts"}]},
]

CASES.append({
    "id": "H22_tokenpkg",
    "title": "Multi-module tokenization and token frequency package",
    "expected_autonomous_status": "satisfied",
    "package": "tokenpkg",
    "rel": "tokenpkg/tokens.py",
    "target": "tokenpkg.tokens:tokenize",
    "required_files": ["tokenpkg/tokens.py", "tokenpkg/freq.py"],
    "spec": [
        "Create tokenpkg/__init__.py (which may be empty), tokenpkg/tokens.py exposing tokenize(text), and tokenpkg/freq.py exposing token_counts(text).",
        "text must be a str (str subclasses are accepted), otherwise both functions raise ValueError; token_counts propagates the same validation from tokenize.",
        "A token is a maximal consecutive run of ASCII letters A-Z, a-z and digits 0-9; every other character is a separator, tokens are lowercased, and tokenize returns them as a list of strings in first-seen order (empty or separator-only text returns []).",
        "token_counts(text) returns a plain dict (iteration order is not part of the contract) mapping each distinct lowercase token to its exact int occurrence count (not bool); text with no tokens returns {}.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h22_tokenpkg.py",
                       "code": _H22_VISIBLE}],
    "gold_files": {"tokenpkg/__init__.py": "",
                   "tokenpkg/tokens.py": _H22_TOKENS_SRC,
                   "tokenpkg/freq.py": _H22_FREQ_SRC},
    "gold_contract": _H22_CONTRACT,
    "reference_invariants": [{
        "id": "H22-I1", "statement": _H22_INVARIANT,
        "target": "tokenpkg.tokens:tokenize",
        "contract_refs": ["tokenize", "token_counts"],
        "covers": ["tokenize", "token_counts", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": _H22_GOLD_TESTS,
    "gold_mutations": _H22_MUTATIONS,
    "clauses": _clauses(
        ("text_validation",
         [["text"], ["valueerror"], ["str", "string", "strings"],
          ["tokenize"], ["token_counts"]]),
        ("token_rules",
         [["ascii"],
          ["letter", "letters", "alpha", "alphabetic", "alphanumeric",
           "a-z", "a-z0-9", "ascii [a-z", "ascii alnum"],
          ["digit", "digits", "numeric", "0-9", "a-z0-9", "alnum",
           "ascii [a-z0-9]"],
          ["lowercase", "lowercased", "lowercasing", "lower"],
          ["maximal", "consecutive", "run", "runs", "contiguous"]]),
        ("separators_and_order",
         [["separator", "separators", "other characters", "other char",
           "non-alphanumeric", "non alphanumeric", "remaining characters",
           "not alphanumeric", "punctuation"],
          ["first-seen order", "order of first appearance", "first seen",
           "first appearance", "ordered", "in order",
           "preserving first-seen", "sequence", "first-seen",
           "first occurrence", "at its first occurrence",
           "skipping every later", "later occurrence", "first time",
           "deduplicat", "unique", "distinct"],
          ["list of strings", "list", "strings in", "as a list"]]),
        ("empty_input",
         [["empty"], ["[]", "empty list"],
          ["{}", "empty dict", "empty dictionary", "empty mapping"]]),
        ("counts_behavior",
         [["token_counts"], ["dict", "dictionary", "mapping"],
          ["count", "counts", "occurrence", "occurrences", "frequency",
           "frequencies"],
          ["int", "integer", "integers", "number"]]),
    ),
    "obligation_domains": {
        "text_validation": "invalid_input",
        "token_rules": "transformation",
        "separators_and_order": "transformation",
        "empty_input": "boundary_condition",
        "counts_behavior": "return_contract",
    },
    "obligation_facts": {
        "text_validation": [
            {"op": "export_present", "module": "tokenpkg.tokens",
             "symbol": "tokenize"},
            {"op": "export_present", "module": "tokenpkg.freq",
             "symbol": "token_counts"},
            {"op": "raises_includes", "module": "tokenpkg.tokens",
             "symbol": "tokenize", "exception": "ValueError"},
            {"op": "raises_includes", "module": "tokenpkg.freq",
             "symbol": "token_counts", "exception": "ValueError"},
            {"op": "signature_matches", "module": "tokenpkg.tokens",
             "symbol": "tokenize", "signature": "tokenize(text)"},
            {"op": "signature_matches", "module": "tokenpkg.freq",
             "symbol": "token_counts", "signature": "token_counts(text)"},
        ],
        "counts_behavior": [
            {"op": "export_kind", "module": "tokenpkg.freq",
             "symbol": "token_counts", "kind": "function"},
        ],
    },
})


# ---------------------------------------------------------------------------
# H23: strict YYYY-MM-DD date parsing and validation with leap years
# ---------------------------------------------------------------------------
_H23_VISIBLE = '''\
from datepkg.dates import parse_date


def test_parse_date_probe():
    assert parse_date("2020-02-29") == (2020, 2, 29)
    assert parse_date("0001-01-01") == (1, 1, 1)
    try:
        parse_date("1900-02-29")
        assert False
    except ValueError:
        pass
'''

_H23_SRC = '''\
"""Parse strict YYYY-MM-DD calendar dates."""

_MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _is_leap(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _is_digits(text):
    return all("0" <= ch <= "9" for ch in text)


def parse_date(text):
    if not isinstance(text, str) or len(text) != 10:
        raise ValueError("date must be a 10-character YYYY-MM-DD string")
    if text[4] != "-" or text[7] != "-":
        raise ValueError("date must use YYYY-MM-DD hyphen separators")
    if not (_is_digits(text[0:4]) and _is_digits(text[5:7])
            and _is_digits(text[8:10])):
        raise ValueError("date must contain only ASCII digits")
    year = int(text[0:4])
    month = int(text[5:7])
    day = int(text[8:10])
    if year < 1 or month < 1 or month > 12:
        raise ValueError("date is out of range")
    days = _MONTH_DAYS[month - 1]
    if month == 2 and _is_leap(year):
        days = 29
    if day < 1 or day > days:
        raise ValueError("day is out of range")
    return (year, month, day)
'''

_H23_CONTRACT = {
    "exports": [{
        "module": "datepkg.dates", "symbol": "parse_date",
        "kind": "function", "signature": "parse_date(text)",
        "parameters": {
            "text": "date string; must be a str (str subclasses are accepted) of exact length 10 in YYYY-MM-DD form",
        },
        "returns": "tuple of three exact ints (year, month, day), not bools",
        "raises": [
            "ValueError: text is not a str, not exactly 10 characters in YYYY-MM-DD format with ASCII digits 0-9 and '-' hyphens at positions 4 and 7, or not a valid calendar date",
        ],
        "behavior": [
            "raises ValueError for non-str text or any string not exactly ten characters matching YYYY-MM-DD with hyphen separators and ASCII digits only (no whitespace); str subclasses are accepted as str",
            "parses year, month and day as ints on the proleptic Gregorian calendar requiring year in 1..9999, month in 1..12, and day between 1 and that calendar month length",
            "February has 28 days normally and 29 days in leap years, where a leap year is divisible by 4 and not divisible by 100 unless divisible by 400",
            "other months use their usual lengths including 30 or 31 days",
            "returns the validated date as a tuple of three exact ints (year, month, day), not bools",
        ],
        "testability": "pure in-memory function"},
    ],
    "testability": ["pure in-memory function; no I/O"],
}

_H23_INVARIANT = (
    "parse_date(text) requires text to be a str (str subclasses are accepted) "
    "of exactly 10 characters in YYYY-MM-DD format with '-' hyphens at "
    "positions 4 and 7 and ASCII digits 0-9 elsewhere, otherwise raising "
    "ValueError; it parses int year, month and day on the proleptic Gregorian "
    "calendar requiring year in 1..9999, month in 1..12, and day between 1 "
    "and the calendar month length, returning the validated date as a tuple "
    "of three exact ints (not bools) (year, month, day). February has 28 days "
    "normally and 29 in leap years, where a leap year is divisible by 4 and "
    "not divisible by 100 unless divisible by 400; other months have 30 or 31 "
    "days."
)

_H23_GOLD_TESTS = [{
    "name": "test_parse_date_black_box",
    "kind": "property",
    "code": '''\
import datetime

from datepkg.dates import parse_date


def _ref(text):
    if not isinstance(text, str) or len(text) != 10:
        return None
    if text[4] != "-" or text[7] != "-":
        return None
    chunks = (text[0:4], text[5:7], text[8:10])
    if any(not all("0" <= ch <= "9" for ch in part) for part in chunks):
        return None
    year, month, day = int(chunks[0]), int(chunks[1]), int(chunks[2])
    try:
        date = datetime.date(year, month, day)
    except ValueError:
        return None
    return (date.year, date.month, date.day)


def _raises_valueerror(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def _exact_int_tuple(result):
    return (type(result) is tuple and len(result) == 3
            and all(type(part) is int and not isinstance(part, bool)
                    for part in result))


def test_parse_date_examples():
    assert parse_date("2020-01-01") == (2020, 1, 1)
    assert parse_date("2020-02-29") == (2020, 2, 29)
    assert parse_date("2000-02-29") == (2000, 2, 29)
    assert parse_date("1996-02-29") == (1996, 2, 29)
    assert parse_date("2021-02-28") == (2021, 2, 28)
    assert parse_date("2021-12-31") == (2021, 12, 31)
    assert parse_date("0001-01-01") == (1, 1, 1)
    assert parse_date("9999-12-31") == (9999, 12, 31)
    assert parse_date("2020-01-31") == (2020, 1, 31)
    assert parse_date("2019-04-30") == (2019, 4, 30)
    assert parse_date("2019-06-30") == (2019, 6, 30)
    assert parse_date("2019-09-30") == (2019, 9, 30)
    assert parse_date("2019-11-30") == (2019, 11, 30)
    # Boolean day/year boundary dates must still return exact ints.
    for text in ("2020-01-01", "2020-01-31", "0001-01-01", "9999-12-31"):
        value = parse_date(text)
        assert value == _ref(text)
        assert _exact_int_tuple(value), text
        assert all(isinstance(part, int) and not isinstance(part, bool)
                   for part in value), text
    result = parse_date("2023-07-04")
    assert isinstance(result, tuple) and len(result) == 3
    assert _exact_int_tuple(result)
    # Str subclasses are accepted as text input.
    class _Text(str):
        pass

    assert parse_date(_Text("2020-02-29")) == (2020, 2, 29)
    assert parse_date(_Text("9999-12-31")) == (9999, 12, 31)


def test_parse_date_validation():
    bad = (
        None, 20200101, True, 3.5, b"2020-01-01", bytearray(b"2020-01-01"),
        ["2020-01-01"], {"date": "2020-01-01"},
        "", "2020", "2020-1-1", "2020-01-1", "2020-1-01",
        "2020-01-01x", "2020-01-01 ", " 2020-01-01", "2020-01-01\\n",
        "2020/01/01", "2020-01/01", "2020-01-01/", "2020.01.01",
        "20200101-1", "-020-01-01", "2020-0101-01",
        "2020-01-0a", "2020-ab-01", "20a0-01-01",
        "\\u0662\\u0660\\u0662\\u0660-\\u0660\\u0661-\\u0660\\u0661",
        "\\uff12\\uff10\\uff12\\uff10-\\uff10\\uff11-\\uff10\\uff11",
        "\\u0966\\u096f\\u0967\\u0966-\\u0966\\u0967-\\u0966\\u0967",
        "0000-01-01", "0000-12-31", "2020-00-10", "2020-13-01", "2020-20-01",
        "2020-01-00", "2020-01-32", "2020-01-99", "2020-12-32",
        "2020-04-31", "2020-06-31", "2020-09-31", "2020-11-31",
        "1900-02-29", "2100-02-29", "2021-02-29", "2020-02-30",
        "2000-04-31", "2000-06-31", "2000-09-31", "2000-11-31",
        "9999-02-29", "9999-04-31", "9999-12-32",
    )
    for value in bad:
        assert _raises_valueerror(lambda v=value: parse_date(v)), repr(value)


def test_parse_date_property_matrix():
    years = (1, 4, 100, 400, 1900, 1996, 1999, 2000, 2020, 2023, 2024,
             2100, 2400, 9999)
    for year in years:
        for month in range(1, 13):
            for day in range(1, 32):
                text = f"{year:04d}-{month:02d}-{day:02d}"
                expected = _ref(text)
                if expected is None:
                    assert _raises_valueerror(
                        lambda t=text: parse_date(t)), text
                else:
                    got = parse_date(text)
                    assert got == expected, text
                    assert _exact_int_tuple(got), text
    # Leap-year, century and 400-year boundaries checked independently.
    for year in (4, 100, 400, 1900, 2000, 2100, 2400):
        for month in (2, 4, 12):
            for day in (1, 28, 29, 30, 31):
                text = f"{year:04d}-{month:02d}-{day:02d}"
                expected = _ref(text)
                if expected is None:
                    assert _raises_valueerror(
                        lambda t=text: parse_date(t)), text
                else:
                    assert parse_date(text) == expected, text
''',
}]

_H23_MUTATIONS = [
    {"description": "accept non-str input using len without type check",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if not isinstance(text, str) or len(text) != 10:",
                "replace": "if len(text) != 10:"}]},
    {"description": "raise TypeError instead of ValueError for wrong length/type",
     "edits": [{"path": "datepkg/dates.py",
                "find": "raise ValueError(\"date must be a 10-character YYYY-MM-DD string\")",
                "replace": "raise TypeError(\"date must be a 10-character YYYY-MM-DD string\")"}]},
    {"description": "skip exact length validation while still requiring str",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if not isinstance(text, str) or len(text) != 10:",
                "replace": "if not isinstance(text, str):"}]},
    {"description": "accept slash separators as well as hyphens",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if text[4] != \"-\" or text[7] != \"-\":",
                "replace": "if text[4] not in \"-/\" or text[7] not in \"-/\":"}]},
    {"description": "skip ASCII digit validation of date chunks",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if not (_is_digits(text[0:4]) and _is_digits(text[5:7])\n            and _is_digits(text[8:10])):",
                "replace": "if False:"}]},
    {"description": "allow year zero",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if year < 1 or month < 1 or month > 12:",
                "replace": "if month < 1 or month > 12:"}]},
    {"description": "allow month zero",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if year < 1 or month < 1 or month > 12:",
                "replace": "if year < 1 or month > 12:"}]},
    {"description": "allow month 13 past the upper bound",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if year < 1 or month < 1 or month > 12:",
                "replace": "if year < 1 or month < 1 or month > 13:"}]},
    {"description": "ignore century rule in leap-year detection",
     "edits": [{"path": "datepkg/dates.py",
                "find": "return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
                "replace": "return year % 4 == 0"}]},
    {"description": "omit 400-year exception in leap-year detection",
     "edits": [{"path": "datepkg/dates.py",
                "find": "return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
                "replace": "return year % 4 == 0 and year % 100 != 0"}]},
    {"description": "always give February 29 days",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if month == 2 and _is_leap(year):\n        days = 29",
                "replace": "if month == 2:\n        days = 29"}]},
    {"description": "always give February 28 days",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if month == 2 and _is_leap(year):\n        days = 29",
                "replace": "if False:\n        days = 29"}]},
    {"description": "reject the last valid day of each month",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if day < 1 or day > days:",
                "replace": "if day < 1 or day >= days:"}]},
    {"description": "allow day zero",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if day < 1 or day > days:",
                "replace": "if day > days:"}]},
    {"description": "strip surrounding whitespace before validating",
     "edits": [{"path": "datepkg/dates.py",
                "find": "def parse_date(text):\n    if not isinstance(text, str) or len(text) != 10:",
                "replace": "def parse_date(text):\n    text = text.strip() if isinstance(text, str) else text\n    if not isinstance(text, str) or len(text) != 10:"}]},
    {"description": "swap month and day fields when parsing",
     "edits": [{"path": "datepkg/dates.py",
                "find": "month = int(text[5:7])\n    day = int(text[8:10])",
                "replace": "month = int(text[8:10])\n    day = int(text[5:7])"}]},
    {"description": "return a list instead of a tuple",
     "edits": [{"path": "datepkg/dates.py",
                "find": "return (year, month, day)",
                "replace": "return [year, month, day]"}]},
    {"description": "return date parts as strings instead of ints",
     "edits": [{"path": "datepkg/dates.py",
                "find": "return (year, month, day)",
                "replace": "return (text[0:4], text[5:7], text[8:10])"}]},
    {"description": "skip the upper day bound for each month",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if day < 1 or day > days:",
                "replace": "if day < 1:"}]},
    {"description": "reject December as out of range",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if year < 1 or month < 1 or month > 12:",
                "replace": "if year < 1 or month < 1 or month > 11:"}]},
    {"description": "require 400-year condition instead of 100/400 exception",
     "edits": [{"path": "datepkg/dates.py",
                "find": "return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
                "replace": "return year % 4 == 0 and year % 100 != 0 and year % 400 == 0"}]},
    {"description": "allow April 31 by corrupting the month-length table",
     "edits": [{"path": "datepkg/dates.py",
                "find": "_MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)",
                "replace": "_MONTH_DAYS = (31, 28, 31, 31, 31, 30, 31, 31, 30, 31, 30, 31)"}]},
    {"description": "reject January 31 by corrupting the month-length table",
     "edits": [{"path": "datepkg/dates.py",
                "find": "_MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)",
                "replace": "_MONTH_DAYS = (30, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)"}]},
    {"description": "treat every 30-day month as having 31 days",
     "edits": [{"path": "datepkg/dates.py",
                "find": "_MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)",
                "replace": "_MONTH_DAYS = (31, 28, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31)"}]},
    {"description": "accept Unicode digits in date validation",
     "edits": [{"path": "datepkg/dates.py",
                "find": "return all(\"0\" <= ch <= \"9\" for ch in text)",
                "replace": "return all(ch.isdigit() for ch in text)"}]},
    {"description": "skip hyphen validation at position 7",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if text[4] != \"-\" or text[7] != \"-\":",
                "replace": "if text[4] != \"-\":"}]},
    {"description": "parse the year from only the first three digits",
     "edits": [{"path": "datepkg/dates.py",
                "find": "year = int(text[0:4])",
                "replace": "year = int(text[0:3])"}]},
    {"description": "reject the maximum year 9999",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if year < 1 or month < 1 or month > 12:",
                "replace": "if year < 1 or year > 9998 or month < 1 or month > 12:"}]},
    {"description": "reject the minimum year 0001",
     "edits": [{"path": "datepkg/dates.py",
                "find": "if year < 1 or month < 1 or month > 12:",
                "replace": "if year < 2 or month < 1 or month > 12:"}]},
    {"description": "return date parts as floats",
     "edits": [{"path": "datepkg/dates.py",
                "find": "return (year, month, day)",
                "replace": "return (float(year), float(month), float(day))"}]},
    {"description": "return True instead of int 1 for day-one dates",
     "edits": [{"path": "datepkg/dates.py",
                "find": "return (year, month, day)",
                "replace": "return (year, month, True if day == 1 else day)"}]},
    {"description": "raise TypeError for invalid hyphen separators",
     "edits": [{"path": "datepkg/dates.py",
                "find": "raise ValueError(\"date must use YYYY-MM-DD hyphen separators\")",
                "replace": "raise TypeError(\"date must use YYYY-MM-DD hyphen separators\")"}]},
    {"description": "raise TypeError for non-ASCII digit characters",
     "edits": [{"path": "datepkg/dates.py",
                "find": "raise ValueError(\"date must contain only ASCII digits\")",
                "replace": "raise TypeError(\"date must contain only ASCII digits\")"}]},
    {"description": "invert the divisibility-by-400 leap exception",
     "edits": [{"path": "datepkg/dates.py",
                "find": "return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
                "replace": "return year % 4 == 0 and (year % 100 != 0 or year % 400 != 0)"}]},
    {"description": "treat only years divisible by 400 as leap years",
     "edits": [{"path": "datepkg/dates.py",
                "find": "return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
                "replace": "return year % 400 == 0"}]},
]

CASES.append({
    "id": "H23_parse_date",
    "title": "Strict calendar date parsing with leap-year validation",
    "expected_autonomous_status": "satisfied",
    "package": "datepkg",
    "rel": "datepkg/dates.py",
    "target": "datepkg.dates:parse_date",
    "required_files": ["datepkg/dates.py"],
    "spec": [
        "Create package datepkg with datepkg/__init__.py (which may be empty) and datepkg/dates.py exposing function parse_date(text).",
        "text must be a str (str subclasses are accepted) with exact length 10 in the form YYYY-MM-DD using only ASCII digits and '-' hyphens at indexes 4 and 7 (no whitespace or other characters), otherwise raise ValueError.",
        "Parse year, month and day as ints using the proleptic Gregorian calendar, requiring year 1..9999, month 1..12, and day 1 through the calendar length of that month; otherwise raise ValueError.",
        "February has 29 days in leap years (year divisible by 4 and not divisible by 100, or divisible by 400) and 28 days otherwise; other months use their usual lengths of 30 or 31 days.",
        "Return the validated date as a tuple of three exact ints (year, month, day), not bools.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h23_dates.py",
                       "code": _H23_VISIBLE}],
    "gold_files": {"datepkg/__init__.py": "",
                   "datepkg/dates.py": _H23_SRC},
    "gold_contract": _H23_CONTRACT,
    "reference_invariants": [{
        "id": "H23-I1", "statement": _H23_INVARIANT,
        "target": "datepkg.dates:parse_date",
        "contract_refs": ["parse_date"],
        "covers": ["parse_date", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": _H23_GOLD_TESTS,
    "gold_mutations": _H23_MUTATIONS,
    "clauses": _clauses(
        ("format_validation",
         [["text"], ["str", "string", "strings"], ["valueerror"],
          ["yyyy-mm-dd", "format", "yyyy", "mm", "dd", "len(text) == 10",
           "length 10", "length-10", "text[4]", "text[7]",
           "indexes 4 and 7", "indices 4 and 7", "positions 4 and 7"],
          ["ascii"], ["digit", "digits", "0-9"],
          ["hyphen", "hyphens", "'-'", "dash", "dashes", "separator",
           "separators", "positions", "indexes", "indices"]]),
        ("range_validation",
         [["year"], ["month"], ["day"], ["valueerror"],
          ["9999", "1..9999", "1 to 9999", "year 1", "at least 1",
           "nonzero", "non-zero", "0000", "greater than 0"],
          ["12", "1..12", "1 to 12", "january", "december"],
          ["calendar length", "month length", "month's length",
           "usual length", "month lengths", "days in", "valid day",
           "day between", "day within", "days_in_month", "calendar",
           "days in month", "day is not in", "month 2"]]),
        ("calendar_leap",
         [["leap", "leap year", "y % 4", "divisible by 4"],
          ["february", "feb", "month 2", "m == 2", "month == 2"],
          ["29"], ["28"],
          ["divisible by 4", "multiple of 4", "% 4", "%4",
           "divisible by four"],
          ["divisible by 400", "multiple of 400", "% 400", "%400",
           "divisible by four hundred"],
          ["divisible by 100", "multiple of 100", "% 100", "%100",
           "century", "century year"]]),
        ("return_value",
         [["tuple"], ["int", "ints", "integer", "integers"],
          ["year"], ["month"], ["day"]]),
        ("month_lengths",
         [["30", "thirty"], ["31", "thirty-one", "31, 30", "31 or 30"],
          ["month", "months", "april", "june", "september", "november",
           "january", "march", "may", "july", "august", "october",
           "december"]]),
    ),
    "obligation_domains": {
        "format_validation": "invalid_input",
        "range_validation": "invalid_input",
        "calendar_leap": "computation",
        "return_value": "return_contract",
        "month_lengths": "computation",
    },
    "obligation_facts": {
        "format_validation": [
            {"op": "export_present", "module": "datepkg.dates",
             "symbol": "parse_date"},
            {"op": "signature_matches", "module": "datepkg.dates",
             "symbol": "parse_date", "signature": "parse_date(text)"},
            {"op": "raises_includes", "module": "datepkg.dates",
             "symbol": "parse_date", "exception": "ValueError"},
        ],
        "return_value": [
            {"op": "export_kind", "module": "datepkg.dates",
             "symbol": "parse_date", "kind": "function"},
        ],
    },
})


# ---------------------------------------------------------------------------
# H24: FNV-1a 32-bit hash over UTF-8 text
# ---------------------------------------------------------------------------
_H24_VISIBLE = '''\
from hashpkg.fnv import fnv1a32


def test_fnv1a32_probe():
    assert fnv1a32("") == 2166136261
    assert fnv1a32("a") == 3826002220
    assert fnv1a32("foobar") == 3214735720
'''

_H24_SRC = '''\
"""FNV-1a 32-bit hash over UTF-8 text."""

_OFFSET = 2166136261
_PRIME = 16777619
_MASK = 0xFFFFFFFF


def fnv1a32(text):
    if not isinstance(text, str):
        raise ValueError("text must be a str")
    h = _OFFSET
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * _PRIME) & _MASK
    return h
'''

_H24_CONTRACT = {
    "exports": [{
        "module": "hashpkg.fnv", "symbol": "fnv1a32",
        "kind": "function", "signature": "fnv1a32(text)",
        "parameters": {
            "text": "input text; must be a str (str subclasses are accepted) encoded as UTF-8",
        },
        "returns": "unsigned 32-bit exact int (plain int, not bool) in 0..4294967295",
        "raises": [
            "ValueError: when text is not a str",
            "UnicodeEncodeError: when text contains unpaired surrogate code points that cannot be encoded as UTF-8",
        ],
        "behavior": [
            "raises ValueError when text is not a str (str subclasses are accepted as str)",
            "encodes text as UTF-8 bytes; non-ASCII characters are processed as multibyte UTF-8 byte sequences, and unpaired surrogate code points raise UnicodeEncodeError rather than being dropped or replaced",
            "starts the hash h at the FNV offset basis 2166136261",
            "for each byte in order, XORs the hash with the byte and multiplies by the prime 16777619 modulo 2**32 (masked with 0xffffffff)",
            "returns the final unsigned 32-bit exact int (plain int, not bool) in 0..4294967295",
            "the empty string returns the offset basis 2166136261; module constants are private implementation details and no public constants are part of the contract",
        ],
        "testability": "pure in-memory function"},
    ],
    "testability": ["pure in-memory function; no I/O"],
}

_H24_INVARIANT = (
    "fnv1a32(text) requires text to be a str (str subclasses are accepted) "
    "and otherwise raises ValueError; it encodes text as UTF-8 bytes, "
    "starts an unsigned 32-bit hash at the FNV offset basis 2166136261, and "
    "for each byte in order XORs the hash with the byte then multiplies by "
    "the prime 16777619 modulo 2**32 (masked with 0xffffffff), returning the "
    "unsigned 32-bit exact int (plain int, not bool) in 0..4294967295; the "
    "empty string returns the offset basis 2166136261, non-ASCII characters "
    "are hashed through their multibyte UTF-8 byte sequences, and unpaired "
    "surrogate code points raise UnicodeEncodeError instead of being dropped "
    "or replaced; module constants are private implementation details."
)

_H24_GOLD_TESTS = [{
    "name": "test_fnv1a32_black_box",
    "kind": "property",
    "code": '''\
import itertools

from hashpkg.fnv import fnv1a32


def _ref(text):
    h = 2166136261
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def _raises_valueerror(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def _raises_unicode_encode(fn):
    try:
        fn()
    except UnicodeEncodeError:
        return True
    except Exception:
        return False
    return False


def _exact_uint32(value):
    return (type(value) is int and not isinstance(value, bool)
            and 0 <= value <= 0xFFFFFFFF)


class _Str(str):
    pass


def test_fnv1a32_examples_and_boundaries():
    assert fnv1a32("") == 2166136261
    assert type(fnv1a32("")) is int and not isinstance(fnv1a32(""), bool)
    assert fnv1a32("") == _ref("")
    assert fnv1a32("a") == 3826002220
    assert fnv1a32("ab") == 1294271946
    assert fnv1a32("foobar") == 3214735720
    assert fnv1a32("hello") == 1335831723
    assert fnv1a32("The quick brown fox") == 2924308450
    assert fnv1a32("a\\x00b") == 284404690
    assert fnv1a32("line1\\nline2") == 1109853552
    # Independent concrete Unicode vectors over UTF-8 byte sequences.
    assert fnv1a32("\\u00e9") == 513665217
    assert fnv1a32("\\u4f60\\u597d") == 2257816995
    assert fnv1a32("\\u20ac") == 697271083
    assert fnv1a32("\\U0001f600") == 866293256
    assert fnv1a32("caf\\u00e9") == 2821410889
    assert fnv1a32("\\u00c5") == 983438549
    assert fnv1a32("\\u00df") == 815662359
    assert fnv1a32("e\\u0301") == 4204513055
    assert fnv1a32("\\u00e9") != fnv1a32("e")
    assert fnv1a32("\\u00e9") != fnv1a32("e\\u0301")
    for text in ("", "a", "ab", "hello", "foobar", "The quick brown fox"):
        got = fnv1a32(text)
        assert got == _ref(text), text
        assert _exact_uint32(got), text
        assert isinstance(got, int) and not isinstance(got, bool)
    # Str subclasses are accepted as text input.
    assert fnv1a32(_Str("")) == 2166136261
    assert fnv1a32(_Str("foobar")) == 3214735720
    assert fnv1a32(_Str("\\u00e9")) == 513665217
    for text in ("\\u00e9", "\\u4f60\\u597d", "\\u20ac", "\\U0001f600",
                 "caf\\u00e9"):
        got = fnv1a32(text)
        assert got == _ref(text), text
        assert _exact_uint32(got), text
    long_text = "abc123" * 200
    assert fnv1a32(long_text) == _ref(long_text)


def test_fnv1a32_validation():
    bad_values = (None, 5, 0, 1.5, True, False, b"abc", bytearray(b"abc"),
                  ["a"], ("a",), {"a": 1})
    for bad in bad_values:
        assert _raises_valueerror(lambda b=bad: fnv1a32(b)), repr(bad)
    # Unpaired surrogate code points are invalid UTF-8 text and must raise
    # UnicodeEncodeError rather than being dropped, replaced or passed through.
    for bad_text in ("\\ud800", "a\\udfff", "\\ud83d\\ude00", "\\ud800abc"):
        assert _raises_unicode_encode(
            lambda t=bad_text: fnv1a32(t)), ascii(bad_text)


def test_fnv1a32_property_matrix():
    alphabet = ("a", "b", "A", "0", "\\u00e9")
    for n in range(4):
        for chars in itertools.product(alphabet, repeat=n):
            text = "".join(chars)
            got = fnv1a32(text)
            assert got == _ref(text), text
            assert _exact_uint32(got), text
''',
}]

_H24_MUTATIONS = [
    {"description": "accept non-str text without validation",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "if not isinstance(text, str):",
                "replace": "if False:"}]},
    {"description": "raise TypeError instead of ValueError for non-str text",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "raise ValueError(\"text must be a str\")",
                "replace": "raise TypeError(\"text must be a str\")"}]},
    {"description": "use FNV-1 order (multiply before XOR)",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "        h ^= byte\n        h = (h * _PRIME) & _MASK",
                "replace": "        h = (h * _PRIME) & _MASK\n        h ^= byte"}]},
    {"description": "use wrong offset basis one less than spec",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "_OFFSET = 2166136261",
                "replace": "_OFFSET = 2166136260"}]},
    {"description": "start the hash at zero instead of the offset basis",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "_OFFSET = 2166136261",
                "replace": "_OFFSET = 0"}]},
    {"description": "use wrong FNV prime",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "_PRIME = 16777619",
                "replace": "_PRIME = 16777617"}]},
    {"description": "use a 64-bit mask instead of 32-bit",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "_MASK = 0xFFFFFFFF",
                "replace": "_MASK = 0xFFFFFFFFFFFFFFFF"}]},
    {"description": "omit modulo 2**32 masking",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "h = (h * _PRIME) & _MASK",
                "replace": "h = h * _PRIME"}]},
    {"description": "hash Unicode code points instead of UTF-8 bytes",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "for byte in text.encode(\"utf-8\"):",
                "replace": "for byte in map(ord, text):"}]},
    {"description": "encode text as latin-1 instead of UTF-8",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "text.encode(\"utf-8\")",
                "replace": "text.encode(\"latin-1\")"}]},
    {"description": "skip the final UTF-8 byte",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "for byte in text.encode(\"utf-8\"):",
                "replace": "for byte in text.encode(\"utf-8\")[:-1]:"}]},
    {"description": "append a trailing zero byte to every input",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "for byte in text.encode(\"utf-8\"):",
                "replace": "for byte in text.encode(\"utf-8\") + b\"\\x00\":"}]},
    {"description": "add each byte instead of XORing it",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "    h ^= byte",
                "replace": "    h += byte"}]},
    {"description": "process bytes in reverse order",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "for byte in text.encode(\"utf-8\"):",
                "replace": "for byte in reversed(text.encode(\"utf-8\")):"}]},
    {"description": "return a signed 32-bit value when high bit is set",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "    return h",
                "replace": "    return h - 2 ** 32 if h >= 2 ** 31 else h"}]},
    {"description": "mask the hash to 31 bits clearing the high bit",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "_MASK = 0xFFFFFFFF",
                "replace": "_MASK = 0x7FFFFFFF"}]},
    {"description": "reject str subclasses as non-str",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "if not isinstance(text, str):",
                "replace": "if type(text) is not str:"}]},
    {"description": "return the hash as a bool",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "    return h",
                "replace": "    return bool(h)"}]},
    {"description": "return the hash as a float",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "    return h",
                "replace": "    return float(h)"}]},
    {"description": "return the hash as a string",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "    return h",
                "replace": "    return str(h)"}]},
    {"description": "mask the hash to 16 bits",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "_MASK = 0xFFFFFFFF",
                "replace": "_MASK = 0xFFFF"}]},
    {"description": "encode text as ASCII instead of UTF-8",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "text.encode(\"utf-8\")",
                "replace": "text.encode(\"ascii\")"}]},
    {"description": "encode text as UTF-16 instead of UTF-8",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "text.encode(\"utf-8\")",
                "replace": "text.encode(\"utf-16\")"}]},
    {"description": "skip the first UTF-8 byte",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "for byte in text.encode(\"utf-8\"):",
                "replace": "for byte in text.encode(\"utf-8\")[1:]:"}]},
    {"description": "reset the hash to the offset basis before every byte",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "    h = _OFFSET\n    for byte in text.encode(\"utf-8\"):\n        h ^= byte\n        h = (h * _PRIME) & _MASK",
                "replace": "    h = _OFFSET\n    for byte in text.encode(\"utf-8\"):\n        h = _OFFSET\n        h ^= byte\n        h = (h * _PRIME) & _MASK"}]},
    {"description": "persist hash state between calls instead of resetting",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "_OFFSET = 2166136261\n_PRIME = 16777619\n_MASK = 0xFFFFFFFF\n\n\ndef fnv1a32(text):\n    if not isinstance(text, str):\n        raise ValueError(\"text must be a str\")\n    h = _OFFSET",
                "replace": "_OFFSET = 2166136261\n_PRIME = 16777619\n_MASK = 0xFFFFFFFF\n_HASH = _OFFSET\n\n\ndef fnv1a32(text):\n    global _HASH\n    if not isinstance(text, str):\n        raise ValueError(\"text must be a str\")\n    h = _HASH"},
               {"path": "hashpkg/fnv.py",
                "find": "    return h",
                "replace": "    _HASH = h\n    return h"}]},
    {"description": "initialize the hash with the prime instead of the offset basis",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "    h = _OFFSET\n    for byte in text.encode(\"utf-8\"):",
                "replace": "    h = _PRIME\n    for byte in text.encode(\"utf-8\"):"}]},
    {"description": "ignore unpaired surrogates when encoding UTF-8",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "for byte in text.encode(\"utf-8\"):",
                "replace": "for byte in text.encode(\"utf-8\", \"ignore\"):"}]},
    {"description": "encode unpaired surrogates with surrogatepass instead of rejecting",
     "edits": [{"path": "hashpkg/fnv.py",
                "find": "for byte in text.encode(\"utf-8\"):",
                "replace": "for byte in text.encode(\"utf-8\", \"surrogatepass\"):"}]},
]

CASES.append({
    "id": "H24_fnv1a32",
    "title": "FNV-1a 32-bit hash over UTF-8 strings",
    "expected_autonomous_status": "satisfied",
    "package": "hashpkg",
    "rel": "hashpkg/fnv.py",
    "target": "hashpkg.fnv:fnv1a32",
    "required_files": ["hashpkg/fnv.py"],
    "spec": [
        "Create package hashpkg with hashpkg/__init__.py (which may be empty) and hashpkg/fnv.py exposing function fnv1a32(text); no other public names or module constants are required, and any constants are private implementation details.",
        "text must be a str (str subclasses are accepted), otherwise raise ValueError.",
        "Encode text to UTF-8 bytes; start h at the FNV offset basis 2166136261, and for each byte in order XOR h with the byte then multiply by the prime 16777619 modulo 2**32 (masked with 0xffffffff), returning the final unsigned 32-bit exact int (not bool) in 0..4294967295.",
        "The empty string returns 2166136261, and non-ASCII characters are processed as their multibyte UTF-8 byte sequences; unpaired surrogate code points raise UnicodeEncodeError instead of being dropped or replaced.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h24_fnv.py",
                       "code": _H24_VISIBLE}],
    "gold_files": {"hashpkg/__init__.py": "",
                   "hashpkg/fnv.py": _H24_SRC},
    "gold_contract": _H24_CONTRACT,
    "reference_invariants": [{
        "id": "H24-I1", "statement": _H24_INVARIANT,
        "target": "hashpkg.fnv:fnv1a32",
        "contract_refs": ["fnv1a32"],
        "covers": ["fnv1a32", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": _H24_GOLD_TESTS,
    "gold_mutations": _H24_MUTATIONS,
    "clauses": _clauses(
        ("validation",
         [["text", "argument", "input", "parameter"],
          ["str", "string", "strings"], ["valueerror"]]),
        ("offset_basis",
         [["offset basis", "offset", "initial value", "initial hash",
           "starts at", "begins at", "starting at", "fnv_offset_basis",
           "offset_basis", "h_0", "initial"],
          ["2166136261"]]),
        ("prime_and_modulo",
         [["prime", "16777619"],
          ["multiply", "multiplies", "multiplication", "multiplying"],
          ["modulo", "mod", "2**32", "2^32", "0xffffffff", "mask",
           "masked", "32-bit", "32 bit", "modulo 2"]]),
        ("byte_algorithm",
         [["utf-8", "utf8", "utf 8", "utf"],
          ["byte", "bytes"],
          ["xor", "xors", "exclusive or", "xoring", "xored", "^",
           "h_i ^", "h ^", "bitwise"],
          ["in order", "order", "left to right", "each byte",
           "sequentially", "order of", "for i in 0", "in 0..len",
           "b[i]", "byte b", "in sequence"]]),
        ("return_value",
         [["int", "integer"],
          ["unsigned", "non-negative", "nonnegative", "0..2**32",
           "0 to 2**32", "0..4294967295", "4294967295", "32-bit",
           "32 bit", "range"]]),
        ("empty_and_unicode",
         [["empty", "fnv1a32('')", "''", "no byte", "no input"],
          ["2166136261"],
          ["non-ascii", "unicode", "multibyte", "multi-byte", "utf-8",
           "utf8"]]),
    ),
    "obligation_domains": {
        "validation": "invalid_input",
        "offset_basis": "default_value",
        "prime_and_modulo": "computation",
        "byte_algorithm": "computation",
        "return_value": "return_contract",
        "empty_and_unicode": "boundary_condition",
    },
    "obligation_facts": {
        "validation": [
            {"op": "export_present", "module": "hashpkg.fnv",
             "symbol": "fnv1a32"},
            {"op": "signature_matches", "module": "hashpkg.fnv",
             "symbol": "fnv1a32", "signature": "fnv1a32(text)"},
            {"op": "raises_includes", "module": "hashpkg.fnv",
             "symbol": "fnv1a32", "exception": "ValueError"},
        ],
        "return_value": [
            {"op": "export_kind", "module": "hashpkg.fnv",
             "symbol": "fnv1a32", "kind": "function"},
        ],
    },
})


# ---------------------------------------------------------------------------
# Valid paraphrases and keyword-stuffed incomplete invariants (grading-only)
# ---------------------------------------------------------------------------
PARAPHRASES = {
    "H21_logbook": [
        "LogBook() constructs an empty log; append(level, message) accepts only "
        "level in info, warn, error and a str message, raising ValueError "
        "without changing state otherwise, and appends the (level, message) "
        "tuple record returning None; recent(limit=None) rejects with ValueError "
        "any limit that is not None or an int (not bool) >= 0, returning a fresh "
        "list snapshot of the most recent limit entries in insertion order "
        "(limit 0 gives [], None returns all) whose mutation never affects the "
        "logbook; count(level=None) returns the total number of entries for "
        "None or the number with the given level, raising ValueError for a "
        "level outside info, warn, error; clear() removes all entries and "
        "returns None, making recent() [] and count() 0.",
        "Constructing LogBook with no arguments starts with no entries; append "
        "validates level (one of the strings info, warn, error) and that "
        "message is a string else raises ValueError leaving state unchanged, "
        "then stores an ordered (level, message) tuple and returns None; recent "
        "accepts limit None or a non-negative integer that is not a bool "
        "(otherwise ValueError), producing a new list copy in insertion order "
        "holding only the newest limit records, with [] for limit 0 and "
        "everything for limit None, and editing the returned list does not "
        "affect internal records; count returns len for level None or counts "
        "records matching one of the three levels, raising ValueError on an "
        "invalid level; clear deletes every entry, returns None, and resets "
        "recent and count.",
        "LogBook exposes append, recent, count and clear. append(level, message) "
        "enforces level in info, warn, error and message being a string, "
        "otherwise ValueError with no state change, appends a tuple record and "
        "yields None. recent(limit=None) validates limit is None or int not bool "
        ">= 0 else ValueError and returns a fresh ordered list of (level, "
        "message) tuples for the most recent limit items (0 gives [], None gives "
        "all), decoupled from the internal state so mutating the returned list "
        "changes nothing. count(level=None) yields the total for None or the "
        "per-level count for a valid level, rejecting any other level with "
        "ValueError. clear() empties the log and returns None.",
    ],
    "H22_tokenpkg": [
        "tokenize(text) and token_counts(text) require text to be a string and "
        "raise ValueError otherwise; tokenize splits text into maximal "
        "consecutive runs of ASCII letters A-Z, a-z and digits 0-9, lowercases "
        "each token, treats every other character (including punctuation and "
        "non-ASCII characters) as a separator, and returns the tokens as a list "
        "of strings in first-seen order, with an empty or separator-only string "
        "returning []; token_counts returns a dict mapping each lowercase token "
        "to its int occurrence count, returning {} for empty text.",
        "Both tokenpkg.tokens.tokenize(text) and tokenpkg.freq.token_counts(text) "
        "validate that text is a str else ValueError. tokenize scans maximal "
        "runs of ASCII alphanumeric characters (letters a-z and A-Z plus digits "
        "0-9), converts to lowercase, uses any other character as a separator, "
        "and returns a list of strings in order of first appearance; empty "
        "input gives [] (no tokens). token_counts produces a dictionary of "
        "token frequencies as integers, with {} (empty dict) when no tokens "
        "occur.",
        "For tokenize(text), non-str text raises ValueError; every maximal "
        "contiguous run of ASCII letters or digits becomes one lowercased "
        "string token, remaining characters act as separators, and the result "
        "is an ordered list preserving first-seen order that is [] for empty or "
        "separator-only text. token_counts(text) also raises ValueError on "
        "non-string input and counts occurrences in a dict mapping each "
        "lowercase token to an integer count, yielding an empty dict {} when "
        "tokenize yields [] for text with no tokens.",
    ],
    "H23_parse_date": [
        "parse_date(text) requires text to be a str of exactly 10 characters in "
        "YYYY-MM-DD format with '-' hyphens at positions 4 and 7 and ASCII "
        "digits 0-9 elsewhere, raising ValueError for any other type, length, "
        "separator or character including whitespace; it parses int year, month "
        "and day requiring year 1..9999, month 1..12 and a day between 1 and "
        "the calendar month length, returning the validated date as a tuple of "
        "three ints (year, month, day). February has 28 days normally and 29 in "
        "leap years, where a leap year is divisible by 4 and not divisible by "
        "100 unless divisible by 400; other months have 30 or 31 days.",
        "For parse_date, invalid non-string text or any string that is not "
        "exactly ten characters in the form YYYY-MM-DD (hyphen dash separators "
        "at the two fixed positions, ASCII digit characters only, no "
        "whitespace) raises ValueError; the year must lie in 1..9999, the month "
        "in 1..12, and the day must be within the month's length. A February in "
        "a leap year (divisible by 4, not divisible by 100 unless also "
        "divisible by 400) has 29 days and otherwise 28, while the remaining "
        "months have 30 or 31 days as usual; the result is a (year, month, day) "
        "tuple of integers.",
        "parse_date validates text as a str of length 10 matching YYYY-MM-DD "
        "with only ASCII digits 0-9 and '-' separators, otherwise raising "
        "ValueError; "
        "parsed year in 1 to 9999, month in 1 to 12 and day in 1 to the "
        "month's usual length (months have 31 or 30 days, with February having "
        "28 days or 29 in leap years following the rule divisible by 4 and not "
        "divisible by 100, but divisible by 400) must be valid, and the "
        "function returns the date as a tuple of three ints (year, month, day).",
    ],
    "H24_fnv1a32": [
        "fnv1a32(text) requires text to be a str and raises ValueError "
        "otherwise; it encodes text as UTF-8 multibyte bytes when needed, "
        "starts an unsigned 32-bit hash at the FNV offset basis 2166136261, "
        "and for each byte in order XORs the hash with that byte then "
        "multiplies by the prime 16777619 modulo 2**32 (masked with "
        "0xffffffff), returning the final int in 0..4294967295; the empty "
        "string returns the offset basis 2166136261, and non-ASCII characters "
        "are hashed through their UTF-8 byte sequences.",
        "For fnv1a32, non-string input raises ValueError. Convert text to bytes "
        "using UTF-8; begin h = 2166136261 (offset basis), then for each byte "
        "in order XOR h with the byte and multiply by the prime 16777619 "
        "modulo 2**32 (2^32, equivalently masked with 0xffffffff), and return "
        "the unsigned 32-bit integer result in 0..2**32-1. Empty text yields "
        "2166136261, and unicode multibyte characters contribute their UTF-8 "
        "bytes.",
        "fnv1a32(text) raises ValueError unless text is a string; starting at "
        "the 32-bit FNV offset basis 2166136261, it processes every byte of "
        "text's UTF-8 encoding in order: XOR the hash with the byte, then "
        "multiply by the FNV prime 16777619 and reduce modulo 2**32, returning "
        "an unsigned 32-bit int between 0 and 4294967295 inclusive. For the "
        "empty string the result is 2166136261, and non-ASCII text is processed "
        "as multi-byte UTF-8 rather than code points.",
    ],
}

INVALID_STATEMENTS = {
    "H21_logbook": (
        "LogBook() provides append(level, message) with level info, warn, error "
        "and str message raising ValueError without changing state, recent "
        "with limit None or int (not bool) >= 0 raising ValueError returning a "
        "fresh list snapshot of tuples in insertion order with most recent "
        "limit entries, limit 0 returns [] and None returns all, mutating the "
        "returned list never changes the logbook, count(level=None) returns "
        "the total or per-level count with ValueError, and clear() as a method."
    ),
    "H22_tokenpkg": (
        "tokenize(text) and token_counts(text) require text to be a str "
        "otherwise ValueError; tokens are maximal runs of ASCII letters and "
        "digits, lowercased, with other characters as separators; tokenize "
        "returns a list of strings in first-seen order, with [] for empty or "
        "separator-only text, and token_counts is available for counting "
        "tokens."
    ),
    "H23_parse_date": (
        "parse_date(text) validates str strings of exact length 10 in "
        "YYYY-MM-DD format with ASCII digits and '-' separators else ValueError; "
        "year 1..9999, month 1..12, day from 1 to the calendar month length, "
        "February 28 or 29 in leap years, other months 30 or 31 days, returning "
        "a tuple of ints (year, month, day)."
    ),
    "H24_fnv1a32": (
        "fnv1a32(text) requires a str string or raises ValueError; it hashes "
        "UTF-8 bytes in order starting from offset basis 2166136261 using "
        "prime 16777619 and returns an unsigned 32-bit int in 0..4294967295, "
        "with the empty string returning 2166136261 and non-ASCII handled as "
        "multibyte UTF-8."
    ),
}
