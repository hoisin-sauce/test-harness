"""Additional held-out design cases H13-H16 (public specs + grading-only data)."""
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
# H13: stateful bounded parking lot class with several public methods
# ---------------------------------------------------------------------------
_H13_VISIBLE = '''\
from parkingpkg.lot import ParkingLot


def test_parking_lot_probe():
    lot = ParkingLot(2)
    assert lot.available() == 2
    assert lot.park("AB-1") is True
    assert lot.park("AB-1") is False
    assert lot.park("CD-2") is True
    assert lot.park("EF-3") is False
    assert lot.plates() == ["AB-1", "CD-2"]
    assert lot.leave("AB-1") is True
    assert lot.leave("AB-1") is False
    assert lot.plates() == ["CD-2"]
'''

_H13_SRC = '''\
"""Bounded parking lot tracking parked plates."""


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_plate(value):
    return isinstance(value, str) and bool(value)


class ParkingLot:
    def __init__(self, capacity):
        if not _is_int(capacity) or capacity < 1:
            raise ValueError("capacity must be an int >= 1")
        self._capacity = capacity
        self._plates = []

    def park(self, plate):
        if not _is_plate(plate):
            raise ValueError("plate must be a non-empty string")
        if plate in self._plates or len(self._plates) >= self._capacity:
            return False
        self._plates.append(plate)
        return True

    def leave(self, plate):
        if not _is_plate(plate):
            raise ValueError("plate must be a non-empty string")
        if plate not in self._plates:
            return False
        self._plates.remove(plate)
        return True

    def plates(self):
        return sorted(self._plates)

    def available(self):
        return self._capacity - len(self._plates)
'''

_H13_CONTRACT = {
    "exports": [
        {
            "module": "parkingpkg.lot", "symbol": "ParkingLot",
            "kind": "class", "signature": "ParkingLot(capacity)",
            "parameters": {
                "capacity": "maximum number of parked plates; int (not bool) >= 1",
            },
            "returns": "ParkingLot instance starting empty",
            "raises": ["ValueError: capacity is not an int (not bool) >= 1"],
            "behavior": [
                "rejects capacity that is not an int (not bool) >= 1 with ValueError and starts with no parked plates",
                "tracks up to capacity distinct parked plates with insertion and removal operations",
                "each instance owns independent capacity and parked-plate state not shared with any other instance",
            ],
            "testability": "pure in-memory object; no I/O",
        },
        {
            "module": "parkingpkg.lot", "symbol": "ParkingLot.park",
            "kind": "method", "signature": "park(self, plate)",
            "parameters": {"plate": "plate identifier; must be a non-empty str (whitespace-only strings are valid and stored verbatim)"},
            "returns": "bool True when a new plate is parked, False when rejected",
            "raises": ["ValueError: plate is not a non-empty string"],
            "behavior": [
                "rejects non-str or empty plate with ValueError",
                "considers whitespace-only str plates non-empty, storing them verbatim without stripping",
                "accepts whitespace-only str plates and stores them verbatim without stripping or case normalization",
                "returns True and parks the plate when there is space and the plate is not already parked",
                "returns False without changing state when the plate is already parked or the lot is full at capacity",
            ],
            "testability": "pure in-memory call",
        },
        {
            "module": "parkingpkg.lot", "symbol": "ParkingLot.leave",
            "kind": "method", "signature": "leave(self, plate)",
            "parameters": {"plate": "plate identifier; must be a non-empty str"},
            "returns": "bool True when the parked plate is removed, False when absent",
            "raises": ["ValueError: plate is not a non-empty string"],
            "behavior": [
                "rejects non-str or empty plate with ValueError",
                "removes the plate and returns True when it is parked, otherwise returns False without changing state",
            ],
            "testability": "pure in-memory call",
        },
        {
            "module": "parkingpkg.lot", "symbol": "ParkingLot.plates",
            "kind": "method", "signature": "plates(self)", "parameters": {},
            "returns": "fresh list copy of parked plates sorted in ascending alphabetical order",
            "raises": [],
            "behavior": [
                "returns a fresh list copy (not the internal list, tuple, or iterator) ordered alphabetically ascending",
                "uses ordinary Python string comparison with case-sensitive code-point lexicographic ordering, without locale collation or case folding",
                "mutating the returned list does not affect the lot",
            ],
            "testability": "pure in-memory call",
        },
        {
            "module": "parkingpkg.lot", "symbol": "ParkingLot.available",
            "kind": "method", "signature": "available(self)", "parameters": {},
            "returns": "exact int (not bool or float) number of remaining free parking spaces",
            "raises": [],
            "behavior": [
                "returns capacity minus the number of parked plates as an exact int (not bool or float)",
                "ranges from capacity when empty down to 0 when full",
                "reflects only this instance's own plates and capacity",
            ],
            "testability": "pure in-memory call",
        },
    ],
    "testability": ["pure in-memory objects; no I/O"],
}

_H13_INVARIANT = (
    "ParkingLot(capacity) requires capacity to be an int (not bool) >= 1 and "
    "raises ValueError otherwise; the lot starts empty and each instance has "
    "independent capacity and parked-plate state, never shared with another "
    "instance. park(plate) requires a non-empty str plate (otherwise "
    "ValueError); whitespace-only strings count as non-empty str plates and "
    "are stored verbatim without stripping. It returns True and parks a new "
    "plate when space is available, and returns False without changing state "
    "when the plate is already parked or the lot is full at capacity. "
    "leave(plate) validates the plate the same way, removes a parked plate and "
    "returns True, or returns False when the plate is not present without "
    "changing state. plates() returns a fresh list copy (not a tuple, "
    "iterator, or internal list) of parked plates in ascending alphabetical "
    "order using ordinary Python string comparison (case-sensitive code-point "
    "lexicographic ordering without locale collation or case folding), and "
    "mutating that list does not affect the lot. available() "
    "returns the exact integer (not bool or float) number of remaining spaces "
    "equal to capacity minus that instance's number of parked plates."
)

_H13_GOLD_TESTS = [{
    "name": "test_parking_lot_black_box",
    "kind": "property",
    "code": '''\
from parkingpkg.lot import ParkingLot


def _rejects(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def _assert_exact_int(value):
    assert type(value) is int and not isinstance(value, bool), repr(value)


def test_parking_lot_validation_and_initial_state():
    for bad in (None, 0, -1, -5, -10, True, False, 2.0, 0.5, "2", "0",
                [2], {-1: 1}, {2: 2}):
        assert _rejects(lambda cap=bad: ParkingLot(cap)), repr(bad)
    lot = ParkingLot(1)
    assert type(lot.plates()) is list
    assert lot.plates() == []
    _assert_exact_int(lot.available())
    assert lot.available() == 1
    for bad in (None, "", 5, 3.5, True, False, [], b"AB", {"A": 1},
                ("A",)):
        assert _rejects(lambda p=bad: lot.park(p)), ("park", bad)
        assert _rejects(lambda p=bad: lot.leave(p)), ("leave", bad)
    assert lot.plates() == []
    assert lot.available() == 1
    # Whitespace-only plates are non-empty strings, stored verbatim.
    assert lot.park(" ") is True
    assert lot.plates() == [" "]
    assert type(lot.plates()[0]) is str
    assert lot.available() == 0
    assert lot.park("  ") is False
    assert lot.plates() == [" "]
    assert lot.leave(" ") is True
    assert lot.leave(" ") is False
    assert lot.plates() == []


def test_parking_lot_operations_and_snapshot():
    lot = ParkingLot(2)
    assert lot.available() == 2
    assert lot.plates() == []
    assert lot.park("A") is True
    assert lot.park("A") is False
    assert lot.plates() == ["A"]
    assert lot.available() == 1
    assert lot.park("B") is True
    assert lot.available() == 0
    assert lot.plates() == ["A", "B"]
    assert lot.park("C") is False
    assert lot.plates() == ["A", "B"]
    assert lot.available() == 0
    assert lot.park("A") is False
    assert lot.plates() == ["A", "B"]
    assert lot.available() == 0
    assert lot.leave("B") is True
    assert lot.leave("B") is False
    assert lot.leave("Z") is False
    assert lot.plates() == ["A"]
    assert lot.available() == 1
    assert lot.park("C") is True
    assert lot.plates() == ["A", "C"]
    snap = lot.plates()
    assert type(snap) is list
    assert snap is not lot.plates()
    snap.append("ZZ")
    snap.reverse()
    assert lot.plates() == ["A", "C"]
    assert lot.available() == 0
    # Duplicate-before-full is a pure False no-op.
    dup = ParkingLot(2)
    assert dup.park("X") is True
    assert dup.park("X") is False
    assert dup.plates() == ["X"]
    assert dup.available() == 1
    # capacity=1 boundary sequence.
    one = ParkingLot(1)
    assert one.available() == 1
    assert one.park("A") is True
    assert one.available() == 0
    assert one.plates() == ["A"]
    assert one.park("A") is False
    assert one.park("B") is False
    assert one.plates() == ["A"]
    assert one.available() == 0
    assert one.leave("Z") is False
    assert one.leave("A") is True
    assert one.available() == 1
    assert one.plates() == []
    assert one.park("B") is True
    assert one.plates() == ["B"]
    assert one.available() == 0
    # Whitespace is preserved, never stripped or conflated with other plates.
    ws = ParkingLot(3)
    assert ws.park(" ") is True
    assert ws.park(" A") is True
    assert ws.park("A") is True
    assert ws.plates() == [" ", " A", "A"]
    assert ws.leave("A") is True
    assert ws.leave(" A") is True
    assert ws.plates() == [" "]
    # Ordering is ordinary case-sensitive Python string order.
    ordered = ParkingLot(5)
    for plate in ("b", "A", "a", "B1", "10"):
        assert ordered.park(plate) is True
    assert ordered.plates() == ["10", "A", "B1", "a", "b"]
    assert ordered.leave("A") is True
    assert ordered.plates() == ["10", "B1", "a", "b"]
    # Instances are fully independent and can be interleaved.
    first = ParkingLot(3)
    second = ParkingLot(2)
    third = ParkingLot(1)
    assert first.park("P1") is True
    assert second.park("Q1") is True
    assert second.park("Q2") is True
    assert first.park("P2") is True
    assert second.park("Q3") is False
    assert third.park("R1") is True
    assert third.park("R2") is False
    assert first.plates() == ["P1", "P2"]
    assert second.plates() == ["Q1", "Q2"]
    assert third.plates() == ["R1"]
    assert first.available() == 1
    assert second.available() == 0
    assert third.available() == 0
    assert first.leave("P1") is True
    assert second.plates() == ["Q1", "Q2"]
    assert first.available() == 2
    assert second.available() == 0
    assert third.plates() == ["R1"]


def test_parking_lot_property_matrix():
    capacity = 3
    lot = ParkingLot(capacity)
    reference = []
    script = [
        ("park", "A"), ("park", "B"), ("park", "A"), ("park", "C"),
        ("park", "D"), ("leave", "B"), ("park", "D"), ("leave", "Z"),
        ("leave", "A"), ("park", "C"), ("leave", "C"), ("park", "E"),
    ]
    for op, plate in script:
        if op == "park":
            expected = plate not in reference and len(reference) < capacity
            assert lot.park(plate) is expected, (op, plate)
            if expected:
                reference.append(plate)
        else:
            expected = plate in reference
            assert lot.leave(plate) is expected, (op, plate)
            if expected:
                reference.remove(plate)
        assert lot.plates() == sorted(reference)
        assert lot.available() == capacity - len(reference)
        _assert_exact_int(lot.available())
        assert len(lot.plates()) <= capacity
    for cap in (1, 2):
        pair = ParkingLot(cap)
        assert pair.plates() == []
        assert pair.available() == cap
        for plate in ("b", "A", "a", "C"):
            expected_park = plate not in pair.plates() and len(pair.plates()) < cap
            assert pair.park(plate) is expected_park
            assert pair.available() == cap - len(pair.plates())
        for plate in list(pair.plates()) + ["Z"]:
            expected_leave = plate in pair.plates()
            assert pair.leave(plate) is expected_leave
        assert pair.plates() == []
        assert pair.available() == cap
''',
}]

_H13_MUTATIONS = [
    {"description": "accept bool capacity as an int",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return isinstance(value, int) and not isinstance(value, bool)",
                "replace": "return isinstance(value, int)"}]},
    {"description": "allow zero capacity",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "if not _is_int(capacity) or capacity < 1:",
                "replace": "if not _is_int(capacity) or capacity < 0:"}]},
    {"description": "raise TypeError instead of ValueError for invalid capacity",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": 'raise ValueError("capacity must be an int >= 1")',
                "replace": 'raise TypeError("capacity must be an int >= 1")'}]},
    {"description": "accept empty string as a valid plate",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return isinstance(value, str) and bool(value)",
                "replace": "return isinstance(value, str)"}]},
    {"description": "accept truthy non-str plates",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return isinstance(value, str) and bool(value)",
                "replace": "return bool(value)"}]},
    {"description": "raise TypeError for invalid park plate",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        if not _is_plate(plate):\n            raise ValueError(\"plate must be a non-empty string\")\n        if plate in self._plates or len(self._plates) >= self._capacity:",
                "replace": "        if not _is_plate(plate):\n            raise TypeError(\"plate must be a non-empty string\")\n        if plate in self._plates or len(self._plates) >= self._capacity:"}]},
    {"description": "raise TypeError for invalid leave plate",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        if not _is_plate(plate):\n            raise ValueError(\"plate must be a non-empty string\")\n        if plate not in self._plates:",
                "replace": "        if not _is_plate(plate):\n            raise TypeError(\"plate must be a non-empty string\")\n        if plate not in self._plates:"}]},
    {"description": "allow duplicate plates to be parked again",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "if plate in self._plates or len(self._plates) >= self._capacity:",
                "replace": "if len(self._plates) >= self._capacity:"}]},
    {"description": "allow parking beyond capacity",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "len(self._plates) >= self._capacity",
                "replace": "len(self._plates) > self._capacity"}]},
    {"description": "park returns None instead of True",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        self._plates.append(plate)\n        return True",
                "replace": "        self._plates.append(plate)\n        return None"}]},
    {"description": "leave does not remove the plate",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        self._plates.remove(plate)",
                "replace": "        pass"}]},
    {"description": "leave removes the oldest plate instead of the requested one",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        self._plates.remove(plate)",
                "replace": "        self._plates.pop(0)"}]},
    {"description": "leave returns True for unknown plates",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        if plate not in self._plates:\n            return False",
                "replace": "        if plate not in self._plates:\n            return True"}]},
    {"description": "plates returns descending order",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return sorted(self._plates)",
                "replace": "return sorted(self._plates, reverse=True)"}]},
    {"description": "plates returns internal list without copying",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return sorted(self._plates)",
                "replace": "return self._plates"}]},
    {"description": "available is off by one",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return self._capacity - len(self._plates)",
                "replace": "return self._capacity - len(self._plates) + 1"}]},
    {"description": "plates returns insertion-order copy instead of sorting",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return sorted(self._plates)",
                "replace": "return list(self._plates)"}]},
    {"description": "leave returns False after removing the requested plate",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        self._plates.remove(plate)\n        return True",
                "replace": "        self._plates.remove(plate)\n        return False"}]},
    {"description": "share parked plates list across instances",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        self._plates = []",
                "replace": "        ParkingLot._shared_plates = getattr(ParkingLot, \"_shared_plates\", [])\n        self._plates = ParkingLot._shared_plates"}]},
    {"description": "reuse first instance capacity in later instances",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        self._capacity = capacity",
                "replace": "        ParkingLot._reused_capacity = getattr(ParkingLot, \"_reused_capacity\", capacity)\n        self._capacity = ParkingLot._reused_capacity"}]},
    {"description": "accept negative capacities as valid",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "if not _is_int(capacity) or capacity < 1:",
                "replace": "if not _is_int(capacity):"}]},
    {"description": "accept floating point capacities",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "if not _is_int(capacity) or capacity < 1:",
                "replace": "if isinstance(capacity, bool) or not isinstance(capacity, (int, float)) or capacity < 1:"}]},
    {"description": "coerce numeric string capacities",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        if not _is_int(capacity) or capacity < 1:\n            raise ValueError(\"capacity must be an int >= 1\")",
                "replace": "        if isinstance(capacity, str) and capacity.isdigit():\n            capacity = int(capacity)\n        if not _is_int(capacity) or capacity < 1:\n            raise ValueError(\"capacity must be an int >= 1\")"}]},
    {"description": "reject whitespace-only plates",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return isinstance(value, str) and bool(value)",
                "replace": "return isinstance(value, str) and bool(value.strip())"}]},
    {"description": "store stripped plate text",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        self._plates.append(plate)",
                "replace": "        self._plates.append(plate.strip())"}]},
    {"description": "rejected full park evicts oldest plate",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        if plate in self._plates or len(self._plates) >= self._capacity:\n            return False",
                "replace": "        if plate in self._plates or len(self._plates) >= self._capacity:\n            if len(self._plates) >= self._capacity and self._plates:\n                self._plates.pop(0)\n            return False"}]},
    {"description": "rejected duplicate park drops oldest plate",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        if plate in self._plates or len(self._plates) >= self._capacity:\n            return False",
                "replace": "        if plate in self._plates or len(self._plates) >= self._capacity:\n            if plate in self._plates and self._plates:\n                self._plates.pop(0)\n            return False"}]},
    {"description": "unknown leave drops oldest plate",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        if plate not in self._plates:\n            return False",
                "replace": "        if plate not in self._plates:\n            if self._plates:\n                self._plates.pop(0)\n            return False"}]},
    {"description": "duplicate before full returns True",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        if plate in self._plates or len(self._plates) >= self._capacity:\n            return False",
                "replace": "        if plate in self._plates:\n            return len(self._plates) < self._capacity\n        if len(self._plates) >= self._capacity:\n            return False"}]},
    {"description": "expand capacity one to two",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        self._capacity = capacity",
                "replace": "        self._capacity = capacity + 1 if capacity == 1 else capacity"}]},
    {"description": "plates returns tuple instead of list",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return sorted(self._plates)",
                "replace": "return tuple(sorted(self._plates))"}]},
    {"description": "plates returns iterator instead of list",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return sorted(self._plates)",
                "replace": "return iter(sorted(self._plates))"}]},
    {"description": "sort plates ignoring case",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return sorted(self._plates)",
                "replace": "return sorted(self._plates, key=str.lower)"}]},
    {"description": "available returns bool",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return self._capacity - len(self._plates)",
                "replace": "return bool(self._capacity - len(self._plates))"}]},
    {"description": "available reports parked count",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "return self._capacity - len(self._plates)",
                "replace": "return len(self._plates)"}]},
    {"description": "park success returns one instead of True",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        self._plates.append(plate)\n        return True",
                "replace": "        self._plates.append(plate)\n        return 1"}]},
    {"description": "leave miss returns None instead of False",
     "edits": [{"path": "parkingpkg/lot.py",
                "find": "        if plate not in self._plates:\n            return False",
                "replace": "        if plate not in self._plates:\n            return None"}]},
]

# ---------------------------------------------------------------------------
# H14: multi-export package across two modules (normalization + aggregation)
# ---------------------------------------------------------------------------
_H14_VISIBLE = '''\
from ledgerpkg.accounts import normalize_account
from ledgerpkg.totals import total_by_account


def test_ledger_probe():
    assert normalize_account("  ab12 ") == "AB12"
    assert total_by_account([(" ab ", 5), ("AB", 3), ("cd", -2)]) == {
        "AB": 8, "CD": -2}
'''

_H14_ACCOUNTS_SRC = '''\
"""Account code normalization."""


def _is_ascii_alnum(text):
    for ch in text:
        if not (("A" <= ch <= "Z") or ("0" <= ch <= "9")):
            return False
    return True


def normalize_account(code):
    if not isinstance(code, str):
        raise ValueError("code must be a str")
    text = code.strip().upper()
    if not text:
        raise ValueError("account code must not be empty")
    if len(text) > 8:
        raise ValueError("account code must be at most 8 characters")
    if not _is_ascii_alnum(text):
        raise ValueError("account code must be ASCII alphanumeric")
    return text
'''

_H14_TOTALS_SRC = '''\
"""Aggregate ledger entries by normalized account."""

from ledgerpkg.accounts import normalize_account


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def total_by_account(entries):
    if not isinstance(entries, (list, tuple)):
        raise ValueError("entries must be a list or tuple")
    totals = {}
    for item in entries:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("each entry must be an (account, amount) pair")
        account, amount = item
        if not _is_int(amount):
            raise ValueError("amount must be an int (not bool)")
        key = normalize_account(account)
        totals[key] = totals.get(key, 0) + amount
    return totals
'''

_H14_CONTRACT = {
    "exports": [
        {
            "module": "ledgerpkg.accounts", "symbol": "normalize_account",
            "kind": "function", "signature": "normalize_account(code)",
            "parameters": {
                "code": "account code string to normalize; must be a str (str subclasses accepted)",
            },
            "returns": "normalized uppercase plain str account code",
            "raises": [
                "ValueError: non-str code, empty/blank post-uppercase result, longer than 8 characters, or characters remaining outside ASCII letters and digits (A-Z, 0-9) after stripping and uppercasing",
            ],
            "behavior": [
                "rejects non-str code with ValueError while accepting str subclasses via isinstance",
                "applies strip(), then upper(), and validates the resulting post-uppercase text, so Unicode characters case-mapping into ASCII letters are accepted while remaining non-ASCII characters are rejected",
                "rejects an empty or blank result, a code longer than 8 characters (8 valid, 9 or more invalid), and any character outside ASCII letters and digits (A-Z, 0-9) with ValueError",
                "returns the normalized uppercase plain str of at most 8 characters",
            ],
            "testability": "pure in-memory function",
        },
        {
            "module": "ledgerpkg.totals", "symbol": "total_by_account",
            "kind": "function", "signature": "total_by_account(entries)",
            "parameters": {
                "entries": "list or tuple of (account, amount) pairs (each pair is a list or tuple); amount is an int (not bool) and account is normalized with normalize_account",
            },
            "returns": "dict mapping normalized account strings to accumulated int totals",
            "raises": [
                "ValueError: non-list/tuple entries, malformed non-list/tuple or wrong-length pair, invalid amount (not int or bool), or invalid account code",
            ],
            "behavior": [
                "requires entries to be a list or tuple of two-element (account, amount) pairs (each pair a list or tuple, so tuple-of-tuples is valid and non-list/tuple pair items are invalid), otherwise raises ValueError",
                "requires each amount to be an int (not bool, int subclasses accepted, negative and zero amounts allowed) and normalizes each account with normalize_account, raising ValueError on invalid input",
                "returns a dict keyed by normalized str account holding the exact int sum of all amounts for that account, adding duplicate accounts together and retaining negative sums",
                "keeps an account whose zero total sums to zero as a present entry (including a single zero amount and duplicate cancellation), returns {} for empty entries, and does not mutate the input entries container or nested pair lists",
            ],
            "testability": "pure in-memory function",
        },
    ],
    "testability": ["pure in-memory functions; no I/O"],
}

_H14_INVARIANT = (
    "normalize_account(code) accepts only a str (str subclasses accepted, "
    "otherwise ValueError), strips surrounding whitespace with Python strip(), "
    "converts the result to uppercase with upper(), and requires the "
    "post-uppercase result to be non-empty, 1..8 characters long (8 valid, 9 "
    "or more invalid), and contain only ASCII letters and digits (A-Z, 0-9), "
    "otherwise raising ValueError; it returns the normalized string. Because "
    "validation is after uppercasing, inputs whose uppercase mapping becomes "
    "ASCII letters are accepted while characters still non-ASCII after "
    "uppercasing are rejected. total_by_account(entries) accepts a list or "
    "tuple of two-element (account, amount) pairs (each pair a list or tuple, "
    "so tuple-of-tuples is valid and non-list/tuple pair items are invalid) "
    "where each account is normalized by normalize_account and each amount is "
    "an int but not a bool (int subclasses accepted, negative and zero amounts "
    "allowed, otherwise ValueError); it returns a dict mapping each normalized "
    "str account to the exact int sum of its amounts, adding duplicate "
    "accounts together, retains negative sums, keeps accounts whose zero total "
    "sums to zero as present entries (whether from a single zero amount or "
    "duplicate cancellation), returns {} for empty entries, and does not "
    "mutate the input entries container or nested pair lists."
)

_H14_GOLD_TESTS = [{
    "name": "test_ledger_black_box",
    "kind": "property",
    "code": '''\
import copy
import itertools

from ledgerpkg.accounts import normalize_account
from ledgerpkg.totals import total_by_account


class _StrSub(str):
    pass


class _IntSub(int):
    pass


class _OddPair:
    def __init__(self, account, amount):
        self._items = (account, amount)

    def __len__(self):
        return 2

    def __iter__(self):
        return iter(self._items)


def _rejects(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_normalize_account_black_box():
    assert normalize_account("ab12") == "AB12"
    assert normalize_account("  ab12  ") == "AB12"
    assert normalize_account(" ab12") == "AB12"
    assert normalize_account("ab12 ") == "AB12"
    assert normalize_account("\\tab12\\n") == "AB12"
    assert normalize_account(" AB ") == "AB"
    assert normalize_account("0") == "0"
    assert normalize_account("ABCDEFGH") == "ABCDEFGH"
    assert normalize_account("  ABCDEFGH  ") == "ABCDEFGH"
    assert normalize_account("a1b2c3d4") == "A1B2C3D4"
    assert normalize_account("  a1b2c3d4\\t") == "A1B2C3D4"
    sub = normalize_account(_StrSub(" ab12 "))
    assert sub == "AB12"
    assert type(sub) is str
    # Uppercasing precedes validation, so mappings into ASCII are accepted.
    assert normalize_account("ß") == "SS"
    assert normalize_account("ﬁ") == "FI"
    assert normalize_account("ı") == "I"
    assert normalize_account(" ﬂ ") == "FL"
    bad = [
        None, 5, True, 3.5, ["AB"], b"AB", {"a": 1},
        "", "   ", "\\t\\n", "ABCDEFGHI", "a" * 9, "ABCDEFGHIJ",
        "a" * 10, " ABCDEFGHI ",
        "AB CD", "AB-CD", "AB_CD", "AB.CD", "é1", "É", "١٢",
        "ＡＢ", "１２", "АБ", "ẞ", "AB\\nCD", "AB\\tCD",
    ]
    for value in bad:
        assert _rejects(lambda v=value: normalize_account(v)), repr(value)


def test_total_by_account_black_box():
    empty = total_by_account([])
    assert type(empty) is dict
    assert empty == {}
    empty_tuple = total_by_account(())
    assert type(empty_tuple) is dict
    assert empty_tuple == {}
    entries = [(" ab12 ", 5), ("AB12", 3), ("cd", -2), ("CD", 2)]
    snapshot = copy.deepcopy(entries)
    out = total_by_account(entries)
    assert out == {"AB12": 8, "CD": 0}
    assert type(out) is dict
    assert all(type(k) is str and type(v) is int for k, v in out.items())
    assert entries == snapshot
    assert type(total_by_account([["x1", 0]])) is dict
    assert total_by_account((["x1", 0],)) == {"X1": 0}
    assert "X1" in total_by_account((["x1", 0],))
    assert total_by_account(((" ab ", 5), ("AB", 3))) == {"AB": 8}
    assert total_by_account(((" a1 ", 5), ("B2", 2))) == {
        "A1": 5, "B2": 2}
    assert total_by_account((("t1", -4), ("T1", -1))) == {"T1": -5}
    assert total_by_account([["z", 4], ["Z", -4]]) == {"Z": 0}
    zero_single = total_by_account([["q", 0]])
    assert zero_single == {"Q": 0}
    assert "Q" in zero_single and type(zero_single["Q"]) is int
    assert total_by_account([["a", 1], ["A", 2], ["b", -1]]) == {
        "A": 3, "B": -1}
    assert total_by_account([["a", _IntSub(3)], ["b", 2]]) == {
        "A": 3, "B": 2}
    assert total_by_account([("ß", 3)]) == {"SS": 3}
    nested = [[" ab ", 5], ("CD", -2), ["ef", 0]]
    nested_snapshot = copy.deepcopy(nested)
    out_nested = total_by_account(nested)
    assert out_nested == {"AB": 5, "CD": -2, "EF": 0}
    assert nested == nested_snapshot
    assert type(nested[0]) is list and nested[0] == [" ab ", 5]
    assert type(nested[2]) is list and nested[2] == ["ef", 0]
    out["AB12"] = 999
    assert total_by_account(entries) == {"AB12": 8, "CD": 0}


def test_total_by_account_validation():
    bad = [
        None, "AB", 5, True, 3.5, {("AB", 5): 0}, {("AB", 5)},
        [("AB",)], [("AB", 5, 9)], [["AB"]], [5], ["AB"],
        [{"AB": 5}], [_OddPair("AB", 5)],
        [("AB", True)], [("AB", False)], [("AB", 5.0)],
        [("AB", "5")], [("AB", None)], [("AB", [5])],
        [("AB-CD", 5)], [("", 5)], [(5, 5)], [("É", 5)],
    ]
    for value in bad:
        assert _rejects(lambda v=value: total_by_account(v)), repr(value)


def test_total_by_account_property_matrix():
    codes = ["a", "A", " a ", "b1", " B1", "c", "00000001", "ß"]
    amounts = [-3, 0, 2, 5]
    for pair_count in range(3):
        for combo in itertools.product(
                itertools.product(codes, amounts), repeat=pair_count):
            entries = list(combo)
            snapshot = copy.deepcopy(entries)
            expected = {}
            for account, amount in entries:
                key = account.strip().upper()
                expected[key] = expected.get(key, 0) + amount
            got = total_by_account(entries)
            assert got == expected, (entries, got, expected)
            assert all(type(k) is str and type(v) is int
                       for k, v in got.items())
            assert entries == snapshot
            assert total_by_account(tuple(entries)) == expected
''',
}]

_H14_MUTATIONS = [
    {"description": "accept non-str account codes",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "if not isinstance(code, str):",
                "replace": "if False:"}]},
    {"description": "raise TypeError instead of ValueError for non-str code",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": 'raise ValueError("code must be a str")',
                "replace": 'raise TypeError("code must be a str")'}]},
    {"description": "do not strip surrounding whitespace",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "text = code.strip().upper()",
                "replace": "text = code.upper()"}]},
    {"description": "do not uppercase account codes",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "text = code.strip().upper()",
                "replace": "text = code.strip()"}]},
    {"description": "accept empty account code",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "    if not text:\n        raise ValueError(\"account code must not be empty\")",
                "replace": "    if False:\n        raise ValueError(\"account code must not be empty\")"}]},
    {"description": "allow nine-character account codes",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "if len(text) > 8:",
                "replace": "if len(text) > 9:"}]},
    {"description": "accept unicode alphanumeric characters",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "def _is_ascii_alnum(text):\n    for ch in text:\n        if not ((\"A\" <= ch <= \"Z\") or (\"0\" <= ch <= \"9\")):\n            return False\n    return True",
                "replace": "def _is_ascii_alnum(text):\n    return text.isalnum()"}]},
    {"description": "allow hyphenated account codes",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "if not _is_ascii_alnum(text):",
                "replace": "if not _is_ascii_alnum(text.replace(\"-\", \"\")):"}]},
    {"description": "accept non-list/tuple entries containers",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "if not isinstance(entries, (list, tuple)):",
                "replace": "if False:"}]},
    {"description": "raise TypeError for invalid entries container",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": 'raise ValueError("entries must be a list or tuple")',
                "replace": 'raise TypeError("entries must be a list or tuple")'}]},
    {"description": "accept bool amounts as ints",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "return isinstance(value, int) and not isinstance(value, bool)",
                "replace": "return isinstance(value, int)"}]},
    {"description": "accept non-int amounts",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "if not _is_int(amount):",
                "replace": "if False:"}]},
    {"description": "raise TypeError for invalid amount",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": 'raise ValueError("amount must be an int (not bool)")',
                "replace": 'raise TypeError("amount must be an int (not bool)")'}]},
    {"description": "accept extra elements in entry pairs",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "        if not isinstance(item, (list, tuple)) or len(item) != 2:\n            raise ValueError(\"each entry must be an (account, amount) pair\")\n        account, amount = item",
                "replace": "        if not isinstance(item, (list, tuple)):\n            raise ValueError(\"each entry must be an (account, amount) pair\")\n        account, amount = item[0], item[1]"}]},
    {"description": "overwrite duplicate accounts instead of summing",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "totals[key] = totals.get(key, 0) + amount",
                "replace": "totals[key] = amount"}]},
    {"description": "drop the final entry from aggregation",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "for item in entries:",
                "replace": "for item in entries[:-1]:"}]},
    {"description": "reverse the input entries list in place",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "    totals = {}\n    for item in entries:",
                "replace": "    totals = {}\n    if isinstance(entries, list):\n        entries.reverse()\n    for item in entries:"}]},
    {"description": "return a list of pairs instead of a dict",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "    return totals",
                "replace": "    return list(totals.items())"}]},
    {"description": "skip normalizing account keys",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "key = normalize_account(account)",
                "replace": "key = account"}]},
    {"description": "drop accounts whose total sums to zero",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "    return totals",
                "replace": "    return {key: value for key, value in totals.items() if value != 0}"}]},
    {"description": "require exact str type for account code",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "if not isinstance(code, str):",
                "replace": "if type(code) is not str:"}]},
    {"description": "require exact int type for amount",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "return isinstance(value, int) and not isinstance(value, bool)",
                "replace": "return type(value) is int"}]},
    {"description": "strip only leading whitespace",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "text = code.strip().upper()",
                "replace": "text = code.lstrip().upper()"}]},
    {"description": "strip only trailing whitespace",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "text = code.strip().upper()",
                "replace": "text = code.rstrip().upper()"}]},
    {"description": "casefold account codes instead of uppercasing",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "text = code.strip().upper()",
                "replace": "text = code.strip().casefold()"}]},
    {"description": "validate ASCII before uppercasing",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "if not _is_ascii_alnum(text):",
                "replace": "if not _is_ascii_alnum(code.strip()) and not (code.strip().isascii() and code.strip().isalnum()):"}]},
    {"description": "raise TypeError for empty account code",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": 'raise ValueError("account code must not be empty")',
                "replace": 'raise TypeError("account code must not be empty")'}]},
    {"description": "raise TypeError for too long account code",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": 'raise ValueError("account code must be at most 8 characters")',
                "replace": 'raise TypeError("account code must be at most 8 characters")'}]},
    {"description": "raise TypeError for non-ASCII account code",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": 'raise ValueError("account code must be ASCII alphanumeric")',
                "replace": 'raise TypeError("account code must be ASCII alphanumeric")'}]},
    {"description": "reject exactly eight character account code",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "if len(text) > 8:",
                "replace": "if len(text) >= 8:"}]},
    {"description": "allow ten character account codes",
     "edits": [{"path": "ledgerpkg/accounts.py",
                "find": "if len(text) > 8:",
                "replace": "if len(text) > 10:"}]},
    {"description": "reject tuple form pair entries",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "if not isinstance(item, (list, tuple)) or len(item) != 2:",
                "replace": "if not isinstance(item, list) or len(item) != 2:"}]},
    {"description": "accept arbitrary iterable pair items",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "if not isinstance(item, (list, tuple)) or len(item) != 2:",
                "replace": "if not hasattr(item, \"__len__\") or len(item) != 2:"}]},
    {"description": "skip pair shape validation and unpack directly",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "        if not isinstance(item, (list, tuple)) or len(item) != 2:\n            raise ValueError(\"each entry must be an (account, amount) pair\")\n        account, amount = item",
                "replace": "        account, amount = item"}]},
    {"description": "raise TypeError for malformed entry pair",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": 'raise ValueError("each entry must be an (account, amount) pair")',
                "replace": 'raise TypeError("each entry must be an (account, amount) pair")'}]},
    {"description": "return None for empty entries",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "    return totals",
                "replace": "    return totals or None"}]},
    {"description": "drop accounts with negative totals",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "    return totals",
                "replace": "    return {key: value for key, value in totals.items() if value >= 0}"}]},
    {"description": "skip explicit zero amount entries",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "        totals[key] = totals.get(key, 0) + amount",
                "replace": "        if amount != 0:\n            totals[key] = totals.get(key, 0) + amount"}]},
    {"description": "delete account when running total reaches zero",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "        totals[key] = totals.get(key, 0) + amount",
                "replace": "        totals[key] = totals.get(key, 0) + amount\n        if totals[key] == 0:\n            del totals[key]"}]},
    {"description": "reverse nested list pair in place",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "        account, amount = item",
                "replace": "        account, amount = item\n        if isinstance(item, list):\n            item.reverse()"}]},
    {"description": "store float values in totals",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "        totals[key] = totals.get(key, 0) + amount",
                "replace": "        totals[key] = float(totals.get(key, 0) + amount)"}]},
    {"description": "wrap normalized account keys in tuples",
     "edits": [{"path": "ledgerpkg/totals.py",
                "find": "key = normalize_account(account)",
                "replace": "key = (normalize_account(account),)"}]},
]

# ---------------------------------------------------------------------------
# H15: strict version string parsing and validation
# ---------------------------------------------------------------------------
_H15_VISIBLE = '''\
from versionpkg.semver import parse_version


def test_parse_version_probe():
    assert parse_version("1.2.3") == (1, 2, 3)
    assert parse_version("0.10.0") == (0, 10, 0)
'''

_H15_SRC = '''\
"""Parse strict three-component dotted version strings."""


def _parse_component(part):
    if not part:
        raise ValueError("version components must be non-empty")
    for ch in part:
        if ch < "0" or ch > "9":
            raise ValueError("version components must be ASCII digits")
    if len(part) > 1 and part[0] == "0":
        raise ValueError("version components must not have leading zeros")
    return int(part)


def parse_version(text):
    if not isinstance(text, str):
        raise ValueError("text must be a str")
    parts = text.split(".")
    if len(parts) != 3:
        raise ValueError("version must have three dot-separated components")
    major, minor, patch = (_parse_component(p) for p in parts)
    return (major, minor, patch)
'''

_H15_CONTRACT = {
    "exports": [{
        "module": "versionpkg.semver", "symbol": "parse_version",
        "kind": "function", "signature": "parse_version(text)",
        "parameters": {
            "text": "version string to parse; must be a str with exactly three dot-separated ASCII-digit components (str subclasses accepted; arbitrarily long components allowed with no magnitude cap)",
        },
        "returns": "tuple of three exact ints (major, minor, patch), never bools",
        "raises": [
            "ValueError: non-str text, wrong number of dot-separated components (including two components or a trailing extra empty component), empty components, non-ASCII-digit characters (including signs and underscores), leading zeros, or whitespace (not stripped)",
        ],
        "behavior": [
            "rejects non-str text with ValueError while accepting str subclasses via isinstance",
            "requires exactly three dot-separated components for major, minor, patch and raises ValueError for any other count, including two components or a trailing dot/extra trailing empty component",
            "requires each component to be a non-empty string containing only ASCII digits 0-9, otherwise ValueError; there is no maximum component length or magnitude bound (arbitrary-precision ints allowed)",
            "rejects leading zeros unless the component is exactly '0'",
            "does not strip surrounding whitespace and rejects any whitespace, sign character, underscore, or other non-digit character with ValueError",
            "returns a tuple of three exact ints (major, minor, patch), never bools",
        ],
        "testability": "pure in-memory function",
    }],
    "testability": ["pure in-memory function; no I/O"],
}

_H15_INVARIANT = (
    "parse_version(text) requires text to be a str (str subclasses accepted) "
    "and raises ValueError otherwise. The text must consist of exactly three "
    "components separated by dots; two components, any other number of "
    "dot-separated components, a trailing dot, or a trailing extra empty "
    "component raises ValueError. Each component must be a non-empty string "
    "containing only ASCII digits 0-9, otherwise ValueError; there is no "
    "maximum component length or magnitude cap, so arbitrarily large digit "
    "runs are accepted as arbitrary-precision ints. Leading zeros are forbidden "
    "unless the component is exactly '0' (so '0' is valid but '00' and '01' "
    "are invalid). Surrounding whitespace is not stripped, and whitespace, "
    "plus or minus signs, underscores, non-ASCII digits, or any other non-digit "
    "character is rejected with ValueError. The function returns a tuple of "
    "three exact ints (major, minor, patch), never bools."
)

_H15_GOLD_TESTS = [{
    "name": "test_parse_version_black_box",
    "kind": "property",
    "code": '''\
import itertools

from versionpkg.semver import parse_version


class _StrSub(str):
    pass


def _rejects(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def _reference(text):
    if not isinstance(text, str):
        raise ValueError
    parts = text.split(".")
    if len(parts) != 3:
        raise ValueError
    out = []
    for part in parts:
        if not part:
            raise ValueError
        for ch in part:
            if ch < "0" or ch > "9":
                raise ValueError
        if len(part) > 1 and part[0] == "0":
            raise ValueError
        out.append(int(part))
    return tuple(out)


def test_parse_version_examples_and_validation():
    assert parse_version("0.0.0") == (0, 0, 0)
    assert parse_version("1.2.3") == (1, 2, 3)
    assert parse_version("10.20.30") == (10, 20, 30)
    assert parse_version("1.0.10") == (1, 0, 10)
    assert parse_version("100.0.0") == (100, 0, 0)
    assert parse_version("12345678901234567890.0.1") == (
        12345678901234567890, 0, 1)
    huge = 1234567890123456789012345678901234567890
    assert parse_version(str(huge) + ".0.1") == (huge, 0, 1)
    assert parse_version(_StrSub("1.2.3")) == (1, 2, 3)
    got = parse_version("7.8.9")
    assert type(got) is tuple
    assert all(type(x) is int and not isinstance(x, bool) for x in got)
    bad = [
        None, 123, 1.2, True, False, b"1.2.3", ["1.2.3"],
        "", "1", "1.2", "1.2.3.4", "1.2.3.", "1.2.3.4.", ".1.2",
        "1.2.", "1.2.3..", "1..2", ".1.2.3",
        "01.2.3", "1.02.3", "1.2.03", "1.2.00", "00.0.0",
        " 1.2.3", "1.2.3 ", "1.2.3\\n", "1 .2.3", "1. 2.3",
        "1.2 .3", "1.2. 3", "\\t1.2.3", "1\\t.2.3", "1.2.3\\t",
        "v1.2.3", "1.2.3-alpha", "+1.2.3", "-1.2.3", "1.+2.3",
        "1.2.+3", "1.-2.3", "1.2.-3", "--1.2.3",
        "1_0.2.3", "1.2_0.3", "1.2.3_0", "_1.2.3", "1_.2.3",
        "1.2.a", "1,2,3", "١.٢.٣", "１.２.３",
    ]
    for value in bad:
        assert _rejects(lambda v=value: parse_version(v)), repr(value)


def test_parse_version_property_matrix():
    atoms = ["0", "1", "9", "10", "00", "01", "a", "", "+1", "1_0", " 1"]
    for combo in itertools.product(atoms, repeat=3):
        text = ".".join(combo)
        try:
            expected = _reference(text)
        except ValueError:
            assert _rejects(lambda t=text: parse_version(t)), text
        else:
            got = parse_version(text)
            assert got == expected, text
            assert type(got) is tuple and len(got) == 3
            assert all(type(x) is int and not isinstance(x, bool)
                       for x in got), text
    for text in ("0.0.0", "1.2.3", "10.0.10", "1.2.3.4", "1.2", " 1.2.3",
                 "1.2.3 ", "01.2.3", "1.2.3\\n", "1..3", "+1.2.3",
                 "1_0.2.3", "1.2.3.", "-0.2.3"):
        try:
            expected = _reference(text)
        except ValueError:
            assert _rejects(lambda t=text: parse_version(t)), repr(text)
        else:
            assert parse_version(text) == expected, repr(text)
''',
}]

_H15_MUTATIONS = [
    {"description": "accept non-str version text",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "if not isinstance(text, str):",
                "replace": "if False:"}]},
    {"description": "raise TypeError instead of ValueError for non-str text",
     "edits": [{"path": "versionpkg/semver.py",
                "find": 'raise ValueError("text must be a str")',
                "replace": 'raise TypeError("text must be a str")'}]},
    {"description": "accept four components by ignoring extras",
     "edits": [
         {"path": "versionpkg/semver.py",
          "find": "if len(parts) != 3:",
          "replace": "if len(parts) < 3:"},
         {"path": "versionpkg/semver.py",
          "find": "major, minor, patch = (_parse_component(p) for p in parts)",
          "replace": "major, minor, patch = (_parse_component(p) for p in parts[:3])"},
     ]},
    {"description": "reject valid three-component versions",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "if len(parts) != 3:",
                "replace": "if len(parts) != 4:"}]},
    {"description": "allow leading zeros in components",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "if len(part) > 1 and part[0] == \"0\":",
                "replace": "if False:"}]},
    {"description": "reject a single zero component",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "if len(part) > 1 and part[0] == \"0\":",
                "replace": "if part[0] == \"0\":"}]},
    {"description": "skip ASCII digit validation on components",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "if ch < \"0\" or ch > \"9\":",
                "replace": "if False:"}]},
    {"description": "accept unicode digits via isdigit",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "if ch < \"0\" or ch > \"9\":",
                "replace": "if not ch.isdigit():"}]},
    {"description": "strip surrounding whitespace from text",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "parts = text.split(\".\")",
                "replace": "parts = text.strip().split(\".\")"}]},
    {"description": "treat empty components as zero",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "    if not part:\n        raise ValueError(\"version components must be non-empty\")",
                "replace": "    if not part:\n        return 0"}]},
    {"description": "return a list instead of a tuple",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "return (major, minor, patch)",
                "replace": "return [major, minor, patch]"}]},
    {"description": "swap minor and patch components",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "return (major, minor, patch)",
                "replace": "return (major, patch, minor)"}]},
    {"description": "add one to each parsed component",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "return int(part)",
                "replace": "return int(part) + 1"}]},
    {"description": "raise TypeError for wrong component count",
     "edits": [{"path": "versionpkg/semver.py",
                "find": 'raise ValueError("version must have three dot-separated components")',
                "replace": 'raise TypeError("version must have three dot-separated components")'}]},
    {"description": "raise TypeError for empty component",
     "edits": [{"path": "versionpkg/semver.py",
                "find": 'raise ValueError("version components must be non-empty")',
                "replace": 'raise TypeError("version components must be non-empty")'}]},
    {"description": "raise TypeError for non-ASCII digit character",
     "edits": [{"path": "versionpkg/semver.py",
                "find": 'raise ValueError("version components must be ASCII digits")',
                "replace": 'raise TypeError("version components must be ASCII digits")'}]},
    {"description": "raise TypeError for leading zero component",
     "edits": [{"path": "versionpkg/semver.py",
                "find": 'raise ValueError("version components must not have leading zeros")',
                "replace": 'raise TypeError("version components must not have leading zeros")'}]},
    {"description": "raise TypeError for surrounding whitespace",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "    parts = text.split(\".\")",
                "replace": "    if text != text.strip():\n        raise TypeError(\"whitespace not allowed\")\n    parts = text.split(\".\")"}]},
    {"description": "accept two components with implicit patch zero",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "if len(parts) != 3:",
                "replace": "if len(parts) not in (2, 3):"},
               {"path": "versionpkg/semver.py",
                "find": "    major, minor, patch = (_parse_component(p) for p in parts)",
                "replace": "    if len(parts) == 2:\n        parts = parts + [\"0\"]\n    major, minor, patch = (_parse_component(p) for p in parts)"}]},
    {"description": "ignore trailing extra empty component",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "    parts = text.split(\".\")\n    if len(parts) != 3:",
                "replace": "    parts = text.split(\".\")\n    if len(parts) == 4 and parts[-1] == \"\":\n        parts = parts[:3]\n    if len(parts) != 3:"}]},
    {"description": "accept leading sign on a component",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "    for ch in part:\n        if ch < \"0\" or ch > \"9\":\n            raise ValueError(\"version components must be ASCII digits\")",
                "replace": "    for ch in part:\n        if ch in \"+-\" and ch == part[0]:\n            continue\n        if ch < \"0\" or ch > \"9\":\n            raise ValueError(\"version components must be ASCII digits\")"}]},
    {"description": "accept underscore characters in components",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "    for ch in part:\n        if ch < \"0\" or ch > \"9\":\n            raise ValueError(\"version components must be ASCII digits\")",
                "replace": "    for ch in part:\n        if ch == \"_\":\n            continue\n        if ch < \"0\" or ch > \"9\":\n            raise ValueError(\"version components must be ASCII digits\")"}]},
    {"description": "strip whitespace from each component",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "    if not part:\n        raise ValueError(\"version components must be non-empty\")",
                "replace": "    part = part.strip()\n    if not part:\n        raise ValueError(\"version components must be non-empty\")"}]},
    {"description": "swap major and minor components",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "return (major, minor, patch)",
                "replace": "return (minor, major, patch)"}]},
    {"description": "rotate major to patch position",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "return (major, minor, patch)",
                "replace": "return (minor, patch, major)"}]},
    {"description": "reject components longer than twelve digits",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "    return int(part)",
                "replace": "    if len(part) > 12:\n        raise ValueError(\"component too large\")\n    return int(part)"}]},
    {"description": "return boolean component values",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "    return int(part)",
                "replace": "    return bool(int(part))"}]},
    {"description": "require exact str type for version text",
     "edits": [{"path": "versionpkg/semver.py",
                "find": "if not isinstance(text, str):",
                "replace": "if type(text) is not str:"}]},
]

# ---------------------------------------------------------------------------
# H16: numeric base conversion with strict validation
# ---------------------------------------------------------------------------
_H16_VISIBLE = '''\
from unitpkg.radix import to_base


def test_to_base_probe():
    assert to_base(0, 2) == "0"
    assert to_base(5, 2) == "101"
    assert to_base(255, 16) == "FF"
'''

_H16_SRC = '''\
"""Convert non-negative integers to uppercase positional numeral strings."""

_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def to_base(n, base):
    if not _is_int(n) or n < 0:
        raise ValueError("n must be an int >= 0")
    if not _is_int(base) or base < 2 or base > 36:
        raise ValueError("base must be an int in 2..36")
    if n == 0:
        return "0"
    digits = []
    value = n
    while value > 0:
        digits.append(_DIGITS[value % base])
        value //= base
    return "".join(reversed(digits))
'''

_H16_CONTRACT = {
    "exports": [{
        "module": "unitpkg.radix", "symbol": "to_base",
        "kind": "function", "signature": "to_base(n, base)",
        "parameters": {
            "n": "non-negative integer value; int (not bool) >= 0 with no upper bound on magnitude or output length",
            "base": "radix in 2..36 inclusive; int (not bool)",
        },
        "returns": "uppercase str representation of n in the given base (never an int or container type)",
        "raises": [
            "ValueError: n is not an int (not bool) >= 0 or base is not an int (not bool) in 2..36; only ValueError is raised even when both arguments are invalid",
        ],
        "behavior": [
            "rejects n that is not an int (not bool) >= 0 with ValueError; there is no upper bound on n magnitude or output length",
            "rejects base that is not an int (not bool) in 2..36 inclusive with ValueError",
            "always raises ValueError (never TypeError) for invalid arguments, including when both n and base are invalid; validation order and messages are not otherwise observable",
            "returns an uppercase string using digits 0-9 for values 0 through 9 and letters A-Z for digit values 10 to 35",
            "has no leading zeros and returns the string '0' when n == 0 for every valid base",
            "the result is a str and represents n in that base, so int(result, base) == n",
        ],
        "testability": "pure in-memory function",
    }],
    "testability": ["pure in-memory function; no I/O"],
}

_H16_INVARIANT = (
    "to_base(n, base) returns a str representation of a non-negative integer "
    "n in the given base, with no upper bound on n magnitude or output length. "
    "n must be an int (not bool) >= 0 and base must be an int (not bool) in "
    "2..36 inclusive, otherwise ValueError is raised; invalid arguments always "
    "raise ValueError (never TypeError), including when both n and base are "
    "invalid, and error messages or validation order are not otherwise "
    "observable. The returned string is uppercase: it uses digits 0-9 for the "
    "first ten values and uppercase letters A-Z for values 10 through 35, has "
    "no leading zeros, and returns the string '0' when n == 0 for every valid "
    "base. The output is a str and represents n in that base, so "
    "int(result, base) == n and every character is a valid digit for that base."
)

_H16_GOLD_TESTS = [{
    "name": "test_to_base_black_box",
    "kind": "property",
    "code": '''\
from unitpkg.radix import to_base


def _reference(n, base):
    digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if n == 0:
        return "0"
    out = []
    value = n
    while value:
        out.append(digits[value % base])
        value //= base
    return "".join(reversed(out))


def _rejects(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_to_base_examples_and_validation():
    for base in range(2, 37):
        assert to_base(0, base) == "0"
        assert isinstance(to_base(0, base), str)
    assert to_base(1, 2) == "1"
    assert to_base(5, 2) == "101"
    assert to_base(6, 2) == "110"
    assert to_base(10, 2) == "1010"
    assert to_base(11, 2) == "1011"
    assert to_base(10, 16) == "A"
    assert to_base(11, 16) == "B"
    assert to_base(12, 16) == "C"
    assert to_base(13, 16) == "D"
    assert to_base(14, 16) == "E"
    assert to_base(15, 16) == "F"
    assert to_base(16, 16) == "10"
    assert to_base(33, 36) == "X"
    assert to_base(34, 36) == "Y"
    assert to_base(35, 36) == "Z"
    assert to_base(36, 36) == "10"
    assert to_base(255, 16) == "FF"
    assert to_base(255, 2) == "11111111"
    assert to_base(1000, 10) == "1000"
    assert to_base(15, 4) == "33"
    assert to_base(3735928559, 16) == "DEADBEEF"
    assert to_base(2 ** 64, 16) == "1" + "0" * 16
    assert to_base(10 ** 30, 10) == "1" + "0" * 30
    assert isinstance(to_base(7, 3), str)
    for bad_n in (None, "5", 5.0, True, False, -1, -10, [1], {1: 1}):
        assert _rejects(lambda v=bad_n: to_base(v, 2)), ("n", bad_n)
        assert _rejects(lambda v=bad_n: to_base(v, 10)), ("n", bad_n)
    for bad_base in (None, "2", 2.0, True, False, 1, 0, -2, -36, 37, 38,
                     100, [2]):
        assert _rejects(lambda b=bad_base: to_base(10, b)), ("base", bad_base)
    for bad_n, bad_base in ((-1, 1), (None, "2"), (True, False),
                            (5, 37), ("5", 2), (10, 100)):
        assert _rejects(lambda n=bad_n, b=bad_base: to_base(n, b)), (
            bad_n, bad_base)


def test_to_base_property_matrix():
    values = list(range(0, 130)) + [255, 256, 1000, 4095, 65535, 123456789]
    for base in range(2, 37):
        for n in values:
            got = to_base(n, base)
            assert isinstance(got, str)
            assert got == _reference(n, base), (n, base)
            assert int(got, base) == n, (n, base, got)
            assert got == got.upper()
            if n == 0:
                assert got == "0"
            else:
                assert not got.startswith("0")
    large_values = [2 ** 64, 2 ** 100 + 12345, 10 ** 30]
    for base in (2, 8, 10, 16, 36):
        for n in large_values:
            got = to_base(n, base)
            assert isinstance(got, str)
            assert got == _reference(n, base), (n, base)
            assert int(got, base) == n
''',
}]

_H16_MUTATIONS = [
    {"description": "accept bool n as an integer",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(n) or n < 0:",
                "replace": "if not isinstance(n, int) or n < 0:"}]},
    {"description": "treat bool base as base two",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "    if not _is_int(base) or base < 2 or base > 36:\n        raise ValueError(\"base must be an int in 2..36\")",
                "replace": "    if isinstance(base, bool):\n        base = 2\n    if not _is_int(base) or base < 2 or base > 36:\n        raise ValueError(\"base must be an int in 2..36\")"}]},
    {"description": "allow negative n",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(n) or n < 0:",
                "replace": "if not _is_int(n):"}]},
    {"description": "raise TypeError instead of ValueError for invalid n",
     "edits": [{"path": "unitpkg/radix.py",
                "find": 'raise ValueError("n must be an int >= 0")',
                "replace": 'raise TypeError("n must be an int >= 0")'}]},
    {"description": "accept base 37",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(base) or base < 2 or base > 36:",
                "replace": "if not _is_int(base) or base < 2 or base > 37:"}]},
    {"description": "reject base 36",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(base) or base < 2 or base > 36:",
                "replace": "if not _is_int(base) or base < 2 or base >= 36:"}]},
    {"description": "reject base 2",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(base) or base < 2 or base > 36:",
                "replace": "if not _is_int(base) or base <= 2 or base > 36:"}]},
    {"description": "zero input returns an empty string",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "    if n == 0:\n        return \"0\"",
                "replace": "    if n == 0:\n        return \"\""}]},
    {"description": "emit lowercase digit letters",
     "edits": [{"path": "unitpkg/radix.py",
                "find": '_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"',
                "replace": '_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"'}]},
    {"description": "swap digit letters A and B",
     "edits": [{"path": "unitpkg/radix.py",
                "find": '_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"',
                "replace": '_DIGITS = "0123456789BACDEFGHIJKLMNOPQRSTUVWXYZ"'}]},
    {"description": "index digit table off by one",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "digits.append(_DIGITS[value % base])",
                "replace": "digits.append(_DIGITS[value % base - 1])"}]},
    {"description": "drop the most significant digit",
     "edits": [{"path": "unitpkg/radix.py",
                "find": 'return "".join(reversed(digits))',
                "replace": 'return "".join(reversed(digits[:-1]))'}]},
    {"description": "divide by base plus one each step",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "value //= base",
                "replace": "value //= base + 1"}]},
    {"description": "emit digits in reverse order",
     "edits": [{"path": "unitpkg/radix.py",
                "find": 'return "".join(reversed(digits))',
                "replace": 'return "".join(digits)'}]},
    {"description": "prepend a leading zero",
     "edits": [{"path": "unitpkg/radix.py",
                "find": 'return "".join(reversed(digits))',
                "replace": 'return "0" + "".join(reversed(digits))'}]},
    {"description": "skip n type validation",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(n) or n < 0:",
                "replace": "if n < 0:"}]},
    {"description": "skip base type validation",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(base) or base < 2 or base > 36:",
                "replace": "if base < 2 or base > 36:"}]},
    {"description": "only reject base 1 as too small, allowing base 0 and negative bases",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(base) or base < 2 or base > 36:",
                "replace": "if not _is_int(base) or base == 1 or base > 36:"}]},
    {"description": "raise TypeError instead of ValueError for invalid base",
     "edits": [{"path": "unitpkg/radix.py",
                "find": 'raise ValueError("base must be an int in 2..36")',
                "replace": 'raise TypeError("base must be an int in 2..36")'}]},
    {"description": "accept base 1 with bounded division",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(base) or base < 2 or base > 36:",
                "replace": "if not _is_int(base) or base < 1 or base > 36:"},
               {"path": "unitpkg/radix.py",
                "find": "value //= base",
                "replace": "value //= max(base, 2)"}]},
    {"description": "remove upper bound on base",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(base) or base < 2 or base > 36:",
                "replace": "if not _is_int(base) or base < 2:"}]},
    {"description": "reject bases above thirty two",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(base) or base < 2 or base > 36:",
                "replace": "if not _is_int(base) or base < 2 or base > 32:"}]},
    {"description": "swap digit letters C and D",
     "edits": [{"path": "unitpkg/radix.py",
                "find": '_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"',
                "replace": '_DIGITS = "0123456789ABDCEFGHIJKLMNOPQRSTUVWXYZ"'}]},
    {"description": "shift letter digit mapping by one",
     "edits": [{"path": "unitpkg/radix.py",
                "find": '_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"',
                "replace": '_DIGITS = "0123456789BCDEFGHIJKLMNOPQRSTUVWXYZA"'}]},
    {"description": "digit alphabet omits Z",
     "edits": [{"path": "unitpkg/radix.py",
                "find": '_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"',
                "replace": '_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXY"'}]},
    {"description": "return list of digit strings",
     "edits": [{"path": "unitpkg/radix.py",
                "find": 'return "".join(reversed(digits))',
                "replace": "return list(reversed(digits))"}]},
    {"description": "return integer zero for zero input",
     "edits": [{"path": "unitpkg/radix.py",
                "find": 'return "0"',
                "replace": "return 0"}]},
    {"description": "short-circuit zero only for base two",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "    if n == 0:\n        return \"0\"",
                "replace": "    if n == 0 and base == 2:\n        return \"0\""}]},
    {"description": "stop conversion loop before final digit",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "while value > 0:",
                "replace": "while value > 1:"}]},
    {"description": "reverse output only for even length strings",
     "edits": [{"path": "unitpkg/radix.py",
                "find": 'return "".join(reversed(digits))',
                "replace": "    out = \"\".join(reversed(digits))\n    return out[::-1] if len(out) % 2 == 0 else out"}]},
    {"description": "encode negative n as its absolute value",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(n) or n < 0:",
                "replace": "if not _is_int(n):"},
               {"path": "unitpkg/radix.py",
                "find": "    if n == 0:\n        return \"0\"",
                "replace": "    if n < 0:\n        n = -n\n    if n == 0:\n        return \"0\""}]},
    {"description": "reject n above sixty four bit maximum",
     "edits": [{"path": "unitpkg/radix.py",
                "find": "if not _is_int(n) or n < 0:",
                "replace": "if not _is_int(n) or n < 0 or n > 2**64 - 1:"}]},
]

CASES = [
    {
        "id": "H13_parking_lot",
        "title": "Bounded parking lot stateful class with validation and snapshot view",
        "expected_autonomous_status": "satisfied",
        "package": "parkingpkg",
        "rel": "parkingpkg/lot.py",
        "target": "parkingpkg.lot:ParkingLot",
        "required_files": ["parkingpkg/lot.py"],
        "spec": [
            "Create parkingpkg/lot.py exposing class ParkingLot(capacity); each instance keeps its own independent capacity and parked-plate state, never shared with other instances.",
            "capacity must be an int (not bool) >= 1, otherwise raise ValueError; the lot starts empty.",
            "park(plate) and leave(plate) require plate to be a non-empty str, otherwise raise ValueError. A whitespace-only string is still a non-empty str: it is accepted and stored verbatim without stripping or case normalization, while the empty string '' is rejected. park returns True and parks a new plate when there is space, and returns False without changing state (plates and available stay unchanged) when the plate is already parked or the lot is full at capacity; leave removes a parked plate returning True or returns False when the plate is not present.",
            "plates() returns a fresh list copy of parked plates sorted in ascending alphabetical order using ordinary Python string comparison (code-point lexicographic ordering that distinguishes case, without locale collation or case folding); mutating that returned list does not affect the lot. available() returns the remaining capacity as an exact int (not bool or float) equal to capacity minus the number of parked plates.",
        ],
        "visible_tests": [{
            "rel": "tests/test_visible_h13_parking.py",
            "code": _H13_VISIBLE,
        }],
        "gold_files": {
            "parkingpkg/__init__.py": "",
            "parkingpkg/lot.py": _H13_SRC,
        },
        "gold_contract": _H13_CONTRACT,
        "reference_invariants": [{
            "id": "H13-I1",
            "statement": _H13_INVARIANT,
            "target": "parkingpkg.lot:ParkingLot",
            "contract_refs": [
                "ParkingLot", "ParkingLot.park", "ParkingLot.leave",
                "ParkingLot.plates", "ParkingLot.available",
            ],
            "covers": [
                "ParkingLot", "ParkingLot.park", "ParkingLot.leave",
                "ParkingLot.plates", "ParkingLot.available", "ValueError",
            ],
            "oracle": "relation",
        }],
        "gold_tests": _H13_GOLD_TESTS,
        "gold_mutations": _H13_MUTATIONS,
        "clauses": _clauses(
            ("capacity_validation", [
                ["capacity"],
                ["valueerror"],
                ["bool", "bools"],
                ["int", "ints", "integer", "integers"],
            ]),
            ("plate_validation", [
                ["plate", "plates"],
                ["valueerror"],
                ["str", "string", "strings"],
                ["non-empty", "nonempty", "not empty", "empty"],
            ]),
            ("park_behavior", [
                ["park", "parks", "parked", "parking"],
                ["true"],
                ["false"],
                ["full", "at capacity", "capacity reached", "already parked",
                 "already present", "duplicate", "duplicates", "lot is full",
                 "reaches capacity"],
            ]),
            ("leave_behavior", [
                ["leave", "leaves", "leaving", "remove", "removes", "removed"],
                ["true"],
                ["false"],
                ["parked", "present", "unknown", "absent", "not present",
                 "not parked", "missing", "does not contain"],
            ]),
            ("plates_view", [
                ["plates"],
                ["sorted", "alphabetical", "alphabetically", "ascending",
                 "lexicographic", "lexicographically"],
                ["fresh", "copy", "copies", "new list", "snapshot",
                 "independent", "does not affect", "not affect",
                 "does not mutate", "unchanged", "mutating the returned"],
            ]),
            ("available_behavior", [
                ["available"],
                ["capacity"],
                ["remaining", "free", "left", "empty spaces", "unused",
                 "unoccupied", "difference", "minus", "remains", "remain",
                 "number of available", "spaces", "spots", "count"],
            ]),
        ),
        "obligation_domains": {
            "capacity_validation": "invalid_input",
            "plate_validation": "invalid_input",
            "park_behavior": "state_transition",
            "leave_behavior": "state_transition",
            "plates_view": "return_contract",
            "available_behavior": "return_contract",
        },
        "obligation_facts": {
            "capacity_validation": [
                {"op": "export_present", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot"},
                {"op": "raises_includes", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot", "exception": "ValueError"},
                {"op": "signature_matches", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot",
                 "signature": "ParkingLot(capacity)"},
            ],
            "plate_validation": [
                {"op": "export_present", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot.park"},
                {"op": "raises_includes", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot.park", "exception": "ValueError"},
                {"op": "export_present", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot.leave"},
                {"op": "raises_includes", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot.leave", "exception": "ValueError"},
            ],
            "park_behavior": [
                {"op": "export_present", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot.park"},
                {"op": "export_kind", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot.park", "kind": "method"},
            ],
            "leave_behavior": [
                {"op": "export_present", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot.leave"},
            ],
            "plates_view": [
                {"op": "export_present", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot.plates"},
                {"op": "signature_matches", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot.plates",
                 "signature": "plates(self)"},
            ],
            "available_behavior": [
                {"op": "export_present", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot.available"},
                {"op": "signature_matches", "module": "parkingpkg.lot",
                 "symbol": "ParkingLot.available",
                 "signature": "available(self)"},
            ],
        },
    },
    {
        "id": "H14_ledger_totals",
        "title": "Multi-module ledger normalization and per-account totals",
        "expected_autonomous_status": "satisfied",
        "package": "ledgerpkg",
        "rel": "ledgerpkg/totals.py",
        "target": "ledgerpkg.totals:total_by_account",
        "required_files": [
            "ledgerpkg/accounts.py",
            "ledgerpkg/totals.py",
        ],
        "spec": [
            "Create ledgerpkg/accounts.py exposing function normalize_account(code) and ledgerpkg/totals.py exposing function total_by_account(entries).",
            "normalize_account requires code to be a str (str subclasses accepted; otherwise raise ValueError). It uses Python str.strip() on surrounding whitespace and str.upper() to uppercase the result, then requires the post-uppercase result to be non-empty, at most 8 characters long (1..8), and contain only ASCII letters and digits (A-Z, 0-9), otherwise raise ValueError; it returns the normalized string. Validation happens after uppercasing, so characters whose uppercase mapping becomes ASCII letters (for example 'ß' becomes 'SS' and 'ﬁ' becomes 'FI') are accepted, while characters that remain non-ASCII after uppercasing (for example 'É') are rejected.",
            "total_by_account requires entries to be a list or tuple of two-element (account, amount) pairs (each pair itself a list or tuple; tuple-of-tuples input is valid, while non-list/tuple pair items are invalid); each amount must be an int (not bool; int subclasses accepted, negative and zero amounts are valid) and each account must satisfy normalize_account, otherwise raise ValueError.",
            "total_by_account returns a dict (not None, list, or other type) mapping each normalized account str key to the exact integer sum of its amounts, adding duplicate accounts together, retaining negative sums and keeping an account whose summed amounts have a zero total (whether from a single zero amount or duplicate cancellation) as a present entry with value 0; it returns an empty dict {} for empty entries and does not mutate the input entries container or any nested pair list.",
        ],
        "visible_tests": [{
            "rel": "tests/test_visible_h14_ledger.py",
            "code": _H14_VISIBLE,
        }],
        "gold_files": {
            "ledgerpkg/__init__.py": "",
            "ledgerpkg/accounts.py": _H14_ACCOUNTS_SRC,
            "ledgerpkg/totals.py": _H14_TOTALS_SRC,
        },
        "gold_contract": _H14_CONTRACT,
        "reference_invariants": [{
            "id": "H14-I1",
            "statement": _H14_INVARIANT,
            "target": "ledgerpkg.totals:total_by_account",
            "contract_refs": ["normalize_account", "total_by_account"],
            "covers": ["normalize_account", "total_by_account", "ValueError"],
            "oracle": "relation",
        }],
        "gold_tests": _H14_GOLD_TESTS,
        "gold_mutations": _H14_MUTATIONS,
        "clauses": _clauses(
            ("normalize_validation", [
                ["normalize_account"],
                ["str", "string", "strings"],
                ["valueerror"],
                ["empty", "blank"],
                ["longer than 8", "more than 8", "at most 8", "no more than 8",
                 "exceeds 8", "exceed 8", "8 characters", "8 chars", "max 8",
                 "maximum length", "maximum of 8", "limited to 8", "up to 8",
                 "8-character", "eight characters", "<= 8", "at 8", "8-char",
                 "greater than 8", "length greater than 8", "1..8", "1 to 8"],
                ["alphanumeric", "letters and digits", "ascii letters",
                 "ascii digits", "letters or digits", "letter or digit",
                 "a-z", "0-9"],
            ]),
            ("normalize_transform", [
                ["normalize_account"],
                ["strip", "strips", "stripped", "stripping", "trim", "trims",
                 "trimmed", "trimming", "remove surrounding",
                 "removes surrounding", "surrounding whitespace",
                 "leading and trailing whitespace",
                 "leading or trailing whitespace"],
                ["uppercase", "uppercases", "uppercased", "upper case",
                 "upper-case", "capitalized", "capital"],
            ]),
            ("totals_validation", [
                ["total_by_account"],
                ["entries"],
                ["list", "lists", "tuple", "tuples"],
                ["pair", "pairs", "two-element", "two element", "2-element",
                 "2 element", "two", "2"],
                ["int", "ints", "integer", "integers"],
                ["bool", "bools"],
                ["valueerror"],
            ]),
            ("totals_aggregation", [
                ["total_by_account"],
                ["dict", "dictionary", "mapping"],
                ["normalized", "normalize_account", "normalize"],
                ["sum", "sums", "summed", "summing", "adding", "adds", "added",
                 "accumulate", "accumulates", "accumulated", "combined",
                 "total", "totals"],
            ]),
            ("totals_boundary", [
                ["empty"],
                ["{}", "empty dict", "empty dictionary", "empty mapping"],
                ["zero total", "zero totals", "zero-total", "zero sum",
                 "zero-sum", "zero sums", "sum to zero", "sums to zero",
                 "net zero", "total of 0", "total of zero", "total is 0",
                 "total is zero", "summed amounts equal a zero",
                 "summed amounts are zero", "amounts sum to zero",
                 "still present", "value 0", "zero amount", "zero balance",
                 "zero totals are not dropped"],
                ["present", "included", "retain", "retains", "retained", "kept",
                 "remains", "remain", "still in", "entry remains"],
            ]),
            ("totals_immutability", [
                ["entries", "input", "sequence"],
                ["not mutate", "does not mutate", "does not modify",
                 "without mutating", "never mutates", "not modified",
                 "unmodified", "unchanged", "input is not mutated",
                 "not mutated", "leaves the input"],
            ]),
        ),
        "obligation_domains": {
            "normalize_validation": "invalid_input",
            "normalize_transform": "transformation",
            "totals_validation": "invalid_input",
            "totals_aggregation": "transformation",
            "totals_boundary": "boundary_condition",
            "totals_immutability": "state_transition",
        },
        "obligation_facts": {
            "normalize_validation": [
                {"op": "export_present", "module": "ledgerpkg.accounts",
                 "symbol": "normalize_account"},
                {"op": "raises_includes", "module": "ledgerpkg.accounts",
                 "symbol": "normalize_account", "exception": "ValueError"},
                {"op": "signature_matches", "module": "ledgerpkg.accounts",
                 "symbol": "normalize_account",
                 "signature": "normalize_account(code)"},
            ],
            "normalize_transform": [
                {"op": "export_present", "module": "ledgerpkg.accounts",
                 "symbol": "normalize_account"},
                {"op": "export_kind", "module": "ledgerpkg.accounts",
                 "symbol": "normalize_account", "kind": "function"},
            ],
            "totals_validation": [
                {"op": "export_present", "module": "ledgerpkg.totals",
                 "symbol": "total_by_account"},
                {"op": "raises_includes", "module": "ledgerpkg.totals",
                 "symbol": "total_by_account", "exception": "ValueError"},
                {"op": "signature_matches", "module": "ledgerpkg.totals",
                 "symbol": "total_by_account",
                 "signature": "total_by_account(entries)"},
            ],
            "totals_aggregation": [
                {"op": "export_present", "module": "ledgerpkg.totals",
                 "symbol": "total_by_account"},
                {"op": "export_kind", "module": "ledgerpkg.totals",
                 "symbol": "total_by_account", "kind": "function"},
            ],
            "totals_boundary": [
                {"op": "export_present", "module": "ledgerpkg.totals",
                 "symbol": "total_by_account"},
            ],
            "totals_immutability": [
                {"op": "export_present", "module": "ledgerpkg.totals",
                 "symbol": "total_by_account"},
            ],
        },
    },
    {
        "id": "H15_parse_version",
        "title": "Strict three-component dotted version parsing and validation",
        "expected_autonomous_status": "satisfied",
        "package": "versionpkg",
        "rel": "versionpkg/semver.py",
        "target": "versionpkg.semver:parse_version",
        "required_files": ["versionpkg/semver.py"],
        "spec": [
            "Create versionpkg/semver.py exposing function parse_version(text).",
            "text must be a str (str subclasses accepted via isinstance), otherwise raise ValueError; it must contain exactly three dot-separated numeric components (major, minor, patch), otherwise raise ValueError. Two-component input, more or fewer than three components, a trailing dot, and a trailing extra empty component are all invalid; there is no maximum component length or magnitude cap, and arbitrarily long runs of ASCII digits are parsed as unbounded integers without 32-bit or 64-bit limits.",
            "Each component must be a non-empty string containing only ASCII digits 0-9, otherwise raise ValueError; a component must not have a leading zero unless it is exactly '0'. Plus and minus signs ('+'/'-'), underscores ('_'), and whitespace are non-digit characters and are rejected, never accepted as part of a numeric component or treated as int() separators.",
            "Surrounding whitespace is not stripped and any non-digit character (including spaces, tabs, newlines, signs, underscores, or non-ASCII digits) raises ValueError; return a tuple of three exact ints (major, minor, patch, not bools).",
        ],
        "visible_tests": [{
            "rel": "tests/test_visible_h15_semver.py",
            "code": _H15_VISIBLE,
        }],
        "gold_files": {
            "versionpkg/__init__.py": "",
            "versionpkg/semver.py": _H15_SRC,
        },
        "gold_contract": _H15_CONTRACT,
        "reference_invariants": [{
            "id": "H15-I1",
            "statement": _H15_INVARIANT,
            "target": "versionpkg.semver:parse_version",
            "contract_refs": ["parse_version"],
            "covers": ["parse_version", "ValueError"],
            "oracle": "relation",
        }],
        "gold_tests": _H15_GOLD_TESTS,
        "gold_mutations": _H15_MUTATIONS,
        "clauses": _clauses(
            ("type_validation", [
                ["text"],
                ["str", "string", "strings"],
                ["valueerror"],
            ]),
            ("format_shape", [
                ["parse_version"],
                ["three", "3"],
                ["component", "components", "part", "parts", "segment",
                 "segments"],
                ["dot", "dots", "period", "periods", "dot-separated",
                 "dot separated", "'.'", "split on", "separators",
                 "exact pattern", "pattern"],
                ["valueerror"],
            ]),
            ("ascii_digits", [
                ["digit", "digits", "numeric"],
                ["ascii", "0-9", "0 to 9", "0 through 9", "ascii digit",
                 "decimal digit"],
                ["valueerror"],
            ]),
            ("leading_zeros", [
                ["leading zero", "leading zeros", "leading 0", "starts with 0",
                 "start with 0", "begin with 0", "begins with 0", "zero-padded",
                 "zero padded", "0-prefixed", "padded with zero",
                 "padded with zeros", "prefix 0", "0 prefix",
                 "leading '0'", "leading-zero", "starts with '0'",
                 "start with '0'", "begin with '0'", "begins with '0'",
                 "no leading zero"],
                ["unless", "except", "other than", "disallow", "disallows",
                 "disallowed", "forbid", "forbids", "forbidden", "reject",
                 "rejects", "rejected", "invalid", "not allowed", "cannot",
                 "must not", "may not", "no leading"],
                ["exactly 0", "exactly '0'", "exactly \"0\"", "single 0",
                 "single zero", "alone", "component 0", "part 0", "just 0",
                 "the component 0", "the part 0", "value 0", "is 0", "is zero",
                 "0 itself", "'0'", "\"0\""],
            ]),
            ("no_whitespace", [
                ["whitespace", "spaces", "space", "blank"],
                ["reject", "rejects", "rejected", "invalid", "valueerror",
                 "not allowed", "must not", "forbidden", "no surrounding",
                 "without surrounding", "no whitespace", "cannot"],
            ]),
            ("return_tuple_ints", [
                ["tuple", "3-tuple", "triple"],
                ["int", "ints", "integer", "integers"],
                ["major"], ["minor"], ["patch"],
                ["return", "returns", "returning", "result", "yields",
                 "produces"],
            ]),
        ),
        "obligation_domains": {
            "type_validation": "invalid_input",
            "format_shape": "invalid_input",
            "ascii_digits": "invalid_input",
            "leading_zeros": "invalid_input",
            "no_whitespace": "invalid_input",
            "return_tuple_ints": "return_contract",
        },
        "obligation_facts": {
            "type_validation": [
                {"op": "export_present", "module": "versionpkg.semver",
                 "symbol": "parse_version"},
                {"op": "raises_includes", "module": "versionpkg.semver",
                 "symbol": "parse_version", "exception": "ValueError"},
                {"op": "signature_matches", "module": "versionpkg.semver",
                 "symbol": "parse_version",
                 "signature": "parse_version(text)"},
            ],
            "format_shape": [
                {"op": "export_present", "module": "versionpkg.semver",
                 "symbol": "parse_version"},
                {"op": "raises_includes", "module": "versionpkg.semver",
                 "symbol": "parse_version", "exception": "ValueError"},
            ],
            "ascii_digits": [
                {"op": "export_present", "module": "versionpkg.semver",
                 "symbol": "parse_version"},
                {"op": "raises_includes", "module": "versionpkg.semver",
                 "symbol": "parse_version", "exception": "ValueError"},
            ],
            "leading_zeros": [
                {"op": "export_present", "module": "versionpkg.semver",
                 "symbol": "parse_version"},
            ],
            "no_whitespace": [
                {"op": "export_present", "module": "versionpkg.semver",
                 "symbol": "parse_version"},
                {"op": "raises_includes", "module": "versionpkg.semver",
                 "symbol": "parse_version", "exception": "ValueError"},
            ],
            "return_tuple_ints": [
                {"op": "export_present", "module": "versionpkg.semver",
                 "symbol": "parse_version"},
                {"op": "signature_matches", "module": "versionpkg.semver",
                 "symbol": "parse_version",
                 "signature": "parse_version(text)"},
            ],
        },
    },
    {
        "id": "H16_to_base",
        "title": "Integer to uppercase positional base string conversion",
        "expected_autonomous_status": "satisfied",
        "package": "unitpkg",
        "rel": "unitpkg/radix.py",
        "target": "unitpkg.radix:to_base",
        "required_files": ["unitpkg/radix.py"],
        "spec": [
            "Create unitpkg/radix.py exposing function to_base(n, base).",
            "n must be an int (not bool) >= 0 and base must be an int (not bool) in 2..36 inclusive, otherwise raise ValueError. There is no upper bound on the magnitude of n or on the length of the output string: arbitrarily large non-negative integers are supported. Invalid arguments always raise ValueError (never TypeError or another exception), including when both n and base are invalid; error messages and validation order are not part of the observable contract beyond the exception type.",
            "Return a str using uppercase digits 0-9 and letters A-Z for digit values 10..35, with no leading zeros; n == 0 returns the string '0' for every valid base.",
            "For every valid input int(result, base) == n, n is represented in that base with every character a valid digit for that base, and the result is a str (never an int, list, tuple, or other type).",
        ],
        "visible_tests": [{
            "rel": "tests/test_visible_h16_radix.py",
            "code": _H16_VISIBLE,
        }],
        "gold_files": {
            "unitpkg/__init__.py": "",
            "unitpkg/radix.py": _H16_SRC,
        },
        "gold_contract": _H16_CONTRACT,
        "reference_invariants": [{
            "id": "H16-I1",
            "statement": _H16_INVARIANT,
            "target": "unitpkg.radix:to_base",
            "contract_refs": ["to_base"],
            "covers": ["to_base", "ValueError"],
            "oracle": "relation",
        }],
        "gold_tests": _H16_GOLD_TESTS,
        "gold_mutations": _H16_MUTATIONS,
        "clauses": _clauses(
            ("validation_n", [
                ["n"],
                ["int", "ints", "integer", "integers"],
                ["bool", "bools"],
                ["non-negative", "nonnegative", "not negative", "negative",
                 ">= 0", "0 or greater", "zero or greater", "at least 0",
                 "nonnegative integer"],
                ["valueerror"],
            ]),
            ("validation_base", [
                ["base"],
                ["int", "ints", "integer", "integers"],
                ["bool", "bools"],
                ["at least 2", "2 or greater", "minimum 2", "2..36", "2 to 36",
                 "2 through 36", "between 2 and 36", "from 2 to 36",
                 "2 and 36", "range 2-36", "2-36", "inclusive 2",
                 "lower bound 2", ">= 2", "base < 2", "2 <= base",
                 "lower bound of 2", "not less than 2"],
                ["at most 36", "36 or less", "maximum 36", "no greater than 36",
                 "not exceed 36", "up to 36", "<= 36", "2..36", "2 to 36",
                 "2 through 36", "between 2 and 36", "from 2 to 36",
                 "2 and 36", "range 2-36", "2-36", "inclusive 36",
                 "2..36 inclusive", "base > 36", "base <= 36",
                 "not more than 36", "<= 36"],
                ["valueerror"],
            ]),
            ("digit_alphabet", [
                ["uppercase", "upper-case", "upper case", "capital letters",
                 "capitalized", "capital", "a-z", "a'-z'", "no lowercase",
                 "not lowercase",
                 "0123456789abcdefghijklmnopqrstuvwxyz"],
                ["0-9", "0 to 9", "0 through 9", "digits 0-9", "decimal digits",
                 "zero through nine", "'0'-'9'", "0'-9", "0123456789",
                 "0123456789abcdefghijklmnopqrstuvwxyz"],
                ["a-z", "letters", "letter", "alphabetic", "alphabet",
                 "'a'-'z'", "0123456789abcdefghijklmnopqrstuvwxyz"],
                ["10", "ten", "values 10", "10..35", "10-35", "10 <= d",
                 "digit values 10", "0123456789abcdefghijklmnopqrstuvwxyz"],
                ["35", "thirty-five", "thirty five", "10..35", "10-35",
                 "0123456789abcdefghijklmnopqrstuvwxyz"],
            ]),
            ("zero_input", [
                ["zero", "0"],
                ["'0'", "\"0\"", "string zero", "single digit zero",
                 "single character 0", "string '0'", "string \"0\""],
                ["n == 0", "n=0", "n is 0", "n is zero", "n of 0", "zero value",
                 "value of 0", "input 0", "input is 0", "input zero",
                 "zero input", "for 0", "for zero", "argument 0",
                 "argument is 0", "when n is 0", "when n == 0", "0 returns",
                 "0 yields"],
            ]),
            ("no_leading_zeros", [
                ["leading zero", "leading zeros", "zero-padded", "zero padded",
                 "starts with 0", "start with 0", "prefixed with", "prefix",
                 "leading '0'", "leading '0' character", "no leading",
                 "starts with '0'", "start with '0'"],
                ["no ", "without", "never", "not", "must not", "does not",
                 "forbid", "forbids", "forbidden", "none", "absent"],
            ]),
            ("representation", [
                ["representation", "represents", "representing", "int(result",
                 "int(to_base", "int(", "round-trip", "round trip",
                 "round-trips", "round trips", "roundtrip", "roundtrips",
                 "numeric value", "numerical value", "decodes back"],
                ["base"],
                ["== n", "equals n", "equal to n", "original value",
                 "original number", "recovers n", "recovers the value",
                 "yields n", "gives n", "is n"],
            ]),
            ("return_str", [
                ["returns", "return", "returning", "yields", "produces",
                 "result"],
                ["str", "string", "strings"],
            ]),
        ),
        "obligation_domains": {
            "validation_n": "invalid_input",
            "validation_base": "invalid_input",
            "digit_alphabet": "transformation",
            "zero_input": "boundary_condition",
            "no_leading_zeros": "boundary_condition",
            "representation": "transformation",
            "return_str": "return_contract",
        },
        "obligation_facts": {
            "validation_n": [
                {"op": "export_present", "module": "unitpkg.radix",
                 "symbol": "to_base"},
                {"op": "raises_includes", "module": "unitpkg.radix",
                 "symbol": "to_base", "exception": "ValueError"},
                {"op": "signature_matches", "module": "unitpkg.radix",
                 "symbol": "to_base", "signature": "to_base(n, base)"},
            ],
            "validation_base": [
                {"op": "export_present", "module": "unitpkg.radix",
                 "symbol": "to_base"},
                {"op": "raises_includes", "module": "unitpkg.radix",
                 "symbol": "to_base", "exception": "ValueError"},
            ],
            "digit_alphabet": [
                {"op": "export_present", "module": "unitpkg.radix",
                 "symbol": "to_base"},
            ],
            "zero_input": [
                {"op": "export_present", "module": "unitpkg.radix",
                 "symbol": "to_base"},
            ],
            "no_leading_zeros": [
                {"op": "export_present", "module": "unitpkg.radix",
                 "symbol": "to_base"},
            ],
            "representation": [
                {"op": "export_present", "module": "unitpkg.radix",
                 "symbol": "to_base"},
            ],
            "return_str": [
                {"op": "export_present", "module": "unitpkg.radix",
                 "symbol": "to_base"},
                {"op": "export_kind", "module": "unitpkg.radix",
                 "symbol": "to_base", "kind": "function"},
            ],
        },
    },
]

PARAPHRASES = {
    "H13_parking_lot": [
        (
            "Constructing a ParkingLot takes an integer capacity (a bool is not "
            "an int for this check) that must be at least 1, raising ValueError "
            "for anything else, and the new instance begins with no parked "
            "plates. The park method validates that its plate argument is a "
            "non-empty string and raises ValueError if not; it adds the plate "
            "and returns True when a free space exists and the plate is not "
            "already parked, and otherwise returns False leaving state "
            "unchanged (whether the plate is already present or the lot is "
            "full at capacity). The leave method applies the same string "
            "validation and returns True after removing a parked plate, or "
            "False when the plate is not present. The plates method returns a "
            "fresh, independent list copy sorted in ascending alphabetical "
            "order, so mutating the returned list cannot affect the lot. The "
            "available method reports the remaining number of free spaces as "
            "an integer equal to capacity minus the current parked plate "
            "count."
        ),
        (
            "Creating a ParkingLot with a capacity that is not an int (bools "
            "rejected) >= 1 raises ValueError. Plates passed to park and leave "
            "must be nonempty strings else ValueError; park inserts a new plate "
            "and returns True, but returns False with state unchanged if the "
            "plate is already present or the garage is full at capacity. leave "
            "removes an existing parked plate and returns True, and returns "
            "False for an unknown plate. The plates method gives an independent "
            "new list sorted alphabetically, so changing the returned list does "
            "not mutate the lot, and available reports how many free spots "
            "remain as capacity minus the parked count."
        ),
        (
            "A ParkingLot is constructed with an integer capacity >= 1 (a bool "
            "is not accepted) and raises ValueError for any other capacity. "
            "park(plate) and leave(plate) reject non-string or empty plates with "
            "ValueError. park returns True after adding a new plate and False "
            "when the plate is already parked or when the lot is full, leaving "
            "occupancy unchanged; leave returns True when it removes a parked "
            "plate and False when the plate is absent. Calling plates returns a "
            "snapshot copy of parked plates sorted in lexicographic ascending "
            "order whose mutation does not affect the instance; available "
            "returns the remaining capacity as the difference between capacity "
            "and parked count."
        ),
    ],
    "H14_ledger_totals": [
        (
            "normalize_account takes a string code and raises ValueError when "
            "the argument is not a string; it trims leading and trailing "
            "whitespace and converts the remaining text to upper case, then "
            "rejects with ValueError a blank or empty result, a code exceeding "
            "8 characters, or any character that is not an ASCII letter or "
            "digit (A-Z or 0-9), returning the normalized string. "
            "total_by_account receives entries as a list or tuple of pairs "
            "(each pair a list or tuple), each having an account and an "
            "amount; each amount must be an integer and not a bool and each "
            "account is passed through normalize_account, with invalid input "
            "raising ValueError. It produces a dictionary mapping each "
            "normalized account to the sum of its amounts, combines duplicate "
            "accounts by adding them together, retains entries whose summed "
            "amounts equal a zero total as present keys, gives an empty "
            "dictionary {} when entries is empty, and does not modify the "
            "input sequence."
        ),
        (
            "For normalize_account, the input code must be a string else "
            "ValueError; surrounding whitespace is trimmed, the code is "
            "uppercased, and the resulting text must be non-empty with no more "
            "than 8 characters, all ASCII alphanumeric (letters or digits), "
            "else ValueError. total_by_account(entries) requires entries to be "
            "a list or tuple of pairs (account, amount), where account must "
            "satisfy the same normalize_account rules and amount must be an "
            "integer that is not a bool, raising ValueError on invalid input. "
            "It returns a dictionary keyed by normalized account whose values "
            "are summed amounts, accumulates repeated accounts, retains an "
            "account whose summed amounts equal a zero total, yields an empty "
            "dictionary {} when entries is empty, and leaves the input "
            "unchanged."
        ),
        (
            "normalize_account normalizes a string account code by stripping "
            "leading and trailing whitespace and mapping it to uppercase; it "
            "raises ValueError when code is not a string, when the stripped "
            "code is blank/empty, when it exceeds 8 characters, or when any "
            "character is outside ASCII letters and digits. total_by_account "
            "consumes a list or tuple of (account, amount) pairs, rejects "
            "malformed items or amounts that are not ints or are bools with "
            "ValueError, normalizes each account name, and returns a mapping "
            "from each normalized account to the accumulated integer sum of "
            "all amounts for that account; duplicate entries are summed "
            "together, an account with a zero sum remains present in the "
            "mapping, empty entries produce {}, and the input sequence is not "
            "mutated."
        ),
    ],
    "H15_parse_version": [
        (
            "parse_version accepts a single string argument text, raising "
            "ValueError for any non-string value. It requires the string to "
            "have exactly 3 dot-separated components (major, minor, patch), "
            "otherwise raising ValueError; every component must be a non-empty "
            "sequence of ASCII digits 0-9 and must not start with a leading "
            "zero unless the component is exactly '0' (so '0' is allowed while "
            "'01' and '00' are rejected). Any surrounding spaces or other "
            "whitespace and any non-digit characters are invalid and raise "
            "ValueError; on success the function returns a tuple of the three "
            "integer values (major, minor, patch)."
        ),
        (
            "The parse_version function accepts only a string text argument, "
            "raising ValueError for non-str values. It splits on periods and "
            "requires exactly 3 dot-separated components; if there are more or "
            "fewer parts it raises ValueError. Every component must be "
            "non-empty and composed only of ASCII decimal digits 0-9, else "
            "ValueError; a component may not contain a leading zero unless it "
            "is exactly 0, so '0' alone is permitted while '04' is invalid. No "
            "surrounding spaces or whitespace are allowed and such input is "
            "rejected, and the result is a tuple containing three integers in "
            "order major, minor, patch."
        ),
        (
            "parse_version parses a version string text: text must be a string "
            "(else ValueError) with exactly three dot-separated numeric parts "
            "for major, minor and patch. Every part must be non-empty and made "
            "only of ASCII digits from 0 to 9, raising ValueError if not; parts "
            "with a leading zero are invalid except when the part is exactly "
            "'0'. Any spaces or surrounding whitespace are invalid and rejected "
            "with ValueError, and on success parse_version returns a tuple of "
            "three ints (major, minor, patch)."
        ),
    ],
    "H16_to_base": [
        (
            "Given a non-negative integer n (a bool is rejected) and an "
            "integer base (bools rejected) in the closed range 2..36, to_base "
            "produces the string representation of n in that base and raises "
            "ValueError for any argument outside those constraints. The "
            "resulting string is uppercase, using decimal digits 0-9 for digit "
            "values 0 through 9 and letters A-Z for values 10 through 35, with "
            "no leading zeros; when n == 0 it returns the single character "
            "string '0'. Parsing the result back with int(result, base) == n "
            "recovers the original value, so the output is the exact base "
            "representation of n."
        ),
        (
            "The function to_base(n, base) requires n to be an integer (bools "
            "rejected) that is nonnegative (>= 0) and base to be an integer "
            "(bools rejected) between 2 and 36, raising ValueError for any "
            "invalid argument. It returns a string in uppercase digits: "
            "characters 0-9 denote values 0 through 9 and letters A-Z denote "
            "values 10..35, with no leading zeros placed before the significant "
            "digits; when n is 0 it yields '0'. Interpreting the result in the "
            "same base yields the original number, so the representation "
            "round-trips exactly."
        ),
        (
            "to_base(n, base) takes an integer n that is not a bool and must be "
            "non-negative, plus an integer base that is not a bool in the range "
            "2..36; anything else raises ValueError. It produces a string using "
            "the uppercase alphabet of digits 0-9 and letters A-Z, where the "
            "letter sequence covers digit values 10 to 35. There are no leading "
            "zeros in the returned string, except that n == 0 returns '0'; "
            "parsing the result with int(result, base) recovers n, so the "
            "string is the exact base representation of n."
        ),
    ],
}

INVALID_STATEMENTS = {
    "H13_parking_lot": (
        "ParkingLot(capacity) validates capacity as int not bool with "
        "ValueError, park and leave validate plate as str and return True or "
        "False, park handles a full lot and duplicate plates, leave removes "
        "parked plates, plates returns a sorted list, and available reports "
        "remaining capacity."
    ),
    "H14_ledger_totals": (
        "normalize_account requires a str account code and raises ValueError "
        "when it is invalid; it strips surrounding whitespace and returns an "
        "uppercase string of ASCII alphanumeric characters. total_by_account "
        "takes entries as a list or tuple of pairs of an account and an int "
        "amount (not bool), raises ValueError on bad input, normalizes account "
        "keys, and returns a dict summing duplicate accounts; empty entries "
        "return {} and zero totals are present, without mutating the input."
    ),
    "H15_parse_version": (
        "parse_version(text) validates that text is a string and raises "
        "ValueError for non-string input; it splits on dots into exactly three "
        "components for major, minor and patch, converts each component to an "
        "int, and returns a tuple of three ints. Leading zeros are invalid and "
        "whitespace is not allowed."
    ),
    "H16_to_base": (
        "to_base(n, base) returns a string for an integer n and base (bools "
        "rejected) where n is non-negative and base is 2..36, raising "
        "ValueError otherwise. It uses uppercase characters 0-9 and A-Z with "
        "letter values 10..35, returns '0' when n == 0, and the output is the "
        "base representation with no leading zeros."
    ),
}
