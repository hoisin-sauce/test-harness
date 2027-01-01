"""Additional held-out design cases H17-H20 (public specs + grading data).

Coverage:
- H17 shoppkg: stateful class with multiple public methods.
- H18 schedpkg: multi-export package across two modules.
- H19 graphpkg: algorithmic deterministic topological ordering.
- H20 bankpkg: strict parsing/validation function.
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
# H17: shoppkg ShoppingCart -- stateful class with multiple public methods
# ---------------------------------------------------------------------------
_H17_VISIBLE = '''\
from shoppkg.cart import ShoppingCart


def test_shopping_cart_probe():
    cart = ShoppingCart()
    assert cart.items() == []
    assert cart.total_cents() == 0
    assert cart.add("apple", 1, 150) is None
    assert cart.items() == [("apple", 1, 150)]
    assert cart.remove("apple") is None
    assert cart.items() == []
'''

_H17_SRC = '''\
"""In-memory shopping cart with validated line operations."""


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_sku(sku):
    if not isinstance(sku, str) or not sku:
        raise ValueError("sku must be a non-empty str")


class ShoppingCart:
    def __init__(self):
        self._lines = {}

    def add(self, sku, quantity, unit_cents):
        _check_sku(sku)
        if not _is_int(quantity) or quantity < 1:
            raise ValueError("quantity must be an int >= 1")
        if not _is_int(unit_cents) or unit_cents < 0:
            raise ValueError("unit_cents must be an int >= 0")
        if sku in self._lines:
            qty, price = self._lines[sku]
            if price != unit_cents:
                raise ValueError("sku already has a different unit_cents")
            self._lines[sku] = (qty + quantity, price)
        else:
            self._lines[sku] = (quantity, unit_cents)
        return None

    def remove(self, sku, quantity=1):
        _check_sku(sku)
        if not _is_int(quantity) or quantity < 1:
            raise ValueError("quantity must be an int >= 1")
        if sku not in self._lines:
            raise ValueError("unknown sku")
        qty, price = self._lines[sku]
        if quantity > qty:
            raise ValueError("cannot remove more than stored quantity")
        if quantity == qty:
            del self._lines[sku]
        else:
            self._lines[sku] = (qty - quantity, price)
        return None

    def items(self):
        return [(sku, qty, price)
                for sku, (qty, price) in sorted(self._lines.items())]

    def total_cents(self):
        return sum(qty * price for qty, price in self._lines.values())
'''

_H17_CONTRACT = {
    "exports": [
        {
            "module": "shoppkg.cart", "symbol": "ShoppingCart",
            "kind": "class", "signature": "ShoppingCart()",
            "parameters": {},
            "returns": "new empty ShoppingCart instance",
            "raises": ["TypeError: constructor takes no arguments"],
            "behavior": [
                "ShoppingCart() takes no arguments, raises TypeError for extra arguments, and starts empty with no lines, items() returning [] and total_cents() returning 0",
                "validates sku as any non-empty str (including str subclasses and whitespace-only strings, with no trimming), quantity as an int (not bool) >= 1, and unit_cents as an int (not bool) >= 0, raising ValueError for invalid arguments",
                "failed calls raise ValueError and leave cart state unchanged without partial mutation",
            ],
            "testability": "pure in-memory object with no I/O",
        },
        {
            "module": "shoppkg.cart", "symbol": "ShoppingCart.add",
            "kind": "method", "signature": "add(self, sku, quantity, unit_cents)",
            "parameters": {
                "sku": "any non-empty str identifier including whitespace-only strings and str subclasses; no trimming is performed",
                "quantity": "int (not bool) >= 1 quantity to add",
                "unit_cents": "int (not bool) >= 0 unit price in cents",
            },
            "returns": "None",
            "raises": ["ValueError: invalid sku, quantity, or unit_cents, or existing sku with different unit_cents"],
            "behavior": [
                "validates sku, quantity, and unit_cents and raises ValueError without changing state on invalid input",
                "adds a new line (sku, quantity, unit_cents) or merges quantity into an existing line with the same unit_cents",
                "raises ValueError when sku already exists with a different stored unit_cents and never overwrites its price",
                "returns None on success",
            ],
            "testability": "pure in-memory method",
        },
        {
            "module": "shoppkg.cart", "symbol": "ShoppingCart.remove",
            "kind": "method", "signature": "remove(self, sku, quantity=1)",
            "parameters": {
                "sku": "any non-empty str identifier including whitespace-only strings and str subclasses; no trimming is performed",
                "quantity": "int (not bool) >= 1 quantity to remove; default 1",
            },
            "returns": "None",
            "raises": ["ValueError: invalid sku or quantity, unknown sku, or quantity greater than stored quantity"],
            "behavior": [
                "validates sku and quantity (int not bool >= 1) with ValueError and no state change on failure",
                "subtracts quantity from an existing sku line and deletes the line when the remaining quantity reaches zero",
                "default quantity is 1",
                "raises ValueError for an unknown sku or a quantity greater than the stored quantity, leaving the cart unchanged",
                "returns None on success",
            ],
            "testability": "pure in-memory method",
        },
        {
            "module": "shoppkg.cart", "symbol": "ShoppingCart.items",
            "kind": "method", "signature": "items(self)",
            "parameters": {},
            "returns": "new list of (sku, quantity, unit_cents) tuples with str sku and exact int (not bool) quantity and unit_cents, sorted by sku ascending",
            "raises": [],
            "behavior": [
                "returns a fresh new list (not an alias or cache) of (sku, quantity, unit_cents) tuples with str sku and exact int (not bool) quantity and unit_cents, sorted by sku ascending using ordinary Python str ordering",
                "mutating the returned list does not affect the cart and repeated calls return distinct list objects",
                "returns [] for an empty cart",
            ],
            "testability": "pure in-memory method",
        },
        {
            "module": "shoppkg.cart", "symbol": "ShoppingCart.total_cents",
            "kind": "method", "signature": "total_cents(self)",
            "parameters": {},
            "returns": "exact int (not bool) sum of quantity * unit_cents across all lines, 0 when empty",
            "raises": [],
            "behavior": [
                "returns the exact int (not bool) sum of quantity * unit_cents over all lines",
                "returns 0 when the cart is empty",
                "does not mutate the cart or mutate cart state",
            ],
            "testability": "pure in-memory method",
        },
    ],
    "testability": ["pure in-memory object and methods; no I/O"],
}

_H17_INVARIANT = (
    "ShoppingCart() in shoppkg.cart takes no arguments (extra arguments raise "
    "TypeError) and is an in-memory cart starting empty with items() == [] and "
    "total_cents() == 0; add(sku, quantity, unit_cents) and remove(sku, "
    "quantity=1) return None and accept any non-empty str sku (including "
    "whitespace-only strings and str subclasses, without trimming) while "
    "raising ValueError for a non-str or empty sku, quantity that is not an int "
    "(not bool) >= 1, or unit_cents that is not an int (not bool) >= 0, and "
    "failed calls leave cart state unchanged; add merges quantity into an "
    "existing sku only when its stored unit_cents equals unit_cents and "
    "otherwise raises ValueError, while remove subtracts quantity, deletes the "
    "line when it reaches zero, and raises ValueError for an unknown sku or "
    "quantity greater than stored quantity; items() returns a fresh new list of "
    "(sku, quantity, unit_cents) tuples with str sku and exact int (not bool) "
    "quantity and unit_cents sorted by sku ascending whose mutation does not "
    "affect the cart, and total_cents() returns the exact int (not bool) sum of "
    "quantity * unit_cents over all lines, 0 when empty."
)

_H17_GOLD_TESTS = [{
    "name": "test_shopping_cart_black_box",
    "kind": "property",
    "code": '''\
from shoppkg.cart import ShoppingCart


def _expect_value_error(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def _expect_type_error(fn, *args):
    try:
        fn(*args)
    except TypeError:
        return True
    return False


def _snapshot(cart):
    total = cart.total_cents()
    assert type(total) is int
    return cart.items(), total


def test_cart_examples_and_snapshots():
    cart = ShoppingCart()
    assert cart.items() == []
    assert cart.total_cents() == 0
    assert type(cart.total_cents()) is int
    assert cart.add("apple", 2, 150) is None
    assert cart.add("banana", 1, 0) is None
    assert cart.items() == [("apple", 2, 150), ("banana", 1, 0)]
    assert cart.total_cents() == 300
    assert type(cart.total_cents()) is int
    assert cart.add("apple", 3, 150) is None
    assert cart.items() == [("apple", 5, 150), ("banana", 1, 0)]
    assert cart.total_cents() == 750
    assert type(cart.total_cents()) is int
    snap = cart.items()
    assert isinstance(snap, list)
    assert all(type(line) is tuple and len(line) == 3
               and isinstance(line[0], str)
               and type(line[1]) is int and type(line[2]) is int
               for line in snap)
    snap.append(("cherry", 9, 9))
    snap.pop(0)
    assert cart.items() == [("apple", 5, 150), ("banana", 1, 0)]
    assert cart.items() is not snap
    assert cart.total_cents() == 750
    assert cart.remove("apple") is None
    assert cart.items() == [("apple", 4, 150), ("banana", 1, 0)]
    assert cart.remove("apple", 2) is None
    assert cart.items() == [("apple", 2, 150), ("banana", 1, 0)]
    assert cart.remove("apple", 2) is None
    assert cart.items() == [("banana", 1, 0)]
    assert cart.remove("banana", 1) is None
    assert cart.items() == []
    assert cart.total_cents() == 0
    assert type(cart.total_cents()) is int
    assert cart.add("zebra", 1, 1) is None
    assert cart.add("Alpha", 1, 1) is None
    assert cart.items() == [("Alpha", 1, 1), ("zebra", 1, 1)]
    assert cart.add(" ", 2, 3) is None
    assert cart.items() == [(" ", 2, 3), ("Alpha", 1, 1),
                            ("zebra", 1, 1)]
    class _Sku(str):
        pass
    sub = _Sku("Kiwi")
    assert cart.add(sub, 2, 4) is None
    assert cart.remove(_Sku("Kiwi"), 1) is None
    assert cart.add("Kiwi", 1, 4) is None
    assert cart.items() == [(" ", 2, 3), ("Alpha", 1, 1),
                            ("Kiwi", 2, 4), ("zebra", 1, 1)]
    assert cart.total_cents() == 16
    assert type(cart.total_cents()) is int


def test_cart_validation_and_state_preservation():
    assert _expect_type_error(ShoppingCart, 0)
    assert _expect_type_error(ShoppingCart, "extra", 1)
    cart = ShoppingCart()
    cart.add("apple", 3, 100)
    before = _snapshot(cart)
    bad_skus = [None, 5, True, "", b"a", ["a"], {"a": 1}, 1.5]
    for bad in bad_skus:
        assert _expect_value_error(cart.add, bad, 1, 100), ("add sku", bad)
        assert _expect_value_error(cart.remove, bad, 1), ("remove sku", bad)
        assert _snapshot(cart) == before
    bad_qtys = [0, -1, True, False, 1.0, "1", None, 2.5]
    for bad in bad_qtys:
        assert _expect_value_error(cart.add, "apple", bad, 100), ("add qty", bad)
        assert _expect_value_error(cart.add, "new", bad, 100), ("add new qty", bad)
        assert _expect_value_error(cart.remove, "apple", bad), ("remove qty", bad)
        assert _snapshot(cart) == before
    bad_prices = [-1, True, False, 1.5, "10", None, -100]
    for bad in bad_prices:
        assert _expect_value_error(cart.add, "new", 1, bad), ("price", bad)
        assert _expect_value_error(cart.add, "apple", 1, bad), ("price existing", bad)
        assert _snapshot(cart) == before
    assert _expect_value_error(cart.add, "apple", 2, 101)
    assert _snapshot(cart) == before
    assert _expect_value_error(cart.remove, "missing")
    assert _snapshot(cart) == before
    assert _expect_value_error(cart.remove, "apple", 4)
    assert _snapshot(cart) == before


def test_cart_reference_matrix():
    for q1 in (1, 2, 3):
        for q2 in (1, 2, 3):
            for p1 in (0, 5):
                for p2 in (0, 10):
                    cart = ShoppingCart()
                    ref = {}
                    cart.add("a", q1, p1)
                    ref["a"] = [q1, p1]
                    cart.add("b", q2, p2)
                    ref["b"] = [q2, p2]
                    cart.add("a", q2, p1)
                    ref["a"][0] += q2
                    expected = [(k, v[0], v[1]) for k, v in sorted(ref.items())]
                    assert cart.items() == expected, (q1, q2, p1, p2)
                    total = cart.total_cents()
                    assert type(total) is int, (q1, q2, p1, p2)
                    assert total == sum(
                        q * p for q, p in ref.values()), (q1, q2, p1, p2)
                    cart.remove("b", q2)
                    del ref["b"]
                    cart.remove("a", 1)
                    ref["a"][0] -= 1
                    expected = [(k, v[0], v[1]) for k, v in sorted(ref.items())]
                    assert cart.items() == expected, (q1, q2, p1, p2)
                    total = cart.total_cents()
                    assert type(total) is int, (q1, q2, p1, p2)
                    assert total == sum(
                        q * p for q, p in ref.values()), (q1, q2, p1, p2)
''',
}]

_H17_MUTATIONS = [
    {"description": "accept an empty sku string",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "if not isinstance(sku, str) or not sku:",
                "replace": "if not isinstance(sku, str):"}]},
    {"description": "accept bool values as integers",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "return isinstance(value, int) and not isinstance(value, bool)",
                "replace": "return isinstance(value, int)"}]},
    {"description": "allow zero quantity in add",
     "edits": [{"path": "shoppkg/cart.py",
                "find": '        if not _is_int(quantity) or quantity < 1:\n            raise ValueError("quantity must be an int >= 1")\n        if not _is_int(unit_cents) or unit_cents < 0:',
                "replace": '        if not _is_int(quantity) or quantity < 0:\n            raise ValueError("quantity must be an int >= 1")\n        if not _is_int(unit_cents) or unit_cents < 0:'}]},
    {"description": "allow negative unit_cents values",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "if not _is_int(unit_cents) or unit_cents < 0:",
                "replace": "if not _is_int(unit_cents) or unit_cents < -1:"}]},
    {"description": "reject zero unit_cents prices",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "if not _is_int(unit_cents) or unit_cents < 0:",
                "replace": "if not _is_int(unit_cents) or unit_cents < 1:"}]},
    {"description": "overwrite existing quantity instead of merging",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "self._lines[sku] = (qty + quantity, price)",
                "replace": "self._lines[sku] = (quantity, price)"}]},
    {"description": "allow a mismatched price to overwrite an existing line",
     "edits": [{"path": "shoppkg/cart.py",
                "find": '            if price != unit_cents:\n                raise ValueError("sku already has a different unit_cents")\n            self._lines[sku] = (qty + quantity, price)',
                "replace": "            self._lines[sku] = (qty + quantity, unit_cents)"}]},
    {"description": "allow zero quantity in remove",
     "edits": [{"path": "shoppkg/cart.py",
                "find": '        if not _is_int(quantity) or quantity < 1:\n            raise ValueError("quantity must be an int >= 1")\n        if sku not in self._lines:',
                "replace": '        if not _is_int(quantity) or quantity < 0:\n            raise ValueError("quantity must be an int >= 1")\n        if sku not in self._lines:'}]},
    {"description": "change default remove quantity to two",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "def remove(self, sku, quantity=1):",
                "replace": "def remove(self, sku, quantity=2):"}]},
    {"description": "return zero instead of None from add",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "            self._lines[sku] = (quantity, unit_cents)\n        return None",
                "replace": "            self._lines[sku] = (quantity, unit_cents)\n        return 0"}]},
    {"description": "return zero instead of None from remove",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "            self._lines[sku] = (qty - quantity, price)\n        return None",
                "replace": "            self._lines[sku] = (qty - quantity, price)\n        return 0"}]},
    {"description": "delete a line on partial removal",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "            self._lines[sku] = (qty - quantity, price)",
                "replace": "            del self._lines[sku]"}]},
    {"description": "allow removing more than the stored quantity",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "if quantity > qty:",
                "replace": "if False:"}]},
    {"description": "mutate the cart before rejecting over-removal",
     "edits": [{"path": "shoppkg/cart.py",
                "find": '        if quantity > qty:\n            raise ValueError("cannot remove more than stored quantity")',
                "replace": '        if quantity > qty:\n            self._lines.pop(sku, None)\n            raise ValueError("cannot remove more than stored quantity")'}]},
    {"description": "raise KeyError instead of ValueError for an unknown sku",
     "edits": [{"path": "shoppkg/cart.py",
                "find": '        if sku not in self._lines:\n            raise ValueError("unknown sku")',
                "replace": '        if sku not in self._lines:\n            raise KeyError("unknown sku")'}]},
    {"description": "sort cart items in descending sku order",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "for sku, (qty, price) in sorted(self._lines.items())]",
                "replace": "for sku, (qty, price) in sorted(self._lines.items(), reverse=True)]"}]},
    {"description": "return list records instead of tuples from items",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "        return [(sku, qty, price)\n                for sku, (qty, price) in sorted(self._lines.items())]",
                "replace": "        return [[sku, qty, price]\n                for sku, (qty, price) in sorted(self._lines.items())]"}]},
    {"description": "omit zero-price lines from items",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "for sku, (qty, price) in sorted(self._lines.items())]",
                "replace": "for sku, (qty, price) in sorted(self._lines.items()) if price > 0]"}]},
    {"description": "total adds quantity and price instead of multiplying",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "return sum(qty * price for qty, price in self._lines.values())",
                "replace": "return sum(qty + price for qty, price in self._lines.values())"}]},
    {"description": "total returns one for an empty cart",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "return sum(qty * price for qty, price in self._lines.values())",
                "replace": "return sum(qty * price for qty, price in self._lines.values()) or 1"}]},
    {"description": "keep a zero-quantity line after removing its full stock",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "        if quantity == qty:\n            del self._lines[sku]",
                "replace": "        if quantity == qty:\n            self._lines[sku] = (0, price)"}]},
    {"description": "reject merging into an existing sku with the same price",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "            if price != unit_cents:",
                "replace": "            if True:"}]},
    {"description": "skip sku validation in add",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "    def add(self, sku, quantity, unit_cents):\n        _check_sku(sku)",
                "replace": "    def add(self, sku, quantity, unit_cents):\n        pass"}]},
    {"description": "skip sku validation in remove",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "    def remove(self, sku, quantity=1):\n        _check_sku(sku)",
                "replace": "    def remove(self, sku, quantity=1):\n        pass"}]},
    {"description": "accept non-str sku values",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "def _check_sku(sku):\n    if not isinstance(sku, str) or not sku:",
                "replace": "def _check_sku(sku):\n    if not sku:"}]},
    {"description": "reject whitespace-only sku strings",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "if not isinstance(sku, str) or not sku:",
                "replace": "if not isinstance(sku, str) or not sku.strip():"}]},
    {"description": "reject str-subclass sku values",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "if not isinstance(sku, str) or not sku:",
                "replace": "if type(sku) is not str or not sku:"}]},
    {"description": "invert the existing-sku branch in add",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "        if sku in self._lines:\n            qty, price = self._lines[sku]",
                "replace": "        if sku not in self._lines:\n            qty, price = self._lines[sku]"}]},
    {"description": "merge subtracts the added quantity",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "self._lines[sku] = (qty + quantity, price)",
                "replace": "self._lines[sku] = (qty - quantity, price)"}]},
    {"description": "add returns the stored line instead of None",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "            self._lines[sku] = (quantity, unit_cents)\n        return None",
                "replace": "            self._lines[sku] = (quantity, unit_cents)\n        return self._lines[sku]"}]},
    {"description": "remove returns the remaining quantity tuple instead of None",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "            self._lines[sku] = (qty - quantity, price)\n        return None",
                "replace": "            self._lines[sku] = (qty - quantity, price)\n        return (qty - quantity, price)"}]},
    {"description": "items returns insertion order instead of sorted sku order",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "for sku, (qty, price) in sorted(self._lines.items())]",
                "replace": "for sku, (qty, price) in self._lines.items()]"}]},
    {"description": "items returns an outer tuple instead of a list",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "        return [(sku, qty, price)\n                for sku, (qty, price) in sorted(self._lines.items())]",
                "replace": "        return tuple((sku, qty, price)\n                for sku, (qty, price) in sorted(self._lines.items()))"}]},
    {"description": "items caches and returns a stale aliased snapshot list",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "        return [(sku, qty, price)\n                for sku, (qty, price) in sorted(self._lines.items())]",
                "replace": "        if not hasattr(self, \"_cached\"):\n            self._cached = [(sku, qty, price)\n                    for sku, (qty, price) in sorted(self._lines.items())]\n        return self._cached"}]},
    {"description": "items swaps quantity and unit_cents tuple fields",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "        return [(sku, qty, price)\n                for sku, (qty, price) in sorted(self._lines.items())]",
                "replace": "        return [(sku, price, qty)\n                for sku, (qty, price) in sorted(self._lines.items())]"}]},
    {"description": "total_cents returns a float",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "return sum(qty * price for qty, price in self._lines.values())",
                "replace": "return float(sum(qty * price for qty, price in self._lines.values()))"}]},
    {"description": "total_cents returns a bool",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "return sum(qty * price for qty, price in self._lines.values())",
                "replace": "return sum(qty * price for qty, price in self._lines.values()) > 0"}]},
    {"description": "total_cents ignores quantity and sums only prices",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "return sum(qty * price for qty, price in self._lines.values())",
                "replace": "return sum(price for qty, price in self._lines.values())"}]},
    {"description": "constructor accepts extra positional arguments",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "    def __init__(self):\n        self._lines = {}",
                "replace": "    def __init__(self, *args):\n        self._lines = {}"}]},
    {"description": "constructor requires an argument",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "    def __init__(self):\n        self._lines = {}",
                "replace": "    def __init__(self, initial):\n        self._lines = {}"}]},
    {"description": "reject removing exactly the stored quantity",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "if quantity > qty:",
                "replace": "if quantity >= qty:"}]},
    {"description": "allow removing one more than the stored quantity",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "if quantity > qty:",
                "replace": "if quantity > qty + 1:"}]},
    {"description": "mutate an existing line before rejecting a mismatched price",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "            if price != unit_cents:\n                raise ValueError(\"sku already has a different unit_cents\")",
                "replace": "            if price != unit_cents:\n                self._lines[sku] = (qty + quantity, unit_cents)\n                raise ValueError(\"sku already has a different unit_cents\")"}]},
    {"description": "insert a placeholder line before rejecting an unknown sku removal",
     "edits": [{"path": "shoppkg/cart.py",
                "find": "        if sku not in self._lines:\n            raise ValueError(\"unknown sku\")",
                "replace": "        if sku not in self._lines:\n            self._lines[sku] = (0, 0)\n            raise ValueError(\"unknown sku\")"}]},
]

_H17_CASE = {
    "id": "H17_shopping_cart",
    "title": "Validated in-memory shopping cart with merge and removal",
    "expected_autonomous_status": "satisfied",
    "package": "shoppkg",
    "rel": "shoppkg/cart.py",
    "target": "shoppkg.cart:ShoppingCart",
    "required_files": ["shoppkg/cart.py"],
    "spec": [
        "Create shoppkg/cart.py exposing class ShoppingCart() that takes no arguments (any argument raises TypeError), starts empty with items() == [] and total_cents() == 0, with methods add(sku, quantity, unit_cents), remove(sku, quantity=1), items(), and total_cents().",
        "A sku must be any non-empty str (including whitespace-only strings and str subclasses, with no trimming); quantity must be an int (not bool) >= 1; unit_cents must be an int (not bool) >= 0; invalid arguments raise ValueError and failed calls never change cart state.",
        "add stores a line (sku, quantity, unit_cents) merging quantity into an existing sku only when its stored unit_cents equals unit_cents, otherwise raising ValueError; remove subtracts quantity from an existing sku, deleting the line when it reaches zero, and raises ValueError for an unknown sku or a quantity greater than the stored quantity.",
        "items() returns a fresh new list of (sku, quantity, unit_cents) tuples with str sku and exact int (not bool) quantity and unit_cents, sorted by sku ascending in ordinary Python str order; mutating the returned list must not affect the cart.",
        "total_cents() returns the exact int (not bool) sum of quantity * unit_cents over all lines, 0 when the cart is empty; add and remove return None.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h17_cart.py",
                       "code": _H17_VISIBLE}],
    "gold_files": {"shoppkg/__init__.py": "",
                   "shoppkg/cart.py": _H17_SRC},
    "gold_contract": _H17_CONTRACT,
    "reference_invariants": [{
        "id": "H17-I1", "statement": _H17_INVARIANT,
        "target": "shoppkg.cart:ShoppingCart",
        "contract_refs": ["ShoppingCart", "ShoppingCart.add",
                          "ShoppingCart.remove", "ShoppingCart.items",
                          "ShoppingCart.total_cents"],
        "covers": ["ShoppingCart", "ShoppingCart.add", "ShoppingCart.remove",
                   "ShoppingCart.items", "ShoppingCart.total_cents",
                   "ValueError"],
        "oracle": "relation"}],
    "gold_tests": _H17_GOLD_TESTS,
    "gold_mutations": _H17_MUTATIONS,
    "clauses": _clauses(
        ("initial_empty",
         [["starts empty", "starting empty", "starts with", "initially empty",
           "begins empty", "constructed empty", "new cart", "empty cart",
           "newly constructed", "no line items", "contains no line",
           "items() == []", "total_cents() == 0"],
          ["items", "[]", "empty list"],
          ["total_cents", "total"]]),
        ("validation", [["sku"], ["quantity"], ["unit_cents"],
                        ["valueerror"], ["bool", "bools"],
                        ["int", "ints", "integer", "integers"]]),
        ("state_unchanged_on_error",
         [["failed", "invalid", "error", "raise", "raises"],
          ["unchanged", "no state change", "never change", "does not change",
           "without changing", "without mutating", "no partial",
           "leave cart state"]]),
        ("merge_existing",
         [["merge", "merges", "merged", "merging",
           "already has stored", "stored quantity becomes",
           "existing line", "existing sku", "already a line",
           "same unit_cents", "quantity becomes", "q1 + q2",
           "stored (q1", "u1 == u"],
          ["sku"], ["unit_cents"],
          ["different", "mismatch", "same", "equal", "stored", "equals",
           "matching"],
          ["raises", "raise", "rejects", "reject", "valueerror", "error"]]),
        ("remove_rules",
         [["remove", "removes", "removed", "subtract", "subtracts"],
          ["sku"],
          ["deletes", "delete", "deleted", "reaches zero", "reaches 0", "zero"],
          ["unknown", "greater than", "more than", "exceeds"],
          ["raises", "raise", "rejects", "reject", "valueerror", "error"]]),
        ("items_snapshot_sorted",
         [["items"], ["fresh", "copy", "snapshot", "new list"],
          ["sorted", "sort", "ascending", "order", "ordered"],
          ["sku", "tuples"]]),
        ("total_sum",
         [["total_cents", "total"],
          ["sum", "sums", "multiply", "product", "quantity * unit_cents",
           "quantity * price"],
          ["int", "integer"], ["0", "zero", "empty"]]),
        ("defaults_and_none",
         [["remove"],
          ["quantity=1", "default quantity is 1", "defaults to 1",
           "default 1", "default is 1", "quantity = 1"],
          ["none"]]),
    ),
    "obligation_domains": {
        "initial_empty": "boundary_condition",
        "validation": "invalid_input",
        "state_unchanged_on_error": "state_transition",
        "merge_existing": "state_transition",
        "remove_rules": "state_transition",
        "items_snapshot_sorted": "return_contract",
        "total_sum": "return_contract",
        "defaults_and_none": "api_surface",
    },
    "obligation_facts": {
        "initial_empty": [
            {"op": "export_present", "module": "shoppkg.cart",
             "symbol": "ShoppingCart"},
            {"op": "export_present", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.items"},
            {"op": "export_present", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.total_cents"},
        ],
        "validation": [
            {"op": "export_present", "module": "shoppkg.cart",
             "symbol": "ShoppingCart"},
            {"op": "export_present", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.add"},
            {"op": "export_present", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.remove"},
            {"op": "raises_includes", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.add", "exception": "ValueError"},
            {"op": "raises_includes", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.remove", "exception": "ValueError"},
            {"op": "signature_matches", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.add",
             "signature": "add(self, sku, quantity, unit_cents)"},
            {"op": "signature_matches", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.remove",
             "signature": "remove(self, sku, quantity=1)"},
        ],
        "items_snapshot_sorted": [
            {"op": "export_present", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.items"},
        ],
        "total_sum": [
            {"op": "export_present", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.total_cents"},
        ],
        "defaults_and_none": [
            {"op": "export_present", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.add"},
            {"op": "export_present", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.remove"},
            {"op": "signature_matches", "module": "shoppkg.cart",
             "symbol": "ShoppingCart.remove",
             "signature": "remove(self, sku, quantity=1)"},
        ],
    },
}

# ---------------------------------------------------------------------------
# H18: schedpkg -- multi-export package across two modules
# ---------------------------------------------------------------------------
_H18_VISIBLE = '''\
from schedpkg.slots import overlap_minutes
from schedpkg.timeparse import format_hhmm, parse_hhmm


def test_schedpkg_probe():
    assert parse_hhmm("09:05") == 545
    assert format_hhmm(545) == "09:05"
    assert overlap_minutes("09:00", "10:30", "10:00", "11:00") == 30
'''

_H18_TIMEPARSE_SRC = '''\
"""Strict 24-hour clock parsing and formatting."""


def _is_ascii_digit(ch):
    return "0" <= ch <= "9"


def parse_hhmm(text):
    if not isinstance(text, str):
        raise ValueError("text must be a str")
    if len(text) != 5 or text[2] != ":":
        raise ValueError("text must have format HH:MM")
    hour_text = text[:2]
    minute_text = text[3:]
    for ch in hour_text + minute_text:
        if not _is_ascii_digit(ch):
            raise ValueError("text must contain ASCII digits")
    hour = int(hour_text)
    minute = int(minute_text)
    if hour > 23 or minute > 59:
        raise ValueError("time out of range")
    return hour * 60 + minute


def format_hhmm(minutes):
    if isinstance(minutes, bool) or not isinstance(minutes, int):
        raise ValueError("minutes must be an int in 0..1439")
    if minutes < 0 or minutes > 1439:
        raise ValueError("minutes must be an int in 0..1439")
    hour, minute = divmod(minutes, 60)
    return f"{hour:02d}:{minute:02d}"
'''

_H18_SLOTS_SRC = '''\
"""Overlap minutes between two same-day time slots."""

from schedpkg.timeparse import parse_hhmm


def overlap_minutes(start_a, end_a, start_b, end_b):
    a_start = parse_hhmm(start_a)
    a_end = parse_hhmm(end_a)
    b_start = parse_hhmm(start_b)
    b_end = parse_hhmm(end_b)
    if a_start >= a_end or b_start >= b_end:
        raise ValueError("each slot must have start strictly before end")
    return max(0, min(a_end, b_end) - max(a_start, b_start))
'''

_H18_CONTRACT = {
    "exports": [
        {
            "module": "schedpkg.timeparse", "symbol": "parse_hhmm",
            "kind": "function", "signature": "parse_hhmm(text)",
            "parameters": {
                "text": "str (including str subclasses) in strict HH:MM 24-hour format",
            },
            "returns": "exact int (not bool) minutes since midnight equal to HH * 60 + MM",
            "raises": ["ValueError: non-str, wrong format, non-ASCII digits, or hour/minute out of range"],
            "behavior": [
                "requires a str (including str subclasses) of exactly 5 characters matching HH:MM with a colon in the middle and two ASCII digits for hour and two ASCII digits for minute, otherwise raises ValueError",
                "accepts hour 00..23 and minute 00..59 only, rejecting out-of-range values with ValueError",
                "returns the total minutes since midnight as an exact int (not bool) equal to hour * 60 + minute",
                "no whitespace, signs, or non-ASCII digits are accepted",
            ],
            "testability": "pure in-memory function; no clock access",
        },
        {
            "module": "schedpkg.timeparse", "symbol": "format_hhmm",
            "kind": "function", "signature": "format_hhmm(minutes)",
            "parameters": {
                "minutes": "exact int (not bool) in inclusive 0..1439 minutes since midnight, accepting 0 and 1439",
            },
            "returns": "canonical zero-padded two-digit HH:MM str",
            "raises": ["ValueError: minutes is bool, non-int, or outside 0..1439"],
            "behavior": [
                "requires an exact int (not bool) in inclusive 0..1439 (0 and 1439 accepted) and otherwise raises ValueError",
                "formats minutes as a canonical zero-padded two-digit HH:MM str with hour 00..23 and minute 00..59 so parse_hhmm(format_hhmm(m)) == m round-trips",
                "returns canonical HH:MM strings such as 00:00 and 09:05, including 0 -> 00:00 and 1439 -> 23:59",
            ],
            "testability": "pure in-memory function; no clock access",
        },
        {
            "module": "schedpkg.slots", "symbol": "overlap_minutes",
            "kind": "function",
            "signature": "overlap_minutes(start_a, end_a, start_b, end_b)",
            "parameters": {
                "start_a": "first slot start HH:MM str (including str subclasses)",
                "end_a": "first slot end HH:MM str",
                "start_b": "second slot start HH:MM str",
                "end_b": "second slot end HH:MM str",
            },
            "returns": "exact int (not bool) overlap minutes computed as max(0, min(end_a, end_b) - max(start_a, start_b))",
            "raises": ["ValueError: invalid time string or a slot whose start is not strictly before its end"],
            "behavior": [
                "validates and parses all four arguments as HH:MM str with parse_hhmm and raises ValueError for any invalid time format in any position",
                "requires each slot start strictly before end (start < end) and otherwise raises ValueError",
                "returns the exact int (not bool) overlap minutes max(0, min(end_a, end_b) - max(start_a, start_b))",
                "returns 0 when slots are disjoint or touching, supports full-day boundaries 00:00..23:59, and is symmetric between the two slots",
            ],
            "testability": "pure in-memory function; no clock access",
        },
    ],
    "testability": ["pure in-memory functions; no clock access or I/O"],
}

_H18_INVARIANT = (
    "parse_hhmm(text) parses a str (including str subclasses) of exactly five "
    "characters in strict HH:MM format using ASCII digits with hour 00..23 and "
    "minute 00..59 and otherwise raises ValueError, returning an exact int (not "
    "bool) total minutes since midnight equal to hour * 60 + minute; "
    "format_hhmm(minutes) accepts an exact int (not bool) in inclusive 0..1439 "
    "(0 and 1439 accepted) or raises ValueError and returns the canonical "
    "zero-padded two-digit HH:MM str that round-trips with parse_hhmm; "
    "overlap_minutes(start_a, end_a, start_b, end_b) validates and parses all "
    "four HH:MM str arguments with parse_hhmm, requires each start strictly "
    "before end or raises ValueError, and returns the exact int (not bool) "
    "max(0, min(end_a, end_b) - max(start_a, start_b)) overlap minutes, "
    "returning 0 for disjoint or touching slots, supporting full-day boundaries "
    "00:00..23:59, and being symmetric when the two slot pairs are swapped."
)

_H18_GOLD_TESTS = [{
    "name": "test_schedpkg_black_box",
    "kind": "property",
    "code": r'''\
from schedpkg.slots import overlap_minutes
from schedpkg.timeparse import format_hhmm, parse_hhmm


def _expect_value_error(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def _reference_overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def test_sched_examples_and_roundtrip():
    assert parse_hhmm("00:00") == 0
    assert parse_hhmm("09:05") == 545
    assert parse_hhmm("12:34") == 754
    assert parse_hhmm("23:59") == 1439
    assert format_hhmm(0) == "00:00"
    assert format_hhmm(545) == "09:05"
    assert format_hhmm(754) == "12:34"
    assert format_hhmm(1439) == "23:59"
    class _Str(str):
        pass
    assert parse_hhmm(_Str("09:05")) == 545
    assert type(parse_hhmm(_Str("23:59"))) is int
    assert format_hhmm(0) == "00:00" and type(format_hhmm(0)) is str
    assert format_hhmm(1439) == "23:59" and type(format_hhmm(1439)) is str
    for hour in range(24):
        for minute in range(60):
            text = f"{hour:02d}:{minute:02d}"
            total = hour * 60 + minute
            got = parse_hhmm(text)
            assert got == total, text
            assert type(got) is int
            formatted = format_hhmm(got)
            assert type(formatted) is str, total
            assert formatted == text, total
    for m in range(1440):
        assert parse_hhmm(format_hhmm(m)) == m


def test_sched_validation():
    bad_parse = [
        None, 5, True, 3.5, "", "9:05", "009:05", "09:5", "09:05:00",
        "09:051", "09-05", "09x05", "09.05", " 09:05", "09:05 ",
        "24:00", "23:60", "00:60", "-1:00", "+1:00", "ab:cd", "12:3a",
        "12:3", "1a:05", "0a:00", "09:0a", "1:234", "12:345",
        "١٢:٣٤", "１２:３４", "١٢:05", "12:٣٤", "１２:05", "12:３４",
        "12:34\n", b"12:34", ["12:34"],
    ]
    for bad in bad_parse:
        assert _expect_value_error(parse_hhmm, bad), repr(bad)
    bad_format = [None, "60", "00:00", 1.0, True, False, -1, 1440, 9999,
                  60.0, [60], (1,), object()]
    for bad in bad_format:
        assert _expect_value_error(format_hhmm, bad), repr(bad)


def test_overlap_examples_and_validation():
    got = overlap_minutes("09:00", "10:30", "10:00", "11:00")
    assert got == 30 and type(got) is int
    assert overlap_minutes("10:00", "11:00", "09:00", "10:30") == 30
    assert overlap_minutes("09:00", "12:00", "10:00", "11:00") == 60
    assert overlap_minutes("10:00", "11:00", "09:00", "12:00") == 60
    assert overlap_minutes("09:00", "10:00", "10:00", "11:00") == 0
    assert overlap_minutes("10:00", "11:00", "09:00", "10:00") == 0
    assert overlap_minutes("09:00", "10:00", "11:00", "12:00") == 0
    assert overlap_minutes("00:00", "23:59", "00:00", "23:59") == 1439
    full_day = [
        (("00:00", "23:59", "00:01", "23:59"), 1438),
        (("00:00", "12:00", "00:00", "23:59"), 720),
        (("00:00", "23:59", "12:00", "23:59"), 719),
        (("00:00", "01:00", "23:00", "23:59"), 0),
        (("23:59", "23:59", "00:00", "00:00"), None),
    ]
    for args, expected in full_day:
        if expected is None:
            assert _expect_value_error(overlap_minutes, *args), args
        else:
            got = overlap_minutes(*args)
            assert type(got) is int and got == expected, args
    class _Str(str):
        pass
    assert overlap_minutes(_Str("09:00"), _Str("10:30"),
                           _Str("10:00"), _Str("11:00")) == 30
    for bad in (
        ("09:00", "10:00", "10:00", "11:00x"),
        ("9:00", "10:00", "10:00", "11:00"),
        ("09:00", "24:00", "10:00", "11:00"),
        ("09:00", "10:00", "10:60", "11:00"),
        (None, "10:00", "10:00", "11:00"),
        ("09:00", "10:00", "10:00", 1100),
    ):
        assert _expect_value_error(overlap_minutes, *bad), bad
    base_args = ["09:00", "10:30", "10:00", "11:00"]
    for idx in range(4):
        args = list(base_args)
        args[idx] = "not-a-time"
        assert _expect_value_error(overlap_minutes, *args), (idx, args)
    for bad in (
        ("10:00", "10:00", "09:00", "11:00"),
        ("10:00", "09:00", "09:00", "11:00"),
        ("09:00", "11:00", "10:00", "10:00"),
        ("09:00", "11:00", "12:00", "11:00"),
        ("10:00", "09:00", "12:00", "11:00"),
    ):
        assert _expect_value_error(overlap_minutes, *bad), bad


def test_overlap_property_matrix():
    times = [0, 30, 60, 90, 120, 150, 180]
    for a0 in times:
        for a1 in times:
            for b0 in times:
                for b1 in times:
                    args = (format_hhmm(a0), format_hhmm(a1),
                            format_hhmm(b0), format_hhmm(b1))
                    if a0 < a1 and b0 < b1:
                        got = overlap_minutes(*args)
                        assert got == _reference_overlap(a0, a1, b0, b1), args
                        assert type(got) is int
                        assert got == overlap_minutes(
                            format_hhmm(b0), format_hhmm(b1),
                            format_hhmm(a0), format_hhmm(a1))
                        assert 0 <= got <= min(a1 - a0, b1 - b0)
                    else:
                        assert _expect_value_error(overlap_minutes, *args), args
''',
}]

_H18_MUTATIONS = [
    {"description": "accept non-str time text",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "    if not isinstance(text, str):",
                "replace": "    if False:"}]},
    {"description": "raise TypeError instead of ValueError for non-str",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": 'raise ValueError("text must be a str")',
                "replace": 'raise TypeError("text must be a str")'}]},
    {"description": "skip the colon position check",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": 'if len(text) != 5 or text[2] != ":":',
                "replace": "if len(text) != 5:"}]},
    {"description": "allow strings longer than five characters",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": 'if len(text) != 5 or text[2] != ":":',
                "replace": 'if len(text) < 5 or text[2] != ":":'}]},
    {"description": "skip ASCII digit validation",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": '    for ch in hour_text + minute_text:\n        if not _is_ascii_digit(ch):\n            raise ValueError("text must contain ASCII digits")',
                "replace": "    for ch in hour_text + minute_text:\n        if False:\n            raise ValueError(\"text must contain ASCII digits\")"}]},
    {"description": "allow hour 24",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "if hour > 23 or minute > 59:",
                "replace": "if hour > 24 or minute > 59:"}]},
    {"description": "allow minute 60",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "if hour > 23 or minute > 59:",
                "replace": "if hour > 23 or minute > 60:"}]},
    {"description": "ignore minutes in parse result",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "return hour * 60 + minute",
                "replace": "return hour * 60"}]},
    {"description": "accept bool minutes in format_hhmm",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "if isinstance(minutes, bool) or not isinstance(minutes, int):",
                "replace": "if not isinstance(minutes, int):"}]},
    {"description": "allow 1440 minutes in format_hhmm",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "if minutes < 0 or minutes > 1439:",
                "replace": "if minutes < 0 or minutes > 1440:"}]},
    {"description": "allow negative minutes in format_hhmm",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "if minutes < 0 or minutes > 1439:",
                "replace": "if minutes > 1439:"}]},
    {"description": "omit zero padding in formatted time",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": 'return f"{hour:02d}:{minute:02d}"',
                "replace": 'return f"{hour}:{minute}"'}]},
    {"description": "swap hour and minute from divmod",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "hour, minute = divmod(minutes, 60)",
                "replace": "minute, hour = divmod(minutes, 60)"}]},
    {"description": "allow start equal to end in a slot",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "if a_start >= a_end or b_start >= b_end:",
                "replace": "if a_start > a_end or b_start > b_end:"}]},
    {"description": "validate only the first slot ordering",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "if a_start >= a_end or b_start >= b_end:",
                "replace": "if a_start >= a_end:"}]},
    {"description": "return negative overlap instead of clamping to zero",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "return max(0, min(a_end, b_end) - max(a_start, b_start))",
                "replace": "return min(a_end, b_end) - max(a_start, b_start)"}]},
    {"description": "compute overlap from the earlier starts instead of max start",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "return max(0, min(a_end, b_end) - max(a_start, b_start))",
                "replace": "return max(0, min(a_end, b_end) - min(a_start, b_start))"}]},
    {"description": "compute overlap from the later ends instead of min end",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "return max(0, min(a_end, b_end) - max(a_start, b_start))",
                "replace": "return max(0, max(a_end, b_end) - max(a_start, b_start))"}]},
    {"description": "treat touching endpoints as one overlapping minute",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "return max(0, min(a_end, b_end) - max(a_start, b_start))",
                "replace": "return max(0, min(a_end, b_end) - max(a_start, b_start) + 1)"}]},
    {"description": "parse second slot start from the first start argument",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "b_start = parse_hhmm(start_b)",
                "replace": "b_start = parse_hhmm(start_a)"}]},
    {"description": "accept Unicode digits instead of ASCII digits",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": 'return "0" <= ch <= "9"',
                "replace": "return ch.isdigit()"}]},
    {"description": "reject str-subclass text values",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "if not isinstance(text, str):",
                "replace": "if type(text) is not str:"}]},
    {"description": "raise TypeError for malformed HH:MM format",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": 'raise ValueError("text must have format HH:MM")',
                "replace": 'raise TypeError("text must have format HH:MM")'}]},
    {"description": "validate ASCII digits only in the hour field",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": '    for ch in hour_text + minute_text:\n        if not _is_ascii_digit(ch):\n            raise ValueError("text must contain ASCII digits")',
                "replace": '    for ch in hour_text:\n        if not _is_ascii_digit(ch):\n            raise ValueError("text must contain ASCII digits")'}]},
    {"description": "validate ASCII digits only in the minute field",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": '    for ch in hour_text + minute_text:\n        if not _is_ascii_digit(ch):\n            raise ValueError("text must contain ASCII digits")',
                "replace": '    for ch in minute_text:\n        if not _is_ascii_digit(ch):\n            raise ValueError("text must contain ASCII digits")'}]},
    {"description": "swap parsed hour and minute fields",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "    hour_text = text[:2]\n    minute_text = text[3:]",
                "replace": "    hour_text = text[3:]\n    minute_text = text[:2]"}]},
    {"description": "swap hour and minute terms in the parse formula",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "return hour * 60 + minute",
                "replace": "return minute * 60 + hour"}]},
    {"description": "reject hour/minute range only when both are out of range",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "if hour > 23 or minute > 59:",
                "replace": "if hour > 23 and minute > 59:"}]},
    {"description": "parse_hhmm returns a string instead of an int",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "return hour * 60 + minute",
                "replace": "return str(hour * 60 + minute)"}]},
    {"description": "raise TypeError instead of ValueError for bool or non-int format minutes",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": '    if isinstance(minutes, bool) or not isinstance(minutes, int):\n        raise ValueError("minutes must be an int in 0..1439")',
                "replace": '    if isinstance(minutes, bool) or not isinstance(minutes, int):\n        raise TypeError("minutes must be an int in 0..1439")'}]},
    {"description": "raise TypeError instead of ValueError for out-of-range format minutes",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": '    if minutes < 0 or minutes > 1439:\n        raise ValueError("minutes must be an int in 0..1439")',
                "replace": '    if minutes < 0 or minutes > 1439:\n        raise TypeError("minutes must be an int in 0..1439")'}]},
    {"description": "reject zero minutes in format_hhmm",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "if minutes < 0 or minutes > 1439:",
                "replace": "if minutes <= 0 or minutes > 1439:"}]},
    {"description": "reject 1439 minutes in format_hhmm",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": "if minutes < 0 or minutes > 1439:",
                "replace": "if minutes < 0 or minutes >= 1439:"}]},
    {"description": "format_hhmm returns integer digits instead of a string",
     "edits": [{"path": "schedpkg/timeparse.py",
                "find": 'return f"{hour:02d}:{minute:02d}"',
                "replace": "return hour * 100 + minute"}]},
    {"description": "parse first slot end from second slot end",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "a_end = parse_hhmm(end_a)",
                "replace": "a_end = parse_hhmm(end_b)"}]},
    {"description": "parse second slot end from first slot end",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "b_end = parse_hhmm(end_b)",
                "replace": "b_end = parse_hhmm(end_a)"}]},
    {"description": "parse first slot start from second slot start",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "a_start = parse_hhmm(start_a)",
                "replace": "a_start = parse_hhmm(start_b)"}]},
    {"description": "require both slots reversed before rejecting ordering",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "if a_start >= a_end or b_start >= b_end:",
                "replace": "if a_start >= a_end and b_start >= b_end:"}]},
    {"description": "raise TypeError instead of ValueError for invalid slot ordering",
     "edits": [{"path": "schedpkg/slots.py",
                "find": 'raise ValueError("each slot must have start strictly before end")',
                "replace": 'raise TypeError("each slot must have start strictly before end")'}]},
    {"description": "overlap_minutes returns a float",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "return max(0, min(a_end, b_end) - max(a_start, b_start))",
                "replace": "return float(max(0, min(a_end, b_end) - max(a_start, b_start)))"}]},
    {"description": "overlap_minutes returns a string",
     "edits": [{"path": "schedpkg/slots.py",
                "find": "return max(0, min(a_end, b_end) - max(a_start, b_start))",
                "replace": "return str(max(0, min(a_end, b_end) - max(a_start, b_start)))"}]},
]

_H18_CASE = {
    "id": "H18_sched_time_slots",
    "title": "Time parsing, formatting, and slot overlap across two modules",
    "expected_autonomous_status": "satisfied",
    "package": "schedpkg",
    "rel": "schedpkg/timeparse.py",
    "target": "schedpkg.timeparse:parse_hhmm",
    "required_files": ["schedpkg/timeparse.py", "schedpkg/slots.py"],
    "spec": [
        "Create schedpkg/timeparse.py exposing parse_hhmm(text) and format_hhmm(minutes), and schedpkg/slots.py exposing overlap_minutes(start_a, end_a, start_b, end_b).",
        "parse_hhmm requires a str (including str subclasses) of exactly 5 characters matching HH:MM where HH is two ASCII digits 00..23 and MM is two ASCII digits 00..59, otherwise raising ValueError; it returns the exact int (not bool) minutes since midnight equal to hour * 60 + minute.",
        "format_hhmm requires an int (not bool) in 0..1439 with both 0 and 1439 accepted inclusively, otherwise raising ValueError, and returns the canonical zero-padded two-digit HH:MM str such that parse_hhmm(format_hhmm(m)) round-trips to m.",
        "overlap_minutes parses all four HH:MM str arguments with parse_hhmm and requires each slot start strictly before its end, otherwise raising ValueError; it returns max(0, min(end_a, end_b) - max(start_a, start_b)) as an exact int (not bool) overlap in minutes, which is 0 for disjoint or touching slots, supports full-day boundaries from 00:00 to 23:59, and is symmetric in the two slots.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h18_sched.py",
                       "code": _H18_VISIBLE}],
    "gold_files": {"schedpkg/__init__.py": "",
                   "schedpkg/timeparse.py": _H18_TIMEPARSE_SRC,
                   "schedpkg/slots.py": _H18_SLOTS_SRC},
    "gold_contract": _H18_CONTRACT,
    "reference_invariants": [{
        "id": "H18-I1", "statement": _H18_INVARIANT,
        "target": "schedpkg.timeparse:parse_hhmm",
        "contract_refs": ["parse_hhmm", "format_hhmm", "overlap_minutes"],
        "covers": ["parse_hhmm", "format_hhmm", "overlap_minutes",
                   "ValueError"],
        "oracle": "relation"}],
    "gold_tests": _H18_GOLD_TESTS,
    "gold_mutations": _H18_MUTATIONS,
    "clauses": _clauses(
        ("validation", [["parse_hhmm"], ["format_hhmm"],
                        ["overlap_minutes"], ["valueerror"],
                        ["str", "string"], ["int", "ints", "integer",
                                            "integers"],
                        ["bool", "bools"]]),
        ("time_format", [["hh:mm"], ["ascii", "ascii digits", "digits"],
                         ["00..23", "00-23", "0..23", "23"],
                         ["00..59", "00-59", "0..59", "59"],
                         ["exactly five characters", "exactly 5 characters",
                          "five characters", "5 characters", "exactly five",
                          "exactly 5", "length five", "length 5"]]),
        ("parse_formula", [["parse_hhmm"],
                           ["minutes since midnight", "total minutes",
                            "hour * 60 + minute", "hour*60+minute",
                            "hh * 60", "* 60", "int(s[0:2])",
                            "minute", "minutes"],
                           ["int", "integer"]]),
        ("format_roundtrip", [["format_hhmm"],
                              ["zero-padded", "zero padded", "two-digit",
                               "2-digit", "canonical", ":02d", "02d",
                               "length exactly 5", "exactly 5",
                               "5 characters", "format_hhmm"],
                              ["round-trip", "round-trips", "round trip",
                               "round trips", "parse_hhmm(format_hhmm",
                               "inverse"],
                              ["0..1439", "0-1439", "0 to 1439",
                               "0 through 1439"]]),
        ("overlap_computation", [["overlap_minutes"], ["max", "maximum"],
                                 ["min", "minimum"], ["0", "zero"],
                                 ["disjoint", "touching", "touch",
                                  "do not overlap", "no overlap"],
                                 ["int", "integer"],
                                 ["four", "all four", "4", "start_a",
                                  "start_b", "end_a", "end_b"],
                                 ["parses", "parse", "parsed", "parse_hhmm",
                                  "validates", "validate"]]),
        ("slot_ordering", [["start", "start_a", "start_b"],
                           ["end", "end_a", "end_b"],
                           ["strictly before", "start < end",
                            "start before end", "strictly less",
                            "earlier than", "start_a >= end_a",
                            "before end", ">="]]),
        ("symmetry", [["symmetric", "symmetry", "symmetric between",
                       "swapping", "swapped", "exchanged", "commute",
                       "order of the slots", "== overlap_minutes",
                       "overlap_minutes(start_a", "start_b, end_b, start_a",
                       "order of the slot"]])
    ),
    "obligation_domains": {
        "validation": "invalid_input",
        "time_format": "transformation",
        "parse_formula": "computation",
        "format_roundtrip": "transformation",
        "overlap_computation": "computation",
        "slot_ordering": "transformation",
        "symmetry": "computation",
    },
    "obligation_facts": {
        "validation": [
            {"op": "export_present", "module": "schedpkg.timeparse",
             "symbol": "parse_hhmm"},
            {"op": "export_present", "module": "schedpkg.timeparse",
             "symbol": "format_hhmm"},
            {"op": "export_present", "module": "schedpkg.slots",
             "symbol": "overlap_minutes"},
            {"op": "raises_includes", "module": "schedpkg.timeparse",
             "symbol": "parse_hhmm", "exception": "ValueError"},
            {"op": "raises_includes", "module": "schedpkg.timeparse",
             "symbol": "format_hhmm", "exception": "ValueError"},
            {"op": "raises_includes", "module": "schedpkg.slots",
             "symbol": "overlap_minutes", "exception": "ValueError"},
            {"op": "signature_matches", "module": "schedpkg.timeparse",
             "symbol": "parse_hhmm", "signature": "parse_hhmm(text)"},
            {"op": "signature_matches", "module": "schedpkg.timeparse",
             "symbol": "format_hhmm",
             "signature": "format_hhmm(minutes)"},
            {"op": "signature_matches", "module": "schedpkg.slots",
             "symbol": "overlap_minutes",
             "signature": "overlap_minutes(start_a, end_a, start_b, end_b)"},
        ],
    },
}

# ---------------------------------------------------------------------------
# H19: graphpkg -- deterministic lexicographic topological ordering
# ---------------------------------------------------------------------------
_H19_VISIBLE = '''\
from graphpkg.dag import topological_order


def test_topological_order_probe():
    assert topological_order([], []) == []
    assert topological_order(["b", "a"], []) == ["a", "b"]
    assert topological_order(["a", "b", "c"], [("a", "b"), ("a", "c")]) == [
        "a", "b", "c"]
'''

_H19_SRC = '''\
"""Deterministic lexicographic topological ordering for a DAG."""
import heapq


def _check_nodes(nodes):
    if not isinstance(nodes, (list, tuple)):
        raise ValueError("nodes must be a list or tuple")
    seen = set()
    for node in nodes:
        if not isinstance(node, str) or not node:
            raise ValueError("every node must be a non-empty str")
        if node in seen:
            raise ValueError("nodes must be unique")
        seen.add(node)
    return seen


def topological_order(nodes, edges):
    node_set = _check_nodes(nodes)
    if not isinstance(edges, (list, tuple)):
        raise ValueError("edges must be a list or tuple")
    cleaned = []
    edge_seen = set()
    for item in edges:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("each edge must be a (before, after) pair")
        before, after = item
        if not isinstance(before, str) or not isinstance(after, str):
            raise ValueError("edge endpoints must be str")
        if before not in node_set or after not in node_set:
            raise ValueError("edge endpoints must be known nodes")
        if before == after:
            raise ValueError("self edges are not allowed")
        if (before, after) in edge_seen:
            raise ValueError("duplicate edges are not allowed")
        edge_seen.add((before, after))
        cleaned.append((before, after))
    indegree = {node: 0 for node in node_set}
    outgoing = {node: [] for node in node_set}
    for before, after in cleaned:
        outgoing[before].append(after)
        indegree[after] += 1
    ready = [node for node in node_set if indegree[node] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        node = heapq.heappop(ready)
        order.append(node)
        for nxt in sorted(outgoing[node]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)
    if len(order) != len(node_set):
        raise ValueError("graph contains a cycle")
    return order
'''

_H19_CONTRACT = {
    "exports": [
        {
            "module": "graphpkg.dag", "symbol": "topological_order",
            "kind": "function", "signature": "topological_order(nodes, edges)",
            "parameters": {
                "nodes": "list or tuple of unique non-empty str node names (str subclasses accepted); empty allowed",
                "edges": "list or tuple of distinct (before, after) 2-element list/tuple pairs of known node str names (str subclasses accepted), no self-edges",
            },
            "returns": "new list of node strings (never the input nodes alias) in lexicographically smallest topological order using ordinary Python str code-point ordering",
            "raises": ["ValueError: invalid nodes/edges, unknown nodes, duplicate nodes/edges, self-edges, or a cycle"],
            "behavior": [
                "nodes must be a list or tuple of unique non-empty strings (str subclasses accepted) and edges must be a list or tuple of distinct 2-element list/tuple pairs of strings naming known nodes (str subclasses accepted) with no self-edges, otherwise raises ValueError",
                "rejects duplicate nodes, duplicate edges, unknown edge endpoints, and self-edges with ValueError",
                "returns a new list (never an alias of the input nodes list) of all nodes in a topological order where every edge's before appears earlier than its after",
                "when multiple nodes have indegree zero, repeatedly selects the lexicographically smallest available node using ordinary Python str code-point ordering so the result is deterministic and independent of edge order",
                "raises ValueError when the graph contains a cycle and returns [] for empty nodes; includes isolated and multi-character nodes in lexicographic order",
                "does not mutate the input nodes, input edges, inner edge lists, or edge order",
            ],
            "testability": "pure in-memory function; no I/O",
        },
    ],
    "testability": ["pure in-memory function; no I/O"],
}

_H19_INVARIANT = (
    "topological_order(nodes, edges) in graphpkg.dag requires nodes to be a list "
    "or tuple of unique non-empty str names (str subclasses accepted) and edges "
    "to be a list or tuple of distinct 2-element list/tuple pairs (before, after) "
    "whose endpoints are known node str names (str subclasses accepted) and not "
    "self-edges, otherwise raising ValueError; it returns a new list (never the "
    "input nodes list alias) containing every node in a valid topological order "
    "where each edge's before appears earlier than its after, resolving ties by "
    "repeatedly choosing the lexicographically smallest available node with "
    "indegree zero using ordinary Python str code-point ordering; a cycle raises "
    "ValueError, duplicate nodes or duplicate edges or unknown endpoints or "
    "self-edges are rejected, empty nodes return [], isolated and "
    "multi-character nodes are included, edge order does not affect the result, "
    "and the input nodes and edges including inner edge lists are not mutated."
)

_H19_GOLD_TESTS = [{
    "name": "test_topological_order_black_box",
    "kind": "property",
    "code": '''\
import heapq
import itertools

from graphpkg.dag import topological_order


def _reference(nodes, edges):
    outgoing = {n: [] for n in nodes}
    indegree = {n: 0 for n in nodes}
    for before, after in edges:
        outgoing[before].append(after)
        indegree[after] += 1
    ready = [n for n in nodes if indegree[n] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        n = heapq.heappop(ready)
        order.append(n)
        for nxt in outgoing[n]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)
    if len(order) != len(nodes):
        return None
    return order


def _expect_value_error(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def test_topological_order_examples():
    assert topological_order([], []) == []
    assert topological_order([], ()) == []
    assert topological_order(["a"], []) == ["a"]
    assert topological_order(["b", "a"], []) == ["a", "b"]
    assert topological_order(["a", "b", "c"], [("a", "b"), ("a", "c")]) == [
        "a", "b", "c"]
    assert topological_order(["c", "b", "a"], [("a", "c")]) == [
        "a", "b", "c"]
    assert topological_order(["d", "c", "b", "a"],
                             [("a", "b"), ("a", "c"), ("b", "d"),
                              ("c", "d")]) == ["a", "b", "c", "d"]
    assert topological_order(["d", "c", "b", "a"],
                             [("b", "a"), ("c", "d")]) == [
        "b", "a", "c", "d"]
    assert topological_order(["a", "b", "aa"],
                             [("a", "aa"), ("b", "aa")]) == [
        "a", "b", "aa"]
    assert topological_order(["y", "x"], [["y", "x"]]) == ["y", "x"]
    assert topological_order(["aa", "b", "A"], []) == ["A", "aa", "b"]
    assert topological_order((), []) == []
    assert topological_order(("b", "a"), ()) == ["a", "b"]
    assert topological_order(("c", "a", "b"), (("a", "c"),)) == [
        "a", "b", "c"]
    assert topological_order(("b", "a", "c"), [("a", "c")]) == [
        "a", "b", "c"]
    assert topological_order(["a10", "a2", "aa", "ab", "b", "B"], []) == [
        "B", "a10", "a2", "aa", "ab", "b"]
    class _Str(str):
        pass
    sub_nodes = [_Str("b"), "a", _Str("c")]
    sub_out = topological_order(sub_nodes, [])
    assert sub_out == ["a", "b", "c"]
    assert all(isinstance(x, str) for x in sub_out)
    assert topological_order(
        ["a", "b", "c"], [(_Str("a"), _Str("c")), ("b", "c")]) == [
            "a", "b", "c"]


def test_topological_order_larger_graph_and_edge_order():
    nodes = ["setup", "fetch", "compile", "test", "package", "deploy",
             "lint", "docs", "v2", "v10"]
    edges = [["setup", "fetch"], ("setup", "lint"), ("fetch", "compile"),
             ("lint", "compile"), ("compile", "test"), ("compile", "package"),
             ("test", "package"), ("package", "deploy"), ("docs", "package"),
             ("v2", "deploy"), ("v10", "deploy")]
    nodes_snap = list(nodes)
    edges_snap = [list(e) if isinstance(e, list) else e for e in edges]
    expected = _reference(nodes, edges)
    got = topological_order(nodes, edges)
    assert got == expected
    assert isinstance(got, list)
    assert sorted(got) == sorted(nodes)
    pos = {n: i for i, n in enumerate(got)}
    assert all(pos[a] < pos[b] for a, b in edges)
    assert nodes == nodes_snap
    assert [list(e) if isinstance(e, list) else e for e in edges] == edges_snap
    assert edges[0] == ["setup", "fetch"]
    assert topological_order(
        nodes, list(reversed(edges))) == expected
    assert topological_order(
        tuple(nodes), tuple(tuple(e) for e in edges)) == expected
    sorted_nodes = ["a", "b", "c"]
    sorted_snap = list(sorted_nodes)
    out = topological_order(sorted_nodes, [("a", "b")])
    assert out == ["a", "b", "c"]
    assert out is not sorted_nodes
    out.append("tamper")
    assert sorted_nodes == sorted_snap
    empty = []
    empty_out = topological_order(empty, [])
    assert empty_out == [] and empty_out is not empty


def test_topological_order_validation_and_immutability():
    nodes = ["c", "b", "a"]
    edges = [("a", "c"), ["b", "c"]]
    nodes_snap = list(nodes)
    edges_snap = [tuple(e) for e in edges]
    out = topological_order(nodes, edges)
    assert out == ["a", "b", "c"]
    assert nodes == nodes_snap
    assert [tuple(e) for e in edges] == edges_snap
    assert isinstance(out, list)
    assert all(isinstance(x, str) for x in out)
    assert out is not nodes
    bad_nodes = [None, "ab", 5, {"a": 1}, [""], [None], [1], [True],
                 [b"a"], [["a"]], ["a", "a"], ("a", "a"), ["a", "a", "b"]]
    for bad in bad_nodes:
        assert _expect_value_error(topological_order, bad, []), repr(bad)
    bad_edges = [
        None, "ab", 5, {"a": "b"}, {("a", "b")}, ["ab"],
        [{"a": "b", "b": "a"}], [("a",)],
        [("a", "b", "c")], [(1, "a")], [("a", 2)], [("a", "z")],
        [("z", "a")], [("a", "a")], [("a", "b"), ("b", "b")],
        [("a", "b"), ("a", "b")],
        [("a", ["b"])], [["a"]], [("a", "b"), ("c", "d")],
    ]
    for bad in bad_edges:
        assert _expect_value_error(topological_order, ["a", "b"], bad), repr(bad)
    cycles = [
        (["a", "b"], [("a", "b"), ("b", "a")]),
        (["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")]),
        (["a", "b", "c", "d"], [("a", "b"), ("b", "c"), ("c", "d"),
                                ("d", "b")]),
    ]
    for ns, es in cycles:
        assert _expect_value_error(topological_order, ns, es), (ns, es)


def test_topological_order_property_matrix():
    nodes = ["a", "b", "c"]
    pairs = [(u, v) for u in nodes for v in nodes if u != v]
    for mask in range(1 << len(pairs)):
        edges = [pairs[i] for i in range(len(pairs)) if (mask >> i) & 1]
        for perm in itertools.permutations(nodes):
            for ns in (list(perm), tuple(perm)):
                for es in (list(edges), tuple(edges)):
                    ref = _reference(ns, es)
                    if ref is None:
                        assert _expect_value_error(
                            topological_order, ns, es), (perm, edges, es)
                    else:
                        got = topological_order(ns, es)
                        assert got == ref, (perm, edges, es)
                        assert isinstance(got, list)
                        assert sorted(got) == sorted(nodes)
                        pos = {n: i for i, n in enumerate(got)}
                        assert all(pos[a] < pos[b] for a, b in edges), (
                            perm, edges, es)
''',
}]

_H19_MUTATIONS = [
    {"description": "accept a string as the nodes container",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "if not isinstance(nodes, (list, tuple)):",
                "replace": "if not isinstance(nodes, (list, tuple, str)):"}]},
    {"description": "accept empty node names",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "if not isinstance(node, str) or not node:",
                "replace": "if not isinstance(node, str):"}]},
    {"description": "accept duplicate node names",
     "edits": [{"path": "graphpkg/dag.py",
                "find": '        if node in seen:\n            raise ValueError("nodes must be unique")',
                "replace": '        if False:\n            raise ValueError("nodes must be unique")'}]},
    {"description": "accept any iterable edges container such as a set",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "if not isinstance(edges, (list, tuple)):",
                "replace": "if False:"}]},
    {"description": "ignore extra elements beyond an edge pair",
     "edits": [{"path": "graphpkg/dag.py",
                "find": '        if not isinstance(item, (list, tuple)) or len(item) != 2:\n            raise ValueError("each edge must be a (before, after) pair")\n        before, after = item',
                "replace": '        if not isinstance(item, (list, tuple)) or len(item) < 2:\n            raise ValueError("each edge must be a (before, after) pair")\n        before, after = item[0], item[1]'}]},
    {"description": "skip edge endpoint string validation",
     "edits": [{"path": "graphpkg/dag.py",
                "find": '        if not isinstance(before, str) or not isinstance(after, str):\n            raise ValueError("edge endpoints must be str")',
                "replace": "        pass"}]},
    {"description": "skip unknown endpoint validation",
     "edits": [{"path": "graphpkg/dag.py",
                "find": '        if before not in node_set or after not in node_set:\n            raise ValueError("edge endpoints must be known nodes")',
                "replace": '        if False:\n            raise ValueError("edge endpoints must be known nodes")'}]},
    {"description": "accept duplicate edges instead of rejecting them",
     "edits": [{"path": "graphpkg/dag.py",
                "find": '        if (before, after) in edge_seen:\n            raise ValueError("duplicate edges are not allowed")',
                "replace": '        if False:\n            raise ValueError("duplicate edges are not allowed")'}]},
    {"description": "assign indegree one instead of incrementing",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "indegree[after] += 1",
                "replace": "indegree[after] = 1"}]},
    {"description": "select the largest ready node instead of smallest",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "node = heapq.heappop(ready)",
                "replace": "node = ready.pop()"}]},
    {"description": "never decrement successor indegree",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "indegree[nxt] -= 1",
                "replace": "indegree[nxt] -= 0"}]},
    {"description": "release successors while indegree is still one",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "if indegree[nxt] == 0:",
                "replace": "if indegree[nxt] <= 1:"}]},
    {"description": "ignore cycles instead of raising ValueError",
     "edits": [{"path": "graphpkg/dag.py",
                "find": '    if len(order) != len(node_set):\n        raise ValueError("graph contains a cycle")',
                "replace": "    if False:\n        raise ValueError(\"graph contains a cycle\")"}]},
    {"description": "reverse input nodes list as a side effect",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "    return order",
                "replace": "    if isinstance(nodes, list):\n        nodes.reverse()\n    return order"}]},
    {"description": "return a tuple instead of a list",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "    return order",
                "replace": "    return tuple(order)"}]},
    {"description": "reverse the topological order before returning",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "    return order",
                "replace": "    return list(reversed(order))"}]},
    {"description": "reject tuple nodes containers even though tuples are allowed",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "if not isinstance(nodes, (list, tuple)):",
                "replace": "if not isinstance(nodes, list):"}]},
    {"description": "reject tuple edges containers even though tuples are allowed",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "if not isinstance(edges, (list, tuple)):",
                "replace": "if not isinstance(edges, list):"}]},
    {"description": "reverse the input edges list as a side effect",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "    return order",
                "replace": "    if isinstance(edges, list):\n        edges.reverse()\n    return order"}]},
    {"description": "omit isolated nodes that have no outgoing edges",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "    ready = [node for node in node_set if indegree[node] == 0]",
                "replace": "    ready = [node for node in node_set if indegree[node] == 0 and outgoing[node]]"}]},
    {"description": "ignore self-edges instead of rejecting them",
     "edits": [{"path": "graphpkg/dag.py",
                "find": '        if before == after:\n            raise ValueError("self edges are not allowed")',
                "replace": "        if before == after:\n            continue"}]},
    {"description": "accept string edge items of length two",
     "edits": [{"path": "graphpkg/dag.py",
                "find": '        if not isinstance(item, (list, tuple)) or len(item) != 2:\n            raise ValueError("each edge must be a (before, after) pair")\n        before, after = item',
                "replace": '        if not isinstance(item, (list, tuple, str)) or len(item) != 2:\n            raise ValueError("each edge must be a (before, after) pair")\n        before, after = item'}]},
    {"description": "accept dict edge items with two keys",
     "edits": [{"path": "graphpkg/dag.py",
                "find": '        if not isinstance(item, (list, tuple)) or len(item) != 2:\n            raise ValueError("each edge must be a (before, after) pair")\n        before, after = item',
                "replace": '        if not isinstance(item, (list, tuple, dict)) or len(item) != 2:\n            raise ValueError("each edge must be a (before, after) pair")\n        before, after = item'}]},
    {"description": "reverse edge direction by swapping before and after",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "        before, after = item",
                "replace": "        after, before = item"}]},
    {"description": "validate unknown endpoints only when both endpoints are unknown",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "if before not in node_set or after not in node_set:",
                "replace": "if before not in node_set and after not in node_set:"}]},
    {"description": "initialize every node indegree to one",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "indegree = {node: 0 for node in node_set}",
                "replace": "indegree = {node: 1 for node in node_set}"}]},
    {"description": "break ready-node ties by input node order instead of lexicographic order",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "        node = heapq.heappop(ready)",
                "replace": "        node = next(n for n in nodes if n in ready)\n        ready.remove(node)"}]},
    {"description": "break ready-node ties by node length before lexicographic order",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "        node = heapq.heappop(ready)",
                "replace": "        node = min(ready, key=lambda n: (len(n), n))\n        ready.remove(node)"}]},
    {"description": "raise TypeError instead of ValueError for duplicate nodes",
     "edits": [{"path": "graphpkg/dag.py",
                "find": '        if node in seen:\n            raise ValueError("nodes must be unique")',
                "replace": '        if node in seen:\n            raise TypeError("nodes must be unique")'}]},
    {"description": "return the input nodes list alias when it matches the result",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "    return order",
                "replace": "    if isinstance(nodes, list) and order == nodes:\n        return nodes\n    return order"}]},
    {"description": "clear inner list edge pairs as a side effect",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "        before, after = item",
                "replace": "        before, after = item\n        if isinstance(item, list):\n            item.clear()"}]},
    {"description": "reject str-subclass node names",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "if not isinstance(node, str) or not node:",
                "replace": "if type(node) is not str or not node:"}]},
    {"description": "reject str-subclass edge endpoints",
     "edits": [{"path": "graphpkg/dag.py",
                "find": "if not isinstance(before, str) or not isinstance(after, str):",
                "replace": "if type(before) is not str or type(after) is not str:"}]},
]

_H19_CASE = {
    "id": "H19_topological_order",
    "title": "Deterministic lexicographic topological ordering",
    "expected_autonomous_status": "satisfied",
    "package": "graphpkg",
    "rel": "graphpkg/dag.py",
    "target": "graphpkg.dag:topological_order",
    "required_files": ["graphpkg/dag.py"],
    "spec": [
        "Create graphpkg/dag.py exposing function topological_order(nodes, edges).",
        "nodes must be a list or tuple of unique non-empty strings (str subclasses accepted; an empty nodes list or tuple is allowed); edges must be a list or tuple of distinct 2-element list or tuple pairs (before, after) whose endpoints are strings that are known nodes among the nodes (str subclasses accepted) and are not self-edges; otherwise raise ValueError.",
        "Return a new list (never the input nodes list alias) of every node string in a valid topological order where every node appears and every edge's before appears earlier than its after, breaking ties by repeatedly selecting the lexicographically smallest available node with indegree zero using ordinary Python str (Unicode code point) lexicographic ordering.",
        "If the graph contains a cycle, raise ValueError; duplicate nodes or duplicate edges, unknown endpoints, and self-edges are rejected rather than ignored.",
        "Empty nodes returns [], isolated and multi-character labels are included in lexicographic order, edge order does not affect the result, and the input nodes and edges (including inner edge lists) are not mutated.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h19_topo.py",
                       "code": _H19_VISIBLE}],
    "gold_files": {"graphpkg/__init__.py": "",
                   "graphpkg/dag.py": _H19_SRC},
    "gold_contract": _H19_CONTRACT,
    "reference_invariants": [{
        "id": "H19-I1", "statement": _H19_INVARIANT,
        "target": "graphpkg.dag:topological_order",
        "contract_refs": ["topological_order"],
        "covers": ["topological_order", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": _H19_GOLD_TESTS,
    "gold_mutations": _H19_MUTATIONS,
    "clauses": _clauses(
        ("validation", [["nodes"], ["edges"], ["valueerror"],
                        ["str", "string", "strings"],
                        ["unique", "distinct", "no duplicates",
                         "duplicate elements"],
                        ["duplicate", "duplicates"],
                        ["known node", "known nodes", "endpoints are known",
                         "among the nodes", "endpoints among",
                         "known endpoint", "member of nodes",
                         "member of the node", "in nodes"],
                        ["self-edge", "self-edges", "self edge",
                         "self edges", "selfedge"],
                        ["unknown", "unknown endpoint", "unknown endpoints",
                         "unknown node", "not known", "not a known",
                         "member of nodes", "not a member", "among nodes",
                         "not in nodes"]]),
        ("cycle", [["cycle", "cycles", "cyclic"], ["valueerror"]]),
        ("order_edges", [["before"], ["after"],
                         ["earlier", "earlier than", "appears earlier",
                          "precedes", "comes before", "appear before",
                          "places before", "strictly before", "before after",
                          "before strictly"],
                         ["all nodes", "every node", "each node",
                          "includes isolated nodes",
                          "isolated nodes are included",
                          "permutation of nodes", "len(result) == len(nodes)",
                          "sorted(result) == sorted(nodes)"]]),
        ("lexicographic_tie",
         [["lexicographic", "lexicographically"],
          ["smallest", "minimum", "least", "min", "min(", "min(a",
           "min(a_k)"],
          ["indegree zero", "zero indegree", "indegree is zero",
           "available", "ready", "predecessors", "already been emitted",
           "already emitted", "emitted at positions"]]),
        ("immutability", [["does not mutate", "not mutate", "never mutates",
                           "without mutating", "unchanged", "new list",
                           "not mutated", "are not mutated"]]),
        ("empty_isolated", [["empty"],
                            ["isolated", "isolate", "no edges",
                             "disconnected", "no incident edges",
                             "incident edges", "isolated nodes"]]),
        ("input_shapes", [["list", "lists"], ["tuple", "tuples"],
                          ["2-element", "two-element", "pair", "pairs"]]),
    ),
    "obligation_domains": {
        "validation": "invalid_input",
        "cycle": "invalid_input",
        "order_edges": "transformation",
        "lexicographic_tie": "computation",
        "immutability": "state_transition",
        "empty_isolated": "boundary_condition",
        "input_shapes": "transformation",
    },
    "obligation_facts": {
        "validation": [
            {"op": "export_present", "module": "graphpkg.dag",
             "symbol": "topological_order"},
            {"op": "raises_includes", "module": "graphpkg.dag",
             "symbol": "topological_order", "exception": "ValueError"},
            {"op": "signature_matches", "module": "graphpkg.dag",
             "symbol": "topological_order",
             "signature": "topological_order(nodes, edges)"},
        ],
    },
}

# ---------------------------------------------------------------------------
# H20: bankpkg -- strict dollar amount parsing into integer cents
# ---------------------------------------------------------------------------
_H20_VISIBLE = '''\
from bankpkg.money import parse_cents


def test_parse_cents_probe():
    assert parse_cents("0") == 0
    assert parse_cents("$12.34") == 1234
    assert parse_cents("7.05") == 705
'''

_H20_SRC = r'''\
"""Parse strict dollar amount strings into integer cents."""
import re

_PATTERN = re.compile(r"\$?(0|[1-9][0-9]*)(?:\.([0-9]{2}))?")


def parse_cents(text):
    if not isinstance(text, str) or not text:
        raise ValueError("text must be a non-empty str")
    match = _PATTERN.fullmatch(text)
    if match is None:
        raise ValueError("text must be a valid dollar amount")
    dollars = int(match.group(1))
    cents = int(match.group(2) or "0")
    return dollars * 100 + cents
'''

_H20_CONTRACT = {
    "exports": [
        {
            "module": "bankpkg.money", "symbol": "parse_cents",
            "kind": "function", "signature": "parse_cents(text)",
            "parameters": {
                "text": "non-empty str (including str subclasses) amount with optional at most one leading ASCII '$' (U+0024), integer part 0 or nonzero-leading ASCII digits, optional '.' plus exactly two ASCII digits",
            },
            "returns": "exact int (not bool) cents equal to dollars * 100 + cents, with 00 cents when no fraction",
            "raises": ["ValueError: non-str, empty, or text not matching the strict dollar amount grammar"],
            "behavior": [
                "accepts exactly one positional argument and raises TypeError for missing or extra arguments",
                "requires a non-empty str (including str subclasses) with at most one optional leading ASCII '$' dollar sign (U+0024); repeated '$$', fullwidth dollar signs, and other symbols raise ValueError",
                "integer part is either the single digit 0 or a nonzero ASCII digit followed by zero or more ASCII digits, so leading zeros such as 00 or 01 are rejected and fullwidth or non-ASCII digits are rejected",
                "optional fractional part is '.' followed by exactly two ASCII digits, contributing cents; missing fraction means 00 cents",
                "rejects commas, signs such as '-' or '+', whitespace including spaces, tabs, newlines, and carriage returns, non-ASCII digits, and any other characters or trailing content with ValueError",
                "returns the exact int (not bool) cents equal to dollars * 100 + cents; '0', '$0', '0.00', and '$0.00' are valid and return 0 and '0.01' returns 1",
            ],
            "testability": "pure in-memory function; no I/O",
        },
    ],
    "testability": ["pure in-memory function; no I/O"],
}

_H20_INVARIANT = (
    "parse_cents(text) accepts exactly one argument (missing or extra arguments "
    "raise TypeError) and requires a non-empty str (including str subclasses) "
    "with at most one optional leading ASCII '$' dollar sign (U+0024; repeated "
    "'$$' and fullwidth dollar signs are rejected) and otherwise raises "
    "ValueError; after the optional '$' the integer part is either the single "
    "digit 0 or a nonzero ASCII digit followed by zero or more ASCII digits with "
    "no leading zeros, plus an optional fractional part of '.' followed by "
    "exactly two ASCII digits; commas, signs, whitespace such as spaces, tabs, "
    "newlines, and carriage returns, non-ASCII or fullwidth digits, and other "
    "characters are rejected with ValueError, and the function returns an exact "
    "int (not bool) equal to dollars * 100 + cents (00 cents when absent), so 0, "
    "$0, 0.00, and $0.00 are valid and return 0 while 0.01 returns 1."
)

_H20_GOLD_TESTS = [{
    "name": "test_parse_cents_black_box",
    "kind": "property",
    "code": r'''\
import random

from bankpkg.money import parse_cents


def _expect_value_error(value):
    try:
        parse_cents(value)
    except ValueError:
        return True
    return False


def _expect_type_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except TypeError:
        return True
    return False


def test_parse_cents_examples_and_matrix():
    assert parse_cents("0") == 0
    assert parse_cents("$0") == 0
    assert type(parse_cents("$0")) is int
    assert parse_cents("0.00") == 0
    assert parse_cents("$0.00") == 0
    assert parse_cents("0.01") == 1
    assert parse_cents("$0.99") == 99
    assert parse_cents("5") == 500
    assert parse_cents("7.05") == 705
    assert parse_cents("$12.34") == 1234
    assert parse_cents("$123456") == 12345600
    assert parse_cents("999999.99") == 99999999
    assert parse_cents("12345678901234567890.99") == 1234567890123456789099
    for dollars in (0, 1, 2, 9, 10, 11, 99, 100, 123, 1000, 123456):
        for cents in (None, 0, 1, 5, 9, 10, 99):
            for prefix in ("", "$"):
                if cents is None:
                    text = f"{prefix}{dollars}"
                    expected = dollars * 100
                else:
                    text = f"{prefix}{dollars}.{cents:02d}"
                    expected = dollars * 100 + cents
                got = parse_cents(text)
                assert got == expected, text
                assert type(got) is int


def test_parse_cents_subclass_arity_and_randomized():
    class _Str(str):
        pass
    assert parse_cents(_Str("$12.34")) == 1234
    assert parse_cents(_Str("0")) == 0
    assert parse_cents(_Str("7.05")) == 705
    assert type(parse_cents(_Str("$0"))) is int
    assert _expect_value_error(_Str("bad"))
    assert _expect_type_error(parse_cents)
    assert _expect_type_error(parse_cents, "1", 2)
    assert _expect_type_error(parse_cents, "1", default=0)
    rng = random.Random(12345)
    for _ in range(250):
        dollars = rng.choice([0, 1, 9, 10, 42, 99, 100, 123, 999, 100000,
                              rng.randrange(1, 10 ** 12)])
        dollars_text = "0" if dollars == 0 else str(dollars)
        cents = rng.choice([None, 0, 1, 9, 10, 50, 99,
                            rng.randrange(0, 100)])
        prefix = "$" if rng.randrange(2) else ""
        if cents is None:
            text = prefix + dollars_text
            expected = dollars * 100
        else:
            text = f"{prefix}{dollars_text}.{cents:02d}"
            expected = dollars * 100 + cents
        got = parse_cents(text)
        assert type(got) is int, text
        assert got == expected, text


def test_parse_cents_validation():
    bad = (
        None, 5, True, 3.5, b"12.34", ["12.34"], {"12": 34},
        "", "$", ".50", "0.", "0.0", "0.001", "12.3", "12.345", "12.",
        "01", "00", "000", "01.00", "00.00", "012.34",
        "-1", "-1.00", "+1", "+0.50", "1,000", "12,34", "$1,000.00",
        " 1.00", "1.00 ", "$ 1.00", "1.00$", "1$", "$$1", "$-1",
        "$+1", "1.2a", "1e2", "NaN", "Infinity", "abc", "$abc", "1.00x",
        "١٢.٣٤", "１２.３４", "١٢.34", "12.٣٤", "１2.34", "12.３４",
        "＄12.34", "＄0", "＄ 1", "＄", "﹩1",
        "12.34\n", "12.34\r", "\n12.34", "\r12.34", "12.34\r\n",
        "\t12.34", "12.34\t", "12.34\n\t", "\v12.34", "12.34\v",
        "12.34\f", "12.34 \t", "12 .34", "12. 34",
        "1..00", "1.2.3", "$.50", "$0.",
        "0" * 2 + "1.00",
    )
    for value in bad:
        assert _expect_value_error(value), repr(value)
''',
}]

_H20_MUTATIONS = [
    {"description": "skip non-str and empty input guard entirely",
     "edits": [{"path": "bankpkg/money.py",
                "find": "if not isinstance(text, str) or not text:",
                "replace": "if False:"}]},
    {"description": "raise TypeError instead of ValueError for empty or non-str",
     "edits": [{"path": "bankpkg/money.py",
                "find": 'raise ValueError("text must be a non-empty str")',
                "replace": 'raise TypeError("text must be a non-empty str")'}]},
    {"description": "raise TypeError instead of ValueError for bad grammar",
     "edits": [{"path": "bankpkg/money.py",
                "find": 'raise ValueError("text must be a valid dollar amount")',
                "replace": 'raise TypeError("text must be a valid dollar amount")'}]},
    {"description": "require a leading dollar sign in every amount",
     "edits": [{"path": "bankpkg/money.py",
                "find": r'_PATTERN = re.compile(r"\$?(0|[1-9][0-9]*)(?:\.([0-9]{2}))?")',
                "replace": r'_PATTERN = re.compile(r"\$(0|[1-9][0-9]*)(?:\.([0-9]{2}))?")'}]},
    {"description": "allow multiple leading dollar signs",
     "edits": [{"path": "bankpkg/money.py",
                "find": r'_PATTERN = re.compile(r"\$?(0|[1-9][0-9]*)(?:\.([0-9]{2}))?")',
                "replace": r'_PATTERN = re.compile(r"\$*(0|[1-9][0-9]*)(?:\.([0-9]{2}))?")'}]},
    {"description": "allow leading zeros in the integer part",
     "edits": [{"path": "bankpkg/money.py",
                "find": r'(0|[1-9][0-9]*)',
                "replace": r'[0-9]+'}]},
    {"description": "allow explicit plus or minus signs",
     "edits": [{"path": "bankpkg/money.py",
                "find": r'_PATTERN = re.compile(r"\$?(0|[1-9][0-9]*)(?:\.([0-9]{2}))?")',
                "replace": r'_PATTERN = re.compile(r"[+-]?\$?(0|[1-9][0-9]*)(?:\.([0-9]{2}))?")'}]},
    {"description": "allow a single fractional digit",
     "edits": [{"path": "bankpkg/money.py",
                "find": r'(?:\.([0-9]{2}))?',
                "replace": r'(?:\.([0-9]{1,2}))?'}]},
    {"description": "allow three fractional digits",
     "edits": [{"path": "bankpkg/money.py",
                "find": r'(?:\.([0-9]{2}))?',
                "replace": r'(?:\.([0-9]{2,3}))?'}]},
    {"description": "subtract cents instead of adding them",
     "edits": [{"path": "bankpkg/money.py",
                "find": "return dollars * 100 + cents",
                "replace": "return dollars * 100 - cents"}]},
    {"description": "default missing fractional cents to one cent",
     "edits": [{"path": "bankpkg/money.py",
                "find": 'cents = int(match.group(2) or "0")',
                "replace": 'cents = int(match.group(2) or "1")'}]},
    {"description": "return a float instead of an int",
     "edits": [{"path": "bankpkg/money.py",
                "find": "return dollars * 100 + cents",
                "replace": "return float(dollars * 100 + cents)"}]},
    {"description": "strip surrounding whitespace before matching",
     "edits": [{"path": "bankpkg/money.py",
                "find": "match = _PATTERN.fullmatch(text)",
                "replace": "match = _PATTERN.fullmatch(text.strip())"}]},
    {"description": "remove commas before matching",
     "edits": [{"path": "bankpkg/money.py",
                "find": '    if not isinstance(text, str) or not text:\n        raise ValueError("text must be a non-empty str")',
                "replace": '    if isinstance(text, str):\n        text = text.replace(",", "")\n    if not isinstance(text, str) or not text:\n        raise ValueError("text must be a non-empty str")'}]},
    {"description": "allow Unicode decimal digits via regex digit class",
     "edits": [{"path": "bankpkg/money.py",
                "find": r'_PATTERN = re.compile(r"\$?(0|[1-9][0-9]*)(?:\.([0-9]{2}))?")',
                "replace": r'_PATTERN = re.compile(r"\$?(\d+)(?:\.(\d{2}))?")'}]},
    {"description": "match a valid prefix instead of the whole string",
     "edits": [{"path": "bankpkg/money.py",
                "find": "match = _PATTERN.fullmatch(text)",
                "replace": "match = _PATTERN.match(text)"}]},
    {"description": "reject the valid amount zero",
     "edits": [{"path": "bankpkg/money.py",
                "find": r'(0|[1-9][0-9]*)',
                "replace": r'([1-9][0-9]*)'}]},
    {"description": "require an explicit two-digit fractional part",
     "edits": [{"path": "bankpkg/money.py",
                "find": r'(?:\.([0-9]{2}))?',
                "replace": r'(?:\.([0-9]{2}))'}]},
    {"description": "multiply dollars by ten instead of one hundred",
     "edits": [{"path": "bankpkg/money.py",
                "find": "return dollars * 100 + cents",
                "replace": "return dollars * 10 + cents"}]},
    {"description": "swap the dollars and cents regex capture groups",
     "edits": [{"path": "bankpkg/money.py",
                "find": '    dollars = int(match.group(1))\n    cents = int(match.group(2) or "0")',
                "replace": '    dollars = int(match.group(2) or "0")\n    cents = int(match.group(1))'}]},
    {"description": "extract cents from the dollars regex group",
     "edits": [{"path": "bankpkg/money.py",
                "find": '    cents = int(match.group(2) or "0")',
                "replace": '    cents = int(match.group(1))'}]},
    {"description": "return a bool instead of int cents",
     "edits": [{"path": "bankpkg/money.py",
                "find": "return dollars * 100 + cents",
                "replace": "return bool(dollars * 100 + cents)"}]},
    {"description": "return a string instead of int cents",
     "edits": [{"path": "bankpkg/money.py",
                "find": "return dollars * 100 + cents",
                "replace": "return str(dollars * 100 + cents)"}]},
    {"description": "allow a trailing newline in the amount pattern",
     "edits": [{"path": "bankpkg/money.py",
                "find": r'_PATTERN = re.compile(r"\$?(0|[1-9][0-9]*)(?:\.([0-9]{2}))?")',
                "replace": r'_PATTERN = re.compile(r"\$?(0|[1-9][0-9]*)(?:\.([0-9]{2}))?\n?")'}]},
    {"description": "accept a fullwidth dollar sign instead of ASCII only",
     "edits": [{"path": "bankpkg/money.py",
                "find": r'_PATTERN = re.compile(r"\$?(0|[1-9][0-9]*)(?:\.([0-9]{2}))?")',
                "replace": r'_PATTERN = re.compile(r"[$＄]?(0|[1-9][0-9]*)(?:\.([0-9]{2}))?")'}]},
    {"description": "reject the valid amount $0 specifically",
     "edits": [{"path": "bankpkg/money.py",
                "find": "    match = _PATTERN.fullmatch(text)",
                "replace": '    if text == "$0":\n        raise ValueError("text must be a valid dollar amount")\n    match = _PATTERN.fullmatch(text)'}]},
    {"description": "crash instead of defaulting missing fractional cents to zero",
     "edits": [{"path": "bankpkg/money.py",
                "find": '    cents = int(match.group(2) or "0")',
                "replace": "    cents = int(match.group(2))"}]},
    {"description": "accept an extra positional argument in parse_cents",
     "edits": [{"path": "bankpkg/money.py",
                "find": "def parse_cents(text):",
                "replace": "def parse_cents(text, extra=None):"}]},
    {"description": "reject str-subclass text values",
     "edits": [{"path": "bankpkg/money.py",
                "find": "if not isinstance(text, str) or not text:",
                "replace": "if type(text) is not str or not text:"}]},
    {"description": "skip the match-None error guard",
     "edits": [{"path": "bankpkg/money.py",
                "find": '    if match is None:\n        raise ValueError("text must be a valid dollar amount")',
                "replace": '    if False:\n        raise ValueError("text must be a valid dollar amount")'}]},
    {"description": "return zero instead of raising for invalid grammar",
     "edits": [{"path": "bankpkg/money.py",
                "find": '    if match is None:\n        raise ValueError("text must be a valid dollar amount")',
                "replace": "    if match is None:\n        return 0"}]},
    {"description": "always add one extra cent to the result",
     "edits": [{"path": "bankpkg/money.py",
                "find": "return dollars * 100 + cents",
                "replace": "return dollars * 100 + cents + 1"}]},
]

_H20_CASE = {
    "id": "H20_parse_cents",
    "title": "Strict dollar amount parsing into integer cents",
    "expected_autonomous_status": "satisfied",
    "package": "bankpkg",
    "rel": "bankpkg/money.py",
    "target": "bankpkg.money:parse_cents",
    "required_files": ["bankpkg/money.py"],
    "spec": [
        "Create bankpkg/money.py exposing function parse_cents(text), which accepts exactly one argument and raises TypeError for missing or extra arguments.",
        "text must be a non-empty str (including str subclasses), optionally starting with at most one single ASCII '$' dollar sign (U+0024; repeated '$$' and fullwidth or other dollar-like symbols are rejected); otherwise raise ValueError.",
        "After the optional ASCII '$', the integer part is either the single digit 0 or a nonzero ASCII digit followed by zero or more ASCII digits (no leading zeros and no commas or signs; fullwidth or non-ASCII digits are rejected), and an optional fractional part is '.' followed by exactly two ASCII digits.",
        "No other characters, whitespace (including spaces, tabs, newlines, and carriage returns), or trailing content is allowed; anything not matching this grammar raises ValueError.",
        "Return an exact int (not bool) number of cents equal to dollars * 100 + cents (with 00 cents when the fractional part is absent); all outputs are exact ints (not bool), and 0, $0, 0.00, and $0.00 are valid and return 0 while 0.01 returns 1.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h20_money.py",
                       "code": _H20_VISIBLE}],
    "gold_files": {"bankpkg/__init__.py": "",
                   "bankpkg/money.py": _H20_SRC},
    "gold_contract": _H20_CONTRACT,
    "reference_invariants": [{
        "id": "H20-I1", "statement": _H20_INVARIANT,
        "target": "bankpkg.money:parse_cents",
        "contract_refs": ["parse_cents"],
        "covers": ["parse_cents", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": _H20_GOLD_TESTS,
    "gold_mutations": _H20_MUTATIONS,
    "clauses": _clauses(
        ("validation", [["text"], ["non-empty", "empty"],
                        ["str", "string"], ["valueerror"]]),
        ("optional_dollar", [["$", "dollar"],
                             ["optional", "optionally", "may start",
                              "may optionally"]]),
        ("integer_grammar",
         [["integer part", "whole dollars", "dollars"],
          ["single digit 0", "the single digit 0", "0", "zero"],
          ["nonzero", "non-zero", "[1-9]", "leading zero",
           "leading zeros"]]),
        ("fractional_grammar",
         [["fraction", "fractional", "decimal"],
          ["exactly two", "two ascii digits", "two digits", "2 digits"],
          ["optional", "optional fractional", "optional '.'",
           "when present", "absent"]]),
        ("forbidden_chars",
         [["comma", "commas"],
          ["sign", "signs", "-", "+"],
          ["whitespace", "spaces"],
          ["non-ascii", "non-ascii digits", "ascii digits"],
          ["other characters", "trailing"]]),
        ("return_cents",
         [["cents"], ["int", "integer"],
          ["dollars * 100", "dollars*100", "multiply by 100", "* 100",
           "times 100"],
          ["0", "zero"]]),
        ("boundary", [["0.00", "$0", "zero"],
                      ["0.01", "one cent", "smallest", "exactly two",
                       "two ascii digits", "two digits", "fractional part",
                       "dollars * 100"]]),
    ),
    "obligation_domains": {
        "validation": "invalid_input",
        "optional_dollar": "transformation",
        "integer_grammar": "transformation",
        "fractional_grammar": "transformation",
        "forbidden_chars": "invalid_input",
        "return_cents": "return_contract",
        "boundary": "boundary_condition",
    },
    "obligation_facts": {
        "validation": [
            {"op": "export_present", "module": "bankpkg.money",
             "symbol": "parse_cents"},
            {"op": "raises_includes", "module": "bankpkg.money",
             "symbol": "parse_cents", "exception": "ValueError"},
            {"op": "signature_matches", "module": "bankpkg.money",
             "symbol": "parse_cents", "signature": "parse_cents(text)"},
        ],
    },
}

CASES = [_H17_CASE, _H18_CASE, _H19_CASE, _H20_CASE]

PARAPHRASES = {
    "H17_shopping_cart": [
        (
            "A newly constructed ShoppingCart begins empty, so items() is [] "
            "and total_cents() gives 0; every sku argument is checked to be a "
            "non-empty str, each quantity is checked as an int that is not a "
            "bool and at least 1, and each unit_cents is checked as an int that "
            "is not a bool and >= 0, with bad arguments causing ValueError "
            "while leaving the existing cart contents unchanged. Calling add "
            "stores or merges a line: if that sku already exists with an equal "
            "stored unit_cents the quantities combine, whereas a stored price "
            "that differs is rejected with ValueError; both add and remove "
            "return None. remove(sku, quantity=1) takes 1 as the default "
            "quantity, subtracts it, deletes the entry once the quantity hits "
            "zero, and raises ValueError when the sku is not present or the "
            "requested quantity is greater than what is stored. The items() "
            "method hands back a fresh snapshot list of (sku, quantity, "
            "unit_cents) tuples in ascending sku order so changing the list "
            "cannot alter the cart, and total_cents() reports the integer sum "
            "of quantity * unit_cents, or 0 for an empty cart."
        ),
        (
            "Every method of ShoppingCart validates arguments: sku is a "
            "non-empty str, quantity an int (not bool) >= 1, and unit_cents an "
            "int (not bool) >= 0, raising ValueError for invalid input while "
            "the cart stays unchanged; add stores or merges into an existing "
            "sku with the same stored unit_cents and rejects a different "
            "unit_cents with ValueError; remove defaults quantity=1, subtracts "
            "quantity, deletes a line reaching zero, and rejects an unknown sku "
            "or over-removal; add and remove both return None; items() gives a "
            "fresh list snapshot of (sku, quantity, unit_cents) tuples ordered "
            "by sku ascending without aliasing, and total_cents() gives 0 for "
            "an empty cart otherwise the integer sum of quantity * unit_cents."
        ),
        (
            "shoppkg.cart defines ShoppingCart whose sku must be a non-empty "
            "str, quantity an int (not bool) at least 1, and unit_cents an int "
            "(not bool) at least 0; failed or invalid calls raise ValueError "
            "and never change cart state; add merges quantity into an existing "
            "sku when its stored unit_cents equals the argument and raises "
            "ValueError for a mismatched price, while remove(sku, quantity=1) "
            "defaults to 1, subtracts, deletes the line at zero, and raises "
            "ValueError for an unknown sku or quantity exceeding stored "
            "quantity; add and remove return None; items() returns a fresh "
            "sorted list of tuples by sku ascending, total_cents() returns the "
            "integer sum of quantity * unit_cents or 0 for an empty cart."
        ),
    ],
    "H18_sched_time_slots": [
        (
            "For parse_hhmm(text), only a string of exactly five characters in "
            "HH:MM form is valid: it must contain two ASCII hour digits in the "
            "range 00..23, a colon, and two ASCII minute digits in 00..59; "
            "every other input triggers ValueError, and an accepted string "
            "yields an int equal to hour * 60 + minute (the minutes elapsed "
            "since midnight). "
            "format_hhmm(minutes) takes an integer that is not a bool in "
            "0..1439 (otherwise ValueError is raised) and produces the "
            "canonical zero-padded two-digit HH:MM text, so applying "
            "parse_hhmm to that output recovers minutes as a round-trip. "
            "Finally, overlap_minutes(start_a, end_a, start_b, end_b) parses "
            "all four HH:MM arguments, raising ValueError whenever a timestamp "
            "is malformed or either slot does not have start strictly before "
            "end; it returns the integer max(0, min(end_a, end_b) - "
            "max(start_a, start_b)), which equals zero for disjoint or touching "
            "slots and is symmetric when the two slot pairs are swapped."
        ),
        (
            "parse_hhmm parses a str of exactly five characters matching HH:MM "
            "in 24-hour form with ASCII digits, accepting hour 00-23 and minute "
            "00-59 and raising ValueError otherwise, and returns the int total "
            "minutes since midnight (hour * 60 + minute); format_hhmm turns an "
            "int (not bool) in 0..1439 into the zero padded canonical two-digit "
            "HH:MM representation and raises ValueError for invalid inputs so "
            "parse_hhmm(format_hhmm(m)) round-trips; overlap_minutes parses all "
            "four HH:MM strings, demands each slot start earlier than its end "
            "(start < end) or raises ValueError, and computes the int overlap "
            "as max(0, min(end_a, end_b) - max(start_a, start_b)), yielding 0 "
            "when the slots touch or are disjoint and remaining symmetric when "
            "the slots are swapped."
        ),
        (
            "parse_hhmm(text) rejects non-str input and nonconforming text "
            "with ValueError, requiring a string of exactly five characters in "
            "HH:MM form with two ASCII digits for hour 00-23 and two ASCII "
            "digits for minute 00-59, and returns int minutes since midnight "
            "computed as hour*60+minute; format_hhmm(minutes) accepts only int "
            "(not bool) 0..1439 else ValueError and outputs canonical "
            "zero-padded two-digit HH:MM so the inverse "
            "parse_hhmm(format_hhmm(m)) equals m; overlap_minutes(start_a, "
            "end_a, start_b, end_b) validates four HH:MM strings and each start "
            "< end, raising ValueError on invalid input, and returns the int "
            "max(0, min(end_a, end_b) - max(start_a, start_b)), symmetric "
            "between slots and zero for touching or disjoint slots."
        ),
    ],
    "H19_topological_order": [
        (
            "graphpkg.dag.topological_order(nodes, edges) validates that nodes "
            "is a list or tuple holding unique, non-empty str identifiers, and "
            "that edges is a list or tuple of distinct two-element list/tuple "
            "(before, after) pairs referencing only known nodes and never a "
            "node to itself; any violation, including unknown endpoints, "
            "duplicate edges, self-edges, or a cycle, raises ValueError. The "
            "inputs are not mutated, and a new list is returned that contains "
            "every node with each edge's before placed earlier than its after. "
            "Whenever several nodes have indegree zero, the tie is broken by "
            "picking the lexicographically smallest ready node at each step. An "
            "empty nodes sequence produces [], while isolated nodes are "
            "included in lexicographic order."
        ),
        (
            "topological_order validates nodes (a list or tuple of unique "
            "non-empty strings) and edges (a list or tuple of distinct "
            "two-element tuple or list pairs of known node strings, no "
            "self-edges), raising ValueError for duplicates, unknown endpoints, "
            "or cycles; it never mutates inputs, returns a new list in a valid "
            "topological order with every before node earlier than its after "
            "node, repeatedly picking the lexicographically smallest ready node "
            "whose indegree is zero; empty nodes yield [] and disconnected "
            "isolated nodes are included."
        ),
        (
            "topological_order(nodes, edges) requires nodes to be a list or "
            "tuple of unique non-empty str identifiers and edges to be a list "
            "or tuple of distinct 2-element pairs before -> after among known "
            "nodes without self-edges, otherwise ValueError; duplicate edges, "
            "unknown endpoints, and cycles raise ValueError; the function does "
            "not mutate the input containers and returns a new list where each "
            "before precedes its after, uses lexicographic tie-breaking by "
            "selecting the smallest available zero indegree node, includes "
            "isolated nodes, and returns [] when nodes is empty."
        ),
    ],
    "H20_parse_cents": [
        (
            "A call to parse_cents(text) raises ValueError unless text is a "
            "non-empty string that has an optional single leading '$' sign and "
            "then follows a strict grammar: the dollars portion is either a "
            "lone 0 or a nonzero ASCII digit followed by any number of ASCII "
            "digits, so leading zeros are illegal, and an optional decimal "
            "fraction may follow, consisting of a period and exactly two ASCII "
            "digits. Any comma, plus or minus sign, whitespace, non-ASCII "
            "digit, trailing character, or other unexpected symbol is rejected "
            "with ValueError. On success the return value is an integer number "
            "of cents equal to dollars * 100 + cents, treating an absent "
            "fraction as 00 cents, so '0', '$0', '0.00', and '$0.00' each give "
            "0 while '0.01' gives 1."
        ),
        (
            "parse_cents(text) accepts only a non-empty string optionally "
            "beginning with a single '$' and raises ValueError otherwise; its "
            "integer part must be 0 alone or start with a nonzero digit "
            "followed by ASCII digits without leading zeros, and may have an "
            "optional decimal fraction consisting of exactly two ASCII digits; "
            "commas, plus or minus signs, spaces, non-ASCII digits, and "
            "trailing characters are all ValueError cases, and the result is "
            "an integer number of cents computed as dollars * 100 + cents; $0 "
            "and 0.00 are zero while 0.01 is one cent."
        ),
        (
            "parse_cents(text) rejects anything but a non-empty str with "
            "optional leading '$' by raising ValueError; the integer part is "
            "the single digit 0 or a nonzero digit plus further ASCII digits, "
            "never leading zeros, and the optional fractional part is a decimal "
            "point followed by exactly two ASCII digits; commas, signs, "
            "whitespace, non-ASCII digits, or other characters make the input "
            "invalid with ValueError; it returns an int number of cents equal "
            "to dollars * 100 + cents, with 0.00 and $0 giving 0 and 0.01 "
            "giving 1."
        ),
    ],
}

INVALID_STATEMENTS = {
    "H17_shopping_cart": (
        "ShoppingCart in shoppkg.cart validates sku, quantity, unit_cents, "
        "bool, int, ValueError; add merges quantity, remove subtracts and "
        "deletes, items returns fresh sorted tuples, total_cents returns sum, "
        "default quantity is 1, and both return None."
    ),
    "H18_sched_time_slots": (
        "parse_hhmm, format_hhmm, and overlap_minutes validate str, int, bool "
        "and raise ValueError with HH:MM ASCII digits in range 00..23 and "
        "00..59, return total minutes since midnight as hour * 60 + minute, "
        "format canonical zero-padded two-digit output with round-trip, and "
        "compute max and min overlap with 0 for disjoint or touching slots, "
        "accepting start and end times."
    ),
    "H19_topological_order": (
        "topological_order(nodes, edges) takes a list or tuple of unique "
        "non-empty str nodes and a list or tuple of distinct 2-element pairs "
        "of before and after nodes, raises ValueError on duplicate edges or a "
        "cycle, returns a new list without mutating input, selects the "
        "lexicographically smallest available indegree zero node, includes "
        "isolated nodes and returns [] for empty nodes."
    ),
    "H20_parse_cents": (
        "parse_cents(text) takes a non-empty str with optional leading '$' and "
        "raises ValueError otherwise; it checks the integer part as 0 or "
        "nonzero ASCII digits, an optional fractional part with ASCII digits, "
        "rejects commas, signs, whitespace, non-ASCII digits, and other "
        "characters with ValueError, and returns int cents."
    ),
}
