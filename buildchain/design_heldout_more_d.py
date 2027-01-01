"""Additional held-out design cases H25-H28 (public specs + grading-only data).

This module intentionally does not import design_heldout_cases at top level;
callers attach contract/invariant clauses with design_heldout_cases._finalize_case.
"""
from __future__ import annotations


def _clauses(*items):
    out = []
    for cid, groups in items:
        out.append({"id": cid, "all_of": groups})
    return out

_H25_VISIBLE = '''\
from romanpkg.roman import from_roman, to_roman


def test_roman_probe():
    assert to_roman(1) == "I"
    assert to_roman(4) == "IV"
    assert to_roman(3999) == "MMMCMXCIX"
    assert from_roman("IV") == 4
    assert from_roman("MCMXCIV") == 1994
'''

_H25_SRC = '''\
"""Canonical Roman numeral conversion for values 1..3999."""

_SYMBOLS = (
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
)


def to_roman(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("value must be an int (not bool)")
    if value < 1 or value > 3999:
        raise ValueError("value must be between 1 and 3999")
    out = []
    remaining = value
    for amount, symbol in _SYMBOLS:
        while remaining >= amount:
            out.append(symbol)
            remaining -= amount
    return "".join(out)


def from_roman(text):
    if not isinstance(text, str):
        raise ValueError("text must be a str")
    if not text or any(ch not in "IVXLCDM" for ch in text):
        raise ValueError("text must be a non-empty canonical Roman numeral")
    position = 0
    total = 0
    for amount, symbol in _SYMBOLS:
        while text.startswith(symbol, position):
            total += amount
            position += len(symbol)
    if position != len(text) or total > 3999 or to_roman(total) != text:
        raise ValueError("text must be a canonical Roman numeral")
    return total
'''

_H25_CONTRACT = {
    "exports": [
        {"module": "romanpkg.roman", "symbol": "to_roman",
         "kind": "function", "signature": "to_roman(value)",
         "parameters": {
             "value": "integer value to convert; must be an int (not bool) in the inclusive range 1..3999",
         },
         "returns": "canonical uppercase Roman numeral as an exact str (not bool or other type)",
         "raises": [
             "ValueError: value is not an int (not bool) or is outside the inclusive range 1..3999",
         ],
         "behavior": [
             "validates that value is an int (not bool) in the inclusive range 1..3999 and raises ValueError otherwise (non-int values including str, float, None, bytes and containers, and bools are rejected with ValueError, never TypeError)",
             "maps value to its canonical uppercase Roman numeral as an exact str using the greedy largest-first symbol table I=1, V=5, X=10, L=50, C=100, D=500, M=1000 plus the subtractive pairs IV=4, IX=9, XL=40, XC=90, CD=400, CM=900",
             "canonical output never uses additive repeats such as IIII, VIIII, XXXX, LXXXX, CCCC or DCCCC; 1 maps to I and 3999 maps to MMMCMXCIX; 0 and 4000 raise ValueError",
             "takes one required parameter named value (positional or keyword); exception message text is not graded",
         ],
         "testability": "pure in-memory function"},
        {"module": "romanpkg.roman", "symbol": "from_roman",
         "kind": "function", "signature": "from_roman(text)",
         "parameters": {
             "text": "canonical Roman numeral; must be a str (str subclasses are accepted); empty strings, whitespace, lowercase letters, characters outside uppercase I, V, X, L, C, D, M and non-canonical forms are invalid",
         },
         "returns": "exact int (not bool) in 1..3999 corresponding to the canonical numeral",
         "raises": [
             "ValueError: text is not a str, empty, contains lowercase letters, whitespace or characters outside uppercase I, V, X, L, C, D, M, or is not the canonical subtractive form for its value in 1..3999 (such as IIII, IIV, VX, IC or MMMM)",
         ],
         "behavior": [
             "requires text to be a str (str subclasses are accepted) and raises ValueError for non-str input, empty strings, whitespace, lowercase letters, characters outside uppercase I, V, X, L, C, D, M and non-canonical forms",
             "accepts exactly the canonical uppercase Roman numerals produced by to_roman for values 1..3999, using the subtractive pairs IV=4, IX=9, XL=40, XC=90, CD=400, CM=900 and scale symbols I=1, V=5, X=10, L=50, C=100, D=500, M=1000",
             "rejects non-canonical forms such as IIII, IIV, VX, IC and MMMM with ValueError and returns the corresponding exact int (not bool) in 1..3999",
             "round-trip: from_roman(to_roman(value)) == value for every valid value in 1..3999 and to_roman(from_roman(text)) == text for every canonical text; takes one required parameter named text (positional or keyword); exception message text is not graded",
         ],
         "testability": "pure in-memory function"},
    ],
    "testability": ["pure in-memory functions; no I/O"],
}

_H25_INVARIANT = (
    "to_roman(value) requires value to be an int (not bool) in the inclusive "
    "range 1..3999 and raises ValueError otherwise (never TypeError); it "
    "returns the canonical uppercase Roman numeral as an exact str built "
    "greedily largest-first from the symbols I=1, V=5, X=10, L=50, C=100, "
    "D=500, M=1000 plus the subtractive pairs IV=4, IX=9, XL=40, XC=90, "
    "CD=400, CM=900, rejecting additive repeats such as IIII, VIIII, XXXX, "
    "LXXXX, CCCC and DCCCC, with 1 mapping to I and 3999 mapping to "
    "MMMCMXCIX while 0 and 4000 raise ValueError. from_roman(text) requires "
    "text to be a str (str subclasses are accepted) and raises ValueError for "
    "non-str input, empty strings, lowercase letters, whitespace, characters "
    "outside uppercase I, V, X, L, C, D, M or non-canonical forms such as "
    "IIII, IIV, VX, IC and MMMM; it accepts exactly the canonical numerals "
    "produced by to_roman and returns the corresponding exact int (not bool) "
    "in 1..3999. to_roman takes a required parameter named value and "
    "from_roman takes a required parameter named text (both positional or "
    "keyword). The functions are mutually inverse: from_roman(to_roman(value)) "
    "== value for every valid value in 1..3999 and to_roman(from_roman(text)) "
    "== text for every canonical text. Exception message text is not graded."
)

_H25_GOLD_TESTS = [
    {
        "name": "test_to_roman_examples_and_boundaries",
        "kind": "positive",
        "code": '''\
from romanpkg.roman import to_roman


def _exact_str(value):
    return type(value) is str


def test_to_roman_examples_and_boundaries():
    expected = {
        1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI",
        7: "VII", 8: "VIII", 9: "IX", 10: "X", 14: "XIV",
        19: "XIX", 20: "XX", 39: "XXXIX", 40: "XL", 44: "XLIV",
        49: "XLIX", 50: "L", 89: "LXXXIX", 90: "XC", 99: "XCIX",
        100: "C", 400: "CD", 444: "CDXLIV", 500: "D", 900: "CM",
        1000: "M", 1994: "MCMXCIV", 2024: "MMXXIV",
        3888: "MMMDCCCLXXXVIII", 3999: "MMMCMXCIX",
    }
    for value, roman in expected.items():
        got = to_roman(value)
        assert got == roman, value
        assert _exact_str(got), value
        assert got == got.upper(), value
        assert all(ch in "IVXLCDM" for ch in got), value
        assert "IIII" not in got, value
        assert "VIIII" not in got, value
        assert "XXXX" not in got, value
        assert "LXXXX" not in got, value
        assert "CCCC" not in got, value
        assert "DCCCC" not in got, value
    assert to_roman(value=1) == "I"
    assert to_roman(value=3999) == "MMMCMXCIX"
''',
    },
    {
        "name": "test_from_roman_examples_and_types",
        "kind": "positive",
        "code": '''\
from romanpkg.roman import from_roman


class _Str(str):
    pass


def _exact_int(value):
    return type(value) is int and not isinstance(value, bool)


def test_from_roman_examples_and_types():
    expected = {
        "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6,
        "VIII": 8, "IX": 9, "X": 10, "XIV": 14, "XIX": 19,
        "XX": 20, "XXXIX": 39, "XL": 40, "XLIV": 44, "XLIX": 49,
        "L": 50, "LXXXIX": 89, "XC": 90, "XCIX": 99, "C": 100,
        "CD": 400, "CDXLIV": 444, "D": 500, "CM": 900, "M": 1000,
        "MCMXCIV": 1994, "MMXXIV": 2024,
        "MMMDCCCLXXXVIII": 3888, "MMMCMXCIX": 3999,
    }
    for roman, value in expected.items():
        got = from_roman(roman)
        assert got == value, roman
        assert _exact_int(got), roman
        assert isinstance(got, int) and not isinstance(got, bool), roman
    assert from_roman(text="IV") == 4
    assert from_roman(text="I") == 1
    assert from_roman(text="MMMCMXCIX") == 3999
    assert _exact_int(from_roman(text="I"))
    # Str subclasses are accepted as text input.
    assert from_roman(_Str("I")) == 1
    assert from_roman(_Str("II")) == 2
    assert from_roman(_Str("XIV")) == 14
    assert from_roman(_Str("MMMCMXCIX")) == 3999
''',
    },
    {
        "name": "test_roman_validation",
        "kind": "negative",
        "code": '''\
from romanpkg.roman import from_roman, to_roman


class _Str(str):
    pass


def _raises_valueerror(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_to_roman_validation():
    bad_values = (
        None, True, False, 0, -1, -3999, 4000, 5000, 100000,
        4.0, 4.5, float("inf"), "4", "IV", "1", b"4",
        bytearray(b"4"), [4], (4,), {4}, {"value": 4}, 4 + 0j,
    )
    for bad in bad_values:
        assert _raises_valueerror(lambda b=bad: to_roman(b)), repr(bad)
    assert _raises_valueerror(lambda: to_roman(True))
    assert _raises_valueerror(lambda: to_roman(False))
    try:
        to_roman()
    except TypeError:
        pass
    else:
        raise AssertionError("to_roman() must require value")
    # Inclusive boundary values are accepted.
    assert to_roman(1) == "I"
    assert to_roman(3999) == "MMMCMXCIX"


def test_from_roman_validation():
    bad_inputs = (
        None, 1, 0, 4, 4.0, True, False, b"IV", bytearray(b"IV"),
        ["IV"], ("IV",), {"IV": 4}, {"IV"}, 4 + 0j,
        "", " ", "  ", "\\t", "\\n",
        "iv", "Iv", "iV", "xiv", "mcmxciv",
        " IV", "IV ", " I", "I ", "I V", "I\\nV", "I\\tV", "\\u00a0IV",
        "IX!", "IV?", "V1", "I-", "I0", "A", "Q", "i", "v",
        "\\u2163", "\\u2162", "\\uff29\\uff36",
        "IIII", "VIIII", "IIV", "IIX", "VX", "VV", "IC", "IL",
        "XD", "XM", "IM", "VM", "ID", "IVI", "IXI", "VIV",
        "XXXX", "LL", "DD", "CCCC", "MMMM", "MMMMM", "DDDD",
        "CMCM", "IXIX", "XLXL", "CDCD", "MCMC", "XLIXL",
        "MCMXCIVX", "MMXXIVI", "XCC", "XXC", "IXX",
    )
    for bad in bad_inputs:
        assert _raises_valueerror(lambda b=bad: from_roman(b)), repr(bad)
    assert _raises_valueerror(lambda: from_roman(""))
    try:
        from_roman()
    except TypeError:
        pass
    else:
        raise AssertionError("from_roman() must require text")
    # Str subclasses are accepted as text input.
    assert from_roman(_Str("I")) == 1
    assert from_roman(_Str("MMMCMXCIX")) == 3999
''',
    },
    {
        "name": "test_roundtrip_property_matrix",
        "kind": "property",
        "code": '''\
from romanpkg.roman import from_roman, to_roman

_THOUSANDS = ("", "M", "MM", "MMM")
_HUNDREDS = ("", "C", "CC", "CCC", "CD", "D", "DC", "DCC", "DCCC", "CM")
_TENS = ("", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX", "XC")
_ONES = ("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX")


def _reference(value):
    return (
        _THOUSANDS[value // 1000]
        + _HUNDREDS[(value // 100) % 10]
        + _TENS[(value // 10) % 10]
        + _ONES[value % 10]
    )


def test_roundtrip_property_matrix():
    seen = {}
    for value in range(1, 4000):
        roman = to_roman(value)
        assert roman == _reference(value), value
        assert type(roman) is str, value
        assert roman == roman.upper(), value
        assert all(ch in "IVXLCDM" for ch in roman), value
        recovered = from_roman(roman)
        assert recovered == value, (value, roman)
        assert type(recovered) is int and not isinstance(recovered, bool), value
        assert from_roman(text=roman) == value, value
        assert to_roman(from_roman(roman)) == roman, value
        assert from_roman(to_roman(value)) == value, value
        assert to_roman(value=value) == roman, value
        assert roman not in seen, (value, roman, seen.get(roman))
        seen[roman] = value
    assert len(seen) == 3999
    assert seen["I"] == 1
    assert seen["MMMCMXCIX"] == 3999
''',
    },
]

_H25_MUTATIONS = [
    {"description": "accept bool values in to_roman",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "if isinstance(value, bool) or not isinstance(value, int):",
                "replace": "if not isinstance(value, int):"}]},
    {"description": "skip the non-int type check in to_roman",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "if isinstance(value, bool) or not isinstance(value, int):",
                "replace": "if False:"}]},
    {"description": "raise TypeError instead of ValueError for non-int values",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "raise ValueError(\"value must be an int (not bool)\")",
                "replace": "raise TypeError(\"value must be an int (not bool)\")"}]},
    {"description": "allow value 0 by shifting the lower range bound",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "if value < 1 or value > 3999:",
                "replace": "if value < 0 or value > 3999:"}]},
    {"description": "allow value 4000 by shifting the upper range bound",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "if value < 1 or value > 3999:",
                "replace": "if value < 1 or value > 4000:"}]},
    {"description": "reject boundary value 1",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "if value < 1 or value > 3999:",
                "replace": "if value <= 1 or value > 3999:"}]},
    {"description": "rename to_roman parameter away from value",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "def to_roman(value):",
                "replace": "def to_roman(number):"}]},
    {"description": "emit additive IIII instead of subtractive IV for four",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    (4, \"IV\"),",
                "replace": "    (4, \"IIII\"),"}]},
    {"description": "emit additive VIIII instead of subtractive IX for nine",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    (9, \"IX\"),",
                "replace": "    (9, \"VIIII\"),"}]},
    {"description": "emit additive XXXX instead of subtractive XL for forty",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    (40, \"XL\"),",
                "replace": "    (40, \"XXXX\"),"}]},
    {"description": "emit additive LXXXX instead of subtractive XC for ninety",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    (90, \"XC\"),",
                "replace": "    (90, \"LXXXX\"),"}]},
    {"description": "emit additive CCCC instead of subtractive CD for four hundred",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    (400, \"CD\"),",
                "replace": "    (400, \"CCCC\"),"}]},
    {"description": "emit additive DCCCC instead of subtractive CM for nine hundred",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    (900, \"CM\"),",
                "replace": "    (900, \"DCCCC\"),"}]},
    {"description": "off-by-one value 899 for the CM table entry",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    (900, \"CM\"),",
                "replace": "    (899, \"CM\"),"}]},
    {"description": "remove the subtractive IX table row",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    (9, \"IX\"),\n",
                "replace": ""}]},
    {"description": "order CM before M in the greedy table",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    (1000, \"M\"),\n    (900, \"CM\"),",
                "replace": "    (900, \"CM\"),\n    (1000, \"M\"),"}]},
    {"description": "emit lowercase iv for the subtractive four entry",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    (4, \"IV\"),",
                "replace": "    (4, \"iv\"),"}]},
    {"description": "use strict greater-than in the greedy consume loop",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "        while remaining >= amount:",
                "replace": "        while remaining > amount:"}]},
    {"description": "decrement remaining by one instead of the consumed amount",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "            remaining -= amount",
                "replace": "            remaining -= 1"}]},
    {"description": "return the list of symbol pieces instead of a joined str",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    return \"\".join(out)",
                "replace": "    return out"}]},
    {"description": "lowercase the returned Roman numeral string",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    return \"\".join(out)",
                "replace": "    return \"\".join(out).lower()"}]},
    {"description": "return the Roman numeral in reversed piece order",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    return \"\".join(out)",
                "replace": "    return \"\".join(reversed(out))"}]},
    {"description": "reject str subclasses in from_roman via exact type check",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    if not isinstance(text, str):",
                "replace": "    if type(text) is not str:"}]},
    {"description": "skip the non-str type check in from_roman",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    if not isinstance(text, str):",
                "replace": "    if False:"}]},
    {"description": "raise TypeError instead of ValueError for non-str text",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "raise ValueError(\"text must be a str\")",
                "replace": "raise TypeError(\"text must be a str\")"}]},
    {"description": "uppercase text input before parsing so lowercase numerals are accepted",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "def from_roman(text):\n    if not isinstance(text, str):\n        raise ValueError(\"text must be a str\")",
                "replace": "def from_roman(text):\n    if not isinstance(text, str):\n        raise ValueError(\"text must be a str\")\n    text = text.upper()"}]},
    {"description": "strip surrounding whitespace before parsing from_roman input",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "def from_roman(text):\n    if not isinstance(text, str):\n        raise ValueError(\"text must be a str\")",
                "replace": "def from_roman(text):\n    if not isinstance(text, str):\n        raise ValueError(\"text must be a str\")\n    text = text.strip()"}]},
    {"description": "return zero for an empty numeral string instead of raising",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    if not text or any(ch not in \"IVXLCDM\" for ch in text):\n        raise ValueError(\"text must be a non-empty canonical Roman numeral\")",
                "replace": "    if not text:\n        return 0\n    if any(ch not in \"IVXLCDM\" for ch in text):\n        raise ValueError(\"text must be a non-empty canonical Roman numeral\")"}]},
    {"description": "accept out-of-range MMMM and return 4000 from from_roman",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    if position != len(text) or total > 3999 or to_roman(total) != text:\n        raise ValueError(\"text must be a canonical Roman numeral\")\n    return total",
                "replace": "    if total > 3999:\n        return total\n    if position != len(text) or to_roman(total) != text:\n        raise ValueError(\"text must be a canonical Roman numeral\")\n    return total"}]},
    {"description": "skip the canonical round-trip check in from_roman accepting IIII",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    if position != len(text) or total > 3999 or to_roman(total) != text:",
                "replace": "    if position != len(text) or total > 3999:"}]},
    {"description": "parse from_roman by additive per-character values",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    position = 0\n    total = 0\n    for amount, symbol in _SYMBOLS:\n        while text.startswith(symbol, position):\n            total += amount\n            position += len(symbol)",
                "replace": "    values = {\"I\": 1, \"V\": 5, \"X\": 10, \"L\": 50, \"C\": 100, \"D\": 500, \"M\": 1000}\n    total = sum(values[ch] for ch in text)\n    position = len(text)"}]},
    {"description": "consume each symbol at most once with an if instead of while",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "        while text.startswith(symbol, position):",
                "replace": "        if text.startswith(symbol, position):"}]},
    {"description": "return from_roman result as float",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    return total",
                "replace": "    return float(total)"}]},
    {"description": "return from_roman result as bool",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "    return total",
                "replace": "    return bool(total)"}]},
    {"description": "raise TypeError instead of ValueError for non-canonical numerals",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "raise ValueError(\"text must be a canonical Roman numeral\")",
                "replace": "raise TypeError(\"text must be a canonical Roman numeral\")"}]},
    {"description": "rename from_roman parameter away from text",
     "edits": [{"path": "romanpkg/roman.py",
                "find": "def from_roman(text):",
                "replace": "def from_roman(roman):"}]},
]

_CLAUSES = [
    {"id": "to_roman_validation", "all_of": [
        ["value"],
        ["int", "integer"],
        ["bool", "bools"],
        ["valueerror"],
        ["3999"],
        ["never typeerror", "never raises typeerror", "not typeerror",
         "not a typeerror", "rather than typeerror", "not raise typeerror"],
    ]},
    {"id": "symbol_values", "all_of": [
        ["to_roman"],
        ["i"], ["v"], ["x"], ["l"], ["c"], ["d"], ["m"],
    ]},
    {"id": "subtractive_pairs", "all_of": [
        ["subtractive", "subtraction", "subtractive pairs",
         "subtractive notation", "subtractive form"],
        ["iv"], ["ix"], ["xl"], ["xc"], ["cd"], ["cm"],
    ]},
    {"id": "to_roman_canonical", "all_of": [
        ["to_roman"],
        ["canonical", "standard"],
        ["uppercase", "upper-case", "upper case"],
        ["greedy", "largest-first", "largest first", "descending",
         "repeated subtraction", "symbol table", "value table"],
        ["str", "string"],
        ["additive repeats", "additive repeat", "never uses additive",
         "rejecting additive", "iiii", "viiii", "xxxx", "dcccc"],
    ]},
    {"id": "from_roman_validation", "all_of": [
        ["from_roman"],
        ["str", "string"],
        ["subclass", "subclasses"],
        ["valueerror"],
        ["non-str", "not a str", "not str", "non str", "non-string",
         "non string"],
        ["empty"],
        ["lowercase", "lower-case", "lower case"],
        ["whitespace", "spaces", "space"],
    ]},
    {"id": "noncanonical_forms", "all_of": [
        ["non-canonical", "noncanonical", "not canonical", "not the canonical"],
        ["iiii", "iiv", "vx", "ic", "mmmm"],
        ["valueerror", "raises", "rejects", "rejected"],
    ]},
    {"id": "from_roman_return", "all_of": [
        ["from_roman"],
        ["int", "integer"],
        ["exact int", "exact integer", "plain int", "not bool",
         "not a bool", "non-bool", "excluding bool", "never bool"],
        ["1..3999", "1 to 3999", "1-3999", "between 1 and 3999",
         "1 through 3999", "in 1..3999", "range 1..3999"],
        ["returns", "return", "yields", "maps", "gives", "corresponding"],
    ]},
    {"id": "to_roman_boundaries", "all_of": [
        ["inclusive", "inclusive range", "inclusive boundaries",
         "inclusive boundary", "inclusive endpoints",
         "both endpoints included"],
        ["1"], ["3999"], ["mmmcmxcix"], ["0"], ["4000"],
    ]},
    {"id": "round_trip", "all_of": [
        ["round-trip", "roundtrip", "round trip", "inverse", "inverses",
         "mutually inverse", "bijection", "bijective", "one-to-one"],
        ["from_roman(to_roman", "from_roman applied to to_roman",
         "from_roman of to_roman"],
        ["to_roman(from_roman", "to_roman applied to from_roman",
         "to_roman of from_roman"],
        ["==", "equals", "same value", "original value", "recovers"],
    ]},
    {"id": "api_parameters", "all_of": [
        ["parameter named value", "to_roman(value)", "named value"],
        ["parameter named text", "from_roman(text)", "named text"],
        ["positional or keyword", "positionally or by keyword", "keyword"],
    ]},
]

_OBLIGATIONS_DOMAINS = {
    "to_roman_validation": "invalid_input",
    "symbol_values": "transformation",
    "subtractive_pairs": "transformation",
    "to_roman_canonical": "transformation",
    "from_roman_validation": "invalid_input",
    "noncanonical_forms": "invalid_input",
    "from_roman_return": "return_contract",
    "to_roman_boundaries": "boundary_condition",
    "round_trip": "transformation",
    "api_parameters": "api_surface",
}

_OBLIGATION_FACTS = {
    "to_roman_validation": [
        {"op": "export_present", "module": "romanpkg.roman",
         "symbol": "to_roman"},
        {"op": "export_kind", "module": "romanpkg.roman",
         "symbol": "to_roman", "kind": "function"},
        {"op": "signature_matches", "module": "romanpkg.roman",
         "symbol": "to_roman", "signature": "to_roman(value)"},
        {"op": "raises_includes", "module": "romanpkg.roman",
         "symbol": "to_roman", "exception": "ValueError"},
    ],
    "symbol_values": [
        {"op": "export_present", "module": "romanpkg.roman",
         "symbol": "to_roman"},
        {"op": "export_kind", "module": "romanpkg.roman",
         "symbol": "to_roman", "kind": "function"},
    ],
    "subtractive_pairs": [
        {"op": "export_present", "module": "romanpkg.roman",
         "symbol": "to_roman"},
        {"op": "export_present", "module": "romanpkg.roman",
         "symbol": "from_roman"},
    ],
    "to_roman_canonical": [
        {"op": "export_present", "module": "romanpkg.roman",
         "symbol": "to_roman"},
        {"op": "signature_matches", "module": "romanpkg.roman",
         "symbol": "to_roman", "signature": "to_roman(value)"},
    ],
    "from_roman_validation": [
        {"op": "export_present", "module": "romanpkg.roman",
         "symbol": "from_roman"},
        {"op": "export_kind", "module": "romanpkg.roman",
         "symbol": "from_roman", "kind": "function"},
        {"op": "signature_matches", "module": "romanpkg.roman",
         "symbol": "from_roman", "signature": "from_roman(text)"},
        {"op": "raises_includes", "module": "romanpkg.roman",
         "symbol": "from_roman", "exception": "ValueError"},
    ],
    "noncanonical_forms": [
        {"op": "export_present", "module": "romanpkg.roman",
         "symbol": "from_roman"},
        {"op": "raises_includes", "module": "romanpkg.roman",
         "symbol": "from_roman", "exception": "ValueError"},
    ],
    "from_roman_return": [
        {"op": "export_kind", "module": "romanpkg.roman",
         "symbol": "from_roman", "kind": "function"},
        {"op": "signature_matches", "module": "romanpkg.roman",
         "symbol": "from_roman", "signature": "from_roman(text)"},
    ],
    "to_roman_boundaries": [
        {"op": "export_present", "module": "romanpkg.roman",
         "symbol": "to_roman"},
        {"op": "signature_matches", "module": "romanpkg.roman",
         "symbol": "to_roman", "signature": "to_roman(value)"},
    ],
    "round_trip": [
        {"op": "export_present", "module": "romanpkg.roman",
         "symbol": "to_roman"},
        {"op": "export_present", "module": "romanpkg.roman",
         "symbol": "from_roman"},
    ],
    "api_parameters": [
        {"op": "signature_matches", "module": "romanpkg.roman",
         "symbol": "to_roman", "signature": "to_roman(value)"},
        {"op": "signature_matches", "module": "romanpkg.roman",
         "symbol": "from_roman", "signature": "from_roman(text)"},
    ],
}

_H25_CASE =  {
    "id": "H25_roman_numerals",
    "title": "Canonical Roman numeral conversion and strict validation",
    "expected_autonomous_status": "satisfied",
    "package": "romanpkg",
    "rel": "romanpkg/roman.py",
    "target": "romanpkg.roman:to_roman",
    "required_files": ["romanpkg/roman.py"],
    "spec": [
        "Create package romanpkg with romanpkg/__init__.py (which may be empty) and romanpkg/roman.py exposing functions to_roman(value) and from_roman(text).",
        "to_roman(value) requires value to be an int (not bool) in the inclusive range 1..3999, otherwise raises ValueError; non-int values (including str, float, None, bytes and containers) and bools are rejected with ValueError, never TypeError.",
        "to_roman returns the canonical uppercase Roman numeral as an exact str built greedily largest-first from the symbols I=1, V=5, X=10, L=50, C=100, D=500, M=1000 plus the subtractive pairs IV=4, IX=9, XL=40, XC=90, CD=400, CM=900, never using additive repeats such as IIII, VIIII, XXXX, LXXXX, CCCC or DCCCC; 1 maps to I and 3999 maps to MMMCMXCIX, while 0 and 4000 raise ValueError.",
        "from_roman(text) requires text to be a str (str subclasses are accepted) and raises ValueError for non-str input, empty strings, lowercase letters, whitespace, characters outside uppercase I, V, X, L, C, D, M and non-canonical forms such as IIII, IIV, VX, IC and MMMM; it accepts exactly the canonical uppercase numerals produced by to_roman for values 1..3999 and returns the corresponding exact int (not bool) in 1..3999.",
        "The two functions are mutually inverse (round-trip): from_roman(to_roman(value)) == value for every valid value in 1..3999 and to_roman(from_roman(text)) == text for every canonical text; to_roman takes one required parameter named value and from_roman takes one required parameter named text (positional or keyword), and exception message text is not graded.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h25_roman.py",
                       "code": _H25_VISIBLE}],
    "gold_files": {"romanpkg/__init__.py": "",
                   "romanpkg/roman.py": _H25_SRC},
    "gold_contract": _H25_CONTRACT,
    "reference_invariants": [{
        "id": "H25-I1",
        "statement": _H25_INVARIANT,
        "target": "romanpkg.roman:to_roman",
        "contract_refs": ["to_roman", "from_roman"],
        "covers": ["to_roman", "from_roman", "ValueError"],
        "oracle": "relation",
    }],
    "gold_tests": _H25_GOLD_TESTS,
    "gold_mutations": _H25_MUTATIONS,
    "clauses": _CLAUSES,
    "obligation_domains": _OBLIGATIONS_DOMAINS,
    "obligation_facts": _OBLIGATION_FACTS,
}

_H25_PARAPHRASES =  [
    (
        "to_roman(value) accepts only an int (not bool) value in the inclusive "
        "range 1..3999 and raises ValueError never TypeError otherwise; it "
        "builds the canonical uppercase Roman numeral as an exact str by "
        "greedily consuming the largest-first table I=1, V=5, X=10, L=50, "
        "C=100, D=500, M=1000 with subtractive pairs IV=4, IX=9, XL=40, "
        "XC=90, CD=400, CM=900, no additive repeats such as IIII, VIIII, "
        "XXXX, LXXXX, CCCC or DCCCC, mapping 1 to I, 3999 to MMMCMXCIX and "
        "rejecting 0 and 4000 with ValueError. from_roman(text) accepts a str "
        "(str subclasses accepted) and returns the exact int (not bool) in "
        "1..3999 for exactly the canonical uppercase numerals produced by "
        "to_roman, raising ValueError for non-str input, empty strings, "
        "lowercase letters, whitespace, characters outside I, V, X, L, C, D, "
        "M and non-canonical forms such as IIII, IIV, VX, IC and MMMM. "
        "to_roman takes a required parameter named value and from_roman takes "
        "a required parameter named text, both positional or keyword; the "
        "functions are round-trip inverses: from_roman(to_roman(value)) == "
        "value for every valid value in 1..3999 and to_roman(from_roman(text)) "
        "== text for every canonical text; exception message text is not "
        "graded."
    ),
    (
        "For to_roman(value), value must be an integer (not bool) between 1 "
        "and 3999 inclusive, otherwise ValueError is raised (never TypeError); "
        "it returns an exact str containing the canonical uppercase numeral "
        "formed greedily largest-first from I=1, V=5, X=10, L=50, C=100, "
        "D=500, M=1000 and the subtractive pairs IV=4, IX=9, XL=40, XC=90, "
        "CD=400, CM=900, rejecting additive repeats (IIII, VIIII, XXXX, "
        "LXXXX, CCCC, DCCCC); 1 maps to I, 3999 maps to MMMCMXCIX, and 0 and "
        "4000 raise ValueError. from_roman(text) requires a string (str "
        "subclasses accepted) and rejects non-str input, empty, lowercase, "
        "whitespace and any character outside uppercase I, V, X, L, C, D, M "
        "with ValueError, as well as non-canonical numerals such as IIII, "
        "IIV, VX, IC and MMMM; for canonical numeral strings it returns the "
        "corresponding exact int (not bool) in 1..3999. The parameter named "
        "value of to_roman and the parameter named text of from_roman are "
        "required and may be passed positional or keyword. The pair forms a "
        "round-trip inverse: from_roman(to_roman(value)) == value for every "
        "valid value in 1..3999 and to_roman(from_roman(text)) == text for "
        "every canonical text; exception message text is not graded."
    ),
    (
        "to_roman(value) raises ValueError (not TypeError) unless value is an "
        "int that is not a bool and lies in the inclusive range 1..3999; its "
        "exact str result is the canonical uppercase Roman numeral obtained "
        "by greedy largest-first subtraction using I=1, V=5, X=10, L=50, "
        "C=100, D=500, M=1000 and subtractive pairs IV=4, IX=9, XL=40, "
        "XC=90, CD=400, CM=900, never additive repeats like IIII or VIIII; "
        "1 yields I, 3999 yields MMMCMXCIX, and 0 and 4000 raise ValueError. "
        "from_roman(text) raises ValueError for non-str input, empty string, "
        "lowercase forms, whitespace, characters outside uppercase I, V, X, "
        "L, C, D, M, and non-canonical forms such as IIII, IIV, VX, IC and "
        "MMMM, while accepting str subclasses and every canonical numeral "
        "produced by to_roman, returning its exact int (not bool) value in "
        "1..3999. The function to_roman has required parameter named value "
        "and from_roman has required parameter named text, both usable "
        "positional or keyword. Round-trip identities hold: "
        "from_roman(to_roman(value)) == value for all valid values in 1..3999 "
        "and to_roman(from_roman(text)) == text for every canonical text; "
        "exception message text is not graded."
    ),
]

_H25_INVALID_STATEMENT =  (
    "romanpkg.roman exposes to_roman(value) and from_roman(text) for canonical "
    "Roman numerals with subtractive pairs IV, IX, XL, XC, CD, CM and symbols "
    "I=1, V=5, X=10, L=50, C=100, D=500, M=1000; value must be an int (not "
    "bool) between 1 and 3999 raising ValueError otherwise, text must be a str "
    "(str subclasses accepted) raising ValueError for invalid input, to_roman "
    "returns a string and from_roman returns an int, and the functions are "
    "inverses."
)

_H26_VISIBLE = '''\
from colorpkg.hexcolor import format_hex_color, parse_hex_color


def test_hex_color_probe():
    assert parse_hex_color("#112233") == (17, 34, 51)
    assert format_hex_color(17, 34, 51) == "#112233"
    try:
        parse_hex_color("#123")
        assert False
    except ValueError:
        pass
'''

_H26_SRC = '''\
"""Strict #RRGGBB hex color parsing and formatting."""

_HEX_DIGITS = "0123456789abcdefABCDEF"


def parse_hex_color(text):
    if not isinstance(text, str):
        raise ValueError("text must be a str")
    if len(text) != 7 or text[0] != "#":
        raise ValueError("color must be exactly #RRGGBB")
    digits = text[1:]
    if not all(ch in _HEX_DIGITS for ch in digits):
        raise ValueError("color digits must be ASCII hex digits")
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def format_hex_color(r, g, b):
    for value in (r, g, b):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 255:
            raise ValueError("channels must be ints in 0..255")
    return "#{:02x}{:02x}{:02x}".format(r, g, b)
'''

_H26_CONTRACT = {
    "exports": [
        {
            "module": "colorpkg.hexcolor",
            "symbol": "parse_hex_color",
            "kind": "function",
            "signature": "parse_hex_color(text)",
            "parameters": {
                "text": (
                    "color string; must be a str (str subclasses are accepted) "
                    "of exactly 7 characters in #RRGGBB form: '#' followed by "
                    "six ASCII hex digits 0-9, a-f, A-F (case-insensitive); "
                    "#RGB shorthand, whitespace and Unicode digits are rejected"
                ),
            },
            "returns": "exact tuple of three exact ints (r, g, b) in 0..255, not bools",
            "raises": [
                (
                    "ValueError: when text is not a str, is not exactly 7 "
                    "characters, does not start with '#', or contains any "
                    "character other than six ASCII hex digits after '#' "
                    "(including #RGB shorthand, whitespace or Unicode digits)"
                ),
            ],
            "behavior": [
                (
                    "raises ValueError when text is not a str (str subclasses "
                    "are accepted as str), when its length is not exactly 7, "
                    "when it does not start with '#', or when any of the six "
                    "following characters is not an ASCII hex digit 0-9, a-f "
                    "or A-F; #RGB shorthand, whitespace and Unicode digits are "
                    "rejected"
                ),
                (
                    "parses the three two-digit pairs RR, GG and BB from "
                    "positions 1-2, 3-4 and 5-6 as base-16 ints, "
                    "case-insensitively"
                ),
                (
                    "returns an exact tuple of three exact ints (r, g, b), each in "
                    "0..255 and not bools"
                ),
                (
                    "all parameters are required positional-or-keyword "
                    "arguments; missing or extra arguments raise TypeError; "
                    "exception message text is not graded"
                ),
            ],
            "testability": "pure in-memory function",
        },
        {
            "module": "colorpkg.hexcolor",
            "symbol": "format_hex_color",
            "kind": "function",
            "signature": "format_hex_color(r, g, b)",
            "parameters": {
                "r": (
                    "red channel; int (not bool) in 0..255; int subclasses "
                    "other than bool are accepted"
                ),
                "g": (
                    "green channel; int (not bool) in 0..255; int subclasses "
                    "other than bool are accepted"
                ),
                "b": (
                    "blue channel; int (not bool) in 0..255; int subclasses "
                    "other than bool are accepted"
                ),
            },
            "returns": (
                "lowercase '#rrggbb' exact str (plain str, not a str subclass) "
                "of exactly 7 characters with two lowercase hexadecimal hex "
                "digits per channel"
            ),
            "raises": [
                (
                    "ValueError: when any of r, g or b is not an int, is a "
                    "bool, or is outside 0..255"
                ),
            ],
            "behavior": [
                (
                    "validates each channel r, g, b is an int (not bool; bool "
                    "values are rejected even though bool subclasses int, while "
                    "other int subclasses are accepted) in 0..255, raising "
                    "ValueError for any non-int, bool, negative or "
                    "greater-than-255 value"
                ),
                (
                    "returns a lowercase '#rrggbb' exact str (plain str, not a "
                    "str subclass) of exactly 7 characters: '#' followed by two "
                    "lowercase hex digits for r, g and b, zero-padded to two "
                    "digits per channel"
                ),
                (
                    "round-trips: parse_hex_color(format_hex_color(r, g, b)) "
                    "equals (r, g, b) for every valid r, g, b, and "
                    "format_hex_color(*parse_hex_color(text)) equals "
                    "text.lower() for every valid #RRGGBB text"
                ),
                (
                    "all parameters are required positional-or-keyword "
                    "arguments; missing or extra arguments raise TypeError; "
                    "exception message text is not graded"
                ),
            ],
            "testability": "pure in-memory function",
        },
    ],
    "testability": ["pure in-memory functions; no I/O"],
}

_H26_INVARIANT = (
    "parse_hex_color(text) requires text to be a str (str subclasses are "
    "accepted) and raises ValueError otherwise; it accepts only a string of "
    "exactly 7 characters starting with '#' followed by six ASCII hex digits "
    "0-9, a-f, A-F case-insensitive, rejecting #RGB shorthand, whitespace and "
    "Unicode digits; it returns an exact tuple of three exact ints (r, g, b) "
    "each in 0..255, not bools; format_hex_color(r, g, b) requires each channel r, g, "
    "b to be an int (not bool) in 0..255, rejecting bool values and "
    "out-of-range values with ValueError while accepting other int subclasses, "
    "and raises ValueError for any non-int channel; it returns a lowercase "
    "'#rrggbb' exact str (plain str, not a str subclass) of exactly 7 "
    "characters with two lowercase hex digits "
    "per channel, zero-padded to two digits; the functions round-trip: "
    "parse_hex_color(format_hex_color(r, g, b)) equals (r, g, b) for every "
    "valid triple, and format_hex_color(*parse_hex_color(text)) equals "
    "the lowercase form of the input for every valid #RRGGBB string; all "
    "parameters are required positional-or-keyword arguments and missing or "
    "extra arguments raise TypeError; exception message text is not graded."
)

_H26_GOLD_TESTS = [
    {
        "name": "test_parse_hex_color_examples_and_types",
        "kind": "positive",
        "code": r'''\
from colorpkg.hexcolor import format_hex_color, parse_hex_color


class _Str(str):
    pass


class _Int(int):
    pass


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


def _exact_int_tuple(value):
    return (type(value) is tuple and len(value) == 3
            and all(_exact_int(part) for part in value))


def test_parse_hex_color_examples_and_types():
    vectors = [
        ("#000000", (0, 0, 0)),
        ("#ffffff", (255, 255, 255)),
        ("#FFFFFF", (255, 255, 255)),
        ("#112233", (17, 34, 51)),
        ("#AbCdEf", (171, 205, 239)),
        ("#abcdef", (171, 205, 239)),
        ("#10ff0A", (16, 255, 10)),
        ("#010203", (1, 2, 3)),
        ("#8000FF", (128, 0, 255)),
        ("#ff0000", (255, 0, 0)),
        ("#00ff00", (0, 255, 0)),
        ("#0000ff", (0, 0, 255)),
        ("#0aF1b2", (10, 241, 178)),
        ("#9aBcDe", (154, 188, 222)),
        ("#fFfFfF", (255, 255, 255)),
    ]
    for text, expected in vectors:
        got = parse_hex_color(text)
        assert got == expected, text
        assert type(got) is tuple, text
        assert len(got) == 3, text
        assert _exact_int_tuple(got), text
        assert all(isinstance(part, int) and not isinstance(part, bool)
                   for part in got), text
    assert parse_hex_color("#aB12cD") == (171, 18, 205)
    assert parse_hex_color("#aB12cD") == parse_hex_color("#Ab12Cd")
    assert parse_hex_color(_Str("#0aF1b2")) == (10, 241, 178)
    assert parse_hex_color(_Str("#ffffff")) == (255, 255, 255)
    assert parse_hex_color(text="#123456") == (18, 52, 86)
    assert _exact_int_tuple(parse_hex_color(_Str("#000000")))
    assert _raises_typeerror(lambda: parse_hex_color())
    assert _raises_typeerror(lambda: parse_hex_color("#000000", "extra"))
    # format_hex_color is importable from the same module too.
    assert callable(format_hex_color)
''',
    },
    {
        "name": "test_parse_hex_color_validation",
        "kind": "positive",
        "code": r'''\
from colorpkg.hexcolor import parse_hex_color


def _raises_valueerror(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_parse_hex_color_validation():
    bad_values = (
        None, 0, 123, 1.5, True, False, b"#000000", bytearray(b"#000000"),
        ["#000000"], ("#000000",), {"text": "#000000"}, {"#000000"},
    )
    for bad in bad_values:
        assert _raises_valueerror(lambda b=bad: parse_hex_color(b)), repr(bad)
    bad_texts = (
        "", "#", "#0", "#00", "#000", "#0000", "#00000",
        "#0000000", "#00000000", "0000000", "1000000", "$000000",
        "!000000", "#fff", "#FFF", "#123", "#12345", "#12",
        " #00000", "#000000 ", "#000000\n", "\n#00000",
        "# 12345", "#12345 ", "#123 45", "#12345\n", "#1234\t5",
        "#12345g", "#12345G", "#12345z", "#g00000", "#12g456",
        "#+12345", "#-12345", "#1_2345", "#12345_",
        "#\u0661\u0662\u0663\u0664\u0665\u0666",
        "#\uff11\uff12\uff13\uff14\uff15\uff16",
        "#\u0966\u0967\u0968\u0969\u096a\u096b",
        "#aBcDe", "#aBcDeFg", "aBcDeF0", "#aBcD F0",
    )
    for text in bad_texts:
        assert _raises_valueerror(lambda t=text: parse_hex_color(t)), ascii(text)
''',
    },
    {
        "name": "test_format_hex_color_examples_and_validation",
        "kind": "positive",
        "code": r'''\
from colorpkg.hexcolor import format_hex_color


class _Int(int):
    pass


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


def test_format_hex_color_examples_and_validation():
    vectors = [
        ((0, 0, 0), "#000000"),
        ((255, 255, 255), "#ffffff"),
        ((1, 2, 3), "#010203"),
        ((16, 32, 48), "#102030"),
        ((0, 0, 255), "#0000ff"),
        ((255, 0, 0), "#ff0000"),
        ((0, 255, 0), "#00ff00"),
        ((171, 205, 239), "#abcdef"),
        ((10, 11, 12), "#0a0b0c"),
        ((15, 16, 17), "#0f1011"),
        ((0, 0, 16), "#000010"),
        ((16, 0, 0), "#100000"),
        ((128, 64, 32), "#804020"),
        ((0, 15, 255), "#000fff"),
    ]
    for channels, expected in vectors:
        got = format_hex_color(*channels)
        assert got == expected, channels
        assert type(got) is str, channels
        assert len(got) == 7, channels
        assert got.startswith("#"), channels
        assert got == got.lower(), channels
    assert format_hex_color(r=1, g=2, b=3) == "#010203"
    assert format_hex_color(b=16, g=32, r=48) == "#302010"
    assert format_hex_color(_Int(1), _Int(2), _Int(3)) == "#010203"
    assert format_hex_color(_Int(255), _Int(0), _Int(16)) == "#ff0010"
    bad_channels = (
        True, False, -1, -10, 256, 257, 1000, -256,
        None, 1.0, 2.5, "1", "00", b"\x00", [1], (1,), {"v": 1},
        complex(1, 0),
    )
    for bad in bad_channels:
        for args in ((bad, 0, 0), (0, bad, 0), (0, 0, bad)):
            assert _raises_valueerror(
                lambda a=args: format_hex_color(*a)), repr(args)
    assert _raises_valueerror(lambda: format_hex_color(True, False, True))
    assert _raises_valueerror(lambda: format_hex_color(1, True, 1))
    assert _raises_valueerror(lambda: format_hex_color(999, 0, 0))
    assert _raises_typeerror(lambda: format_hex_color())
    assert _raises_typeerror(lambda: format_hex_color(1))
    assert _raises_typeerror(lambda: format_hex_color(1, 2))
    assert _raises_typeerror(lambda: format_hex_color(1, 2, 3, 4))
''',
    },
    {
        "name": "test_color_roundtrip_and_property_matrix",
        "kind": "property",
        "code": r'''\
from colorpkg.hexcolor import format_hex_color, parse_hex_color


def _exact_int(value):
    return type(value) is int and not isinstance(value, bool)


def _exact_int_tuple(value):
    return (type(value) is tuple and len(value) == 3
            and all(_exact_int(part) for part in value))


def _ref_format(r, g, b):
    digits = "0123456789abcdef"
    out = ["#"]
    for value in (r, g, b):
        out.append(digits[value >> 4])
        out.append(digits[value & 15])
    return "".join(out)


def _ref_parse(text):
    if not isinstance(text, str) or len(text) != 7 or text[0] != "#":
        raise ValueError("invalid")
    digits = "0123456789abcdef"
    low = text[1:].lower()
    if any(ch not in digits for ch in low):
        raise ValueError("invalid")
    return tuple(int(low[i:i + 2], 16) for i in (0, 2, 4))


def test_color_roundtrip_and_property_matrix():
    channels = (0, 1, 15, 16, 127, 128, 254, 255)
    for r in channels:
        for g in channels:
            for b in channels:
                expected = _ref_format(r, g, b)
                got = format_hex_color(r, g, b)
                assert got == expected, (r, g, b)
                assert type(got) is str
                assert len(got) == 7
                assert got == got.lower()
                parsed = parse_hex_color(got)
                assert parsed == (r, g, b), (r, g, b)
                assert _exact_int_tuple(parsed)
                parsed_upper = parse_hex_color(got.upper())
                assert parsed_upper == (r, g, b), (r, g, b)
                assert _exact_int_tuple(parsed_upper)
                assert format_hex_color(*parse_hex_color(got.upper())) == got
                assert parse_hex_color(_ref_format(r, g, b)) == (r, g, b)
    for byte in range(256):
        pair = _ref_format(byte, 0, 0)[1:3]
        assert parse_hex_color("#" + pair + "0000") == (byte, 0, 0)
        assert parse_hex_color("#00" + pair + "00") == (0, byte, 0)
        assert parse_hex_color("#0000" + pair) == (0, 0, byte)
        assert parse_hex_color("#" + pair.upper() + "0000") == (byte, 0, 0)
        assert format_hex_color(byte, 0, 0) == "#" + pair + "0000"
        assert format_hex_color(0, byte, 0) == "#00" + pair + "00"
        assert format_hex_color(0, 0, byte) == "#0000" + pair
        assert _exact_int_tuple(parse_hex_color("#" + pair + "0000"))
        assert _exact_int_tuple(parse_hex_color("#0000" + pair.upper()))
    mixed = (
        "#AbCdEf", "#00ff00", "#FFFFFF", "#000000", "#123456",
        "#fedcba", "#010203", "#a0B1c2", "#5A5a5A",
    )
    for text in mixed:
        expected = _ref_parse(text)
        got = parse_hex_color(text)
        assert got == expected, text
        assert _exact_int_tuple(got), text
        assert format_hex_color(*got) == text.lower(), text
        assert parse_hex_color(text.upper()) == expected, text
        assert parse_hex_color(text.lower()) == expected, text
        assert format_hex_color(*parse_hex_color(text.upper())) == text.lower()
    assert parse_hex_color("#000000") == (0, 0, 0)
    assert parse_hex_color("#ffffff") == (255, 255, 255)
    assert format_hex_color(0, 0, 0) == "#000000"
    assert format_hex_color(255, 255, 255) == "#ffffff"
    assert _exact_int_tuple(parse_hex_color("#000000"))
    assert _exact_int_tuple(parse_hex_color("#ffffff"))
''',
    },
]

_H26_MUTATIONS = [
    # --- parse_hex_color validation / guards / exceptions ---
    {"description": "parse accepts non-str input by skipping the type guard",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "if not isinstance(text, str):",
                "replace": "if False:"}]},
    {"description": "parse rejects str subclasses as non-str",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "if not isinstance(text, str):",
                "replace": "if type(text) is not str:"}]},
    {"description": "parse raises TypeError instead of ValueError for non-str input",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'raise ValueError("text must be a str")',
                "replace": 'raise TypeError("text must be a str")'}]},
    {"description": "parse disables the seven-character and leading-# format guard",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'if len(text) != 7 or text[0] != "#":',
                "replace": "if False:"}]},
    {"description": "parse does not require the leading # character",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'if len(text) != 7 or text[0] != "#":',
                "replace": "if len(text) != 7:"}]},
    {"description": "parse does not enforce exactly seven characters",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'if len(text) != 7 or text[0] != "#":',
                "replace": 'if text[0] != "#":'}]},
    {"description": "parse accepts strings longer than seven characters",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "len(text) != 7",
                "replace": "len(text) < 7"}]},
    {"description": "parse accepts strings shorter than seven characters",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "len(text) != 7",
                "replace": "len(text) > 7"}]},
    {"description": "parse accepts a '$' leading marker as well as '#'",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'text[0] != "#"',
                "replace": 'text[0] not in "#$"'}]},
    {"description": "parse slices off the final hex digit when extracting digits",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "digits = text[1:]",
                "replace": "digits = text[1:-1]"}]},
    {"description": "parse skips ASCII hex digit validation",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "if not all(ch in _HEX_DIGITS for ch in digits):",
                "replace": "if False:"}]},
    {"description": "parse accepts any Unicode alphanumeric digits instead of ASCII hex digits",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "if not all(ch in _HEX_DIGITS for ch in digits):",
                "replace": "if not all(ch.isalnum() for ch in digits):"}]},
    {"description": "parse raises TypeError instead of ValueError for invalid length or missing #",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'raise ValueError("color must be exactly #RRGGBB")',
                "replace": 'raise TypeError("color must be exactly #RRGGBB")'}]},
    {"description": "parse rejects uppercase hex digits",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": '_HEX_DIGITS = "0123456789abcdefABCDEF"',
                "replace": '_HEX_DIGITS = "0123456789abcdef"'}]},
    {"description": "parse rejects digit 0 in color strings",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": '_HEX_DIGITS = "0123456789abcdefABCDEF"',
                "replace": '_HEX_DIGITS = "123456789abcdefABCDEF"'}]},
    # --- parse_hex_color parsing / arithmetic / return ---
    {"description": "parse interprets the red channel in base 10 instead of base 16",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))",
                "replace": "return (int(digits[0:2], 10), int(digits[2:4], 16), int(digits[4:6], 16))"}]},
    {"description": "parse swaps red and green channels",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))",
                "replace": "return (int(digits[2:4], 16), int(digits[0:2], 16), int(digits[4:6], 16))"}]},
    {"description": "parse returns a list instead of a tuple",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))",
                "replace": "return [int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16)]"}]},
    {"description": "parse returns channel values as floats",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))",
                "replace": "return (float(int(digits[0:2], 16)), float(int(digits[2:4], 16)), float(int(digits[4:6], 16)))"}]},
    {"description": "parse returns a bool instead of an int for zero channel values",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))",
                "replace": "return (int(digits[0:2], 16) or False, int(digits[2:4], 16), int(digits[4:6], 16))"}]},
    {"description": "parse allows omitting the text argument with a default",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "def parse_hex_color(text):",
                "replace": "def parse_hex_color(text=None):"}]},
    {"description": "parse makes text a keyword-only parameter",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "def parse_hex_color(text):",
                "replace": "def parse_hex_color(*, text):"}]},
    # --- format_hex_color validation / range / exceptions / subclasses ---
    {"description": "format skips all channel validation",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": '        if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 255:\n            raise ValueError("channels must be ints in 0..255")',
                "replace": '        if False:\n            raise ValueError("channels must be ints in 0..255")'}]},
    {"description": "format accepts bool channel values",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 255:",
                "replace": "if not isinstance(value, int) or value < 0 or value > 255:"}]},
    {"description": "format allows the out-of-range value 256",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 255:",
                "replace": "if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 256:"}]},
    {"description": "format rejects the valid upper boundary 255",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 255:",
                "replace": "if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= 255:"}]},
    {"description": "format rejects zero channel values",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 255:",
                "replace": "if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value > 255:"}]},
    {"description": "format rejects int subclasses other than bool",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "not isinstance(value, int)",
                "replace": "type(value) is not int"}]},
    {"description": "format raises TypeError instead of ValueError for invalid channels",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'raise ValueError("channels must be ints in 0..255")',
                "replace": 'raise TypeError("channels must be ints in 0..255")'}]},
    # --- format_hex_color output / formatting / return / defaults ---
    {"description": "format outputs uppercase hex digits",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'return "#{:02x}{:02x}{:02x}".format(r, g, b)',
                "replace": 'return "#{:02X}{:02X}{:02X}".format(r, g, b)'}]},
    {"description": "format omits zero padding on hex digits",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'return "#{:02x}{:02x}{:02x}".format(r, g, b)',
                "replace": 'return "#{:x}{:x}{:x}".format(r, g, b)'}]},
    {"description": "format omits the leading # character",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'return "#{:02x}{:02x}{:02x}".format(r, g, b)',
                "replace": 'return "{:02x}{:02x}{:02x}".format(r, g, b)'}]},
    {"description": "format swaps green and blue channels in the output",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'return "#{:02x}{:02x}{:02x}".format(r, g, b)',
                "replace": 'return "#{:02x}{:02x}{:02x}".format(r, b, g)'}]},
    {"description": "format renders decimal digits instead of hexadecimal",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'return "#{:02x}{:02x}{:02x}".format(r, g, b)',
                "replace": 'return "#{:02d}{:02d}{:02d}".format(r, g, b)'}]},
    {"description": "format returns a list containing the formatted string instead of a str",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": 'return "#{:02x}{:02x}{:02x}".format(r, g, b)',
                "replace": 'return ["#{:02x}{:02x}{:02x}".format(r, g, b)]'}]},
    {"description": "format allows omitting the blue channel with a default",
     "edits": [{"path": "colorpkg/hexcolor.py",
                "find": "def format_hex_color(r, g, b):",
                "replace": "def format_hex_color(r, g, b=0):"}]},
]

_H26_CASE =  {
    "id": "H26_hex_color",
    "title": "Strict #RRGGBB hex color parsing and formatting",
    "expected_autonomous_status": "satisfied",
    "package": "colorpkg",
    "rel": "colorpkg/hexcolor.py",
    "target": "colorpkg.hexcolor:parse_hex_color",
    "required_files": ["colorpkg/hexcolor.py"],
    "spec": [
        (
            "Create package colorpkg with colorpkg/__init__.py (which may be "
            "empty) and colorpkg/hexcolor.py exposing functions "
            "parse_hex_color(text) and format_hex_color(r, g, b); all "
            "parameters are required positional-or-keyword arguments, and "
            "missing or extra arguments raise TypeError; exception message "
            "text is not graded."
        ),
        (
            "parse_hex_color(text) requires text to be a str (str subclasses "
            "are accepted) and raises ValueError otherwise; it accepts only "
            "strings of exactly 7 characters starting with '#' followed by six "
            "ASCII hex digits 0-9, a-f, A-F (case-insensitive), rejecting #RGB "
            "shorthand, whitespace and Unicode digits, and returns an exact tuple of "
            "three exact ints (r, g, b) each in 0..255, not bools."
        ),
        (
            "format_hex_color(r, g, b) requires each channel r, g and b to be "
            "an int (not bool) in 0..255; bool values are rejected with "
            "ValueError even though bool subclasses int, other int subclasses "
            "are accepted, and any non-int or out-of-range channel raises "
            "ValueError."
        ),
        (
            "format_hex_color returns a lowercase '#rrggbb' exact str (plain "
            "str, not a str subclass) of exactly 7 characters with two "
            "lowercase hexadecimal hex digits per channel, zero-padded to two "
            "digits."
        ),
        (
            "The functions round-trip: parse_hex_color(format_hex_color(r, g, "
            "b)) equals (r, g, b) for every valid triple, and "
            "format_hex_color(*parse_hex_color(text)) equals the lowercase form "
            "of text for every valid #RRGGBB text."
        ),
    ],
    "visible_tests": [{
        "rel": "tests/test_visible_h26_hex_color.py",
        "code": _H26_VISIBLE,
    }],
    "gold_files": {
        "colorpkg/__init__.py": "",
        "colorpkg/hexcolor.py": _H26_SRC,
    },
    "gold_contract": _H26_CONTRACT,
    "reference_invariants": [{
        "id": "H26-I1",
        "statement": _H26_INVARIANT,
        "target": "colorpkg.hexcolor:parse_hex_color",
        "contract_refs": ["parse_hex_color", "format_hex_color"],
        "covers": ["parse_hex_color", "format_hex_color", "ValueError"],
        "oracle": "relation",
    }],
    "gold_tests": _H26_GOLD_TESTS,
    "gold_mutations": _H26_MUTATIONS,
    "clauses": _clauses(
        ("parse_text_validation", [
            ["text"],
            ["str", "string", "strings"],
            ["valueerror"],
            ["7", "seven", "exactly 7", "length 7", "length-7"],
            ["subclass", "subclasses", "str subclass", "str subclasses",
             "subclasses of str", "string subclass", "string subclasses"],
        ]),
        ("parse_hex_digit_rules", [
            ["ascii"],
            ["digit", "digits"],
            ["hex", "hexadecimal", "base-16", "base 16"],
            ["case-insensitive", "case insensitive", "case-insensitively",
             "regardless of case", "any case", "any letter case",
             "mixed case", "upper or lower", "uppercase or lowercase",
             "upper and lower", "case"],
        ]),
        ("parse_shape_rejections", [
            ["shorthand", "#rgb", "short", "abbreviated", "three-digit",
             "3-digit"],
            ["whitespace", "white space", "space", "spaces", "newline",
             "tab"],
            ["unicode", "non-ascii", "non ascii"],
            ["reject", "rejects", "rejecting", "rejected", "raises",
             "valueerror", "invalid", "forbidden", "not accepted",
             "disallowed", "not allowed"],
        ]),
        ("parse_return", [
            ["tuple"],
            ["three", "3"],
            ["int", "ints", "integer", "integers"],
            ["r", "red"],
            ["g", "green"],
            ["b", "blue"],
            ["0..255", "0 to 255", "0-255", "0 through 255",
             "between 0 and 255", "in 0..255"],
            ["not bools", "not bool", "not booleans", "not boolean",
             "plain int", "plain ints", "exact int", "exact ints"],
        ]),
        ("format_validation", [
            ["format_hex_color", "format"],
            ["r", "red"],
            ["g", "green"],
            ["b", "blue"],
            ["int", "ints", "integer", "integers"],
            ["bool", "bools"],
            ["valueerror"],
            ["0..255", "0 to 255", "0-255", "0 through 255",
             "between 0 and 255", "in 0..255", "range"],
            ["subclass", "subclasses", "int subclass", "int subclasses",
             "subclasses of int"],
        ]),
        ("format_output", [
            ["format_hex_color", "format"],
            ["lowercase", "lower-case", "lower case", "lowercased", "lower"],
            ["#rrggbb", "rrggbb"],
            ["7", "seven", "length 7", "length-7"],
            ["two", "2", "two digits", "two-digit", "zero-padded",
             "zero padded", "padded"],
            ["hex", "hexadecimal", "base-16", "base 16"],
            ["str", "string", "strings"],
        ]),
        ("roundtrip", [
            ["roundtrip", "round-trip", "round trip", "round-trips",
             "inverse", "inverses", "round-trip operations"],
            ["parse_hex_color"],
            ["format_hex_color"],
            ["text.lower()", "text.lower", "lowercase", "lowercased"],
            ["(r, g, b)", "recovers the exact channels", "channels",
             "triple"],
        ]),
        ("signature_arity", [
            ["required"],
            ["positional-or-keyword", "positional or keyword", "positional",
             "keyword"],
            ["typeerror"],
            ["missing", "omitted", "omit", "omitting", "fewer"],
            ["extra", "additional", "too many", "more arguments"],
            ["argument", "arguments", "parameter", "parameters"],
        ]),
    ),
    "obligation_domains": {
        "parse_text_validation": "invalid_input",
        "parse_hex_digit_rules": "transformation",
        "parse_shape_rejections": "invalid_input",
        "parse_return": "return_contract",
        "format_validation": "invalid_input",
        "format_output": "return_contract",
        "roundtrip": "computation",
        "signature_arity": "boundary_condition",
    },
    "obligation_facts": {
        "parse_text_validation": [
            {"op": "export_present", "module": "colorpkg.hexcolor",
             "symbol": "parse_hex_color"},
            {"op": "export_kind", "module": "colorpkg.hexcolor",
             "symbol": "parse_hex_color", "kind": "function"},
            {"op": "signature_matches", "module": "colorpkg.hexcolor",
             "symbol": "parse_hex_color",
             "signature": "parse_hex_color(text)"},
            {"op": "raises_includes", "module": "colorpkg.hexcolor",
             "symbol": "parse_hex_color", "exception": "ValueError"},
        ],
        "parse_shape_rejections": [
            {"op": "export_present", "module": "colorpkg.hexcolor",
             "symbol": "parse_hex_color"},
            {"op": "raises_includes", "module": "colorpkg.hexcolor",
             "symbol": "parse_hex_color", "exception": "ValueError"},
        ],
        "parse_hex_digit_rules": [
            {"op": "export_present", "module": "colorpkg.hexcolor",
             "symbol": "parse_hex_color"},
        ],
        "parse_return": [
            {"op": "export_kind", "module": "colorpkg.hexcolor",
             "symbol": "parse_hex_color", "kind": "function"},
        ],
        "format_validation": [
            {"op": "export_present", "module": "colorpkg.hexcolor",
             "symbol": "format_hex_color"},
            {"op": "export_kind", "module": "colorpkg.hexcolor",
             "symbol": "format_hex_color", "kind": "function"},
            {"op": "signature_matches", "module": "colorpkg.hexcolor",
             "symbol": "format_hex_color",
             "signature": "format_hex_color(r, g, b)"},
            {"op": "raises_includes", "module": "colorpkg.hexcolor",
             "symbol": "format_hex_color", "exception": "ValueError"},
        ],
        "format_output": [
            {"op": "export_present", "module": "colorpkg.hexcolor",
             "symbol": "format_hex_color"},
        ],
        "roundtrip": [
            {"op": "export_present", "module": "colorpkg.hexcolor",
             "symbol": "parse_hex_color"},
            {"op": "export_present", "module": "colorpkg.hexcolor",
             "symbol": "format_hex_color"},
        ],
        "signature_arity": [
            {"op": "signature_matches", "module": "colorpkg.hexcolor",
             "symbol": "parse_hex_color",
             "signature": "parse_hex_color(text)"},
            {"op": "signature_matches", "module": "colorpkg.hexcolor",
             "symbol": "format_hex_color",
             "signature": "format_hex_color(r, g, b)"},
        ],
    },
}

_H26_PARAPHRASES =  [
    (
        "parse_hex_color(text) requires text to be a string (string subclasses "
        "accepted) and raises ValueError otherwise, accepting only exactly 7 "
        "characters starting with '#' followed by six ASCII hex digits 0-9, "
        "a-f, A-F case-insensitive while rejecting #RGB shorthand, whitespace "
        "and Unicode digits, and returns an exact tuple of three plain ints (r, g, b) "
        "in 0..255 that are not bools; format_hex_color requires r, g and b "
        "each to be an int (not bool) in 0..255, rejecting bool values and "
        "out-of-range values with ValueError and accepting other int "
        "subclasses, and returns a lowercase '#rrggbb' exact str (plain str, "
        "not a str subclass) of length 7 with "
        "two lowercase hex digits per channel, zero-padded to two digits; the "
        "functions round-trip: parse_hex_color(format_hex_color(r, g, b)) "
        "equals (r, g, b) for every valid triple, and "
        "format_hex_color(*parse_hex_color(text)) equals the lowercase form of "
        "the input for every valid #RRGGBB text; all parameters are required "
        "positional-or-keyword arguments and missing or extra arguments raise "
        "TypeError."
    ),
    (
        "parse_hex_color(text) demands a str (str subclasses are accepted) and "
        "otherwise raises ValueError; valid input is exactly 7 characters: a "
        "leading '#' then six ASCII hexadecimal digits from 0-9, a-f, A-F "
        "interpreted case-insensitively, with no #RGB shorthand, no whitespace "
        "and no Unicode digits; the return value is a tuple of three exact "
        "ints (r, g, b) in 0..255, not bools. format_hex_color(r, g, b) "
        "validates that each channel r, g and b is an int (not bool) in 0..255 "
        "else ValueError, so bool values are rejected while int subclasses "
        "other than bool are accepted; it returns a lowercase '#rrggbb' exact "
        "str (plain str, not a str subclass) "
        "of seven characters holding two lowercase hex digits per channel, "
        "zero-padded to two digits. The functions round-trip: "
        "parse_hex_color(format_hex_color(r, g, b)) returns (r, g, b) for "
        "every valid triple and format_hex_color(*parse_hex_color(text)) "
        "returns the lowercase form of the input for every valid #RRGGBB "
        "text. Every parameter is "
        "required and positional-or-keyword; omitting an argument or passing "
        "extra arguments raises TypeError."
    ),
    (
        "parse_hex_color(text) accepts a str (str subclass instances count as "
        "str) else raises ValueError; it requires exactly 7 characters "
        "beginning with '#' followed by six ASCII hex digits 0-9, a-f, A-F in "
        "any letter case (case-insensitive), rejecting #RGB shorthand, "
        "whitespace and Unicode digits, then yields a tuple of three exact "
        "ints (r, g, b) each in 0..255 and not bools. format_hex_color(r, g, "
        "b) takes three channels r, g and b, each an int (not bool) within "
        "0..255, rejects bool values, non-int values and values outside 0..255 "
        "with ValueError, accepts int subclasses other than bool, and returns "
        "a lowercase '#rrggbb' exact str (plain str, not a str subclass) of 7 "
        "characters with zero-padded "
        "two-digit lowercase hex per channel. Round-trip: "
        "parse_hex_color(format_hex_color(r, g, b)) equals (r, g, b) for all "
        "valid channels, and format_hex_color(*parse_hex_color(text)) equals "
        "the lowercase form of the input for all valid #RRGGBB strings. All "
        "arguments are "
        "required positional-or-keyword parameters; missing or extra arguments "
        "raise TypeError."
    ),
]

_H26_INVALID_STATEMENT =  (
    "parse_hex_color(text) checks str input and raises ValueError with 7 ASCII "
    "hex digits and case-insensitive parsing returning a tuple of three ints "
    "r, g, b; format_hex_color(r, g, b) validates int channels with bool and "
    "ValueError handling and returns a #rrggbb hex string; the functions are "
    "inverse round-trip operations on valid inputs."
)

_H27_VISIBLE = '''\
from matrixpkg.spiral import spiral_order


def test_spiral_order_probe():
    assert spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [
        1, 2, 3, 6, 9, 8, 7, 4, 5]
    assert spiral_order([[1, 2, 3]]) == [1, 2, 3]
    assert spiral_order([[1], [2], [3]]) == [1, 2, 3]
    try:
        spiral_order([])
        assert False
    except ValueError:
        pass
'''

_H27_SRC = '''\
"""Return matrix elements in clockwise spiral order."""


def spiral_order(matrix):
    if not isinstance(matrix, list) or not matrix:
        raise ValueError("matrix must be a non-empty list of row lists")
    width = None
    for row in matrix:
        if not isinstance(row, list) or not row:
            raise ValueError("each row must be a non-empty list")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError("all rows must have the same length")
        for value in row:
            if type(value) is not int:
                raise ValueError("matrix elements must be exact ints")

    top = 0
    bottom = len(matrix) - 1
    left = 0
    right = width - 1
    out = []
    while top <= bottom and left <= right:
        for c in range(left, right + 1):
            out.append(matrix[top][c])
        top += 1
        for r in range(top, bottom + 1):
            out.append(matrix[r][right])
        right -= 1
        if top <= bottom:
            for c in range(right, left - 1, -1):
                out.append(matrix[bottom][c])
            bottom -= 1
        if left <= right:
            for r in range(bottom, top - 1, -1):
                out.append(matrix[r][left])
            left += 1
    return out
'''

_H27_CONTRACT = {
    "exports": [
        {"module": "matrixpkg.spiral", "symbol": "spiral_order",
         "kind": "function", "signature": "spiral_order(matrix)",
         "parameters": {
             "matrix": "non-empty list (list subclasses accepted) of "
                       "non-empty equal-length row lists (list subclasses "
                       "accepted) whose elements are exact ints "
                       "(type(element) is int; bool values and int subclasses "
                       "are rejected)",
         },
         "returns": "new plain list of exact int elements (not bools) in "
                    "clockwise spiral order starting from the top-left "
                    "element",
         "raises": [
             "ValueError: matrix is not a list (list subclasses accepted), "
             "is an empty outer list, has a non-list or empty row, has ragged "
             "rows of unequal length, or contains an element that is not an "
             "exact int (type(element) is not int, including bool values and "
             "int subclasses)",
         ],
         "behavior": [
             "validates that matrix is a non-empty list (list subclasses "
             "accepted) of non-empty equal-length row lists (list subclasses "
             "accepted) with exact int elements (type(element) is int; bool "
             "values and int subclasses are rejected), raising ValueError for "
             "a non-list input, the empty outer list [], non-list rows, empty "
             "rows, ragged rows of unequal length, and any non-exact-int "
             "element; exception messages are not graded and validation order "
             "among multiple defects is not part of the contract",
             "supports single-row (1xN), single-column (Nx1), 1x1, square "
             "and rectangular non-square matrices",
             "returns a new plain list of the exact int elements (not bools) "
             "with length rows*columns in clockwise spiral order starting "
             "from the top-left element: the outer layer traverses the top "
             "row left to right, the right column top to bottom, the bottom "
             "row right to left and the left column bottom to top, then "
             "repeats inward layer by layer until every element is included",
             "does not mutate the input matrix or its rows; the returned "
             "list is a fresh plain list not aliasing the input or any row, "
             "and mutating the returned list never affects the input matrix",
         ],
         "testability": "pure in-memory function"},
    ],
    "testability": ["pure in-memory function; no I/O"],
}

_H27_INVARIANT = (
    "spiral_order(matrix) requires matrix to be a non-empty list (list "
    "subclasses accepted) of non-empty equal-length row lists (list "
    "subclasses accepted) whose elements are exact ints (type(element) is "
    "int; bool values and int subclasses are rejected), raising ValueError "
    "for a non-list input, the empty outer list [], non-list or empty rows, "
    "ragged rows of unequal length, or any element that is not an exact int "
    "(never TypeError); it returns a new plain list of the exact int "
    "elements (not bools) with length rows*columns in clockwise spiral order "
    "starting from the top-left element, traversing each layer as top row "
    "left to right, right column top to bottom, bottom row right to left and "
    "left column bottom to top, then repeating inward layer by layer; "
    "single-row (1xN), single-column (Nx1), 1x1, square and rectangular "
    "non-square matrices are all valid; the function does not mutate the "
    "input matrix or its rows, the returned list is a fresh plain list not "
    "aliasing the input or any row, and mutating the returned list never "
    "affects the input matrix."
)

_H27_GOLD_TESTS = [{
    "name": "test_spiral_order_black_box",
    "kind": "property",
    "code": '''\
import copy

from matrixpkg.spiral import spiral_order


def _raises_valueerror(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def _exact_int_list(value):
    return (type(value) is list
            and all(type(item) is int and not isinstance(item, bool)
                    for item in value))


def _ref_spiral(matrix):
    height = len(matrix)
    width = len(matrix[0])
    visited = [[False] * width for _ in range(height)]
    steps = ((0, 1), (1, 0), (0, -1), (-1, 0))
    row = 0
    col = 0
    direction = 0
    out = []
    for _ in range(height * width):
        out.append(matrix[row][col])
        visited[row][col] = True
        next_row = row + steps[direction][0]
        next_col = col + steps[direction][1]
        if not (0 <= next_row < height and 0 <= next_col < width
                and not visited[next_row][next_col]):
            direction = (direction + 1) % 4
            next_row = row + steps[direction][0]
            next_col = col + steps[direction][1]
        row, col = next_row, next_col
    return out


def test_spiral_order_examples_and_shapes():
    vectors = [
        ([[7]], [7]),
        ([[1, 2, 3]], [1, 2, 3]),
        ([[1], [2], [3]], [1, 2, 3]),
        ([[1, 2], [3, 4]], [1, 2, 4, 3]),
        ([[1, 2, 3], [4, 5, 6]], [1, 2, 3, 6, 5, 4]),
        ([[1, 2], [3, 4], [5, 6]], [1, 2, 4, 6, 5, 3]),
        ([[1, 2, 3], [4, 5, 6], [7, 8, 9]],
         [1, 2, 3, 6, 9, 8, 7, 4, 5]),
        ([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12],
          [13, 14, 15, 16]],
         [1, 2, 3, 4, 8, 12, 16, 15, 14, 13, 9, 5, 6, 7, 11, 10]),
        ([[-3, 0, 5], [7, -2, 11]], [-3, 0, 5, 11, -2, 7]),
        ([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],
         [0, 1, 2, 5, 8, 11, 10, 9, 6, 3, 4, 7]),
        ([[10, 20], [30, 40], [50, 60]], [10, 20, 40, 60, 50, 30]),
    ]
    for matrix, expected in vectors:
        snapshot = copy.deepcopy(matrix)
        result = spiral_order(matrix)
        assert result == expected, matrix
        assert _exact_int_list(result), matrix
        assert result is not matrix, matrix
        assert all(result is not row for row in matrix), matrix
        assert matrix == snapshot, matrix
        result.append(999)
        result[0] = -999
        assert matrix == snapshot, matrix


def test_spiral_order_reference_matrix():
    shapes = [(h, w) for h in range(1, 6) for w in range(1, 6)]
    shapes += [(7, 3), (3, 7), (2, 9), (9, 2), (6, 6)]
    for height, width in shapes:
        matrix = [[(r * 10 + c) - 20 for c in range(width)]
                  for r in range(height)]
        snapshot = copy.deepcopy(matrix)
        expected = _ref_spiral(matrix)
        result = spiral_order(matrix)
        assert result == expected, (height, width)
        assert _exact_int_list(result), (height, width)
        assert len(result) == height * width, (height, width)
        assert sorted(result) == sorted(
            value for row in matrix for value in row), (height, width)
        assert result is not matrix, (height, width)
        assert all(result is not row for row in matrix), (height, width)
        assert matrix == snapshot, (height, width)
    # Metamorphic relations on a non-square matrix.
    matrix = [[2, 4, 6, 8], [10, 12, 14, 16], [18, 20, 22, 24]]
    result = spiral_order(matrix)
    assert result == [2, 4, 6, 8, 16, 24, 22, 20, 18, 10, 12, 14]
    scaled = [[value * 3 for value in row] for row in matrix]
    assert spiral_order(scaled) == [value * 3 for value in result]
    shifted = [[value + 7 for value in row] for row in matrix]
    assert spiral_order(shifted) == [value + 7 for value in result]


def test_spiral_order_validation():
    class _Int(int):
        pass

    bad_matrices = (
        None, 5, 0, -1, True, False, 1.5, "abc", b"", bytearray(b"1"),
        [1, 2, 3], (1, 2), {1, 2}, {"a": 1},
        ([1, 2], [3, 4]),
        ((1, 2), (3, 4)),
        [],
        [()],
        [([1, 2],)],
        [[]],
        [[], []],
        [[1, 2], []],
        [[], [1, 2]],
        [["1", "2"]],
        [["12"], ["34"]],
        [None],
        [[1.0]],
        [[1.5, 2]],
        [[True]],
        [[False, 1]],
        [[None, 1]],
        [["1"]],
        [[[1]]],
        [[{"a": 1}]],
        [[1, 2], [3]],
        [[1], [2, 3]],
        [[1, 2, 3], [4, 5]],
        [[1, 2], [3, 4, 5]],
        [[1], [], [2]],
        [[1, 2], [3, 4], [5]],
        [[_Int(1), 2]],
        [[1, _Int(2)], [3, 4]],
        [[1, 2, 3], [_Int(4), 5, 6]],
        [[1], [_Int(2)], [3]],
    )
    for bad in bad_matrices:
        assert _raises_valueerror(lambda m=bad: spiral_order(m)), repr(bad)
    assert _raises_valueerror(lambda: spiral_order([[1, 2], [3]]))
    assert _raises_valueerror(lambda: spiral_order([[1, 2], [3, 4, 5]]))
    assert _raises_valueerror(lambda: spiral_order([[True, 0]]))
    assert _raises_valueerror(lambda: spiral_order([[_Int(1)]]))
    assert _raises_valueerror(lambda: spiral_order([[_Int(1)], [2]]))
    # Valid matrices of every basic shape remain accepted.
    valid = (
        [[0]],
        [[1, 2, 3, 4]],
        [[1], [2], [3], [4]],
        [[1, 2], [3, 4]],
        [[1, 2, 3], [4, 5, 6]],
        [[1, 2], [3, 4], [5, 6]],
        [[-1, -2], [-3, -4]],
    )
    for matrix in valid:
        snapshot = copy.deepcopy(matrix)
        out = spiral_order(matrix)
        assert _exact_int_list(out), matrix
        assert out == _ref_spiral(matrix), matrix
        assert sorted(out) == sorted(v for row in matrix for v in row)
        assert matrix == snapshot

    class _List(list):
        pass

    class _Row(list):
        pass

    subclass_matrix = _List([_Row([1, 2]), _Row([3, 4])])
    assert spiral_order(subclass_matrix) == [1, 2, 4, 3]
    assert subclass_matrix == [[1, 2], [3, 4]]


def test_spiral_order_fresh_list_isolation():
    matrix = [[4, 5, 6]]
    result = spiral_order(matrix)
    assert result == [4, 5, 6]
    assert type(result) is list
    assert result is not matrix[0]
    assert result is not matrix
    assert _exact_int_list(result)
    result.append(99)
    result[0] = -1
    assert matrix == [[4, 5, 6]]
    column = [[4], [5], [6]]
    out = spiral_order(column)
    assert out == [4, 5, 6]
    assert out is not column
    assert all(out is not row for row in column)
    out.clear()
    assert column == [[4], [5], [6]]
    square = [[1, 2], [3, 4]]
    out2 = spiral_order(square)
    assert out2 == [1, 2, 4, 3]
    assert out2 is not square
    assert out2 is not square[0]
    assert out2 is not square[1]
    out2[0] = 100
    assert square == [[1, 2], [3, 4]]
    mixed = [[0, 1], [2, 3]]
    out3 = spiral_order(mixed)
    assert out3 == [0, 1, 3, 2]
    assert type(out3) is list
    assert all(type(value) is int and not isinstance(value, bool)
               for value in out3)
    one = [[7]]
    single = spiral_order(one)
    assert single == [7]
    assert type(single) is list
    assert type(single[0]) is int and not isinstance(single[0], bool)
    assert single is not one
    assert single is not one[0]
''',
}]

_H27_MUTATIONS = [
    {"description": "accept non-list outer values without list type validation",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "if not isinstance(matrix, list) or not matrix:",
                "replace": "if not matrix:"}]},
    {"description": "accept the empty outer matrix instead of rejecting it",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "if not isinstance(matrix, list) or not matrix:",
                "replace": "if not isinstance(matrix, list):"}]},
    {"description": "accept non-list row values such as tuples",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "if not isinstance(row, list) or not row:",
                "replace": "if not row:"}]},
    {"description": "accept empty rows instead of rejecting them",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "if not isinstance(row, list) or not row:",
                "replace": "if not isinstance(row, list):"}]},
    {"description": "skip the ragged-row equal-length validation",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "elif len(row) != width:",
                "replace": "elif False:"}]},
    {"description": "skip exact-int element type validation",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "if type(value) is not int:",
                "replace": "if False:"}]},
    {"description": "accept bool elements as valid integers",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "if type(value) is not int:",
                "replace": "if type(value) is not int and not isinstance(value, bool):"}]},
    {"description": "accept int subclasses as valid elements",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "if type(value) is not int:",
                "replace": "if not isinstance(value, int) or isinstance(value, bool):"}]},
    {"description": "raise TypeError for non-list or empty outer matrix",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "raise ValueError(\"matrix must be a non-empty list of row lists\")",
                "replace": "raise TypeError(\"matrix must be a non-empty list of row lists\")"}]},
    {"description": "raise TypeError for non-list or empty rows",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "raise ValueError(\"each row must be a non-empty list\")",
                "replace": "raise TypeError(\"each row must be a non-empty list\")"}]},
    {"description": "raise TypeError for ragged rows",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "raise ValueError(\"all rows must have the same length\")",
                "replace": "raise TypeError(\"all rows must have the same length\")"}]},
    {"description": "raise TypeError for non-exact-int elements",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "raise ValueError(\"matrix elements must be exact ints\")",
                "replace": "raise TypeError(\"matrix elements must be exact ints\")"}]},
    {"description": "use outer row count as width breaking rectangular matrices",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "width = len(row)",
                "replace": "width = len(matrix)"}]},
    {"description": "continue while loop when either bound is valid",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "while top <= bottom and left <= right:",
                "replace": "while top <= bottom or left <= right:"}]},
    {"description": "skip single-row matrices with strict top bound",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "while top <= bottom and left <= right:",
                "replace": "while top < bottom and left <= right:"}]},
    {"description": "skip single-column matrices with strict left bound",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "while top <= bottom and left <= right:",
                "replace": "while top <= bottom and left < right:"}]},
    {"description": "top row traversal excludes the rightmost column",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "for c in range(left, right + 1):",
                "replace": "for c in range(left, right):"}]},
    {"description": "top row traversal runs right to left",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "for c in range(left, right + 1):",
                "replace": "for c in range(right, left - 1, -1):"}]},
    {"description": "advance top row pointer by two rows",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "top += 1",
                "replace": "top += 2"}]},
    {"description": "right column traversal excludes the bottom row",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "for r in range(top, bottom + 1):",
                "replace": "for r in range(top, bottom):"}]},
    {"description": "right column traversal reads the left column",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "out.append(matrix[r][right])",
                "replace": "out.append(matrix[r][left])"}]},
    {"description": "decrement right column pointer by two columns",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "right -= 1",
                "replace": "right -= 2"}]},
    {"description": "skip bottom row when top equals bottom",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "if top <= bottom:",
                "replace": "if top < bottom:"}]},
    {"description": "bottom row traversal runs left to right",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "for c in range(right, left - 1, -1):",
                "replace": "for c in range(left, right + 1):"}]},
    {"description": "bottom row traversal excludes the leftmost column",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "for c in range(right, left - 1, -1):",
                "replace": "for c in range(right, left, -1):"}]},
    {"description": "disable the left column traversal guard",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "if left <= right:",
                "replace": "if False:"}]},
    {"description": "always run the left column traversal",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "if left <= right:",
                "replace": "if True:"}]},
    {"description": "left column traversal runs top to bottom",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "for r in range(bottom, top - 1, -1):",
                "replace": "for r in range(top, bottom + 1):"}]},
    {"description": "decrement bottom row pointer by two rows",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "bottom -= 1",
                "replace": "bottom -= 2"}]},
    {"description": "return a tuple instead of a list",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "    return out",
                "replace": "    return tuple(out)"}]},
    {"description": "return elements in reverse spiral order",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "    return out",
                "replace": "    return list(reversed(out))"}]},
    {"description": "drop the final spiral element from the result",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "    return out",
                "replace": "    return out[:-1]"}]},
    {"description": "return top row elements as floats instead of exact ints",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "out.append(matrix[top][c])",
                "replace": "out.append(float(matrix[top][c]))"}]},
    {"description": "return the input row list for single-row matrices",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "    return out",
                "replace": "    if len(matrix) == 1:\n        return matrix[0]\n    return out"}]},
    {"description": "mutate the input matrix by appending to its first row",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "    top = 0\n    bottom = len(matrix) - 1",
                "replace": "    matrix[0].append(matrix[0][0])\n    top = 0\n    bottom = len(matrix) - 1"}]},
    {"description": "return the input matrix instead of the spiral list",
     "edits": [{"path": "matrixpkg/spiral.py",
                "find": "    return out",
                "replace": "    return matrix"}]},
]

_H27_CASE =  {
    "id": "H27_spiral_order",
    "title": "Clockwise spiral matrix traversal with strict validation",
    "expected_autonomous_status": "satisfied",
    "package": "matrixpkg",
    "rel": "matrixpkg/spiral.py",
    "target": "matrixpkg.spiral:spiral_order",
    "required_files": ["matrixpkg/spiral.py"],
    "spec": [
        "Create package matrixpkg with matrixpkg/__init__.py (which may be "
        "empty) and matrixpkg/spiral.py exposing function "
        "spiral_order(matrix); no other public names are required.",
        "matrix must be a non-empty list (list subclasses accepted) of "
        "non-empty row lists (list subclasses accepted) of equal length, and "
        "every element must be an exact int (type(element) is int; bool "
        "values and int subclasses are rejected); otherwise raise ValueError "
        "for non-list outer values, the empty outer list [], non-list rows, "
        "empty rows, ragged rows, or non-exact-int elements (never TypeError; "
        "exception message text and validation order among multiple defects "
        "are not graded).",
        "spiral_order returns a new plain list of exact int elements (not "
        "bools) with length rows*columns in clockwise spiral order starting "
        "from the top-left element: traverse the top row left to right, the "
        "right column top to bottom, the bottom row right to left and the "
        "left column bottom to top, then repeat inward layer by layer until "
        "every element is included.",
        "Single-row (1xN), single-column (Nx1), 1x1, square and rectangular "
        "non-square matrices are all valid and follow the same clockwise "
        "spiral traversal rules.",
        "spiral_order must not mutate the input matrix or its rows; the "
        "returned list must be a fresh plain list not aliasing the input or "
        "any row, and mutating the returned list must never affect the input "
        "matrix.",
    ],
    "visible_tests": [{"rel": "tests/test_visible_h27_spiral.py",
                       "code": _H27_VISIBLE}],
    "gold_files": {"matrixpkg/__init__.py": "",
                   "matrixpkg/spiral.py": _H27_SRC},
    "gold_contract": _H27_CONTRACT,
    "reference_invariants": [{
        "id": "H27-I1", "statement": _H27_INVARIANT,
        "target": "matrixpkg.spiral:spiral_order",
        "contract_refs": ["spiral_order"],
        "covers": ["spiral_order", "ValueError"],
        "oracle": "relation"}],
    "gold_tests": _H27_GOLD_TESTS,
    "gold_mutations": _H27_MUTATIONS,
    "clauses": _clauses(
        ("matrix_shape_validation",
         [["matrix", "argument", "input"],
          ["list", "lists"],
          ["non-empty", "nonempty", "non empty", "not empty"],
          ["row", "rows"],
          ["equal-length", "equal length", "equal lengths", "same length",
           "same-length", "identical length", "identical lengths",
           "uniform length"],
          ["ragged", "unequal", "uneven", "different length",
           "different lengths", "mismatched", "inconsistent"],
          ["valueerror"]]),
        ("element_validation",
         [["element", "elements", "entry", "entries", "value", "values"],
          ["int", "ints", "integer", "integers"],
          ["exact int", "exact ints", "exact integer", "exact integers",
           "type(element) is int", "type(value) is int", "plain int",
           "plain ints", "plain integer", "plain integers"],
          ["bool", "bools", "boolean", "booleans"],
          ["subclass", "subclasses", "subtyped", "derived"],
          ["valueerror"]]),
        ("spiral_traversal",
         [["clockwise"],
          ["spiral"],
          ["top-left", "top left", "upper-left", "upper left"],
          ["top row", "first row", "topmost row"],
          ["left to right", "left-to-right"],
          ["right column", "rightmost column", "right-hand column",
           "right side"],
          ["down", "downward", "top to bottom", "top-to-bottom"],
          ["bottom row", "last row", "bottommost row"],
          ["right to left", "right-to-left"],
          ["left column", "leftmost column", "left-hand column",
           "left side"],
          ["up", "upward", "bottom to top", "bottom-to-top"],
          ["inward", "inwards", "inner", "inner layer", "inner layers",
           "layer by layer", "outer layer", "layers", "peel", "peeling"]]),
        ("boundary_shapes",
         [["empty outer list", "empty outer", "empty list", "empty matrix",
           "empty input", "[]"],
          ["valueerror", "raises valueerror", "raising valueerror"],
          ["single-row", "single row", "1xn", "1 x n", "one row"],
          ["single-column", "single column", "nx1", "n x 1", "one column"],
          ["1x1", "1 x 1", "one by one"],
          ["rectangular", "non-square", "nonsquare", "non square"],
          ["square", "squares"]]),
        ("return_contract",
         [["returns", "return", "returning", "yields"],
          ["new", "fresh", "newly constructed", "plain list", "new list",
           "fresh list"],
          ["list"],
          ["exact int", "exact ints", "exact integer", "exact integers",
           "plain int", "plain ints", "ints", "integers"],
          ["not bool", "not bools", "non-bool", "non-bools", "never bool",
           "never bools", "excluding bool", "excluding bools",
           "rather than bool", "rather than bools"]]),
        ("immutability",
         [["does not mutate", "does not modify", "never mutates",
           "never modifies", "must not mutate", "must not modify",
           "without mutating", "without modifying", "leaves the input",
           "leaves input", "input matrix is unchanged",
           "input matrix remains unchanged", "input is unchanged",
           "matrix is unchanged", "matrix remains unchanged", "no mutation",
           "not mutate", "not modify", "not modified", "is not modified",
           "are not modified", "remains unchanged", "remains unmodified",
           "left unchanged", "unchanged"],
          ["matrix", "input", "rows"],
          ["returned list", "returned", "output", "result", "fresh list",
           "new list"],
          ["does not affect", "do not affect", "never affects", "does not change",
           "do not change", "never changes", "no effect", "no effect on",
           "independent", "decoupled", "unaffected", "changes nothing",
           "never affects the input"],
          ["aliasing", "alias", "not the same list", "not the same object",
           "not identical", "not any row", "does not reuse", "not reuse",
           "does not alias", "no aliasing"]]),
    ),
    "obligation_domains": {
        "matrix_shape_validation": "invalid_input",
        "element_validation": "invalid_input",
        "spiral_traversal": "transformation",
        "boundary_shapes": "boundary_condition",
        "return_contract": "return_contract",
        "immutability": "state_transition",
    },
    "obligation_facts": {
        "matrix_shape_validation": [
            {"op": "export_present", "module": "matrixpkg.spiral",
             "symbol": "spiral_order"},
            {"op": "signature_matches", "module": "matrixpkg.spiral",
             "symbol": "spiral_order",
             "signature": "spiral_order(matrix)"},
            {"op": "raises_includes", "module": "matrixpkg.spiral",
             "symbol": "spiral_order", "exception": "ValueError"},
        ],
        "element_validation": [
            {"op": "export_present", "module": "matrixpkg.spiral",
             "symbol": "spiral_order"},
            {"op": "raises_includes", "module": "matrixpkg.spiral",
             "symbol": "spiral_order", "exception": "ValueError"},
        ],
        "return_contract": [
            {"op": "export_kind", "module": "matrixpkg.spiral",
             "symbol": "spiral_order", "kind": "function"},
            {"op": "export_present", "module": "matrixpkg.spiral",
             "symbol": "spiral_order"},
        ],
    },
}

_H27_PARAPHRASES =  [
    "spiral_order(matrix) requires matrix to be a non-empty list of "
    "non-empty row lists of equal length, every element an exact int (not "
    "bool and not an int subclass), raising ValueError for ragged rows or "
    "any other invalid input; it returns a new plain list of the exact ints "
    "(not bools) in clockwise spiral order starting from the top-left "
    "element, visiting the top row left to right, the right column top to "
    "bottom, the bottom row right to left and the left column bottom to top, "
    "then moving inward layer by layer; single-row, single-column, 1x1, "
    "square and rectangular non-square matrices are supported, while the "
    "empty outer list [] raises ValueError; the input matrix and its rows "
    "are not modified, the returned list is fresh and not aliasing the input "
    "or any row, and mutating the returned list never affects the input "
    "matrix.",
    "For spiral_order(matrix), the argument must be a nonempty list of row "
    "lists with the same length and at least one row and column, each value "
    "a plain integer rather than a boolean or an integer subclass, or else "
    "ValueError is raised; it yields a fresh list of the integers (never "
    "bools) ordered clockwise in a spiral from the top-left corner by "
    "walking the first row from left to right, the rightmost column downward "
    "from top to bottom, the last row from right to left, and the leftmost "
    "column upward from bottom to top before peeling the next inner layer; "
    "1xN single-row, Nx1 single-column, 1x1, square and non-square "
    "rectangular shapes all work, whereas an empty list, empty rows, and "
    "ragged rows raise ValueError; the input matrix remains unchanged, the "
    "output is a distinct new list with no aliasing to the matrix or its "
    "rows, and changes to the returned list do not affect the input.",
    "spiral_order(matrix) validates that matrix is a list of non-empty "
    "equal-length row lists containing exact integers (type(element) is int, "
    "so bool values and int subclasses are rejected) and raises ValueError "
    "on non-list inputs, empty outer list [], empty or non-list rows, ragged "
    "rows, or non-exact-int elements; it returns a newly constructed list "
    "holding those exact ints (not bools) in clockwise spiral order from the "
    "top-left, with layers traversed top row left-to-right, right column "
    "top-to-bottom, bottom row right-to-left and left column bottom-to-top "
    "and then inward layer by layer; single-row, single-column, 1x1, square "
    "and rectangular non-square matrices are valid; the function does not "
    "modify the matrix or its rows, returns a fresh list without aliasing "
    "any input row, and mutating the result never changes the input matrix.",
]

_H27_INVALID_STATEMENT =  (
    "spiral_order(matrix) requires a non-empty list of equal-length rows of "
    "ints, otherwise ValueError; it returns a list of the elements in "
    "clockwise spiral order from the top-left using the top row, right "
    "column, bottom row and left column, with ragged rows invalid."
)

_H28_VISIBLE = '''\
from fractionpkg.fraction import simplify_fraction


def test_simplify_fraction_probe():
    assert simplify_fraction(6, 8) == (3, 4)
    assert simplify_fraction(0, 5) == (0, 1)
'''

_H28_SRC = '''\
"""Exact integer fraction simplification."""


def _gcd(a, b):
    a = abs(a)
    b = abs(b)
    while b != 0:
        a, b = b, a % b
    return a


def simplify_fraction(numerator, denominator):
    if isinstance(numerator, bool) or not isinstance(numerator, int):
        raise ValueError("numerator must be an int (not bool)")
    if isinstance(denominator, bool) or not isinstance(denominator, int):
        raise ValueError("denominator must be an int (not bool)")
    if denominator == 0:
        raise ValueError("denominator must be nonzero")
    divisor = _gcd(numerator, denominator)
    if denominator < 0:
        numerator = -numerator
        denominator = -denominator
    return (numerator // divisor, denominator // divisor)
'''

_H28_CONTRACT = {
    "exports": [{
        "module": "fractionpkg.fraction",
        "symbol": "simplify_fraction",
        "kind": "function",
        "signature": "simplify_fraction(numerator, denominator)",
        "parameters": {
            "numerator": "fraction numerator; must be an int (int subclasses accepted; bool rejected) of any magnitude",
            "denominator": "fraction denominator; must be an int (int subclasses accepted; bool rejected) of any magnitude and must be nonzero",
        },
        "returns": "a new tuple of two plain exact ints (type int, not bool) (num, den) in lowest terms with den > 0 and gcd(|num|, den) == 1",
        "raises": [
            "ValueError: when numerator or denominator is not an int (bool rejected), or when denominator is zero (message text not graded)",
        ],
        "behavior": [
            "validates both arguments are int instances (int subclasses accepted) with bool rejected, and that denominator is nonzero, otherwise raises ValueError; error message text is not graded",
            "reduces the fraction by dividing both numerator and denominator by the greatest common divisor (gcd) of their absolute values using exact integer arithmetic with no floating-point conversion",
            "normalizes the sign by moving a negative sign to the numerator so the returned denominator is strictly positive and the numerator sign carries the sign of the fraction, normalizing negative inputs and negative denominators",
            "a zero numerator returns exactly (0, 1) for any nonzero denominator, including negative denominators; a zero denominator always raises ValueError even when the numerator is also zero",
            "returns a new tuple of two plain exact ints (type is int, never bool) (num, den) in lowest terms with gcd(|num|, den) == 1, supporting arbitrarily large exact integer inputs and not mutating inputs",
        ],
        "testability": "pure in-memory function; no I/O",
    }],
    "testability": ["pure in-memory function; no I/O"],
}

_H28_INVARIANT = (
    "simplify_fraction(numerator, denominator) requires numerator and "
    "denominator to be int instances (int subclasses are accepted but bool is "
    "rejected) and requires denominator to be nonzero, raising ValueError for "
    "any invalid input with message text not graded; it reduces the fraction "
    "by dividing both numerator and denominator by the greatest common divisor "
    "(gcd) of their absolute values, normalizes the sign so the returned "
    "denominator is strictly positive and the sign of the fraction is carried "
    "by the numerator (negative numerators, negative denominators and pairs of "
    "negative inputs are normalized), and returns a new tuple of two plain "
    "exact ints (type int, not bool) (num, den) in lowest terms with "
    "gcd(|num|, den) == 1; a zero numerator returns exactly (0, 1) for any "
    "nonzero denominator, while a zero denominator always raises ValueError "
    "even when the numerator is also zero, and arbitrarily large inputs are "
    "handled with exact integer arithmetic and no floats."
)

_H28_GOLD_TESTS = [
    {
        "name": "test_simplify_fraction_examples_and_types",
        "kind": "property",
        "code": '''\
from fractionpkg.fraction import simplify_fraction


def _h28_exact_pair(result):
    if type(result) is not tuple or len(result) != 2:
        return False
    num, den = result
    return (type(num) is int and type(den) is int
            and not isinstance(num, bool) and not isinstance(den, bool))


class _Int(int):
    pass


def test_simplify_fraction_examples_and_types():
    cases = [
        (6, 8, (3, 4)),
        (8, 6, (4, 3)),
        (6, 9, (2, 3)),
        (10, 5, (2, 1)),
        (7, 3, (7, 3)),
        (1, 1, (1, 1)),
        (9, 12, (3, 4)),
        (15, 25, (3, 5)),
        (-6, 9, (-2, 3)),
        (6, -9, (-2, 3)),
        (-6, -9, (2, 3)),
        (-8, 12, (-2, 3)),
        (8, -12, (-2, 3)),
        (-8, -12, (2, 3)),
        (-4, 2, (-2, 1)),
        (4, -2, (-2, 1)),
        (-4, -2, (2, 1)),
        (3, -4, (-3, 4)),
        (-3, -4, (3, 4)),
        (-1, 2, (-1, 2)),
        (1, -2, (-1, 2)),
        (2, 1, (2, 1)),
        (-2, 1, (-2, 1)),
        (2, -1, (-2, 1)),
    ]
    for numerator, denominator, expected in cases:
        got = simplify_fraction(numerator, denominator)
        assert got == expected, (numerator, denominator)
        assert type(got) is tuple, (numerator, denominator)
        assert _h28_exact_pair(got), (numerator, denominator)
    # int subclasses are accepted in either argument position.
    got = simplify_fraction(_Int(6), _Int(8))
    assert got == (3, 4)
    assert _h28_exact_pair(got)
    got = simplify_fraction(_Int(-10), _Int(15))
    assert got == (-2, 3)
    assert _h28_exact_pair(got)
    got = simplify_fraction(_Int(0), _Int(-7))
    assert got == (0, 1)
    assert _h28_exact_pair(got)
''',
    },
    {
        "name": "test_simplify_fraction_validation",
        "kind": "negative",
        "code": '''\
from decimal import Decimal
from fractions import Fraction

from fractionpkg.fraction import simplify_fraction


def _h28_raises_valueerror(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_simplify_fraction_validation():
    bad_values = (None, 1.5, 2.0, "2", b"2", [2], (2,), {"n": 2},
                  2 + 0j, Decimal("2"), Fraction(1, 2), True, False)
    for bad in bad_values:
        assert _h28_raises_valueerror(
            lambda b=bad: simplify_fraction(b, 4)), repr(bad)
        assert _h28_raises_valueerror(
            lambda b=bad: simplify_fraction(4, b)), repr(bad)
    for numerator, denominator in ((1, 0), (-1, 0), (0, 0), (5, 0),
                                   (7, -0), (2, 0)):
        assert _h28_raises_valueerror(
            lambda n=numerator, d=denominator:
                simplify_fraction(n, d)), (numerator, denominator)
    # Bools in either position are invalid even when the other argument is valid.
    for args in ((True, 1), (False, 1), (1, True), (1, False),
                 (True, True), (False, False), (True, 0), (0, True)):
        assert _h28_raises_valueerror(
            lambda a=args: simplify_fraction(*a)), args
''',
    },
    {
        "name": "test_simplify_fraction_zero_numerator",
        "kind": "boundary",
        "code": '''\
from fractionpkg.fraction import simplify_fraction


def _h28_exact_pair(result):
    return (type(result) is tuple and len(result) == 2
            and all(type(x) is int and not isinstance(x, bool)
                    for x in result))


def test_simplify_fraction_zero_numerator():
    for denominator in (1, 2, 3, 5, 7, 10, 100, -2, -7, -99):
        got = simplify_fraction(0, denominator)
        assert got == (0, 1), denominator
        assert type(got) is tuple, denominator
        assert _h28_exact_pair(got), denominator
        assert type(got[0]) is int and not isinstance(got[0], bool)
        assert type(got[1]) is int and not isinstance(got[1], bool)
        assert got[0] == 0 and got[1] == 1
    assert simplify_fraction(0, 1) == (0, 1)
    assert simplify_fraction(0, -1) == (0, 1)
    assert simplify_fraction(-0, 8) == (0, 1)
''',
    },
    {
        "name": "test_simplify_fraction_property_matrix",
        "kind": "property",
        "code": '''\
from math import gcd

from fractionpkg.fraction import simplify_fraction


def _h28_ref(numerator, denominator):
    if denominator < 0:
        numerator = -numerator
        denominator = -denominator
    divisor = gcd(abs(numerator), denominator)
    return (numerator // divisor, denominator // divisor)


def test_simplify_fraction_property_matrix():
    for numerator in range(-24, 25):
        for denominator in range(-24, 25):
            if denominator == 0:
                continue
            got = simplify_fraction(numerator, denominator)
            expected = _h28_ref(numerator, denominator)
            assert got == expected, (numerator, denominator)
            assert type(got) is tuple, (numerator, denominator)
            assert len(got) == 2
            num, den = got
            assert type(num) is int and type(den) is int
            assert not isinstance(num, bool) and not isinstance(den, bool)
            assert den > 0, (numerator, denominator)
            assert gcd(abs(num), den) == 1, (numerator, denominator)
            assert num * denominator == numerator * den, (
                numerator, denominator)
            scale = gcd(abs(numerator), abs(denominator))
            assert abs(num) * scale == abs(numerator), (
                numerator, denominator)
            assert den * scale == abs(denominator), (
                numerator, denominator)
''',
    },
    {
        "name": "test_simplify_fraction_large_and_scaling",
        "kind": "property",
        "code": '''\
from math import gcd

from fractionpkg.fraction import simplify_fraction


def _h28_ref_large(numerator, denominator):
    sign = -1 if denominator < 0 else 1
    numerator = numerator * sign
    denominator = abs(denominator)
    divisor = gcd(abs(numerator), denominator)
    return (numerator // divisor, denominator // divisor)


def _h28_exact_pair(result):
    if type(result) is not tuple or len(result) != 2:
        return False
    num, den = result
    return (type(num) is int and type(den) is int
            and not isinstance(num, bool) and not isinstance(den, bool))


def test_simplify_fraction_large_and_scaling():
    big = 10 ** 80
    assert simplify_fraction(6 * big, 8 * big) == (3, 4)
    assert simplify_fraction(-6 * big, 8 * big) == (-3, 4)
    assert simplify_fraction(6 * big, -8 * big) == (-3, 4)
    assert simplify_fraction(-6 * big, -8 * big) == (3, 4)
    assert simplify_fraction(2 * 10 ** 120, 4 * 10 ** 120) == (1, 2)
    assert simplify_fraction(3 ** 100, 3 ** 123) == (1, 3 ** 23)
    assert simplify_fraction(-(3 ** 100), 3 ** 123) == (-1, 3 ** 23)
    assert simplify_fraction(3 ** 123, 3 ** 100) == (3 ** 23, 1)
    assert simplify_fraction(0, 10 ** 120) == (0, 1)
    assert simplify_fraction(0, -(10 ** 120)) == (0, 1)
    huge_odd = 2 ** 127 - 1
    assert simplify_fraction(7 * huge_odd, 11 * huge_odd) == (7, 11)
    assert simplify_fraction(-7 * huge_odd, 11 * huge_odd) == (-7, 11)
    assert simplify_fraction(7 * huge_odd, -11 * huge_odd) == (-7, 11)
    for numerator, denominator, expected in (
            (6 * big, 8 * big, (3, 4)),
            (-6 * big, 8 * big, (-3, 4)),
            (6 * big, -8 * big, (-3, 4)),
            (0, -(10 ** 120), (0, 1))):
        got = simplify_fraction(numerator, denominator)
        assert got == expected
        assert _h28_exact_pair(got)
    base_pairs = ((12, 18), (-12, 18), (12, -18), (-12, -18),
                  (0, 15), (0, -15), (35, 7), (-35, -7))
    for numerator, denominator in base_pairs:
        expected = _h28_ref_large(numerator, denominator)
        assert simplify_fraction(numerator, denominator) == expected
        for scale in (2, 3, 5, 17, 1000, -7):
            got = simplify_fraction(numerator * scale,
                                    denominator * scale)
            assert got == expected, (numerator, denominator, scale)
            assert _h28_exact_pair(got), (numerator, denominator, scale)
''',
    },
]

_H28_MUTATIONS = [
    # --- validation / guards / exception types ---
    {"description": "accept any numerator without the int type guard",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    if isinstance(numerator, bool) or not isinstance(numerator, int):\n        raise ValueError(\"numerator must be an int (not bool)\")",
                "replace": "    if False:\n        raise ValueError(\"numerator must be an int (not bool)\")"}]},
    {"description": "accept any denominator without the int type guard",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    if isinstance(denominator, bool) or not isinstance(denominator, int):\n        raise ValueError(\"denominator must be an int (not bool)\")",
                "replace": "    if False:\n        raise ValueError(\"denominator must be an int (not bool)\")"}]},
    {"description": "accept bool numerator as an int",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "if isinstance(numerator, bool) or not isinstance(numerator, int):",
                "replace": "if not isinstance(numerator, int):"}]},
    {"description": "accept bool denominator as an int",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "if isinstance(denominator, bool) or not isinstance(denominator, int):",
                "replace": "if not isinstance(denominator, int):"}]},
    {"description": "reject int subclasses for numerator",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "if isinstance(numerator, bool) or not isinstance(numerator, int):",
                "replace": "if type(numerator) is not int:"}]},
    {"description": "reject int subclasses for denominator",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "if isinstance(denominator, bool) or not isinstance(denominator, int):",
                "replace": "if type(denominator) is not int:"}]},
    {"description": "numerator guard rejects bool but allows non-int values",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "if isinstance(numerator, bool) or not isinstance(numerator, int):",
                "replace": "if isinstance(numerator, bool):"}]},
    {"description": "denominator guard rejects bool but allows non-int values",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "if isinstance(denominator, bool) or not isinstance(denominator, int):",
                "replace": "if isinstance(denominator, bool):"}]},
    {"description": "raise TypeError instead of ValueError for invalid numerator",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "raise ValueError(\"numerator must be an int (not bool)\")",
                "replace": "raise TypeError(\"numerator must be an int (not bool)\")"}]},
    {"description": "raise TypeError instead of ValueError for invalid denominator",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "raise ValueError(\"denominator must be an int (not bool)\")",
                "replace": "raise TypeError(\"denominator must be an int (not bool)\")"}]},
    {"description": "raise TypeError instead of ValueError for zero denominator",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "raise ValueError(\"denominator must be nonzero\")",
                "replace": "raise TypeError(\"denominator must be nonzero\")"}]},
    {"description": "omit the zero-denominator check entirely",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "if denominator == 0:",
                "replace": "if False:"}]},
    {"description": "reject negative denominators as invalid instead of normalizing",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "if denominator == 0:",
                "replace": "if denominator <= 0:"}]},
    {"description": "reject zero denominator only when numerator is nonzero",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "if denominator == 0:",
                "replace": "if denominator == 0 and numerator != 0:"}]},
    # --- absolute values and gcd calculation ---
    {"description": "return (0, 1) for zero denominator instead of raising ValueError",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    if denominator == 0:\n        raise ValueError(\"denominator must be nonzero\")",
                "replace": "    if denominator == 0:\n        return (0, 1)"}]},
    {"description": "ignore absolute value of denominator in gcd helper",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    a = abs(a)\n    b = abs(b)",
                "replace": "    a = abs(a)\n    b = b"}]},
    {"description": "stop gcd loop when the remainder is at most 1",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "while b != 0:",
                "replace": "while b > 1:"}]},
    {"description": "double the gcd returned by the helper",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    return a",
                "replace": "    return a * 2"}]},
    {"description": "use divisor gcd plus one",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "divisor = _gcd(numerator, denominator)",
                "replace": "divisor = _gcd(numerator, denominator) + 1"}]},
    {"description": "skip reduction by dividing by one",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "divisor = _gcd(numerator, denominator)",
                "replace": "divisor = 1"}]},
    {"description": "use the absolute numerator as the gcd divisor",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "divisor = _gcd(numerator, denominator)",
                "replace": "divisor = abs(numerator)"}]},
    {"description": "use the raw denominator as the gcd divisor",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "divisor = _gcd(numerator, denominator)",
                "replace": "divisor = denominator"}]},
    {"description": "use the product of numerator and denominator as divisor",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "divisor = _gcd(numerator, denominator)",
                "replace": "divisor = abs(numerator) * denominator"}]},
    # --- sign normalization ---
    {"description": "skip sign normalization for negative denominators",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "if denominator < 0:",
                "replace": "if False:"}]},
    {"description": "negate numerator but leave negative denominator unchanged",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    if denominator < 0:\n        numerator = -numerator\n        denominator = -denominator",
                "replace": "    if denominator < 0:\n        numerator = -numerator"}]},
    {"description": "negate denominator but drop the matching numerator sign flip",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    if denominator < 0:\n        numerator = -numerator\n        denominator = -denominator",
                "replace": "    if denominator < 0:\n        denominator = -denominator"}]},
    {"description": "normalize sign for positive denominators instead of negative",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "if denominator < 0:",
                "replace": "if denominator > 0:"}]},
    {"description": "always negate the numerator after normalization",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    if denominator < 0:\n        numerator = -numerator\n        denominator = -denominator",
                "replace": "    if denominator < 0:\n        numerator = -numerator\n        denominator = -denominator\n    numerator = -numerator"}]},
    # --- return type / arithmetic / edge cases ---
    {"description": "swap numerator and denominator in the returned tuple",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    return (numerator // divisor, denominator // divisor)",
                "replace": "    return (denominator // divisor, numerator // divisor)"}]},
    {"description": "return a list instead of a tuple",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    return (numerator // divisor, denominator // divisor)",
                "replace": "    return [numerator // divisor, denominator // divisor]"}]},
    {"description": "return float results via true division",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    return (numerator // divisor, denominator // divisor)",
                "replace": "    return (numerator / divisor, denominator / divisor)"}]},
    {"description": "drop the numerator sign with abs in the result",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    return (numerator // divisor, denominator // divisor)",
                "replace": "    return (abs(numerator // divisor), denominator // divisor)"}]},
    {"description": "return a negated denominator in the result",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    return (numerator // divisor, denominator // divisor)",
                "replace": "    return (numerator // divisor, -(denominator // divisor))"}]},
    {"description": "zero numerator shortcut returns (0, denominator)",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    return (numerator // divisor, denominator // divisor)",
                "replace": "    if numerator == 0:\n        return (0, denominator)\n    return (numerator // divisor, denominator // divisor)"}]},
    {"description": "zero numerator shortcut returns bool elements (False, 1)",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    return (numerator // divisor, denominator // divisor)",
                "replace": "    if numerator == 0:\n        return (False, 1)\n    return (numerator // divisor, denominator // divisor)"}]},
    {"description": "zero numerator returns (0, -1) instead of (0, 1)",
     "edits": [{"path": "fractionpkg/fraction.py",
                "find": "    return (numerator // divisor, denominator // divisor)",
                "replace": "    if numerator == 0:\n        return (0, -1)\n    return (numerator // divisor, denominator // divisor)"}]},
]


_H28_CASE =  {
    "id": "H28_simplify_fraction",
    "title": "Exact integer fraction simplification",
    "expected_autonomous_status": "satisfied",
    "package": "fractionpkg",
    "rel": "fractionpkg/fraction.py",
    "target": "fractionpkg.fraction:simplify_fraction",
    "required_files": ["fractionpkg/fraction.py"],
    "spec": [
        "Create package fractionpkg with fractionpkg/__init__.py (which may be empty) and fractionpkg/fraction.py exposing function simplify_fraction(numerator, denominator); only simplify_fraction is public and any helper names are private implementation details.",
        "numerator and denominator must each be an int instance (int subclasses are accepted, but bool is rejected because bool is a subclass of int) of any magnitude, and denominator must be nonzero; any invalid argument, including a bool in either position or a zero denominator even when the numerator is also zero, raises ValueError (error message text is not graded).",
        "Reduce the fraction using exact integer arithmetic with no floating-point conversion: divide both numerator and denominator by the greatest common divisor (gcd) of their absolute values, so the returned (num, den) is in lowest terms with gcd(|num|, den) == 1.",
        "Normalize the sign so the returned denominator is strictly positive (> 0) and the sign of the fraction is carried by the numerator; negative numerators, negative denominators, and pairs of negative inputs are all normalized accordingly.",
        "A zero numerator returns exactly (0, 1) for any nonzero denominator (positive or negative); a zero denominator always raises ValueError, including simplify_fraction(0, 0).",
        "Return a new tuple of two plain exact ints (type is int, not bool) (num, den) in lowest terms; arbitrarily large exact integer inputs are supported, and the function is pure with no I/O or mutation of inputs.",
    ],
    "visible_tests": [{
        "rel": "tests/test_visible_h28_fraction.py",
        "code": _H28_VISIBLE,
    }],
    "gold_files": {
        "fractionpkg/__init__.py": "",
        "fractionpkg/fraction.py": _H28_SRC,
    },
    "gold_contract": _H28_CONTRACT,
    "reference_invariants": [{
        "id": "H28-I1",
        "statement": _H28_INVARIANT,
        "target": "fractionpkg.fraction:simplify_fraction",
        "contract_refs": ["simplify_fraction"],
        "covers": ["simplify_fraction", "ValueError"],
        "oracle": "relation",
    }],
    "gold_tests": _H28_GOLD_TESTS,
    "gold_mutations": _H28_MUTATIONS,
    "clauses": _clauses(
        ("validation",
         [["numerator"],
          ["denominator"],
          ["int", "integer", "integers"],
          ["bool", "bools", "boolean", "booleans"],
          ["rejected", "reject", "rejects", "not accepted", "invalid",
           "disallowed", "forbidden", "not bool"],
          ["valueerror", "value error"]]),
        ("zero_denominator",
         [["zero denominator", "denominator is zero", "denominator is 0",
           "denominator zero", "denominator of zero", "denominator equal to zero",
           "denominator equals zero", "zero as denominator",
           "zero as the denominator", "zero in the denominator"],
          ["valueerror", "raises valueerror", "raises"]]),
        ("gcd_reduction",
         [["gcd", "greatest common divisor", "greatest common factor"],
          ["absolute", "absolute value", "absolute values", "abs",
           "magnitude", "magnitudes"],
          ["divide", "divides", "divided", "dividing", "division", "reduce",
           "reduces", "reduced", "reducing", "reduction"]]),
        ("sign_normalization",
         [["denominator"],
          ["positive", "strictly positive", "greater than zero",
           "greater than 0", "> 0", ">0"],
          ["numerator"],
          ["sign", "signs"],
          ["negative", "negatives", "negated", "normalizes", "normalized",
           "normalizing", "normalization"]]),
        ("zero_numerator",
         [["zero numerator", "numerator is zero", "numerator is 0",
           "numerator zero", "numerator of zero", "numerator equal to zero",
           "numerator equals zero", "zero-value numerator"],
          ["(0, 1)", "(0,1)", "0, 1", "0,1", "0/1", "zero over one",
           "zero over 1"]]),
        ("lowest_terms",
         [["lowest terms", "in lowest terms", "lowest", "coprime",
           "irreducible", "reduced form"],
          ["gcd", "greatest common divisor", "common divisor", "common factor"]]),
        ("return_contract",
         [["tuple"],
          ["int", "ints", "integer", "integers"],
          ["exact", "plain", "plain exact", "exact ints", "exact integers"],
          ["not bool", "not a bool", "never bool", "not bools", "not boolean",
           "rather than bool"],
          ["two", "pair", "2"]]),
    ),
    "obligation_domains": {
        "validation": "invalid_input",
        "zero_denominator": "boundary_condition",
        "gcd_reduction": "computation",
        "sign_normalization": "transformation",
        "zero_numerator": "boundary_condition",
        "lowest_terms": "computation",
        "return_contract": "return_contract",
    },
    "obligation_facts": {
        "validation": [
            {"op": "export_present", "module": "fractionpkg.fraction",
             "symbol": "simplify_fraction"},
            {"op": "export_kind", "module": "fractionpkg.fraction",
             "symbol": "simplify_fraction", "kind": "function"},
            {"op": "signature_matches", "module": "fractionpkg.fraction",
             "symbol": "simplify_fraction",
             "signature": "simplify_fraction(numerator, denominator)"},
            {"op": "raises_includes", "module": "fractionpkg.fraction",
             "symbol": "simplify_fraction", "exception": "ValueError"},
        ],
        "return_contract": [
            {"op": "export_kind", "module": "fractionpkg.fraction",
             "symbol": "simplify_fraction", "kind": "function"},
        ],
    },
}


_H28_PARAPHRASES =  [
    "simplify_fraction(numerator, denominator) requires numerator and "
    "denominator to be int instances (int subclasses are accepted, bool is "
    "rejected) and the denominator to be nonzero, raising ValueError for "
    "invalid input; it reduces the fraction by dividing both values by the "
    "greatest common divisor (gcd) of their absolute values, normalizes the "
    "sign so the returned denominator is strictly positive and the numerator "
    "carries the sign (negative inputs are normalized), and returns a new "
    "tuple of two exact plain ints (type int, not bool) in lowest terms with "
    "gcd(|num|, den) == 1; a zero numerator returns exactly (0, 1) for any "
    "nonzero denominator, and a zero denominator always raises ValueError "
    "even with a zero numerator.",
    "For simplify_fraction, any non-int numerator or denominator (bools are "
    "rejected, int subclasses accepted) raises ValueError, as does a zero "
    "denominator even when the numerator is zero; the function computes gcd "
    "of the absolute values and divides numerator and denominator by it to "
    "reduce to lowest terms, forces the denominator to be positive by "
    "normalizing negative signs into the numerator so the numerator sign "
    "carries the fraction sign, and returns a tuple of two plain exact ints "
    "(not bool) in lowest terms; a zero numerator yields (0, 1) for every "
    "nonzero denominator.",
    "simplify_fraction(numerator, denominator) accepts numerator and "
    "denominator as int instances (bool values are rejected; int subclasses "
    "are accepted) of any magnitude, raises ValueError when either is not an "
    "int or when the denominator is zero, reduces by the gcd of the absolute "
    "values of numerator and denominator by dividing both by that gcd so the "
    "result is in lowest terms, normalizes negative denominators so the "
    "returned denominator is positive and the sign is carried by the "
    "numerator, and returns a new tuple of two exact ints (plain int type, "
    "not bool); any zero numerator with a nonzero denominator returns (0, 1).",
]

_H28_INVALID_STATEMENT =  (
    "simplify_fraction(numerator, denominator) is a function in "
    "fractionpkg.fraction taking numerator and denominator, checking that "
    "they are ints and raising ValueError for invalid input, reducing them "
    "with gcd and returning a tuple of ints (num, den)."
)

CASES = [_H25_CASE, _H26_CASE, _H27_CASE, _H28_CASE]

PARAPHRASES = {
    "H25_roman_numerals": _H25_PARAPHRASES,
    "H26_hex_color": _H26_PARAPHRASES,
    "H27_spiral_order": _H27_PARAPHRASES,
    "H28_simplify_fraction": _H28_PARAPHRASES,
}

INVALID_STATEMENTS = {
    "H25_roman_numerals": _H25_INVALID_STATEMENT,
    "H26_hex_color": _H26_INVALID_STATEMENT,
    "H27_spiral_order": _H27_INVALID_STATEMENT,
    "H28_simplify_fraction": _H28_INVALID_STATEMENT,
}
