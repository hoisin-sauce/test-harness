"""Additional held-out design cases H8-H12 (public specs + grading-only data)."""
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
# H8: run-length encoding into (character, count) tuples
# ---------------------------------------------------------------------------
_H8_VISIBLE = '''\
from codepkg.rle import encode_runs


def test_encode_runs_probe():
    assert encode_runs("aaabbc") == [("a", 3), ("b", 2), ("c", 1)]
    assert encode_runs("") == []
'''

_H8_SRC = '''\
"""Run-length encoding into (character, count) tuples."""


def encode_runs(text):
    if not isinstance(text, str):
        raise ValueError("text must be a str")
    if not text:
        return []
    out = []
    i = 0
    n = len(text)
    while i < n:
        j = i + 1
        while j < n and text[j] == text[i]:
            j += 1
        out.append((text[i], j - i))
        i = j
    return out
'''

_H8_CONTRACT = {
    "exports": [{
        "module": "codepkg.rle", "symbol": "encode_runs",
        "kind": "function", "signature": "encode_runs(text)",
        "parameters": {
            "text": "input string; must be a str (str subclasses accepted); "
                    "non-str values such as bytes are rejected"},
        "returns": "list of (character, count) tuples in first-seen order; each "
                   "character is a str Unicode code point and count is an int; "
                   "empty input returns []",
        "raises": ["ValueError: when text is not a str (message text not graded)"],
        "behavior": [
            "rejects non-str text with ValueError",
            "returns a list of new (character, count) tuples for maximal consecutive runs in first-seen order",
            "operates on Unicode code points, not grapheme clusters, and preserves case and all whitespace characters exactly",
            "never sorts or merges non-adjacent runs, returns a list rather than a tuple, and imposes no maximum length",
            "returns an empty list for an empty string",
        ],
        "testability": "pure in-memory function",
    }],
    "testability": ["pure in-memory function; no I/O"],
}

_H8_INVARIANT = (
    "encode_runs(text) accepts a str (including str subclasses) and raises "
    "ValueError for any non-str text; it operates on Unicode code points, "
    "preserving case and all whitespace exactly, and returns a list of new "
    "(character, count) tuples, one per maximal consecutive run of equal code "
    "points, preserving first-seen order without sorting or global merging; "
    "non-str text raises ValueError, and an empty string returns []; "
    "concatenating each character repeated by its count reconstructs the input."
)

_H8_GOLD_TESTS = [{
    "name": "test_encode_runs_black_box",
    "kind": "property",
    "code": '''\
import itertools

from codepkg.rle import encode_runs


def _reference(text):
    out = []
    for ch in text:
        if out and out[-1][0] == ch:
            out[-1] = (ch, out[-1][1] + 1)
        else:
            out.append((ch, 1))
    return out


def test_encode_runs_examples():
    assert encode_runs("") == []
    assert encode_runs("a") == [("a", 1)]
    assert encode_runs("aaabbc") == [("a", 3), ("b", 2), ("c", 1)]
    assert encode_runs("ba") == [("b", 1), ("a", 1)]
    assert encode_runs("aba") == [("a", 1), ("b", 1), ("a", 1)]
    assert encode_runs("Aaa  bb") == [("A", 1), ("a", 2), (" ", 2), ("b", 2)]
    assert encode_runs("  a") == [(" ", 2), ("a", 1)]
    assert encode_runs("a  ") == [("a", 1), (" ", 2)]
    assert encode_runs(" a ") == [(" ", 1), ("a", 1), (" ", 1)]
    assert encode_runs(chr(9) + "a" + chr(10)) == [
        (chr(9), 1), ("a", 1), (chr(10), 1)]
    assert encode_runs("ééx") == [("é", 2), ("x", 1)]
    assert encode_runs("😀😀a") == [("😀", 2), ("a", 1)]
    assert encode_runs("e" + chr(0x301)) == [("e", 1), (chr(0x301), 1)]
    for text in ("aaabbc", "Aaa  bb", "xyz", "  a", "a  ", " a ",
                 chr(9) + "a" + chr(10), "ééx", "😀😀a",
                 "e" + chr(0x301)):
        runs = encode_runs(text)
        assert isinstance(runs, list)
        assert all(isinstance(r, tuple) and len(r) == 2 for r in runs)
        assert "".join(ch * count for ch, count in runs) == text
        assert all(isinstance(ch, str) for ch, _count in runs)


def test_encode_runs_validation():
    for bad in (None, 5, True, 3.5, ["aa"], {"a": 2}, b"aa"):
        try:
            encode_runs(bad)
            assert False, repr(bad)
        except ValueError:
            pass


def test_encode_runs_property_matrix():
    alphabet = "aAb"
    for n in range(6):
        for chars in itertools.product(alphabet, repeat=n):
            text = "".join(chars)
            assert encode_runs(text) == _reference(text), text
''',
}]

_H8_MUTATIONS = [
    {"description": "accept non-str text",
     "edits": [{"path": "codepkg/rle.py",
                "find": "if not isinstance(text, str):",
                "replace": "if False:"}]},
    {"description": "raise TypeError for non-str text",
     "edits": [{"path": "codepkg/rle.py",
                "find": 'raise ValueError("text must be a str")',
                "replace": 'raise TypeError("text must be a str")'}]},
    {"description": "empty input returns a sentinel run",
     "edits": [{"path": "codepkg/rle.py",
                "find": "    if not text:\n        return []",
                "replace": "    if not text:\n        return [(\"\", 0)]"}]},
    {"description": "run count off by one",
     "edits": [{"path": "codepkg/rle.py",
                "find": "out.append((text[i], j - i))",
                "replace": "out.append((text[i], j - i - 1))"}]},
    {"description": "emit list records instead of tuples",
     "edits": [{"path": "codepkg/rle.py",
                "find": "out.append((text[i], j - i))",
                "replace": "out.append([text[i], j - i])"}]},
    {"description": "always count each run as one",
     "edits": [{"path": "codepkg/rle.py",
                "find": "out.append((text[i], j - i))",
                "replace": "out.append((text[i], 1))"}]},
    {"description": "emit runs in reverse order",
     "edits": [{"path": "codepkg/rle.py",
                "find": "    return out",
                "replace": "    return list(reversed(out))"}]},
    {"description": "advance only one character after each run",
     "edits": [{"path": "codepkg/rle.py",
                "find": "        i = j",
                "replace": "        i += 1"}]},
    {"description": "merge runs case-insensitively",
     "edits": [{"path": "codepkg/rle.py",
                "find": "while j < n and text[j] == text[i]:",
                "replace": "while j < n and text[j].lower() == text[i].lower():"}]},
    {"description": "strip surrounding whitespace before encoding",
     "edits": [{"path": "codepkg/rle.py",
                "find": "    if not text:",
                "replace": "    text = text.strip()\n    if not text:"}]},
    {"description": "skip the final run",
     "edits": [{"path": "codepkg/rle.py",
                "find": "    return out",
                "replace": "    return out[:-1]"}]},
    {"description": "sort returned runs alphabetically instead of first-seen order",
     "edits": [{"path": "codepkg/rle.py",
                "find": "    return out",
                "replace": "    return sorted(out)"}]},
    {"description": "merge non-adjacent equal characters globally",
     "edits": [{"path": "codepkg/rle.py",
                "find": "        out.append((text[i], j - i))",
                "replace": '''        for k, (ch, count) in enumerate(out):
            if ch == text[i]:
                out[k] = (ch, count + (j - i))
                break
        else:
            out.append((text[i], j - i))'''}]},
    {"description": "store lowercase characters instead of original case",
     "edits": [{"path": "codepkg/rle.py",
                "find": "out.append((text[i], j - i))",
                "replace": "out.append((text[i].lower(), j - i))"}]},
    {"description": "return a tuple of runs instead of a list",
     "edits": [{"path": "codepkg/rle.py",
                "find": "    return out",
                "replace": "    return tuple(out)"}]},
    {"description": "omit the first run",
     "edits": [{"path": "codepkg/rle.py",
                "find": "    return out",
                "replace": "    return out[1:]"}]},
    {"description": "treat single-character input as empty",
     "edits": [{"path": "codepkg/rle.py",
                "find": '''    if not text:
        return []''',
                "replace": '''    if len(text) < 2:
        return []'''}]},
    {"description": "use cumulative end offset as the run count",
     "edits": [{"path": "codepkg/rle.py",
                "find": "out.append((text[i], j - i))",
                "replace": "out.append((text[i], j))"}]},
    {"description": "strip leading whitespace only",
     "edits": [{"path": "codepkg/rle.py",
                "find": "    if not text:",
                "replace": '''    text = text.lstrip()
    if not text:'''}]},
    {"description": "strip trailing whitespace only",
     "edits": [{"path": "codepkg/rle.py",
                "find": "    if not text:",
                "replace": '''    text = text.rstrip()
    if not text:'''}]},
    {"description": "reject non-ASCII text as invalid",
     "edits": [{"path": "codepkg/rle.py",
                "find": "if not isinstance(text, str):",
                "replace": "if not isinstance(text, str) or not text.isascii():"}]},
    {"description": "start scanning at the second character",
     "edits": [{"path": "codepkg/rle.py",
                "find": "    i = 0",
                "replace": "    i = 1"}]},
]

# ---------------------------------------------------------------------------
# H9: matrix transpose with validation and input immutability
# ---------------------------------------------------------------------------
_H9_VISIBLE = '''\
from gridpkg.matrix import transpose


def test_transpose_probe():
    assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
    assert transpose([]) == []
'''

_H9_SRC = '''\
"""Transpose a rectangular matrix of rows."""


def transpose(matrix):
    if not isinstance(matrix, list):
        raise ValueError("matrix must be a list of lists")
    if not matrix:
        return []
    width = None
    for row in matrix:
        if not isinstance(row, list) or not row:
            raise ValueError("rows must be non-empty lists")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError("rows must have equal length")
    return [[matrix[r][c] for r in range(len(matrix))]
            for c in range(width)]
'''

_H9_CONTRACT = {
    "exports": [{
        "module": "gridpkg.matrix", "symbol": "transpose",
        "kind": "function", "signature": "transpose(matrix)",
        "parameters": {
            "matrix": "list of non-empty equal-length row lists (rows must be "
                      "lists, not tuples); empty list allowed"},
        "returns": "new list of new independent row lists transposed across "
                   "rows and columns; elements are reused shallowly (no deep "
                   "copy) and output rows never alias each other or the input",
        "raises": ["ValueError: non-list matrix, non-list/tuple/empty row, or ragged rows (message text not graded)"],
        "behavior": [
            "rejects non-list matrix, rows that are not non-empty list rows (tuples and strings rejected), and rows of unequal length with ValueError",
            "validates the matrix type first, then each row in order, raising ValueError on the first invalid row with no element deep-copying",
            "returns a new list of independent new row lists where output rows correspond to input columns",
            "performs a shallow copy of elements (nested element references are reused rather than deep-copied) and does not mutate the input",
            "returns an empty list [] for an empty input matrix and never reuses or aliases input rows or shares an output row object",
        ],
        "testability": "pure in-memory function",
    }],
    "testability": ["pure in-memory function; no I/O"],
}

_H9_INVARIANT = (
    "transpose(matrix) accepts a list of equal-length non-empty row lists "
    "(tuple rows are rejected), or an empty list returning []; it validates "
    "matrix type then each row in order and returns a new list of independent "
    "new row lists whose dimensions are swapped and whose rows are the "
    "original columns, performs a shallow copy of elements (reusing nested "
    "element references, no deep copy), does not mutate the input, and raises "
    "ValueError for a non-list matrix, non-list or empty rows, or ragged rows."
)

_H9_GOLD_TESTS = [{
    "name": "test_transpose_black_box",
    "kind": "property",
    "code": '''\
from gridpkg.matrix import transpose


def test_transpose_examples_and_immutability():
    assert transpose([]) == []
    assert transpose([[1]]) == [[1]]
    assert transpose([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]
    assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
    assert transpose([[1, 2], [3, 4], [5, 6]]) == [[1, 3, 5], [2, 4, 6]]
    matrix = [[1, 2, 3], [4, 5, 6]]
    snapshot = [list(row) for row in matrix]
    out = transpose(matrix)
    assert matrix == snapshot
    assert out is not matrix
    assert type(out) is list
    assert all(type(row) is list and row is not matrix[0] for row in out)
    out[0][0] = 99
    assert matrix == snapshot
    dup = [[1, 1], [2, 2]]
    dup_out = transpose(dup)
    assert dup_out == [[1, 2], [1, 2]]
    assert dup_out[0] is not dup_out[1]
    dup_out[0][0] = 99
    assert dup_out[1][0] == 1
    assert dup == [[1, 1], [2, 2]]
    cell = ["x"]
    nested = [[cell, cell]]
    nested_out = transpose(nested)
    assert nested_out == [[cell], [cell]]
    assert nested_out[0] is not nested_out[1]
    assert nested_out[0][0] is cell and nested_out[1][0] is cell


def test_transpose_validation():
    bad_values = (
        None, 5, "abc", (1, 2), (), ([1, 2], [3, 4]), {1: 2},
        [1, 2], [()], ["ab", "cd"], [[], []],
        [(1, 2), (3, 4)], [(1, 2), [3, 4]],
        [[1, 2], [3]], [[1], [2, 3]], [[1, "x"], [2]],
        ((1, 2), (3, 4)),
    )
    for bad in bad_values:
        try:
            transpose(bad)
            assert False, repr(bad)
        except ValueError:
            pass


def test_transpose_property_matrix():
    for rows, cols in ((1, 1), (1, 3), (2, 2), (3, 2), (2, 4)):
        source = [[r * 10 + c for c in range(cols)] for r in range(rows)]
        snapshot = [list(row) for row in source]
        out = transpose(source)
        assert type(out) is list
        assert all(type(row) is list for row in out)
        assert len(out) == cols
        assert all(len(row) == rows for row in out)
        assert out == [[source[r][c] for r in range(rows)]
                       for c in range(cols)]
        assert transpose(out) == source
        assert source == snapshot
        assert len({id(row) for row in out}) == len(out)
''',
}]

_H9_MUTATIONS = [
    {"description": "accept tuples as the outer matrix",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "if not isinstance(matrix, list):",
                "replace": "if not isinstance(matrix, (list, tuple)):"}]},
    {"description": "raise TypeError instead of ValueError for bad matrix",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": 'raise ValueError("matrix must be a list of lists")',
                "replace": 'raise TypeError("matrix must be a list of lists")'}]},
    {"description": "allow empty rows",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "if not isinstance(row, list) or not row:",
                "replace": "if not isinstance(row, list):"}]},
    {"description": "allow ragged rows",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "elif len(row) != width:",
                "replace": "elif False:"}]},
    {"description": "reject an empty outer matrix",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "    if not matrix:\n        return []",
                "replace": "    if not matrix:\n        raise ValueError(\"empty\")"}]},
    {"description": "mutate input rows in place while transposing",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "    return [[matrix[r][c] for r in range(len(matrix))]\n            for c in range(width)]",
                "replace": "    result = [[matrix[r][c] for r in range(len(matrix))]\n              for c in range(width)]\n    matrix.reverse()\n    return result"}]},
    {"description": "return tuple rows instead of list rows",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "    return [[matrix[r][c] for r in range(len(matrix))]\n            for c in range(width)]",
                "replace": "    return [tuple(matrix[r][c] for r in range(len(matrix)))\n            for c in range(width)]"}]},
    {"description": "return a copy of the input instead of the transpose",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "    return [[matrix[r][c] for r in range(len(matrix))]\n            for c in range(width)]",
                "replace": "    return [list(row) for row in matrix]"}]},
    {"description": "emit only the first output column",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "for c in range(width)]",
                "replace": "for c in range(1)]"}]},
    {"description": "accept string rows as sequences",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "if not isinstance(row, list) or not row:",
                "replace": "if not isinstance(row, (list, str)) or not row:"}]},
    {"description": "ignore the final input row",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "for r in range(len(matrix))",
                "replace": "for r in range(max(0, len(matrix) - 1))"}]},
    {"description": "accept tuple inner rows",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "if not isinstance(row, list) or not row:",
                "replace": "if not isinstance(row, (list, tuple)) or not row:"}]},
    {"description": "raise TypeError for invalid row records",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": 'raise ValueError("rows must be non-empty lists")',
                "replace": 'raise TypeError("rows must be non-empty lists")'}]},
    {"description": "raise TypeError for ragged rows",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": 'raise ValueError("rows must have equal length")',
                "replace": 'raise TypeError("rows must have equal length")'}]},
    {"description": "alias equal adjacent output rows to one list object",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": '''    return [[matrix[r][c] for r in range(len(matrix))]
            for c in range(width)]''',
                "replace": '''    result = [[matrix[r][c] for r in range(len(matrix))]
              for c in range(width)]
    for c in range(1, width):
        if result[c] == result[c - 1]:
            result[c] = result[c - 1]
    return result'''}]},
    {"description": "drop the first input row",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "for r in range(len(matrix))",
                "replace": "for r in range(1, len(matrix))"}]},
    {"description": "drop the first output column row",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "for c in range(width)]",
                "replace": "for c in range(1, width)]"}]},
    {"description": "drop the last output column row",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "for c in range(width)]",
                "replace": "for c in range(max(0, width - 1))]"}]},
    {"description": "return the input matrix object itself",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": '''    return [[matrix[r][c] for r in range(len(matrix))]
            for c in range(width)]''',
                "replace": "    return matrix"}]},
    {"description": "deep-copy elements instead of shallow element reuse",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": '''    return [[matrix[r][c] for r in range(len(matrix))]
            for c in range(width)]''',
                "replace": '''    return [[__import__("copy").deepcopy(matrix[r][c])
             for r in range(len(matrix))]
            for c in range(width)]'''}]},
    {"description": "assume a square matrix using row count as width",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": "width = len(row)",
                "replace": "width = len(matrix)"}]},
    {"description": "return a tuple of rows instead of an outer list",
     "edits": [{"path": "gridpkg/matrix.py",
                "find": '''    return [[matrix[r][c] for r in range(len(matrix))]
            for c in range(width)]''',
                "replace": '''    return tuple([matrix[r][c] for r in range(len(matrix))]
                 for c in range(width))'''}]},
]

# ---------------------------------------------------------------------------
# H10: Luhn checksum validation
# ---------------------------------------------------------------------------
_H10_VISIBLE = '''\
from checkpkg.luhn import luhn_valid


def test_luhn_probe():
    assert luhn_valid("0") is True
    assert luhn_valid("79927398713") is True
    assert luhn_valid("79927398710") is False
'''

_H10_SRC = '''\
"""Validate ASCII digit strings with the Luhn checksum."""


def luhn_valid(number):
    if not isinstance(number, str) or not number:
        raise ValueError("number must be a non-empty string")
    for ch in number:
        if ch < "0" or ch > "9":
            raise ValueError("number must contain only ASCII digits")
    total = 0
    for index, ch in enumerate(reversed(number)):
        digit = ord(ch) - ord("0")
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0
'''

_H10_CONTRACT = {
    "exports": [{
        "module": "checkpkg.luhn", "symbol": "luhn_valid",
        "kind": "function", "signature": "luhn_valid(number)",
        "parameters": {
            "number": "non-empty string of ASCII digits 0-9; leading zeros "
                      "are allowed, any length is allowed, and Unicode digits "
                      "are rejected"},
        "returns": "exact bool True when the Luhn checksum is valid, otherwise "
                   "False (always a bool, never an int or float)",
        "raises": ["ValueError: non-str, empty string, or non-ASCII-digit characters (message text not graded)"],
        "behavior": [
            "rejects non-str input, empty strings, and any non-ASCII-digit character including Unicode digits with ValueError",
            "allows leading zeros and imposes no maximum length",
            "walks digits right to left; doubles every second digit starting at index 1 and subtracts 9 when the doubled value exceeds 9",
            "sums the processed digits and returns an exact bool True iff the total is a multiple of 10, otherwise False",
        ],
        "testability": "pure in-memory function",
    }],
    "testability": ["pure in-memory function; no I/O"],
}

_H10_INVARIANT = (
    "luhn_valid(number) requires a non-empty str containing only ASCII digits "
    "0-9 (leading zeros are allowed, no maximum length is imposed, and "
    "Unicode digit characters are rejected) and otherwise raises ValueError; "
    "it sums digits from right to left, doubling every second digit (index 1, "
    "3, ...) and subtracting 9 when the doubled value exceeds 9, then returns "
    "an exact bool True when the total is a multiple of 10 (total % 10 == 0) "
    "and False otherwise."
)

_H10_GOLD_TESTS = [{
    "name": "test_luhn_black_box",
    "kind": "property",
    "code": '''\
from checkpkg.luhn import luhn_valid


def _reference(number):
    total = 0
    for idx, ch in enumerate(reversed(number)):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d >= 10:
                d -= 9
        total += d
    return total % 10 == 0


def test_luhn_examples():
    for value in ("0", "79927398713", "18", "26", "00", "0000000000",
                  "59", "1234567812345670"):
        assert luhn_valid(value) is _reference(value), value
    assert luhn_valid("79927398713") is True
    assert luhn_valid("79927398710") is False
    assert luhn_valid("0") is True
    assert luhn_valid("18") is True
    assert luhn_valid("26") is True
    assert luhn_valid("00") is True
    assert luhn_valid("0000000000") is True
    assert luhn_valid("59") is True
    assert luhn_valid("1234567812345670") is True
    assert luhn_valid("5") is False
    assert luhn_valid("1234567812345678") is False
    assert type(luhn_valid("79927398713")) is bool
    assert type(luhn_valid("79927398710")) is bool
    assert type(luhn_valid("0")) is bool
    assert type(luhn_valid("5")) is bool


def test_luhn_validation():
    for bad in (None, 123, 0, 1.5, True, "", "12a", " 12", "12 ", "-12",
                "١٢", "１２", "٣٤", "12.3", ["59"], {"1": 2},
                chr(9) + "12", "12" + chr(10)):
        try:
            luhn_valid(bad)
            assert False, repr(bad)
        except ValueError:
            pass


def test_luhn_property_matrix():
    for n in range(5):
        for i in range(10 ** n):
            digits = f"{i:0{n}d}" if n else "0"
            assert luhn_valid(digits) is _reference(digits), digits
            assert type(luhn_valid(digits)) is bool, digits
''',
}]

_H10_MUTATIONS = [
    {"description": "accept empty string as valid",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "if not isinstance(number, str) or not number:",
                "replace": "if not isinstance(number, str):"}]},
    {"description": "skip non-ASCII digit validation",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": '''    for ch in number:
        if ch < "0" or ch > "9":
            raise ValueError("number must contain only ASCII digits")''',
                "replace": "    pass"}]},
    {"description": "raise TypeError instead of ValueError for empty input",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": 'raise ValueError("number must be a non-empty string")',
                "replace": 'raise TypeError("number must be a non-empty string")'}]},
    {"description": "double every digit instead of every second digit",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "if index % 2 == 1:",
                "replace": "if True:"}]},
    {"description": "double even indices instead of odd indices",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "if index % 2 == 1:",
                "replace": "if index % 2 == 0:"}]},
    {"description": "never double any digit",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "if index % 2 == 1:",
                "replace": "if False:"}]},
    {"description": "do not subtract 9 from doubled digits above 9",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "                digit -= 9",
                "replace": "                pass"}]},
    {"description": "invert the checksum verdict",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "return total % 10 == 0",
                "replace": "return total % 10 != 0"}]},
    {"description": "accept one non-digit character",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": 'if ch < "0" or ch > "9":',
                "replace": "if False:"}]},
    {"description": "off-by-one digit conversion",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": 'digit = ord(ch) - ord("0")',
                "replace": 'digit = ord(ch) - ord("1")'}]},
    {"description": "skip the rightmost digit from the sum",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "for index, ch in enumerate(reversed(number)):",
                "replace": "for index, ch in enumerate(reversed(number[:-1])):"}]},
    {"description": "drop isinstance(str) guard while keeping non-empty check",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "if not isinstance(number, str) or not number:",
                "replace": "if not number:"}]},
    {"description": "accept Unicode digits via str.isdigit()",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": 'if ch < "0" or ch > "9":',
                "replace": "if not ch.isdigit():"}]},
    {"description": "accept Unicode digits via isdigit() and int() parsing",
     "edits": [
         {"path": "checkpkg/luhn.py",
          "find": 'if ch < "0" or ch > "9":',
          "replace": "if not ch.isdigit():"},
         {"path": "checkpkg/luhn.py",
          "find": 'digit = ord(ch) - ord("0")',
          "replace": "digit = int(ch)"}]},
    {"description": "raise TypeError for non-ASCII digit characters",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": 'raise ValueError("number must contain only ASCII digits")',
                "replace": 'raise TypeError("number must contain only ASCII digits")'}]},
    {"description": "subtract 9 only when doubled digit exceeds 10",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "if digit > 9:",
                "replace": "if digit > 10:"}]},
    {"description": "always subtract 9 from doubled digits",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "if digit > 9:",
                "replace": "if True:"}]},
    {"description": "return truthy/falsy ints instead of exact bools",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "return total % 10 == 0",
                "replace": "return 1 if total % 10 == 0 else 0"}]},
    {"description": "return raw remainder instead of bool verdict",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "return total % 10 == 0",
                "replace": "return total % 10"}]},
    {"description": "reject multi-digit leading-zero input",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": '''    total = 0
    for index, ch in enumerate(reversed(number)):''',
                "replace": '''    if len(number) > 1 and number.startswith("0"):
        raise ValueError("leading zeros are not allowed")
    total = 0
    for index, ch in enumerate(reversed(number)):'''}]},
    {"description": "strip surrounding whitespace before digit validation",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": '''    for ch in number:
        if ch < "0" or ch > "9":''',
                "replace": '''    number = number.strip()
    for ch in number:
        if ch < "0" or ch > "9":'''}]},
    {"description": "treat any single-digit input as valid",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": '''    total = 0
    for index, ch in enumerate(reversed(number)):''',
                "replace": '''    if len(number) == 1:
        return True
    total = 0
    for index, ch in enumerate(reversed(number)):'''}]},
    {"description": "skip the leftmost digit from the sum",
     "edits": [{"path": "checkpkg/luhn.py",
                "find": "for index, ch in enumerate(reversed(number)):",
                "replace": "for index, ch in enumerate(reversed(number[1:])):"}]},
]

# ---------------------------------------------------------------------------
# H11: split items evenly into ordered groups
# ---------------------------------------------------------------------------
_H11_VISIBLE = '''\
from batchpkg.partition import split_evenly


def test_split_evenly_probe():
    assert split_evenly([1, 2, 3, 4, 5], 2) == [[1, 2, 3], [4, 5]]
    assert split_evenly([], 3) == [[], [], []]
'''

_H11_SRC = '''\
"""Split a sequence evenly into ordered groups."""


def split_evenly(items, groups):
    if not isinstance(items, (list, tuple)):
        raise ValueError("items must be a list or tuple")
    if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:
        raise ValueError("groups must be an int >= 1")
    n = len(items)
    base, extra = divmod(n, groups)
    out = []
    pos = 0
    for g in range(groups):
        size = base + (1 if g < extra else 0)
        out.append(list(items[pos:pos + size]))
        pos += size
    return out
'''

_H11_CONTRACT = {
    "exports": [{
        "module": "batchpkg.partition", "symbol": "split_evenly",
        "kind": "function", "signature": "split_evenly(items, groups)",
        "parameters": {
            "items": "list or tuple of items to partition; validated before groups",
            "groups": "number of groups; int (not bool) >= 1 with no upper bound; "
                      "may exceed len(items)"},
        "returns": "outer list (not tuple) of exactly groups new independent "
                   "lists in original item order; copies are shallow (item "
                   "references reused, no deep copy)",
        "raises": ["ValueError: non-list/tuple items or groups not int >= 1 (bool rejected) (message text not graded)"],
        "behavior": [
            "validates items type before groups; rejects non-list/tuple items and groups that are not ints >= 1 (bools rejected) with ValueError",
            "groups has no upper bound; exactly groups new independent lists are returned and empty groups are distinct list objects",
            "returns an outer list (never a tuple) with item order preserved, giving the first len(items) % groups lists one extra item",
            "copies are shallow (nested item references are reused, never deep-copied), does not mutate the input, and never aliases input or output group lists",
            "returns groups new empty lists when items is empty, and trailing empty lists when groups exceeds len(items)",
        ],
        "testability": "pure in-memory function",
    }],
    "testability": ["pure in-memory function; no I/O"],
}

_H11_INVARIANT = (
    "split_evenly(items, groups) validates items (must be a list or tuple), "
    "then groups (an int, not bool, >= 1 with no upper bound), otherwise "
    "raises ValueError; it returns an outer list of exactly groups new "
    "independent shallow lists preserving original order, distributing "
    "len(items) // groups to each with the first len(items) % groups lists "
    "receiving one extra item, reusing item references without deep copying, "
    "does not mutate items, and returns distinct empty lists when items is "
    "empty or groups exceeds len(items)."
)

_H11_GOLD_TESTS = [{
    "name": "test_split_evenly_black_box",
    "kind": "property",
    "code": '''\
from batchpkg.partition import split_evenly


def _reference(items, groups):
    q, r = divmod(len(items), groups)
    out = []
    pos = 0
    for g in range(groups):
        size = q + (1 if g < r else 0)
        out.append(list(items[pos:pos + size]))
        pos += size
    return out


def test_split_evenly_examples_and_immutability():
    assert split_evenly([], 1) == [[]]
    assert split_evenly([], 3) == [[], [], []]
    assert split_evenly([1, 2, 3, 4, 5], 2) == [[1, 2, 3], [4, 5]]
    assert split_evenly([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]
    assert split_evenly([1, 2, 3, 4, 5, 6], 3) == [[1, 2], [3, 4], [5, 6]]
    assert split_evenly([1, 2, 3], 5) == [[1], [2], [3], [], []]
    assert split_evenly((1, 2, 3, 4), 2) == [[1, 2], [3, 4]]
    source = [1, 2, 3, 4, 5]
    snapshot = list(source)
    out = split_evenly(source, 3)
    assert source == snapshot
    assert out == [[1, 2], [3, 4], [5]]
    assert type(out) is list
    assert all(type(row) is list for row in out)
    assert len({id(row) for row in out}) == len(out)
    out[0].append(99)
    assert source == snapshot
    marker = ["m"]
    nested = [marker, marker]
    shallow = split_evenly(nested, 2)
    assert shallow == [[marker], [marker]]
    assert shallow[0][0] is marker and shallow[1][0] is marker
    assert shallow[0] is not shallow[1]


def test_split_evenly_validation():
    bad = (
        (None, 2), ("abc", 2), (5, 2), ({1: 2}, 2), ([1], 0), ([1], -1),
        ([1], -5), ([1], True), ([1], False), ([1], 2.0), ([1], "2"),
        ([1], None),
    )
    for items, groups in bad:
        try:
            split_evenly(items, groups)
            assert False, (items, groups)
        except ValueError:
            pass


def test_split_evenly_property_matrix():
    for n in range(9):
        items = list(range(n))
        for groups in range(1, 6):
            got = split_evenly(items, groups)
            assert got == _reference(items, groups), (n, groups)
            assert type(got) is list
            assert all(type(row) is list for row in got)
            assert len({id(row) for row in got}) == len(got)
            assert len(got) == groups
            assert [x for row in got for x in row] == items
            sizes = [len(row) for row in got]
            assert max(sizes) - min(sizes) <= 1
''',
}]

_H11_MUTATIONS = [
    {"description": "accept string items",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "if not isinstance(items, (list, tuple)):",
                "replace": "if not isinstance(items, (list, tuple, str)):"}]},
    {"description": "accept bool groups as ints",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:",
                "replace": "if not isinstance(groups, int) or groups < 1:"}]},
    {"description": "allow zero groups",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "or groups < 1:",
                "replace": "or groups < 0:"}]},
    {"description": "give extra items to last groups instead of first",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "size = base + (1 if g < extra else 0)",
                "replace": "size = base + (1 if g >= groups - extra else 0)"}]},
    {"description": "ignore remainder items",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "size = base + (1 if g < extra else 0)",
                "replace": "size = base"}]},
    {"description": "return fewer groups",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "for g in range(groups):",
                "replace": "for g in range(max(1, groups - 1)):"}]},
    {"description": "mutate input list by reversing it",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "    return out",
                "replace": '''    if isinstance(items, list):
        items.reverse()
    return out'''}]},
    {"description": "return tuples instead of list group records",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "out.append(list(items[pos:pos + size]))",
                "replace": "out.append(tuple(items[pos:pos + size]))"}]},
    {"description": "sort each group instead of preserving order",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "out.append(list(items[pos:pos + size]))",
                "replace": "out.append(sorted(items[pos:pos + size], reverse=True))"}]},
    {"description": "advance position by size minus one",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "        pos += size",
                "replace": "        pos += max(0, size - 1)"}]},
    {"description": "drop the final item",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "    n = len(items)",
                "replace": '''    items = items[:-1] if items else items
    n = len(items)'''}]},
    {"description": "raise TypeError for invalid items records",
     "edits": [{"path": "batchpkg/partition.py",
                "find": 'raise ValueError("items must be a list or tuple")',
                "replace": 'raise TypeError("items must be a list or tuple")'}]},
    {"description": "raise TypeError for invalid groups records",
     "edits": [{"path": "batchpkg/partition.py",
                "find": 'raise ValueError("groups must be an int >= 1")',
                "replace": 'raise TypeError("groups must be an int >= 1")'}]},
    {"description": "allow zero and negative groups",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:",
                "replace": "if isinstance(groups, bool) or not isinstance(groups, int):"}]},
    {"description": "swap divmod quotient and remainder assignments",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "base, extra = divmod(n, groups)",
                "replace": "extra, base = divmod(n, groups)"}]},
    {"description": "cap emitted group count at len(items)",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "for g in range(groups):",
                "replace": "for g in range(min(groups, n)):"}]},
    {"description": "return outer tuple instead of list of groups",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "    return out",
                "replace": "    return tuple(out)"}]},
    {"description": "give an extra item when the remainder is zero",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "size = base + (1 if g < extra else 0)",
                "replace": "size = base + (1 if g < max(extra, 1) else 0)"}]},
    {"description": "shorten the last group when remainder is zero",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "size = base + (1 if g < extra else 0)",
                "replace": "size = base + (1 if g < extra else 0) - (1 if extra == 0 and g == groups - 1 else 0)"}]},
    {"description": "deep-copy item elements instead of shallow reuse",
     "edits": [{"path": "batchpkg/partition.py",
                "find": "out.append(list(items[pos:pos + size]))",
                "replace": 'out.append(list(__import__("copy").deepcopy(items[pos:pos + size])))'}]},
]

# ---------------------------------------------------------------------------
# H12: Levenshtein edit distance
# ---------------------------------------------------------------------------
_H12_VISIBLE = '''\
from diffpkg.edit import edit_distance


def test_edit_distance_probe():
    assert edit_distance("", "") == 0
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("kitten", "sitting") == 3
'''

_H12_SRC = '''\
"""Levenshtein edit distance between two strings."""


def edit_distance(a, b):
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError("a and b must be strings")
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + cost))
        prev = cur
    return prev[-1]
'''

_H12_CONTRACT = {
    "exports": [{
        "module": "diffpkg.edit", "symbol": "edit_distance",
        "kind": "function", "signature": "edit_distance(a, b)",
        "parameters": {
            "a": "first input string; must be a str (str subclasses accepted)",
            "b": "second input string; must be a str (str subclasses accepted)"},
        "returns": "exact built-in int (never bool or float) minimum number of "
                   "single-character insertions, deletions, and substitutions; "
                   "substitution cost is 1 and adjacent transposition cost is 2",
        "raises": ["ValueError: when either argument is not a str (message text not graded)"],
        "behavior": [
            "validates both a and b, rejecting either non-str argument with ValueError",
            "operates on Unicode code points of a and b (Python str characters), not grapheme clusters",
            "returns the minimum number of single-character insertions, deletions, and substitutions changing a into b",
            "returns an exact int (not bool or float); substitutions cost 1 and an adjacent transposition is not one operation, so it costs 2",
            "returns 0 for identical strings and the length of the other string when one is empty; distance is symmetric",
        ],
        "testability": "pure in-memory function",
    }],
    "testability": ["pure in-memory function; no I/O"],
}

_H12_INVARIANT = (
    "edit_distance(a, b) requires both a and b to be strings, validates both "
    "arguments, and otherwise raises ValueError; it operates on Unicode code "
    "points and returns as an exact int (never bool) the minimum number of "
    "single-character insertions, deletions and substitutions needed to "
    "transform a into b, with substitution cost 1 and adjacent transposition "
    "costing 2; it gives 0 for identical strings, the length of the non-empty "
    "string when the other is empty, and symmetric distance(a, b) == "
    "distance(b, a)."
)

_H12_GOLD_TESTS = [{
    "name": "test_edit_distance_black_box",
    "kind": "property",
    "code": '''\
import itertools

from diffpkg.edit import edit_distance


def _reference(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def test_edit_distance_examples():
    assert edit_distance("", "") == 0
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("flaw", "lawn") == 2
    assert edit_distance("a", "b") == 1
    assert edit_distance("ab", "ba") == 2
    assert edit_distance("abc", "acb") == 2
    assert edit_distance("abc", "yabd") == 2
    assert edit_distance("b", "a") == 1
    assert edit_distance("z", "a") == 1
    assert edit_distance("abc", "ab") == 1
    assert edit_distance("ab", "abc") == 1
    assert edit_distance("abc", "abcdef") == 3
    assert edit_distance("abcdef", "abc") == 3
    assert edit_distance("aaaa", "a") == 3
    assert edit_distance("a", "aaaa") == 3
    assert edit_distance("abc", "cab") == 2
    assert edit_distance("cab", "abc") == 2
    assert edit_distance("éé", "é") == 1
    assert edit_distance("😀😀", "😀") == 1
    assert edit_distance("e" + chr(0x301), "é") == 2
    for value in (edit_distance("", ""), edit_distance("a", "b"),
                  edit_distance("ab", "ba"),
                  edit_distance("kitten", "sitting")):
        assert type(value) is int


def test_edit_distance_validation():
    for bad in ((None, "a"), ("a", None), (5, "a"), ("a", 5), (True, ""),
                ("", []), (b"a", "a"), ({}, "a"), ("a", b"b"), ([], "a")):
        try:
            edit_distance(*bad)
            assert False, bad
        except ValueError:
            pass


def test_edit_distance_property_matrix():
    alphabet = "ab"
    words = []
    for n in range(4):
        for chars in itertools.product(alphabet, repeat=n):
            words.append("".join(chars))
    for a in words:
        for b in words:
            got = edit_distance(a, b)
            assert got == _reference(a, b), (a, b)
            assert got == edit_distance(b, a), (a, b)
            assert isinstance(got, int)
            assert type(got) is int
''',
}]

_H12_MUTATIONS = [
    {"description": "accept non-str arguments",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "if not isinstance(a, str) or not isinstance(b, str):",
                "replace": "if False:"}]},
    {"description": "raise TypeError instead of ValueError for bad types",
     "edits": [{"path": "diffpkg/edit.py",
                "find": 'raise ValueError("a and b must be strings")',
                "replace": 'raise TypeError("a and b must be strings")'}]},
    {"description": "charge substitution even for equal characters",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "cost = 0 if ca == cb else 1",
                "replace": "cost = 1"}]},
    {"description": "make deletion free",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "min(prev[j] + 1, cur[j - 1] + 1,",
                "replace": "min(prev[j], cur[j - 1] + 1,"}]},
    {"description": "make insertion free",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "min(prev[j] + 1, cur[j - 1] + 1,",
                "replace": "min(prev[j] + 1, cur[j - 1],"}]},
    {"description": "initialize first row with wrong range",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "prev = list(range(len(b) + 1))",
                "replace": "prev = list(range(len(b)))"}]},
    {"description": "initialize each row with zero instead of row index",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "cur = [i]",
                "replace": "cur = [0]"}]},
    {"description": "return the first accumulated row value",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "    return prev[-1]",
                "replace": "    return prev[0]"}]},
    {"description": "add one to every distance",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "    return prev[-1]",
                "replace": "    return prev[-1] + 1"}]},
    {"description": "ignore the last character of a",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "for i, ca in enumerate(a, 1):",
                "replace": "for i, ca in enumerate(a[:-1], 1):"}]},
    {"description": "skip the final target column",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "for j, cb in enumerate(b, 1):",
                "replace": "for j, cb in enumerate(b[:-1], 1):"}]},
    {"description": "accept non-str b while validating only a",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "if not isinstance(a, str) or not isinstance(b, str):",
                "replace": "if not isinstance(a, str):"}]},
    {"description": "accept non-str a while validating only b",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "if not isinstance(a, str) or not isinstance(b, str):",
                "replace": "if not isinstance(b, str):"}]},
    {"description": "charge 2 for substitution",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "cost = 0 if ca == cb else 1",
                "replace": "cost = 0 if ca == cb else 2"}]},
    {"description": "allow adjacent transposition at unit cost (Damerau)",
     "edits": [{"path": "diffpkg/edit.py",
                "find": '''    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + cost))
        prev = cur
    return prev[-1]''',
                "replace": '''    rows = [list(range(len(b) + 1))]
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            value = min(rows[-1][j] + 1, cur[j - 1] + 1,
                        rows[-1][j - 1] + cost)
            if (i > 1 and j > 1 and ca == b[j - 2]
                    and a[i - 2] == cb):
                value = min(value, rows[-2][j - 2] + 1)
            cur.append(value)
        rows.append(cur)
    return rows[-1][-1]'''}]},
    {"description": "charge 2 for deletions (asymmetric deletion-dominant)",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "min(prev[j] + 1, cur[j - 1] + 1,",
                "replace": "min(prev[j] + 2, cur[j - 1] + 1,"}]},
    {"description": "charge 2 for insertions (asymmetric insertion-dominant)",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "min(prev[j] + 1, cur[j - 1] + 1,",
                "replace": "min(prev[j] + 1, cur[j - 1] + 2,"}]},
    {"description": "return a float instead of an exact int",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "    return prev[-1]",
                "replace": "    return float(prev[-1])"}]},
    {"description": "return bool for distances 0 and 1",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "    return prev[-1]",
                "replace": "    return bool(prev[-1]) if prev[-1] < 2 else prev[-1]"}]},
    {"description": "never advance the previous DP row",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "        prev = cur",
                "replace": "        prev = prev"}]},
    {"description": "use wrong diagonal cell in DP recurrence",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "prev[j - 1] + cost))",
                "replace": "prev[j] + cost))"}]},
    {"description": "omit deletion term from DP recurrence",
     "edits": [{"path": "diffpkg/edit.py",
                "find": '''            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + cost))''',
                "replace": '''            cur.append(min(cur[j - 1] + 1,
                           prev[j - 1] + cost))'''}]},
    {"description": "omit insertion term from DP recurrence",
     "edits": [{"path": "diffpkg/edit.py",
                "find": '''            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + cost))''',
                "replace": '''            cur.append(min(prev[j] + 1,
                           prev[j - 1] + cost))'''}]},
    {"description": "ignore the first character of a",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "    prev = list(range(len(b) + 1))",
                "replace": '''    a = a[1:]
    prev = list(range(len(b) + 1))'''}]},
    {"description": "ignore the first character of b",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "    prev = list(range(len(b) + 1))",
                "replace": '''    b = b[1:]
    prev = list(range(len(b) + 1))'''}]},
    {"description": "make substitution free",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "cost = 0 if ca == cb else 1",
                "replace": "cost = 0"}]},
    {"description": "charge asymmetric 2 for reverse-order substitutions",
     "edits": [{"path": "diffpkg/edit.py",
                "find": "cost = 0 if ca == cb else 1",
                "replace": "cost = 0 if ca == cb else (1 if ca < cb else 2)"}]},
]

EXTRA_CASES = [
    {
        "id": "H8_run_length_encode",
        "title": "Run-length encoding into ordered run tuples",
        "expected_autonomous_status": "satisfied",
        "package": "codepkg",
        "rel": "codepkg/rle.py",
        "target": "codepkg.rle:encode_runs",
        "required_files": ["codepkg/rle.py"],
        "spec": [
            "Create codepkg/rle.py exposing function encode_runs(text).",
            "text must be a str (str subclasses accepted); any non-str such as bytes raises ValueError, and error message text is not graded.",
            "Operate on Unicode code points of text (not grapheme clusters), preserving case and all whitespace characters exactly; return a list of new (character, count) tuples, one tuple for each maximal consecutive run of equal code points in first-seen order, with each count an exact int and no maximum length imposed.",
            "An empty string returns [] (an empty list, not a tuple); runs are never sorted or merged across non-adjacent occurrences, and repeating each character by its count and joining in order reconstructs the original text.",
        ],
        "visible_tests": [{"rel": "tests/test_visible_h8_rle.py",
                           "code": _H8_VISIBLE}],
        "gold_files": {"codepkg/__init__.py": "",
                       "codepkg/rle.py": _H8_SRC},
        "gold_contract": _H8_CONTRACT,
        "reference_invariants": [{
            "id": "H8-I1", "statement": _H8_INVARIANT,
            "target": "codepkg.rle:encode_runs",
            "contract_refs": ["encode_runs"],
            "covers": ["encode_runs", "ValueError"],
            "oracle": "relation"}],
        "gold_tests": _H8_GOLD_TESTS,
        "gold_mutations": _H8_MUTATIONS,
        "clauses": _clauses(
            ("validation", [["text"], ["valueerror"],
                            ["str", "string", "non-str"]]),
            ("encoding", [["tuple", "tuples", "pair", "pairs"],
                          ["character", "char", "characters"],
                          ["count", "counts", "run length", "consecutive"],
                          ["order", "ordered", "first-seen", "sequence",
                           "preserve"]]),
            ("empty", [["empty"], ["[]", "empty list"]]),
        ),
        "obligation_domains": {
            "validation": "invalid_input",
            "encoding": "transformation",
            "empty": "boundary_condition",
        },
        "obligation_facts": {
            "validation": [
                {"op": "export_present", "module": "codepkg.rle",
                 "symbol": "encode_runs"},
                {"op": "raises_includes", "module": "codepkg.rle",
                 "symbol": "encode_runs", "exception": "ValueError"},
                {"op": "signature_matches", "module": "codepkg.rle",
                 "symbol": "encode_runs",
                 "signature": "encode_runs(text)"},
            ],
        },
    },
    {
        "id": "H9_transpose_matrix",
        "title": "Rectangular matrix transpose with validation",
        "expected_autonomous_status": "satisfied",
        "package": "gridpkg",
        "rel": "gridpkg/matrix.py",
        "target": "gridpkg.matrix:transpose",
        "required_files": ["gridpkg/matrix.py"],
        "spec": [
            "Create gridpkg/matrix.py exposing function transpose(matrix).",
            "matrix must be a list; an empty list returns []. Each row must be a non-empty list (tuple and string rows are rejected), all rows must have equal length, and otherwise raise ValueError; validation checks matrix type first then each row in order, and error message text is not graded.",
            "Return a new list (never a tuple) of new independent row lists whose rows are the input columns in order, so the output has len(matrix[0]) rows each of length len(matrix); output row lists never alias each other or input rows.",
            "Input rows and elements are not mutated; the copy is shallow, so element references are reused rather than deep-copied, and mutating one output row never affects another output row or the input.",
        ],
        "visible_tests": [{"rel": "tests/test_visible_h9_transpose.py",
                           "code": _H9_VISIBLE}],
        "gold_files": {"gridpkg/__init__.py": "",
                       "gridpkg/matrix.py": _H9_SRC},
        "gold_contract": _H9_CONTRACT,
        "reference_invariants": [{
            "id": "H9-I1", "statement": _H9_INVARIANT,
            "target": "gridpkg.matrix:transpose",
            "contract_refs": ["transpose"],
            "covers": ["transpose", "ValueError"],
            "oracle": "relation"}],
        "gold_tests": _H9_GOLD_TESTS,
        "gold_mutations": _H9_MUTATIONS,
        "clauses": _clauses(
            ("validation", [["matrix"], ["valueerror"],
                            ["list", "lists"],
                            ["equal length", "equal-length", "same length",
                             "rectangular", "ragged"]]),
            ("transpose", [["transpose", "transposed", "transposition"],
                           ["row", "rows"], ["column", "columns"],
                           ["new", "fresh", "copy", "not mutate",
                            "does not mutate", "unchanged"]]),
            ("empty", [["empty"], ["[]", "empty list"]]),
        ),
        "obligation_domains": {
            "validation": "invalid_input",
            "transpose": "transformation",
            "empty": "boundary_condition",
        },
        "obligation_facts": {
            "validation": [
                {"op": "export_present", "module": "gridpkg.matrix",
                 "symbol": "transpose"},
                {"op": "raises_includes", "module": "gridpkg.matrix",
                 "symbol": "transpose", "exception": "ValueError"},
                {"op": "signature_matches", "module": "gridpkg.matrix",
                 "symbol": "transpose",
                 "signature": "transpose(matrix)"},
            ],
        },
    },
    {
        "id": "H10_luhn_valid",
        "title": "Luhn checksum validation over ASCII digit strings",
        "expected_autonomous_status": "satisfied",
        "package": "checkpkg",
        "rel": "checkpkg/luhn.py",
        "target": "checkpkg.luhn:luhn_valid",
        "required_files": ["checkpkg/luhn.py"],
        "spec": [
            "Create checkpkg/luhn.py exposing function luhn_valid(number).",
            "number must be a non-empty str containing only ASCII digits 0-9, otherwise raise ValueError; leading zeros are allowed, there is no maximum length, Unicode digit characters are rejected, and error message text is not graded.",
            "Process digits from right to left starting at index 0; for every second digit (odd index 1, 3, ...) double it and subtract 9 when the result exceeds 9.",
            "Sum the processed digits and return an exact bool True when the sum is a multiple of 10, otherwise return the exact bool False (never an int or float).",
        ],
        "visible_tests": [{"rel": "tests/test_visible_h10_luhn.py",
                           "code": _H10_VISIBLE}],
        "gold_files": {"checkpkg/__init__.py": "",
                       "checkpkg/luhn.py": _H10_SRC},
        "gold_contract": _H10_CONTRACT,
        "reference_invariants": [{
            "id": "H10-I1", "statement": _H10_INVARIANT,
            "target": "checkpkg.luhn:luhn_valid",
            "contract_refs": ["luhn_valid"],
            "covers": ["luhn_valid", "ValueError"],
            "oracle": "relation"}],
        "gold_tests": _H10_GOLD_TESTS,
        "gold_mutations": _H10_MUTATIONS,
        "clauses": _clauses(
            ("validation", [["number"], ["valueerror"],
                            ["str", "string", "digits", "ascii", "non-digit",
                             "non-str"]]),
            ("algorithm", [["double", "doubles", "doubled", "doubling"],
                           ["second digit", "every second", "alternate",
                            "odd index", "odd indices"],
                           ["subtract 9", "subtracts 9", "subtracting 9",
                            "minus 9", "- 9", "over 9", "exceeds 9",
                            "digit sum"],
                           ["multiple of 10", "mod 10", "% 10", "modulo 10"]]),
            ("return_bool", [["true"], ["false"]]),
        ),
        "obligation_domains": {
            "validation": "invalid_input",
            "algorithm": "computation",
            "return_bool": "return_contract",
        },
        "obligation_facts": {
            "validation": [
                {"op": "export_present", "module": "checkpkg.luhn",
                 "symbol": "luhn_valid"},
                {"op": "raises_includes", "module": "checkpkg.luhn",
                 "symbol": "luhn_valid", "exception": "ValueError"},
                {"op": "signature_matches", "module": "checkpkg.luhn",
                 "symbol": "luhn_valid",
                 "signature": "luhn_valid(number)"},
            ],
        },
    },
    {
        "id": "H11_split_evenly",
        "title": "Even ordered partition of a sequence into groups",
        "expected_autonomous_status": "satisfied",
        "package": "batchpkg",
        "rel": "batchpkg/partition.py",
        "target": "batchpkg.partition:split_evenly",
        "required_files": ["batchpkg/partition.py"],
        "spec": [
            "Create batchpkg/partition.py exposing function split_evenly(items, groups).",
            "items must be a list or tuple and groups must be an int (not bool) >= 1, otherwise raise ValueError; items is validated before groups, groups has no upper bound, and error message text is not graded.",
            "Return an outer list (never a tuple) of exactly groups new independent lists preserving original item order; each list gets len(items) // groups items and the first len(items) % groups lists get one extra item, and group copies are shallow (item references reused, no deep copy).",
            "The input sequence is not mutated and no group aliases the input or another group; empty items or groups greater than len(items) yield distinct empty lists for unfilled groups.",
        ],
        "visible_tests": [{"rel": "tests/test_visible_h11_partition.py",
                           "code": _H11_VISIBLE}],
        "gold_files": {"batchpkg/__init__.py": "",
                       "batchpkg/partition.py": _H11_SRC},
        "gold_contract": _H11_CONTRACT,
        "reference_invariants": [{
            "id": "H11-I1", "statement": _H11_INVARIANT,
            "target": "batchpkg.partition:split_evenly",
            "contract_refs": ["split_evenly"],
            "covers": ["split_evenly", "ValueError"],
            "oracle": "relation"}],
        "gold_tests": _H11_GOLD_TESTS,
        "gold_mutations": _H11_MUTATIONS,
        "clauses": _clauses(
            ("validation", [["items"], ["groups"], ["valueerror"],
                            ["bool", "bools"],
                            ["int", "ints", "integer", "integers"]]),
            ("partition", [["split", "split_evenly", "partition",
                            "partitioned"],
                           ["groups", "lists", "groups"],
                           ["first", "remainder", "extra", "extra item",
                            "len(items) % groups", "one extra"],
                           ["order", "ordered", "preserve",
                            "original order"]]),
            ("immutability", [["not mutate", "does not mutate",
                               "without mutating", "never mutates",
                               "new lists", "unchanged",
                               "input sequence is not mutated"]]),
            ("edge", [["empty"], ["groups greater", "exceeds len",
                                   "greater than len", "more groups than items",
                                   "unfilled", "empty lists"]]),
        ),
        "obligation_domains": {
            "validation": "invalid_input",
            "partition": "transformation",
            "immutability": "state_transition",
            "edge": "boundary_condition",
        },
        "obligation_facts": {
            "validation": [
                {"op": "export_present", "module": "batchpkg.partition",
                 "symbol": "split_evenly"},
                {"op": "raises_includes", "module": "batchpkg.partition",
                 "symbol": "split_evenly", "exception": "ValueError"},
                {"op": "signature_matches", "module": "batchpkg.partition",
                 "symbol": "split_evenly",
                 "signature": "split_evenly(items, groups)"},
            ],
        },
    },
    {
        "id": "H12_edit_distance",
        "title": "Levenshtein edit distance between strings",
        "expected_autonomous_status": "satisfied",
        "package": "diffpkg",
        "rel": "diffpkg/edit.py",
        "target": "diffpkg.edit:edit_distance",
        "required_files": ["diffpkg/edit.py"],
        "spec": [
            "Create diffpkg/edit.py exposing function edit_distance(a, b).",
            "a and b must both be str (str subclasses accepted), otherwise raise ValueError; both arguments are validated and error message text is not graded.",
            "Operate on Unicode code points (not grapheme clusters) and return as an exact built-in int (never bool or float) the minimum number of single-character insertions, deletions, or substitutions required to transform a into b; substitution costs 1, and an adjacent transposition is not a single operation so it costs 2.",
            "Identical strings return 0, comparing an empty string with a non-empty string returns the other length, and the distance is symmetric: distance(a, b) == distance(b, a).",
        ],
        "visible_tests": [{"rel": "tests/test_visible_h12_edit.py",
                           "code": _H12_VISIBLE}],
        "gold_files": {"diffpkg/__init__.py": "",
                       "diffpkg/edit.py": _H12_SRC},
        "gold_contract": _H12_CONTRACT,
        "reference_invariants": [{
            "id": "H12-I1", "statement": _H12_INVARIANT,
            "target": "diffpkg.edit:edit_distance",
            "contract_refs": ["edit_distance"],
            "covers": ["edit_distance", "ValueError"],
            "oracle": "relation"}],
        "gold_tests": _H12_GOLD_TESTS,
        "gold_mutations": _H12_MUTATIONS,
        "clauses": _clauses(
            ("validation", [["str", "string", "strings"],
                            ["valueerror"]]),
            ("distance_ops", [["insert", "insertion", "insertions"],
                              ["delete", "deletion", "deletions"],
                              ["substitute", "substitution",
                               "substitutions", "replace", "replacement",
                               "replacements"]]),
            ("minimum_property", [["minimum", "minimal", "shortest",
                                   "fewest"],
                                  ["int", "integer"]]),
            ("edge_properties", [["identical", "equal", "same"],
                                 ["empty"], ["symmetric", "symmetry",
                                             "distance(a, b) == distance(b, a)"]]),
        ),
        "obligation_domains": {
            "validation": "invalid_input",
            "distance_ops": "computation",
            "minimum_property": "return_contract",
            "edge_properties": "boundary_condition",
        },
        "obligation_facts": {
            "validation": [
                {"op": "export_present", "module": "diffpkg.edit",
                 "symbol": "edit_distance"},
                {"op": "raises_includes", "module": "diffpkg.edit",
                 "symbol": "edit_distance", "exception": "ValueError"},
                {"op": "signature_matches", "module": "diffpkg.edit",
                 "symbol": "edit_distance",
                 "signature": "edit_distance(a, b)"},
            ],
        },
    },
]
