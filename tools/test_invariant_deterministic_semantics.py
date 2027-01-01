"""CPU tests for deterministic public-only semantic sanity checks."""
from __future__ import annotations

import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.invariant.support import deterministic_semantics as ds  # noqa: E402
from harness.invariant.support import public_validator as pv  # noqa: E402


def _test(code: str, name: str = "test_case") -> list[dict]:
    return [{"name": name, "kind": "positive", "code": code}]


def test_pair_descriptor_container_parenthetical_does_not_type_endpoints():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "total", "kind": "function",
        "signature": "total(entries)",
        "parameters": {
            "entries": (
                "list or tuple of two-element (account, amount) pairs "
                "(each pair is a list or tuple); account is a str")},
    }]}
    code = (
        "from pkg.mod import total\n"
        "def test_case():\n"
        "    assert total([['a1', 10], ['A1', 5]]) == {'A1': 15}\n"
        "    assert total([]) == {}\n")
    res = ds.deterministic_semantic_problems(_test(code), contract)
    assert res["ok"] is True, res


def test_default_equivalence_assertion_is_flagged_unless_guarded():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "slugify", "kind": "function",
        "signature": "slugify(text, *, max_len=None)",
        "parameters": {"text": "str to slugify",
                       "max_len": "maximum length int or None"},
    }]}
    code = (
        "import pytest\n"
        "from pkg.mod import slugify\n"
        "@pytest.mark.parametrize('text,max_len', "
        "[('Hello World', 5), ('Hello World', None)])\n"
        "def test_case(text, max_len):\n"
        "    result = slugify(text, max_len=max_len)\n"
        "    assert result == slugify(text)\n")
    res = ds.deterministic_semantic_problems(_test(code), contract)
    assert any(x["rule"] == "default_equivalence_assertion"
               for x in res["blocking"]), res
    guarded = (
        "import pytest\n"
        "from pkg.mod import slugify\n"
        "@pytest.mark.parametrize('text,max_len', "
        "[('Hello World', 5), ('Hello World', None)])\n"
        "def test_case(text, max_len):\n"
        "    result = slugify(text, max_len=max_len)\n"
        "    if max_len is None:\n"
        "        assert result == slugify(text)\n")
    res_guarded = ds.deterministic_semantic_problems(_test(guarded), contract)
    assert not any(x["rule"] == "default_equivalence_assertion"
                   for x in res_guarded["blocking"]), res_guarded
    explicit_default = (
        "from pkg.mod import slugify\n"
        "def test_case():\n"
        "    assert slugify('hi', max_len=None) == slugify('hi')\n")
    res_default = ds.deterministic_semantic_problems(
        _test(explicit_default), contract)
    assert not any(x["rule"] == "default_equivalence_assertion"
                   for x in res_default["blocking"])


def test_tautological_assertions_are_blocking():
    cases = [
        "def test_case():\n    x = 1\n    assert x == x\n",
        "def test_case():\n    items = [1, 2]\n"
        "    assert items == list(items)\n",
        "def test_case():\n    assert True\n",
    ]
    for code in cases:
        res = ds.deterministic_semantic_problems(_test(code), {})
        assert res["ok"] is False
        assert any(x["rule"] == "tautological_assertion"
                   for x in res["blocking"]), res
    # Transformations such as sorted() are not identity copies and must not
    # be flagged as tautologies.
    sorted_check = (
        "def test_case():\n"
        "    starts = [3, 1, 2]\n"
        "    assert starts == sorted(starts)\n")
    res = ds.deterministic_semantic_problems(_test(sorted_check), {})
    assert res["ok"] is True, res


def test_positive_contract_argument_shape_is_checked_from_loop_rows():
    contract = {"exports": [{
        "module": "batchpkg.partition",
        "symbol": "split_evenly",
        "signature": "split_evenly(items, groups)",
        "parameters": {
            "items": "list or tuple of items to partition",
            "groups": "number of groups; int (not bool) >= 1",
        },
    }]}
    code = (
        "from batchpkg.partition import split_evenly\n\n"
        "def test_case():\n"
        "    cases = [([1, 2, 3], 2), ('abc', 2)]\n"
        "    for items, groups in cases:\n"
        "        result = split_evenly(items, groups)\n"
        "        assert len(result) == groups\n"
    )
    res = ds.deterministic_semantic_problems(_test(code), contract)
    assert res["ok"] is False
    assert any(x["rule"] == "contract_argument_shape_mismatch"
               and "'items'" in x["message"] for x in res["blocking"])


def test_contract_numeric_bounds_and_ranges_are_checked():
    contract = {"exports": [{
        "module": "batchpkg.partition",
        "symbol": "split_evenly",
        "signature": "split_evenly(items, groups)",
        "parameters": {
            "items": "list or tuple of items to partition",
            "groups": "number of groups; int (not bool) >= 1",
        },
    }]}
    bad = (
        "from batchpkg.partition import split_evenly\n\n"
        "def test_case():\n"
        "    result = split_evenly([1, 2, 3], 0)\n"
        "    assert result == []\n"
    )
    res = ds.deterministic_semantic_problems(_test(bad), contract)
    assert any(x["rule"] == "contract_argument_bound_mismatch"
               for x in res["blocking"]), res
    good = (
        "from batchpkg.partition import split_evenly\n\n"
        "def test_case():\n"
        "    result = split_evenly([1, 2, 3], 2)\n"
        "    assert len(result) == 2\n"
    )
    assert ds.deterministic_semantic_problems(_test(good), contract)["ok"]


def test_pair_shape_and_start_le_end_are_checked():
    contract = {"exports": [{
        "module": "rangepkg.intervals",
        "symbol": "merge_intervals",
        "signature": "merge_intervals(spans)",
        "parameters": {
            "spans": "list or tuple of (start, end) pairs with int "
                     "(not bool) endpoints and start <= end",
        },
    }]}
    malformed = (
        "from rangepkg.intervals import merge_intervals\n\n"
        "def test_case():\n"
        "    result = merge_intervals((1, 3))\n"
        "    assert isinstance(result, list)\n"
    )
    res = ds.deterministic_semantic_problems(_test(malformed), contract)
    assert any(x["rule"] == "contract_argument_shape_mismatch"
               for x in res["blocking"]), res
    reversed_pair = (
        "from rangepkg.intervals import merge_intervals\n\n"
        "def test_case():\n"
        "    result = merge_intervals([(5, 1)])\n"
        "    assert isinstance(result, list)\n"
    )
    res2 = ds.deterministic_semantic_problems(_test(reversed_pair), contract)
    assert any(x["rule"] == "contract_argument_range_mismatch"
               for x in res2["blocking"]), res2
    valid = (
        "from rangepkg.intervals import merge_intervals\n\n"
        "def test_case():\n"
        "    result = merge_intervals([(1, 3), (2, 4)])\n"
        "    assert result == [(1, 4)]\n"
    )
    assert ds.deterministic_semantic_problems(_test(valid), contract)["ok"]


def test_negative_raises_calls_are_not_shape_blocked():
    contract = {"exports": [{
        "module": "rangepkg.intervals",
        "symbol": "merge_intervals",
        "signature": "merge_intervals(spans)",
        "parameters": {
            "spans": "list or tuple of (start, end) pairs with int "
                     "(not bool) endpoints and start <= end",
        },
    }]}
    code = (
        "import pytest\n"
        "from rangepkg.intervals import merge_intervals\n\n"
        "def test_case():\n"
        "    with pytest.raises(ValueError):\n"
        "        merge_intervals((1, 3))\n"
    )
    assert ds.deterministic_semantic_problems(_test(code), contract)["ok"]


def test_string_digits_descriptor_is_checked():
    contract = {"exports": [{
        "module": "checkpkg.luhn",
        "symbol": "luhn_valid",
        "signature": "luhn_valid(number)",
        "parameters": {
            "number": "non-empty string of ASCII digits 0-9",
        },
    }]}
    bad = (
        "from checkpkg.luhn import luhn_valid\n\n"
        "def test_case():\n"
        "    assert luhn_valid('12a') is False\n"
    )
    res = ds.deterministic_semantic_problems(_test(bad), contract)
    assert any(x["rule"] == "contract_argument_shape_mismatch"
               for x in res["blocking"]), res


def test_try_except_negative_validation_calls_are_not_flagged():
    contract = {"exports": [{
        "module": "parkingpkg.lot",
        "symbol": "ParkingLot",
        "signature": "ParkingLot(capacity)",
        "parameters": {
            "capacity": "maximum number of parked plates; "
                        "int (not bool) >= 1",
        },
    }]}
    code = (
        "from parkingpkg.lot import ParkingLot\n\n"
        "def test_case():\n"
        "    lot = ParkingLot(3)\n"
        "    assert lot.available() == 3\n"
        "    for bad in [True, '3', 3.0, None, 0, -1]:\n"
        "        try:\n"
        "            ParkingLot(bad)\n"
        "            raise AssertionError('should have raised')\n"
        "        except ValueError:\n"
        "            pass\n"
    )
    res = ds.deterministic_semantic_problems(_test(code), contract)
    assert res["ok"] is True, res
    positive_bad = (
        "from parkingpkg.lot import ParkingLot\n\n"
        "def test_case():\n"
        "    lot = ParkingLot(0)\n"
        "    assert lot.available() == 0\n"
    )
    res2 = ds.deterministic_semantic_problems(_test(positive_bad), contract)
    assert any(x["rule"] == "contract_argument_bound_mismatch"
               for x in res2["blocking"]), res2


def test_string_list_instead_of_list_of_lists_is_valid():
    contract = {"exports": [{
        "module": "graphpkg.dag",
        "symbol": "topological_order",
        "signature": "topological_order(nodes, edges)",
        "parameters": {
            "nodes": "list or tuple of unique non-empty str node names; "
                     "empty allowed",
            "edges": "list or tuple of distinct (before, after) "
                     "2-element list/tuple pairs of known node str names, "
                     "no self-edges",
        },
    }]}
    code = (
        "from graphpkg.dag import topological_order\n\n"
        "def test_case():\n"
        "    result = topological_order(['a', 'b'], [('a', 'b')])\n"
        "    assert result == ['a', 'b']\n"
    )
    assert ds.deterministic_semantic_problems(_test(code), contract)["ok"] is True
    bad = (
        "from graphpkg.dag import topological_order\n\n"
        "def test_case():\n"
        "    result = topological_order([['a']], [])\n"
        "    assert result == [['a']]\n"
    )
    res = ds.deterministic_semantic_problems(_test(bad), contract)
    assert any(x["rule"] == "contract_argument_type_mismatch"
               for x in res["blocking"]), res


def test_optional_dollar_decimal_string_is_not_forced_to_digits_only():
    contract = {"exports": [{
        "module": "bankpkg.money",
        "symbol": "parse_cents",
        "signature": "parse_cents(text)",
        "parameters": {
            "text": "non-empty str amount with optional leading '$', "
                    "integer part 0 or nonzero-leading ASCII digits, "
                    "optional '.' plus exactly two ASCII digits",
        },
    }]}
    code = (
        "from bankpkg.money import parse_cents\n\n"
        "def test_case():\n"
        "    assert parse_cents('$0') == 0\n"
        "    assert parse_cents('0.00') == 0\n"
        "    assert parse_cents('$12.34') == 1234\n"
    )
    assert ds.deterministic_semantic_problems(_test(code), contract)["ok"] is True


def test_matrix_rows_without_scalar_inner_type_accept_numeric_cells():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "transpose",
        "signature": "transpose(matrix)",
        "parameters": {
            "matrix": "list of non-empty equal-length lists"}}]}
    code = (
        "from pkg.mod import transpose\n"
        "def test_case():\n"
        "    assert transpose([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]\n")
    res = ds.deterministic_semantic_problems(_test(code), contract)
    assert res["ok"] is True, res


def test_prose_bounds_keyed_pairs_and_more_tautologies():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "signature": "f(x)",
        "parameters": {"x": "int at least 2, at most 5"}}]}
    res = ds.deterministic_semantic_problems(
        _test("from pkg.mod import f\ndef test_case():\n    assert f(1) == 1\n"),
        contract)
    assert "contract_argument_bound_mismatch" in {
        x["rule"] for x in res["blocking"]}
    res = ds.deterministic_semantic_problems(
        _test("from pkg.mod import f\ndef test_case():\n    assert f(6) == 6\n"),
        contract)
    assert "contract_argument_bound_mismatch" in {
        x["rule"] for x in res["blocking"]}
    pair_contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "signature": "f(x)",
        "parameters": {"x": "list of (key, value) pairs with str keys and "
                            "int values"}}]}
    res = ds.deterministic_semantic_problems(
        _test("from pkg.mod import f\ndef test_case():\n"
              "    assert f([('a', 'bad')]) == []\n"), pair_contract)
    assert "contract_argument_type_mismatch" in {
        x["rule"] for x in res["blocking"]}
    res = ds.deterministic_semantic_problems(
        _test("def test_case():\n    x = 1\n    assert x < x\n"), {})
    assert any(x["rule"] == "tautological_assertion"
               for x in res["blocking"])
    res = ds.deterministic_semantic_problems(
        _test("def test_case():\n    x = float('nan')\n    assert x != x\n"),
        {})
    assert res["ok"] is True


def test_public_validator_integrates_deterministic_semantics():
    contract = {"exports": [{
        "module": "pkg.mod",
        "symbol": "double",
        "signature": "double(x)",
        "parameters": {"x": "int (not bool) >= 0"},
    }]}
    tests = _test(
        "from pkg.mod import double\n\n"
        "def test_case():\n"
        "    assert double(-1) == -1\n")
    res = pv.validate_public_tests(
        tests, contract=contract, invariants=[], features={})
    assert res["ok"] is False
    assert res["deterministic_semantics"]["blocking"]
    assert any(item.get("rule") == "contract_argument_bound_mismatch"
               for item in res["blocking"])

def test_test_local_expression_errors_and_safe_contexts():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "parse_clock", "kind": "function",
        "signature": "parse_clock(text)",
        "parameters": {"text": "str exactly 5 characters in HH:MM format"},
        "returns": "int", "raises": ["ValueError: invalid text"],
    }]}
    bad = (
        "import pytest\n"
        "from pkg.mod import parse_clock\n"
        "@pytest.mark.parametrize('text, minutes', [('00:00', 0), ('09:30', 570)])\n"
        "def test_case(text, minutes):\n"
        "    result = parse_clock(text)\n"
        "    assert result == minutes\n"
        "    h, m = int(text[:2]), int(text[2:])\n"
        "    assert result == h * 60 + m\n")
    res = ds.deterministic_semantic_problems(_test(bad), contract)
    assert any(x["rule"] == "test_internal_expression_error"
               for x in res["blocking"]), res
    good = (
        "import pytest\n"
        "from pkg.mod import parse_clock\n"
        "@pytest.mark.parametrize('text, minutes', [('00:00', 0), ('09:30', 570)])\n"
        "def test_case(text, minutes):\n"
        "    result = parse_clock(text)\n"
        "    assert result == minutes\n"
        "    h, m = int(text[:2]), int(text[3:])\n"
        "    assert result == h * 60 + m\n")
    res_good = ds.deterministic_semantic_problems(_test(good), contract)
    assert not any(x["rule"] == "test_internal_expression_error"
                   for x in res_good["blocking"]), res_good
    guarded = (
        "import pytest\n"
        "from pkg.mod import parse_clock\n"
        "@pytest.mark.parametrize('text', ['00:00', '09:30'])\n"
        "def test_case(text):\n"
        "    with pytest.raises(ValueError):\n"
        "        int(text[2:])\n")
    res_guarded = ds.deterministic_semantic_problems(_test(guarded), contract)
    assert not any(x["rule"] == "test_internal_expression_error"
                   for x in res_guarded["blocking"]), res_guarded

def test_conditional_guard_avoids_test_local_expression_false_positive():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "shape", "kind": "function",
        "signature": "shape(matrix)",
        "parameters": {"matrix": "list of lists"},
        "returns": "int", "raises": ["ValueError: invalid matrix"],
    }]}
    code = (
        "import pytest\n"
        "from pkg.mod import shape\n"
        "@pytest.mark.parametrize('matrix, expected', [([], 0), ([[1, 2]], 2)])\n"
        "def test_case(matrix, expected):\n"
        "    result = shape(matrix)\n"
        "    assert result == (len(matrix[0]) if matrix else 0)\n")
    res = ds.deterministic_semantic_problems(_test(code), contract)
    assert not any(x["rule"] == "test_internal_expression_error"
                   for x in res["blocking"]), res


def test_local_builtin_subclass_construction_is_not_blocking():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(text)", "parameters": {"text": "str"},
        "returns": "str", "raises": [],
    }]}
    code = (
        "from pkg.mod import f\n"
        "class MyStr(str):\n"
        "    pass\n"
        "class NewStr(str):\n"
        "    def __new__(cls, value):\n"
        "        return str.__new__(cls, value)\n"
        "class UnknownBase(MissingBase):\n"
        "    pass\n"
        "def test_case():\n"
        "    assert f(MyStr('abc')) == 'ABC'\n"
        "    assert f(NewStr('abc')) == 'ABC'\n"
        "    assert f(UnknownBase('abc')) == 'ABC'\n"
    )
    res = ds.deterministic_semantic_problems(_test(code), contract)
    assert not any(x.get("rule") == "test_internal_expression_error"
                   for x in res["blocking"]), res
    integrated = pv.validate_public_tests(
        _test(code), contract=contract, invariants=[], features={})
    assert not any(x.get("rule") == "test_internal_expression_error"
                   for x in integrated["blocking"]), integrated
