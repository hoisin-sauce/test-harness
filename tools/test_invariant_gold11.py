"""Thirteenth gold white-box fixture: canonical query-string serialization.

Self-contained (does not import the other gold modules).  Same standard: the
white-box tests must be `enforced` against the hand-written mutant set, with
mutation score 1.0 and target coverage reached.

Run: python -m pytest tools/test_invariant_gold11.py -q
"""
import json
from pathlib import Path

import invariant_tests as it

QUERY_SRC = '''\
"""Canonical query-string serialization."""
from urllib.parse import quote


class QueryError(ValueError):
    """Raised when a parameter mapping or value is not canonicalisable."""


def canonicalize(params):
    """Serialize a mapping of str keys to str or list-of-str values canonically.

    Semantics:
    - params must be a mapping (has a ``keys`` method); otherwise QueryError.
    - keys must be str and non-empty; otherwise QueryError.
    - values must be str or a list of str values; None values are omitted.
    - an empty list is allowed and contributes no pairs.
    - a list containing any non-str (including None) raises QueryError.
    - any other value type (int, bool, float, tuple, dict, bytes, ...) raises
      QueryError; bools and ints are never coerced to str.
    - keys are sorted lexicographically in ascending Python str order.
    - list values preserve their order; each value produces one pair.
    - keys and values are percent-encoded with quote(s, safe="") so spaces
      become %20 (not "+"); reserved characters, "/" and unicode are encoded.
    - pairs are joined by "&"; an empty mapping, all-None mapping, or only
      empty-list values returns "".
    """
    if not hasattr(params, "keys"):
        raise QueryError("params must be a mapping")
    keys = []
    for key in params.keys():
        if not isinstance(key, str) or key == "":
            raise QueryError("keys must be non-empty strings")
        keys.append(key)
    pairs = []
    for key in sorted(keys):
        value = params[key]
        if value is None:
            continue
        if isinstance(value, str):
            values = [value]
        elif isinstance(value, list):
            for item in value:
                if not isinstance(item, str):
                    raise QueryError("list values must be strings")
            values = value
        else:
            raise QueryError("values must be str, list of str, or None")
        for item in values:
            pairs.append(quote(key, safe="") + "=" + quote(item, safe=""))
    return "&".join(pairs)
'''

QUERY_INVARIANT = {
    "id": "G13",
    "statement": (
        "canonicalize(params) serializes a mapping of non-empty str keys to "
        "str values or lists of str values as a canonical query string: "
        "non-mapping params raise QueryError; empty or non-str keys raise "
        "QueryError; values that are None are omitted entirely; an empty list "
        "is allowed and contributes no pairs; a list containing any non-str "
        "(including None) raises QueryError; any other non-str value type "
        "(int, bool, float, tuple, dict, bytes, ...) raises QueryError rather "
        "than being coerced; keys are sorted lexicographically in ascending "
        "Python str order (case-sensitive, independent of insertion order); "
        "list values preserve their order and emit one key=value pair per "
        "element; keys and values are percent-encoded via quote(s, safe='') "
        "so spaces become %20 not '+' and reserved characters, '/', and "
        "unicode are encoded; pairs are joined by '&'; an empty mapping, an "
        "all-None mapping, or only empty-list values returns ''"
    ),
    "target": "querypkg.canonical:canonicalize",
    "covers": [
        "QueryError",
        "canonicalize",
    ],
}

QUERY_CODE_A = '''\
from querypkg.canonical import QueryError, canonicalize


def _raises_query_error(fn):
    try:
        fn()
    except QueryError:
        return True
    except Exception:
        return False
    return False


def test_empty_and_all_none_return_empty_string():
    assert canonicalize({}) == ""
    assert canonicalize({"a": None}) == ""
    assert canonicalize({"a": None, "b": None}) == ""


def test_single_param_and_sorted_order():
    assert canonicalize({"a": "1"}) == "a=1"
    assert canonicalize({"b": "2", "a": "1"}) == "a=1&b=2"
    assert canonicalize({"z": "0", "m": "1", "a": "2"}) == "a=2&m=1&z=0"
    assert canonicalize({"b": "2", "A": "x", "a": "1", "B": "y"}) == (
        "A=x&B=y&a=1&b=2")


def test_sorted_order_independent_of_insertion_order():
    d1 = {"b": "2", "c": "3", "a": "1"}
    d2 = {"a": "1", "b": "2", "c": "3"}
    d3 = {"c": "3", "a": "1", "b": "2"}
    assert canonicalize(d1) == canonicalize(d2) == canonicalize(d3)
    assert canonicalize(d1) == "a=1&b=2&c=3"


def test_list_values_preserve_order_and_repeat_key():
    assert canonicalize({"tag": ["b", "a", "c"]}) == "tag=b&tag=a&tag=c"
    assert canonicalize({"z": ["2", "1"], "a": "0"}) == "a=0&z=2&z=1"
    assert canonicalize({"a": ["1", "2", "1"]}) == "a=1&a=2&a=1"


def test_none_omitted_but_empty_string_retained():
    assert canonicalize({"a": None, "b": "1", "c": None}) == "b=1"
    assert canonicalize({"a": ""}) == "a="
    assert canonicalize({"a": "", "b": None, "c": "x"}) == "a=&c=x"


def test_empty_list_contributes_no_pairs():
    assert canonicalize({"a": []}) == ""
    assert canonicalize({"a": [], "b": "1"}) == "b=1"
    assert canonicalize({"a": ["x"], "b": [], "c": ["y", "z"]}) == (
        "a=x&c=y&c=z")


def test_space_encoded_as_percent20_not_plus():
    assert canonicalize({"q": "a b"}) == "q=a%20b"
    assert canonicalize({"a b": "c d"}) == "a%20b=c%20d"
    assert canonicalize({"a+b": "c+d"}) == "a%2Bb=c%2Bd"


def test_unicode_and_reserved_characters_encoded():
    assert canonicalize({"café": "naïve 漢"}) == (
        "caf%C3%A9=na%C3%AFve%20%E6%BC%A2")
    assert canonicalize({"q": "a/b?c=d&e#f"}) == (
        "q=a%2Fb%3Fc%3Dd%26e%23f")
    assert canonicalize({"punct": "!*'();:@&=+$,/?#[]"}) == (
        "punct=%21%2A%27%28%29%3B%3A%40%26%3D%2B%24%2C%2F%3F%23%5B%5D")


def test_slash_in_key_and_value_encoded():
    assert canonicalize({"a/b": "c/d"}) == "a%2Fb=c%2Fd"
    assert canonicalize({"/": "/"}) == "%2F=%2F"


def test_empty_key_raises_query_error():
    assert _raises_query_error(lambda: canonicalize({"": "x"}))
    assert _raises_query_error(lambda: canonicalize({"a": "1", "": "x"}))
    assert _raises_query_error(lambda: canonicalize({"": None}))


def test_non_str_value_types_raise_query_error():
    for bad in [1, 0, True, False, 1.5, 3.0, ("x",), {"x": "y"}, b"x"]:
        assert _raises_query_error(
            lambda bad=bad: canonicalize({"a": bad})), bad
    assert _raises_query_error(lambda: canonicalize({"a": ["x", None]}))
    assert _raises_query_error(lambda: canonicalize({"a": ["x", 1]}))
    assert _raises_query_error(lambda: canonicalize({"a": [True]}))


def test_non_str_keys_raise_query_error():
    assert _raises_query_error(lambda: canonicalize({1: "x"}))
    assert _raises_query_error(lambda: canonicalize({None: "x"}))
    assert _raises_query_error(lambda: canonicalize({("a",): "x"}))


def test_non_mapping_raises_query_error():
    for bad in [[("a", "1")], "a=1", None, 3, ("a", "1"), b"a=1"]:
        assert _raises_query_error(
            lambda bad=bad: canonicalize(bad)), bad
'''

QUERY_CODE_B = '''\
from querypkg.canonical import QueryError, canonicalize


_UNRESERVED = set(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


class _RefError(ValueError):
    pass


def _ref_quote(text):
    out = []
    for byte in text.encode("utf-8"):
        char = chr(byte)
        if char in _UNRESERVED:
            out.append(char)
        else:
            out.append("%" + format(byte, "02X"))
    return "".join(out)


def _ref_canonicalize(params):
    if not isinstance(params, dict):
        raise _RefError("not a mapping")
    keys = list(params.keys())
    for key in keys:
        if not isinstance(key, str) or key == "":
            raise _RefError("bad key")
    pairs = []
    for key in sorted(keys):
        value = params[key]
        if value is None:
            continue
        if isinstance(value, str):
            values = [value]
        elif isinstance(value, list):
            if any(not isinstance(item, str) for item in value):
                raise _RefError("bad list item")
            values = value
        else:
            raise _RefError("bad value")
        for item in values:
            pairs.append(_ref_quote(key) + "=" + _ref_quote(item))
    return "&".join(pairs)


def _expect_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def test_matrix_matches_reference_over_parameter_dicts():
    cases = [
        {},
        {"a": None},
        {"a": "1", "b": None},
        {"b": "2", "a": "1"},
        {"z": "0", "m": "1", "a": "2"},
        {"B": "2", "a": "1", "A": "0"},
        {"tag": ["b", "a", "c"]},
        {"z": ["9", "1"], "a": ["x", "y"], "m": []},
        {"empty": []},
        {"blank": ""},
        {"space key": "space value"},
        {"a+b": "c d+e"},
        {"path/to": "x/y?z=1&w=2"},
        {"café": "naïve 漢字"},
        {"emoji": "😀 ✓"},
        {"punct": "!*'();:@&=+$,/?#[]"},
        {"mix": ["a b", "a+b", "a/b", "100%", "~._-"]},
        {"tilde": "~._-", "pct": "%20"},
        {"a": ["1", "2", "1"]},
        {"k": "v", "empty": [], "none": None, "list": ["z", "a"]},
        {"A": "upper", "a": "lower", "_": "under", "-": "dash"},
    ]
    for base in cases:
        variants = [dict(base), {k: base[k] for k in reversed(list(base))}]
        for params in variants:
            got = canonicalize(params)
            expected = _ref_canonicalize(params)
            assert got == expected, (params, got, expected)
        assert canonicalize(variants[0]) == canonicalize(variants[1])


def test_matrix_invalid_inputs_raise_like_reference():
    bad_cases = [
        {"": "x"},
        {"a": "1", "": "x"},
        {"a": 1},
        {"a": 0},
        {"a": True},
        {"a": False},
        {"a": 1.5},
        {"a": ("x",)},
        {"a": {"x": "y"}},
        {"a": b"x"},
        {"a": ["ok", None]},
        {"a": ["ok", 2]},
        {"a": [True]},
        {1: "x"},
        {None: "x"},
        [("a", "1")],
        "a=1",
        None,
        3,
    ]
    for bad in bad_cases:
        assert _expect_value_error(
            lambda bad=bad: canonicalize(bad)), bad
        try:
            _ref_canonicalize(bad)
        except _RefError:
            pass
        else:
            raise AssertionError(("reference accepted invalid input", bad))
'''

QUERY_MUTATIONS = [
    {"description": "keys emitted in insertion order instead of sorted",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "    for key in sorted(keys):",
                "replace": "    for key in keys:"}]},
    {"description": "keys sorted descending instead of ascending",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "    for key in sorted(keys):",
                "replace": "    for key in sorted(keys, reverse=True):"}]},
    {"description": "sorted by value instead of by key",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "    for key in sorted(keys):",
                "replace": "    for key in sorted(keys, key=lambda k: str(params[k])):"}]},
    {"description": "sorting is case-insensitive (lowercased keys)",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "    for key in sorted(keys):",
                "replace": "    for key in sorted(keys, key=lambda k: k.lower()):"}]},
    {"description": "space encoded as '+' via quote_plus",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "from urllib.parse import quote",
                "replace": "from urllib.parse import quote_plus as quote"}]},
    {"description": "list values emitted in reversed order",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "            values = value",
                "replace": "            values = list(reversed(value))"}]},
    {"description": "only the first list value is kept",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "            values = value",
                "replace": "            values = value[:1]"}]},
    {"description": "None value encoded literally as the string 'None'",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "        if value is None:\n            continue",
                "replace": "        if value is None:\n            values = [\"None\"]"}]},
    {"description": "falsy values (empty string / empty list) dropped alongside None",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "        if value is None:\n            continue",
                "replace": "        if not value:\n            continue"}]},
    {"description": "empty key allowed instead of raising QueryError",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "        if not isinstance(key, str) or key == \"\":",
                "replace": "        if not isinstance(key, str):"}]},
    {"description": "int/bool/float values accepted by coercing to str",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "        else:\n"
                        "            raise QueryError(\"values must be str, list of str, or None\")",
                "replace": "        else:\n"
                           "            values = [str(value)]"}]},
    {"description": "list items coerced to str instead of rejecting non-str",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "            for item in value:\n"
                        "                if not isinstance(item, str):\n"
                        "                    raise QueryError(\"list values must be strings\")\n"
                        "            values = value",
                "replace": "            values = [str(item) for item in value]"}]},
    {"description": "empty list raises QueryError instead of producing no pairs",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "            values = value\n        else:",
                "replace": "            if not value:\n"
                           "                raise QueryError(\"empty list is not allowed\")\n"
                           "            values = value\n        else:"}]},
    {"description": "keys encoded with safe='/' so slash is left unencoded",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "pairs.append(quote(key, safe=\"\") + \"=\" + quote(item, safe=\"\"))",
                "replace": "pairs.append(quote(key, safe=\"/\") + \"=\" + quote(item, safe=\"/\"))"}]},
    {"description": "keys not percent-encoded, only values encoded",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "pairs.append(quote(key, safe=\"\") + \"=\" + quote(item, safe=\"\"))",
                "replace": "pairs.append(key + \"=\" + quote(item, safe=\"\"))"}]},
    {"description": "values not percent-encoded, only keys encoded",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "pairs.append(quote(key, safe=\"\") + \"=\" + quote(item, safe=\"\"))",
                "replace": "pairs.append(quote(key, safe=\"\") + \"=\" + item)"}]},
    {"description": "pairs joined by ';' instead of '&'",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "    return \"&\".join(pairs)",
                "replace": "    return \";\".join(pairs)"}]},
    {"description": "pairs concatenated without any delimiter",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "    return \"&\".join(pairs)",
                "replace": "    return \"\".join(pairs)"}]},
    {"description": "empty mapping returns None instead of empty string",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "    return \"&\".join(pairs)",
                "replace": "    return \"&\".join(pairs) or None"}]},
    {"description": "non-mapping check removed (accepts anything with keys lookup attempt)",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "    if not hasattr(params, \"keys\"):",
                "replace": "    if False:"}]},
    {"description": "non-mapping raises TypeError instead of QueryError",
     "edits": [{"path": "querypkg/canonical.py",
                "find": "        raise QueryError(\"params must be a mapping\")",
                "replace": "        raise TypeError(\"params must be a mapping\")"}]},
]


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def test_gold_query(tmp_path):
    ws = tmp_path / "queryws"
    (ws / "querypkg").mkdir(parents=True)
    (ws / "querypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "querypkg" / "canonical.py").write_text(QUERY_SRC, encoding="utf-8")
    invs = it.normalize_invariants([QUERY_INVARIANT])
    payload = {"tests": [
        {"name": "test_query_white_box", "kind": "positive",
         "code": QUERY_CODE_A},
        {"name": "test_query_matrix", "kind": "property",
         "code": QUERY_CODE_B},
    ], "mutations": QUERY_MUTATIONS}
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
