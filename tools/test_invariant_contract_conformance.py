"""CPU regression tests for spec-only pre-freeze contract conformance."""
from __future__ import annotations

from harness.invariant.support import contract_conformance as cc

CONTRACT = {
    "exports": [
        {
            "module": "tpkg.mod", "symbol": "fn", "kind": "function",
            "signature": "fn(items, *, limit=5)", "returns": "int",
            "parameters": {"items": "values", "limit": "word"},
            "raises": ["ValueError: invalid limit"],
            "behavior": ["returns a count"], "contract_refs": [],
        },
        {
            "module": "tpkg.mod", "symbol": "pure", "kind": "function",
            "signature": "pure(x)", "returns": "int",
            "parameters": {"x": "value"}, "raises": [],
            "behavior": ["returns x"], "contract_refs": [],
        },
        {
            "module": "tpkg.mod", "symbol": "mutate", "kind": "function",
            "signature": "mutate(items)", "returns": "",
            "parameters": {"items": "list"}, "raises": [],
            "behavior": ["mutates items in place"], "contract_refs": [],
        },
        {
            "module": "tpkg.mod", "symbol": "Box", "kind": "class",
            "signature": "Box(size)", "returns": "Box instance",
            "parameters": {"size": "capacity"}, "raises": [],
            "behavior": ["stateful box"], "contract_refs": [],
        },
        {
            "module": "tpkg.mod", "symbol": "Box.add", "kind": "method",
            "signature": "add(self, item)", "returns": "None",
            "parameters": {"item": "item"}, "raises": [],
            "behavior": ["adds item"], "contract_refs": [],
        },
        {
            "module": "tpkg.mod", "symbol": "RANKS", "kind": "constant",
            "value": ["a", "b"], "value_kind": "set", "parameters": {},
            "returns": "", "raises": [], "behavior": [], "contract_refs": [],
        },
    ],
    "testability": ["pure in-memory"],
}

INVS = [{
    "id": "I1",
    "statement": ("fn returns a count; invalid limit raises ValueError; "
                  "pure returns x"),
    "target": "tpkg.mod:fn",
    "covers": ["fn", "pure"],
}]


def _check(code: str, contract=None, invs=None) -> dict:
    return cc.check_test_conformance(
        [{"name": "test_case", "kind": "positive", "code": code}],
        contract if contract is not None else CONTRACT,
        invs if invs is not None else INVS)


def test_accepts_declared_contract_usage_exceptions_and_local_helpers():
    code = (
        "import pytest\n"
        "from tpkg.mod import fn, pure, Box, RANKS\n"
        "def _helper(x):\n"
        "    return pure(x) + 1\n"
        "def test_ok():\n"
        "    for x in (1, 2, 3):\n"
        "        assert fn([x], limit=x) == _helper(x) - 1\n"
        "    with pytest.raises(ValueError):\n"
        "        fn([], limit=0)\n"
        "    b = Box(2)\n"
        "    b.add(item='x')\n"
        "    assert 'a' in RANKS\n"
    )
    res = _check(code)
    assert res["ok"] is True, res
    assert res["blocking"] == []


def test_rejects_undeclared_module_symbol_and_placeholder_module():
    for code, rule in [
        ("from your_module import fn\n\ndef test_x():\n    assert fn([]) == 0\n",
         "undeclared_import_module"),
        ("from tpkg.mod import missing\n\ndef test_x():\n    assert missing() is None\n",
         "undeclared_import_symbol"),
        ("from tpkg.other import fn\n\ndef test_x():\n    assert fn([]) == 0\n",
         "undeclared_import_module"),
    ]:
        res = _check(code)
        assert res["ok"] is False, (code, res)
        assert any(x["rule"] == rule for x in res["blocking"]), res


def test_rejects_private_attribute_and_private_import():
    private_attr = (
        "from tpkg.mod import fn\n"
        "def test_x():\n"
        "    assert fn._secret == 1\n"
    )
    res = _check(private_attr)
    assert res["ok"] is False
    assert any(x["rule"] == "private_attribute_access" for x in res["blocking"])
    private_import = (
        "from tpkg.mod import _hidden\n"
        "def test_x():\n"
        "    assert _hidden == 1\n"
    )
    res2 = _check(private_import)
    assert res2["ok"] is False
    rules = {x["rule"] for x in res2["blocking"]}
    assert "private_import_symbol" in rules
    assert "undeclared_import_symbol" in rules


def test_rejects_wrong_keyword_missing_required_and_extra_positional():
    # wrong keyword
    code = "from tpkg.mod import fn\ndef test_x():\n    assert fn([], bogus=1) == 1\n"
    res = _check(code)
    assert any(x["rule"] == "unknown_keyword_argument" for x in res["blocking"])
    # missing required positional x for pure
    code = "from tpkg.mod import pure\ndef test_x():\n    assert pure() == 1\n"
    res = _check(code)
    assert any(x["rule"] == "missing_required_argument" for x in res["blocking"])
    # keyword for positional-only is not accepted; too many positional
    code = "from tpkg.mod import fn\ndef test_x():\n    assert fn([], 1, 2, 3) == 1\n"
    res = _check(code)
    assert any(x["rule"] == "too_many_positional_arguments"
               for x in res["blocking"])
    code = ("from tpkg.mod import Box\ndef test_x():\n"
            "    b = Box(1)\n    b.add(1, 2)\n")
    res = _check(code)
    assert any(x["rule"] == "too_many_positional_arguments"
               for x in res["blocking"])


def test_rejects_unstated_or_wrong_exception_class():
    # No public failure behavior is declared at all.
    import copy
    contract_no_raises = copy.deepcopy(CONTRACT)
    for export in contract_no_raises["exports"]:
        export["raises"] = []
    inv_no_failure = [{"id": "I1", "statement": "pure returns x",
                       "target": "tpkg.mod:pure", "covers": ["pure"]}]
    code = (
        "import pytest\nfrom tpkg.mod import pure\n"
        "def test_x():\n    with pytest.raises(KeyError):\n        pure(1)\n"
    )
    res = _check(code, contract_no_raises, inv_no_failure)
    assert res["ok"] is False
    assert any(x["rule"] == "unstated_exception_expectation"
               for x in res["blocking"])
    # fn declares ValueError, not TypeError.
    code = (
        "import pytest\nfrom tpkg.mod import fn\n"
        "def test_x():\n    with pytest.raises(TypeError):\n        fn([], limit=0)\n"
    )
    res = _check(code)
    assert res["ok"] is False
    assert any(x["rule"] == "unexpected_exception_class"
               for x in res["blocking"])
    # try/except sentinel pattern is checked for the expected handler only.
    code = (
        "from tpkg.mod import fn\n"
        "def test_x():\n"
        "    try:\n"
        "        fn([], limit=0)\n"
        "        assert False, 'should raise'\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    assert _check(code)["ok"] is True


def test_exception_hierarchy_allows_parent_catch_but_not_unrelated():
    contract = {
        "exports": [
            {"module": "tpkg.mod", "symbol": "fn", "kind": "function",
             "signature": "fn(x)", "returns": "int",
             "parameters": {"x": "value"},
             "raises": ["ValidationError: invalid x"],
             "behavior": [], "contract_refs": []},
            {"module": "tpkg.mod", "symbol": "ValidationError",
             "kind": "exception", "signature": "ValidationError()",
             "bases": ["ValueError"], "returns": "", "parameters": {},
             "raises": [], "behavior": [], "contract_refs": []},
        ]
    }
    ok = _check(
        "import pytest\nfrom tpkg.mod import fn\n"
        "def test_x():\n    with pytest.raises(ValueError):\n        fn(0)\n",
        contract=contract)
    assert ok["ok"] is True, ok
    bad = _check(
        "import pytest\nfrom tpkg.mod import fn\n"
        "def test_x():\n    with pytest.raises(KeyError):\n        fn(0)\n",
        contract=contract)
    assert bad["ok"] is False
    assert any(x["rule"] == "unexpected_exception_class"
               for x in bad["blocking"])


def test_rejects_unstated_return_assertion_for_empty_returns():
    code = (
        "from tpkg.mod import mutate\n"
        "def test_x():\n"
        "    assert mutate([]) is None\n"
    )
    res = _check(code)
    assert res["ok"] is False
    assert any(x["rule"] == "unstated_return_assertion"
               for x in res["blocking"])
    code2 = (
        "from tpkg.mod import mutate\n"
        "def test_x():\n"
        "    out = mutate([])\n"
        "    assert out is None\n"
    )
    res2 = _check(code2)
    assert any(x["rule"] == "unstated_return_assertion"
               for x in res2["blocking"])
    # declared return assertion is accepted.
    code3 = "from tpkg.mod import pure\n" \
            "def test_x():\n    assert pure(3) == 3\n"
    assert _check(code3)["ok"] is True


def test_rejects_calling_declared_constant():
    code = (
        "from tpkg.mod import RANKS\n"
        "def test_x():\n"
        "    assert RANKS() == 1\n"
    )
    res = _check(code)
    assert res["ok"] is False
    assert any(x["rule"] == "calling_non_callable" for x in res["blocking"])


def test_conformance_diagnostics_are_pure_and_structured():
    res = _check(
        "from tpkg.mod import fn\n\ndef test_x():\n    assert fn(1, bad=1) == 1\n")
    assert res["ok"] is False
    assert isinstance(res["blocking"], list)
    assert isinstance(res["warnings"], list)
    assert res["checked_tests"] == 1
    assert "rule" in res["blocking"][0] and "message" in res["blocking"][0]
    assert not any("workspace" in str(v).lower() for v in res.values())
