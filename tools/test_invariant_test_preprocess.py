"""CPU tests for deterministic test preprocessing (structured/param + imports)."""
from __future__ import annotations

import ast

from harness.invariant.support import test_preprocess as tp

CONTRACT = {
    "exports": [{
        "module": "tpkg.mod", "symbol": "fn", "kind": "function",
        "signature": "fn(x)", "parameters": {"x": "x"}, "returns": "int",
        "raises": [], "behavior": [], "contract_refs": [],
    }],
}


def test_structured_parametrize_renders_valid_decorator_code():
    tests = [{
        "name": "test_matrix", "kind": "property",
        "intent": "I1:clause:1", "covers": ["I1:clause:1"],
        "group": "matrix",
        "parametrize": {
            "params": ["items", "expected"],
            "rows": [
                {"args": [["A", 50], {"A": 50}], "id": "single"},
                {"args": [[], {}], "id": "empty"},
            ],
        },
        "code": "from tpkg.mod import fn\n\n"
                "def test_matrix(items, expected):\n"
                "    assert fn(items) == expected\n",
    }]
    res = tp.preprocess_public_tests(tests, CONTRACT)
    assert res["issues"] == []
    assert res["changed"] == ["test_matrix"]
    code = res["tests"][0]["code"]
    ast.parse(code)
    assert "@pytest.mark.parametrize" in code
    assert '"items, expected"' in code
    assert "ids=[\"single\", \"empty\"]" in code
    assert res["tests"][0].get("parametrize") is None


def test_structured_parametrize_rejects_bad_rows_and_conflicts():
    bad = [{
        "name": "test_bad",
        "parametrize": {"params": ["a", "b"],
                        "rows": [{"args": [1, 2, 3]}]},
        "code": "def test_bad(a, b):\n    assert a != b\n",
    }]
    res = tp.preprocess_public_tests(bad, CONTRACT)
    assert any(x["rule"] == "structured_parametrize_invalid"
               for x in res["issues"])
    conflict = [{
        "name": "test_conflict",
        "parametrize": {"params": ["a"], "rows": [[1]]},
        "code": ("import pytest\n@pytest.mark.parametrize('a', [1])\n"
                 "def test_conflict(a):\n    assert a == 1\n"),
    }]
    res2 = tp.preprocess_public_tests(conflict, CONTRACT)
    assert any(x["rule"] == "structured_parametrize_conflict"
               for x in res2["issues"])


def test_split_multifunction_tests_preserves_one_function_per_entry():
    code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "\n"
        "def test_first() -> None:\n"
        "    assert f(1) == 1\n"
        "\n"
        "def test_second() -> None:\n"
        "    assert f(2) == 2\n"
    )
    res = tp.split_multifunction_tests([{
        "name": "test_first", "kind": "property", "code": code,
        "covers": ["I1:clause:1"], "intent": "I1:clause:1",
    }])
    assert [t["name"] for t in res["tests"]] == ["test_first", "test_second"]
    for entry in res["tests"]:
        tree = ast.parse(entry["code"])
        defs = [n.name for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        assert [d for d in defs if d.startswith("test_")] == [entry["name"]]
        assert "from pkg.mod import f" in entry["code"]
        assert entry.get("covers") == ["I1:clause:1"]
        assert entry.get("intent") == "I1:clause:1"


def test_normalizes_only_unambiguous_placeholder_imports():
    tests = [
        {"name": "test_ok", "code": (
            "from your_module import fn\n"
            "def test_ok():\n    assert fn(1) == 1\n")},
        {"name": "test_unknown", "code": (
            "from your_module import missing\n"
            "def test_unknown():\n    assert missing == 1\n")},
        {"name": "test_private", "code": (
            "from your_module import _hidden\n"
            "def test_private():\n    assert _hidden == 1\n")},
    ]
    res = tp.normalize_contract_imports(tests, CONTRACT)
    assert "from tpkg.mod import fn" in res["tests"][0]["code"]
    assert len(res["normalizations"]) == 1
    assert res["normalizations"][0]["test"] == "test_ok"
    assert "your_module" in res["tests"][1]["code"]
    assert "your_module" in res["tests"][2]["code"]
