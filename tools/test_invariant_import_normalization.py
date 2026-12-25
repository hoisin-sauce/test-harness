"""CPU tests for mechanical test-import normalization."""
from __future__ import annotations

from pathlib import Path

import invariant_tests as it


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "RANK = {'a': 1}\n\n\ndef helper(x):\n    return x\n\n\n"
        "class Box:\n    pass\n", encoding="utf-8")
    return ws


def _inv(target: str = "mypkg.core:helper") -> dict:
    return it.normalize_invariants([{"id": "I1", "statement": "x",
                                     "target": target}])[0]


def test_rewrites_placeholder_module_and_missing_symbol(tmp_path):
    ws = _ws(tmp_path)
    code = (
        "from your_module import helper\n\n"
        "def test_x():\n"
        "    assert helper(RANK['a']) == 1\n"
        "    assert Box is Box\n"
    )
    out = it.normalize_test_imports(code, _inv(), ws)
    assert "from mypkg.core import" in out
    assert "your_module" not in out
    assert "RANK" in out and "Box" in out
    # the rewritten code must parse and keep the test
    assert it.ast_problems(out) == []


def test_injects_pytest_import(tmp_path):
    ws = _ws(tmp_path)
    code = (
        "from mypkg.core import helper\n\n"
        "def test_err():\n"
        "    with pytest.raises(ValueError):\n"
        "        helper(1)\n"
    )
    out = it.normalize_test_imports(code, _inv(), ws)
    assert out.startswith("import pytest\n")
    assert "import pytest" in out


def test_no_change_when_imports_correct(tmp_path):
    ws = _ws(tmp_path)
    code = (
        "from mypkg.core import helper\n\n"
        "def test_x():\n"
        "    assert helper(1) == 1\n"
    )
    assert it.normalize_test_imports(code, _inv(), ws) == code


def test_relative_stdlib_future_and_package_imports_safe(tmp_path):
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text(
        "from .core import helper\n", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def helper(x):\n    return x\n", encoding="utf-8")
    inv = it.normalize_invariants([{"id": "I1", "statement": "x",
                                    "target": "mypkg.core:helper"}])[0]
    # relative import must not be corrupted
    code = (
        "from .core import helper\n\n"
        "def test_x():\n"
        "    assert helper(1) == 1\n"
    )
    assert it.normalize_test_imports(code, inv, ws) == code
    # stdlib dataclasses import must not be rewritten even if target has `field`
    (ws / "mypkg" / "core.py").write_text(
        "field = 1\n\n\ndef helper(x):\n    return x\n", encoding="utf-8")
    code2 = (
        "from dataclasses import field\n"
        "from mypkg.core import helper\n\n"
        "def test_x():\n"
        "    assert helper(1) == 1 and field is not None\n"
    )
    assert "from dataclasses import field" in it.normalize_test_imports(code2, inv, ws)
    # future import must remain before injected imports
    code3 = (
        "from __future__ import annotations\n\n"
        "from mypkg.core import helper\n\n"
        "def test_x():\n"
        "    assert helper(1) == 1 and field == 1\n"
    )
    out3 = it.normalize_test_imports(code3, inv, ws)
    assert out3.splitlines()[0] == "from __future__ import annotations", out3
    assert "from mypkg.core import field" in out3
    # package __init__ target must use package name (not pkg.__init__)
    invp = it.normalize_invariants([{"id": "I2", "statement": "x",
                                     "target": "mypkg:helper"}])[0]
    # target pkg:helper maps to pkg/__init__.py; import should be from mypkg
    code4 = "def test_x():\n    assert helper(1) == 1\n"
    out4 = it.normalize_test_imports(code4, invp, ws)
    assert "from mypkg import helper" in out4, out4
    assert "mypkg.__init__" not in out4


def test_builtin_named_symbols_not_injected(tmp_path):
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def open(x):\n    return x\n", encoding="utf-8")
    inv = it.normalize_invariants([{"id": "I1", "statement": "x",
                                    "target": "mypkg.core:open"}])[0]
    code = "def test_x(tmp_path):\n    f = open(tmp_path / 'f.txt', 'w')\n    assert f\n"
    out = it.normalize_test_imports(code, inv, ws)
    assert "from mypkg.core import open" not in out


def test_local_defined_name_not_injected(tmp_path):
    ws = _ws(tmp_path)
    code = (
        "from mypkg.core import helper\n\n"
        "def helper(x):\n    return x + 1\n\n\n"
        "def test_x():\n"
        "    assert helper(1) == 2\n"
    )
    out = it.normalize_test_imports(code, _inv(), ws)
    assert out == code
