"""Extra focused tests for docs_builder.py and harness_gui.py helpers/flows.

Covers AST scanning edge cases, Markdown/HTML/Qt rendering, CLI/persistence
behaviour, pure GUI config helpers, and offscreen GUI flows not exercised by
the existing suites.  CPU-only, deterministic, no real process/model launches.
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import docs_builder as db  # noqa: E402
import gui_config as gc  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QTextCursor  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QDialog, QPushButton, QTreeWidgetItem,
)

import harness_gui as hg  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def win(qapp):
    w = hg.MainWindow()
    yield w
    try:
        w._timer.stop()
        w._debounce.stop()
    except Exception:
        pass
    w.close()
    qapp.processEvents()


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def _make_repo(tmp_path: Path, files: dict[str, str], pkg: str = "pkg") -> Path:
    repo = tmp_path / "repo"
    for rel, text in files.items():
        _write(repo / pkg / rel, text)
    return repo


# ===========================================================================
# docs_builder.py: AST scanning / summaries / extraction
# ===========================================================================

def test_slugify_and_symbol_anchor_variants():
    assert db.slugify("pkg/Mod.py") == "pkg-mod-py"
    assert db.slugify("  A__B...C  ") == "a-b-c"
    assert db.slugify("") == "item"
    assert db.slugify("!!!") == "item"
    assert db.slugify("Éclair Café") == "clair-caf"
    assert db._symbol_anchor("pkg.Mod.run") == "sym-pkg-mod-run"
    assert db._symbol_anchor("A B") == "sym-a-b"


def test_humanize_prefix_verbs_specials_and_fallbacks():
    cases = {
        "__init__": "Initializes the instance.",
        "__repr__": "Returns a developer-readable representation.",
        "main": "Runs the command-line entry point.",
        "get_cache_key": "Gets cache key.",
        "is_ready": "Checks whether ready.",
        "has_items": "Checks whether items.",
        "can_run": "Checks whether run.",
        "should_skip": "Checks whether skip.",
        "to_dict": "Converts to dict.",
        "from_json": "Builds from json.",
        "build_index": "Builds index.",
        "make_thing": "Creates thing.",
        "parse_config": "Parses config.",
        "load_data": "Loads data.",
        "save_file": "Saves file.",
        "dump_json": "Serializes json.",
        "run_job": "Runs job.",
        "validate_input": "Validates input.",
        "fetch_rows": "Fetches rows.",
        "render_page": "Renders page.",
        "format_value": "Formats value.",
        "estimate_tokens": "Estimates tokens.",
        "get": "Gets a value.",
        "fetch": "Gets a value.",
        "set": "Sets a value.",
        "update": "Sets a value.",
        "put": "Stores a value.",
        "store": "Stores a value.",
        "close": "Closes the resource.",
        "shutdown": "Closes the resource.",
        "run": "Runs the operation.",
        "execute": "Runs the operation.",
        "build": "Creates a value.",
        "create": "Creates a value.",
        "make": "Creates a value.",
        "parse": "Parses input into a structured value.",
        "load": "Parses input into a structured value.",
        "loads": "Parses input into a structured value.",
        "dump": "Serializes the value.",
        "dumps": "Serializes the value.",
        "serialize": "Serializes the value.",
        "validate": "Validates the value.",
        "verify": "Validates the value.",
        "reset": "Clears the state.",
        "clear": "Clears the state.",
        "start": "Starts the operation.",
        "begin": "Starts the operation.",
        "stop": "Stops the operation.",
        "end": "Stops the operation.",
        "parseConfig": "Implements parse config.",
        "_private_helper": "Implements private helper.",
        "___": "Implements the operation.",
        "load_": "Parses input into a structured value.",
    }
    for name, expected in cases.items():
        assert db._humanize(name) == expected, name


def test_params_of_all_parameter_kinds_and_signature():
    src = (
        "async def f(a, /, b: int = 2, *args: str, c, d: float = 1.5, **kw: object) -> list[int]:\n"
        '    """Doc."""\n'
    )
    node = ast.parse(src).body[0]
    entry = db._function_entry(node, "mod", "function")
    params = entry["parameters"]
    assert [(p["name"], p["kind"]) for p in params] == [
        ("a", "positional"), ("b", "positional"), ("*args", "vararg"),
        ("c", "keyword-only"), ("d", "keyword-only"), ("**kw", "kwarg"),
    ]
    by_name = {p["name"]: p for p in params}
    assert by_name["a"] == {"name": "a", "annotation": "", "default": "", "kind": "positional"}
    assert by_name["b"]["annotation"] == "int" and by_name["b"]["default"] == "2"
    assert by_name["*args"]["annotation"] == "str" and by_name["*args"]["default"] == ""
    assert by_name["c"]["annotation"] == "" and by_name["c"]["default"] == ""
    assert by_name["d"]["annotation"] == "float" and by_name["d"]["default"] == "1.5"
    assert by_name["**kw"]["annotation"] == "object" and by_name["**kw"]["default"] == ""
    assert entry["signature"] == (
        "async def f(a, b: int = 2, *args: str, c, d: float = 1.5, **kw: object) -> list[int]")
    assert entry["async"] is True
    assert entry["returns"] == "list[int]"
    assert entry["public"] is True

    # positional-only defaults align with the right-most positional args
    node2 = ast.parse("def g(a, /, b=2, *, c=3):\n    pass\n").body[0]
    params2 = db._params_of(node2)
    assert [(p["name"], p["default"], p["kind"]) for p in params2] == [
        ("a", "", "positional"), ("b", "2", "positional"),
        ("c", "3", "keyword-only"),
    ]
    assert db._param_text(params2) == "a, b = 2, c = 3"


def test_infer_function_summary_decorators_returns_and_untyped():
    src = (
        "@staticmethod\n"
        "def make(x: int) -> str:\n"
        "    pass\n"
        "@property\n"
        "def get_value(self) -> int:\n"
        "    pass\n"
        "@classmethod\n"
        'def from_text(cls, text: str = "x"):\n'
        "    pass\n"
        "def plain():\n"
        "    pass\n"
        "def untyped(self, a, b=2):\n"
        "    pass\n"
    )
    tree = ast.parse(src)
    funcs = {n.name: n for n in tree.body}
    assert db.infer_function_summary(funcs["make"]) == (
        "Static method: Creates a value. Parameters: x (int). Returns str.")
    assert db.infer_function_summary(funcs["get_value"]) == (
        "Property: gets value. Returns int.")
    assert db.infer_function_summary(funcs["from_text"]) == (
        "Class method: Builds from text. Parameters: text (str) = 'x'.")
    assert db.infer_function_summary(funcs["plain"]) == "Implements plain."
    assert db.infer_function_summary(funcs["untyped"]) == (
        "Implements untyped. Parameters: a, b = 2.")


def test_function_entry_docstring_async_private_and_positions():
    src = (
        "def documented(a: int = 1) -> str:\n"
        '    """First line summary.\n'
        "\n"
        "    More details.\n"
        '    """\n'
        "    return str(a)\n"
        "\n"
        "def _private():\n"
        "    pass\n"
        "\n"
        "class C:\n"
        "    def __init__(self):\n"
        "        pass\n"
    )
    tree = ast.parse(src)
    documented = db._function_entry(tree.body[0], "demo.mod", "function")
    assert documented["kind"] == "function"
    assert documented["name"] == "documented"
    assert documented["id"] == documented["qualname"] == "demo.mod.documented"
    assert documented["signature"] == "def documented(a: int = 1) -> str"
    assert documented["doc"].startswith("First line summary.")
    assert "More details." in documented["doc"]
    assert documented["summary"] == "First line summary."
    assert documented["generated"] is False
    assert documented["public"] is True
    assert documented["returns"] == "str"
    assert documented["lineno"] == 1 and documented["end_lineno"] == 6
    assert documented["parameters"][0]["annotation"] == "int"
    assert documented["parameters"][0]["default"] == "1"

    private = db._function_entry(tree.body[1], "demo.mod", "function")
    assert private["public"] is False
    assert private["generated"] is True and private["doc"] == ""
    assert private["summary"] == "Implements private."
    assert private["signature"] == "def _private()"

    cls = db._class_entry(tree.body[2], "demo.mod")
    init = cls["methods"][0]
    assert init["name"] == "__init__" and init["public"] is True
    assert init["generated"] is True
    assert init["summary"] == "Initializes the instance."
    assert init["id"] == "demo.mod.C.__init__"
    assert init["kind"] == "method"


def test_class_entry_fields_attrs_bases_decorators_and_visibility():
    src = (
        "@dataclass(frozen=True)\n"
        "class Thing(Base, mixins.Mixin[int]):\n"
        '    """Thing docs."""\n'
        "    x: int\n"
        '    y: str = "a"\n'
        "    __private__ = 1\n"
        "    _priv = 2\n"
        "    pub = 3\n"
        "    A1 = A2 = 4\n"
        "    T1, T2 = 1, 2\n"
        "    class Inner:\n"
        "        pass\n"
        "    def method(self):\n"
        "        pass\n"
        "\n"
        "class _Hidden:\n"
        "    pass\n"
    )
    tree = ast.parse(src)
    cls = db._class_entry(tree.body[0], "demo.mod")
    assert cls["kind"] == "class"
    assert cls["name"] == "Thing"
    assert cls["id"] == cls["qualname"] == "demo.mod.Thing"
    assert cls["signature"] == "class Thing(Base, mixins.Mixin[int])"
    assert cls["bases"] == ["Base", "mixins.Mixin[int]"]
    assert cls["decorators"] == ["dataclass(frozen=True)"]
    assert cls["doc"] == "Thing docs."
    assert cls["summary"] == "Thing docs."
    assert cls["generated"] is False and cls["public"] is True
    assert [(f["name"], f["type"], f["default"]) for f in cls["fields"]] == [
        ("x", "int", ""), ("y", "str", "'a'")]
    assert [a["name"] for a in cls["attributes"]] == ["_priv", "pub", "A1", "A2"]
    assert [a["default"] for a in cls["attributes"]] == ["2", "3", "4", "4"]
    assert [m["name"] for m in cls["methods"]] == ["method"]
    assert cls["methods"][0]["kind"] == "method"
    assert cls["lineno"] == 2 and cls["end_lineno"] == 14

    hidden = db._class_entry(tree.body[1], "demo.mod")
    assert hidden["public"] is False
    assert hidden["summary"] == "Class _Hidden."
    assert hidden["generated"] is True


def test_infer_class_summary_fields_truncation_and_attrs():
    lines = ["class Big:"]
    for i in range(12):
        lines.append(f"    f{i}: int")
    lines.append('    named: str = "x"')
    lines += ["    pub = 1", "    _hidden = 2", "    a2 = 3", "    a3 = 4",
              "    a4 = 5", "    a5 = 6", "    a6 = 7", "    a7 = 8"]
    # replace the first class definition with one having 12 fields + named = 13
    src = "\n".join(lines) + "\n"
    node = ast.parse(src).body[0]
    fields, attrs = db._class_fields(node)
    assert len(fields) == 13
    summary = db.infer_class_summary(node, [], fields, attrs, [])
    assert summary.startswith("Data container with 13 field(s): f0 (int), f1 (int), ")
    assert "f9 (int) and 3 more." in summary
    assert "Also defines class attribute(s): pub, a2, a3, a4, a5." in summary
    assert "_hidden" not in summary and "a6" not in summary

    node_default = ast.parse('class D:\n    name: str\n    count: int = 0\n').body[0]
    f2, a2 = db._class_fields(node_default)
    assert db.infer_class_summary(node_default, ["object"], f2, a2, []) == (
        "Data container with 2 field(s): name (str), count (int) = 0.")


def test_infer_class_summary_enum_exception_and_method_truncation():
    enum_src = "@enum.unique\nclass Color(enum.Enum):\n" + "".join(
        f"    M{i} = {i}\n" for i in range(15))
    enum_node = ast.parse(enum_src).body[0]
    ef, ea = db._class_fields(enum_node)
    enum_summary = db.infer_class_summary(enum_node, db._base_names(enum_node), ef, ea, [])
    assert enum_summary == (
        "Enumeration with members: M0, M1, M2, M3, M4, M5, M6, M7, M8, M9, M10, M11.")

    exc_node = ast.parse("class MyError(ValueError, errors.CustomError):\n    pass\n").body[0]
    assert db.infer_class_summary(exc_node, db._base_names(exc_node), [], [], []) == (
        "Exception type derived from ValueError, errors.CustomError.")

    methods = "\n".join(f"    def m{i}(self):\n        pass" for i in range(11))
    svc_src = "class Service:\n" + methods + "\n    def _private(self):\n        pass\n"
    svc = ast.parse(svc_src).body[0]
    mlist = [db._function_entry(s, "demo.mod.Service", "method") for s in svc.body
             if isinstance(s, ast.FunctionDef)]
    summary = db.infer_class_summary(svc, [], [], [], mlist)
    assert summary == (
        "Class Service; defines 12 method(s): m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, "
        "and 1 more.")

    child = ast.parse("class Child(Parent):\n    pass\n").body[0]
    assert db.infer_class_summary(child, ["Parent"], [], [], []) == (
        "Class Child extending Parent.")


def test_parse_module_imports_constants_annotations_and_truncation(tmp_path):
    big = '"' + "x" * 200 + '"'
    src = (
        "from __future__ import annotations\n"
        "import os\n"
        "import os.path as osp\n"
        "from . import sibling\n"
        "\n"
        "COUNT = compute()\n"
        "_HIDDEN = 1\n"
        "lower = 1\n"
        "_items = [1, 2]\n"
        "items = [1, 2]\n"
        "LIMIT: int = 5\n"
        "NO_VALUE: int\n"
        f"BIG = {big}\n"
        "A = B = 3\n"
        "C, D = 1, 2\n"
        "\n"
        "def f():\n"
        "    import json\n"
        "    return json\n"
    )
    p = _write(tmp_path / "demo" / "mod.py", src)
    mod = db.parse_module(tmp_path, p, "demo")
    assert mod["path"] == "demo/mod.py"
    assert mod["module"] == "demo.mod"
    assert mod["name"] == "mod.py"
    assert mod["package"] == "demo"
    assert mod["module_id"] == "mod-demo-mod-py"
    assert mod["lines"] == len(src.splitlines())
    assert mod["chars"] == len(src)
    assert mod["parse_error"] == "" and mod["doc"] == ""
    assert mod["generated"] is True
    assert mod["imports"] == [
        "from __future__ import annotations", "import os",
        "import os.path as osp", "from . import sibling"]
    consts = {c["name"]: c for c in mod["constants"]}
    assert list(consts) == ["COUNT", "_HIDDEN", "lower", "items", "LIMIT",
                            "NO_VALUE", "BIG", "A", "B"]
    assert consts["COUNT"]["value"] == "compute()"
    assert consts["_HIDDEN"]["value"] == "1"
    assert consts["lower"]["value"] == "1"
    assert consts["items"]["value"] == "[1, 2]"
    assert consts["LIMIT"]["annotation"] == "int" and consts["LIMIT"]["value"] == "5"
    assert consts["NO_VALUE"]["annotation"] == "int" and consts["NO_VALUE"]["value"] == ""
    assert consts["BIG"]["value"] == "'" + "x" * 156 + "..."
    assert len(consts["BIG"]["value"]) == 160
    assert consts["A"]["value"] == consts["B"]["value"] == "3"
    assert "C" not in consts and "D" not in consts and "_items" not in consts
    assert mod["summary"] == (
        f"Module demo.mod ({len(src.splitlines())} lines) exposes "
        "1 function(s): f.")


def test_parse_module_summary_generated_truncation_and_no_public(tmp_path):
    src = []
    for i in range(10):
        src.append(f"class C{i}:\n    pass\n")
    for i in range(10):
        src.append(f"def f{i}():\n    pass\n")
    src.append("class _Private:\n    pass\n")
    src.append("def _hidden():\n    pass\n")
    text = "\n".join(src)
    repo = tmp_path
    p = _write(repo / "demo" / "many.py", text)
    mod = db.parse_module(repo, p, "demo")
    assert mod["generated"] is True
    assert mod["summary"] == (
        f"Module demo.many ({len(text.splitlines())} lines) exposes "
        "10 class(es): C0, C1, C2, C3, C4, C5, C6, C7...; "
        "10 function(s): f0, f1, f2, f3, f4, f5, f6, f7....")
    assert len(mod["classes"]) == 11 and len(mod["functions"]) == 11

    empty = _write(repo / "demo" / "empty.py", "")
    em = db.parse_module(repo, empty, "demo")
    assert em["lines"] == 0 and em["chars"] == 0
    assert em["summary"] == "Module demo.empty (0 lines) exposes no public definitions."
    assert em["generated"] is True and em["classes"] == [] and em["functions"] == []

    only_priv = _write(repo / "demo" / "priv.py", "def _x():\n    pass\n")
    pm = db.parse_module(repo, only_priv, "demo")
    assert "no public definitions" in pm["summary"]

    doc = _write(repo / "demo" / "doc.py",
                 '"""First summary line.\n\nSecond paragraph."""\n\nX = 1\n')
    dm = db.parse_module(repo, doc, "demo")
    assert dm["generated"] is False
    assert dm["summary"] == "First summary line."
    assert dm["doc"] == "First summary line.\n\nSecond paragraph."


def test_parse_module_syntax_error_and_analyze_repo_includes_bad_files(tmp_path):
    repo = _make_repo(tmp_path, {
        "__init__.py": '"""Pkg."""\n',
        "bad.py": "def broken(:\n    pass\n",
        "empty.py": "",
    })
    bad = db.parse_module(repo, repo / "pkg" / "bad.py", "pkg")
    assert bad["parse_error"].startswith("SyntaxError: ")
    assert "(line 1)" in bad["parse_error"]
    assert bad["summary"].startswith("Module pkg/bad.py could not be parsed: ")
    assert bad["generated"] is True
    assert bad["classes"] == [] and bad["functions"] == [] and bad["constants"] == []
    assert bad["source"] == "def broken(:\n    pass\n"
    assert bad["module_id"] == "mod-pkg-bad-py"

    data = db.analyze_repo(repo, "pkg", title="Bad Repo")
    assert [m["path"] for m in data["modules"]] == [
        "pkg/__init__.py", "pkg/bad.py", "pkg/empty.py"]
    assert data["stats"]["modules"] == 3
    assert data["stats"]["total_items"] == 3
    assert data["stats"]["documented"] == 1
    assert data["stats"]["generated"] == 2
    search = {e["module"]: e for e in data["search_index"]}
    assert "could not be parsed" in search["pkg/bad.py"]["text"]
    out = tmp_path / "out"
    db.build_docs(repo, out, package="pkg")
    html_text = (out / "index.html").read_text(encoding="utf-8")
    md = (out / "API_REFERENCE.md").read_text(encoding="utf-8")
    assert "Parse problem: SyntaxError" in html_text
    assert "> Parse error: SyntaxError" in md


def test_parse_module_paths_and_nested_subpackages(tmp_path):
    repo = _make_repo(tmp_path, {
        "__init__.py": '"""Pkg."""\n',
        "sub/__init__.py": '"""Sub."""\n',
        "sub/mod.py": "def f():\n    pass\n",
        "top.py": "def g():\n    pass\n",
    })
    mod = db.parse_module(repo, repo / "pkg" / "sub" / "mod.py", "pkg")
    assert mod["path"] == "pkg/sub/mod.py"
    assert mod["module"] == "pkg.sub.mod"
    assert mod["package"] == "pkg/sub"
    assert mod["module_id"] == "mod-pkg-sub-mod-py"
    top = db.parse_module(repo, repo / "pkg" / "top.py", "pkg")
    assert top["package"] == "pkg" and top["module"] == "pkg.top"
    data = db.analyze_repo(repo, "pkg")
    assert [m["path"] for m in data["modules"]] == [
        "pkg/__init__.py", "pkg/sub/__init__.py", "pkg/sub/mod.py", "pkg/top.py"]
    assert [m["package"] for m in data["modules"]] == [
        "pkg", "pkg/sub", "pkg/sub", "pkg"]


def test_analyze_repo_package_fallback_and_missing(tmp_path):
    repo = tmp_path / "myrepo"
    _write(repo / "__init__.py", '"""Root package."""\n')
    _write(repo / "mod.py", "def f():\n    pass\n")
    data = db.analyze_repo(repo, "does_not_exist")
    assert data["meta"]["package"] == "myrepo"
    assert data["meta"]["package_dir"] == str(repo)
    assert [m["path"] for m in data["modules"]] == ["__init__.py", "mod.py"]
    assert data["modules"][1]["package"] == "."

    # a directory with top-level .py files also works as a package root
    repo2 = tmp_path / "flat"
    _write(repo2 / "a.py", "X = 1\n")
    data2 = db.analyze_repo(repo2, "nope")
    assert data2["meta"]["package"] == "flat"
    assert [m["path"] for m in data2["modules"]] == ["a.py"]

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="package directory not found"):
        db.analyze_repo(empty, "nope")


def test_analyze_repo_stats_search_index_public_filter_and_determinism(tmp_path):
    repo = _make_repo(tmp_path, {
        "__init__.py": '"""Package init."""\n',
        "mod.py": (
            "class A:\n"
            "    def run(self):\n"
            '        """Run it."""\n'
            "    def _hidden(self):\n"
            "        pass\n"
            "\n"
            "def helper():\n"
            '    """Helps."""\n'
            "def _secret():\n"
            "    pass\n"
            "def plain():\n"
            '    """' + "z" * 600 + '"""\n'
        ),
        "__pycache__/ignored.py": "def nope():\n    pass\n",
    })
    data = db.analyze_repo(repo, "pkg", title="T")
    stats = data["stats"]
    assert stats["modules"] == 2
    assert stats["classes"] == 1
    assert stats["functions"] == 3
    assert stats["methods"] == 2
    assert stats["total_items"] == 8
    assert stats["documented"] == 4  # init module, run, helper, plain
    assert stats["generated"] == 4
    assert stats["coverage_pct"] == 50.0
    assert stats["lines"] == sum(m["lines"] for m in data["modules"])
    assert isinstance(stats["elapsed_s"], float)

    index = data["search_index"]
    by_key = {(e["kind"], e["name"]): e for e in index}
    assert len(index) == 6
    assert ("module", "__init__.py") in by_key
    assert ("module", "mod.py") in by_key
    assert ("class", "A") in by_key
    assert ("method", "A.run") in by_key
    assert ("method", "A._hidden") not in by_key
    assert ("function", "helper") in by_key and ("function", "plain") in by_key
    assert ("function", "_secret") not in by_key
    assert by_key[("class", "A")]["anchor"] == "sym-pkg-mod-a"
    assert by_key[("method", "A.run")]["anchor"] == "sym-pkg-mod-a-run"
    assert by_key[("function", "helper")]["anchor"] == "sym-pkg-mod-helper"
    assert by_key[("module", "mod.py")]["anchor"] == ""
    assert len(by_key[("function", "plain")]["text"]) == 400
    assert "z" * 50 in by_key[("function", "plain")]["text"]

    again = db.analyze_repo(repo, "pkg", title="T")
    assert again["modules"] == data["modules"]
    assert again["search_index"] == data["search_index"]
    assert {k: v for k, v in again["stats"].items() if k != "elapsed_s"} == {
        k: v for k, v in stats.items() if k != "elapsed_s"}
    assert "__pycache__" not in json.dumps([m["path"] for m in data["modules"]])


def test_analyze_repo_multiple_codebases_in_one_run(tmp_path):
    repo_a = tmp_path / "a"
    _write(repo_a / "pkg_a" / "__init__.py", "")
    _write(repo_a / "pkg_a" / "alpha.py", "def alpha():\n    pass\n")
    repo_b = tmp_path / "b"
    _write(repo_b / "pkg_b" / "__init__.py", "")
    _write(repo_b / "pkg_b" / "beta.py", "class Beta:\n    pass\n")
    out_a, out_b = tmp_path / "docs_a", tmp_path / "docs_b"
    sum_a = db.build_docs(repo_a, out_a, package="pkg_a", title="Alpha Docs")
    sum_b = db.build_docs(repo_b, out_b, package="pkg_b", title="Beta Docs")
    assert sum_a["stats"]["modules"] == 2 and sum_b["stats"]["modules"] == 2
    assert sum_a["stats"]["functions"] == 1 and sum_b["stats"]["classes"] == 1
    data_a = db.load_docs_index(out_a)
    data_b = db.load_docs_index(out_b)
    assert data_a["meta"]["title"] == "Alpha Docs"
    assert data_b["meta"]["title"] == "Beta Docs"
    assert [m["path"] for m in data_a["modules"]] == ["pkg_a/__init__.py", "pkg_a/alpha.py"]
    assert [m["path"] for m in data_b["modules"]] == ["pkg_b/__init__.py", "pkg_b/beta.py"]
    assert "Alpha Docs" in (out_a / "index.html").read_text(encoding="utf-8")
    assert "Beta Docs" in (out_b / "index.html").read_text(encoding="utf-8")


def test_build_docs_outputs_metadata_and_no_source(tmp_path):
    repo = _make_repo(tmp_path, {
        "__init__.py": '"""Pkg."""\n',
        "mod.py": 'def f(x: int = 1) -> int:\n    """Returns x."""\n    return x\n',
    })
    out = tmp_path / "nested" / "docs"
    summary = db.build_docs(repo, out, package="pkg")
    assert sorted(p.name for p in out.iterdir()) == [
        "API_REFERENCE.md", "docs_index.json", "index.html"]
    assert set(summary) == {"out_dir", "index_html", "api_reference",
                            "docs_index", "stats", "elapsed_s"}
    assert summary["out_dir"] == str(out)
    assert summary["index_html"] == str(out / "index.html")
    assert summary["api_reference"] == str(out / "API_REFERENCE.md")
    assert summary["docs_index"] == str(out / "docs_index.json")
    raw = (out / "docs_index.json").read_text(encoding="utf-8")
    assert raw.startswith('{\n "meta": {\n')
    data = json.loads(raw)
    assert set(data) == {"meta", "stats", "modules", "search_index"}
    assert set(data["meta"]) == {"title", "package", "repo", "package_dir",
                                 "generated_at", "generator", "version"}
    assert data["meta"]["title"] == "pkg Codebase Documentation"
    assert data["meta"]["package"] == "pkg"
    assert data["meta"]["repo"] == str(repo)
    assert data["meta"]["package_dir"] == str(repo / "pkg")
    assert data["meta"]["generator"] == "tools/docs_builder.py"
    assert data["meta"]["version"] == 1
    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$",
                    data["meta"]["generated_at"])
    mod = next(m for m in data["modules"] if m["path"] == "pkg/mod.py")
    assert set(mod) == {
        "path", "module", "name", "package", "lines", "chars", "doc", "summary",
        "generated", "classes", "functions", "constants", "parse_error",
        "imports", "source", "module_id"}
    assert "def f" in mod["source"]
    assert "def f" in (out / "index.html").read_text(encoding="utf-8")

    out2 = tmp_path / "docs_nosrc"
    db.build_docs(repo, out2, package="pkg", title="Custom Title",
                  write_source=False)
    data2 = db.load_docs_index(out2)
    assert data2["meta"]["title"] == "Custom Title"
    assert all(m["source"] == "" for m in data2["modules"])
    assert "Custom Title" in (out2 / "index.html").read_text(encoding="utf-8")
    assert "# Custom Title" in (out2 / "API_REFERENCE.md").read_text(encoding="utf-8")
    assert "def f" in (out2 / "index.html").read_text(encoding="utf-8")
    assert "def f" in (out2 / "API_REFERENCE.md").read_text(encoding="utf-8")


def test_load_docs_index_missing_invalid_directory_and_roundtrip(tmp_path):
    assert db.load_docs_index(tmp_path / "missing") is None
    bad = tmp_path / "bad"
    _write(bad / "docs_index.json", "{not json")
    assert db.load_docs_index(bad) is None
    dir_case = tmp_path / "dir_case"
    (dir_case / "docs_index.json").mkdir(parents=True)
    assert db.load_docs_index(dir_case) is None
    good = tmp_path / "good"
    _write(good / "docs_index.json", json.dumps({"meta": {"title": "X"}}))
    assert db.load_docs_index(good) == {"meta": {"title": "X"}}


def test_docs_need_refresh_mtime_and_missing_package(tmp_path):
    repo = _make_repo(tmp_path, {"__init__.py": "", "a.py": "X = 1\n"})
    out = tmp_path / "docs"
    assert db.docs_need_refresh(repo, out, "pkg") is True
    idx = _write(out / "docs_index.json", "{}")
    src = repo / "pkg" / "a.py"
    os.utime(idx, (1_000_000_100, 1_000_000_100))
    for py in (repo / "pkg").rglob("*.py"):
        os.utime(py, (1_000_000_000, 1_000_000_000))
    assert db.docs_need_refresh(repo, out, "pkg") is False
    os.utime(src, (1_000_000_200, 1_000_000_200))
    assert db.docs_need_refresh(repo, out, "pkg") is True
    os.utime(src, (1_000_000_000, 1_000_000_000))
    assert db.docs_need_refresh(repo, out, "missing_pkg") is False


def test_cli_main_flags_no_source_and_help_errors(tmp_path, capsys):
    repo = _make_repo(tmp_path, {
        "__init__.py": '"""Pkg."""\n',
        "mod.py": "def f():\n    pass\n",
    })
    out = tmp_path / "cli_docs"
    rc = db.main(["--repo", str(repo), "--package", "pkg", "--out", str(out),
                  "--title", "CLI Docs", "--no-source"])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "documented 2 modules, 0 classes, 1 functions/methods" in stdout
    assert "docs site :" in stdout and "markdown  :" in stdout and "json index:" in stdout
    assert str(out / "index.html") in stdout
    data = db.load_docs_index(out)
    assert data["meta"]["title"] == "CLI Docs"
    assert all(m["source"] == "" for m in data["modules"])

    out2 = tmp_path / "cli_defaults"
    assert db.main(["--repo", str(repo), "--package", "pkg", "--out", str(out2)]) == 0
    assert db.load_docs_index(out2)["meta"]["title"] == "pkg Codebase Documentation"
    capsys.readouterr()

    with pytest.raises(SystemExit) as exc:
        db.main(["--help"])
    assert exc.value.code == 0
    assert "--no-source" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc2:
        db.main(["--definitely-unknown"])
    assert exc2.value.code == 2


# ===========================================================================
# docs_builder.py: syntax highlighting, HTML, Markdown, Qt renderers
# ===========================================================================

def test_highlight_lines_and_source_html_html_escaping():
    src = (
        "def f(x: int = 1) -> str:\n"
        '    """doc"""\n'
        "    # comment <&>\n"
        '    return f"<{x}>"\n'
        "\n"
    )
    lines = db._highlight_lines(src)
    assert len(lines) == 5
    original = src.splitlines()
    for segs, orig in zip(lines, original):
        assert "".join(text for _, text in segs) == orig
    assert lines[4] == [(None, "")]
    assert any(kind == "keyword" and text == "def" for kind, text in lines[0])
    assert any(kind == "defname" and text == "f" for kind, text in lines[0])
    assert any(kind == "string" for kind, _ in lines[1])
    assert any(kind == "comment" and "<&>" in text for kind, text in lines[2])

    html_text = db.source_html_html(src, start_line=5)
    assert html_text.startswith('<pre class="code"><span class="code-lines">')
    assert html_text.endswith("</span></pre>")
    assert '<span class="line"><span class="ln">5</span>' in html_text
    assert '<span class="line"><span class="ln">9</span>' in html_text
    assert 'class="tok-keyword"' in html_text
    assert 'class="tok-string"' in html_text
    assert 'class="tok-comment"' in html_text
    assert "&lt;&amp;&gt;" in html_text
    assert "<&>" not in html_text
    assert "&nbsp;" in html_text
    assert db.source_html_html("") == (
        '<pre class="code"><span class="code-lines"></span></pre>')


def test_source_html_qt_palettes_truncation_and_escaping():
    src = 'x = "<tag>"\ny = 2\nz = 3\n'
    dark = db.source_html_qt(src)
    assert dark.startswith(
        '<pre style="font-family:Consolas,monospace; font-size:9pt; '
        'color:#d4d4d4; background-color:#1b1b1b; padding:8px;">')
    assert "   1  </span>" in dark and "   3  </span>" in dark
    assert "&lt;tag&gt;" in dark and "<tag>" not in dark
    assert 'color:#ce9178;">&quot;&lt;tag&gt;&quot;' in dark or "#ce9178" in dark
    assert "more line(s)" not in dark

    light = db.source_html_qt(src, start_line=10, max_lines=2,
                              palette=db._qt_palette("light"))
    assert "color:#24292f" in light and "background-color:#f6f8fa" in light
    assert "  10  </span>" in light and "  11  </span>" in light
    assert "  12  </span>" not in light
    assert "... 1 more line(s)" in light and "z = 3" not in light
    assert "color:#0a3069" in light  # light string token colour

    contrast = db.source_html_qt(src, palette=db._qt_palette("contrast"))
    assert "color:#ffffff" in contrast and "background-color:#000000" in contrast

    assert "... 3 more line(s)" in db.source_html_qt(src, max_lines=0)
    assert "more line(s)" not in db.source_html_qt(src, max_lines=3)
    assert db.source_html_qt("") == (
        '<pre style="font-family:Consolas,monospace; font-size:9pt; '
        'color:#d4d4d4; background-color:#1b1b1b; padding:8px;"></pre>')
    assert db._qt_pre(src, start_line=10, max_lines=2,
                      pal=db._qt_palette("light")) == light


def test_qt_palette_badge_doc_and_pre():
    for name in ("dark", "light", "contrast"):
        pal = db._qt_palette(name)
        assert set(pal) == set(db._QT_PALETTES["dark"])
        assert set(pal["tok"]) == set(db._QT_PALETTES["dark"]["tok"])
    assert db._qt_palette(None) is db._QT_PALETTES["dark"]
    assert db._qt_palette("UNKNOWN") is db._QT_PALETTES["dark"]
    assert db._qt_palette("LIGHT") is db._QT_PALETTES["light"]

    auto = db._qt_badge(True)
    assert "[AUTO-GENERATED]" in auto and db._QT_PALETTES["dark"]["auto"] in auto
    light_pal = db._qt_palette("light")
    doc_badge = db._qt_badge(False, light_pal)
    assert "[DOCSTRING]" in doc_badge and light_pal["src"] in doc_badge

    assert db._qt_doc("") == ""
    doc = db._qt_doc("Para one line1\nline2\n\nPara <two>", light_pal)
    assert doc.count("<p style=") == 2
    assert "Para one line1<br>line2" in doc
    assert "&lt;two&gt;" in doc and "<two>" not in doc
    assert light_pal["doc"] in doc

    pre = db._qt_pre("a = 1\nb = 2", start_line=3, max_lines=1, pal=light_pal)
    assert "   3  </span>" in pre and "... 1 more line(s)" in pre
    assert light_pal["codebg"] in pre and "b = 2" not in pre


def test_doc_paragraphs_badge_params_and_fields_tables():
    assert db._doc_paragraphs_html("") == ""
    html_text = db._doc_paragraphs_html("  First <x> & y\nline2\n\n\n  Second para  ")
    assert html_text == (
        "<p>First &lt;x&gt; &amp; y<br>line2</p><p>Second para</p>")
    assert "badge-auto" in db._badge(True) and "AUTO-GENERATED" in db._badge(True)
    assert "badge-src" in db._badge(False) and "DOCSTRING" in db._badge(False)

    assert db._params_table_html([]) == ""
    table = db._params_table_html([
        {"name": "a_b", "annotation": "", "default": "", "kind": "positional"},
        {"name": "x", "annotation": "int", "default": "<d>", "kind": "keyword-only"},
    ])
    assert "<th>Parameter</th><th>Type</th><th>Default</th><th>Kind</th>" in table
    assert "<code>a_b</code>" in table and "<td>—</td>" in table
    assert "&lt;d&gt;" in table and "<d>" not in table
    assert "keyword-only" in table

    assert db._fields_table_html([], None) == ""
    long_default = "z" * 100
    fields = [
        {"name": "f1", "type": "int", "default": ""},
        {"name": "f2", "type": "str", "default": '"<v>"'},
    ]
    attrs = [
        {"name": "_private", "default": "1"},
        {"name": "pub", "default": long_default},
    ]
    ftable = db._fields_table_html(fields, attrs)
    assert "<th>Field / attribute</th><th>Type</th><th>Default</th>" in ftable
    assert ftable.count("<tr>") == 4  # header + 2 fields + 1 public attr
    assert "<code>f1</code>" in ftable and "<code>—</code>" in ftable
    assert "&quot;&lt;v&gt;&quot;" in ftable or "&lt;v&gt;" in ftable
    assert "_private" not in ftable
    assert "<code>" + "z" * 80 + "</code>" in ftable
    assert "z" * 81 not in ftable


def test_function_fragment_html_generated_documented_and_escaping(tmp_path):
    repo = _make_repo(tmp_path, {
        "__init__.py": "",
        "mod.py": (
            "def documented(x: int = 1) -> str:\n"
            '    """First line.\n'
            "\n"
            "    Second <b>paragraph</b>.\n"
            '    """\n'
            "    return str(x)\n"
            "\n"
            "def undocumented(a, b=2):\n"
            "    return a + b\n"
        ),
    })
    mod = db.parse_module(repo, repo / "pkg" / "mod.py", "pkg")
    lines = mod["source"].splitlines()
    doc_fn = next(f for f in mod["functions"] if f["name"] == "documented")
    auto_fn = next(f for f in mod["functions"] if f["name"] == "undocumented")
    frag = db._function_fragment_html(doc_fn, lines)
    assert 'id="sym-pkg-mod-documented"' in frag
    assert 'data-line="1"' in frag
    assert "badge-src" in frag and "DOCSTRING" in frag
    assert "line 1</span>" in frag
    assert "<p>First line.</p>" in frag
    assert "&lt;b&gt;paragraph&lt;/b&gt;" in frag and "<b>paragraph</b>" not in frag
    assert "inferred" not in frag
    assert '<table class="params">' in frag and "<code>x</code>" in frag
    assert "<td>int</td>" in frag and "<td>1</td>" in frag
    assert "Returns:</strong> <code>str</code>" in frag
    assert '<details class="src">' in frag
    assert "def documented" in frag and "def undocumented" not in frag

    frag_auto = db._function_fragment_html(auto_fn, lines)
    assert "badge-auto" in frag_auto and "AUTO-GENERATED" in frag_auto
    assert '<p class="inferred">Implements undocumented. Parameters: a, b = 2.</p>' in frag_auto
    assert "Returns:" not in frag_auto
    assert "def undocumented" in frag_auto
    # no source lines -> no source excerpt details
    assert '<details class="src">' not in db._function_fragment_html(auto_fn, [])


def test_module_fragment_html_sections_constants_classes_and_source(tmp_path):
    repo = _make_repo(tmp_path, {
        "__init__.py": "",
        "mod.py": (
            '"""Module summary."""\n'
            "import os\n"
            "LIMIT: int = 3\n"
            'CONST = "<x>"\n'
            "@deco\n"
            "class C(Base):\n"
            '    """C doc."""\n'
            "    field: int = 2\n"
            '    attr = "a"\n'
            "    def run(self):\n"
            '        s = "<tag>"\n'
            "        return s\n"
            "def top():\n"
            "    pass\n"
        ),
    })
    mod = db.parse_module(repo, repo / "pkg" / "mod.py", "pkg")
    frag = db.module_fragment_html(mod)
    assert '<section class="doc-module" id="mod-pkg-mod-py" data-path="pkg/mod.py">' in frag
    assert '<div class="crumb">pkg/mod.py</div>' in frag
    assert "<h1>mod.py</h1>" in frag and '<div class="module-path">pkg.mod</div>' in frag
    assert '<span class="pill">' in frag and "lines</span>" in frag
    assert "1 classes</span>" in frag and "1 functions</span>" in frag
    assert "badge-src" in frag
    assert '<p class="summary">Module summary.</p>' in frag
    assert "<h2>Constants</h2>" in frag
    assert "<code>LIMIT</code>" in frag and "<code>3</code>" in frag
    assert "<code>CONST</code>" in frag and "&lt;x&gt;" in frag and "<x>" not in frag
    assert 'id="sym-pkg-mod-c"' in frag
    assert "class C(Base)" in frag
    assert "Decorators: <code>deco</code>" in frag
    assert "<code>field</code>" in frag and "<code>attr</code>" in frag
    assert 'id="sym-pkg-mod-c-run"' in frag and "<h4>" in frag
    assert "<h2>Functions</h2>" in frag and 'id="sym-pkg-mod-top"' in frag
    assert "<h3>" in frag
    assert '<details class="src module-src" open>' in frag
    assert "Module source · pkg/mod.py" in frag
    assert "&lt;tag&gt;" in frag and "<tag>" not in frag

    broken = dict(mod, parse_error="SyntaxError: bad (line 2)")
    frag2 = db.module_fragment_html(broken)
    assert "Parse problem: SyntaxError: bad (line 2)" in frag2


def test_render_site_html_self_contained_groups_search_escape(tmp_path):
    repo = _make_repo(tmp_path, {
        "__init__.py": '"""Ends </script><script>alert(1)</script>."""\n',
        "sub/__init__.py": '"""Sub package."""\n',
        "sub/mod.py": "def helper():\n    pass\n",
    })
    data = db.analyze_repo(repo, "pkg", title="A <B> & C")
    data = json.loads(json.dumps(data))
    data["stats"]["lines"] = 1234
    html_text = db.render_site_html(data)
    assert html_text.startswith("<!DOCTYPE html>")
    assert "<title>A &lt;B&gt; &amp; C</title>" in html_text
    assert "<h1>A &lt;B&gt; &amp; C</h1>" in html_text
    assert "<style>" in html_text and "<script>" in html_text
    assert "<link" not in html_text and 'src="http' not in html_text
    assert "1,234</b><span>lines documented" in html_text
    # sidebar grouped and sorted by package directory
    pkg_pos = html_text.index("<summary>pkg</summary>")
    sub_pos = html_text.index("<summary>pkg/sub</summary>")
    assert pkg_pos < sub_pos
    assert 'data-target="mod-pkg-sub-mod-py"' in html_text
    assert 'href="#mod-pkg-sub-mod-py"' in html_text
    assert "Sub package." in html_text and "helper" in html_text
    assert "document.querySelectorAll('.card a')" in html_text
    assert 'id="results"' in html_text and 'id="search"' in html_text
    # search index JSON is embedded, parses back and escapes </script>
    match = re.search(r"window\.DOC_SEARCH = (.*?);</script>", html_text, re.S)
    assert match is not None
    embedded = json.loads(match.group(1))
    assert embedded == data["search_index"]
    assert "<\\/script>" in html_text
    assert html_text.count("</script>") == 2
    assert "alert(1)" in match.group(1)
    assert "</script><script>alert" not in html_text
    assert "<\\/script><script>alert(1)<\\/script>" in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text

    # repo-as-package produces the "." package label
    flat = tmp_path / "flat"
    _write(flat / "__init__.py", '"""Flat."""\n')
    flat_data = db.analyze_repo(flat, "missing")
    flat_html = db.render_site_html(flat_data)
    assert "<summary>.</summary>" in flat_html


def test_render_api_markdown_summary_toc_sections_and_escaping(tmp_path):
    repo = _make_repo(tmp_path, {
        "__init__.py": "",
        "mod.py": (
            '"""Module summary.\n'
            "\n"
            'Extra line."""\n'
            "LIMIT = 3\n"
            'PIPE = "a|b"\n'
            "@dataclass\n"
            "class Box:\n"
            "    name: str\n"
            "    count: int = 0\n"
            "    _hidden = 1\n"
            "    attr = 2\n"
            "    def show(self, x: int = 1) -> str:\n"
            '        """Show it."""\n'
            "        return str(x)\n"
            "    def _priv(self):\n"
            "        pass\n"
            "def top(a, b=\"x|y\"):\n"
            '    """Top doc."""\n'
            "def auto(a: int = 1) -> bool:\n"
            "    pass\n"
        ),
        "bad.py": "def broken(:\n    pass\n",
    })
    data = db.analyze_repo(repo, "pkg", title="Demo Docs")
    md = db.render_api_markdown(data)
    stats = data["stats"]
    assert md.startswith("# Demo Docs\n\nGenerated **")
    assert "by `tools/docs_builder.py` from `" in md
    assert "## Summary" in md
    assert f"- Modules: **{stats['modules']}**" in md
    assert f"- Classes: **{stats['classes']}**" in md
    assert (f"- Functions & methods: **{stats['functions'] + stats['methods']}** "
            f"({stats['functions']} functions, {stats['methods']} methods)") in md
    assert f"- Source docstrings: **{stats['documented']}**" in md
    assert f"- Documented lines: **{stats['lines']:,}**" in md
    assert "## Table of contents" in md
    assert "- [`pkg.mod`](#pkgmod) — Module summary." in md
    assert "- [`pkg.bad`](#pkgbad)" in md
    assert "---\n\n## `pkg.mod`" in md
    assert "`pkg/mod.py` · " in md and "1 classes · 2 functions · source docstring" in md
    assert "Module summary.\n\nExtra line." in md
    assert "### Constants" in md
    assert "| `LIMIT` | `3` | 4 |" in md
    assert "| `PIPE` | `'a\\|b'` | 5 |" in md
    assert "### `class Box`" in md
    assert "*auto-generated · line 7*" in md
    assert "> Auto-generated: Data container with 2 field(s): name (str), count (int) = 0. " \
           "Also defines class attribute(s): attr." in md
    assert "| Field / attribute | Type | Default |" in md
    assert "| `name` | `str` | `—` |" in md
    assert "| `count` | `int` | `0` |" in md
    assert "| `attr` | — | `2` |" in md
    assert "_hidden" not in md
    assert "#### `def show(self, x: int = 1) -> str`" in md
    assert "*source docstring · line 12*" in md
    assert "Show it." in md
    assert "| `self` | `—` | `—` | positional |" in md
    assert "| `x` | `int` | `1` | positional |" in md
    assert "**Returns:** `str`" in md
    assert "#### `def _priv(self)`" in md
    assert "> Auto-generated: Implements priv." in md
    assert "### `def top(a, b = 'x|y')`" in md
    assert "| `b` | `—` | `'x\\|y'` | positional |" in md
    assert "Top doc." in md
    assert "### `def auto(a: int = 1) -> bool`" in md
    assert "> Auto-generated: Implements auto. Parameters: a (int) = 1. Returns bool." in md
    assert "**Returns:** `bool`" in md
    assert "> Parse error: SyntaxError:" in md
    assert md.endswith("\n") and not md.endswith("\n\n")
    assert db._md_escape("a|b|c") == "a\\|b\\|c"


def test_qt_module_and_symbol_renderers_themes_and_other_methods(tmp_path):
    repo = _make_repo(tmp_path, {
        "__init__.py": "",
        "mod.py": (
            '"""Module <doc>."""\n'
            "LIMIT = 3\n"
            "class Box:\n"
            '    """Box doc."""\n'
            "    field: int = 2\n"
            '    attr = "' + "a" * 100 + '"\n'
            "    _priv_attr = 1\n"
            "    def show(self, x: int = 1) -> str:\n"
            '        """Show <it>."""\n'
            "        return str(x)\n"
            "    def hide(self):\n"
            "        pass\n"
            "def top():\n"
            "    pass\n"
        ),
    })
    mod = db.parse_module(repo, repo / "pkg" / "mod.py", "pkg")
    light = db.render_qt_module_html(mod, theme="light")
    pal = db._qt_palette("light")
    assert f"background:{pal['bg']}" in light and f"color:{pal['text']}" in light
    assert f"color:{pal['accent']}" in light
    assert "pkg/mod.py" in light and ">mod.py</h1>" in light and ">pkg.mod</p>" in light
    assert "[DOCSTRING]" in light and "[AUTO-GENERATED]" not in light.split("Classes")[0]
    assert "Module &lt;doc&gt;." in light and "Module <doc>." not in light
    assert "Constants" in light and "LIMIT = 3" in light and "(line 2)" in light
    assert ">Classes</h2>" in light and "class Box" in light
    assert "Box doc." in light and "field" in light and "attr" in light
    assert "_priv_attr" not in light.split("Module source")[0]
    assert "Show &lt;it&gt;." in light and "Show <it>." not in light
    assert "Other methods" not in light
    assert ">Functions</h2>" in light and "def top()" in light
    assert "Module source" in light
    dark = db.render_qt_module_html(mod, theme="dark")
    assert "background:#1e1e1e" in dark
    contrast = db.render_qt_module_html(mod, theme="contrast")
    assert "background:#000000" in contrast and "color:#ffffff" in contrast

    parent, sym = db._find_symbol(mod, "pkg.mod.Box")
    assert parent is None and sym is mod["classes"][0]
    parent, sym = db._find_symbol(mod, "pkg.mod.Box.show")
    assert parent is mod["classes"][0] and sym["name"] == "show"
    parent, sym = db._find_symbol(mod, "pkg.mod.top")
    assert parent is None and sym is mod["functions"][0]
    assert db._find_symbol(mod, "missing") == (None, None)

    cls_html = db.render_qt_symbol_html(mod, "pkg.mod.Box", theme="dark")
    assert ">Box</h1>" in cls_html
    assert "class Box" in cls_html and "def show" in cls_html and "def hide" in cls_html
    assert "Other methods" not in cls_html

    meth_html = db.render_qt_symbol_html(mod, "pkg.mod.Box.show", theme="dark")
    assert ">Box.show</h1>" in meth_html
    assert "›" in meth_html and "Box" in meth_html
    assert "Other methods on Box" in meth_html
    assert "def hide(self)" in meth_html
    assert "def show(self" not in meth_html.split("Other methods on Box")[1]
    assert "Show &lt;it&gt;." in meth_html

    fn_html = db.render_qt_symbol_html(mod, "pkg.mod.top", theme="dark")
    assert ">top</h1>" in fn_html and "›" not in fn_html
    assert db.render_qt_symbol_html(mod, "pkg.mod.nope", theme="dark") == \
        db.render_qt_module_html(mod, theme="dark")


def test_qt_symbol_source_excerpt_truncation_and_missing_fallback(tmp_path):
    big = "def big():\n" + "".join(f"    x{i} = {i}\n" for i in range(80))
    repo = _make_repo(tmp_path, {"__init__.py": "", "big.py": big})
    mod = db.parse_module(repo, repo / "pkg" / "big.py", "pkg")
    html_text = db.render_qt_symbol_html(mod, "pkg.big.big", theme="dark")
    assert "... 21 more line(s)" in html_text
    assert "x0" in html_text and "x58" in html_text
    assert "x59" not in html_text and "x79" not in html_text
    # the function's source excerpt is capped at 60 lines, but the module's own
    # full source listing still includes every line
    mod_html = db.render_qt_module_html(mod, theme="dark")
    assert mod_html.count("... 21 more line(s)") == 1
    assert "x79" in mod_html


def test_analyze_repo_unicode_and_ensure_ascii(tmp_path):
    repo = _make_repo(tmp_path, {
        "__init__.py": '"""Café ☕ — 日本語."""\n',
        "mod.py": 'def saluer():\n    """Dit bonjour à tous."""\n',
    })
    out = tmp_path / "docs"
    db.build_docs(repo, out, package="pkg", title="Docs Café")
    raw = (out / "docs_index.json").read_text(encoding="utf-8")
    assert "Café ☕ — 日本語" in raw and "\\u" not in raw
    html_text = (out / "index.html").read_text(encoding="utf-8")
    assert "Café ☕ — 日本語" in html_text and "Docs Café" in html_text
    match = re.search(r"window\.DOC_SEARCH = (.*?);</script>", html_text, re.S)
    assert match is not None and "Café" in match.group(1)
    md = (out / "API_REFERENCE.md").read_text(encoding="utf-8")
    assert "Docs Café" in md and "Dit bonjour à tous." in md


# ===========================================================================
# gui_config.py / harness_gui.py: pure helpers and edge paths
# ===========================================================================

def test_gui_config_paths_suffixes_and_save_answers_edges(tmp_path):
    assert gc._resolve({}, "results/x.md") == gc.ROOT / "results" / "x.md"
    abs_path = tmp_path / "abs.md"
    assert gc._resolve({}, abs_path) == abs_path
    assert gc.planned_changes_path({}) == gc.ROOT / "results" / "planned_changes.md"
    assert gc.planned_changes_path({"planned_changes_file": str(abs_path)}) == abs_path
    assert gc.live_answers_path({"output": "a.b.json"}).name == "a.b.live_answers.json"
    assert gc.live_answers_path({"output": "out.tar.gz"}).name == "out.tar.live_answers.json"
    assert gc.live_answers_path({}).name == "gui_run.live_answers.json"
    assert gc.agent_log_path({"output": "sub/out.json"}).parent == gc.ROOT / "sub"
    assert gc.agent_log_md_path({}).name == "gui_run.agent_log.md"
    assert gc.env_for({})["HARNESS_CTX"] == "131072"
    assert gc.env_for({})["HARNESS_ALIGN_WAIT_SEC"] == "0"

    questions = [
        {"id": "Q1", "text": "Pick one", "why": "ambiguous", "options": ["a", "b"],
         "default": "a"},
        {"id": "Q2", "question": "Fallback text"},
    ]
    tpl = gc.answers_template(questions)
    assert tpl["clarifications"][0] == {
        "id": "Q1", "question": "Pick one", "why": "ambiguous",
        "options": ["a", "b"], "default": "a", "answer": ""}
    assert tpl["clarifications"][1]["question"] == "Fallback text"
    assert tpl["clarifications"][1]["options"] == []
    assert tpl["clarifications"][1]["why"] == ""
    assert tpl["clarifications"][1]["answer"] == ""
    target = tmp_path / "deep" / "nested" / "answers.json"
    saved = gc.save_answers(target, {"Q1": "b"}, questions)
    assert saved == target and target.exists()
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert [c["answer"] for c in payload["clarifications"]] == ["b", ""]
    assert json.loads(target.read_text(encoding="utf-8"))["clarifications"][0]["id"] == "Q1"


def test_gui_config_read_capped_list_repo_and_visible_sources(tmp_path, monkeypatch):
    assert gc._read_capped(tmp_path / "missing.py") == ("", False)
    exact = _write(tmp_path / "exact.py", "1234567890")
    assert gc._read_capped(exact, cap_chars=10) == ("1234567890", False)
    over = _write(tmp_path / "over.py", "12345678901")
    text, truncated = gc._read_capped(over, cap_chars=10)
    assert truncated is True and text == "1234567890\n# ... truncated ...\n"

    repo = tmp_path / "repo"
    _write(repo / "whack26" / "b.py", "B = 1\n")
    _write(repo / "whack26" / "a.py", "A = 1\n")
    _write(repo / "whack26" / "sub" / "c.py", "C = 1\n")
    _write(repo / "other.py", "O = 1\n")
    assert gc.list_repo_files(repo) == [
        "whack26/a.py", "whack26/b.py", "whack26/sub/c.py"]
    assert gc.list_repo_files(tmp_path / "missing_repo") == []

    task = tmp_path / "task"
    assert gc._mapped_visible_sources(task) == []
    _write(task / "visible" / "test_b.py", "def test_b(): pass\n")
    _write(task / "visible" / "test_a.py", "def test_a(): pass\n")
    mapped = gc._mapped_visible_sources(task)
    assert [rel for rel, _ in mapped] == [
        "tests/test_ls_visible_test_a.py", "tests/test_ls_visible_test_b.py"]
    assert mapped[0][1] == task / "visible" / "test_a.py"


def test_gui_config_line_counts_baseline_and_current_bytes(tmp_path):
    assert gc._line_counts(None, None) == (0, 0)
    assert gc._line_counts("a\nb\n", "a\nb\n") == (0, 0)
    assert gc._line_counts("a\n", "a\nb\n") == (1, 0)
    assert gc._line_counts("a\nb\n", "a\n") == (0, 1)
    assert gc._line_counts("a\nb\n", "a\nc\nd\n") == (2, 1)
    assert gc._line_counts(None, "x\ny\n") == (2, 0)
    assert gc._line_counts("x\n", None) == (0, 1)

    baseline = tmp_path / "baseline"
    _write(baseline / "whack26" / "a.py", "base\n")
    task = tmp_path / "task"
    _write(task / "visible" / "test_v.py", "visible\n")
    assert gc._baseline_bytes("whack26/a.py", baseline, task) == b"base\n"
    assert gc._baseline_bytes("whack26/missing.py", baseline, task) is None
    assert gc._baseline_bytes("tests/test_ls_visible_test_v.py", baseline, task) == b"visible\n"
    assert gc._baseline_bytes("tests/test_ls_visible_none.py", baseline, task) is None
    ws = tmp_path / "ws"
    _write(ws / "x.py", "current\n")
    assert gc._current_bytes(ws, "x.py") == b"current\n"
    assert gc._current_bytes(ws, "missing.py") is None


def test_gui_config_compute_diff_new_deleted_and_empty(tmp_path):
    baseline = tmp_path / "baseline"
    _write(baseline / "whack26" / "a.py", "line1\nline2\n")
    task = tmp_path / "task"
    ws = tmp_path / "ws"
    _write(ws / "whack26" / "a.py", "line1\nchanged\n")
    d = gc.compute_diff(ws, task, "whack26/a.py", baseline)
    assert d["baseline"] == "line1\nline2\n" and d["current"] == "line1\nchanged\n"
    assert "--- baseline/whack26/a.py" in d["diff"]
    assert "+++ current/whack26/a.py" in d["diff"]
    assert "-line2" in d["diff"] and "+changed" in d["diff"]
    assert d["added"] == 1 and d["removed"] == 1

    _write(ws / "whack26" / "new.py", "fresh\n")
    added = gc.compute_diff(ws, task, "whack26/new.py", baseline)
    assert added["baseline"] is None and added["current"] == "fresh\n"
    assert "--- /dev/null" in added["diff"] and "+++ current/whack26/new.py" in added["diff"]
    assert added["added"] == 1 and added["removed"] == 0

    _write(ws / "whack26" / "a.py", "line1\nline2\n")
    same = gc.compute_diff(ws, task, "whack26/a.py", baseline)
    assert same["diff"] == "" and same["added"] == 0 and same["removed"] == 0
    deleted = gc.compute_diff(ws, task, "whack26/missing.py", baseline)
    assert deleted["baseline"] is None and deleted["current"] is None
    assert deleted["diff"] == ""
    assert gc.compute_diff(None, task, "whack26/a.py", baseline)["baseline"] is None


def test_gui_config_discover_changed_hidden_and_missing_workspace(tmp_path):
    baseline = tmp_path / "baseline"
    _write(baseline / "whack26" / "a.py", "a = 1\n")
    task = tmp_path / "task"
    _write(task / "visible" / "test_v.py", "def test_v(): pass\n")
    ws = tmp_path / "ws"
    _write(ws / "whack26" / "a.py", "a = 2\n")
    _write(ws / "tests" / "test_agent_new.py", "def test_new(): pass\n")
    _write(ws / "tests" / "test_ls_visible_test_v.py", "def test_v(): pass\n")
    _write(ws / "tests" / "test_ls_hidden_secret.py", "def test_secret(): pass\n")
    files = {f["path"]: f for f in gc.discover_changed_files(ws, task, baseline)}
    assert set(files) == {"whack26/a.py", "tests/test_agent_new.py"}
    assert files["whack26/a.py"]["status"] == "M"
    assert files["tests/test_agent_new.py"]["status"] == "A"
    assert "tests/test_ls_hidden_secret.py" not in files
    assert gc.discover_changed_files(None, task, baseline) == []
    assert gc.discover_changed_files(tmp_path / "missing_ws", task, baseline) == []
    (ws / "whack26" / "a.py").unlink()
    files2 = {f["path"]: f for f in gc.discover_changed_files(ws, task, baseline)}
    assert files2["whack26/a.py"]["status"] == "D"
    assert files2["whack26/a.py"]["added"] == 0
    assert files2["whack26/a.py"]["removed"] == 1


def test_gui_config_summarize_run_result_missing_invalid_and_full_aggregates(tmp_path):
    assert gc.summarize_run_result(tmp_path / "missing.json") is None
    bad = _write(tmp_path / "bad.json", "{nope")
    assert gc.summarize_run_result(bad) is None
    directory = tmp_path / "dir.json"
    directory.mkdir()
    assert gc.summarize_run_result(directory) is None

    result = {
        "task": "ls3", "mode": "agent", "ok": False,
        "outcome": "gates_failed", "elapsed_s": 9.5, "workspace": "/ws",
        "outcome_detail": {"reasons": ["r1"]},
        "gates": {"visible": {"exit": 1}, "hidden": {"exit": 2}},
        "oracle": {"final": {"ok": False}}, "oracle_gate": {"counts": {"x": 1}},
        "corpus": {"ok": False, "regressions": ["case1"]},
        "integrity": {"ok": False, "tamper_attempts": ["t1"]},
        "clarification_questions": [{"id": "Q1"}],
        "two_agent": {
            "protocol": "design",
            "design": {
                "status": "needs_clarification", "rounds": 2, "elapsed_s": 4.0,
                "design": {"requirements": [1, 2], "tests": [1], "phases": [1]},
                "questions": [{"id": "Q2"}],
                "clarifications": [{"id": "Q1", "answer": "a"}],
            },
            "phases": [{"phase": 1, "gate": {"exit": 0}, "oracle": {"ok": True},
                        "applied": [1, 2], "rejected": [3]}],
            "agent_tests": [
                {"written": True, "discarded": False, "vacuous": False},
                {"written": True, "discarded": True, "vacuous": False},
                {"written": True, "discarded": False, "vacuous": True},
                {"written": False},
            ],
            "mutation": [
                {"total": 5, "killed": 4, "survived": ["m1", "m2"], "uncovered": ["u1"]},
                {"total": 3, "killed": 2, "survived": ["m3"], "uncovered": []},
            ],
            "calls": [
                {"stage": "phase1-repair", "applied": ["a"], "rejected": ["b"]},
                {"stage": "phase2-repair", "applied": ["c"], "rejected": []},
                {"stage": "design", "applied": ["x"], "rejected": []},
            ],
        },
        "verification": {"ok": True},
    }
    p = _write(tmp_path / "result.json", json.dumps(result))
    s = gc.summarize_run_result(p)
    assert s["path"] == str(p)
    assert s["task"] == "ls3" and s["mode"] == "agent" and s["protocol"] == "design"
    assert s["ok"] is False and s["outcome"] == "gates_failed"
    assert s["reasons"] == ["r1"] and s["elapsed_s"] == 9.5 and s["workspace"] == "/ws"
    assert s["visible_exit"] == 1 and s["hidden_exit"] == 2
    assert s["oracle_ok"] is False and s["oracle_counts"] == {"x": 1}
    assert s["corpus_ok"] is False and s["corpus_regressions"] == ["case1"]
    assert s["integrity_ok"] is False and s["integrity_tamper"] == ["t1"]
    assert s["design_status"] == "needs_clarification"
    assert s["design_rounds"] == 2 and s["design_elapsed_s"] == 4.0
    assert s["design_requirements"] == 2 and s["design_tests"] == 1
    assert s["design_phases"] == 1
    assert s["questions"] == [{"id": "Q1"}]
    assert s["clarifications"] == [{"id": "Q1", "answer": "a"}]
    assert s["questions_file"] is None
    assert s["phases"] == [{"phase": 1, "gate_exit": 0, "oracle_ok": True,
                            "applied": 2, "rejected": 1}]
    assert s["repair_calls"] == 2 and s["repair_applied"] == 2
    assert s["repair_rejected"] == 1
    assert s["agent_tests_kept"] == 1 and s["agent_tests"] == 4
    assert s["mutation"] == {"total": 8, "killed": 6, "survived": 3, "uncovered": 1}
    assert s["verification"] == {"ok": True}

    fallback = {
        "task": "ls2", "mode": "agent", "ok": True, "outcome": "success_verified",
        "oracle_ok": True, "corpus_ok": True, "integrity_tamper": ["t2"],
        "two_agent": {"design": {"status": "satisfied",
                                 "questions": [{"id": "Q9", "text": "Fallback"}],
                                 "clarifications": []}},
    }
    p2 = _write(tmp_path / "fallback.json", json.dumps(fallback))
    s2 = gc.summarize_run_result(p2)
    assert s2["protocol"] is None
    assert s2["oracle_ok"] is True and s2["corpus_ok"] is True
    assert s2["integrity_ok"] is None and s2["integrity_tamper"] == ["t2"]
    assert s2["questions"] == [{"id": "Q9", "text": "Fallback"}]
    assert s2["design_status"] == "satisfied"
    assert s2["mutation"] == {"total": 0, "killed": 0, "survived": 0, "uncovered": 0}


def test_gui_config_build_input_preview_synthetic_edges(tmp_path):
    repo = tmp_path / "repo"
    _write(repo / "whack26" / "a.py", "def a():\n    return 1\n")
    big_text = "x = 1\n" * 5000  # > 24000 chars
    task = tmp_path / "task"
    _write(task / "visible" / "test_v.py", "def test_v():\n    assert True\n")
    _write(task / "task.json", json.dumps({
        "spec": ["first spec", "second spec"],
        "required_files": ["whack26/a.py"],
        "phases": [{"id": 2, "goal": "second"}, {"id": 1, "goal": "first"}],
    }))
    cfg = gc.default_config()
    cfg.update({
        "task": "demo", "protocol": "two-agent", "HARNESS_CTX": 40960,
        "extra_context": "whack26/a.py, whack26/b.py, tests/test_ls_visible_test_v.py",
        "planned_changes": "Plan text",
    })
    info = gc.build_input_preview(cfg, repo=repo, task_dir=task)
    assert info["view"] == "executor"  # two-agent defaults to executor view
    assert info["missing"] == ["whack26/b.py"]
    assert any("Missing files: whack26/b.py" in w for w in info["warnings"])
    assert [f["path"] for f in info["files"]] == [
        "whack26/a.py", "tests/test_ls_visible_test_v.py"]
    assert [f["kind"] for f in info["files"]] == ["required", "visible"]
    assert "You are the EXECUTOR" in info["text"]
    assert "PHASE 1: first" in info["text"] and "PHASE 2: second" not in info["text"]
    assert "USER PLANNED CHANGES" in info["text"]
    assert "===== FILE: whack26/a.py =====" in info["text"]
    assert info["required_files"] == ["whack26/a.py"] and info["spec_lines"] == 2
    assert info["tokens_est"] == (len(info["text"]) + 3) // 4
    assert info["ctx_tokens"] == 40960 and 0 < info["raw_usage_pct"] < 100
    paths = [b.get("path") for b in info["highlight_blocks"] if b.get("path")]
    assert "whack26/a.py" in paths and "tests/test_ls_visible_test_v.py" in paths

    design = gc.build_input_preview(cfg, view="design", repo=repo, task_dir=task)
    assert "Extract the requirements" in design["text"]
    assert "SPEC:\n1. first spec\n2. second spec" in design["text"]
    assert "VISIBLE TESTS:" in design["text"] and "# tests/test_ls_visible_test_v.py" in design["text"]
    assert "REQUIRED FILES:\nwhack26/a.py" in design["text"]
    assert any(b.get("path", "").startswith("tests/") for b in design["highlight_blocks"])

    files_view = gc.build_input_preview(cfg, view="files", repo=repo, task_dir=task)
    assert files_view["text"].startswith("# TASK SPEC\n1. first spec\n2. second spec")
    assert "# USER PLANNED CHANGES\nPlan text" in files_view["text"]
    assert "===== FILE: whack26/a.py =====" in files_view["text"]

    tiny_ctx = dict(cfg, HARNESS_CTX=10)
    over = gc.build_input_preview(tiny_ctx, view="executor", repo=repo, task_dir=task)
    assert over["raw_usage_pct"] > 100
    assert over["usage_pct"] == 100.0
    assert any("exceeds context window" in w for w in over["warnings"])

    capped_cfg = dict(cfg, HARNESS_PACK_CAP=50)
    capped = gc.build_input_preview(capped_cfg, view="executor", repo=repo, task_dir=task)
    assert capped["omitted_for_cap"] is True and capped["files"] == []
    assert any("pack cap 50 chars" in w for w in capped["warnings"])

    # per-file 24k truncation warning and truncated flag
    _write(repo / "whack26" / "big.py", big_text)
    _write(task / "task.json", json.dumps({
        "spec": ["s"], "required_files": ["whack26/big.py"],
        "phases": [{"id": 1, "goal": "g"}],
    }))
    cfg_big = dict(gc.default_config(), task="demo", protocol="design",
                   HARNESS_PACK_CAP=160000)
    big_info = gc.build_input_preview(cfg_big, view="executor", repo=repo, task_dir=task)
    assert big_info["truncated_files"] == ["whack26/big.py"]
    assert big_info["files"][0]["truncated"] is True
    assert "# ... truncated ..." in big_info["text"]
    assert any("Per-file 24k cap hit: whack26/big.py" in w for w in big_info["warnings"])


def test_gui_config_launch_and_preview_edges(tmp_path):
    cfg = gc.default_config()
    cfg.update({
        "python_exe": "", "output": "", "max_phases": 0, "attempts": 1,
        "parallel": 4, "oracle": True, "oracle_strict": False,
        "answers": "  ", "plan_file": "", "planned_changes": "   \n",
        "extra_context": ["a.py", "b.py,a.py"], "planned_changes_file": "",
    })
    args = gc.args_for(cfg)
    assert args[0] == str(gc.PYTHON_EXE)
    assert args[args.index("--out") + 1] == str(gc.ROOT / "results" / "gui_run.json")
    for absent in ("--max-phases", "--attempts", "--parallel", "--no-oracle",
                   "--oracle-strict", "--answers", "--plan-file", "--planned-changes"):
        assert absent not in args
    extras = [args[i + 1] for i, a in enumerate(args) if a == "--extra-context"]
    assert extras == ["a.py", "b.py"]

    abs_out = tmp_path / "abs_out.json"
    cfg2 = dict(cfg, output=str(abs_out), attempts=2, parallel=0,
                answers=str(tmp_path / "ans.json"), plan_file=str(tmp_path / "p.json"),
                planned_changes="Do it", planned_changes_file=str(tmp_path / "plan.md"))
    args2 = gc.args_for(cfg2)
    assert args2[args2.index("--out") + 1] == str(abs_out)
    assert args2[args2.index("--attempts") + 1] == "2"
    assert "--parallel" not in args2
    assert args2[args2.index("--answers") + 1] == str(tmp_path / "ans.json")
    assert args2[args2.index("--plan-file") + 1] == str(tmp_path / "p.json")
    assert args2[args2.index("--planned-changes") + 1] == str(tmp_path / "plan.md")

    gpuq_cfg = dict(cfg2, use_gpuq=True, job_name="my job", timeout_s=120,
                    vram_mb=2048, gpuq_cmd="Z:/fake/gpuq.cmd")
    cmd = gc.launch_command(gpuq_cfg)
    assert cmd[:2] == ["Z:/fake/gpuq.cmd", "submit"]
    assert cmd[cmd.index("--name") + 1] == "my job"
    assert cmd[cmd.index("--timeout") + 1] == "120"
    assert cmd[cmd.index("--vram") + 1] == "2048"
    assert cmd[cmd.index("--") + 1:] == args2
    prev = gc.preview_command(gpuq_cfg)
    assert prev.splitlines()[0].startswith("cd /d ")
    assert "set HARNESS_CTX=131072" in prev
    assert '"my job"' in prev and "Z:/fake/gpuq.cmd" in prev


def test_gui_config_launch_command_without_gpuq_and_preview_quotes():
    cfg = gc.default_config()
    cfg.update({"use_gpuq": False, "python_exe": str(Path("C:/Py Python/python.exe")),
                "output": "results/out with space.json"})
    cmd = gc.launch_command(cfg)
    assert cmd == gc.args_for(cfg)
    assert cmd[0] == str(Path("C:/Py Python/python.exe"))
    assert cmd[cmd.index("--out") + 1].endswith("out with space.json")
    prev = gc.preview_command(cfg)
    assert '"C:\\Py Python\\python.exe"' in prev or '"C:/Py Python/python.exe"' in prev
    assert "submit" not in prev


# ===========================================================================
# harness_gui.py: pure helpers and offscreen widget flows
# ===========================================================================

def test_harness_gui_live_status_for_event_edge_variants(win):
    cases = [
        ({"event": "run_start", "task": "ls1", "mode": "reference", "protocol": "single"},
         "Starting run · task ls1 · mode reference · protocol single · planner model"),
        ({"event": "plan", "phases": []}, "Plan ready · 0 phase(s) · "),
        ({"event": "design_start"}, "Designing requirements → tests → phases (0 clarification(s))"),
        ({"event": "design_stage", "stage": "tests", "ok": False, "count": 0},
         "Design stage tests ✗ · 0 item(s)"),
        ({"event": "alignment", "verdict": "aligned", "issues": 0, "questions": 0},
         "Design supervisor: aligned · 0 issue(s), 0 question(s)"),
        ({"event": "clarifications"}, "Using 0 resolved clarification(s)"),
        ({"event": "questions"}, "Waiting for your answers: 0 question(s) — open Alignment Questions"),
        ({"event": "alignment_wait"}, "Model paused waiting for live answers (timeout 0s)"),
        ({"event": "alignment_answers"}, "Live answers received · resuming design (None)"),
        ({"event": "alignment_wait_timeout"}, "Live answer wait timed out"),
        ({"event": "survey_unknowns", "phase": 2, "unknowns": []},
         "Phase 2 executor survey · 0 question(s)"),
        ({"event": "survey_unknowns", "phase": 2, "unknowns": ["a", "b", "c"]},
         "Phase 2 executor survey · 3 question(s): a | b"),
        ({"event": "phase_start", "phase": 1, "goal": "g"}, "Phase 1 started · g"),
        ({"event": "phase_plan", "phase": 1, "directives": []},
         "Phase 1 planner directives ready · 0 directive(s)"),
        ({"event": "edits", "phase": 1, "applied": [], "rejected": []},
         "Phase 1 edits applied=0 rejected=0"),
        ({"event": "agent_test", "phase": 1},
         "Phase 1 agent test · written=None passed=None discarded=None"),
        ({"event": "phase_gate", "phase": 1, "exit": 1},
         "Phase 1 visible gate exit=1"),
        ({"event": "phase_oracle", "phase": 1, "ok": False, "invariant_failures": []},
         "Phase 1 oracle failed · invariant failures=0"),
        ({"event": "repair", "phase": 2, "attempt": 2, "applied": 1, "rejected": 0,
          "gate_exit": 1}, "Phase 2 repair attempt 2 · applied=1 rejected=0 gate=1"),
        ({"event": "design_result", "status": "failed", "requirements": 0, "tests": 0,
          "phases": 0}, "Design finished: failed · 0 requirements, 0 tests, 0 phases"),
        ({"event": "phase_end", "phase": 1, "gate_exit": 1, "oracle_ok": False},
         "Phase 1 finished · gate=1 oracle_ok=False"),
        ({"event": "run_end", "outcome": "failed", "ok": False, "elapsed_s": 1.2},
         "Run finished · outcome=failed · ok=False · elapsed=1.2s"),
    ]
    for ev, expected in cases:
        assert win._live_status_for_event(ev) == expected, ev
    assert win._live_status_for_event({"event": "unknown_event"}) is None
    assert win._live_status_for_event({}) is None


def test_harness_gui_on_event_feed_all_events_and_malformed(win):
    win.alignment_feed.clear()
    events = [
        {"event": "run_start", "task": "ls3", "mode": "agent", "protocol": "design",
         "planned_changes_chars": 12, "ts": 1000.0},
        {"event": "design_start", "clarifications": 1, "planned_changes_chars": 12,
         "ts": 1001.0},
        {"event": "design_stage", "stage": "requirements", "ok": True, "count": 5,
         "ts": 1002.0},
        {"event": "alignment", "verdict": "questions", "issues": 1, "questions": 2,
         "dropped": 3, "ts": 1003.0},
        {"event": "questions", "status": "pending", "questions": [
            {"id": f"Q{i}", "text": f"T{i}"} for i in range(1, 6)], "ts": 1004.0},
        {"event": "questions", "status": "answered", "questions": [], "ts": 1005.0},
        {"event": "clarifications", "items": [{"id": "Q1"}, {"id": "Q2"}], "ts": 1006.0},
        {"event": "alignment_wait", "timeout_s": 600, "file": "ans.json", "ts": 1007.0},
        {"event": "alignment_answers", "ids": ["Q1", "Q2"], "ts": 1008.0},
        {"event": "alignment_wait_timeout", "ts": 1009.0},
        {"event": "survey_unknowns", "phase": 1, "unknowns": ["A?", "B?"], "ts": 1010.0},
        {"event": "phase_plan", "phase": 1, "directives": ["d1", "d2"], "ts": 1011.0},
        {"event": "phase_start", "phase": 1, "goal": "cache", "ts": 1012.0},
        {"event": "edits", "phase": 1, "applied": [1, 2], "rejected": [3], "ts": 1013.0},
        {"event": "agent_test", "phase": 1, "result": {
            "written": True, "passed_now": False, "discarded": True, "note": "n"},
         "ts": 1014.0},
        {"event": "phase_gate", "phase": 1, "exit": 1, "ts": 1015.0},
        {"event": "phase_oracle", "phase": 1, "ok": True, "invariant_failures": [1],
         "ts": 1016.0},
        {"event": "repair", "phase": 1, "attempt": 2, "applied": 1, "rejected": 0,
         "gate_exit": 1, "ts": 1017.0},
        {"event": "design_result", "status": "satisfied", "rounds": 1, "requirements": 2,
         "tests": 3, "phases": 1, "ts": 1018.0},
        {"event": "phase_end", "phase": 1, "gate_exit": 0, "oracle_ok": True, "ts": 1019.0},
        {"event": "run_end", "outcome": "success_verified", "ok": True, "elapsed_s": 3.5,
         "ts": 1020.0},
    ]
    for ev in events:
        win._on_event(ev)
    feed = win.alignment_feed.toPlainText()
    expected_lines = [
        "run start task=ls3 mode=agent protocol=design planned_changes=12 chars",
        "design start (clarifications 1, planned_changes=12 chars)",
        "design stage requirements: ok=True count=5",
        "alignment verdict=questions issues=1 questions=2 dropped=3",
        "QUESTIONS (pending): Q1: T1 | Q2: T2 | Q3: T3 | Q4: T4",
        "questions: answered",
        "clarifications supplied: 2",
        "waiting for live answers up to 600s -> ans.json",
        "live answers received: ['Q1', 'Q2']",
        "live wait timed out; design will stop with questions pending",
        "phase 1 survey questions: A? | B?",
        "phase 1 plan directives: 2",
        "phase 1 start: cache",
        "phase 1 edits applied=2 rejected=1",
        "phase 1 agent test: written=True passed=False discarded=True note=n",
        "phase 1 gate exit=1",
        "phase 1 oracle ok=True invariant_failures=[1]",
        "phase 1 repair #2: applied=1 rejected=0 gate=1",
        "design result: status=satisfied rounds=1 reqs=2 tests=3 phases=1",
        "phase 1 end gate=0 oracle_ok=True",
        "RUN END outcome=success_verified ok=True elapsed=3.5s",
    ]
    for line in expected_lines:
        assert line in feed, line
    assert "Q5: T5" not in feed
    assert "Run finished" in win.run_activity_label.text()

    # unknown event neither appends nor changes the live status
    before_feed = win.alignment_feed.toPlainText()
    before_status = win.run_activity_label.text()
    win._on_event({"event": "unknown", "ts": 1030.0})
    assert win.alignment_feed.toPlainText() == before_feed
    assert win.run_activity_label.text() == before_status
    # malformed/empty event fields still render a deterministic line
    win._on_event({"event": "repair", "ts": 1031.0})
    assert "phase None repair #None: applied=None rejected=None gate=None" in \
        win.alignment_feed.toPlainText()


def test_harness_gui_cursor_info_and_file_content_for_variants(win, tmp_path, monkeypatch):
    ed = win.file_view
    ed.setPlainText("one\ntwo\nthree")
    assert win._cursor_info(ed, "Python") == "Ln 1, Col 1 · 3 lines · Python"
    assert win._cursor_info(ed) == "Ln 1, Col 1 · 3 lines"
    cur = ed.textCursor()
    cur.movePosition(QTextCursor.End)
    ed.setTextCursor(cur)
    assert win._cursor_info(ed, "Python") == "Ln 3, Col 6 · 3 lines · Python"
    ed.setPlainText("")
    assert win._cursor_info(ed, "Text") == "Ln 1, Col 1 · 1 lines · Text"

    tasks = tmp_path / "tasks"
    task_dir = tasks / "demo"
    task_json = json.dumps({"spec": ["first", "second"]})
    _write(task_dir / "task.json", task_json)
    _write(task_dir / "relations.py", "REL = 1\n")
    _write(task_dir / "corpus.json", '{"cases": []}\n')
    _write(task_dir / "visible" / "test_v.py", "def test_v():\n    pass\n")
    repo = tmp_path / "repo"
    _write(repo / "whack26" / "a.py", "A = 1\n")
    monkeypatch.setattr(gc, "TASKS", tasks)
    monkeypatch.setattr(gc, "REPO", repo)
    win.cfg["task"] = "demo"

    assert win._file_content_for("task/task.json") == (
        "task/task.json", "task.json", task_json)
    assert win._file_content_for("task/spec.md") == (
        "task/spec.md", "task/spec.md", "# Task spec\n\n1. first\n2. second\n")
    assert win._file_content_for("task/relations.py") == (
        "task/relations.py", "relations.py", "REL = 1\n")
    assert win._file_content_for("task/corpus.json") == (
        "task/corpus.json", "corpus.json", '{"cases": []}\n')
    assert win._file_content_for("tests/test_ls_visible_test_v.py") == (
        "tests/test_ls_visible_test_v.py", "tests/test_ls_visible_test_v.py",
        "def test_v():\n    pass\n")
    assert win._file_content_for("whack26/a.py") == (
        "whack26/a.py", "whack26/a.py", "A = 1\n")
    assert win._file_content_for("missing.py") == ("missing.py", "missing.py", "")
    assert win._file_content_for("task/relations.py")[0] == "task/relations.py"
    (task_dir / "relations.py").unlink()
    assert win._file_content_for("task/relations.py")[2] == ""
    (task_dir / "task.json").unlink()
    assert win._file_content_for("task/spec.md")[2] == "# Task spec\n\n\n"


def test_harness_gui_file_and_glyph_icons(win):
    for rel in ("a.py", "b.json", "c.md", "d.toml", "e.unknown", ""):
        icon = win._file_icon(rel)
        assert not icon.isNull(), rel
    glyph = win._glyph_icon("A", "#ff0000", 24)
    assert not glyph.isNull()
    assert not win._glyph_icon("", "#123456").isNull()


def test_harness_gui_ui_colors_qss_and_placeholders(win):
    required = {"title", "muted", "warn", "error", "live_tag", "live_fg", "file",
                "card_bg", "card_border", "banner_bg", "banner_border", "banner_fg",
                "live_bg", "live_border"}
    expected = {
        "dark": {"title": "#ffffff", "muted": "#8a8a8a", "warn": "#e2c56b",
                 "error": "#f48771", "card_bg": "#252526", "live_bg": "#142233"},
        "light": {"title": "#111111", "muted": "#666666", "warn": "#9a6700",
                  "error": "#cf222e", "card_bg": "#ffffff", "live_bg": "#eef6ff"},
        "contrast": {"title": "#ffffff", "muted": "#e0e0e0", "warn": "#ffff00",
                     "error": "#ff6600", "card_bg": "#0a0a0a", "live_bg": "#000000"},
    }
    for theme in ("dark", "light", "contrast"):
        win._theme = theme
        c = win._ui_colors()
        assert required <= set(c)
        for key, value in expected[theme].items():
            assert c[key] == value, (theme, key)
        banner = win._banner_qss()
        assert c["banner_bg"] in banner and c["banner_border"] in banner
        assert c["banner_fg"] in banner
        live = win._live_card_qss()
        assert c["live_bg"] in live and c["live_border"] in live and c["live_fg"] in live
        card = win._question_card_qss()
        assert c["card_bg"] in card and c["card_border"] in card
        log_ph = win._log_placeholder_html()
        assert c["muted"] in log_ph and c["title"] in log_ph
        assert "Agent Log" in log_ph and "No log loaded yet" in log_ph
        docs_ph = win._docs_placeholder_html()
        assert c["muted"] in docs_ph and c["title"] in docs_ph
        assert "Codebase documentation" in docs_ph
    win._theme = "bogus"
    assert win._ui_colors()["title"] == "#ffffff"
    assert win._ui_colors()["bg"] == "#1e1e1e"


def test_harness_gui_set_question_panel_area_moves_dock(win, qapp):
    win.question_dock.hide()
    assert win.question_dock.isHidden()
    win._set_question_panel_area("bogus")
    assert win._question_panel_area == "right"
    assert win.dockWidgetArea(win.question_dock) == Qt.RightDockWidgetArea
    assert win.question_dock.isHidden()
    win._set_question_panel_area("BOTTOM")
    assert win._question_panel_area == "bottom"
    assert win.dockWidgetArea(win.question_dock) == Qt.BottomDockWidgetArea
    assert win.question_dock.isHidden()
    win._set_question_panel_area("left")
    assert win._question_panel_area == "left"
    assert win.dockWidgetArea(win.question_dock) == Qt.LeftDockWidgetArea
    win._set_question_panel_area("")
    assert win._question_panel_area == "right"
    assert win.dockWidgetArea(win.question_dock) == Qt.RightDockWidgetArea
    # same-area call is a no-op
    assert win._set_question_panel_area("right") is None
    assert win.question_dock.isHidden()


def test_harness_gui_populate_docs_tree_nested_filter_and_fallback(win, tmp_path, qapp):
    repo = _make_repo(tmp_path, {
        "__init__.py": '"""Root docs."""\n',
        "sub/__init__.py": '"""Sub package docs."""\n',
        "sub/mod.py": (
            '"""Helper module searchable needle."""\n'
            "class Pub:\n"
            "    def run(self):\n"
            '        """Run docs."""\n'
            "    def _secret(self):\n"
            "        pass\n"
            "def helper():\n"
            '    """Helper docs."""\n'
            "def _hidden():\n"
            "    pass\n"
        ),
    })
    data = db.analyze_repo(repo, "pkg")
    win._docs_data = data
    win._docs_stats = data["stats"]
    win._populate_docs_tree()
    qapp.processEvents()
    assert win.docs_tree.topLevelItemCount() == 1
    root = win.docs_tree.topLevelItem(0)
    assert root.text(0) == "pkg"
    assert root.isExpanded()
    assert "pkg/__init__.py" in win._docs_module_items
    assert "pkg/sub/mod.py" in win._docs_module_items
    mod_item = win._docs_module_items["pkg/sub/mod.py"]
    parent_folder = mod_item.parent()
    assert parent_folder is not None and parent_folder.text(0) == "sub"
    assert parent_folder.parent() is root
    # private symbols are omitted from the tree; public ones are present
    symbols = win._docs_symbol_items
    assert ("pkg/sub/mod.py", "pkg.sub.mod.Pub") in symbols
    assert ("pkg/sub/mod.py", "pkg.sub.mod.Pub.run") in symbols
    assert ("pkg/sub/mod.py", "pkg.sub.mod.Pub._secret") not in symbols
    assert ("pkg/sub/mod.py", "pkg.sub.mod.helper") in symbols
    assert ("pkg/sub/mod.py", "pkg.sub.mod._hidden") not in symbols
    # default selection falls back to the first module when whack26 cache is absent
    assert win._docs_current_module == "pkg/__init__.py"
    assert win.docs_view.toPlainText().strip()
    assert win.docs_open_source_btn.isEnabled()
    assert "Root docs." in win.docs_view.toPlainText()
    # filtering keeps matching modules/folders and hides others
    win.docs_filter.setText("needle")
    qapp.processEvents()
    assert not win._docs_module_items["pkg/sub/mod.py"].isHidden()
    assert win._docs_module_items["pkg/__init__.py"].isHidden()
    assert not parent_folder.isHidden()
    win.docs_filter.setText("sub")
    qapp.processEvents()
    assert not parent_folder.isHidden()
    assert not win._docs_module_items["pkg/sub/mod.py"].isHidden()
    win.docs_filter.setText("")
    qapp.processEvents()
    assert not win._docs_module_items["pkg/__init__.py"].isHidden()
    assert win._docs_stats["modules"] == 3
    win._update_docs_stats_label()
    assert "3 modules" in win.docs_stats.text()
    assert "docstrings" in win.docs_stats.text() and "auto-generated" in win.docs_stats.text()


def test_harness_gui_docs_selection_and_render_error_paths(win, tmp_path, monkeypatch):
    repo = _make_repo(tmp_path, {
        "__init__.py": "",
        "mod.py": 'def f():\n    """F docs."""\n    return 1\n',
    })
    data = db.analyze_repo(repo, "pkg")
    win._docs_data = data
    win._docs_modules_by_path = {m["path"]: m for m in data["modules"]}
    win._populate_docs_tree()
    mod = win._docs_modules_by_path["pkg/mod.py"]
    win._docs_current_module = "pkg/mod.py"
    win._docs_current_symbol = ""
    before = win.docs_view.toPlainText()

    folder = QTreeWidgetItem(["folder"])
    folder.setData(0, Qt.UserRole, ("folder", "pkg", ""))
    win._on_docs_selected(folder, None)
    assert win._docs_current_module == "pkg/mod.py"
    invalid = QTreeWidgetItem(["bad"])
    invalid.setData(0, Qt.UserRole, ("module",))
    win._on_docs_selected(invalid, None)
    assert win._docs_current_module == "pkg/mod.py"
    missing = QTreeWidgetItem(["missing"])
    missing.setData(0, Qt.UserRole, ("module", "pkg/missing.py", ""))
    win._on_docs_selected(missing, None)
    assert win._docs_current_module == "pkg/mod.py"

    # valid module selection renders and enables source jump
    item = QTreeWidgetItem(["mod.py"])
    item.setData(0, Qt.UserRole, ("module", "pkg/mod.py", ""))
    win._on_docs_selected(item, None)
    assert win._docs_current_module == "pkg/mod.py"
    assert win._docs_current_symbol == ""
    assert "mod.py" in win.docs_view.toPlainText()
    assert win.docs_open_source_btn.isEnabled()

    # rendering failure is caught and escaped
    monkeypatch.setattr(db, "render_qt_module_html",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom <x>")))
    win._on_docs_selected(item, None)
    text = win.docs_view.toPlainText()
    assert "Could not render documentation: boom <x>" in text
    assert "&lt;x&gt;" in win.docs_view.toHtml() or "<x>" not in win.docs_view.toHtml()
    monkeypatch.setattr(db, "render_qt_symbol_html",
                        lambda *a, **k: (_ for _ in ()).throw(ValueError("sym <bad>")))
    sym_item = QTreeWidgetItem(["f"])
    sym_item.setData(0, Qt.UserRole, ("symbol", "pkg/mod.py", "pkg.mod.f"))
    win._on_docs_selected(sym_item, None)
    assert "Could not render documentation: sym <bad>" in win.docs_view.toPlainText()
    assert win._docs_current_symbol == "pkg.mod.f"
    # _render_current_docs handles missing module and missing data quietly
    win._docs_current_module = "pkg/unknown.py"
    win._docs_current_symbol = ""
    snapshot = win.docs_view.toPlainText()
    win._render_current_docs()
    assert win.docs_view.toPlainText() == snapshot
    win._docs_data = None
    win._render_current_docs()
    assert win.docs_view.toPlainText() == snapshot
    # direct error path in _render_current_docs
    win._docs_data = data
    win._docs_current_module = "pkg/mod.py"
    win._render_current_docs()
    assert "Could not render documentation" in win.docs_view.toPlainText()
    assert mod["path"] == "pkg/mod.py"


def test_harness_gui_ensure_docs_branches(win, tmp_path, monkeypatch):
    win._docs_repo = tmp_path / "repo"
    win._docs_out = tmp_path / "docs"
    calls = []
    monkeypatch.setattr(win, "_refresh_docs",
                        lambda force=False: calls.append(("refresh", force)))
    monkeypatch.setattr(win, "_populate_docs_tree",
                        lambda: calls.append(("populate",)))
    monkeypatch.setattr(win, "_update_docs_stats_label",
                        lambda: calls.append(("stats",)))

    win._docs_data = {"modules": [], "stats": {"modules": 0}}
    win.docs_auto_cb.setChecked(False)
    win._ensure_docs()
    assert calls == []
    win.docs_auto_cb.setChecked(True)
    monkeypatch.setattr(db, "docs_need_refresh", lambda *a: False)
    win._ensure_docs()
    assert calls == []
    monkeypatch.setattr(db, "docs_need_refresh", lambda *a: True)
    win._ensure_docs()
    assert calls == [("refresh", True)]

    calls.clear()
    win._docs_data = None
    monkeypatch.setattr(db, "load_docs_index", lambda out: None)
    win._ensure_docs()
    assert calls == [("refresh", True)]

    calls.clear()
    data = {"modules": [], "stats": {"modules": 2, "classes": 1}}
    monkeypatch.setattr(db, "load_docs_index", lambda out: data)
    monkeypatch.setattr(db, "docs_need_refresh", lambda *a: False)
    win._ensure_docs()
    assert calls == [("populate",), ("stats",)]
    assert win._docs_data is data and win._docs_stats == data["stats"]

    calls.clear()
    win._docs_data = None
    monkeypatch.setattr(db, "docs_need_refresh", lambda *a: True)
    win._ensure_docs()
    assert calls == [("refresh", True)]

    calls.clear()
    win._docs_data = {"modules": [], "stats": {}}
    win._ensure_docs(force=True)
    assert calls == [("refresh", True)]

    # docs_need_refresh receives the hardcoded GUI package name
    seen = []
    monkeypatch.setattr(db, "docs_need_refresh",
                        lambda repo, out, package: seen.append((repo, out, package)) or False)
    win._docs_data = {"modules": []}
    win._ensure_docs()
    assert seen == [(win._docs_repo, win._docs_out, "whack26")]

    win._docs_stats = {}
    win._update_docs_stats_label()
    assert win.docs_stats.text() == "Documentation not generated yet"


def test_harness_gui_answers_dialog_save_cancel_and_variants(win, tmp_path, monkeypatch):
    questions = [
        {"id": "Q1", "text": "Pick one", "options": ["a", "b"], "why": "ambiguous"},
        {"id": "Q2", "question": "Fallback text", "answer": "prefilled"},
    ]
    target = tmp_path / "answers.json"
    dlg = hg.AnswersDialog(questions, str(target), win)
    assert list(dlg.edits) == ["Q1", "Q2"]
    assert dlg.edits["Q1"].placeholderText() == "answer"
    assert dlg.edits["Q2"].text() == "prefilled"
    assert dlg.saved_path is None
    dlg.edits["Q1"].setText("  b  ")
    dlg.edits["Q2"].setText("  fallback answer  ")
    monkeypatch.setattr(hg.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(target), "JSON (*.json)")))
    dlg._save()
    assert dlg.saved_path == str(target)
    assert dlg.result() == QDialog.Accepted
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert [c["answer"] for c in payload["clarifications"]] == [
        "b", "fallback answer"]
    assert payload["clarifications"][0]["options"] == ["a", "b"]
    assert payload["clarifications"][0]["why"] == "ambiguous"
    assert payload["clarifications"][1]["id"] == "Q2"
    assert payload["clarifications"][1]["question"] == "Fallback text"

    # cancelling the file dialog leaves the dialog open and saves nothing
    cancel_dlg = hg.AnswersDialog([{"id": "Q1", "text": "T"}], str(tmp_path / "c.json"))
    monkeypatch.setattr(hg.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: ("", "")))
    cancel_dlg._save()
    assert cancel_dlg.saved_path is None
    assert cancel_dlg.result() != QDialog.Accepted
    assert not (tmp_path / "c.json").exists()
    cancel_dlg.close()
    dlg.close()


def test_harness_gui_set_pending_questions_normalizes_preserves_and_clears(win, qapp):
    win._prefs["auto_open_questions"] = True
    questions = [
        {"id": "Q1", "text": "First?", "why": "ambiguous", "options": ["a", "b"]},
        {"question": "Second?", "options": [1, 2, 3, 4, 5, 6, 7], "default": "d"},
    ]
    win._set_pending_questions(questions, status="pending")
    qapp.processEvents()
    assert win.pending_questions == [
        {"id": "Q1", "text": "First?", "why": "ambiguous", "options": ["a", "b"],
         "default": None},
        {"id": "Q2", "text": "Second?", "why": "",
         "options": ["1", "2", "3", "4", "5", "6", "7"], "default": "d"},
    ]
    assert set(win.question_edits) == {"Q1", "Q2"}
    assert win.tabs.tabText(win._align_tab_idx) == "Alignment Questions (2)"
    assert not win.question_dock.isHidden()
    assert win.save_live_btn.isEnabled()
    option_btns = [b for b in win.questions_host.findChildren(QPushButton)
                   if "Use this answer" in b.toolTip()]
    # 2 options on Q1 + first five of Q2's seven options
    assert len(option_btns) == 7
    option_btns[2].click()
    qapp.processEvents()
    assert win.question_edits["Q2"].text() == "1"

    # typed edits survive a re-render with new question metadata
    win.question_edits["Q1"].setText("typed answer")
    win._set_pending_questions(
        [{"id": "Q1", "text": "First updated?", "options": []},
         {"id": "Q2", "text": "Second?", "options": []}], status="pending")
    assert win.question_edits["Q1"].text() == "typed answer"
    assert win.pending_questions[0]["text"] == "First updated?"
    assert win.question_edits["Q2"].text() == "1"

    win._set_pending_questions([], status="answered")
    qapp.processEvents()
    assert win.pending_questions == []
    assert win.question_edits == {}
    assert win.question_dock.isHidden()
    assert not win.save_live_btn.isEnabled()
    assert win.tabs.tabText(win._align_tab_idx) == "Alignment Questions"
    labels = [lbl.text() for lbl in win.questions_host.findChildren(hg.QLabel)]
    assert "All questions answered; alignment continuing." in labels

    win._set_pending_questions([{"id": "Q1", "text": "Again"}], status="none")
    assert win.pending_questions == []
    labels = [lbl.text() for lbl in win.questions_host.findChildren(hg.QLabel)]
    assert "No pending questions." in labels


def test_harness_gui_save_live_answers_offline_and_error_paths(win, tmp_path, monkeypatch):
    out = tmp_path / "run.json"
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    win._set_pending_questions([{"id": "Q1", "text": "TTL?", "options": []}],
                               status="pending")
    win.question_edits["Q1"].setText("300")
    win.running = False
    win._save_live_answers()
    offline = out.with_suffix(".answers.json")
    assert offline.exists()
    payload = json.loads(offline.read_text(encoding="utf-8"))
    assert payload["clarifications"][0]["answer"] == "300"
    assert win.cfg["answers"] == str(offline)
    assert win.widgets["answers"].text() == str(offline)
    assert win.align_status.text().startswith(f"Answers saved to {offline}")
    assert "rerun" in win.align_status.text()
    assert "answers saved:" in win.activity_view.toPlainText()
    assert "--answers" in win.cmd_preview.toPlainText()

    # running with live wait disabled still saves the standalone answers file
    win.running = True
    win.live_wait_cb.setChecked(False)
    win._save_live_answers()
    assert "model is running" not in win.align_status.text()
    assert offline.exists()

    # running with live wait enabled targets the live answers path
    win.live_wait_cb.setChecked(True)
    win._save_live_answers()
    live = gc.live_answers_path(win.cfg)
    assert live.exists() and live.name == "run.live_answers.json"
    assert "model should resume shortly" in win.align_status.text()

    # OSError is reported in the status label instead of raising
    monkeypatch.setattr(gc, "save_answers",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    win._save_live_answers()
    assert win.align_status.text() == "Could not save answers: disk full"

    # no pending questions is a no-op
    win._set_pending_questions([], status="none")
    before = win.align_status.text()
    win._save_live_answers()
    assert win.align_status.text() == before


def test_harness_gui_agent_log_entry_escaping_themes_and_placeholder(win):
    win._theme = "dark"
    entry = {
        "seq": 7, "ts": 1000.0, "role": "weird", "kind": "odd",
        "title": "<T>", "text": "<script>x</script>", "data": {"k": "<v>"},
        "phase": 2,
    }
    win._show_agent_log_entry(entry)
    html_text = win.agent_log_detail.toHtml()
    plain = win.agent_log_detail.toPlainText()
    assert "&lt;T&gt;" in html_text and "&lt;script&gt;" in html_text
    assert "&lt;v&gt;" in html_text
    assert "<T>" in plain and "<script>x</script>" in plain
    assert "WEIRD" in plain and "ODD" in plain and "phase 2" in plain
    assert "#7" in plain
    assert "FULL OUTPUT" in plain and "METADATA" in plain

    for theme, planner_color in (("dark", "#c586c0"), ("light", "#8250df"),
                                 ("contrast", "#ffff66")):
        win._theme = theme
        win._show_agent_log_entry({
            "seq": 1, "ts": 1000.0, "role": "planner", "kind": "thought",
            "title": "T", "text": "x", "data": {}})
        html_theme = win.agent_log_detail.toHtml().lower()
        assert planner_color in html_theme, theme
    win._theme = "dark"
    win._show_agent_log_entry({"seq": 2, "ts": 1000.0, "title": "No body"})
    plain2 = win.agent_log_detail.toPlainText()
    assert "No body" in plain2 and "HARNESS" in plain2 and "ACTION" in plain2
    assert "FULL OUTPUT" not in plain2 and "METADATA" not in plain2

    win._show_agent_log_placeholder()
    placeholder = win.agent_log_detail.toPlainText()
    assert "No entries match the current filter" in placeholder
    assert win._ui_colors()["muted"] in win.agent_log_detail.toHtml() or \
        "Agent Log" in placeholder


def test_harness_gui_agent_log_filter_searches_data_phase_and_multiword(win):
    win._agent_log_entries = [
        {"seq": 1, "ts": 1.0, "role": "executor", "kind": "action", "phase": 2,
         "title": "Alpha edit", "text": "beta change",
         "data": {"path": "deep/file.py", "nested": {"k": "needle"}}},
        {"seq": 2, "ts": 2.0, "role": "planner", "kind": "thought", "phase": None,
         "title": "Gamma plan", "text": "thinking", "data": {}},
    ]
    win.agent_log_filter.setText("deep/file")
    assert [e["seq"] for e in win._filtered_agent_log_entries()] == [1]
    win.agent_log_filter.setText("needle")
    assert [e["seq"] for e in win._filtered_agent_log_entries()] == [1]
    win.agent_log_filter.setText("executor 2 alpha")
    assert [e["seq"] for e in win._filtered_agent_log_entries()] == [1]
    win.agent_log_filter.setText("alpha gamma")
    assert win._filtered_agent_log_entries() == []
    win.agent_log_filter.setText("")
    win.agent_log_role.setCurrentIndex(win.agent_log_role.findData("planner"))
    assert [e["seq"] for e in win._filtered_agent_log_entries()] == [2]
    win.agent_log_role.setCurrentIndex(win.agent_log_role.findData(""))
    win.agent_log_kind.setCurrentIndex(win.agent_log_kind.findData("action"))
    assert [e["seq"] for e in win._filtered_agent_log_entries()] == [1]
    win.agent_log_kind.setCurrentIndex(win.agent_log_kind.findData("thought"))
    assert [e["seq"] for e in win._filtered_agent_log_entries()] == [2]


def test_harness_gui_export_agent_log_cancel_and_error(win, tmp_path, monkeypatch):
    win._agent_log_entries = [
        {"seq": 1, "ts": 1.0, "role": "planner", "kind": "thought",
         "title": "T", "text": "body", "data": {}}]
    status_before = win.sb_left.text()
    monkeypatch.setattr(hg.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: ("", "")))
    win._export_agent_log()
    assert win.sb_left.text() == status_before

    warnings = []
    monkeypatch.setattr(hg.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: warnings.append(a)))
    monkeypatch.setattr(hg.alog, "write_markdown",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("boom")))
    monkeypatch.setattr(hg.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "x.md"), "Markdown")))
    win._export_agent_log()
    assert warnings and "Could not export log: boom" in warnings[0][2]
    assert "Exported agent log" not in win.sb_left.text()


def test_harness_gui_refresh_gate_log_tail_truncation_dedupe(win, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    win.workspace = ws
    final = _write(ws / ".gate-final.log", "\n".join(f"l{i}" for i in range(10)) + "\n")
    os.utime(final, (1_000_000_000, 1_000_000_000))
    win._refresh_gate_log()
    activity = win.activity_view.toPlainText()
    assert "--- .gate-final.log (tail) ---" in activity
    for i in range(2, 10):
        assert f"  l{i}" in activity
    assert "  l0" not in activity and "  l1" not in activity
    win._refresh_gate_log()
    assert win.activity_view.toPlainText().count("--- .gate-final.log (tail) ---") == 1

    long_line = "x" * 300
    phase = _write(ws / ".gate-phase.log", f"p0\n{long_line}\n")
    os.utime(phase, (1_000_000_100, 1_000_000_100))
    win._refresh_gate_log()
    activity2 = win.activity_view.toPlainText()
    assert "--- .gate-phase.log (tail) ---" in activity2
    assert "x" * 240 in activity2 and "x" * 241 not in activity2
    assert "  p0" in activity2
    # a different tail updates the activity log
    _write(ws / ".gate-phase.log", f"p0\n{long_line}\nnew tail\n")
    win._refresh_gate_log()
    assert "  new tail" in win.activity_view.toPlainText()


def test_harness_gui_refresh_run_log_tail_and_dedupe(win, tmp_path):
    log = _write(tmp_path / "run.log", "a\nb\nc\n")
    win.direct_log_path = log
    win._refresh_run_log()
    activity = win.activity_view.toPlainText()
    assert "log: b | c" in activity
    win._refresh_run_log()
    assert win.activity_view.toPlainText().count("log: b | c") == 1
    _write(log, "a\nb\nc\nd\n")
    win._refresh_run_log()
    assert "log: c | d" in win.activity_view.toPlainText()
    long_x, long_y = "x" * 300, "y" * 300
    _write(log, f"{long_x}\n{long_y}\n")
    win._refresh_run_log()
    activity3 = win.activity_view.toPlainText()
    assert "x" * 240 in activity3 and "x" * 241 not in activity3
    # job log path takes precedence over direct_log_path
    job_log = _write(tmp_path / "job.log", "jobline1\njobline2\n")
    win.job_id = "job-1"
    win.job_log_path = str(job_log)
    win._refresh_run_log()
    assert "log: jobline1 | jobline2" in win.activity_view.toPlainText()


def test_harness_gui_diff_error_and_coloring(win, tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    win.workspace = ws
    win.selected_rel = "a.py"
    monkeypatch.setattr(gc, "compute_diff", lambda *a, **k: {
        "diff": "--- a.py\n+++ b.py\n@@ -1 +1 @@\n-old <x>\n+new",
        "baseline": "", "current": "", "added": 1, "removed": 1})
    win._diff_sig = None
    win._refresh_selected_diff()
    plain = win.diff_view.toPlainText()
    assert "--- a.py" in plain and "+++ b.py" in plain and "@@ -1 +1 @@" in plain
    assert "-old <x>" in plain and "+new" in plain
    html_text = win.diff_view.toHtml().lower()
    for color in ("b5f4c0", "ffb4b4", "7dcfff", "8b949e"):
        assert color in html_text, color

    monkeypatch.setattr(gc, "compute_diff", lambda *a, **k: {
        "diff": "", "baseline": "", "current": "", "added": 0, "removed": 0})
    win._diff_sig = None
    win._refresh_selected_diff()
    assert "(no textual diff)" in win.diff_view.toPlainText()

    monkeypatch.setattr(gc, "compute_diff",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("<boom>")))
    win._diff_sig = None
    win._refresh_selected_diff()
    assert "<boom>" in win.diff_view.toPlainText()
    assert "&lt;boom&gt;" in win.diff_view.toHtml()

    # no workspace / no selection are no-ops
    before = win.diff_view.toPlainText()
    win.selected_rel = None
    win._refresh_selected_diff()
    assert win.diff_view.toPlainText() == before
    win.workspace = None
    win.selected_rel = "a.py"
    win._refresh_selected_diff()
    assert win.diff_view.toPlainText() == before


def test_harness_gui_render_result_full_questions_and_mutation(win):
    summary = {
        "outcome": "success_verified", "ok": True, "elapsed_s": 12.5,
        "reasons": ["a", "b"], "task": "ls3", "mode": "agent", "protocol": "design",
        "visible_exit": 0, "hidden_exit": 0, "oracle_ok": True,
        "oracle_counts": {"passed": 2}, "corpus_ok": True, "corpus_regressions": [],
        "integrity_ok": True, "integrity_tamper": [],
        "design_status": "satisfied", "design_rounds": 2, "design_elapsed_s": 3.0,
        "design_requirements": 4, "design_tests": 5, "design_phases": 2,
        "clarifications": [{"id": "Q1"}],
        "phases": [{"phase": 1, "gate_exit": 0, "oracle_ok": True,
                    "applied": 2, "rejected": 1}],
        "repair_calls": 1, "repair_applied": 1, "repair_rejected": 0,
        "agent_tests_kept": 1, "agent_tests": 2,
        "mutation": {"killed": 3, "total": 4, "survived": 1, "uncovered": 2},
        "questions": [{"id": "Q1", "text": "Pick", "options": ["a", "b"],
                       "why": "why"}],
        "questions_file": "q.json",
    }
    win._render_result(summary)
    text = win.result_view.toPlainText()
    for line in (
        "OUTCOME: success_verified   ok=True   elapsed=12.5s",
        "reasons: a; b",
        "task=ls3 mode=agent protocol=design",
        "gates: visible=0 hidden=0",
        "oracle: ok=True counts={'passed': 2}",
        "corpus: ok=True regressions=[]",
        "integrity: ok=True tamper=[]",
        "design: status=satisfied rounds=2 elapsed=3.0s reqs=4 tests=5 phases=2",
        "design clarifications used: 1",
        "  phase 1: gate=0 oracle_ok=True applied=2 rejected=1",
        "repairs: calls=1 applied=1 rejected=0",
        "agent tests: kept=1/2",
        "mutation: killed=3/4 survived=1 uncovered=2",
        "PENDING CLARIFICATION QUESTIONS (1):",
        "  Q1: Pick",
        "      options: a | b",
        "      why: why",
        "questions file: q.json",
    ):
        assert line in text, line
    assert "Use 'Fill answers" in text

    minimal = {
        "outcome": "failed", "ok": False, "elapsed_s": 0.0, "reasons": [],
        "task": "ls1", "mode": "agent", "protocol": "single",
        "mutation": {"killed": 0, "total": 0, "survived": 0, "uncovered": 0},
    }
    win._render_result(minimal)
    text2 = win.result_view.toPlainText()
    assert "OUTCOME: failed   ok=False   elapsed=0.0s" in text2
    assert "PENDING CLARIFICATION QUESTIONS" not in text2
    assert "questions file:" not in text2


# ---------------------------------------------------------------------------
# Regression tests for docs_builder/gui_config bugs found during expansion
# ---------------------------------------------------------------------------

def test_regression_enum_without_decorator_is_summarized():
    node = ast.parse("class Color(Enum):\n    RED = 1\n    BLUE = 2\n").body[0]
    fields, attrs = db._class_fields(node)
    summary = db.infer_class_summary(node, db._base_names(node), fields, attrs, [])
    assert summary == "Enumeration with members: RED, BLUE."


def test_regression_attrs_only_class_mentions_attributes():
    node = ast.parse("class Flags:\n    A = 1\n    B = 2\n").body[0]
    fields, attrs = db._class_fields(node)
    summary = db.infer_class_summary(node, [], fields, attrs, [])
    assert summary == "Class Flags. Also defines class attribute(s): A, B."


def test_regression_multiline_module_doc_rendered_in_html_and_qt(tmp_path):
    repo = _make_repo(tmp_path, {
        "__init__.py": "",
        "mod.py": '"""First line.\n\nSecond paragraph."""\nX = 1\n',
    })
    mod = db.parse_module(repo, repo / "pkg" / "mod.py", "pkg")
    html_frag = db.module_fragment_html(mod)
    assert '<div class="doc"><p>First line.</p><p>Second paragraph.</p></div>' in html_frag
    qt_frag = db.render_qt_module_html(mod)
    assert "Second paragraph." in qt_frag


def test_regression_answers_without_id_are_saved(tmp_path):
    target = tmp_path / "answers.json"
    questions = [{"question": "No id?"}]
    gc.save_answers(target, {"": "yes"}, questions)
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["clarifications"][0]["answer"] == "yes"


def test_gui_editor_code_editor_options_appearance_and_tab():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from gui_editor import CodeEditor, MONO_FONT
    app = QApplication.instance() or QApplication([])
    assert MONO_FONT.fixedPitch() is True
    ed0 = CodeEditor(read_only=True, wrap=False, show_line_numbers=False)
    assert ed0.isReadOnly() is True
    assert ed0.has_line_numbers() is False
    assert ed0.lineWrapMode() == ed0.lineWrapMode().NoWrap
    ed = CodeEditor(show_line_numbers=True, wrap=False)
    ed.setPlainText("one\ntwo\nthree")
    assert ed.has_line_numbers() is True
    assert ed.line_number_area_width() > 0
    assert ed.line_number_area().sizeHint().width() == ed.line_number_area_width()
    assert ed.line_number_area().objectName() == "lineNumberGutter"
    ed.apply_appearance(font_size=11, show_line_numbers=False, tab_size=2,
                        wrap=True, gutter_bg="#000000", gutter_fg="#111111",
                        gutter_fg_current="#222222", line_sep="#333333",
                        current_line_bg="#444444")
    assert ed.has_line_numbers() is False
    assert ed.line_number_area_width() == 0
    assert ed.lineWrapMode() == ed.lineWrapMode().WidgetWidth
    ed.set_show_line_numbers(True)
    ed.set_mono_font(9)
    assert ed.has_line_numbers() is True
    ed.setPlainText("")
    ed.setFocus()
    QTest.keyClick(ed, Qt.Key_Tab)
    assert ed.toPlainText() == " " * 2
    app.processEvents()


def test_mutation_gui_theme_colors_and_apply_palette_font():
    pytest.importorskip("PySide6")
    import gui_theme as gt
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    assert gt.editor_colors("light")["gutter_fg_current"] == "#1f2328"
    assert gt.editor_colors("dark")["line_sep"] == "#333333"
    assert gt.editor_colors("contrast")["line_sep"] == "#ffffff"
    changed = gt.apply_theme(app, "light", 11)
    assert changed is True
    assert app.property("longscope_theme_key") == "light:11"
    pal = app.palette()
    c = gt.theme_colors("light")
    assert pal.color(QPalette.Window).name() == c["bg"]
    assert pal.color(QPalette.WindowText).name() == c["text"]
    assert pal.color(QPalette.Base).name() == c["bg"]
    assert pal.color(QPalette.AlternateBase).name() == c["panel"]
    assert pal.color(QPalette.ToolTipBase).name() == c["tooltip_bg"]
    assert pal.color(QPalette.ToolTipText).name() == c["tooltip_fg"]
    assert pal.color(QPalette.Text).name() == c["text"]
    assert pal.color(QPalette.Button).name() == c["button"]
    assert pal.color(QPalette.ButtonText).name() == c["button_text"]
    assert pal.color(QPalette.BrightText).name() == c["text_bright"]
    assert pal.color(QPalette.Highlight).name() == c["accent_soft"]
    assert pal.color(QPalette.HighlightedText).name() == c["text_bright"]
    assert pal.color(QPalette.Link).name() == c["link"]
    assert pal.color(QPalette.PlaceholderText).name() == c["placeholder"]
    assert pal.color(QPalette.Mid).name() == c["border"]
    assert pal.color(QPalette.Dark).name() == c["bg"]
    assert app.font().pointSize() == 11
    assert gt.apply_theme(app, "light", 11) is False
    assert gt.apply_theme(None, "dark", 9) is False
    # default/None font size handling
    assert gt.apply_theme(app, "dark", None) is True
    assert app.property("longscope_theme_key") == "dark:9"
