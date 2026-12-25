"""Extra CPU-only edge-case tests for tools/longscope_twoagent.py.

Complements test_harness.py, test_harness_repairs.py, test_harness_gates.py
and test_repo_index.py: pure in-process tests with tmp_path and monkeypatch.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_twoagent as ta  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_harness_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("HARNESS_") or k.startswith("LLAMA_"):
            monkeypatch.delenv(k, raising=False)
    ta._DOC_LOCAL.__dict__.pop("warnings", None)
    yield
    ta._DOC_LOCAL.__dict__.pop("warnings", None)
    ta._agent_log.reset()
    ta._events.configure(None, None)


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "tests").mkdir()
    return ws


# ---------------------------------------------------------------------------
# salvage_edits / template echo detection
# ---------------------------------------------------------------------------

def test_salvage_edits_truncated_json_keeps_only_complete_edits():
    raw = ('{"edits":['
           '{"path":"whack26/a.py","find":"x = 1","replace":"x = 2"},'
           '{"path":"whack26/b.py","find":"y = 1","replace":"y = 2"},'
           '{"path":"whack26/c.py","find":"z = 1","replace":"z = trun')
    edits = ta.salvage_edits(raw)
    assert edits == [
        {"path": "whack26/a.py", "find": "x = 1", "replace": "x = 2"},
        {"path": "whack26/b.py", "find": "y = 1", "replace": "y = 2"},
    ]
    assert ta.salvage_edits("no path fields here") == []
    assert ta.salvage_edits("") == []


def test_salvage_edits_preserves_patch_alias_and_line_ranges():
    raw = ('{"path":"whack26/a.py","patch":"--- a/whack26/a.py\\n'
           '+++ b/whack26/a.py\\n@@ -1 +1 @@\\n-x = 1\\n+x = 2"}'
           '{"path":"whack26/b.py","line_start":2,"line_end":3,"replace":"X"}'
           '{"path":"whack26/c.py","line":5,"replace":"Y"}')
    edits = ta.salvage_edits(raw)
    assert len(edits) == 3
    assert "diff" in edits[0] and "patch" not in edits[0]
    assert edits[0]["path"] == "whack26/a.py"
    assert "@@ -1 +1 @@" in edits[0]["diff"]
    assert edits[1] == {"path": "whack26/b.py", "line_start": 2,
                        "line_end": 3, "replace": "X"}
    assert edits[2] == {"path": "whack26/c.py", "line": 5, "replace": "Y"}


def test_salvage_edits_whole_file_string_class_replace_and_create():
    raw = ('{"path":"whack26/w.py","whole_file":"x = 1\\n"}'
           '{"path":"whack26/a.py","symbol":"Box.foo","create":true,'
           '"replace":"def foo(self):\\n    return 1"}'
           '{"path":"whack26/b.py","class":"Box",'
           '"replace":"def bar(self):\\n    return 2"}')
    edits = ta.salvage_edits(raw)
    assert edits[0] == {"path": "whack26/w.py", "whole_file": True,
                        "content": "x = 1\n"}
    assert edits[1] == {"path": "whack26/a.py", "symbol": "Box.foo",
                        "replace": "def foo(self):\n    return 1",
                        "create": True}
    assert edits[2] == {"path": "whack26/b.py", "class": "Box",
                        "replace": "def bar(self):\n    return 2"}
    assert "create" not in edits[2]


def test_salvage_edits_drops_template_echoes_and_invalid_escapes():
    raw = ('{"edits":['
           '{"path":"relative/path.py","find":"x","replace":"y"},'
           '{"path":"whack26/a.py","symbol":"Box.foo",'
           '"replace":"def foo(self): ..."},'
           '{"path":"bad\\qescape.py","find":"a","replace":"b"},'
           '{"path":"whack26/ok.py","find":"a = 1","replace":"a = 2"}'
           ']}')
    assert ta.salvage_edits(raw) == [
        {"path": "whack26/ok.py", "find": "a = 1", "replace": "a = 2"}]


def test_is_template_echo_edit_variants():
    assert ta.is_template_echo_edit(None) == "edit is not an object"  # type: ignore[arg-type]
    assert "placeholder path" in (ta.is_template_echo_edit(
        {"path": "path.py", "find": "x", "replace": "y"}) or "")
    assert "placeholder path" in (ta.is_template_echo_edit(
        {"path": "<path>", "find": "x", "replace": "y"}) or "")
    assert "placeholder path" in (ta.is_template_echo_edit(
        {"path": "whack26/foo...", "find": "x", "replace": "y"}) or "")
    assert "placeholder path" in (ta.is_template_echo_edit(
        {"path": "path/to", "find": "x", "replace": "y"}) or "")
    assert "placeholder text in replace" in (ta.is_template_echo_edit(
        {"path": "whack26/a.py", "find": "x", "replace": "<real code>"}) or "")
    assert "placeholder body in new_method" in (ta.is_template_echo_edit(
        {"path": "whack26/a.py", "class": "Box",
         "new_method": "def foo(self): ..."}) or "")
    assert "placeholder body in content" in (ta.is_template_echo_edit(
        {"path": "whack26/a.py", "whole_file": True, "content": "..."}) or "")
    assert "placeholder symbol" in (ta.is_template_echo_edit(
        {"path": "whack26/a.py", "symbol": "ClassName",
         "replace": "def x(self):\n    pass\n"}) or "")
    assert "placeholder class" in (ta.is_template_echo_edit(
        {"path": "whack26/a.py", "class": "<ExistingClass>",
         "new_method": "def x(self):\n    pass\n"}) or "")
    assert ta.is_template_echo_edit(
        {"path": "whack26/a.py", "find": "return 1", "replace": "return 2"}) is None


# ---------------------------------------------------------------------------
# unified diff / whole-file application
# ---------------------------------------------------------------------------

def test_unified_diff_multi_hunk_and_no_newline():
    src = "a = 1\nb = 2\nc = 3\nd = 4\n"
    diff = ("--- a/whack26/m.py\n+++ b/whack26/m.py\n"
            "@@ -1,2 +1,2 @@\n-a = 1\n+a = 10\n b = 2\n"
            "@@ -3,2 +3,2 @@\n c = 3\n-d = 4\n+d = 40\n")
    new_src, err = ta.apply_unified_diff(src, diff)
    assert err is None
    assert new_src == "a = 10\nb = 2\nc = 3\nd = 40\n"
    # "\ No newline at end of file" is honoured on both sides
    no_nl = ("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-x = 1\n"
             "\\ No newline at end of file\n+x = 2\n"
             "\\ No newline at end of file\n")
    new_src, err = ta.apply_unified_diff("x = 1", no_nl)
    assert err is None and new_src == "x = 2"


def test_unified_diff_error_modes():
    new_src, err = ta.apply_unified_diff(
        "x = 20\n", "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-x = 999\n+x = 0\n")
    assert new_src is None
    assert "diff hunk 1 mismatch at line 1" in err
    assert "expected 'x = 999'" in err and "file has 'x = 20'" in err
    # declared line does not match, but the context matches twice elsewhere
    new_src, err = ta.apply_unified_diff(
        "z\nx\nx\n", "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-x\n+y\n")
    assert new_src is None and "ambiguous: context matches 2 places" in err
    # second hunk resolves to a position before the first hunk ended
    overlap = ("--- a/m\n+++ b/m\n@@ -2 +2 @@\n-b\n+B\n"
               "@@ -2 +2 @@\n-b\n+C\n")
    new_src, err = ta.apply_unified_diff("a\nb\nc\n", overlap)
    assert new_src is None
    assert "diff hunk 2 overlaps or is out of order at line 2" in err
    # multi-file diff rejected by the single-file helper
    multi = ("--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-a\n+b\n"
             "--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n-c\n+d\n")
    new_src, err = ta.apply_unified_diff("a\n", multi)
    assert new_src is None and "touches multiple files" in err
    new_src, err = ta.apply_unified_diff("a\n", "--- a/a.py\n+++ b/a.py\n")
    assert new_src is None and "contains no hunks" in err


def test_apply_edits_diff_create_explicit_path_errors_and_immutable_tests(tmp_path):
    ws = _ws(tmp_path)
    (ws / "tests" / "test_visible.py").write_text(
        "def test_v():\n    assert 1 == 1\n", encoding="utf-8")
    new_diff = ("--- /dev/null\n+++ b/whack26/created.py\n"
                "@@ -0,0 +1,2 @@\n+def f():\n+    return 1\n")
    applied, rejected = ta.apply_edits(ws, [{"diff": new_diff}], log=False)
    assert [x.replace("\\", "/") for x in applied] == ["whack26/created.py"]
    assert rejected == []
    assert (ws / "whack26" / "created.py").read_text(encoding="utf-8") == (
        "def f():\n    return 1\n")
    account_diff = ("--- /dev/null\n+++ b/tests/test_agent_p1.py\n"
                    "@@ -0,0 +1,2 @@\n+def test_ok():\n+    assert True\n")
    applied, rejected = ta.apply_edits(ws, [{"diff": account_diff}], log=False)
    assert rejected == [] and (ws / "tests" / "test_agent_p1.py").exists()
    # multi-section diff with an explicit single path
    multi = (new_diff +
             "--- /dev/null\n+++ b/whack26/other.py\n"
             "@@ -0,0 +1 @@\n+X = 1\n")
    applied, rejected = ta.apply_edits(
        ws, [{"path": "whack26/multi.py", "diff": multi}], log=False)
    assert applied == []
    assert "unified diff touches multiple files but edit gives one path" in rejected[0]["why"]
    # diff with no hunks
    applied, rejected = ta.apply_edits(
        ws, [{"path": "whack26/created.py", "diff": "--- a/x\n+++ b/x\n"}], log=False)
    assert applied == [] and rejected[0]["why"] == "unified diff contains no hunks"
    # header path under the evaluator's tests/ is immutable
    immutable_diff = ("--- a/tests/test_visible.py\n+++ b/tests/test_visible.py\n"
                      "@@ -1,2 +1,2 @@\n def test_v():\n-    assert 1 == 1\n"
                      "+    assert True\n")
    applied, rejected = ta.apply_edits(ws, [{"diff": immutable_diff}], log=False)
    assert applied == []
    assert "evaluator test file is immutable" in rejected[0]["why"]
    assert "assert 1 == 1" in (ws / "tests" / "test_visible.py").read_text(encoding="utf-8")


def test_apply_edits_whole_file_forms_syntax_and_duplicate_guards(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "whack26" / "m.py"
    p.write_text("x = 1\n", encoding="utf-8")
    # whole_file True with replace fallback (no content key)
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "whole_file": True, "replace": "x = 9\n"}], log=False)
    assert applied and not rejected and p.read_text(encoding="utf-8") == "x = 9\n"
    # empty whole-file content rejected
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "whole_file": True, "content": "  \n"}], log=False)
    assert applied == [] and rejected[0]["why"] == "whole file content is empty"
    # whole_file False is not whole-file mode: it falls through to find/replace
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "whole_file": False,
        "find": "x = 9", "replace": "x = 10"}], log=False)
    assert applied and not rejected and p.read_text(encoding="utf-8") == "x = 10\n"
    # syntax guard
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "whole_file": True, "content": "def broken(:\n"}],
        log=False)
    assert applied == [] and rejected[0]["why"].startswith("syntax:")
    # duplicate def guard
    dup_src = "def f():\n    return 1\n\ndef f():\n    return 2\n"
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "whole_file": True, "content": dup_src}], log=False)
    assert applied == []
    assert rejected[0]["why"] == "would create a duplicate def f: replace the existing one"
    assert p.read_text(encoding="utf-8") == "x = 10\n"
    assert ta._whole_file_content({"whole_file": False, "replace": "x"}) == (False, None)


def test_apply_edits_doc_audit_hard_reject_and_soft_warnings(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "whack26" / "w.py"
    p.write_text('def f():\n    """W."""\n    return 1\n', encoding="utf-8")
    # documenting a non-existent parameter is a hard rejection
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/w.py", "symbol": "f",
        "replace": 'def f():\n    """:param ghost: nope."""\n    return 1\n'}],
        log=False)
    assert applied == []
    assert rejected[0]["why"] == (
        "f: docstring documents :param ghost: which is not an argument")
    # signature change without docstring update is only a warning
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/w.py", "symbol": "f",
        "replace": 'def f(a=1):\n    """W."""\n    return 1\n'}], log=False)
    assert applied and not rejected
    assert "f: signature changed ( -> a) but its docstring was not updated" in ta._doc_warnings()
    # new public definition without docstring warns; private does not
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/w.py", "symbol": "helper", "create": True,
        "replace": "def helper():\n    return 1\n"}], log=False)
    assert applied and not rejected
    assert ta._doc_warnings() == ["helper: new public definition has no docstring"]
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/w.py", "symbol": "_hidden", "create": True,
        "replace": "def _hidden():\n    return 1\n"}], log=False)
    assert applied and not rejected and ta._doc_warnings() == []


def test_apply_edits_doctest_failure_rolls_back_and_removes_new_file(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "whack26" / "d.py"
    old = ('def f():\n    """\n    >>> f()\n    1\n    """\n    return 1\n')
    p.write_text(old, encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/d.py", "find": "return 1", "replace": "return 2"}],
        log=False)
    assert applied == []
    assert rejected[0]["why"].startswith("doctest failed:")
    assert p.read_text(encoding="utf-8") == old
    bad_new = ('def g():\n    """\n    >>> g()\n    1\n    """\n    return 2\n')
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/new_doctest.py", "find": "", "replace": bad_new}],
        log=False)
    assert applied == []
    assert rejected[0]["why"].startswith("doctest failed:")
    assert not (ws / "whack26" / "new_doctest.py").exists()


def test_apply_edits_path_safety_empty_find_missing_and_stop_on_reject(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "whack26" / "m.py"
    p.write_text("x = 1\n", encoding="utf-8")
    edits = [
        {"path": "../evil.py", "find": "", "replace": "x = 1\n"},
        {"path": "elsewhere/m.py", "find": "x", "replace": "y"},
        {"path": "", "find": "x", "replace": "y"},
        {"path": "whack26/m.py", "find": "", "replace": "x = 2\n"},
        {"path": "whack26/new.py", "find": "x", "replace": "y"},
        {"path": "whack26/new.py", "symbol": "Box.x",
         "replace": "def x(self):\n    pass\n"},
        {"path": "whack26/new.py", "find": "", "replace": "  \n"},
        {"path": "whack26/deep/new.py", "find": "", "replace": "X = 1\n"},
    ]
    applied, rejected = ta.apply_edits(ws, edits, log=False)
    assert [x.replace("\\", "/") for x in applied] == ["whack26/deep/new.py"]
    assert [r["why"] for r in rejected] == [
        "bad path", "bad path", "bad path", "empty find on existing file",
        "file missing", "file missing", "empty file content"]
    assert p.read_text(encoding="utf-8") == "x = 1\n"
    assert not (ws / "whack26" / "new.py").exists()
    assert not (ws / "evil.py").exists()
    assert (ws / "whack26" / "deep" / "new.py").read_text(encoding="utf-8") == "X = 1\n"
    # stop_on_reject stops after the first bad path
    applied, rejected = ta.apply_edits(ws, [
        {"path": "elsewhere/m.py", "find": "x", "replace": "y"},
        {"path": "whack26/m.py", "find": "x = 1", "replace": "x = 5"},
    ], stop_on_reject=True, log=False)
    assert applied == [] and len(rejected) == 1
    assert p.read_text(encoding="utf-8") == "x = 1\n"


def test_apply_edits_max_edits_zero_and_raw_batch_budget(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "whack26" / "m.py"
    p.write_text("a = 1\nb = 2\n", encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "find": "a = 1", "replace": "a = 2"}],
        max_edits=0, log=False)
    assert applied == []
    assert rejected[0]["why"] == "batch exceeds 0 edits; split into smaller batches"
    # rejected template echoes still consume the raw edit index
    applied, rejected = ta.apply_edits(ws, [
        {"path": "relative/path.py", "find": "x", "replace": "y"},
        {"path": "whack26/m.py", "find": "a = 1", "replace": "a = 10"},
        {"path": "whack26/m.py", "find": "b = 2", "replace": "b = 20"},
    ], max_edits=2, log=False)
    assert len(applied) == 1
    assert len(rejected) == 2
    assert rejected[0]["why"].startswith("template echo rejected:")
    assert rejected[1]["why"] == "batch exceeds 2 edits; split into smaller batches"
    assert p.read_text(encoding="utf-8") == "a = 10\nb = 2\n"


# ---------------------------------------------------------------------------
# structured edits
# ---------------------------------------------------------------------------

def test_structured_edits_decorator_removed_and_async_replaced(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "whack26" / "m.py"
    p.write_text('class Box:\n    """B."""\n    @staticmethod\n'
                 '    def build():\n        return 1\n', encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "symbol": "Box.build",
        "replace": "def build():\n    return 2\n"}], log=False)
    assert applied and not rejected
    src = p.read_text(encoding="utf-8")
    assert "@staticmethod" not in src
    assert "    def build():\n        return 2\n" in src
    a = ws / "whack26" / "a.py"
    a.write_text("async def fetch():\n    return 1\n", encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/a.py", "symbol": "fetch",
        "replace": "async def fetch():\n    return 2\n"}], log=False)
    assert applied and not rejected
    assert a.read_text(encoding="utf-8") == "async def fetch():\n    return 2\n"


def test_structured_edits_line_range_errors_and_single_line(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "whack26" / "m.py"
    p.write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")
    edits = [
        {"path": "whack26/m.py", "line": 4, "replace": "X"},
        {"path": "whack26/m.py", "line_start": 0, "line_end": 1, "replace": "X"},
        {"path": "whack26/m.py", "line_start": 3, "line_end": 2, "replace": "X"},
        {"path": "whack26/m.py", "line_start": "abc", "line_end": 1, "replace": "X"},
        {"path": "whack26/m.py", "line_start": 1, "replace": "X"},
    ]
    applied, rejected = ta.apply_edits(ws, edits, log=False)
    assert applied == []
    assert [r["why"] for r in rejected] == [
        "line range 4-4 out of bounds (1-3)",
        "line range 0-1 out of bounds (1-3)",
        "line range 3-2 out of bounds (1-3)",
        "invalid line_start/line_end",
        "invalid line_start/line_end",
    ]
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "line": 2, "replace": "B\n"}], log=False)
    assert applied and not rejected
    assert p.read_text(encoding="utf-8") == "a = 1\nB\nc = 3\n"
    # replacing the last line with text lacking a newline keeps it without one
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "line_start": 3, "line_end": 3,
        "replace": "Z"}], log=False)
    assert applied and not rejected
    assert p.read_text(encoding="utf-8") == "a = 1\nB\nZ"


def test_fuzzy_replace_helper_and_duplicate_find_guard(tmp_path):
    assert ta._fuzzy_replace("x  =  1\n", "x = 1", "x = 2") == ("x = 2\n", 1)
    assert ta._fuzzy_replace("x = 1\n", "y = 2", "z") == (None, 0)
    assert ta._fuzzy_replace("x = 1\nx = 1\n", "x = 1", "x = 2") == (None, 2)
    assert ta._fuzzy_replace("x = 1\n", "   ", "z") == (None, 0)
    ws = _ws(tmp_path)
    p = ws / "whack26" / "m.py"
    p.write_text("x = 1\nx = 1\n", encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "find": "x  =  1", "replace": "x = 2"}], log=False)
    assert applied == []
    why = rejected[0]["why"]
    assert why.startswith("find occurs 2x (fuzzy)")
    assert "closest current line" in why
    assert p.read_text(encoding="utf-8") == "x = 1\nx = 1\n"
    p.write_text("y  =  5\n", encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "find": "y = 5", "replace": "y = 6"}], log=False)
    assert applied and not rejected
    assert p.read_text(encoding="utf-8") == "y = 6\n"


def test_create_symbol_edges_ambiguous_duplicates_and_indent_helper(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "whack26" / "m.py"
    p.write_text('class Box:\n    """B."""\n    def put(self, k):\n        return k\n',
                 encoding="utf-8")
    edits = [
        {"path": "whack26/m.py", "class": "Box", "new_method": "  \n"},
        {"path": "whack26/m.py", "class": "Nope",
         "new_method": "def x(self):\n    pass\n"},
        {"path": "whack26/m.py", "symbol": "Box.zzz",
         "replace": "def zzz(self):\n    pass\n"},
        {"path": "whack26/m.py", "class": "Box",
         "new_method": "def put(self, k):\n    return 2\n"},
    ]
    applied, rejected = ta.apply_edits(ws, edits, log=False)
    assert applied == []
    assert [r["why"] for r in rejected] == [
        "new_method/create content is empty",
        "class 'Nope' not found",
        "symbol 'Box.zzz' matches 0 definitions",
        "would create a duplicate def put: replace the existing one",
    ]
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "symbol": "top_fn", "create": True,
        "replace": "def top_fn():\n    return 7\n"}], log=False)
    assert applied and not rejected
    src = p.read_text(encoding="utf-8")
    assert src.endswith("def top_fn():\n    return 7\n")
    compile(src, "m.py", "exec")
    dup = ws / "whack26" / "dup.py"
    dup.write_text('class Dupe:\n    def a(self):\n        return 1\n\n'
                   'class Dupe:\n    def b(self):\n        return 2\n',
                   encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/dup.py", "symbol": "Dupe.a",
        "replace": "def a(self):\n    return 3\n"}], log=False)
    assert applied == []
    assert rejected[0]["why"] == "symbol 'Dupe.a' matches 2 definitions"
    assert ta._indent_replacement("    x = 1\n", 4) == "    x = 1\n"
    assert ta._indent_replacement("def f():\n\n    pass\n", 4) == (
        "    def f():\n\n        pass\n")


# ---------------------------------------------------------------------------
# required symbols / phase contract / ast preflight
# ---------------------------------------------------------------------------

def test_required_symbols_inventory_inheritance_hasattr_and_contract(tmp_path):
    ws = _ws(tmp_path)
    (ws / "whack26" / "a.py").write_text(
        'class Base:\n'
        '    """B."""\n'
        '    def __init__(self, schema=None):\n'
        '        """Init."""\n'
        '        self.schema = schema\n'
        'class Child(Base):\n'
        '    """C."""\n'
        '    kind = "x"\n'
        '    def put(self, k):\n'
        '        return k\n', encoding="utf-8")
    (ws / "whack26" / "b.py").write_text(
        'class Child:\n    """Other."""\n    def __init__(self, **kw):\n        pass\n',
        encoding="utf-8")
    (ws / "tests" / "test_a.py").write_text(
        'from whack26.a import Child\n'
        'def test_api():\n'
        '    c = Child(schema=1)\n'
        '    assert hasattr(c, "invalidate")\n'
        '    Child.build()\n', encoding="utf-8")
    task = {
        "spec": ("def helper(x) is required.\n"
                 "Child constructor takes schema=.\n"
                 "Unknown.foo and Child.__str__ and Child.Child ignored."),
        "required_files": ["whack26/a.py"],
        "visible_test_paths": ["tests\\test_a.py"],
    }
    inv = ta.required_symbol_inventory(ws, task)
    by_sym = {e["symbol"]: e for e in inv["items"]}
    assert set(by_sym) == {"helper", "Child.build", "Child.invalidate", "Child.schema"}
    assert by_sym["helper"]["kind"] == "function"
    assert by_sym["helper"]["exists"] is False
    assert by_sym["helper"]["detail"] == "missing function"
    build = by_sym["Child.build"]
    assert build["kind"] == "method" and build["exists"] is False
    assert build["path"] == "whack26/a.py" and build["detail"] == "missing member"
    assert any("tests/test_a.py" in ev and "calls Child.build()" in ev
               for ev in build["evidence"])
    inval = by_sym["Child.invalidate"]
    assert any("hasattr(Child, 'invalidate')" in ev for ev in inval["evidence"])
    sch = by_sym["Child.schema"]
    assert sch["kind"] == "kwarg" and sch["exists"] is True
    assert sch["path"] == "whack26/a.py" and sch["detail"] == "accepted"
    assert any("constructor" in ev for ev in sch["evidence"])
    text = ta.required_symbols_text(ws, task, inventory=inv)
    assert ("- Required symbols: helper (MISSING - create it), "
            "Child.build (MISSING - create it), "
            "Child.invalidate (MISSING - create it)") in text
    assert "- Existing required symbols: Child(schema=)" in text
    assert "- Existing Child members: kind, put" in text
    contract = ta.phase_contract_text(
        ws, task, {"id": 1, "files": ["whack26/a.py"]})
    assert "- Target files: whack26/a.py" in contract
    assert "- Visible test files: tests/test_a.py" in contract
    assert "- Test functions: test_api" in contract
    assert "  - assert hasattr(c, \"invalidate\")" in contract
    assert "Required symbols: helper (MISSING - create it)" in contract
    assert "If a required method/function does not exist yet, ADD it with" in contract


def test_required_symbols_conservative_and_kwarg_not_accepted(tmp_path):
    ws = _ws(tmp_path)
    (ws / "whack26" / "plain.py").write_text(
        'class Plain:\n'
        '    """P."""\n'
        '    def __init__(self, a=None):\n'
        '        """Init."""\n'
        '        self.a = a\n'
        'class ChildPlain(Plain):\n'
        '    """CP."""\n'
        'class Kw:\n'
        '    """K."""\n'
        '    def __init__(self, **kw):\n'
        '        pass\n'
        'def present_fn():\n'
        '    """P."""\n'
        '    return 1\n', encoding="utf-8")
    task = {
        "spec": ("Plain constructor takes b=.\n"
                 "Kw constructor takes z=.\n"
                 "def top_missing(\n"
                 "def present_fn(\n"
                 "Unknown.missing, plain.b, Plain.Plain and Plain.__x__ ignored."),
        "required_files": ["whack26/plain.py"],
    }
    inv = ta.extract_required_symbols(ws, task)
    by_key = {(e["kind"], e["symbol"]): e for e in inv}
    plain_b = by_key[("kwarg", "Plain.b")]
    assert plain_b["exists"] is False
    assert plain_b["detail"] == "not accepted by Plain.__init__"
    assert plain_b["display"] == "Plain(b=)"
    assert by_key[("kwarg", "Kw.z")]["exists"] is True
    assert by_key[("function", "top_missing")]["exists"] is False
    present = by_key[("function", "present_fn")]
    assert present["exists"] is True and present["detail"] == "exists"
    assert present["path"] == "whack26/plain.py"
    assert not any(e["symbol"] == "Unknown.missing" for e in inv)
    assert not any(e["symbol"] == "plain.b" for e in inv)
    assert not any(e["symbol"] == "Plain.Plain" for e in inv)
    assert not any(e["symbol"] == "Plain.__x__" for e in inv)
    # phase contract extraction limits assertions and skips missing/oracle noise
    (ws / "tests" / "test_many.py").write_text(
        "\n".join(["def test_one():", "    assert 1 == 1"] +
                  [f"    assert {i} == {i}" for i in range(1, 20)]),
        encoding="utf-8")
    oracle_file = tmp_path / "oracle.py"
    oracle_file.write_text(
        "def relation_one():\n    pass\n\n"
        "def not_a_relation():\n    pass\n\n"
        "async def relation_two():\n    pass\n", encoding="utf-8")
    contract = ta.phase_contract_text(
        ws,
        {"spec": [], "visible_test_paths": ["tests/test_many.py",
                                            "tests/test_missing.py"]},
        {"id": 1, "files": ["whack26/plain.py"]},
        oracle={"file": str(oracle_file)},
    )
    assert "- Oracle relations: relation_one, relation_two" in contract
    assert "relation_one" in contract and "not_a_relation" not in contract
    assert contract.count("  - assert ") == 16
    assert "tests/test_missing.py" in contract  # listed even though unreadable


def test_required_symbols_preferred_path_and_evidence_dedup(tmp_path):
    ws = _ws(tmp_path)
    (ws / "whack26" / "a.py").write_text(
        "class Same:\n    def a(self):\n        return 1\n", encoding="utf-8")
    (ws / "whack26" / "b.py").write_text(
        "class Same:\n    def b(self):\n        return 2\n", encoding="utf-8")
    task = {
        "spec": "Same.b\nSame.b\nSame.zzz",
        "required_files": ["whack26/b.py"],
    }
    inv = ta.required_symbol_inventory(ws, task)
    by_sym = {e["symbol"]: e for e in inv["items"]}
    b = by_sym["Same.b"]
    assert b["exists"] is True and b["path"] == "whack26/b.py"
    assert b["evidence"] == ["spec: Same.b"]
    z = by_sym["Same.zzz"]
    assert z["exists"] is False and z["path"] == "whack26/b.py"
    assert z["detail"] == "missing member"
    assert inv["missing"] == [z]
    text = ta.required_symbols_text(ws, task, inventory=inv)
    assert text == ("- Required symbols: Same.zzz (MISSING - create it)\n"
                    "- Existing required symbols: Same.b\n"
                    "- Existing Same members: a, b")


def test_ast_contract_preflight_passing_dedup_and_missing_kwarg(tmp_path):
    ws = _ws(tmp_path)
    (ws / "whack26" / "good.py").write_text(
        'class Child:\n'
        '    """C."""\n'
        '    def __init__(self, schema=None):\n'
        '        """Init."""\n'
        '        self.schema = schema\n', encoding="utf-8")
    task = {"spec": "Child constructor takes schema=.", "required_files": ["whack26/good.py"]}
    pf = ta.ast_contract_preflight(
        ws, task, applied=["whack26/good.py", "whack26/good.py", "notes.txt"])
    assert pf["ok"] is True and pf["errors"] == []
    assert pf["checked"] == ["whack26/good.py"]
    assert pf["missing_symbols"] == [] and pf["missing_kwargs"] == []
    (ws / "whack26" / "plain.py").write_text(
        'class Plain:\n    """P."""\n    def __init__(self, a=None):\n'
        '        """Init."""\n        self.a = a\n', encoding="utf-8")
    task2 = {"spec": "Plain constructor takes b=.", "required_files": ["whack26/plain.py"]}
    pf2 = ta.ast_contract_preflight(ws, task2, applied=["whack26/plain.py"])
    assert pf2["ok"] is False
    assert pf2["missing_symbols"] == []
    assert len(pf2["missing_kwargs"]) == 1
    assert pf2["missing_kwargs"][0]["symbol"] == "Plain.b"
    assert len(pf2["errors"]) == 1
    assert "Plain.__init__ does not accept required constructor kwarg b=" in pf2["errors"][0]
    assert "(evidence: spec:" in pf2["errors"][0]


def test_ast_contract_preflight_syntax_line_class_dup_and_missing_symbol(tmp_path):
    ws = _ws(tmp_path)
    (ws / "whack26" / "bad.py").write_text("x = 1\ndef broken(:\n", encoding="utf-8")
    (ws / "whack26" / "dupcls.py").write_text(
        'class C:\n    """C."""\n    def m(self):\n        return 1\n'
        '    def m(self):\n        return 2\n', encoding="utf-8")
    task = {"spec": "def needed(", "required_files": []}
    pf = ta.ast_contract_preflight(
        ws, task, applied=["whack26/bad.py", "whack26/dupcls.py"])
    assert pf["ok"] is False
    assert pf["checked"] == ["whack26/bad.py", "whack26/dupcls.py"]
    errs = "\n".join(pf["errors"])
    assert "whack26/bad.py: syntax error line 2:" in errs
    assert "whack26/dupcls.py: duplicate def m: replace the existing definition" in errs
    assert "AST contract: missing required symbol needed" in errs
    assert [e["symbol"] for e in pf["missing_symbols"]] == ["needed"]
    # property getter/setter pairs are exempt from duplicate-def detection
    prop = ("class Box:\n    @property\n    def v(self):\n        return 1\n"
            "    @v.setter\n    def v(self, x):\n        pass\n")
    (ws / "whack26" / "prop.py").write_text(prop, encoding="utf-8")
    assert ta.ast_contract_preflight(ws, None, applied=["whack26/prop.py"])["ok"] is True


# ---------------------------------------------------------------------------
# rejection classification
# ---------------------------------------------------------------------------

def test_classify_rejection_edge_cases():
    assert ta.classify_rejection("") == "other"
    assert ta.classify_rejection("   ") == "other"
    assert ta.classify_rejection("SyntaxError: bad") == "syntax"
    assert ta.classify_rejection("syntax in current file: bad") == "syntax"
    assert ta.classify_rejection("would create a duplicate definition x") == "duplicate_def"
    assert ta.classify_rejection("tautological tests are rejected") == "doc"
    assert ta.classify_rejection("empty find on existing file") == "find0"
    assert ta.classify_rejection("find/replace anchors failed") == "find0"
    assert ta.classify_rejection("no matches for symbol") == "missing_symbol"
    assert ta.classify_rejection("applied file is missing") == "missing_symbol"
    assert ta.classify_rejection(
        "AST contract: X.__init__ does not accept required constructor kwarg y=") == "missing_symbol"
    assert ta.classify_rejection("bad path") == "bad_path"
    assert ta.classify_rejection("file missing") == "bad_path"
    assert ta.classify_rejection("unsafe file path: ../x.py") == "bad_path"


# ---------------------------------------------------------------------------
# insert_missing_method_stub
# ---------------------------------------------------------------------------

def test_insert_missing_method_stub_dunder_signature_and_path_preference(tmp_path):
    ws = _ws(tmp_path)
    (ws / "whack26" / "a.py").write_text(
        'class Box:\n    """A."""\n    def run(self):\n        return 1\n',
        encoding="utf-8")
    (ws / "whack26" / "b.py").write_text(
        'class Box:\n    """B."""\n    kind = 1\n    def other(self):\n        return 2\n'
        '\nclass Bad:\n    """Bad."""\n    def stop(self):\n        return 0\n',
        encoding="utf-8")
    # dunder or unqualified symbol is refused
    r = ta.insert_missing_method_stub(ws, "Box.__init__", log=False)
    assert r["ok"] is False
    assert r["error"] == "not a Class.method symbol on an existing class"
    r = ta.insert_missing_method_stub(ws, "Box", log=False)
    assert r["ok"] is False
    assert r["error"] == "not a Class.method symbol on an existing class"
    task = {"required_files": ["whack26/b.py"]}
    # preferred file wins over the same class in another file; evidence gives args
    r = ta.insert_missing_method_stub(
        ws, {"symbol": "Box.solve", "evidence": ["spec: Add Box.solve(limit=3)"]},
        task, log=False)
    assert r["ok"] is True and r["path"] == "whack26/b.py"
    assert r["signature"] == "self, limit=3"
    src = (ws / "whack26" / "b.py").read_text(encoding="utf-8")
    assert "    def solve(self, limit=3):" in src
    assert 'raise NotImplementedError("Box.solve is not implemented")' in src
    compile(src, "b.py", "exec")
    assert "def solve" not in (ws / "whack26" / "a.py").read_text(encoding="utf-8")
    # cls first argument is not prefixed with self
    r = ta.insert_missing_method_stub(
        ws, {"class": "Box", "member": "make", "evidence": ["Box.make(cls, value)"]},
        task, log=False)
    assert r["ok"] is True and r["signature"] == "cls, value"
    # unparsable derived signature falls back to *args, **kwargs
    r = ta.insert_missing_method_stub(
        ws, {"class": "Bad", "member": "calc", "evidence": ["Bad.calc(a b)"]},
        task, log=False)
    assert r["ok"] is True and r["signature"] == "self, *args, **kwargs"
    assert "def calc(self, *args, **kwargs):" in (
        ws / "whack26" / "b.py").read_text(encoding="utf-8")
    # existing assignment member counts as already present
    r = ta.insert_missing_method_stub(ws, "Box.kind", task, log=False)
    assert r["ok"] is False and "already exists" in r["error"]


# ---------------------------------------------------------------------------
# first_failure_hint / parse_self_review
# ---------------------------------------------------------------------------

def test_first_failure_hint_first_failure_assertion_source_and_truncation(tmp_path):
    ws = _ws(tmp_path)
    vis = ws / "tests" / "test_v.py"
    vis.write_text(
        "def test_first():\n    assert 1 == 2\n\n"
        "def test_param():\n    assert 3 == 4\n", encoding="utf-8")
    g = {
        "tail": [
            "FAILED tests/test_v.py::test_first - assert 1 == 2",
            "FAILED tests/test_v.py::test_param",
            "E   assert 1 == 2",
            ">       assert 1 == 2",
            "tests/test_v.py:2: AssertionError",
            "extra line that should not be focused",
        ],
    }
    h = ta.first_failure_hint(g, ws, ["tests/test_v.py"])
    assert h["name"] == "tests/test_v.py::test_first"
    assert h["file"] == "tests/test_v.py" and h["test"] == "test_first"
    assert h["assertion"] == "E   assert 1 == 2"
    assert "def test_first():" in h["source"] and "def test_param" not in h["source"]
    assert len(h["tail"]) <= 4
    assert h["text"].startswith(
        "FIRST FAILING TEST: tests/test_v.py::test_first\nFAILING ASSERTION: E   assert 1 == 2")
    # parameterized node id still resolves the base function's source
    g2 = {"tail": ["FAILED tests/test_v.py::test_param[a-b]", "E   assert 3 == 4"]}
    h2 = ta.first_failure_hint(g2, ws, ["tests/test_v.py"])
    assert h2["test"] == "test_param[a-b]"
    assert "def test_param():" in h2["source"]
    # pre-supplied failed_test_src wins and is truncated
    g3 = {"failed_test_src": "l1\nl2\nl3\nl4", "tail": ["E   assert 9 == 9"]}
    h3 = ta.first_failure_hint(g3, ws, ["tests/test_v.py"], max_src_lines=2)
    assert h3["source"] == "l1\nl2\n# ... truncated ..."


def test_first_failure_hint_hidden_not_quoted_agent_allowed_and_fallbacks(tmp_path):
    ws = _ws(tmp_path)
    (ws / "tests" / "test_hidden.py").write_text(
        "def test_secret():\n    # HIDDEN_SECRET_MARKER\n    assert 1 == 2\n",
        encoding="utf-8")
    (ws / "tests" / "test_agent_phase1.py").write_text(
        "def test_agent():\n    assert 'AGENT_MARKER' == 'x'\n", encoding="utf-8")
    g = {"tail": ["FAILED tests/test_hidden.py::test_secret",
                  "E   assert 1 == 2"]}
    h = ta.first_failure_hint(g, ws, ["tests/test_v.py"])
    assert h["source"] == ""
    assert "HIDDEN_SECRET_MARKER" not in h["text"]
    assert "def test_secret" not in h["text"]
    assert h["name"] == "tests/test_hidden.py::test_secret"
    g2 = {"tail": ["FAILED tests/test_agent_phase1.py::test_agent",
                   "E   assert 'AGENT_MARKER' == 'x'"]}
    h2 = ta.first_failure_hint(g2, ws, [])
    assert "AGENT_MARKER" in h2["source"]
    # bare .py::nodeid (no FAILED prefix) is parsed too
    g3 = {"tail": ["tests/test_hidden.py::test_secret", "E   boom"]}
    h3 = ta.first_failure_hint(g3, ws, [])
    assert h3["file"] == "tests/test_hidden.py" and h3["test"] == "test_secret"
    assert h3["source"] == ""
    # no nodeid: focused E/assert lines are kept
    h4 = ta.first_failure_hint({"tail": ["noise", "E   assert x == y"]})
    assert h4["name"] == ""
    assert h4["tail"] == ["E   assert x == y"]
    assert h4["text"] == "FAILING ASSERTION: E   assert x == y"
    # focused tail only (no FAILED nodeid and no assertion line)
    h5 = ta.first_failure_hint({"tail": ["noise", "tests/test_v.py:3: AssertionError"]})
    assert h5["name"] == "" and h5["assertion"] == ""
    assert h5["tail"] == ["tests/test_v.py:3: AssertionError"]
    assert h5["text"] == "tests/test_v.py:3: AssertionError"
    # nothing usable falls back to last or the default message
    assert ta.first_failure_hint({"tail": ["plain"], "last": "custom last"})["text"] == "custom last"
    assert ta.first_failure_hint(None)["text"] == "phase tests failed"


def test_parse_self_review_edge_variants():
    p = ta.parse_self_review('{"ok": 0, "reason": "nope"}')
    assert p["ok"] is False and p["notes"] == "nope" and p["caught"] is False
    p = ta.parse_self_review('{"ok": 1, "summary": "sum", "edits": "notalist"}')
    assert p["ok"] is True and p["edits"] == [] and p["notes"] == "sum"
    assert ta.parse_self_review('{"ok": "no"}')["ok"] is False
    assert ta.parse_self_review('{"ok": "YES"}')["ok"] is True
    p = ta.parse_self_review('{"ok": false, "edits": [], "notes": "' + "x" * 500 + '"}')
    assert len(p["notes"]) == 400 and p["parsed"] is True
    p = ta.parse_self_review(
        '{"edits":[{"path":"whack26/a.py","find":"x","replace":"y"}')
    assert p["ok"] is None and p["notes"] == "salvaged edits"
    assert p["parsed"] is True and p["caught"] is True
    assert p["edits"] == [{"path": "whack26/a.py", "find": "x", "replace": "y"}]
    p = ta.parse_self_review("   ")
    assert p["parsed"] is False and p["caught"] is False and p["notes"] == "   "


# ---------------------------------------------------------------------------
# reuse_or_generate_agent_tests
# ---------------------------------------------------------------------------

def test_reuse_agent_tests_failure_tail_and_cache_carryover(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    (ws / "tests" / "test_agent_phase1.py").write_text(
        "def test_x():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(ta, "write_agent_tests",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not write")))
    rc = {"value": 2}
    monkeypatch.setattr(ta, "_pytest_file", lambda w, rel, timeout=120: rc["value"])
    cache = {"result": {"failed_on_baseline": True, "vacuous": True, "extra": 7}}
    r = ta.reuse_or_generate_agent_tests(
        ws, None, "", {"id": 1}, "- none", cache=cache, generate=True)
    assert r["reused"] is True and r["generated"] is False and r["written"] is False
    assert r["passed_now"] is False
    assert r["pytest_tail"] == [
        "tests/test_agent_phase1.py: cached agent tests exited 2"]
    assert r["note"] == "reused existing agent tests but they FAIL"
    assert r["failed_on_baseline"] is True and r["vacuous"] is True
    assert r["extra"] == 7
    assert cache["attempted"] is True and cache["result"] is r
    rc["value"] = 0
    r2 = ta.reuse_or_generate_agent_tests(
        ws, None, "", {"id": 1}, "- none", cache=cache, generate=True)
    assert r2["passed_now"] is True and r2["pytest_tail"] == []
    assert r2["note"] == "reused existing agent tests and they pass"


def test_reuse_agent_tests_skip_and_no_regeneration_after_discard(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    cache = {}
    r = ta.reuse_or_generate_agent_tests(
        ws, None, "", {"id": 2}, "- none", cache=cache, generate=False)
    assert r["passed_now"] is None and r["reused"] is False and r["generated"] is False
    assert r["note"] == "skipped: phase gate failed; repairing first"
    assert cache["skipped_result"] == r
    # a previous discarded generation is returned instead of calling the model again
    calls = []
    monkeypatch.setattr(ta, "write_agent_tests",
                        lambda *a, **k: calls.append(1) or {"written": True})
    prev = {"note": "tests do not pass on the current workspace; file removed",
            "written": True, "passed_now": False}
    cache2 = {"attempted": True, "result": prev, "generated_file": False}
    r2 = ta.reuse_or_generate_agent_tests(
        ws, None, "", {"id": 2}, "- none", cache=cache2, generate=True)
    assert calls == []
    assert r2["reused"] is False and r2["passed_now"] is False
    assert r2["note"] == prev["note"]
    # if the generated file still exists, generation runs again and is cached
    rel = "tests/test_agent_phase2.py"
    cache3 = {"attempted": True, "result": prev, "generated_file": True}

    def fake_write(*a, **kw):
        calls.append(1)
        p = ws / rel
        p.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
        return {"file": rel, "written": True, "passed_now": True,
                "failed_on_baseline": True, "vacuous": False, "note": ""}

    monkeypatch.setattr(ta, "write_agent_tests", fake_write)
    r3 = ta.reuse_or_generate_agent_tests(
        ws, None, "", {"id": 2}, "- none", cache=cache3, generate=True)
    assert calls == [1]
    assert r3["generated"] is True and r3["reused"] is False
    assert r3["passed_now"] is True and r3["written"] is True
    assert cache3["attempted"] is True and cache3["result"] is r3
    assert cache3["generated_file"] is True


# ---------------------------------------------------------------------------
# CancelToken / PrefetchJob / prompt prefix helpers
# ---------------------------------------------------------------------------

def test_cancel_token_callbacks_idempotence_and_reset():
    token = ta.CancelToken()
    seen: list = []
    assert token.wait(0.01) is False
    cb1 = token.on_cancel(lambda: seen.append("removed"))

    def bad_cb():
        seen.append("bad")
        raise RuntimeError("callback failure must be swallowed")

    token.on_cancel(bad_cb)
    token.remove_callback(cb1)
    assert token.cancel() is True
    assert token.cancel() is False
    assert token.cancelled is True and token.is_cancelled() is True
    assert token.wait(0.01) is True
    assert seen == ["bad"]
    # callbacks registered after cancellation run immediately
    assert token.on_cancel(lambda: seen.append("late")) is not None
    assert seen == ["bad", "late"]
    token.reset()
    assert token.cancelled is False
    assert token.cancel() is True
    assert seen == ["bad", "late"]


class _FakeLease:
    def __init__(self) -> None:
        self.released = 0

    def release(self) -> None:
        self.released += 1


def test_prefetch_job_success_summary_and_idempotent_cleanup(monkeypatch):
    seen_prompts: list = []
    erase_calls: list = []

    def fake_post(port, prompt, n_predict, timeout=3600, draft_n=None,
                  slot=None, cancel=None):
        seen_prompts.append(prompt)
        return {"timings": {"prompt_n": 42}}

    def fake_slot_action(port, slot, action, filename="", timeout=600.0):
        erase_calls.append((port, slot, action, filename))
        return {"ok": True}

    monkeypatch.setattr(ta, "_post", fake_post)
    monkeypatch.setattr(ta, "slot_action", fake_slot_action)
    lease = _FakeLease()
    job = ta.PrefetchJob(999, 3, lease, "PREFIX_TEXT", strategy="minimal",
                         system="SYS")
    assert job.started_at is None and job.done is False
    job.start()
    assert job.wait(2.0) is True and job.done is True
    assert job.ok is True and job.prompt_n == 42 and job.error is None
    assert isinstance(job.elapsed_s, float)
    assert seen_prompts == ["SYS\n\nPREFIX_TEXT"]
    summary = job.summary()
    assert summary == {
        "slot": 3, "strategy": "minimal", "ok": True, "used": False,
        "elapsed_s": job.elapsed_s, "prompt_n": 42, "error": None,
        "cancelled": False}
    job.erase_and_release()
    job.erase_and_release()
    assert erase_calls == [(999, 3, "erase", "")]
    assert lease.released == 1 and job.cleaned is True
    # default system prompt and default strategy
    job2 = ta.PrefetchJob(999, 4, None, "P")
    assert job2.system == ta.EXECUTOR_SYS and job2.strategy == "normal"


def test_prefetch_job_uses_native_chat_messages_when_enabled(monkeypatch):
    seen = []

    def fake_native(port, messages, n_predict, **kw):
        seen.append((port, messages, n_predict, kw))
        return {"content": "", "timings": {"prompt_n": 7}}

    monkeypatch.setattr(ta, "executor_native_enabled", lambda: True)
    monkeypatch.setattr(ta, "_native_chat", fake_native)
    job = ta.PrefetchJob(999, 3, None, "PREFIX_TEXT", system="SYS")
    job.start()
    assert job.wait(2.0) is True and job.done is True
    assert job.ok is True and job.prompt_n == 7
    assert seen and seen[0][0] == 999
    assert seen[0][1] == [{"role": "system", "content": "SYS"},
                          {"role": "user", "content": "PREFIX_TEXT"}]
    assert seen[0][2] == 0


def test_executor_turn_call_matches_native_chat_format(monkeypatch):
    seen = {}

    def fake_native(port, messages, n_predict, **kw):
        seen.update(port=port, messages=messages, n_predict=n_predict, kw=kw)
        return {"content": "{}", "timings": {}}

    monkeypatch.setattr(ta, "executor_native_enabled", lambda: True)
    monkeypatch.setattr(ta, "_native_chat", fake_native)
    ta.executor_turn_call(9, " SYS ", " MSG ", 100, slot=2,
                          grammar={"full": "FULL", "tail": "TAIL"})
    assert seen["port"] == 9 and seen["n_predict"] == 100
    assert seen["messages"] == [{"role": "system", "content": "SYS"},
                                {"role": "user", "content": "MSG"}]
    assert seen["kw"].get("slot") == 2
    assert seen["kw"].get("grammar") == "FULL"


def test_prefetch_job_cancel_and_error_summaries(monkeypatch):
    started = threading.Event()

    def blocking_post(port, prompt, n_predict, timeout=3600, draft_n=None,
                      slot=None, cancel=None):
        started.set()
        if cancel is not None and cancel.wait(2.0):
            raise ta.RequestCancelled("cancelled")
        return {"timings": {"prompt_n": 1}}

    monkeypatch.setattr(ta, "_post", blocking_post)
    monkeypatch.setattr(ta, "slot_action",
                        lambda *a, **k: {"ok": True})
    lease = _FakeLease()
    job = ta.PrefetchJob(999, 5, lease, "PREFIX", timeout=5.0)
    job.start()
    assert started.wait(2.0)
    assert job.cancel() is True
    assert job.cancel() is False
    assert job.wait(2.0) is True
    assert job.ok is False and job.error == "cancelled"
    assert job.cancelled_at is not None
    s = job.summary()
    assert s["cancelled"] is True and s["ok"] is False and s["error"] == "cancelled"
    job.erase_and_release()
    assert lease.released == 1
    # server error is recorded in summary.error
    monkeypatch.setattr(ta, "_post",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("server down")))
    job2 = ta.PrefetchJob(999, 6, None, "PREFIX")
    job2.start()
    assert job2.wait(2.0) is True
    assert job2.ok is False and job2.error == "server down"
    assert job2.summary()["error"] == "server down"


def test_discard_prefetch_job_done_running_grace_and_background(monkeypatch):
    cleanups: list = []

    def fake_slot_action(port, slot, action, filename="", timeout=600.0):
        cleanups.append((slot, action))
        return {"ok": True}

    monkeypatch.setattr(ta, "slot_action", fake_slot_action)
    ta._discard_prefetch_job(None)  # no-op
    # already-cleaned job is untouched
    lease0 = _FakeLease()
    monkeypatch.setattr(ta, "_post", lambda *a, **k: {"timings": {"prompt_n": 1}})
    job0 = ta.PrefetchJob(999, 1, lease0, "P")
    job0.start()
    assert job0.wait(2.0)
    job0.cleaned = True
    ta._discard_prefetch_job(job0)
    assert lease0.released == 0 and cleanups == [] and job0.cancelled_at is None
    # done job: cleaned synchronously without marking a completed job cancelled
    lease1 = _FakeLease()
    job1 = ta.PrefetchJob(999, 2, lease1, "P")
    job1.start()
    assert job1.wait(2.0)
    ta._discard_prefetch_job(job1)
    assert job1.cleaned is True and job1.cancelled_at is None
    assert job1.summary()["cancelled"] is False and job1.ok is True
    assert lease1.released == 1 and cleanups == [(2, "erase")]

    def blocking_post(port, prompt, n_predict, timeout=3600, draft_n=None,
                      slot=None, cancel=None):
        if cancel is not None and cancel.wait(2.0):
            raise ta.RequestCancelled("cancelled")
        return {"timings": {"prompt_n": 1}}

    monkeypatch.setattr(ta, "_post", blocking_post)
    # running job with a grace period cleans synchronously before returning
    lease2 = _FakeLease()
    job2 = ta.PrefetchJob(999, 3, lease2, "P")
    job2.start()
    ta._discard_prefetch_job(job2, wait_grace=1.0)
    assert job2.cleaned is True and job2.wait(0.1) is True
    assert lease2.released == 1 and (3, "erase") in cleanups
    # zero grace schedules background cleanup without blocking
    lease3 = _FakeLease()
    job3 = ta.PrefetchJob(999, 4, lease3, "P")
    job3.start()
    t0 = time.monotonic()
    ta._discard_prefetch_job(job3)
    assert time.monotonic() - t0 < 0.5
    assert job3._discard_scheduled is True
    deadline = time.monotonic() + 3.0
    while not job3.cleaned and time.monotonic() < deadline:
        time.sleep(0.01)
    assert job3.cleaned is True and lease3.released == 1
    ta._discard_prefetch_job(job3)  # already cleaned -> no duplicate cleanup
    assert lease3.released == 1


def test_repair_prompt_prefix_order_strategy_and_timings_helpers():
    prefix = ta.repair_prompt_prefix("BASE", "DIRS", "CONTRACT", "LIVE",
                                     strategy="structured")
    assert prefix.startswith("BASE\nDIRECTIVES:\nDIRS\n\nCONTRACT\n\nLIVE\n\nREPAIR STRATEGY:\n")
    assert ta.strategy_text("structured") in prefix
    assert prefix.index("REPAIR STRATEGY:") < prefix.index("THE PHASE TESTS FAILED:")
    assert "THE PHASE TESTS FAILED:" in prefix
    assert ta.REPAIR_MODE_TEXT in prefix
    assert prefix.endswith(ta.REPAIR_MODE_TEXT)
    no_live = ta.repair_prompt_prefix("BASE", "DIRS", "CONTRACT", "",
                                      strategy="not-a-strategy")
    assert "CONTRACT\n\nREPAIR STRATEGY:" in no_live
    assert ta.strategy_text("normal") in no_live
    assert ta.strategy_text(None) == ta.strategy_text("normal")
    assert "ONE minimal edit" in ta.strategy_text("minimal")
    assert ta._timings_prefill_s({"timings": {"prompt_ms": 1500}}) == 1.5
    assert ta._timings_prefill_s({"prompt_time_ms": 250}) == 0.25
    assert ta._timings_prefill_s({"prompt_ms": "2000"}) == 2.0
    assert ta._timings_prefill_s({"prompt_ms": "bad"}) is None
    assert ta._timings_prefill_s({"other": 1}) is None
    assert ta._timings_prefill_s("not a dict") is None


# ---------------------------------------------------------------------------
# SlotPool / StageGate / AttemptPhaseSync / RequestBroker
# ---------------------------------------------------------------------------

def test_slot_pool_edges_timeout_errors_and_context_manager():
    with pytest.raises(ValueError, match="SlotPool needs at least one slot"):
        ta.SlotPool([])
    pool = ta.SlotPool([2, 0])
    assert pool.size == 2 and pool.available == [2, 0]
    lease0 = pool.acquire()
    assert lease0.slot == 2
    lease1 = pool.acquire()
    assert lease1.slot == 0 and pool.available == []
    with pytest.raises(TimeoutError, match="timed out waiting for a free model slot"):
        pool.acquire(timeout=0.03)
    with pytest.raises(ValueError, match="unknown slot 9"):
        pool.release(9)
    lease0.release()
    lease0.release()  # idempotent via lease
    assert pool.available == [2]
    pool.release(2)  # direct duplicate release is a no-op
    assert pool.available == [2]
    lease1.release()
    with pytest.raises(RuntimeError, match="boom"):
        with pool.acquire(timeout=0.1) as got:
            assert got == 2
            raise RuntimeError("boom")
    assert sorted(pool.available) == [0, 2]


def test_stage_gate_single_party_and_timeout_summaries():
    g1 = ta.StageGate(1)
    assert g1.wait("survey") is True
    assert g1.summary() == {"parties": 1, "waits": {}, "broken": False, "aborted": False}
    g1.abort()
    assert g1.summary()["aborted"] is True
    g2 = ta.StageGate(2, timeout=0.05)
    assert g2.wait("plan") is False
    s = g2.summary()
    assert s["broken"] is True and s["parties"] == 2 and s["waits"] == {"plan": 1}
    t0 = time.monotonic()
    assert g2.wait("act") is False
    assert time.monotonic() - t0 < 0.5


def test_attempt_phase_sync_single_party_zero_branches_and_adapter():
    sync1 = ta.AttemptPhaseSync(1)
    assert sync1.begin_wave(0, 0, 3) == 3
    assert sync1.begin_wave(0, 1, -2) == 0
    assert sync1.wait(0, 0) is True
    assert sync1.stage_wait(0, 0, "survey") is True
    sync1.done(0)
    s1 = sync1.summary()
    assert s1["parties"] == 1 and s1["active"] == [0] and s1["done"] == []
    assert s1["waits"] == {"0": 2} and s1["released_waves"] == []
    assert s1["stage_waits"] == {} and s1["broken"] is False and s1["aborted"] is False

    sync2 = ta.AttemptPhaseSync(2, timeout=1.0)
    out: list = []
    t = threading.Thread(target=lambda: out.append(sync2.begin_wave(0, 0, 0)))
    t.start()
    time.sleep(0.02)
    assert sync2.begin_wave(1, 0, 0) == 0
    t.join(1.0)
    assert not t.is_alive() and out == [0]
    assert sync2.stage_wait(0, 0, "survey") is True  # zero-branch wave has no barrier
    sync2.done(0)
    sync2.done(1)
    s2 = sync2.summary()
    assert s2["done"] == [0, 1] and s2["active"] == []
    assert s2["stage_waits"] == {"survey": 1} and s2["released_waves"] == [0]
    assert sync2.wave_summary(0)["parties"] == 0
    adapter = ta._AttemptStageAdapter(sync2, 0, 7)
    sync2.abort()
    assert adapter.wait("x") is False
    adapter.abort()
    ws = adapter.summary()
    assert ws["wave"] == 7 and ws["parties"] == 0 and ws["aborted"] is True


def test_attempt_phase_sync_timeout_done_release_and_abort_wave():
    s = ta.AttemptPhaseSync(2, timeout=0.05)
    assert s.begin_wave(0, 0, 1) == 0
    assert s.summary()["broken"] is True
    assert s.begin_wave(1, 0, 1) == 0
    assert s.stage_wait(0, 0, "survey") is False

    # done() removes the peer from the active set and releases waiting waves
    s2 = ta.AttemptPhaseSync(2, timeout=1.0)
    out: list = []
    t = threading.Thread(target=lambda: out.append(s2.begin_wave(0, 0, 2)))
    t.start()
    time.sleep(0.02)
    s2.done(1)
    t.join(1.0)
    assert not t.is_alive() and out == [2]
    s2s = s2.summary()
    assert s2s["active"] == [0] and s2s["done"] == [1]
    assert s2s["released_waves"] == [0]

    # abort_wave breaks stage barriers for one wave; abort() breaks all
    s3 = ta.AttemptPhaseSync(2, timeout=1.0)
    out3: list = []
    t0 = threading.Thread(target=lambda: out3.append(s3.begin_wave(0, 0, 2)))
    t0.start()
    time.sleep(0.02)
    assert s3.begin_wave(1, 0, 1) == 3
    t0.join(1.0)
    assert out3 == [3]
    s3.abort_wave(0)
    assert s3.stage_wait(0, 0, "survey") is False
    w = s3.wave_summary(0)
    assert w["wave"] == 0 and w["parties"] == 3
    assert w["broken"] is False and w["aborted"] is False
    s3.abort()
    assert s3.stage_wait(0, 1, "plan") is False
    assert s3.summary()["aborted"] is True


def test_request_broker_errors_batching_and_registry():
    broker = ta.RequestBroker(9123, max_batch=2, window_ms=30)

    def boom():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        broker.submit(boom)
    assert broker.summary()["submitted"] == 1
    n = 5
    barrier = threading.Barrier(n)

    def client(i):
        barrier.wait(timeout=5)
        return broker.submit(lambda i=i: i)

    with ThreadPoolExecutor(max_workers=n) as ex:
        res = list(ex.map(client, range(n)))
    assert res == [0, 1, 2, 3, 4]
    s = broker.summary()
    assert s["port"] == 9123 and s["window_ms"] == 30.0
    assert s["submitted"] == 1 + n
    assert s["max_batch_observed"] == 2
    assert s["batches"] >= 3
    assert sum(broker.batch_sizes) == 1 + n
    assert all(1 <= size <= 2 for size in broker.batch_sizes)
    assert s["avg_batch"] == round((1 + n) / len(broker.batch_sizes), 3)
    try:
        broker.close()
        broker.close()
        with pytest.raises(RuntimeError, match="RequestBroker is closed"):
            broker.submit(lambda: 1)
    finally:
        broker.close()

    b2 = ta.RequestBroker(9124, max_batch=0, window_ms=-5)
    try:
        assert b2.max_batch == 1 and b2.window_s == 0.0
        assert ta.register_request_broker(9124, b2) is b2
        assert ta.request_broker_for(9124) is b2
        ta.unregister_request_broker(9124)
        assert ta.request_broker_for(9124) is None
        ta.unregister_request_broker(9124)  # idempotent
    finally:
        b2.close()


# ---------------------------------------------------------------------------
# live_files / api_index
# ---------------------------------------------------------------------------

def test_live_files_for_phase_dedup_filtering_and_traversal(tmp_path):
    ws = _ws(tmp_path)
    for rel, marker in [
        ("whack26/a.py", "A_CONTENT"),
        ("whack26/b.py", "B_CONTENT"),
        ("whack26/c.py", "C_CONTENT"),
        ("whack26/deep/d.py", "D_CONTENT"),
        ("tests/test_agent_phase1.py", "AGENT_CONTENT"),
        ("tests/test_visible.py", "VISIBLE_CONTENT"),
    ]:
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"{marker} = 1\n", encoding="utf-8")
    (tmp_path / "escape.py").write_text("ESCAPE_CONTENT = 1\n", encoding="utf-8")
    ph = {"files": ["whack26/a.py", "whack26/a.py", "tests/test_visible.py"]}
    task = {"required_files": ["whack26/b.py"]}
    rejected = [{"path": "whack26/c.py"}, "not-a-dict", {"path": "missing.py"}]
    hint = ("FAILED tests/test_visible.py:1\n"
            "FAILED tests/test_agent_phase1.py::test_x\n"
            "CURRENT whack26/a.py:3 and whack26\\deep\\d.py:2\n"
            "bad whack26/../escape.py:1 and missing/absent.py")
    out = ta.live_files_for_phase(ws, ph, task, hint=hint, rejected=rejected)
    for rel, marker in [
        ("whack26/a.py", "A_CONTENT"),
        ("whack26/b.py", "B_CONTENT"),
        ("whack26/c.py", "C_CONTENT"),
        ("whack26/deep/d.py", "D_CONTENT"),
        ("tests/test_agent_phase1.py", "AGENT_CONTENT"),
    ]:
        assert out.count(f"===== CURRENT {rel} (") == 1, rel
        assert marker in out
    assert "VISIBLE_CONTENT" not in out and "ESCAPE_CONTENT" not in out
    assert ta.live_files_for_phase(ws, None, None, hint="", rejected=None) == ""


def test_live_files_truncation_caps_and_path_normalization(tmp_path):
    ws = _ws(tmp_path)
    (ws / "whack26" / "a.py").write_text("X = '" + "a" * 200 + "'\n", encoding="utf-8")
    (ws / "whack26" / "b.py").write_text("B = 2\n", encoding="utf-8")
    (ws / "tests" / "test_visible.py").write_text("VISIBLE = 1\n", encoding="utf-8")
    out = ta.live_files(ws, ["whack26\\a.py"], max_chars_each=20)
    assert "===== CURRENT whack26/a.py (authoritative; use this text for find) =====" in out
    assert "# ... truncated; use read/read_range for the rest ..." in out
    assert len(out) < 400
    capped = ta.live_files(ws, ["whack26/a.py", "whack26/b.py"], max_total=10)
    assert "CURRENT whack26/a.py" in capped
    assert "whack26/b.py" not in capped
    skipped = ta.live_files(ws, [
        "../whack26/a.py", "/whack26/a.py", "tests/test_visible.py",
        "other/a.py", ""])
    assert skipped == ""
    assert ta.live_files(ws, []) == ""


def test_api_index_duplicates_docstrings_limits_and_bad_files(tmp_path):
    ws = _ws(tmp_path)
    (ws / "whack26" / "dup.py").write_text(
        'def dup(a):\n'
        '    return a\n'
        '\n'
        'def dup(a):\n'
        '    """Doc."""\n'
        '    return a * 2\n'
        '\n'
        'def _private():\n'
        '    return 1\n'
        '\n'
        'class Box:\n'
        '    """Box."""\n'
        '    def run(self):\n'
        '        """Run."""\n'
        '        return 1\n'
        '    def run(self):\n'
        '        """Run again."""\n'
        '        return 2\n', encoding="utf-8")
    (ws / "whack26" / "bad.py").write_text("def broken(:\n", encoding="utf-8")
    (ws / "tests" / "test_visible.py").write_text("VISIBLE = 1\n", encoding="utf-8")
    out = ta.api_index(ws, ["whack26/dup.py", "whack26/bad.py",
                            "whack26/missing.py", "tests/test_visible.py"])
    assert out.startswith("API INDEX (signatures from the current files):")
    assert "whack26/dup.py:" in out
    assert "def dup(a)  # NO DOCSTRING  # DUPLICATE x2: only the last one runs" in out
    assert out.count("DUPLICATE x2: only the last one runs") == 4
    assert "class Box  # Box." in out
    priv = next(ln for ln in out.splitlines() if "def _private()" in ln)
    assert "NO DOCSTRING" not in priv and "DUPLICATE" not in priv
    assert "bad.py" not in out and "missing.py" not in out
    assert "test_visible.py" not in out
    capped = ta.api_index(ws, ["whack26/dup.py"], max_defs=2)
    assert "def dup(a)" in capped and "class Box" not in capped
    assert ta.api_index(ws, ["whack26/bad.py", "whack26/missing.py"]) == ""


# ---------------------------------------------------------------------------
# env/config helpers and server_cmd
# ---------------------------------------------------------------------------

def test_env_config_helpers_edge_values(monkeypatch):
    monkeypatch.delenv("HARNESS_REPAIR_PREFETCH", raising=False)
    monkeypatch.delenv("HARNESS_NEXT_PHASE_PREFETCH", raising=False)
    for raw, expected in [("0", "off"), ("off", "off"), ("FALSE", "off"),
                          ("no", "off"), ("none", "off"), ("1", "fork"),
                          ("true", "fork"), ("yes", "fork"), ("fork", "fork"),
                          ("full", "fork"), ("prefix", "fork"), ("legacy", "fork"),
                          ("next", "next_phase"), ("next_phase", "next_phase"),
                          ("next-phase", "next_phase"), ("garbage", "fork")]:
        monkeypatch.setenv("HARNESS_REPAIR_PREFETCH", raw)
        assert ta.prefetch_mode() == expected, raw
    monkeypatch.delenv("HARNESS_REPAIR_PREFETCH", raising=False)
    monkeypatch.setenv("HARNESS_NEXT_PHASE_PREFETCH", "on")
    assert ta.prefetch_mode() == "next_phase"
    monkeypatch.setenv("HARNESS_REPAIR_PREFETCH", "1")
    assert ta.prefetch_mode() == "fork"

    for raw, expected in [("1", True), ("yes", True), ("ON", True),
                          ("true", True), ("0", False), ("off", False), ("", False)]:
        monkeypatch.setenv("HARNESS_SELF_REVIEW", raw)
        assert ta.self_review_enabled() is expected, raw
    monkeypatch.delenv("HARNESS_SELF_REVIEW", raising=False)
    assert ta.self_review_enabled() is False

    for raw, expected in [("7", 7), (" 6 ", 6), ("0", 1), ("-4", 1),
                          ("abc", 4), ("3.5", 4)]:
        monkeypatch.setenv("HARNESS_REPAIR_ATTEMPTS", raw)
        assert ta.repair_max_attempts() == expected, raw
    monkeypatch.delenv("HARNESS_FAIL_FAST_PHASE", raising=False)
    assert ta.fail_fast_phase_enabled() is False
    monkeypatch.setenv("HARNESS_FAIL_FAST_PHASE", "yes")
    assert ta.fail_fast_phase_enabled() is True

    monkeypatch.delenv("HARNESS_DEADLINE_TS", raising=False)
    assert ta.deadline_ts() is None and ta.deadline_passed() is False
    for raw in ("bad", "0", "-5", "  "):
        monkeypatch.setenv("HARNESS_DEADLINE_TS", raw)
        assert ta.deadline_ts() is None, raw
    monkeypatch.setenv("HARNESS_DEADLINE_TS", " 12.5 ")
    assert ta.deadline_ts() == 12.5
    assert ta.deadline_passed(now=12.0) is False
    assert ta.deadline_passed(now=12.5) is True

    monkeypatch.delenv("HARNESS_KV_UNIFIED", raising=False)
    for profile, expected in [("fast", True), ("batched", True),
                              ("throughput", True), ("other", False)]:
        monkeypatch.setenv("HARNESS_PROFILE", profile)
        assert ta.kv_unified_enabled() is expected, profile
    monkeypatch.setenv("HARNESS_PROFILE", "throughput")
    monkeypatch.setenv("HARNESS_KV_UNIFIED", "0")
    assert ta.kv_unified_enabled() is False
    monkeypatch.setenv("HARNESS_PROFILE", "other")
    monkeypatch.setenv("HARNESS_KV_UNIFIED", "1")
    assert ta.kv_unified_enabled() is True


def test_server_cmd_edge_options_and_planner_isolation(tmp_path, monkeypatch):
    exe_port, plan_port = ta.EXEC_PORT, ta.PLAN_PORT
    base = ta.server_cmd(exe_port, 32768, Path("m.gguf"), None, npar=1)
    assert "--ple" not in base
    assert "--slot-prompt-similarity" not in base
    assert "--jinja" in base and "--kv-unified" not in base
    assert base[base.index("-b") + 1] == "8192"
    assert base[base.index("--host") + 1] == "127.0.0.1"
    monkeypatch.setenv("HARNESS_PROFILE", "throughput")
    monkeypatch.setenv("HARNESS_" + "PLANNER_PROFILE", "throughput")
    monkeypatch.setenv("HARNESS_" + "PLANNER_JINJA", "0")
    monkeypatch.setenv("HARNESS_" + "PLANNER_HOST", "0.0.0.0")
    monkeypatch.setenv("HARNESS_PLANNER_KV", "f16")
    monkeypatch.setenv("HARNESS_" + "PLANNER_SPEC_TYPE", "draft")
    monkeypatch.setenv("HARNESS_SPEC_TYPE", "   ")
    monkeypatch.setenv("HARNESS_DRAFT_N", "4")
    monkeypatch.setenv("HARNESS_DRAFT_P_MIN", "0.2")
    cmd = ta.server_cmd(exe_port, 4096, Path("m.gguf"), None, mtp=True, npar=2)
    assert cmd[cmd.index("-c") + 1] == "4096"
    assert cmd[cmd.index("-b") + 1] == "16384"
    assert "--kv-unified" in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "4"
    assert cmd[cmd.index("--spec-draft-p-min") + 1] == "0.2"
    assert cmd[cmd.index("--slot-prompt-similarity") + 1] == "0.5"
    assert "--ple" not in cmd
    planner = ta.server_cmd(plan_port, 12288, Path("m.gguf"), None, mtp=True, npar=1)
    assert planner[planner.index("-c") + 1] == "12288"
    assert planner[planner.index("-b") + 1] == "8192"  # planner ignores throughput profile
    assert "--kv-unified" not in planner and "--jinja" not in planner
    assert planner[planner.index("--host") + 1] == "0.0.0.0"
    assert planner[planner.index("-ctk") + 1] == "f16"
    assert planner[planner.index("-ctv") + 1] == "f16"
    assert planner[planner.index("--spec-type") + 1] == "draft"
    assert "--slot-prompt-similarity" not in planner
    # malformed quoted SERVER_ARGS falls back to whitespace splitting
    monkeypatch.setenv("HARNESS_SERVER_ARGS", '--x "unterminated')
    cmd2 = ta.server_cmd(exe_port, 4096, Path("m.gguf"), None, npar=1)
    assert "--x" in cmd2 and '"unterminated' in cmd2
    # slot save path is created and passed with a trailing separator
    slots = tmp_path / "slotcache"
    cmd3 = ta.server_cmd(exe_port, 4096, Path("m.gguf"), None, npar=1,
                         slot_save_path=str(slots))
    arg = cmd3[cmd3.index("--slot-save-path") + 1]
    assert arg.endswith(os.sep) and slots.is_dir()


def test_env_hygiene_path_and_block_table_partial_flags(monkeypatch):
    monkeypatch.setenv("LLAMA_KV_BLOCK_TABLE", "1")
    monkeypatch.setenv("LLAMA_KV_LIVE_EVICT_PAGES", "32")
    monkeypatch.setenv("LLAMA_CTX_ARCHIVE_PAGES", "1")
    monkeypatch.setenv("HARNESS_BLOCK_TABLE", "1")
    env = ta._env()
    expected = (f"{ta.ROCM / 'bin'}{os.pathsep}"
                f"{ta.ROCM / 'lib' / 'llvm' / 'bin'}{os.pathsep}")
    assert env["PATH"].startswith(expected)
    assert env["LLAMA_KV_BLOCK_TABLE"] == "1"
    assert "LLAMA_KV_LIVE_EVICT_PAGES" not in env  # empty HARNESS_LIVE_EVICT_PAGES pops it
    assert "LLAMA_CTX_ARCHIVE_PAGES" not in env
    assert env["HARNESS_BLOCK_TABLE"] == "1"
    # _env returns a copy; the process environment is untouched
    assert os.environ["LLAMA_KV_LIVE_EVICT_PAGES"] == "32"


def test_kv_evict_for_reserve_logs_and_returns_reason(monkeypatch):
    calls = []

    def fake_lru(port, *, pinned_slots=None, high_water=None, low_water=None,
                 reserve_tokens=0, **kw):
        calls.append({"port": port, "pinned": pinned_slots,
                      "reserve": reserve_tokens})
        return {"ok": True, "used_cells": 90000, "capacity_cells": 131072,
                "used_cells_est": 50000,
                "evicted": [{"slot": 2, "ok": True}]}

    monkeypatch.setattr(ta, "lru_evict_idle_slots", fake_lru)
    out = ta.kv_evict_for_reserve(8091, pinned_slots={1},
                                  reserve_tokens=4096, reason="phase1-prefetch")
    assert calls and calls[0]["reserve"] == 4096
    assert out["reason"] == "phase1-prefetch" and out["evicted"]


def test_json_obj_and_lenient_truncated_parsing():
    assert ta.json_obj('```json\n{"a": 1}\n```') == {"a": 1}
    assert ta.json_obj('prefix {"a": [1, 2]} suffix') == {"a": [1, 2]}
    assert ta.json_obj("no braces here") is None
    assert ta.json_obj('{"a": [1,}') is None
    assert ta.json_obj("") is None
    assert ta.json_obj_lenient('{"a": 1}') == {"a": 1}
    assert ta.json_obj_lenient("no json") is None
    truncated_edits = ('{"edits":[{"path":"a.py","find":"x","replace":"y"},'
                       '{"path":"b.py","find":"z')
    assert ta.json_obj_lenient(truncated_edits) == {
        "edits": [{"path": "a.py", "find": "x", "replace": "y"}]}
    truncated_phase = '{"phases":[{"id":1,"goal":"x"},{"id":2,"goal":"trunc'
    assert ta.json_obj_lenient(truncated_phase) == {
        "phases": [{"id": 1, "goal": "x"}]}


# ---------------------------------------------------------------------------
# repair_once (runtime injected, no network)
# ---------------------------------------------------------------------------

def test_repair_once_applies_edits_invokes_gate_and_releases_slot(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    p = ws / "whack26" / "value.py"
    p.write_text("VALUE = 0\n", encoding="utf-8")
    task = {"spec": ["Set VALUE to 3"], "required_files": ["whack26/value.py"]}
    rt = ta.SharedRuntime(npar=2, log=tmp_path / "unused")
    captured: list = []
    gate_calls: list = []

    def fake_chat(ws_arg, port, system, msg, n_predict, **kw):
        captured.append({"port": port, "msg": msg, "n_predict": n_predict, **kw})
        return {
            "content": json.dumps({"edits": [
                {"path": "whack26/value.py", "find": "VALUE = 0",
                 "replace": "VALUE = 3"},
                {"path": "whack26/value.py", "find": "nope",
                 "replace": "VALUE = 9"},
            ]}),
            "reasoning": "r", "timings": {"prompt_n": 10, "predicted_n": 2},
        }

    def gate(w):
        gate_calls.append(str(w))
        return {"exit": 0, "tail": ["1 passed"],
                "failed_test_src": "SECRET_SRC"}

    monkeypatch.setattr(ta, "chat_with_reads", fake_chat)
    pools_before = sorted(rt.pool.available)
    out = ta.repair_once(ws, task, tmp_path / "run", "HINT_TEXT", gate=gate,
                         runtime=rt)
    assert sorted(rt.pool.available) == pools_before  # lease released in finally
    assert out["protocol"] == "repair" and out["n_parallel"] == 2
    assert out["slot"] == 0
    assert out["gate"]["exit"] == 0 and gate_calls == [str(ws)]
    assert [x.replace("\\", "/") for x in out["applied"]] == ["whack26/value.py"]
    assert len(out["rejected"]) == 1
    assert "find occurs 0x" in out["rejected"][0]["why"]
    assert p.read_text(encoding="utf-8") == "VALUE = 3\n"
    assert len(out["calls"]) == 1
    call = out["calls"][0]
    assert call["stage"] == "repair-act" and call["role"] == "executor"
    assert call["prompt_n"] == 10 and call["predicted_n"] == 2
    assert captured[0]["port"] == rt.port and captured[0]["n_predict"] == 2500
    assert captured[0]["slot"] == 0 and captured[0]["phase"] == "final"
    msg = captured[0]["msg"]
    assert "A hidden acceptance test failed:\nHINT_TEXT" in msg
    assert "CURRENT whack26/value.py" in msg
    assert "VALUE = 0" in msg


def test_repair_once_uses_unified_executor_system_and_repair_mode(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    (ws / "whack26" / "value.py").write_text("VALUE = 0\n", encoding="utf-8")
    task = {"spec": ["Set VALUE to 3"], "required_files": ["whack26/value.py"]}
    rt = ta.SharedRuntime(npar=2, log=tmp_path / "unused")
    seen = {}

    def fake_chat(ws_arg, port, system, msg, n_predict, **kw):
        seen["system"] = system
        seen["msg"] = msg
        return {"content": json.dumps({"edits": []}), "timings": {}}

    monkeypatch.setattr(ta, "chat_with_reads", fake_chat)
    ta.repair_once(ws, task, tmp_path / "run", "HINT", runtime=rt)
    assert seen["system"] == ta.EXECUTOR_SYS
    assert ta.REPAIR_MODE_TEXT in seen["msg"]


def test_repair_once_rejects_lost_public_symbols(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    p = ws / "whack26" / "value.py"
    p.write_text("VALUE = 0\n\ndef keep():\n    return 1\n", encoding="utf-8")
    task = {"spec": ["Set VALUE to 3"], "required_files": ["whack26/value.py"]}
    rt = ta.SharedRuntime(npar=2, log=tmp_path / "unused")

    def fake_chat(ws_arg, port, system, msg, n_predict, **kw):
        return {"content": json.dumps({"edits": [
            {"path": "whack26/value.py", "whole_file": True,
             "content": "VALUE = 3\n"}]}), "timings": {}}

    monkeypatch.setattr(ta, "chat_with_reads", fake_chat)
    out = ta.repair_once(ws, task, tmp_path / "run", "HINT", runtime=rt)
    assert "def keep" in p.read_text(encoding="utf-8")
    assert out["applied"] == []
    assert any("lost existing symbol" in str(r.get("why"))
               for r in out["rejected"])


def test_repair_once_runs_deterministic_import_fix_after_gate(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    p = ws / "whack26" / "value.py"
    p.write_text("VALUE = 0\n", encoding="utf-8")
    task = {"spec": ["Set VALUE to 3"], "required_files": ["whack26/value.py"]}
    rt = ta.SharedRuntime(npar=2, log=tmp_path / "unused")

    def fake_chat(ws_arg, port, system, msg, n_predict, **kw):
        return {"content": json.dumps({"edits": [
            {"path": "whack26/value.py", "find": "VALUE = 0",
             "replace": "VALUE = 3"}]}), "timings": {}}

    gate_calls = []

    def gate(w):
        src = p.read_text(encoding="utf-8")
        gate_calls.append(src)
        if "import json" not in src:
            return {"exit": 1, "s": 0.01,
                    "tail": ["E NameError: name 'json' is not defined",
                             "whack26/value.py:1: NameError"],
                    "last": "NameError"}
        return {"exit": 0, "s": 0.01, "tail": ["1 passed"], "last": "1 passed"}

    monkeypatch.setattr(ta, "chat_with_reads", fake_chat)
    out = ta.repair_once(ws, task, tmp_path / "run", "HINT", gate=gate,
                         runtime=rt)
    assert "import json" in p.read_text(encoding="utf-8")
    assert out["gate"]["exit"] == 0
    assert out.get("deterministic_fixes")
    assert len(gate_calls) == 2


def test_repair_once_skeleton_branch_prompt(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    (ws / "whack26" / "value.py").write_text("VALUE = 0\n", encoding="utf-8")
    task = {"spec": ["Set VALUE to 3"], "required_files": ["whack26/value.py"]}
    rt = ta.SharedRuntime(npar=2, log=tmp_path / "unused")
    captured: list = []

    def fake_chat(ws_arg, port, system, msg, n_predict, **kw):
        captured.append(msg)
        return {"content": '{"edits": []}', "timings": {}}

    monkeypatch.setattr(ta, "chat_with_reads", fake_chat)
    monkeypatch.setattr(ta, "skeleton_enabled", lambda: True)
    monkeypatch.setattr(ta, "build_skeleton_common",
                        lambda *a, **k: "SKELETON_BASE")
    out = ta.repair_once(ws, task, tmp_path / "run", "HINT_MARKER", runtime=rt)
    assert out["protocol"] == "repair" and out["applied"] == []
    assert out["rejected"] == [] and out["gate"] is None
    assert sorted(rt.pool.available) == [0, 1]
    msg = captured[0]
    assert msg.startswith("SKELETON_BASE\n\nA hidden acceptance test failed:\nHINT_MARKER")
    assert "Fix the implementation." in msg and "CURRENT whack26/value.py" in msg


def test_regression_api_index_ignores_decorated_duplicate_names(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "whack26" / "m.py").write_text(
        "class Box:\n"
        "    @property\n"
        "    def value(self):\n"
        "        return 1\n"
        "    @value.setter\n"
        "    def value(self, v):\n"
        "        pass\n"
        "def real_dup():\n"
        "    return 1\n"
        "def real_dup():\n"
        "    return 2\n",
        encoding="utf-8")
    idx = ta.api_index(ws, ["whack26/m.py"])
    value_lines = [ln for ln in idx.splitlines() if "def value" in ln]
    assert len(value_lines) == 2
    assert all("DUPLICATE" not in ln for ln in value_lines)
    real_lines = [ln for ln in idx.splitlines() if "def real_dup" in ln]
    assert len(real_lines) == 2
    assert all("DUPLICATE x2" in ln for ln in real_lines)


def test_regression_stub_focus_does_not_mask_unrelated_failure():
    sym = "ResearchCache.invalidate"
    unrelated = {"exit": 2, "tail": [
        "E   NameError: name 'DEFAULT_SCHEMA' is not defined"]}
    oracle_bad = {"ok": False, "invariant_failures": [
        {"id": "relation_put_get_roundtrip", "status": "error",
         "evidence": "NameError: name 'DEFAULT_SCHEMA' is not defined"}]}
    assert ta.stub_failure_related(sym, unrelated, oracle_bad, "fix NameError") is False
    stub_gate = {"exit": 2, "tail": ["STUB INSERTED for " + sym], "stub_focus": sym}
    # an unrelated oracle error still wins over the synthetic stub gate
    assert ta.stub_failure_related(sym, stub_gate, oracle_bad, "") is False
    assert ta.stub_failure_related(sym, stub_gate, None, "") is True
    oracle_stub = {"ok": False, "invariant_failures": [
        {"id": "relation_invalidate", "status": "error",
         "evidence": f"NotImplementedError: {sym} is not implemented"}]}
    assert ta.stub_failure_related(sym, {"exit": 1, "tail": []}, oracle_stub, "") is True


def test_ast_preflight_flags_undefined_default_constant(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "whack26" / "c.py").write_text(
        "from __future__ import annotations\n"
        "class C:\n"
        "    def __init__(self, schema: str = DEFAULT_SCHEMA):\n"
        "        self.schema = schema\n", encoding="utf-8")
    pf = ta.ast_contract_preflight(ws, None, applied=["whack26/c.py"])
    assert pf["ok"] is False
    assert any("DEFAULT_SCHEMA" in e and "undefined name" in e for e in pf["errors"])
    # defining the constant at module level clears the error
    src = (ws / "whack26" / "c.py").read_text(encoding="utf-8")
    src = src.replace("from __future__ import annotations\n",
                      "from __future__ import annotations\nDEFAULT_SCHEMA = 'v1'\n")
    (ws / "whack26" / "c.py").write_text(src, encoding="utf-8")
    assert ta.ast_contract_preflight(ws, None, applied=["whack26/c.py"])["ok"] is True


def test_fix_undefined_default_constant_infers_literal_from_tests(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_a.py").write_text(
        'def test_x():\n    c = C(schema="v7")\n', encoding="utf-8")
    rel = "whack26/c.py"
    (ws / rel).write_text(
        "from __future__ import annotations\n"
        "class C:\n"
        "    def __init__(self, schema: str = DEFAULT_SCHEMA):\n"
        "        self.schema = schema\n", encoding="utf-8")
    task = {"phase_tests": ["tests/test_a.py"]}
    assert ta.ast_contract_preflight(ws, task, applied=[rel])["ok"] is False
    fixes = ta.fix_undefined_default_constants(ws, [rel], task)
    assert fixes == [{"ok": True, "path": rel, "constant": "DEFAULT_SCHEMA",
                      "literal": '"v7"', "param": "schema"}]
    src = (ws / rel).read_text(encoding="utf-8")
    assert 'DEFAULT_SCHEMA = "v7"' in src
    assert ta.ast_contract_preflight(ws, task, applied=[rel])["ok"] is True
    # no visible-test literal -> left for the model
    rel2 = "whack26/d.py"
    (ws / rel2).write_text("class D:\n    def __init__(self, x=OTHER):\n        pass\n",
                           encoding="utf-8")
    assert ta.fix_undefined_default_constants(ws, [rel2], {}) == []
    # conflicting keyword literals across call sites -> ambiguous, leave alone
    (ws / "tests" / "test_b.py").write_text(
        'def test_y():\n    c = C(schema="v9")\n', encoding="utf-8")
    rel3 = "whack26/e.py"
    (ws / rel3).write_text(
        "class E:\n    def __init__(self, schema: str = DEFAULT_SCHEMA):\n"
        "        pass\n", encoding="utf-8")
    task3 = {"phase_tests": ["tests/test_a.py", "tests/test_b.py"]}
    assert ta.fix_undefined_default_constants(ws, [rel3], task3) == []


def test_oracle_failure_source_extracts_failed_relation(tmp_path):
    rel = tmp_path / "relations.py"
    rel.write_text(
        "def relation_ok():\n    return True\n\n"
        'def relation_bad():\n    assert 1 == 2, "bad"\n', encoding="utf-8")
    src = ta.oracle_failure_source(
        {"file": str(rel)},
        {"ok": False, "invariant_failures": [{"id": "relation_bad"}]})
    assert "def relation_bad" in src and "bad" in src
    assert "relation_ok" not in src
    assert ta.oracle_failure_source({"file": str(rel)}, {"ok": True}) == ""
    assert ta.oracle_failure_source({}, {"ok": False,
        "invariant_failures": [{"id": "relation_bad"}]}) == ""


def test_post_adds_stop_sequences_and_can_disable(monkeypatch):
    seen = []
    def fake_http(port, path, body, timeout, cancel=None):
        seen.append(body)
        return {"content": "{}", "timings": {}}
    monkeypatch.setattr(ta, "_http_json", fake_http)
    monkeypatch.delenv("HARNESS_STOP_SEQS", raising=False)
    ta._post(8099, "p", 10)
    assert "\n" + "`" * 3 in seen[-1]["stop"]
    assert "\n## File:" in seen[-1]["stop"]
    monkeypatch.setenv("HARNESS_STOP_SEQS", "")
    ta._post(8099, "p", 10)
    assert "stop" not in seen[-1]
    monkeypatch.setenv("HARNESS_STOP_SEQS", "STOP1,STOP2")
    ta._post(8099, "p", 10)
    assert seen[-1]["stop"] == ["STOP1", "STOP2"]

def test_missing_self_helper_preflight_and_deterministic_fix(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    rel = "whack26/cache.py"
    (ws / rel).write_text(
        "class C:\n"
        "    def __init__(self, schema='v1'):\n"
        "        self.schema = schema\n"
        "    def get(self, key):\n"
        "        return self._scoped_key(key)\n"
        "    def other(self, x):\n"
        "        return self._helper_missing(x)\n", encoding="utf-8")
    pf = ta.ast_contract_preflight(ws, None, applied=[rel])
    assert pf["ok"] is False
    assert any("_scoped_key" in e and "undefined helper" in e for e in pf["errors"])
    assert any("_helper_missing" in e for e in pf["errors"])
    fixes = ta.fix_missing_self_methods(ws, [rel], {})
    assert {f["method"]: f["impl"] for f in fixes} == {
        "_scoped_key": "stub", "_helper_missing": "stub"}
    src = (ws / rel).read_text(encoding="utf-8")
    assert "def _scoped_key(self, key):" in src
    assert "raise NotImplementedError" in src
    assert ta.ast_contract_preflight(ws, None, applied=[rel])["ok"] is True


def test_chat_messages_with_tools_planner_and_designer_roles(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "whack26" / "helper.py").write_text(
        "def helper_value():\n    return 7\n", encoding="utf-8")
    ta._agent_log.configure(tmp_path / "log")
    calls = []

    def fake_call(msgs, n):
        calls.append([dict(m) for m in msgs])
        if len(calls) == 1:
            return {"content": json.dumps({"read": ["whack26/helper.py"]}),
                    "timings": {"prompt_n": 5, "predicted_n": 3}}
        return {"content": json.dumps({"directives": ["use helper"]}),
                "timings": {"prompt_n": 10, "predicted_n": 4}}

    for role, stage in (("planner", "planning"), ("designer", "design")):
        calls.clear()
        res = ta.chat_messages_with_tools(
            ws, [{"role": "system", "content": "sys"},
                 {"role": "user", "content": "task"}],
            50, fake_call, stage=stage, role=role)
        assert json.loads(res["content"]) == {"directives": ["use helper"]}
        assert len(calls) == 2
        second = calls[-1]
        assert any(m.get("role") == "assistant" and "read" in str(m.get("content"))
                   for m in second)
        assert any("TOOL RESULT:" in str(m.get("content"))
                   and "helper_value" in str(m.get("content")) for m in second)
    entries = ta._agent_log.read_entries(tmp_path / "log.agent_log.jsonl")
    roles = {e.get("role") for e in entries}
    assert {"planner", "designer"} <= roles
    titles = [e.get("title", "") for e in entries]
    assert any("Tool request" in t for t in titles)
    assert any("Tool result" in t for t in titles)

    # A tool request for a missing file still returns a tool result and lets
    # the model recover with a final JSON reply instead of leaking the request.
    calls.clear()

    def fake_missing(msgs, n):
        calls.append([dict(m) for m in msgs])
        if len(calls) == 1:
            return {"content": json.dumps({"read": ["pkg/missing.py"]}),
                    "timings": {"prompt_n": 5, "predicted_n": 3}}
        return {"content": json.dumps({"directives": ["recovered"]}),
                "timings": {"prompt_n": 10, "predicted_n": 4}}

    res = ta.chat_messages_with_tools(
        ws, [{"role": "system", "content": "sys"},
             {"role": "user", "content": "task"}],
        50, fake_missing, stage="design", role="designer")
    assert json.loads(res["content"]) == {"directives": ["recovered"]}
    assert len(calls) == 2
    assert any("does not exist" in str(m.get("content"))
               for m in calls[-1])


def test_inline_unknowns_context_and_unknowns_only_reply(tmp_path):
    ws = tmp_path / "ws"
    (ws / "ledger").mkdir(parents=True)
    (ws / "ledger" / "models.py").write_text(
        "def normalize_tags(tags):\n    return tuple(tags)\n", encoding="utf-8")
    ctx = ta.inline_unknowns_context(
        ws, ["What does normalize_tags in ledger/models.py do?"])
    assert "ledger/models.py" in ctx and "normalize_tags" in ctx
    assert "RELEVANT SOURCE FROM SURVEY UNKNOWNS" in ctx
    assert ta.inline_unknowns_context(ws, []) == ""
    assert ta._reply_unknowns_only(
        {"content": json.dumps({"unknowns": ["where?"]})}) is True
    assert ta._reply_unknowns_only(
        {"content": json.dumps({"edits": [], "unknowns": ["x"]})}) is True
    assert ta._reply_unknowns_only(
        {"content": json.dumps({"read": ["ledger/models.py"], "unknowns": ["x"]})}) is False
    assert ta._reply_unknowns_only(
        {"content": json.dumps({"edits": [{"path": "a.py"}], "unknowns": ["x"]})}) is False


def test_task_phases_text_and_planner_prompt_include_hardcoded_phases(tmp_path, monkeypatch):
    txt = ta.task_phases_text({"phases": [
        {"id": 1, "goal": "add rename_tag", "files": ["ledger/transactions.py"]},
        {"id": 2, "goal": "wire CLI", "files": ["ledger/cli.py"], "depends_on": [1]},
    ]})
    assert "TASK PHASES" in txt and "add rename_tag" in txt
    assert "wire CLI" in txt and "ledger/cli.py" in txt
    assert ta.task_phases_text({}) == ""
    # the plan prompt must include the hardcoded phases for planner alignment
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "whack26" / "value.py").write_text("VALUE = 0\n", encoding="utf-8")
    (ws / "tests").mkdir()
    task = {"id": "t_plan", "title": "t", "spec": ["Set VALUE to 3"],
            "required_files": ["whack26/value.py"],
            "phases": [{"id": 1, "goal": "set value", "files": ["whack26/value.py"]}],
            "visible": False}
    seen = []

    def fake_chat(port, messages, n_predict, **kw):
        content = messages[-1]["content"]
        seen.append(content)
        if "Split the task into 3-5 ordered phases" in content:
            return {"content": json.dumps({"phases": [
                {"id": 1, "goal": "set value", "files": ["whack26/value.py"], "depends_on": []},
                {"id": 2, "goal": "check", "files": ["whack26/value.py"], "depends_on": [1]},
                {"id": 3, "goal": "verify", "files": ["whack26/value.py"], "depends_on": [2]},
            ], "invariants": ["x"]}), "timings": {}}
        if "SURVEY: what do you need to know?" in content:
            return {"content": json.dumps({"unknowns": []}), "timings": {}}
        if "EXECUTOR QUESTIONS:" in content:
            return {"content": json.dumps({"directives": ["set value"]}), "timings": {}}
        return {"content": json.dumps({"edits": []}), "timings": {}}

    def fake_chat_with_reads(ws_arg, port, system, msg, n_predict, **kw):
        seen.append(msg)
        return {"content": json.dumps({"edits": []}), "timings": {}}

    monkeypatch.setattr(ta, "chat", fake_chat)
    monkeypatch.setattr(ta, "chat_with_reads", fake_chat_with_reads)
    monkeypatch.setenv("HARNESS_PLANNER_THINKING", "0")
    monkeypatch.setenv("HARNESS_SKELETON", "0")
    monkeypatch.setenv("HARNESS_REPAIR_PREFETCH", "0")
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    monkeypatch.setenv("HARNESS_SELF_REVIEW", "0")
    monkeypatch.setenv("HARNESS_REPAIR_ATTEMPTS", "1")
    monkeypatch.setenv("HARNESS_FAIL_FAST_PHASE", "1")
    rt = ta.SharedRuntime(npar=2, log=tmp_path / "unused")
    ta._agent_log.configure(tmp_path / "log")
    try:
        ta.run(ws, task, tmp_path / "run", max_phases=1,
               gate=lambda w: {"exit": 0, "tail": ["ok"], "last": "ok"}, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert any("TASK PHASES" in p and "set value" in p for p in seen)


def test_chat_raw_transcript_keeps_tool_turns(tmp_path, monkeypatch):
    seen = {}

    def fake_post(port, prompt, n_predict, timeout=3600, draft_n=None,
                  slot=None, cancel=None):
        seen["prompt"] = prompt
        return {"content": "{}", "timings": {}}

    monkeypatch.setattr(ta, "_post", fake_post)
    msgs = [{"role": "system", "content": "SYS"},
            {"role": "user", "content": "TASK"},
            {"role": "assistant", "content": '{"read":["a.py"]}'},
            {"role": "user", "content": "TOOL RESULT:\nA"}]
    ta.chat_raw_transcript(8091, msgs, 10)
    assert "SYS" in seen["prompt"] and "TASK" in seen["prompt"]
    assert '{"read":["a.py"]}' in seen["prompt"]
    assert "TOOL RESULT:" in seen["prompt"]


def test_declared_targets_manifest_includes_missing_create_paths(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    task = {"required_files": ["pkg/a.py", "newpkg/mod.py"],
            "extra_context": ["pkg/a.py"]}
    ctx = ta.build_common_context(ws, task, "spec", {})
    assert "DECLARED TARGET FILES" in ctx
    assert "pkg/a.py" in ctx and "newpkg/mod.py" in ctx
    assert "NEW FILES" in ctx and "whole_file" in ctx
    hint = ta.first_failure_hint({"tail": [
        "E ModuleNotFoundError: No module named 'notes'"]}, ws, [])
    assert "notes" in hint["text"]
    assert "create the declared module/package file" in hint["text"]


def test_looks_truncated_json_detection():
    assert ta._looks_truncated_json('{"edits":[{"path":"a.py","find":"x"') is True
    assert ta._looks_truncated_json('{"edits":[]}') is False
    assert ta._looks_truncated_json("I need to know the schema.") is False
    assert ta._looks_truncated_json("") is False


def test_undefined_local_reference_fixer_skips_locally_bound_names(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    target = ws / "pkg" / "a.py"
    target.write_text(
        "COUNT = 2\n\n"
        "def f(items):\n"
        "    count = 1\n"
        "    return count + len(items)\n",
        encoding="utf-8")
    before = target.read_text(encoding="utf-8")
    fixed = ta.fix_undefined_local_references(
        ws, "pkg/a.py:4: undefined name(s) count referenced at runtime")
    assert fixed == []
    assert target.read_text(encoding="utf-8") == before
    # An attribute/keyword use is not a module-symbol drift rewrite either.
    target.write_text(
        "HELPER_VALUE = 2\n\n"
        "def f(obj, g):\n"
        "    return obj.HELPER, g(HELPER=1)\n",
        encoding="utf-8")
    before2 = target.read_text(encoding="utf-8")
    fixed2 = ta.fix_undefined_local_references(
        ws, "pkg/a.py:4: undefined name(s) HELPER referenced at runtime")
    assert fixed2 == []
    assert target.read_text(encoding="utf-8") == before2
