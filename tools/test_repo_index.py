"""Tests for deterministic repo skeleton/symbol index and harness integration."""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import repo_index as ri  # noqa: E402
import longscope_twoagent as ta  # noqa: E402

ALPHA_SRC = '''"""Alpha module docstring.

Uses ALPHA_TOKEN and --alpha-flag in docs."""
__all__ = ["Widget", "make_widget"]

from dataclasses import dataclass


def helper(x):
    return x + 1


@dataclass
class Widget:
    """A widget contract."""

    name: str

    def render(self, prefix: str = "[") -> str:
        """Render the widget."""
        return prefix + self.name


def make_widget(name: str) -> Widget:
    """Make a widget."""
    return Widget(name)
'''

BETA_SRC = '''"""Beta module."""
def beta_only():
    """Beta contract."""
    return "UNRELATEDMARKERXYZ"
'''

DUP_SRC = '''"""Duplicate definitions demo."""


def dup(a):
    return a


def dup(a):
    return a * 2


def only():
    """Only def."""
    return 1


class Box:
    """A box."""

    def run(self):
        return 1

    @property
    def value(self):
        return 2

    @value.setter
    def value(self, v):
        pass
'''

TEST_ALPHA_SRC = '''"""Alpha tests."""
from whack26.alpha import make_widget


def test_make_widget_alpha():
    w = make_widget("x")
    assert w.name == "x"


def test_second():
    assert True
'''


def make_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    pkg = ws / "whack26"
    sub = pkg / "sub"
    tests = ws / "tests"
    sub.mkdir(parents=True)
    tests.mkdir(parents=True)
    (pkg / "__init__.py").write_text('"""Package init."""\n', encoding="utf-8")
    (pkg / "alpha.py").write_text(ALPHA_SRC, encoding="utf-8")
    (pkg / "beta.py").write_text(BETA_SRC, encoding="utf-8")
    (pkg / "dupmod.py").write_text(DUP_SRC, encoding="utf-8")
    (sub / "__init__.py").write_text('"""Sub package."""\n', encoding="utf-8")
    (sub / "gamma.py").write_text('"""Gamma."""\n\n\ndef gamma_fn(z):\n    """Gamma fn."""\n    return z\n',
                                  encoding="utf-8")
    (tests / "test_alpha.py").write_text(TEST_ALPHA_SRC, encoding="utf-8")
    # noisy directories must be skipped
    (ws / "__pycache__").mkdir()
    (ws / "__pycache__" / "junk.py").write_text("def junk():\n    return 1\n", encoding="utf-8")
    (ws / ".venv" / "lib").mkdir(parents=True)
    (ws / ".venv" / "lib" / "noise.py").write_text("def noise():\n    return 2\n", encoding="utf-8")
    (ws / ".hidden").mkdir()
    (ws / ".hidden" / "hidden_mod.py").write_text("def hidden():\n    return 3\n", encoding="utf-8")
    return ws


def _alpha_task():
    return {
        "required_files": ["whack26/alpha.py"],
        "visible_test_paths": ["tests/test_alpha.py"],
        "extra_context": [],
        "spec": ["do alpha"],
    }


# ---------------------------------------------------------------------------
# index generation
# ---------------------------------------------------------------------------

def test_generate_index_deterministic_and_skips_noisy_dirs(tmp_path):
    ws = make_ws(tmp_path)
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    r1 = ri.generate_index(ws, out1)
    r2 = ri.generate_index(ws, out2)

    assert (out1 / "repo_skeleton.md").read_bytes() == (out2 / "repo_skeleton.md").read_bytes()
    assert (out1 / "symbol_index.json").read_bytes() == (out2 / "symbol_index.json").read_bytes()
    assert r1["skeleton_md"] == r2["skeleton_md"]
    assert r1["fingerprint"] == r2["fingerprint"] == ri.workspace_hash(ws)
    assert r1["files_written"] == ["repo_skeleton.md", "symbol_index.json"]

    mod_paths = [m["path"] for m in r1["modules"]]
    assert mod_paths == sorted(mod_paths)
    assert "whack26/alpha.py" in mod_paths and "whack26/sub/gamma.py" in mod_paths
    assert all("__pycache__" not in p and ".venv" not in p and ".hidden" not in p
               for p in mod_paths)
    assert [t["path"] for t in r1["tests"]] == ["tests/test_alpha.py"]
    assert r1["stats"]["modules"] == 6 and r1["stats"]["tests"] == 1

    # tests can be excluded
    no_tests = ri.generate_index(ws, include_tests=False)
    assert no_tests["tests"] == []
    assert no_tests["fingerprint"] != r1["fingerprint"]

    skeleton = (out1 / "repo_skeleton.md").read_text(encoding="utf-8")
    assert "Repository skeleton and symbol index" in skeleton
    assert f"Fingerprint: {r1['fingerprint']}" in skeleton
    assert "Never copy edit anchors" in skeleton
    assert "whack26/alpha.py" in skeleton and "tests/test_alpha.py" in skeleton
    assert "junk" not in skeleton and "noise" not in skeleton


def test_symbol_entries_ranges_contracts_exports_and_refs(tmp_path):
    ws = make_ws(tmp_path)
    out = tmp_path / "out"
    res = ri.generate_index(ws, out)
    idx = ri.load_index(out)
    assert idx["schema_version"] == 1
    assert idx["workspace"]["fingerprint"] == res["fingerprint"]

    alpha = next(m for m in res["modules"] if m["path"] == "whack26/alpha.py")
    assert alpha["purpose"].startswith("Alpha module docstring.")
    assert alpha["public_exports"] == ["Widget", "make_widget"]
    assert alpha["env_vars"] == ["ALPHA_TOKEN"]
    assert alpha["flags"] == ["--alpha-flag"]
    assert alpha["related_tests"] == ["tests/test_alpha.py"]
    assert alpha["line_range"] == [1, len(ALPHA_SRC.splitlines())]

    src_lines = ALPHA_SRC.splitlines()
    syms = {s["qualname"]: s for s in alpha["symbols"]}
    mw = syms["make_widget"]
    assert mw["kind"] == "function"
    assert mw["signature"] == "def make_widget(name: str) -> Widget"
    assert mw["contract"] == "Make a widget."
    assert mw["start_line"] == 24 and mw["end_line"] == 26
    assert mw["line_range"] == [24, 26]
    assert mw["path"] == "whack26/alpha.py"
    assert mw["duplicate"] is False and mw["duplicate_count"] == 1

    widget = syms["Widget"]
    assert widget["kind"] == "class"
    assert widget["start_line"] == 13  # includes the @dataclass decorator line
    assert widget["contract"] == "A widget contract."
    assert "dataclass" in widget["decorators"]
    render = syms["Widget.render"]
    assert render["kind"] == "method"
    assert render["contract"] == "Render the widget."
    assert render["line_range"] == [19, 21]

    # read_range returns exact 1-based inclusive source matching the index
    for sym in (mw, widget, render):
        s, e = sym["line_range"]
        r = ri.read_range(ws, sym["path"], s, e)
        assert r["text"] == "\n".join(src_lines[s - 1:e])
    assert "return Widget(name)" in ri.read_range(ws, "whack26/alpha.py", 24, 27)["text"]
    assert "def make_widget" in ri.read_range(ws, "whack26/alpha.py", 24, 24)["text"]


def test_duplicate_defs_flagged_and_decorated_property_exempt(tmp_path):
    ws = make_ws(tmp_path)
    res = ri.generate_index(ws)
    dup = next(m for m in res["modules"] if m["path"] == "whack26/dupmod.py")
    assert len(dup["duplicates"]) == 1
    d = dup["duplicates"][0]
    assert d["name"] == "dup" and d["scope"] == "module" and d["count"] == 2
    assert len(d["lines"]) == 2 and d["lines"] == sorted(d["lines"])
    dups = [s for s in dup["symbols"] if s["name"] == "dup"]
    assert len(dups) == 2 and all(s["duplicate"] and s["duplicate_count"] == 2 for s in dups)
    only = next(s for s in dup["symbols"] if s["name"] == "only")
    assert only["duplicate"] is False
    # @property getter + @property.setter legitimately reuse a name
    assert not any(x["name"] == "value" for x in dup["duplicates"])
    assert "DUPLICATE" in res["skeleton_md"]


def test_find_symbol_lookup_filters_and_tests(tmp_path):
    ws = make_ws(tmp_path)
    res = ri.generate_index(ws)
    hits = ri.find_symbol(res, "Widget")
    assert hits and hits[0]["name"] == "Widget" and hits[0]["kind"] == "class"
    assert any(h["qualname"] == "whack26.alpha.Widget.render" or
               h["qualname"] == "Widget.render" for h in hits)
    assert [h["name"] for h in ri.find_symbol(res, "make_widget", exact=True)] == ["make_widget"]
    assert all(h["kind"] == "class" for h in ri.find_symbol(res, "Widget", kind="class"))
    assert all(h["path"] == "whack26/alpha.py"
               for h in ri.find_symbol(res, "Widget", path="whack26/alpha.py"))
    assert ri.find_symbol(res, "make_widget", path="whack26/beta.py") == []
    assert ri.find_symbol(res, "test_make_widget_alpha", include_tests=True)
    assert ri.find_symbol(res, "test_make_widget_alpha", include_tests=False) == []
    assert ri.find_symbol(res, "") == []
    assert ri.find_symbol(res, "no_such_symbol_xyz") == []
    # accepts loaded JSON / index path as well as generate_index result
    loaded = ri.load_index(res["out_dir"]) if res["out_dir"] else res["symbol_index"]
    assert any(h["name"] == "make_widget" for h in ri.find_symbol(loaded, "make_widget"))


def test_read_range_clamps_truncates_and_rejects_traversal(tmp_path):
    ws = make_ws(tmp_path)
    total = len(ALPHA_SRC.splitlines())
    # end clamped to file length
    r = ri.read_range(ws, "whack26/alpha.py", 1, 999999)
    assert r["start"] == 1 and r["end"] == total and not r["truncated"]
    # start clamped to >= 1
    r = ri.read_range(ws, "whack26/alpha.py", -5, 2)
    assert r["start"] == 1 and r["end"] == 2
    # max_lines truncation
    r = ri.read_range(ws, "whack26/alpha.py", 1, total, max_lines=2)
    assert r["truncated"] is True and r["end"] == 2
    # empty/missing/traversal
    (ws / "whack26" / "empty.py").write_text("", encoding="utf-8")
    r = ri.read_range(ws, "whack26/empty.py", 1, 10)
    assert r["text"] == "" and r["total_lines"] == 0
    with pytest.raises(FileNotFoundError):
        ri.read_range(ws, "whack26/nope.py", 1, 2)
    with pytest.raises(ValueError):
        ri.read_range(ws, "../outside.py", 1, 2)
    block = ri.format_range(ws, "whack26/alpha.py", 24, 25)
    assert "CURRENT whack26/alpha.py lines 24-25" in block
    assert "authoritative; use this text for find" in block
    assert "def make_widget" in block
    assert "READ RANGE ERROR" in ri.format_range(ws, "whack26/nope.py", 1, 2)


def test_grep_respects_limits_and_skips_noisy_dirs(tmp_path):
    ws = make_ws(tmp_path)
    res = ri.grep_matches(ws, "def ", max_hits=2)
    assert len(res["matches"]) == 2 and res["truncated"] is True
    text = ri.grep_repo(ws, "def ", max_hits=2)
    assert len(text.splitlines()) == 3 and "truncated at 2 hits" in text
    assert "UNRELATEDMARKERXYZ" in ri.grep_repo(ws, "UNRELATEDMARKERXYZ")
    assert ri.grep_repo(ws, r"def junk\b") == ""
    assert ri.grep_repo(ws, r"def noise\b") == ""
    r = ri.grep_matches(ws, "def make_widget", include_tests=False)
    assert r["matches"] and all(not m["path"].startswith("tests/") for m in r["matches"])


def test_workspace_hash_and_fingerprint_sensitive_to_changes(tmp_path):
    ws = make_ws(tmp_path)
    h1 = ri.workspace_hash(ws)
    fp1 = ri.workspace_fingerprint(ws)
    assert h1 == fp1["hash"] == ri.workspace_hash(ws)
    assert fp1["file_count"] == 7 and fp1["module_count"] == 6 and fp1["test_count"] == 1
    paths = [f["path"] for f in fp1["files"]]
    assert paths == sorted(paths) and all("sha256" in f for f in fp1["files"])
    (ws / "whack26" / "gamma.py").write_text("def gamma_fn():\n    return 2\n", encoding="utf-8")
    assert ri.workspace_hash(ws) != h1


def test_cli_generates_artifacts_and_runs_queries(tmp_path):
    ws = make_ws(tmp_path)
    out = tmp_path / "cli_out"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = ri.main(["--ws", str(ws), "--out-dir", str(out)])
    assert rc == 0
    assert (out / "repo_skeleton.md").exists() and (out / "symbol_index.json").exists()
    assert "wrote" in buf.getvalue() and "fingerprint" in buf.getvalue()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = ri.main(["--ws", str(ws), "--find-symbol", "make_widget",
                      "--read-range", "whack26/alpha.py:24-25",
                      "--grep", "Widget"])
    assert rc == 0
    out_txt = buf.getvalue()
    assert "whack26/alpha.py:24-26" in out_txt
    assert "def make_widget" in out_txt


# ---------------------------------------------------------------------------
# harness integration: HARNESS_SKELETON context builder
# ---------------------------------------------------------------------------

def test_harness_skeleton_context_selects_full_source_and_preserves_default(
        tmp_path, monkeypatch):
    ws = make_ws(tmp_path)
    task = _alpha_task()
    phase = {"id": 1, "goal": "do alpha", "files": ["whack26/alpha.py"]}

    monkeypatch.setenv("HARNESS_SKELETON", "1")
    assert ta.skeleton_enabled() is True
    assert ta.skeleton_selected_files(ws, task, phase=phase) == [
        "whack26/alpha.py", "tests/test_alpha.py"]
    assert ta.skeleton_selected_files(
        ws, task, phases=[{"id": 2, "files": ["whack26/sub/gamma.py"]},
                          {"id": 1, "files": ["whack26/alpha.py"]}]) == [
        "whack26/alpha.py", "whack26/sub/gamma.py", "tests/test_alpha.py"]

    common = ta.build_skeleton_common(ws, task, phase=phase,
                                      planned={"phases": []}, spec="do alpha")
    assert "REPO SKELETON + SYMBOL INDEX" in common
    assert "def make_widget(name: str) -> Widget" in common  # from the skeleton
    assert "FULL SOURCE - SELECTED FILES ONLY" in common
    assert "===== FILE: whack26/alpha.py =====" in common
    assert "return Widget(name)" in common
    assert "===== FILE: tests/test_alpha.py =====" in common
    assert "assert w.name == \"x\"" in common
    # unrelated module appears only as skeleton signature, never as full source
    assert "def beta_only" in common
    assert "===== FILE: whack26/beta.py =====" not in common
    assert "UNRELATEDMARKERXYZ" not in common

    # env-gated builder uses skeleton when on, legacy pack path when off
    via_ctx = ta.build_common_context(ws, task, "do alpha", {"phases": []}, phase=phase)
    assert "REPO SKELETON + SYMBOL INDEX" in via_ctx
    monkeypatch.setenv("HARNESS_SKELETON", "0")
    assert ta.skeleton_enabled() is False
    legacy = ta.build_common_context(ws, task, "do alpha", {"phases": []}, phase=phase)
    assert legacy.startswith(
        "You are working in a Python repository. The context below is the current source.")
    assert "REPO SKELETON + SYMBOL INDEX" not in legacy
    assert "===== FILE: whack26/alpha.py =====" in legacy
    assert "UNRELATEDMARKERXYZ" not in legacy

    # skeleton budget cap keeps task-priority modules and notes truncation
    capped = ta.build_skeleton_common(ws, task, phase=phase, spec="do alpha",
                                      max_skeleton_chars=900)
    assert "skeleton truncated" in capped
    assert "whack26/alpha.py" in capped


def test_skeleton_auto_mode_and_required_files_tuning(tmp_path, monkeypatch):
    ws = make_ws(tmp_path)
    task = {
        "required_files": ["whack26/alpha.py", "whack26/beta.py"],
        "visible_test_paths": ["tests/test_alpha.py"],
        "extra_context": [],
        "spec": ["do alpha"],
    }
    phase = {"id": 1, "goal": "do alpha", "files": ["whack26/alpha.py"]}

    # non-phase required files stay skeleton-only (fetched on demand)
    assert ta.skeleton_selected_files(ws, task, phase=phase) == [
        "whack26/alpha.py", "tests/test_alpha.py"]
    force = ta.build_skeleton_common(ws, task, phase=phase, spec="do alpha",
                                     planned={"phases": []})
    assert "beta_only" in force                 # beta appears in skeleton
    assert "UNRELATEDMARKERXYZ" not in force   # but not as full source
    assert "## whack26/alpha.py" not in force  # selected source not duplicated in skeleton
    legacy = ta._build_legacy_common(ws, task, "do alpha", {"phases": []})
    assert "UNRELATEDMARKERXYZ" in legacy      # legacy packs required files

    monkeypatch.setenv("HARNESS_SKELETON", "auto")
    assert ta.skeleton_mode() == "auto" and ta.skeleton_enabled() is True
    auto = ta.build_common_context(ws, task, "do alpha", {"phases": []}, phase=phase)
    assert auto in (force, legacy)
    assert len(auto) == min(len(force), len(legacy))

    monkeypatch.setenv("HARNESS_SKELETON", "2")
    assert ta.skeleton_mode() == "auto"
    monkeypatch.setenv("HARNESS_SKELETON", "1")
    assert ta.skeleton_mode() == "force"
    monkeypatch.setenv("HARNESS_SKELETON", "0")
    assert ta.skeleton_mode() == "off" and ta.skeleton_enabled() is False


# ---------------------------------------------------------------------------
# harness integration: chat_with_reads find_symbol / read_range
# ---------------------------------------------------------------------------

def test_chat_with_reads_supports_find_symbol_and_read_range(tmp_path, monkeypatch):
    import agent_log as alog
    ws = make_ws(tmp_path)
    out = tmp_path / "chat.json"
    alog.configure(out)
    try:
        calls = []

        def fake_post(port, prompt, n_predict, timeout=3600, draft_n=None):
            calls.append(prompt)
            if len(calls) == 1:
                return {"content": '{"find_symbol": ["make_widget"]}',
                        "tail": '{"find_symbol": ["make_widget"]}',
                        "timings": {}, "reasoning": ""}
            if len(calls) == 2:
                return {"content": ('{"read_range": [{"path": "whack26/alpha.py", '
                                    '"start": 24, "end": 24}, '
                                    '["whack26/alpha.py", 19, 21]]}'),
                        "tail": ('{"read_range": [{"path": "whack26/alpha.py", '
                                 '"start": 24, "end": 24}, '
                                 '["whack26/alpha.py", 19, 21]]}'),
                        "timings": {}, "reasoning": ""}
            return {"content": '{"edits": []}', "tail": '{"edits": []}',
                    "timings": {}, "reasoning": ""}

        monkeypatch.setattr(ta, "_post", fake_post)
        reply = ta.chat_with_reads(ws, 9, "system prompt", "user msg", 100,
                                   rounds=3, stage="Phase 1 edits", phase=1)
        assert reply["content"] == '{"edits": []}'
        assert len(calls) == 3

        # first tool result: symbol metadata + authoritative live source header/text
        assert "SYMBOL whack26/alpha.py:24-26 function make_widget" in calls[1]
        assert "CURRENT whack26/alpha.py lines 24-26" in calls[1]
        assert "authoritative; use this text for find" in calls[1]
        assert "return Widget(name)" in calls[1]

        # second tool result: both dict and list read_range forms, exact lines
        assert "CURRENT whack26/alpha.py lines 24-24" in calls[2]
        assert "def make_widget(name: str) -> Widget:" in calls[2]
        assert "CURRENT whack26/alpha.py lines 19-21" in calls[2]
        assert "def render(self, prefix: str = \"[\") -> str:" in calls[2]
        assert "return prefix + self.name" in calls[2]

        entries = alog.read_entries(out.with_suffix(".agent_log.jsonl"))
        reqs = [e for e in entries if e["title"] == "Tool request — Phase 1 edits"]
        ress = [e for e in entries if e["title"] == "Tool result — Phase 1 edits"]
        assert len(reqs) == 2 and len(ress) == 2
        assert reqs[0]["data"]["find_symbol"] == ["make_widget"]
        assert "find_symbol: make_widget" in reqs[0]["text"]
        assert reqs[1]["data"]["read_range"] == [
            ["whack26/alpha.py", 24, 24], ["whack26/alpha.py", 19, 21]]
        assert "read_range: whack26/alpha.py:24-24" in reqs[1]["text"]
        assert "CURRENT whack26/alpha.py lines 24-26" in ress[0]["text"]
        assert "return Widget(name)" in ress[0]["text"]
        assert "CURRENT whack26/alpha.py lines 19-21" in ress[1]["text"]
    finally:
        alog.reset()


def test_chat_with_reads_find_symbol_string_live_and_single_range(tmp_path, monkeypatch):
    ws = make_ws(tmp_path)
    (ws / "whack26" / "gamma.py").write_text(
        '"""Gamma live."""\n\n\ndef live_fn():\n    """Live contract."""\n    return "LIVE_VALUE_123"\n',
        encoding="utf-8")
    calls = []

    def fake_post(port, prompt, n_predict, timeout=3600, draft_n=None):
        calls.append(prompt)
        if len(calls) == 1:
            return {"content": '{"find_symbol": "live_fn"}',
                    "tail": '{"find_symbol": "live_fn"}', "timings": {}, "reasoning": ""}
        if len(calls) == 2:
            return {"content": '{"read_range": ["whack26/gamma.py", 4, 6]}',
                    "tail": '{"read_range": ["whack26/gamma.py", 4, 6]}',
                    "timings": {}, "reasoning": ""}
        return {"content": '{"edits": []}', "tail": '{"edits": []}',
                "timings": {}, "reasoning": ""}

    monkeypatch.setattr(ta, "_post", fake_post)
    reply = ta.chat_with_reads(ws, 9, "sys", "msg", 80, rounds=2)
    assert reply["content"] == '{"edits": []}'
    assert len(calls) == 3
    assert "SYMBOL whack26/gamma.py:4-6 function live_fn" in calls[1]
    assert "LIVE_VALUE_123" in calls[1]  # read from the live file, not a cache
    assert "CURRENT whack26/gamma.py lines 4-6" in calls[2]
    assert "def live_fn():" in calls[2]
    # no matching tool keys => single call path unchanged
    calls.clear()

    def fake_plain(port, prompt, n_predict, timeout=3600, draft_n=None):
        calls.append(prompt)
        return {"content": '{"edits": []}', "tail": '{"edits": []}',
                "timings": {}, "reasoning": ""}

    monkeypatch.setattr(ta, "_post", fake_plain)
    r2 = ta.chat_with_reads(ws, 9, "sys", "msg", 80)
    assert r2["content"] == '{"edits": []}' and len(calls) == 1
