"""Tests for edit guards: EOL normalization, stale versions, fingerprints."""
from __future__ import annotations

import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_twoagent as ta  # noqa: E402


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    return ws


def test_normalized_replace_handles_crlf_and_trailing_spaces(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "pkg" / "a.py"
    p.write_bytes(b"line1\r\nline2  \r\nline3\r\n")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/a.py",
        "find": "line1\nline2\n",
        "replace": "LINE1\nLINE2\n",
    }], log=False)
    assert applied == ["pkg\\a.py"] or applied == ["pkg/a.py"], (applied, rejected)
    assert rejected == []
    assert p.read_bytes() == b"LINE1\r\nLINE2\r\nline3\r\n"


def test_stale_edit_rejected_and_same_batch_followup_allowed(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "pkg" / "a.py"
    versions = ta.workspace_file_versions(ws)
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/a.py", "find": "x = 1", "replace": "x = 2",
    }], log=False, expected_versions={"pkg/a.py": "0" * 64})
    assert applied == []
    assert rejected and rejected[0]["why"].startswith("stale edit:")
    assert p.read_text(encoding="utf-8") == "x = 1\n"
    applied, rejected = ta.apply_edits(ws, [
        {"path": "pkg/a.py", "find": "x = 1", "replace": "x = 2"},
        {"path": "pkg/a.py", "find": "x = 2", "replace": "x = 3"},
    ], log=False, expected_versions=versions)
    assert len(applied) == 2 and not rejected
    assert p.read_text(encoding="utf-8") == "x = 3\n"


def test_forbid_find_path_and_stale_classification(tmp_path):
    ws = _ws(tmp_path)
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/a.py", "find": "x = 1", "replace": "x = 2",
    }], log=False, forbid_find_paths={"pkg/a.py"})
    assert applied == []
    assert "find/replace disabled" in rejected[0]["why"]
    assert ta.classify_rejection(rejected[0]["why"]) == "find0"
    assert ta.classify_rejection("stale edit: pkg/a.py changed") == "stale"


def test_prompt_blocks_include_file_sha256(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    p = ws / "pkg" / "a.py"
    ver = ta.file_version_short(p)
    live = ta.live_files(ws, ["pkg/a.py"])
    assert f"# file-sha256: {ver}" in live
    assert "# repo-sha256:" not in live
    cur = ta.current_files(ws, "pkg/a.py:1")
    assert f"# file-sha256: {ver}" in cur
    packed = ta.pack(ws, ["pkg/a.py"])
    assert f"# file-sha256: {ver}" in packed
    assert "# repo-sha256:" not in packed
    # Editing an unrelated file must not invalidate an unchanged file's block.
    (ws / "pkg" / "b.py").write_text("y = 1\n", encoding="utf-8")
    assert ta.pack(ws, ["pkg/a.py"]) == packed
    assert ta.live_files(ws, ["pkg/a.py"]) == live
    assert ta.workspace_file_versions(ws)["pkg/a.py"] == ta.file_sha256(p)
    monkeypatch.setenv("HARNESS_PROMPT_FINGERPRINTS", "0")
    assert "# file-sha256:" not in ta.live_files(ws, ["pkg/a.py"])
    assert "# repo-sha256:" not in ta.pack(ws, ["pkg/a.py"])


def _assert_gbnf_shape(grammar: str) -> None:
    """Catch llama.cpp GBNF syntax mistakes without needing a model server."""
    import re
    defined: set[str] = set()
    bodies: list[tuple[str, str]] = []
    for raw in grammar.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9-]+)\s*::=\s*(.*)$", line)
        assert m, f"bad GBNF rule line: {line[:120]}"
        name, body = m.group(1), m.group(2)
        # llama.cpp's is_word_char() rejects underscores in rule names.
        assert re.fullmatch(r"[A-Za-z0-9-]+", name), name
        assert name not in defined, f"duplicate rule {name}"
        defined.add(name)
        bodies.append((name, body))
    assert "root" in defined
    for name, body in bodies:
        # Strip literals and character classes before looking for rule refs.
        cleaned = re.sub(r'"(?:\\.|[^"\\])*"', " ", body)
        cleaned = re.sub(r"\[(?:\\.|[^\]\\])*\]", " ", cleaned)
        refs = set(re.findall(r"\b[A-Za-z][A-Za-z0-9-]*\b", cleaned))
        missing = sorted(r for r in refs if r not in defined)
        assert not missing, f"{name} references undefined rules: {missing}"
        assert body.count("(") == body.count(")"), f"unbalanced parens in {name}"
        assert body.count("[") == body.count("]"), f"unbalanced brackets in {name}"


def test_path_grammar_restricts_edit_paths(tmp_path):
    ws = _ws(tmp_path)
    (ws / "tests").mkdir()
    (ws / "tests" / "test_ls_api.py").write_text("def test_x():\n    pass\n",
                                                 encoding="utf-8")
    task = {"required_files": ["pkg/a.py", "pkg/new.py"]}
    ph = {"files": ["pkg/a.py"]}
    bundle = ta.build_path_grammar_bundle(ws, task, ph)
    assert bundle and "full" in bundle and "tail" in bundle
    full, tail = bundle["full"], bundle["tail"]
    assert '\\"pkg/a.py\\"' in full and '\\"pkg/new.py\\"' in full
    assert '\\"tests/test_ls_api.py\\"' not in full
    assert full.startswith('root ::= ws "{" ws (edit-body')
    assert tail.startswith("root ::= ws (edit-body")
    assert '\\"edits\\"' in full and "edit-field" in full
    assert "revert-body" in full and "tool-body" in full
    assert ta._grammar_for_mode(bundle, True) == full
    assert ta._grammar_for_mode(bundle, False) == tail
    _assert_gbnf_shape(full)
    _assert_gbnf_shape(tail)


def test_post_and_native_chat_include_grammar(monkeypatch):
    seen = []

    def fake_http(port, path, body, timeout, cancel=None):
        seen.append((path, body))
        return {"content": "{}", "timings": {}}

    monkeypatch.setattr(ta, "_http_json", fake_http)
    ta._post(9, "prompt", 1, grammar="G")
    assert seen[-1][0] == "/completion" and seen[-1][1]["grammar"] == "G"
    ta._native_chat(9, [{"role": "user", "content": "x"}], 1, grammar="G2")
    assert seen[-1][0] == "/v1/chat/completions"
    assert seen[-1][1]["grammar"] == "G2"


def test_apply_edits_recovers_dropped_docstring_tail(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "pkg" / "a.py"
    p.write_text('class A:\n    """Docstring."""\n    pass\n', encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/a.py",
        "find": 'class A:\n    """Docstring',
        "replace": '@register_source("a", "meta")\nclass A:',
    }], log=False)
    assert applied and not rejected, rejected
    assert p.read_text(encoding="utf-8") == (
        '@register_source("a", "meta")\nclass A:\n    """Docstring."""\n    pass\n')


def test_gbnf_literal_requires_quoted_json_string():
    assert ta._gbnf_literal("pkg/a.py") == '"\\"pkg/a.py\\""'
    grammar = ta.build_path_grammar(
        _ws(tmp_path := Path(__import__("tempfile").mkdtemp())) / "ws"
        if False else _ws(Path(__import__("tempfile").mkdtemp())),
        {"required_files": ["pkg/a.py"]}, {"files": ["pkg/a.py"]})
    assert grammar is not None
    assert '"\\"pkg/a.py\\""' in grammar


def test_fix_wrong_sibling_package_imports(tmp_path):
    ws = tmp_path / "ws"
    d = ws / "whack26" / "research"
    d.mkdir(parents=True)
    (d / "registry.py").write_text(
        "def register_source(name, kind, capabilities=()):\n    return lambda f: f\n",
        encoding="utf-8")
    a = d / "a.py"
    a.write_text("from research.registry import register_source\n", encoding="utf-8")
    fixed = ta.fix_wrong_sibling_package_imports(ws, ["whack26/research/a.py"])
    assert fixed and fixed[0]["imports"] == ["research.registry->.registry"]
    assert a.read_text(encoding="utf-8") == "from .registry import register_source\n"
    # A real top-level package is left untouched.
    ws2 = tmp_path / "ws2"
    (ws2 / "research").mkdir(parents=True)
    (ws2 / "research" / "registry.py").write_text("X = 1\n", encoding="utf-8")
    b = ws2 / "research" / "b.py"
    b.write_text("from research.registry import X\n", encoding="utf-8")
    assert ta.fix_wrong_sibling_package_imports(ws2, ["research/b.py"]) == []
    assert b.read_text(encoding="utf-8") == "from research.registry import X\n"


def test_chat_with_reads_forwards_grammar_to_native(tmp_path, monkeypatch):
    seen = {}

    def fake_native(port, messages, n_predict, **kw):
        seen.update(messages=messages, kw=kw)
        return {"content": "{}", "timings": {}}

    monkeypatch.setattr(ta, "executor_native_enabled", lambda: True)
    monkeypatch.setattr(ta, "_native_chat", fake_native)
    ta.chat_with_reads(_ws(tmp_path), 9, "SYS", "MSG", 10, rounds=0,
                       grammar={"full": "FULL", "tail": "TAIL"})
    assert seen["kw"].get("grammar") == "FULL"


def test_find_does_not_match_identifier_prefix(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "pkg" / "a.py"
    p.write_text("from .cache import CachedResponse, ResearchCache, cache_key\n",
                 encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/a.py",
        "find": "from .cache import CachedResponse, ResearchCache, cache",
        "replace": "from .cache import CachedResponse, ResearchCache, cache_key",
    }], log=False)
    assert applied == []
    assert rejected and rejected[0]["why"].startswith("find occurs 0x")
    src = p.read_text(encoding="utf-8")
    assert "cache_key_key" not in src
    assert "cache_key" in src


def test_deterministic_import_fixer_repairs_corrupt_near_duplicate(tmp_path):
    ws = _ws(tmp_path)
    cache = ws / "pkg" / "cache.py"
    cache.write_text("def cache_key(x):\n    return x\n", encoding="utf-8")
    base = ws / "pkg" / "base.py"
    base.write_text(
        "from .cache import cache_key_key\n\n"
        "def f():\n    return cache_key('x')\n", encoding="utf-8")
    fixed = ta.fix_missing_local_imports(
        ws, "pkg/base.py:4: NameError: name 'cache_key' is not defined")
    assert fixed, fixed
    src = base.read_text(encoding="utf-8")
    assert "cache_key_key" not in src
    assert "from .cache import cache_key" in src
    compile(src, "base.py", "exec")


def test_fix_missing_local_imports_skips_locally_bound_names(tmp_path):
    ws = _ws(tmp_path)
    pkg = ws / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    target = pkg / "broken.py"
    target.write_text(
        "def f(raw):\n"
        "    json = None\n"
        "    return json.loads(raw)\n",
        encoding="utf-8")
    before = target.read_text(encoding="utf-8")
    fixed = ta.fix_missing_local_imports(
        ws, "pkg/broken.py:3: NameError: name 'json' is not defined")
    assert fixed == []
    assert target.read_text(encoding="utf-8") == before
