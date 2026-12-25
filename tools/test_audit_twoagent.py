"""Regression tests for the two-agent audit findings (CPU only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_twoagent as ta  # noqa: E402
import test_harness_repairs as thr  # noqa: E402


class _Resp:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self.body).encode("utf-8")


# ---------------------------------------------------------------------------
# slot_action / prefetch cleanup
# ---------------------------------------------------------------------------

def test_slot_action_erase_and_restore_fail_on_error_payloads(monkeypatch):
    replies = [
        {"error": {"code": 400, "message": "slot is busy"}},
        {"n_erased": 0},
        {"n_erased": 1},
        {},
        {"n_restored": 0},
        {"n_restored": 7},
        {"error": "cannot save"},
    ]
    calls = []

    def fake_urlopen(req, timeout=60):
        calls.append(req.full_url)
        return _Resp(replies.pop(0))

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    r_busy = ta.slot_action(9997, 0, "erase", "")
    assert r_busy["ok"] is False and "slot is busy" in str(r_busy["error"])
    r_zero = ta.slot_action(9997, 0, "erase", "")
    assert r_zero["ok"] is False and r_zero["n_tokens"] == 0
    r_ok = ta.slot_action(9997, 0, "erase", "")
    assert r_ok["ok"] is True and r_ok["error"] is None
    r_empty = ta.slot_action(9997, 0, "erase", "")
    assert r_empty["ok"] is True
    r_restore0 = ta.slot_action(9997, 0, "restore", "x.bin")
    assert r_restore0["ok"] is False
    r_restore = ta.slot_action(9997, 0, "restore", "x.bin")
    assert r_restore["ok"] is True and r_restore["n_tokens"] == 7
    r_save_err = ta.slot_action(9997, 0, "save", "x.bin")
    assert r_save_err["ok"] is False and "cannot save" in str(r_save_err["error"])
    assert any("action=erase" in u for u in calls)


# ---------------------------------------------------------------------------
# checkpoint/restore robustness
# ---------------------------------------------------------------------------

def test_snapshot_copy_failure_is_marked_and_restore_reports_incomplete(
        tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "a.py").write_text("A = 1\n", encoding="utf-8")
    (ws / "pkg" / "b.py").write_text("B = 1\n", encoding="utf-8")
    real_copy2 = ta.shutil.copy2

    def flaky_copy2(src, dst, *a, **kw):
        if Path(src).name == "b.py":
            raise OSError("simulated disk full")
        return real_copy2(src, dst, *a, **kw)

    monkeypatch.setattr(ta.shutil, "copy2", flaky_copy2)
    ckpt = ta.snapshot_workspace_checkpoint(ws, "audit")
    try:
        marker = json.loads((ckpt / ".ckpt_failed.json").read_text(encoding="utf-8"))
        assert marker == ["pkg/b.py"]
        (ws / "pkg" / "a.py").write_text("A = 2\n", encoding="utf-8")
        (ws / "pkg" / "b.py").write_text("B = 2\n", encoding="utf-8")
        res = ta.restore_workspace_checkpoint(ws, ckpt)
        assert res["ok"] is False
        assert any("incomplete snapshot" in e for e in res["errors"])
        assert res["changed"] == ["pkg/a.py"]
        assert res["deleted"] == []
        assert (ws / "pkg" / "a.py").read_text(encoding="utf-8") == "A = 1\n"
        # The file that failed to snapshot must not be deleted on restore.
        assert (ws / "pkg" / "b.py").read_text(encoding="utf-8") == "B = 2\n"
    finally:
        ta.cleanup_workspace_checkpoint(ckpt)


def test_restore_reports_write_error_and_preserves_root_dotfile(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / ".env").write_text("SECRET = 1\n", encoding="utf-8")
    (ws / "pkg" / "a.py").write_text("A = 1\n", encoding="utf-8")
    ckpt = ta.snapshot_workspace_checkpoint(ws, "audit")
    try:
        assert ".env" in ta._ckpt_walk_files(ws)
        assert "env" not in ta._ckpt_walk_files(ws)
        (ws / ".env").write_text("SECRET = 2\n", encoding="utf-8")
        (ws / "pkg" / "a.py").write_text("A = 2\n", encoding="utf-8")
        res_ok = ta.restore_workspace_checkpoint(ws, ckpt)
        assert res_ok["ok"] is True
        assert (ws / ".env").read_text(encoding="utf-8") == "SECRET = 1\n"
        assert not (ws / "env").exists()
        assert res_ok["changed"] == [".env", "pkg/a.py"]

        (ws / "pkg" / "a.py").write_text("A = 3\n", encoding="utf-8")
        orig_write = Path.write_bytes

        def fail_a(self, data):
            if self.name == "a.py":
                raise OSError("simulated read-only")
            return orig_write(self, data)

        monkeypatch.setattr(Path, "write_bytes", fail_a)
        res_err = ta.restore_workspace_checkpoint(ws, ckpt)
        assert res_err["ok"] is False
        assert any("restore pkg/a.py" in e for e in res_err["errors"])
        assert "pkg/a.py" in res_err["skipped"]
        monkeypatch.setattr(Path, "write_bytes", orig_write)
        assert (ws / "pkg" / "a.py").read_text(encoding="utf-8") == "A = 3\n"
    finally:
        ta.cleanup_workspace_checkpoint(ckpt)


def test_file_scoped_revert_requires_paths_and_normalizes_scope(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "a.py").write_text("A = 1\n", encoding="utf-8")
    (ws / "pkg" / "b.py").write_text("B = 1\n", encoding="utf-8")
    ckpt = ta.snapshot_workspace_checkpoint(ws, "audit")
    try:
        (ws / "pkg" / "a.py").write_text("A = 2\n", encoding="utf-8")
        (ws / "pkg" / "b.py").write_text("B = 2\n", encoding="utf-8")
        ckpts = {"last_good": ckpt}
        bad1 = ta.apply_revert_directive(
            ws, {"to": "last_good", "scope": "files"}, ckpts)
        assert bad1["ok"] is False and "non-empty" in bad1["error"]
        bad2 = ta.apply_revert_directive(
            ws, {"to": "last_good", "scope": "files", "files": []}, ckpts)
        assert bad2["ok"] is False
        bad3 = ta.restore_workspace_checkpoint(ws, ckpt, files_only=[])
        assert bad3["ok"] is False
        # Neither invalid request changed the workspace.
        assert (ws / "pkg" / "a.py").read_text(encoding="utf-8") == "A = 2\n"
        assert (ws / "pkg" / "b.py").read_text(encoding="utf-8") == "B = 2\n"

        ok = ta.restore_workspace_checkpoint(
            ws, ckpt, files_only="./pkg/a.py")
        assert ok["ok"] is True and ok["changed"] == ["pkg/a.py"]
        assert (ws / "pkg" / "a.py").read_text(encoding="utf-8") == "A = 1\n"
        assert (ws / "pkg" / "b.py").read_text(encoding="utf-8") == "B = 2\n"
    finally:
        ta.cleanup_workspace_checkpoint(ckpt)


# ---------------------------------------------------------------------------
# apply_edits path/grammar guards
# ---------------------------------------------------------------------------

def test_strip_dot_slash_and_locked_dot_slash_paths(tmp_path):
    assert ta._strip_dot_slash("./pkg/a.py") == "pkg/a.py"
    assert ta._strip_dot_slash("./.env") == ".env"
    assert ta._strip_dot_slash("/pkg/a.py") == "pkg/a.py"
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "tests" / "test_ls_visible.py").write_text(
        "def test_x():\n    assert True\n", encoding="utf-8")
    (ws / "conftest.py").write_text("", encoding="utf-8")
    (ws / ".harness").mkdir()
    (ws / ".harness" / "integrity.json").write_text("{}", encoding="utf-8")
    (ws / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")

    for bad in ("./tests/test_ls_visible.py", "./conftest.py",
                "./.harness/integrity.json"):
        applied, rejected = ta.apply_edits(
            ws, [{"path": bad, "find": "x", "replace": "y"}], log=False)
        assert applied == [], (bad, rejected)
        assert rejected and rejected[0]["why"] == "evaluator test file is immutable"

    sha = ta.file_sha256(ws / "pkg" / "a.py")
    # stale version check resolves through ./ paths and normalized keys
    applied, rejected = ta.apply_edits(
        ws, [{"path": "./pkg/a.py", "find": "x = 1", "replace": "x = 2"}],
        expected_versions={"pkg/a.py": "deadbeef"}, log=False)
    assert applied == [] and "stale edit" in rejected[0]["why"]
    applied, rejected = ta.apply_edits(
        ws, [{"path": "pkg/a.py", "find": "x = 1", "replace": "x = 2"}],
        expected_versions={"./pkg/a.py": sha}, log=False)
    assert applied and rejected == []
    sha2 = ta.file_sha256(ws / "pkg" / "a.py")
    applied, rejected = ta.apply_edits(
        ws, [{"path": "./pkg/a.py", "find": "x = 2", "replace": "x = 3"}],
        expected_versions={"./pkg/a.py": sha2},
        forbid_find_paths={"pkg/a.py"}, log=False)
    assert applied == [] and "find/replace disabled" in rejected[0]["why"]
    applied, rejected = ta.apply_edits(
        ws, [{"path": "./pkg/a.py", "find": "x = 2", "replace": "x = 5"}],
        log=False)
    assert rejected == []
    assert [x.replace("\\", "/") for x in applied] == ["pkg/a.py"]
    assert (ws / "pkg" / "a.py").read_text(encoding="utf-8") == "x = 5\n"


def test_whole_file_find_rejection_and_tokens():
    assert ta._whole_file_content({"whole_file": "false"}) == (False, None)
    assert ta._whole_file_content({"whole_file": "0"}) == (False, None)
    assert ta._whole_file_content({"whole_file": "no"}) == (False, None)
    assert ta._whole_file_content(
        {"whole_file": "true", "replace": "x = 2\n"}) == (True, "x = 2\n")
    assert ta._whole_file_content(
        {"whole_file": "1", "replace": "x = 2\n"}) == (True, "x = 2\n")


def test_apply_edits_whole_file_with_find_is_rejected(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    p = ws / "pkg" / "a.py"
    p.write_text("x = 1\n", encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/a.py", "whole_file": True,
        "find": "x = 1", "replace": "x = 2\n"}], log=False)
    assert applied == [] and rejected
    assert "cannot be combined with find/replace" in rejected[0]["why"]
    assert p.read_text(encoding="utf-8") == "x = 1\n"
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/a.py", "whole_file": "true",
        "replace": "x = 3\n"}], log=False)
    assert applied and rejected == []
    assert p.read_text(encoding="utf-8") == "x = 3\n"


def test_fuzzy_replace_rejects_multiline_whitespace_drift(tmp_path):
    assert ta._fuzzy_replace("a  =  1\nb = 2\n", "a = 1\nb = 2", "x") == (None, 0)
    assert ta._fuzzy_replace("x  =  1\n", "x = 1", "y") == ("y\n", 1)
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    p = ws / "pkg" / "m.py"
    p.write_text("def f():\n    return 1\n", encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/m.py", "find": "def f():\n  return 1",
        "replace": "def f():\n    return 2\n"}], log=False)
    assert applied == [] and rejected
    assert "find occurs 0x (fuzzy)" in rejected[0]["why"]
    assert p.read_text(encoding="utf-8") == "def f():\n    return 1\n"


def test_tail_recovery_preserves_trailing_newline(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    p = ws / "pkg" / "m.py"
    src = ('@dataclass\nclass Foo:\n    """Foo doc."""\n    x: int = 1\n')
    p.write_text(src, encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/m.py", "find": src,
        "replace": "class Bar:\n    pass\n@dataclass"}], log=False)
    assert applied and rejected == [], rejected
    text = p.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert '"""Foo doc."""' in text and "x: int = 1" in text
    compile(text, "m.py", "exec")


def test_structured_class_guards_and_missing_file_class_wrap(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    p = ws / "pkg" / "m.py"
    p.write_text(
        "class Box:\n"
        "    def value(self):\n"
        "        return 1\n", encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/m.py", "symbol": "Box",
        "replace": "class Other:\n    def value(self):\n        return 2\n",
    }], log=False)
    assert applied == [] and "cannot rename" in rejected[0]["why"]
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/m.py", "symbol": "Box",
        "replace": "def value(self):\n    return 2\n",
    }], log=False)
    assert applied == [] and "must keep a class definition" in rejected[0]["why"]
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/m.py", "symbol": "Box",
        "replace": "class Box:\n    pass\n",
    }], log=False)
    assert applied == [] and "remove all" in rejected[0]["why"]
    assert "return 1" in p.read_text(encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/m.py", "symbol": "Box",
        "replace": "class Box:\n    def value(self):\n        return 2\n",
    }], log=False)
    assert applied and rejected == []
    assert "return 2" in p.read_text(encoding="utf-8")

    newp = ws / "pkg" / "new.py"
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/new.py", "class": "Widget",
        "new_method": "def run(self):\n    return 1\n", "create": True,
    }], log=False)
    assert applied and rejected == []
    text = newp.read_text(encoding="utf-8")
    assert text == "class Widget:\n    def run(self):\n        return 1\n"
    compile(text, "new.py", "exec")


def test_ast_preflight_flags_duplicate_top_level_assignment(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    p = ws / "pkg" / "base.py"
    p.write_text(
        "FALLBACK = frozenset({'a'})\n"
        "DATASET_SOURCES: frozenset[str] = FALLBACK\n"
        "\n"
        "SOURCE_PRIOR: dict[str, float] = {'a': 1.0}\n"
        "DATASET_SOURCES: frozenset[str] = frozenset()\n",
        encoding="utf-8")
    res = ta.ast_contract_preflight(
        ws, None, None, applied=["pkg/base.py"], run_mypy=False)
    assert res["ok"] is False
    assert any("duplicate top-level assignment DATASET_SOURCES" in e
               for e in res["errors"]), res["errors"]
    assert ta._dup_top_assignments("A, B = 1, 2\nA = 3\n") == [("A", 1, 2)]
    assert ta._dup_top_assignments(
        "if FLAG:\n    X = 1\nelse:\n    X = 2\n"
        "class C:\n    Y = 1\n    Y = 2\n"
        "def f():\n    Z = 1\n    Z = 2\n"
        "OK = 1\n") == []
    clean = ta.ast_contract_preflight(
        ws, None, None, applied=[], run_mypy=False)
    assert clean["errors"] == []


def test_fix_bad_import_names_renames_and_drops_unused(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "registry.py").write_text(
        "class SourceSpec:\n    pass\n"
        "SOURCE_REGISTRY = {}\n"
        "def register_source(name, kind, capabilities=()):\n    pass\n"
        "def sources_by_kind(kind):\n    return ()\n", encoding="utf-8")
    (pkg / "base.py").write_text(
        "class BaseHttpAdapter:\n    pass\n"
        "class SourceAdapter:\n    pass\n"
        "class SourceError(RuntimeError):\n    pass\n"
        "class FetchResult:\n    pass\n"
        "class ResearchRecord:\n    pass\n"
        "def cached_status_is_success(status):\n    return True\n",
        encoding="utf-8")
    web = pkg / "websearch.py"
    web.write_text(
        "from .base import BaseHttpAdapter\n"
        "from .registry import register_source, register_adapter\n"
        "class WebSearchAdapter(BaseHttpAdapter):\n"
        "    pass\n", encoding="utf-8")
    wiki = pkg / "wikipedia.py"
    wiki.write_text(
        "from .base import (\n"
        "    ResearchAdapter,\n"
        "    FetchResult,\n"
        "    ResearchRecord,\n"
        "    ResearchError,\n"
        "    cached_status_is_success,\n"
        "    raise_if_exists,\n"
        ")\n"
        "from .registry import register_source\n"
        "from .base import SourceError\n"
        "class WikipediaAdapter(ResearchAdapter):\n"
        "    pass\n", encoding="utf-8")
    catalog = pkg / "catalog.py"
    catalog.write_text(
        "from .base import ResearchRecord\nVALUE = 1\n", encoding="utf-8")
    fixed = ta.fix_bad_import_names(ws)
    assert sorted(f["path"] for f in fixed) == [
        "pkg/websearch.py", "pkg/wikipedia.py"]
    web_txt = web.read_text(encoding="utf-8")
    wiki_txt = wiki.read_text(encoding="utf-8")
    assert "from .registry import register_source\n" in web_txt
    assert "register_adapter" not in web_txt
    # Ambiguous role-matching bases must not be guessed by name convention.
    assert "class WikipediaAdapter(ResearchAdapter):" in wiki_txt
    assert "class WikipediaAdapter(BaseHttpAdapter):" not in wiki_txt
    assert "ResearchError" not in wiki_txt and "raise_if_exists" not in wiki_txt
    assert "    FetchResult,\n    ResearchRecord,\n" in wiki_txt
    assert "cached_status_is_success" in wiki_txt
    compile(web_txt, "websearch.py", "exec")
    compile(wiki_txt, "wikipedia.py", "exec")
    assert catalog.read_text(encoding="utf-8") == (
        "from .base import ResearchRecord\nVALUE = 1\n")
    # Idempotent once all faulty imports are repaired.
    assert ta.fix_bad_import_names(ws) == []


def test_run_gate_bad_import_deterministic_fix(tmp_path, monkeypatch):
    ws, task = thr._run_ws(tmp_path, value=3)
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "registry.py").write_text(
        "def register_source(name, kind, capabilities=()):\n"
        "    return lambda cls: cls\n", encoding="utf-8")
    consumer = pkg / "consumer.py"
    consumer.write_text(
        "from .registry import register_source, register_adapter\n"
        "class Consumer:\n    pass\n", encoding="utf-8")
    gate_calls = []

    def gate(w):
        text = (Path(w) / "pkg" / "consumer.py").read_text(encoding="utf-8")
        gate_calls.append(text)
        if "register_adapter" in text:
            return {"exit": 1, "s": 0.01,
                    "tail": ["E ImportError: cannot import name "
                             "'register_adapter' from 'pkg.registry'"],
                    "last": "ImportError"}
        return {"exit": 0, "s": 0.01, "tail": ["1 passed"],
                "last": "1 passed"}

    script = thr._PostScript(mode="fixed")
    thr._setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                       repair_attempts=1)
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    rt = thr._FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = _run_phase(out)
    assert rec["gate"]["exit"] == 0, rec
    assert rec["unresolved"] is False
    assert len(gate_calls) >= 2
    text = consumer.read_text(encoding="utf-8")
    assert "register_adapter" not in text
    assert "from .registry import register_source\n" in text


def test_apply_edits_coerces_internal_dotdot_to_existing_file(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    val = ws / "whack26" / "value.py"
    val.write_text("VALUE = 0\n", encoding="utf-8")
    # dir/../file (a common model typo) coerces to the existing dir/file.
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/../value.py",
        "find": "VALUE = 0", "replace": "VALUE = 1"}])
    assert [p.replace("\\", "/") for p in applied] == ["whack26/value.py"]
    assert rejected == []
    assert val.read_text(encoding="utf-8") == "VALUE = 1\n"
    # Escapes and nonexistent coerced targets remain rejected as bad paths.
    applied2, rejected2 = ta.apply_edits(ws, [
        {"path": "../escape.py", "whole_file": True, "content": "X = 1\n"},
        {"path": "whack26/missing/../value.py",
         "find": "VALUE = 1", "replace": "VALUE = 9"},
    ])
    assert applied2 == []
    assert [r["why"] for r in rejected2] == ["bad path", "bad path"]
    assert val.read_text(encoding="utf-8") == "VALUE = 1\n"
    # Creation edits may target a path that does not exist yet.
    applied3, rejected3 = ta.apply_edits(ws, [{
        "path": "whack26/sub/../newfile.py",
        "whole_file": True, "content": "X = 1\n"}])
    assert [p.replace("\\", "/") for p in applied3] == [
        "whack26/sub/newfile.py"]
    assert rejected3 == []
    assert (ws / "whack26" / "sub" / "newfile.py").read_text(
        encoding="utf-8") == "X = 1\n"


_CACHE_BASE = '''"""Minimal cache fixture."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_cache (
  cache_key TEXT PRIMARY KEY,
  dataset_id TEXT NOT NULL,
  source TEXT NOT NULL,
  query TEXT NOT NULL,
  fetched_at TEXT NOT NULL,
  ttl_seconds INTEGER NOT NULL,
  status INTEGER NOT NULL,
  body TEXT NOT NULL,
  headers_json TEXT
);
CREATE INDEX IF NOT EXISTS api_cache_schema_key ON api_cache(schema, cache_key);
"""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class CachedResponse:
    key: str
    dataset_id: str
    source: str
    query: str
    fetched_at: str
    ttl_seconds: int
    status: int
    body: str
    headers: dict[str, str]
    stale: bool = False


class ResearchCache:
    def __init__(self, path, *, offline=False, refresh=False, now=_utc_now):
        self.path = Path(path)
        self.offline = offline
        self.refresh = refresh
        self._now = now
        self._connection = sqlite3.connect(str(path))
        self._connection.row_factory = sqlite3.Row
        self._connection.executescript(_SCHEMA)
        self._connection.commit()

    def close(self):
        self._connection.close()

    def get(self, key):
        row = self._connection.execute(
            "SELECT * FROM api_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        return CachedResponse(
            row["cache_key"], row["dataset_id"], row["source"], row["query"],
            row["fetched_at"], int(row["ttl_seconds"]), int(row["status"]),
            row["body"], json.loads(row["headers_json"] or "{}"))

    def put(self, key, *, dataset_id, source, query, status, body,
            ttl_seconds, headers=None, fetched_at=None):
        ts = fetched_at or "2020-01-01T00:00:00Z"
        self._connection.execute(
            "INSERT INTO api_cache (cache_key, dataset_id, source, query, "
            "fetched_at, ttl_seconds, status, body, headers_json) "
            "VALUES (?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(cache_key) DO UPDATE SET body=excluded.body",
            (key, dataset_id, source, query, ts, int(ttl_seconds), int(status),
             body, json.dumps(dict(headers or {}))))
        self._connection.commit()
'''


_MINI_REGISTRY_SRC = '''"""Source registry."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

KINDS = ("paper", "dataset", "web", "meta")
SOURCE_REGISTRY: dict = {}


@dataclass(frozen=True)
class SourceSpec:
    name: str
    kind: str
    capabilities: frozenset[str] = frozenset()


def register_source(name, kind, capabilities=()):
    if kind not in KINDS:
        raise ValueError("unknown kind")
    if name in SOURCE_REGISTRY:
        raise ValueError("duplicate")
    def deco(cls):
        SOURCE_REGISTRY[name] = SourceSpec(name, kind, frozenset(capabilities))
        return cls
    return deco


def sources_by_kind(kind: str) -> tuple[str, ...]:
    return tuple(sorted(n for n, s in SOURCE_REGISTRY.items() if s.kind == kind))


def source_catalog() -> dict[str, str]:
    return {n: s.kind for n, s in SOURCE_REGISTRY.items()}
'''


def test_run_repair_multiple_find0_same_file_single_retry_no_abort(
        tmp_path, monkeypatch):
    class _MultiFind0(thr._PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.primary = 0
            self.retry = 0

        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if ("THE PHASE TESTS FAILED:" in prompt
                    or "REPAIR STRATEGY:" in prompt):
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                if "Your previous reply was rejected because:" in prompt:
                    self.retry += 1
                    return self._ok({"edits": [
                        {"path": "whack26/other.py",
                         "find": "NOPE_ONE", "replace": "OTHER = 1"},
                        {"path": "whack26/other.py",
                         "find": "NOPE_TWO", "replace": "OTHER = 2"},
                    ]})
                self.primary += 1
                if self.primary == 1:
                    # Primary rejection is missing_symbol (not find0); the
                    # retry reply then has two find0 edits in one batch.
                    return self._ok({"edits": [{
                        "path": "whack26/other.py",
                        "symbol": "Other.nope", "replace": "OTHER = 1"}]})
                return self._ok({"edits": [{
                    "path": "whack26/value.py",
                    "find": "VALUE = 1", "replace": "VALUE = 3"}]})
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

    script = _MultiFind0()
    thr._setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                       repair_attempts=3)
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = thr._run_ws(tmp_path)
    (ws / "whack26" / "other.py").write_text("OTHER = 0\n", encoding="utf-8")
    task["phases"][0]["files"] = ["whack26/value.py", "whack26/other.py"]
    rt = thr._FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = thr._value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = _run_phase(out)
    assert rec["gate"]["exit"] == 0, rec
    assert rec["unresolved"] is False
    assert not rec.get("repair_aborted")
    assert script.primary == 2
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 3"


_LS2_PIPELINE = '''"""Pipeline result fixture."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ResearchResult:
    records: list[Any] = field(default_factory=list)
    limited_mode: bool = False
    cache: dict[str, float | int] = field(default_factory=dict)


def run_pipeline(limited: bool = False) -> ResearchResult:
    return ResearchResult(
        records=[],
        limited=limited,
        cache={},
        retry_counts={"openalex": 1},
    )
'''


def test_ast_preflight_flags_duplicate_class_definition(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    rel = "pkg/split.py"
    (ws / rel).write_text(
        "class Adapter:\n"
        "    def __init__(self):\n"
        "        pass\n\n"
        "@decorate\n"
        "class Adapter:\n"
        "    def fetch(self):\n"
        "        return 1\n", encoding="utf-8")
    pf = ta.ast_contract_preflight(ws, None, applied=[rel])
    assert pf["ok"] is False
    assert any("duplicate def class Adapter" in e for e in pf["errors"])


def test_fix_duplicate_top_assignments_removes_earlier_duplicates(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    p = pkg / "mod.py"
    p.write_text(
        "from __future__ import annotations\n\n"
        "API = 'https://example.test'\n"
        "PATHS = ('a', 'b')\n"
        "def helper():\n"
        "    return API\n\n"
        "API = 'https://example.test'\n"
        "PATHS = ('a', 'b')\n\n"
        "__all__ = ['Thing']\n"
        "class Thing:\n"
        "    pass\n"
        "__all__ = ['Thing']\n",
        encoding="utf-8")
    # tests directory files must never be touched
    tests = ws / "tests"
    tests.mkdir()
    (tests / "test_x.py").write_text("X = 1\nX = 1\n", encoding="utf-8")
    fixed = ta.fix_duplicate_top_assignments(ws)
    assert {f["path"] for f in fixed} == {"pkg/mod.py"}
    assert set(fixed[0]["names"]) == {"API", "PATHS", "__all__"}
    txt = p.read_text(encoding="utf-8")
    compile(txt, "mod.py", "exec")
    assert txt.count("API =") == 1
    assert txt.count("PATHS =") == 1
    assert txt.count("__all__ =") == 1
    assert "def helper" in txt and "class Thing" in txt
    assert (tests / "test_x.py").read_text(encoding="utf-8") == "X = 1\nX = 1\n"
    assert ta.fix_duplicate_top_assignments(ws) == []
    import importlib
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.syspath_prepend(str(ws))
        for mod in list(sys.modules):
            if mod == "pkg" or mod.startswith("pkg."):
                monkeypatch.delitem(sys.modules, mod, raising=False)
        mod = importlib.import_module("pkg.mod")
        assert mod.API == "https://example.test"
        assert mod.PATHS == ("a", "b")
        assert mod.__all__ == ["Thing"]
        assert mod.helper() == "https://example.test"
    finally:
        monkeypatch.undo()


def test_fix_duplicate_top_assignments_handles_annotated_and_tuple_targets(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    p = pkg / "mod.py"
    p.write_text(
        "A: int = 1\nB: str = 'x'\nA: int = 1\nB: str = 'x'\n"
        "C, D = 1, 2\nC, D = 1, 2\n",
        encoding="utf-8")
    fixed = ta.fix_duplicate_top_assignments(ws)
    assert fixed and fixed[0]["path"] == "pkg/mod.py"
    txt = p.read_text(encoding="utf-8")
    compile(txt, "mod.py", "exec")
    assert txt == "A: int = 1\nB: str = 'x'\nC, D = 1, 2\n"


def test_apply_gate_deterministic_fixes_runs_duplicate_assignment_fixer(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    p = pkg / "mod.py"
    p.write_text("URL = 'u'\nURL = 'u'\n", encoding="utf-8")
    g = {"exit": 2,
         "tail": ["pkg/mod.py: duplicate top-level assignment URL at lines "
                  "1 and 2; remove the stale definition"]}
    fixed = ta.apply_gate_deterministic_fixes(ws, g, phase=2, task=None)
    assert any(f.get("kind") == "duplicate_top_assignments" for f in fixed)
    assert p.read_text(encoding="utf-8") == "URL = 'u'\n"


def test_merge_branch_conflict_when_main_deleted_modified_file(tmp_path):
    main = tmp_path / "main"
    (main / "pkg").mkdir(parents=True)
    (main / "pkg" / "a.py").write_text("a = 1\n", encoding="utf-8")
    snap = ta.branch_snapshot(main)
    branch = tmp_path / "branch"
    (branch / "pkg").mkdir(parents=True)
    (branch / "pkg" / "a.py").write_text("a = 2\n", encoding="utf-8")
    (main / "pkg" / "a.py").unlink()
    res = ta.merge_branch_changes(branch, main, snap)
    assert [c["path"] for c in res["conflicts"]] == ["pkg/a.py"]
    assert res["conflicts"][0]["main_hash"] is None
    assert res["copied"] == [] and res["deleted"] == []
    assert not (main / "pkg" / "a.py").exists()


# ---------------------------------------------------------------------------
# final repair guard / static fixers
# ---------------------------------------------------------------------------

def test_public_header_changes_detects_signature_and_class_base_changes():
    old = "class Box(Base):\n    def run(self, a: int) -> int:\n        return a\n"
    same = old
    changed_sig = "class Box(Base):\n    def run(self, a: str) -> int:\n        return a\n"
    changed_base = "class Box(Other):\n    def run(self, a: int) -> int:\n        return a\n"
    assert ta._public_header_changes(old, same) == []
    assert ta._public_header_changes(old, changed_sig) == ["Box.run"]
    assert ta._public_header_changes(old, changed_base) == ["Box"]


def test_line_range_batch_edits_track_prior_line_shift(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    p = ws / "pkg" / "m.py"
    p.write_text(
        "X = 1\n"
        "Y = 2\n"
        "Z = 3\n"
        "def f() -> int:\n"
        "    return 1\n", encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [
        {"path": "pkg/m.py", "line_start": 2, "line_end": 2,
         "replace": "Y = 2\nW = 3"},
        {"path": "pkg/m.py", "line_start": 5, "line_end": 5,
         "replace": "    return 2\n"},
    ], log=False)
    assert rejected == [] and len(applied) == 2, rejected
    text = p.read_text(encoding="utf-8")
    assert text == (
        "X = 1\n"
        "Y = 2\n"
        "W = 3\n"
        "Z = 3\n"
        "def f() -> int:\n"
        "    return 2\n"), text
    compile(text, "m.py", "exec")


def test_repair_once_header_only_and_dot_slash_lost_symbol_guards(
        tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    p = ws / "pkg" / "value.py"
    p.write_text(
        "VALUE = 0\n\n"
        "def keep(a: int) -> int:\n"
        "    return a\n", encoding="utf-8")
    task = {"spec": ["Set VALUE to 3"], "required_files": ["pkg/value.py"]}
    rt = ta.SharedRuntime(npar=1, log=tmp_path / "unused")

    def fake_chat(ws_arg, port, system, msg, n_predict, **kw):
        return {"content": json.dumps({"edits": [{
            "path": "./pkg/value.py",
            "find": "def keep(a: int) -> int:",
            "replace": "def keep(a: str) -> int:",
        }]}), "timings": {}}

    monkeypatch.setattr(ta, "chat_with_reads", fake_chat)
    out = ta.repair_once(ws, task, tmp_path / "run", "HINT", runtime=rt)
    assert out["applied"] == []
    assert any("changed existing public signature" in str(r.get("why"))
               for r in out["rejected"])
    assert "def keep(a: int) -> int:" in p.read_text(encoding="utf-8")

    # lost-symbol guard also resolves ./ edit paths against pre-edit source
    def fake_lost(ws_arg, port, system, msg, n_predict, **kw):
        return {"content": json.dumps({"edits": [{
            "path": "./pkg/value.py", "whole_file": True,
            "content": "VALUE = 3\n",
        }]}), "timings": {}}

    monkeypatch.setattr(ta, "chat_with_reads", fake_lost)
    out2 = ta.repair_once(ws, task, tmp_path / "run2", "HINT", runtime=rt)
    assert out2["applied"] == []
    assert any("lost existing symbol" in str(r.get("why"))
               for r in out2["rejected"])
    assert "def keep" in p.read_text(encoding="utf-8")


def test_static_fixers_invoke_before_write_hook(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26" / "research").mkdir(parents=True)
    (ws / "whack26" / "research" / "helpers.py").write_text(
        "def register(cls):\n    return cls\n", encoding="utf-8")
    other = ws / "whack26" / "research" / "other.py"
    other.write_text("@register\nclass Thing:\n    pass\nOTHER = 0\n",
                     encoding="utf-8")
    seen = []
    fixed = ta.fix_decorator_imports_static(
        ws, ["whack26/research/other.py"],
        on_before_write=lambda: seen.append(other.read_text(encoding="utf-8")))
    assert fixed and "from .helpers import register" in other.read_text(encoding="utf-8")
    assert seen and "from .helpers import register" not in seen[0]

    (ws / "whack26" / "research" / "registry.py").write_text(
        "X = 1\n", encoding="utf-8")
    foo = ws / "whack26" / "research" / "foo.py"
    foo.write_text("from research.registry import X\n", encoding="utf-8")
    seen2 = []
    fixed2 = ta.fix_wrong_sibling_package_imports(
        ws, ["whack26/research/foo.py"],
        on_before_write=lambda: seen2.append(foo.read_text(encoding="utf-8")))
    assert fixed2 and "from .registry import X" in foo.read_text(encoding="utf-8")
    assert seen2 and "from research.registry import X" in seen2[0]


# ---------------------------------------------------------------------------
# run() integration regressions (fake runtime, no model server)
# ---------------------------------------------------------------------------

def _run_phase(out):
    return out["phases"][0]


def test_run_initial_rollback_covers_edit_outside_phase_files(
        tmp_path, monkeypatch):
    class _ExtraEdit(thr._PostScript):
        def _act(self, prompt):
            if not self.act_done:
                self.act_done = True
                return {"edits": [
                    {"path": "whack26/value.py",
                     "find": "VALUE = 0", "replace": "VALUE = 1"},
                    {"path": "whack26/helper.py",
                     "find": "HELPER = 0",
                     "replace": "HELPER = missing_name"},
                ]}
            return {"edits": []}

    script = _ExtraEdit(mode="fixed")
    thr._setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                       repair_attempts=2)
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = thr._run_ws(tmp_path)
    helper = ws / "whack26" / "helper.py"
    helper.write_text("HELPER = 0\n", encoding="utf-8")
    task["extra_context"] = ["whack26/helper.py"]
    rt = thr._FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = thr._value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = _run_phase(out)
    assert rec["gate"]["exit"] == 0, rec
    assert rec["auto_reverts"], rec
    assert rec["auto_reverts"][0]["targeted_files"] == ["whack26/helper.py"]
    assert helper.read_text(encoding="utf-8").strip() == "HELPER = 0"
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 3"


def test_run_static_fixer_before_coverage_counts_fixed_files(
        tmp_path, monkeypatch):
    class _Script(thr._PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.coverage_prompts = 0

        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if "Split the task into 3-5 ordered phases" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                return self._ok({"phases": [{
                    "id": 1, "goal": "set value",
                    "files": ["whack26/value.py",
                              "whack26/research/other.py"],
                    "depends_on": []}], "invariants": ["x"]})
            if "INCOMPLETE PHASE" in prompt:
                self.coverage_prompts += 1
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

    script = _Script()
    thr._setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                       repair_attempts=2)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = thr._run_ws(tmp_path)
    (ws / "whack26" / "research").mkdir(parents=True)
    (ws / "whack26" / "research" / "helpers.py").write_text(
        "def register(cls):\n    return cls\n", encoding="utf-8")
    other = ws / "whack26" / "research" / "other.py"
    other.write_text("@register\nclass Thing:\n    pass\nOTHER = 0\n",
                     encoding="utf-8")
    task["phases"][0]["files"] = [
        "whack26/value.py", "whack26/research/other.py"]
    rt = thr._FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = thr._value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = _run_phase(out)
    assert rec["gate"]["exit"] == 0, rec
    assert script.coverage_prompts == 0, script.coverage_prompts
    assert "from .helpers import register" in other.read_text(encoding="utf-8")
    assert any(str(x).replace("\\", "/").endswith("whack26/research/other.py")
               for x in rec["applied"])


def test_run_find0_on_new_file_still_gets_corrected_retry(tmp_path, monkeypatch):
    class _TwoFiles(thr._PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.repair_primary = 0
            self.repair_retry = 0

        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if ("THE PHASE TESTS FAILED:" in prompt
                    or "REPAIR STRATEGY:" in prompt):
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                if "Your previous reply was rejected because:" in prompt:
                    self.repair_retry += 1
                    if self.repair_retry == 1:
                        return self._ok({"edits": [{
                            "path": "whack26/value.py",
                            "find": "VALUE = 1", "replace": "VALUE = 2"}]})
                    return self._ok({"edits": [{
                        "path": "whack26/value.py",
                        "find": "VALUE = 2", "replace": "VALUE = 3"}]})
                self.repair_primary += 1
                if self.repair_primary == 1:
                    return self._ok({"edits": [{
                        "path": "whack26/other.py",
                        "find": "NO_SUCH_ANCHOR", "replace": "OTHER = 1"}]})
                return self._ok({"edits": [{
                    "path": "whack26/value.py",
                    "find": "NO_SUCH_ANCHOR", "replace": "VALUE = 9"}]})
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

    script = _TwoFiles()
    thr._setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                       repair_attempts=3)
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = thr._run_ws(tmp_path)
    (ws / "whack26" / "other.py").write_text("OTHER = 0\n", encoding="utf-8")
    task["phases"][0]["files"] = ["whack26/value.py", "whack26/other.py"]
    rt = thr._FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = thr._value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = _run_phase(out)
    assert rec["gate"]["exit"] == 0, rec
    assert rec["unresolved"] is False
    assert script.repair_primary == 2 and script.repair_retry == 2
    assert not rec.get("repair_aborted")
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 3"


def test_run_find0_primary_rejection_always_gets_corrected_retry(
        tmp_path, monkeypatch):
    class _RetryAfterFind0(thr._PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.primary = 0
            self.retry = 0

        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if ("THE PHASE TESTS FAILED:" in prompt
                    or "REPAIR STRATEGY:" in prompt):
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                if "Your previous reply was rejected because:" in prompt:
                    self.retry += 1
                    if self.retry == 1:
                        return self._ok({"edits": [{
                            "path": "whack26/value.py",
                            "find": "VALUE = 1", "replace": "VALUE = 2"}]})
                    return self._ok({"edits": [{
                        "path": "whack26/value.py",
                        "find": "VALUE = 2", "replace": "VALUE = 3"}]})
                self.primary += 1
                return self._ok({"edits": [{
                    "path": "whack26/value.py",
                    "find": f"MISSING_{self.primary}", "replace": "VALUE = 9"}]})
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

    script = _RetryAfterFind0()
    thr._setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                       repair_attempts=3)
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = thr._run_ws(tmp_path)
    rt = thr._FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = thr._value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = _run_phase(out)
    assert rec["gate"]["exit"] == 0, rec
    assert script.primary == 2 and script.retry == 2
    assert not rec.get("repair_aborted")
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 3"


def test_run_repair_prompt_includes_oracle_missing_module_sources(
        tmp_path, monkeypatch):
    import oracle as _oracle_mod
    ws, task = thr._run_ws(tmp_path, value=3)
    names = []
    (ws / "whack26" / "research").mkdir(parents=True)
    for i in range(1, 11):
        nm = f"src{i}"
        names.append(nm)
        (ws / "whack26" / "research" / f"{nm}.py").write_text(
            f"class Adapter{i}:\n    name = \"{nm}\"\n", encoding="utf-8")
    rel_file = tmp_path / "relations.py"
    rel_file.write_text("def relation_unregistered():\n    pass\n",
                        encoding="utf-8")
    failing = {
        "ok": False, "passed": [], "invariant_failures": [],
        "pending_deltas": [], "delta_failures": [{
            "id": "relation_every_adapter_registers_itself",
            "status": "fail",
            "evidence": f"unregistered sources: {names}",
        }],
    }
    monkeypatch.setattr(_oracle_mod, "evaluate",
                        lambda *a, **kw: {"verdict": failing})

    class _Script(thr._PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.repair_prompts = []

        def _repair(self, prompt):
            self.repair_prompts.append(prompt)
            return {"edits": []}

    script = _Script()
    thr._setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                       repair_attempts=1)
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    rt = thr._FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = thr._value_gate()
    try:
        ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate,
               oracle={"file": str(rel_file), "gate": None,
                       "classification": None}, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert script.repair_prompts
    prompt = script.repair_prompts[0]
    for nm in names:
        assert f"===== CURRENT whack26/research/{nm}.py" in prompt, nm
    assert 'name = "src10"' in prompt


def test_run_cached_agent_test_failure_triggers_repair_with_hint(
        tmp_path, monkeypatch):
    monkeypatch.setattr(ta, "PY_GATE", Path(sys.executable))

    class _Script(thr._PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.repair_hints = []

        def _repair(self, prompt):
            self.repair_hints.append(prompt)
            return {"edits": [{
                "path": "whack26/value.py",
                "find": "VALUE = 3", "replace": "VALUE = 4"}]}

    script = _Script()
    thr._setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                       repair_attempts=2)
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = thr._run_ws(tmp_path, value=3)
    cached_test = ws / "tests" / "test_agent_phase1.py"
    cached_test.write_text(
        "from pathlib import Path\n\n"
        "def test_agent_value():\n"
        "    src = (Path(__file__).resolve().parents[1] / 'whack26' / "
        "'value.py').read_text(encoding='utf-8')\n"
        "    assert 'VALUE = 4' in src\n", encoding="utf-8")
    rt = thr._FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = thr._value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = _run_phase(out)
    assert rec["gate"]["exit"] == 0, rec
    assert script.repair_hints, rec
    assert any("CACHED AGENT TESTS FAILED" in p for p in script.repair_hints)
    assert rec["repair_attempts"] == 1
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 4"
    assert cached_test.exists()
