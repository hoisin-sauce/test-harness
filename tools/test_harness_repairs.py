"""CPU tests for the two-agent harness improvements (no GPU/model server)."""
from __future__ import annotations

import http.server
import json
import re
import sys
import threading
import time
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_twoagent as ta  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _cache_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "whack26" / "research").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "whack26" / "research" / "cache.py").write_text(
        "class ResearchCache:\n"
        "    \"\"\"Simple cache.\"\"\"\n"
        "    def __init__(self, path):\n"
        "        \"\"\"Open the cache.\"\"\"\n"
        "        self.path = path\n"
        "    def put(self, key):\n"
        "        \"\"\"Store a key.\"\"\"\n"
        "        return key\n"
        "    def close(self):\n"
        "        \"\"\"Close the cache.\"\"\"\n"
        "        pass\n",
        encoding="utf-8")
    (ws / "tests" / "test_ls3_api.py").write_text(
        "import importlib\n"
        "def test_api():\n"
        "    c = importlib.import_module('whack26.research.cache')\n"
        "    a = c.ResearchCache('x', schema='v1')\n"
        "    a.put('k')\n"
        "    a.invalidate('arxiv')\n",
        encoding="utf-8")
    return ws


def _cache_task() -> dict:
    return {
        "id": "t_cache",
        "spec": [
            "Add a schema namespace inside ResearchCache: the constructor takes schema=... "
            "and get/put apply it.",
            "Add ResearchCache.invalidate(prefix=None) that deletes matching keys only.",
            "Unrelated MysteryThing.missing is not a known task class.",
        ],
        "required_files": ["whack26/research/cache.py"],
        "visible_test_paths": ["tests/test_ls3_api.py"],
        "phase_tests": ["tests/test_ls3_api.py"],
    }


def _run_ws(tmp_path: Path, value: int = 0):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "whack26" / "value.py").write_text(f"VALUE = {value}\n",
                                            encoding="utf-8")
    (ws / "tests" / "test_value.py").write_text(
        "def test_value():\n    assert True\n", encoding="utf-8")
    phases = [
        {"id": 1, "goal": "set value", "files": ["whack26/value.py"]},
        {"id": 2, "goal": "next", "files": ["whack26/value.py"]},
        {"id": 3, "goal": "last", "files": ["whack26/value.py"]},
    ]
    task = {
        "id": "t_run",
        "title": "run test",
        "spec": ["Set VALUE to 3"],
        "required_files": ["whack26/value.py"],
        "visible_test_paths": ["tests/test_value.py"],
        "phase_tests": ["tests/test_value.py"],
        "phases": phases,
        "visible": True,
    }
    return ws, task


class _FakeRuntime:
    def __init__(self, npar: int = 3, port: int = 9997,
                 save_dir: Path | None = None):
        self.port = port
        self.npar = npar
        self.planner = "self"
        self.plan_port = port
        self.pool = ta.SlotPool(list(range(npar)))
        self.parent_slot = None
        self.request_broker = None
        self.plan_proc = None
        self.exec_proc = None
        self.slot_save_dir = save_dir or Path(".")

    def plan_up(self):
        return self.exec_proc

    def plan_down(self):
        return None


class _PostScript:
    """Scripted fake /completion transport for run() tests."""

    def __init__(self, *, mode: str = "progress", prefetch_block: bool = False,
                 self_review=None, act_edits: bool = True):
        self.mode = mode
        self.prefetch_block = prefetch_block
        self.self_review = self_review
        self.act_edits = act_edits
        self.calls: list[dict] = []
        self.act_done = False

    def _ok(self, obj) -> dict:
        return {"content": json.dumps(obj), "tail": json.dumps(obj),
                "reasoning": "",
                "timings": {"prompt_n": 12, "prompt_ms": 20, "predicted_n": 5}}

    def _act(self, prompt: str) -> dict:
        if not self.act_edits:
            return {"edits": []}
        if not self.act_done:
            self.act_done = True
            return {"edits": [{"path": "whack26/value.py",
                               "find": "VALUE = 0", "replace": "VALUE = 1"}]}
        return {"edits": []}

    def _repair(self, prompt: str) -> dict:
        vals = re.findall(r"VALUE = (\d+)", prompt)
        cur = int(vals[-1]) if vals else 1
        alt = "ALTERNATIVE STRATEGY" in prompt
        if self.mode == "fixed":
            new = 3
        elif self.mode == "progress":
            new = min(cur + 1, 3) if alt else (2 if cur < 2 else cur)
        else:
            new = cur
        return {"edits": [{"path": "whack26/value.py",
                           "find": f"VALUE = {cur}",
                           "replace": f"VALUE = {new}"}]}

    def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                 slot=None, cancel=None):
        self.calls.append({"port": port, "prompt": prompt,
                           "n_predict": n_predict, "slot": slot})
        if n_predict == 0 and "REPAIR STRATEGY:" in prompt:
            if self.prefetch_block:
                if cancel is not None and cancel.wait(3.0):
                    raise ta.RequestCancelled("cancelled")
            return {"content": "", "tail": "", "reasoning": "",
                    "timings": {"prompt_n": 100, "prompt_ms": 100}}
        if "SURVEY: what do you need to know?" in prompt:
            return self._ok({"unknowns": []})
        if "Split the task into 3-5 ordered phases" in prompt:
            return self._ok({"phases": [
                {"id": 1, "goal": "set value",
                 "files": ["whack26/value.py"], "depends_on": []},
                {"id": 2, "goal": "next",
                 "files": ["whack26/value.py"], "depends_on": [1]},
                {"id": 3, "goal": "last",
                 "files": ["whack26/value.py"], "depends_on": [2]},
            ], "invariants": ["x"]})
        if "EXECUTOR QUESTIONS:" in prompt:
            return self._ok({"directives": ["set value"]})
        if "Write regression tests for what PHASE" in prompt:
            return self._ok({"edits": []})
        if "SELF-REVIEW:" in prompt:
            return self._ok(self.self_review or {"ok": True})
        if "THE PHASE TESTS FAILED:" in prompt:
            return self._ok(self._repair(prompt))
        if "DIRECTIVES:" in prompt:
            return self._ok(self._act(prompt))
        return self._ok({})


def _value_gate(state: dict | None = None):
    state = state if state is not None else {"calls": []}

    def gate(w):
        state["calls"].append(str(w))
        try:
            src = (Path(w) / "whack26" / "value.py").read_text(encoding="utf-8")
        except OSError:
            return {"exit": 1, "s": 0.01, "tail": ["E missing file"],
                    "last": "missing file"}
        m = re.search(r"VALUE\s*=\s*(\d+)", src)
        val = int(m.group(1)) if m else -1
        if val >= 3:
            return {"exit": 0, "s": 0.01, "tail": ["1 passed"],
                    "last": "1 passed"}
        return {"exit": 1, "s": 0.01,
                "tail": [f"E assert VALUE == 3",
                         f"FAILED tests/test_value.py::test_value - CURRENT_VALUE={val}"],
                "last": "failed"}
    return gate, state


def _pass_gate(w):
    return {"exit": 0, "s": 0.01, "tail": ["1 passed"], "last": "1 passed"}


def _setup_run_env(monkeypatch, tmp_path: Path, script: _PostScript,
                   prefetch: str = "0", repair_attempts: int = 3,
                   self_review: bool = False, deadline: str | None = None):
    monkeypatch.setenv("HARNESS_PLANNER_THINKING", "0")
    monkeypatch.setenv("HARNESS_MUTATION", "0")
    monkeypatch.setenv("HARNESS_SKELETON", "0")
    monkeypatch.setenv("HARNESS_REPAIR_PREFETCH", prefetch)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "1")
    monkeypatch.setenv("HARNESS_REPAIR_ATTEMPTS", str(repair_attempts))
    monkeypatch.setenv("HARNESS_PREFETCH_WAIT_S", "5")
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "1")
    if self_review:
        monkeypatch.setenv("HARNESS_SELF_REVIEW", "1")
    else:
        monkeypatch.setenv("HARNESS_SELF_REVIEW", "0")
    if deadline is not None:
        monkeypatch.setenv("HARNESS_DEADLINE_TS", str(deadline))
    else:
        monkeypatch.delenv("HARNESS_DEADLINE_TS", raising=False)
    monkeypatch.setenv("HARNESS_FAIL_FAST_PHASE", "0")
    monkeypatch.setattr(ta, "_post", script)
    events_path = tmp_path / "events.jsonl"
    ta._events.configure(events_path, tmp_path / "questions.json")
    ta._agent_log.configure(tmp_path / "agent_log")
    return events_path


# ---------------------------------------------------------------------------
# 1.2 required-symbol inventory
# ---------------------------------------------------------------------------

def test_required_symbol_inventory_spec_and_visible_tests(tmp_path):
    ws = _cache_ws(tmp_path)
    task = _cache_task()
    inv = ta.required_symbol_inventory(ws, task)
    by_sym = {e["symbol"]: e for e in inv["items"]}
    assert "ResearchCache.invalidate" in by_sym
    inval = by_sym["ResearchCache.invalidate"]
    assert inval["kind"] == "method" and inval["class"] == "ResearchCache"
    assert inval["exists"] is False
    assert any("spec" in ev for ev in inval["evidence"])
    assert any("test_ls3_api" in ev for ev in inval["evidence"])
    assert "ResearchCache.schema" in by_sym
    sch = by_sym["ResearchCache.schema"]
    assert sch["kind"] == "kwarg" and sch["exists"] is False
    assert any("constructor" in ev for ev in sch["evidence"])
    # unknown class names are not treated as required symbols
    assert "MysteryThing.missing" not in by_sym
    # existing methods are marked present
    assert by_sym["ResearchCache.put"]["exists"] is True
    text = ta.required_symbols_text(ws, task, inventory=inv)
    assert "Required symbols: ResearchCache.invalidate (MISSING - create it)" in text
    assert "ResearchCache(schema=) (MISSING - add constructor kwarg)" in text
    assert "Existing ResearchCache members:" in text
    # phase contract renders the same required symbol line
    contract = ta.phase_contract_text(ws, task, {"id": 1, "files": ["whack26/research/cache.py"]})
    assert "Required symbols: ResearchCache.invalidate (MISSING - create it)" in contract
    # adding the method + kwarg makes the inventory complete
    applied, rejected = ta.apply_edits(ws, [
        {"path": "whack26/research/cache.py", "symbol": "ResearchCache.__init__",
         "replace": "def __init__(self, path, schema=None):\n"
                    '        """Open the cache."""\n'
                    "        self.path = path\n        self.schema = schema\n"},
        {"path": "whack26/research/cache.py", "class": "ResearchCache",
         "new_method": "def invalidate(self, prefix=None):\n"
                       '        """Delete keys matching prefix."""\n'
                       "        return 0\n"},
    ])
    assert applied and not rejected
    inv2 = ta.required_symbol_inventory(ws, task)
    assert inv2["missing"] == []
    assert "MISSING" not in ta.required_symbols_text(ws, task, inventory=inv2)


# ---------------------------------------------------------------------------
# 1.3 AST contract preflight
# ---------------------------------------------------------------------------

def test_ast_contract_preflight_reports_missing_and_bad_files(tmp_path):
    ws = _cache_ws(tmp_path)
    task = _cache_task()
    pf = ta.ast_contract_preflight(ws, task,
                                   applied=["whack26/research/cache.py"])
    assert pf["ok"] is False
    errs = "\n".join(pf["errors"])
    assert "missing required symbol ResearchCache.invalidate" in errs
    assert "does not accept required constructor kwarg schema=" in errs
    # duplicate def in an applied file is a preflight error
    (ws / "whack26" / "dup.py").write_text(
        "def f():\n    return 1\ndef f():\n    return 2\n", encoding="utf-8")
    pf_dup = ta.ast_contract_preflight(ws, None, applied=["whack26/dup.py"])
    assert pf_dup["ok"] is False and "duplicate def f" in "\n".join(pf_dup["errors"])
    # syntax error in an applied file
    (ws / "whack26" / "bad.py").write_text("def broken(:\n", encoding="utf-8")
    pf_syn = ta.ast_contract_preflight(ws, None, applied=["whack26/bad.py"])
    assert pf_syn["ok"] is False and "syntax" in "\n".join(pf_syn["errors"]).lower()
    # missing applied file
    pf_miss = ta.ast_contract_preflight(ws, None, applied=["whack26/nope.py"])
    assert pf_miss["ok"] is False and "missing" in "\n".join(pf_miss["errors"])
    # a clean file with no task passes
    (ws / "whack26" / "ok.py").write_text("def ok():\n    return 1\n",
                                         encoding="utf-8")
    assert ta.ast_contract_preflight(ws, None, applied=["whack26/ok.py"])["ok"]


# ---------------------------------------------------------------------------
# 1.5 whole-file / unified diff edits + template echo handling
# ---------------------------------------------------------------------------

def test_whole_file_and_unified_diff_edits(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    p = ws / "whack26" / "m.py"
    p.write_text("x = 1\ny = 2\n", encoding="utf-8")
    # whole_file replaces an existing file
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "whole_file": True, "content": "x = 10\ny = 2\n"}])
    assert applied and not rejected and p.read_text(encoding="utf-8") == "x = 10\ny = 2\n"
    # content creates a missing file
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/new.py", "content": 'def f():\n    """F."""\n    return 1\n'}])
    assert [x.replace("\\", "/") for x in applied] == ["whack26/new.py"] and not rejected
    assert (ws / "whack26" / "new.py").exists()
    # file_content also creates a file
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/new2.py", "file_content": "z = 3\n"}])
    assert applied and not rejected and (ws / "whack26" / "new2.py").exists()
    # unified diff applied to explicit path
    diff = ("--- a/whack26/m.py\n+++ b/whack26/m.py\n"
            "@@ -1,1 +1,1 @@\n-x = 10\n+x = 20\n")
    applied, rejected = ta.apply_edits(ws, [{"path": "whack26/m.py", "diff": diff}])
    assert applied and not rejected
    assert "x = 20" in p.read_text(encoding="utf-8")
    # multi-file patch using paths parsed from ---/+++ headers, via patch key
    (ws / "whack26" / "a.py").write_text("a = 1\n", encoding="utf-8")
    (ws / "whack26" / "b.py").write_text("b = 1\n", encoding="utf-8")
    multi = ("--- a/whack26/a.py\n+++ b/whack26/a.py\n"
             "@@ -1,1 +1,1 @@\n-a = 1\n+a = 2\n"
             "--- a/whack26/b.py\n+++ b/whack26/b.py\n"
             "@@ -1,1 +1,1 @@\n-b = 1\n+b = 2\n")
    applied, rejected = ta.apply_edits(ws, [{"patch": multi}])
    assert {x.replace("\\", "/") for x in applied} == {"whack26/a.py", "whack26/b.py"} and not rejected
    assert "a = 2" in (ws / "whack26" / "a.py").read_text(encoding="utf-8")
    assert "b = 2" in (ws / "whack26" / "b.py").read_text(encoding="utf-8")
    # pure helper: mismatch reports useful error and does not write
    new_src, err = ta.apply_unified_diff(
        "x = 20\n", "--- a/x\n+++ b/x\n@@ -1,1 +1,1 @@\n-x = 999\n+x = 0\n")
    assert new_src is None and "mismatch" in err
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "diff":
            "--- a/whack26/m.py\n+++ b/whack26/m.py\n"
            "@@ -1,1 +1,1 @@\n-not there\n+nope\n"}])
    assert applied == [] and rejected and "mismatch" in rejected[0]["why"]
    assert "x = 20" in p.read_text(encoding="utf-8")
    # hunk line-count mismatch
    bad_diff = ("--- a/whack26/m.py\n+++ b/whack26/m.py\n"
                "@@ -1,2 +1,2 @@\n-x = 20\n")
    new_src, err = ta.apply_unified_diff("x = 20\n", bad_diff)
    assert new_src is None and "line count mismatch" in err


def test_salvage_edits_preserves_create_whole_file_diff_and_drops_echoes(tmp_path):
    raw = (
        '{"edits":['
        '{"path":"whack26/m.py","symbol":"ResearchCache.invalidate","create":true,'
        '"replace":"def invalidate(self, prefix=None):\\n    return 0"},'
        '{"path":"whack26/m.py","class":"ResearchCache",'
        '"new_method":"def foo(self):\\n    return 1"},'
        '{"path":"whack26/m.py","whole_file":true,"content":"x = 1\\n"},'
        '{"path":"whack26/m.py","diff":"--- a/whack26/m.py\\n+++ b/whack26/m.py\\n'
        '@@ -1 +1 @@\\n-x = 1\\n+x = 2"},'
        '{"path":"relative/path.py","find":"x","replace":"y"},'
        '{"path":"whack26/m.py","class":"ResearchCache",'
        '"new_method":"def invalidate(self, prefix=None): ..."}'
        ']}')
    edits = ta.salvage_edits(raw)
    assert len(edits) == 4
    by_kind = {}
    for e in edits:
        if "diff" in e:
            by_kind["diff"] = e
        elif e.get("whole_file"):
            by_kind["whole"] = e
        elif "new_method" in e:
            by_kind["new_method"] = e
        elif e.get("create"):
            by_kind["create"] = e
    assert by_kind["create"]["create"] is True
    assert by_kind["create"]["symbol"] == "ResearchCache.invalidate"
    assert by_kind["new_method"]["class"] == "ResearchCache"
    assert "def foo(self):" in by_kind["new_method"]["new_method"]
    assert by_kind["whole"]["whole_file"] is True and "x = 1" in by_kind["whole"]["content"]
    assert by_kind["diff"]["path"] == "whack26/m.py" and "@@" in by_kind["diff"]["diff"]
    # template echoes are rejected by apply_edits as well
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "whack26" / "m.py").write_text("x = 1\n", encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [
        {"path": "relative/path.py", "find": "x", "replace": "y"},
        {"path": "whack26/m.py", "class": "ResearchCache",
         "new_method": "def invalidate(self, prefix=None): ..."},
        {"path": "whack26/m.py", "symbol": "ResearchCache.get",
         "replace": "FULL new function/class definition with its original indentation"},
    ])
    assert applied == [] and len(rejected) == 3
    assert all("template echo" in r["why"] for r in rejected)


# ---------------------------------------------------------------------------
# 3.1 rejection classification
# ---------------------------------------------------------------------------

def test_classify_rejection_categories():
    assert ta.classify_rejection("find occurs 0x (fuzzy)") == "find0"
    assert ta.classify_rejection("find occurs 2x") == "find0"
    assert ta.classify_rejection("symbol 'ResearchCache.invalidate' matches 0 definitions") == "missing_symbol"
    assert ta.classify_rejection("class 'Foo' not found") == "missing_symbol"
    assert ta.classify_rejection("AST contract: missing required symbol X") == "missing_symbol"
    assert ta.classify_rejection("syntax: invalid syntax") == "syntax"
    assert ta.classify_rejection("would create a duplicate def f: replace the existing one") == "duplicate_def"
    assert ta.classify_rejection("Docstring documents :param x: which is not an argument") == "doc"
    assert ta.classify_rejection("doctest failed: ...") == "doc"
    assert ta.classify_rejection("template echo rejected: placeholder path") == "other"


# ---------------------------------------------------------------------------
# 3.4 deterministic missing-method stub fallback
# ---------------------------------------------------------------------------

def test_deterministic_missing_method_stub(tmp_path):
    ws = _cache_ws(tmp_path)
    task = _cache_task()
    inv = ta.required_symbol_inventory(ws, task)
    entry = next(e for e in inv["items"]
                 if e["symbol"] == "ResearchCache.invalidate")
    res = ta.insert_missing_method_stub(ws, entry, task, {"id": 1, "files": ["whack26/research/cache.py"]})
    assert res["ok"] is True and res["path"] == "whack26/research/cache.py"
    src = (ws / "whack26" / "research" / "cache.py").read_text(encoding="utf-8")
    assert "    def invalidate(self, prefix=None):" in src
    assert '"""Placeholder stub for ResearchCache.invalidate' in src
    assert "raise NotImplementedError" in src
    compile(src, "cache.py", "exec")
    # calling again is a no-op refusal, never duplicates the method
    res2 = ta.insert_missing_method_stub(ws, entry, task)
    assert res2["ok"] is False and "already exists" in res2["error"]
    # class missing -> refused
    res3 = ta.insert_missing_method_stub(ws, "NoSuchClass.foo", task)
    assert res3["ok"] is False and "not found" in res3["error"]
    # ambiguous class in two files -> refused
    (ws / "whack26" / "other.py").write_text(
        "class Dupe:\n    def a(self):\n        pass\n", encoding="utf-8")
    (ws / "whack26" / "other2.py").write_text(
        "class Dupe:\n    def b(self):\n        pass\n", encoding="utf-8")
    res4 = ta.insert_missing_method_stub(ws, "Dupe.go", {"id": "x"})
    assert res4["ok"] is False and "ambiguous" in res4["error"]


# ---------------------------------------------------------------------------
# 2.3 cached agent-test reuse
# ---------------------------------------------------------------------------

def test_agent_tests_reused_not_regenerated(tmp_path, monkeypatch):
    monkeypatch.setattr(ta, "PY_GATE", Path(sys.executable))
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    rel = "tests/test_agent_phase1.py"
    (ws / rel).write_text("def test_ok():\n    assert 1 + 1 == 2\n",
                          encoding="utf-8")
    calls = {"write": 0}

    def boom(*a, **kw):
        calls["write"] += 1
        raise AssertionError("write_agent_tests must not be called when cached file exists")

    monkeypatch.setattr(ta, "write_agent_tests", boom)
    cache = {}
    r1 = ta.reuse_or_generate_agent_tests(ws, None, "", {"id": 1}, "- none",
                                          cache=cache, generate=True)
    assert r1["reused"] is True and r1["passed_now"] is True and r1["written"] is False
    assert calls["write"] == 0
    # a cached test that fails after a repair is reported, not deleted
    (ws / rel).write_text("def test_bad():\n    assert 1 == 2\n", encoding="utf-8")
    r2 = ta.reuse_or_generate_agent_tests(ws, None, "", {"id": 1}, "- none",
                                          cache=cache, generate=True)
    assert r2["reused"] is True and r2["passed_now"] is False
    assert r2["pytest_tail"]
    assert (ws / rel).exists()
    # missing file + generate=False skips generation
    ws2 = tmp_path / "ws2"
    (ws2 / "tests").mkdir(parents=True)
    r3 = ta.reuse_or_generate_agent_tests(ws2, None, "", {"id": 1}, "- none",
                                          cache={}, generate=False)
    assert r3["passed_now"] is None and "skipped" in r3["note"]
    # missing file + generate=True calls write_agent_tests once
    def fake_write(*a, **kw):
        calls["write"] += 1
        p = ws2 / rel
        p.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
        return {"file": rel, "written": True, "passed_now": True,
                "failed_on_baseline": True, "vacuous": False, "note": ""}
    monkeypatch.setattr(ta, "write_agent_tests", fake_write)
    r4 = ta.reuse_or_generate_agent_tests(ws2, None, "", {"id": 1}, "- none",
                                          cache={}, generate=True)
    assert r4["generated"] is True and r4["written"] is True
    assert calls["write"] == 1


# ---------------------------------------------------------------------------
# 5.5 self-review parsing
# ---------------------------------------------------------------------------

def test_parse_self_review_variants():
    p = ta.parse_self_review('{"ok": true}')
    assert p["ok"] is True and p["edits"] == [] and p["parsed"] is True and p["caught"] is False
    p2 = ta.parse_self_review(
        '```json\n{"ok": false, "notes": "bad", "edits": ['
        '{"path": "whack26/a.py", "find": "x", "replace": "y"}]}\n```')
    assert p2["ok"] is False and len(p2["edits"]) == 1
    assert p2["caught"] is True and p2["notes"] == "bad"
    p3 = ta.parse_self_review("not json at all")
    assert p3["parsed"] is False and p3["caught"] is False
    p4 = ta.parse_self_review('{"ok": "yes"}')
    assert p4["ok"] is True


# ---------------------------------------------------------------------------
# 2.1 cancellable HTTP request
# ---------------------------------------------------------------------------

class _HoldHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(n)
        except Exception:
            pass
        self.server.started.set()
        self.server.release.wait(5.0)
        try:
            body = json.dumps({"content": "ok", "timings": {}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception:
            pass

    def log_message(self, *a):
        pass


def test_prefetch_mode_and_new_env_flags(monkeypatch):
    monkeypatch.delenv("HARNESS_REPAIR_PREFETCH", raising=False)
    monkeypatch.delenv("HARNESS_NEXT_PHASE_PREFETCH", raising=False)
    assert ta.prefetch_mode() == "fork"
    monkeypatch.setenv("HARNESS_REPAIR_PREFETCH", "0")
    assert ta.prefetch_mode() == "off"
    monkeypatch.setenv("HARNESS_REPAIR_PREFETCH", "full")
    assert ta.prefetch_mode() == "fork"
    monkeypatch.setenv("HARNESS_REPAIR_PREFETCH", "next_phase")
    assert ta.prefetch_mode() == "next_phase"
    monkeypatch.delenv("HARNESS_REPAIR_PREFETCH", raising=False)
    monkeypatch.setenv("HARNESS_NEXT_PHASE_PREFETCH", "1")
    assert ta.prefetch_mode() == "next_phase"
    monkeypatch.setenv("HARNESS_REPAIR_PREFETCH", "fork")
    assert ta.prefetch_mode() == "fork"
    monkeypatch.setenv("HARNESS_SELF_REVIEW", "1")
    assert ta.self_review_enabled() is True
    monkeypatch.setenv("HARNESS_SELF_REVIEW", "0")
    assert ta.self_review_enabled() is False
    monkeypatch.setenv("HARNESS_REPAIR_ATTEMPTS", "7")
    assert ta.repair_max_attempts() == 7
    monkeypatch.setenv("HARNESS_FAIL_FAST_PHASE", "1")
    assert ta.fail_fast_phase_enabled() is True
    monkeypatch.setenv("HARNESS_DEADLINE_TS", str(time.time() - 1))
    assert ta.deadline_passed() is True
    monkeypatch.delenv("HARNESS_DEADLINE_TS", raising=False)
    assert ta.deadline_passed() is False


def test_cancellable_http_aborts_inflight_request():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HoldHandler)
    server.started = threading.Event()
    server.release = threading.Event()
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    result: dict = {}
    token = ta.CancelToken()

    def call():
        t0 = time.time()
        try:
            ta._post(port, "prompt", 0, timeout=30, cancel=token)
            result["error"] = None
        except Exception as exc:
            result["error"] = exc
        result["elapsed"] = time.time() - t0

    try:
        ct = threading.Thread(target=call, daemon=True)
        ct.start()
        assert server.started.wait(3.0), "server did not receive request"
        token.cancel()
        ct.join(3.0)
        assert not ct.is_alive(), "cancellable request did not unblock"
        assert isinstance(result.get("error"), ta.RequestCancelled)
        assert result["elapsed"] < 2.0
        # cancelling before start raises immediately without touching the network
        t2 = ta.CancelToken()
        t2.cancel()
        t0 = time.time()
        with pytest.raises(ta.RequestCancelled):
            ta._post(port, "prompt", 0, cancel=t2)
        assert time.time() - t0 < 0.5
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 3.6 parallel best-candidate repair on repeated attempts + 6.x prefetch/run hooks
# ---------------------------------------------------------------------------

def test_run_parallel_repair_repeated_attempts_and_metrics(tmp_path, monkeypatch):
    script = _PostScript(mode="progress")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=3)
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, gstate = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert out["phases"], out
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert rec["repair_attempts"] == 2
    records = rec["repair_attempt_records"]
    assert len(records) == 2
    # parallel candidates ran on BOTH attempt 1 and the repeated attempt 2
    assert len(records[0]["parallel_candidates"]) == 2
    assert len(records[1]["parallel_candidates"]) == 2
    assert records[1]["chosen_candidate"] == "alt"
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 3"
    # chosen candidate was logged with scores
    aglog = (tmp_path / "agent_log.agent_log.jsonl")
    assert aglog.exists()
    body = aglog.read_text(encoding="utf-8")
    assert "parallel candidates" in body and '"chosen": "alt"' in body
    # no temp repair dirs left behind
    leftovers = list(tmp_path.glob("ws-repair-*"))
    assert leftovers == []
    # prefetch metrics are present even when prefetch is off
    assert rec["prefetch"]["prefetch_mode"] == "off"
    assert out["timings"]["phases"][0]["prefetch_wait_s"] == 0.0


def test_run_prefetch_gate_pass_cancels_without_blocking(tmp_path, monkeypatch):
    script = _PostScript(prefetch_block=True)
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="fork", repair_attempts=1)
    fork_calls, erase_calls = [], []
    monkeypatch.setattr(ta, "slot_fork", lambda port, dst, src, **kw: (
        fork_calls.append((dst, src)) or {"ok": True, "n_tokens": 100}))
    monkeypatch.setattr(ta, "slot_action", lambda port, slot, action, filename="", **kw: (
        erase_calls.append((slot, action)) or {"ok": True}))
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    try:
        t0 = time.time()
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=_pass_gate, runtime=rt)
        elapsed = time.time() - t0
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert elapsed < 2.0, f"gate pass waited for prefetch ({elapsed:.2f}s)"
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    pt = out["timings"]["phases"][0]
    assert pt["prefetch_mode"] == "fork"
    assert pt["prefetch_fork_ok"] is True
    assert pt.get("prefetch_cancelled", 0) >= 1
    assert pt.get("prefetch_wait_s") == 0.0
    assert len(fork_calls) >= 1
    # the prefetch prefix included the strategy BEFORE the failure hint
    prefetch_prompts = [c["prompt"] for c in script.calls
                        if c["n_predict"] == 0 and "REPAIR STRATEGY:" in c["prompt"]]
    assert len(prefetch_prompts) >= 1
    for p in prefetch_prompts:
        assert p.index("REPAIR STRATEGY:") < p.index("THE PHASE TESTS FAILED:")


def test_run_prefetch_fork_failure_skips_candidate_without_full_prefill(tmp_path, monkeypatch):
    script = _PostScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="fork", repair_attempts=1)
    monkeypatch.setattr(ta, "slot_fork", lambda port, dst, src, **kw: {
        "ok": False, "error": "no checkpoint"})
    erased = []
    monkeypatch.setattr(ta, "slot_action", lambda port, slot, action, filename="", **kw: (
        erased.append((slot, action)) or {"ok": True}))
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    pt = out["timings"]["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert pt["prefetch_mode"] == "fork"
    assert pt["prefetch_fork_ok"] is False
    assert pt.get("prefetch_fork_skipped") == 2
    prefetch_calls = [c for c in script.calls
                      if c["n_predict"] == 0 and "REPAIR STRATEGY:" in c["prompt"]]
    assert prefetch_calls == []
    assert {1, 2}.issubset({slot for slot, action in erased if action == "erase"})
    assert not rt.pool.leased


def test_run_prefetch_gate_failure_uses_matching_prefetched_slots(tmp_path, monkeypatch):
    script = _PostScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="fork", repair_attempts=1)
    monkeypatch.setattr(ta, "slot_fork", lambda port, dst, src, **kw: {"ok": True, "n_tokens": 100})
    erased = []
    monkeypatch.setattr(ta, "slot_action", lambda port, slot, action, filename="", **kw: (
        erased.append((slot, action)) or {"ok": True}))
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    pt = out["timings"]["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 3"
    assert pt["prefetch_mode"] == "fork"
    assert pt["prefetch_fork_ok"] is True
    assert pt.get("prefetch_prefix_hit") is True
    assert pt.get("prefetch_s") is not None
    assert pt.get("prefetch_wait_s", 0.0) >= 0.0
    assert pt.get("repair_prefill_s") is not None
    assert rec["prefetch"]["prefetch_prefix_hit"] is True
    # repair candidate requests were served on the spare (forked/prefetched) slots
    repair_calls = [c for c in script.calls
                    if c["n_predict"] > 0
                    and "THE PHASE TESTS FAILED:" in c["prompt"]]
    assert repair_calls
    assert all(c["slot"] in (1, 2) for c in repair_calls)
    # prefetched slot prefixes differ for normal vs minimal strategy
    prefetch_calls = [c for c in script.calls if c["n_predict"] == 0
                      and "REPAIR STRATEGY:" in c["prompt"]]
    assert len(prefetch_calls) == 2
    assert any("smallest correct edit" in c["prompt"] for c in prefetch_calls)
    assert any("ONE minimal edit" in c["prompt"] for c in prefetch_calls)


def test_run_next_phase_prefetch_mode_hands_off_to_next_phase(tmp_path, monkeypatch):
    script = _PostScript()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="next_phase",
                   repair_attempts=1)
    monkeypatch.setattr(ta, "slot_fork",
                        lambda port, dst, src, **kw: {"ok": True, "n_tokens": 100})
    monkeypatch.setattr(ta, "slot_action",
                        lambda port, slot, action, filename="", **kw: {"ok": True})
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=2,
                     gate=_pass_gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert len(out["phases"]) == 2
    pt1, pt2 = out["timings"]["phases"]
    assert pt1["prefetch_mode"] == "next_phase"
    assert pt2.get("prefetch_next_phase_hit") is True
    np_calls = [c for c in script.calls if c["n_predict"] == 0
                and "PHASE 2:" in c["prompt"]]
    assert len(np_calls) == 1 and np_calls[0]["slot"] in (1, 2)
    # phase 2's survey reused the prefetched slot when the prefix matched
    p2_surveys = [c for c in script.calls if "SURVEY:" in c["prompt"]
                  and "PHASE 2: next" in c["prompt"]]
    assert p2_surveys and p2_surveys[0]["slot"] == np_calls[0]["slot"]


def test_run_self_review_before_gate(tmp_path, monkeypatch):
    sr = {"ok": False,
          "edits": [{"path": "whack26/value.py",
                     "find": "VALUE = 1", "replace": "VALUE = 3"}]}
    script = _PostScript(self_review=sr)
    events_path = _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                                 repair_attempts=1, self_review=True)
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert rec["repair_attempts"] == 0
    assert rec["self_review"] and rec["self_review"]["caught"] is True
    assert out["timings"]["phases"][0].get("self_review_caught") is True
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 3"
    sr_prompts = [c["prompt"] for c in script.calls if "SELF-REVIEW:" in c["prompt"]]
    assert len(sr_prompts) == 1
    assert "DIFF SUMMARY" in sr_prompts[0]
    evs = [json.loads(ln) for ln in events_path.read_text(encoding="utf-8").splitlines()
           if ln.strip()]
    assert any(e["event"] == "self_review" for e in evs)


def test_run_fail_fast_phase_stops_pending_and_deadline_hook(tmp_path, monkeypatch):
    # fail-fast: phase 1 still fails after the 1-attempt repair budget
    script = _PostScript(mode="progress")
    events_path = _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                                 repair_attempts=1)
    monkeypatch.setenv("HARNESS_FAIL_FAST_PHASE", "1")
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, gstate = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert len(out["phases"]) == 1
    up = out.get("unresolved_phase")
    assert up and up["phase"] == 1 and up["gate_exit"] == 1
    assert up["oracle_ok"] is None and up["reason"]
    evs = [json.loads(ln) for ln in events_path.read_text(encoding="utf-8").splitlines()
           if ln.strip()]
    assert any(e["event"] == "unresolved_phase" for e in evs)
    # deadline already passed: stop before planning/phases
    script2 = _PostScript()
    _setup_run_env(monkeypatch, tmp_path, script2, prefetch="0",
                   deadline=str(time.time() - 5))
    ws2, task2 = _run_ws(tmp_path / "d")
    rt2 = _FakeRuntime(npar=2, save_dir=tmp_path / "slots2")
    try:
        out2 = ta.run(ws2, task2, tmp_path / "run2", gate=_pass_gate, runtime=rt2)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert out2.get("max_wall_exceeded") is True
    assert out2.get("exhausted_budget") is True
    assert out2["phases"] == []
    assert script2.calls == []


# ---------------------------------------------------------------------------
# 7. deterministic import fixes after repair gates, unknowns rejection,
#    error-origin turn, and planner tool requests
# ---------------------------------------------------------------------------

def test_run_repair_gate_deterministic_import_fixer(tmp_path, monkeypatch):
    script = _PostScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=1)
    ws, task = _run_ws(tmp_path)

    def gate(w):
        src = (Path(w) / "whack26" / "value.py").read_text(encoding="utf-8")
        if "VALUE = 3" not in src:
            return {"exit": 1, "s": 0.01, "tail": ["E assert VALUE == 3"],
                    "last": "failed"}
        if "import json" not in src:
            return {"exit": 1, "s": 0.01,
                    "tail": ["E NameError: name 'json' is not defined",
                             "whack26/value.py:1: NameError"],
                    "last": "NameError"}
        return {"exit": 0, "s": 0.01, "tail": ["1 passed"], "last": "1 passed"}

    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert "import json" in (ws / "whack26" / "value.py").read_text(encoding="utf-8")
    assert rec["repair_attempt_records"][0].get("deterministic_fixes")


def test_run_unknowns_rejected_on_edit_turn_and_survey_source_inlined(tmp_path, monkeypatch):
    class _UnknownsScript(_PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.act_calls = 0

        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if "SURVEY: what do you need to know?" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                return self._ok({"unknowns": ["What does HELPER_VALUE in whack26/helper.py do?"]})
            if ("DIRECTIVES:" in prompt and "THE PHASE TESTS FAILED:" not in prompt
                    and "SELF-REVIEW:" not in prompt
                    and "Write regression tests" not in prompt):
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                if "You emitted no edits" in prompt:
                    return self._ok({"edits": [{"path": "whack26/value.py",
                                                "find": "VALUE = 0",
                                                "replace": "VALUE = 3"}]})
                if "INCOMPLETE PHASE" in prompt:
                    return self._ok({"edits": []})
                self.act_calls += 1
                return self._ok({"unknowns": ["What is in whack26/helper.py?"]})
            return super().__call__(port, prompt, n_predict, timeout, draft_n, slot, cancel)

    script = _UnknownsScript()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=1)
    ws, task = _run_ws(tmp_path)
    (ws / "whack26" / "helper.py").write_text("HELPER_VALUE = 7\n", encoding="utf-8")
    gate, _ = _value_gate()
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert out["phases"][0]["gate"]["exit"] == 0
    prompts = [c["prompt"] for c in script.calls]
    assert any("RELEVANT SOURCE FROM SURVEY UNKNOWNS whack26/helper.py" in p
               and "HELPER_VALUE = 7" in p for p in prompts)
    assert any("Do not return unknowns" in p for p in prompts)
    assert any("You emitted no edits. Emit at least one minimal edit now" in p
               for p in prompts)
    log_text = (tmp_path / "agent_log.agent_log.jsonl").read_text(encoding="utf-8")
    assert "unknowns rejected on edit turn" in log_text


def test_run_error_origin_turn_explains_and_feeds_repair(tmp_path, monkeypatch):
    class _OriginScript(_PostScript):
        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if "diagnosing a failing test" in prompt or "Explain the error origin" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                return self._ok({
                    "error_type": "TypeError",
                    "origin": "whack26/value.py:1",
                    "cause": "tuple minus set",
                    "operand_types": "tuple, set",
                    "minimal_fix": "convert tags to set first",
                })
            return super().__call__(port, prompt, n_predict, timeout, draft_n, slot, cancel)

    script = _OriginScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=1)
    monkeypatch.setenv("HARNESS_ERROR_ORIGIN_TURN", "1")
    ws, task = _run_ws(tmp_path)

    def gate(w):
        src = (Path(w) / "whack26" / "value.py").read_text(encoding="utf-8")
        if "VALUE = 3" not in src:
            return {"exit": 1, "s": 0.01,
                    "tail": ["E TypeError: unsupported operand type(s) for -: "
                             "'tuple' and 'set'",
                             "whack26/value.py:1: TypeError"],
                    "last": "TypeError"}
        return {"exit": 0, "s": 0.01, "tail": ["1 passed"], "last": "1 passed"}

    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert rec.get("error_origins")
    assert rec["error_origins"][0]["parsed"] is True
    assert rec["error_origins"][0]["minimal_fix"] == "convert tags to set first"
    prompts = [c["prompt"] for c in script.calls]
    assert any("diagnosing a failing test" in p for p in prompts)
    assert any("ERROR ORIGIN EXPLANATION" in p and "convert tags to set first" in p
               for p in prompts)


def test_run_error_origin_turn_handles_compile_time_error(tmp_path, monkeypatch):
    class _CompileOriginScript(_PostScript):
        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if "diagnosing a failing test" in prompt or "Explain the error origin" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                return self._ok({
                    "error_type": "SyntaxError",
                    "origin": "whack26/value.py:1",
                    "cause": "unexpected indent",
                    "operand_types": "n/a",
                    "minimal_fix": "fix indentation",
                })
            return super().__call__(port, prompt, n_predict, timeout, draft_n, slot, cancel)

    script = _CompileOriginScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=1)
    monkeypatch.setenv("HARNESS_ERROR_ORIGIN_TURN", "1")
    ws, task = _run_ws(tmp_path)

    def gate(w):
        src = (Path(w) / "whack26" / "value.py").read_text(encoding="utf-8")
        if "VALUE = 3" not in src:
            return {"exit": 1, "s": 0.01,
                    "tail": ["E SyntaxError: invalid syntax",
                             "whack26/value.py:1: SyntaxError"],
                    "last": "SyntaxError"}
        return {"exit": 0, "s": 0.01, "tail": ["1 passed"], "last": "1 passed"}

    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert rec.get("error_origins")
    assert rec["error_origins"][0]["error_type"] == "SyntaxError"
    assert any("ERROR ORIGIN EXPLANATION" in c["prompt"]
               and "fix indentation" in c["prompt"] for c in script.calls)


def test_run_error_origin_turn_handles_stalled_assertion(tmp_path, monkeypatch):
    class _StallScript(_PostScript):
        def _repair(self, prompt):
            vals = re.findall(r"VALUE = (\d+)", prompt)
            cur = int(vals[-1]) if vals else 1
            return {"edits": [{"path": "whack26/value.py",
                               "find": f"VALUE = {cur}",
                               "replace": f"VALUE = {cur + 1}"}]}

        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if "diagnosing a failing test" in prompt or "Explain the error origin" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                return self._ok({
                    "error_type": "AssertionError",
                    "origin": "whack26/value.py:1",
                    "cause": "old tag was not removed",
                    "operand_types": "tuple, set",
                    "minimal_fix": "remove old tag before adding new",
                })
            return super().__call__(port, prompt, n_predict, timeout, draft_n, slot, cancel)

    script = _StallScript(mode="progress")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=2)
    monkeypatch.setenv("HARNESS_ERROR_ORIGIN_TURN", "1")
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = _run_ws(tmp_path)
    calls = {"n": 0}

    def gate(w):
        calls["n"] += 1
        if calls["n"] <= 2:
            return {"exit": 1, "s": 0.01, "tail": ["E assert VALUE == 3"],
                    "last": "failed"}
        return {"exit": 0, "s": 0.01, "tail": ["1 passed"], "last": "1 passed"}

    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert rec.get("error_origins")
    assert rec["error_origins"][0]["minimal_fix"] == "remove old tag before adding new"
    assert any("ERROR ORIGIN EXPLANATION" in c["prompt"]
               and "remove old tag before adding new" in c["prompt"]
               for c in script.calls)


def test_run_planner_can_request_read_tool(tmp_path, monkeypatch):
    class _PlannerToolScript(_PostScript):
        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if "Split the task into 3-5 ordered phases" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                if "TOOL RESULT:" not in prompt:
                    return self._ok({"read": ["whack26/value.py"]})
                return self._ok({"phases": [
                    {"id": 1, "goal": "set value",
                     "files": ["whack26/value.py"], "depends_on": []},
                    {"id": 2, "goal": "next",
                     "files": ["whack26/value.py"], "depends_on": [1]},
                    {"id": 3, "goal": "last",
                     "files": ["whack26/value.py"], "depends_on": [2]},
                ], "invariants": ["x"]})
            return super().__call__(port, prompt, n_predict, timeout, draft_n, slot, cancel)

    script = _PlannerToolScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=1)
    ws, task = _run_ws(tmp_path)
    gate, _ = _value_gate()
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert out["phases"][0]["gate"]["exit"] == 0
    plan_prompts = [c["prompt"] for c in script.calls
                    if "Split the task into 3-5 ordered phases" in c["prompt"]]
    assert len(plan_prompts) == 2
    assert "TASK PHASES" in plan_prompts[0]
    assert "TOOL RESULT:" in plan_prompts[-1]
    assert "VALUE = 0" in plan_prompts[-1]
    log_text = (tmp_path / "agent_log.agent_log.jsonl").read_text(encoding="utf-8")
    assert "Tool request — Phase plan (initial)" in log_text
    assert "Tool result — Phase plan (initial)" in log_text


# ---------------------------------------------------------------------------
# model mistake reversion strategies
# ---------------------------------------------------------------------------

def _ckpt_leftovers(tmp_path: Path):
    return [p for p in tmp_path.iterdir()
            if p.is_dir() and any(tok in p.name for tok in (
                "initial-good", "-start-", "-good-", "-pre-", "-act-"))]


def test_run_model_requested_revert_last_edit_then_repair(tmp_path, monkeypatch):
    class _Script(_PostScript):
        def __init__(self):
            super().__init__(mode="progress")
            self.repair_n = 0

        def _repair(self, prompt):
            self.repair_n += 1
            if self.repair_n == 1:
                return {"revert": "last_edit"}
            vals = re.findall(r"VALUE = (\d+)", prompt)
            cur = int(vals[-1]) if vals else 0
            return {"edits": [{"path": "whack26/value.py",
                               "find": f"VALUE = {cur}",
                               "replace": f"VALUE = {3 if cur < 3 else cur}"}]}

    script = _Script()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=3)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 3"
    assert rec["model_reverts"] and rec["model_reverts"][0]["ok"] is True
    assert rec["model_reverts"][0]["to"] == "last_edit"
    assert rec["repair_attempt_records"][0]["model_revert"]["ok"] is True
    assert _ckpt_leftovers(tmp_path) == []
    log_text = (tmp_path / "agent_log.agent_log.jsonl").read_text(encoding="utf-8")
    assert "last_good checkpoint updated" in log_text


def test_run_self_review_revert_restores_phase_start(tmp_path, monkeypatch):
    script = _PostScript(mode="fixed",
                         self_review={"ok": False, "revert": "phase_start"})
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=3, self_review=True)
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    sr = rec["self_review"]
    assert sr and sr["caught"] is True
    rv = sr["revert"]
    assert rv and rv["ok"] is True and rv["to"] == "phase_start"
    assert any(str(x).replace("\\", "/").endswith("whack26/value.py")
               for x in (rv.get("changed") or []))
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 3"
    assert _ckpt_leftovers(tmp_path) == []


def test_run_auto_rollback_on_syntax_error_regression(tmp_path, monkeypatch):
    class _Script(_PostScript):
        def __init__(self):
            super().__init__(mode="progress")
            self.repair_n = 0

        def _repair(self, prompt):
            self.repair_n += 1
            if self.repair_n == 1:
                return {"edits": [{"path": "whack26/value.py",
                                   "find": "VALUE = 1",
                                   "replace": "VALUE = 2"}]}
            vals = re.findall(r"VALUE = (\d+)", prompt)
            cur = int(vals[-1]) if vals else 1
            return {"edits": [{"path": "whack26/value.py",
                               "find": f"VALUE = {cur}",
                               "replace": f"VALUE = {3 if cur < 3 else cur}"}]}

    script = _Script()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=3)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")

    def gate(w):
        try:
            src = (Path(w) / "whack26" / "value.py").read_text(encoding="utf-8")
        except OSError:
            return {"exit": 1, "s": 0.01, "tail": ["E missing"], "last": "missing"}
        m = re.search(r"VALUE\s*=\s*(\d+)", src)
        val = int(m.group(1)) if m else -1
        if val >= 3:
            return {"exit": 0, "s": 0.01, "tail": ["1 passed"], "last": "1 passed"}
        if val == 2:
            return {"exit": 1, "s": 0.01,
                    "tail": ["NameError: name 'broken' is not defined",
                             "FAILED tests/test_value.py::test_value",
                             "1 failed in 0.01s"],
                    "last": "failed"}
        return {"exit": 1, "s": 0.01,
                "tail": ["E assert VALUE == 3",
                         f"FAILED tests/test_value.py::test_value - CURRENT_VALUE={val}",
                         "1 failed in 0.01s"],
                "last": "failed"}

    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    recs = rec["repair_attempt_records"]
    assert recs[0].get("auto_reverted"), recs
    assert "introduced new failure" in recs[0]["auto_reverted"]["reason"]
    assert recs[0]["applied"] == []
    assert rec["auto_reverts"]
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 3"
    assert _ckpt_leftovers(tmp_path) == []


def test_run_model_revert_limit_aborts_phase(tmp_path, monkeypatch):
    class _RevertForever(_PostScript):
        def _repair(self, prompt):
            return {"revert": "last_edit"}

    monkeypatch.setenv("HARNESS_MODEL_REVERT_LIMIT", "1")
    script = _RevertForever(mode="progress")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=4)
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] != 0
    assert rec["unresolved"] is True
    assert "model revert limit" in (rec.get("reason") or "")
    rvs = rec["model_reverts"]
    assert len(rvs) >= 2
    assert rvs[0]["ok"] is True
    assert any(r.get("limit_exceeded") for r in rvs)
    assert len(rec["repair_attempt_records"]) == 2


def test_run_coverage_round_edits_remaining_declared_files(tmp_path, monkeypatch):
    class _Script(_PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.coverage_calls = 0
            self.edited_other = False

        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if "Split the task into 3-5 ordered phases" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                return self._ok({"phases": [{
                    "id": 1, "goal": "set value",
                    "files": ["whack26/value.py", "whack26/other.py"],
                    "depends_on": []}], "invariants": ["x"]})
            if "INCOMPLETE PHASE (coverage round" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                self.coverage_calls += 1
                if not self.edited_other:
                    self.edited_other = True
                    return self._ok({"edits": [{
                        "path": "whack26/other.py",
                        "find": "OTHER = 0", "replace": "OTHER = 1"}]})
                return self._ok({"edits": []})
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

    script = _Script()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=2)
    ws, task = _run_ws(tmp_path)
    (ws / "whack26" / "other.py").write_text("OTHER = 0\n", encoding="utf-8")
    task["phases"][0]["files"] = ["whack26/value.py", "whack26/other.py"]
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert script.coverage_calls >= 1
    assert (ws / "whack26" / "other.py").read_text(encoding="utf-8").strip() == "OTHER = 1"
    assert any(str(x).replace("\\", "/").endswith("whack26/other.py")
               for x in rec["applied"])


def test_run_repeated_hard_rejection_aborts_on_later_attempt(tmp_path, monkeypatch):
    class _SyntaxForever(_PostScript):
        def __init__(self):
            super().__init__(mode="progress")
            self.n = 0

        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if ("THE PHASE TESTS FAILED:" in prompt
                    or "REPAIR STRATEGY:" in prompt):
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                return self._ok(self._repair(prompt))
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

        def _repair(self, prompt):
            self.n += 1
            return {"edits": [{"path": "whack26/value.py",
                               "find": "VALUE = 1",
                               "replace": f"VALUE = ({self.n}"}],
                    "notes": f"syntax {self.n}"}

    script = _SyntaxForever()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=3)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert "repeated syntax rejection" in (rec.get("repair_aborted") or "")
    assert len(rec["repair_attempt_records"]) == 3
    assert rec["repair_attempt_records"][2].get("auto_reverted_on_abort")
    assert rec["gate"]["exit"] != 0


def test_run_path_grammar_activates_after_bad_path(tmp_path, monkeypatch):
    class _BadThenGood(_PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.act_calls = 0

        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if "YOUR PREVIOUS EDITS WERE REJECTED" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                return self._ok({"edits": [{
                    "path": "whack26/value.py",
                    "find": "VALUE = 0", "replace": "VALUE = 1"}]})
            if ("\nDIRECTIVES:\n" in prompt and "SELF-REVIEW:" not in prompt
                    and "REPAIR STRATEGY:" not in prompt
                    and "THE PHASE TESTS FAILED:" not in prompt):
                self.act_calls += 1
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                if self.act_calls == 1:
                    return self._ok({"edits": [{
                        "path": "whisper/research/registry.py",
                        "find": "VALUE = 0", "replace": "VALUE = 1"}]})
                return self._ok({"edits": [{
                    "path": "whack26/value.py",
                    "find": "VALUE = 0", "replace": "VALUE = 1"}]})
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

    script = _BadThenGood()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=2)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_PATH_GRAMMAR", "auto")
    orig = ta.chat_with_reads
    grammars = []
    systems = []

    def spy(ws_arg, port, system, msg, n_predict, *a, **kw):
        grammars.append(kw.get("grammar"))
        systems.append(system)
        return orig(ws_arg, port, system, msg, n_predict, *a, **kw)

    monkeypatch.setattr(ta, "chat_with_reads", spy)
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert grammars and grammars[0] is None
    assert any(isinstance(g, dict) and "full" in g and "tail" in g
               for g in grammars[1:]), grammars
    g = next(g for g in grammars[1:] if isinstance(g, dict))
    assert '\\"whack26/value.py\\"' in g["full"]
    assert '\\"whisper/research/registry.py\\"' not in g["full"]
    assert systems and all(s == ta.EXECUTOR_SYS for s in systems), systems
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 3"


def test_run_path_grammar_stays_active_across_phases(tmp_path, monkeypatch):
    """A bad path in phase 1 must keep path coercion active in phase 2+."""
    class _BadOnce(_PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.bad_sent = False

        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if ("\nDIRECTIVES:\n" in prompt and "SELF-REVIEW:" not in prompt
                    and "REPAIR STRATEGY:" not in prompt
                    and "THE PHASE TESTS FAILED:" not in prompt):
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                if not self.bad_sent:
                    self.bad_sent = True
                    return self._ok({"edits": [{
                        "path": "whisper/research/registry.py",
                        "find": "VALUE = 0", "replace": "VALUE = 1"}]})
                return self._ok({"edits": [{
                    "path": "whack26/value.py",
                    "find": "VALUE = 0", "replace": "VALUE = 3"}]})
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

    script = _BadOnce()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=2)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_PATH_GRAMMAR", "auto")
    orig = ta.chat_with_reads
    p2_grammars = []

    def spy(ws_arg, port, system, msg, n_predict, *a, **kw):
        if "PHASE 2:" in msg and "\nDIRECTIVES:\n" in msg:
            p2_grammars.append(kw.get("grammar"))
        return orig(ws_arg, port, system, msg, n_predict, *a, **kw)

    monkeypatch.setattr(ta, "chat_with_reads", spy)
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=2, gate=gate,
                     runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert len(out["phases"]) == 2
    assert out["phases"][0]["gate"]["exit"] == 0, out["phases"][0]
    assert p2_grammars, "phase 2 executor turns were not observed"
    assert isinstance(p2_grammars[0], dict) and "full" in p2_grammars[0]
    assert '\\"whack26/value.py\\"' in p2_grammars[0]["full"]
    assert '\\"whisper/research/registry.py\\"' not in p2_grammars[0]["full"]


def test_run_path_grammar_default_always_on_first_turn(tmp_path, monkeypatch):
    script = _PostScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=1)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.delenv("HARNESS_PATH_GRAMMAR", raising=False)
    assert ta.path_grammar_mode() == "always"
    orig = ta.chat_with_reads
    grammars = []

    def spy(ws_arg, port, system, msg, n_predict, *a, **kw):
        grammars.append(kw.get("grammar"))
        return orig(ws_arg, port, system, msg, n_predict, *a, **kw)

    monkeypatch.setattr(ta, "chat_with_reads", spy)
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate,
                     runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert out["phases"][0]["gate"]["exit"] == 0
    assert grammars and isinstance(grammars[0], dict)
    assert '\\"whack26/value.py\\"' in grammars[0]["full"]


def test_run_initial_rollback_targets_only_fatal_file(tmp_path, monkeypatch):
    class _PartialBad(_PostScript):
        def _act(self, prompt):
            if not self.act_done:
                self.act_done = True
                return {"edits": [
                    {"path": "whack26/value.py",
                     "find": "VALUE = 0", "replace": "VALUE = missing_name"},
                    {"path": "whack26/other.py",
                     "find": "OTHER = 0", "replace": "OTHER = 1"},
                ]}
            return {"edits": []}

    script = _PartialBad(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=2)
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = _run_ws(tmp_path)
    (ws / "whack26" / "other.py").write_text("OTHER = 0\n", encoding="utf-8")
    task["required_files"] = ["whack26/value.py", "whack26/other.py"]
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert rec["auto_reverts"], rec
    assert rec["auto_reverts"][0]["targeted_files"] == ["whack26/value.py"]
    assert (ws / "whack26" / "other.py").read_text(encoding="utf-8").strip() == "OTHER = 1"
    assert (ws / "whack26" / "value.py").read_text(encoding="utf-8").strip() == "VALUE = 3"


def test_run_resume_protocol_skips_planner_and_runs_remaining_phase(
        tmp_path, monkeypatch):
    script = _PostScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=2)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = _run_ws(tmp_path)
    task["_resume_phases"] = [task["phases"][0]]
    task["_resume_invariants"] = ["x"]
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", gate=gate,
                     runtime=rt, protocol="resume")
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert out.get("resume_from_checkpoint") is True
    assert out["plan"]["phases"][0]["id"] == 1
    assert out["phases"][0]["gate"]["exit"] == 0
    assert not any("Split the task into 3-5 ordered phases" in c["prompt"]
                   for c in script.calls)


def test_run_bad_path_limit_counts_failed_turns_not_batch_edits(tmp_path, monkeypatch):
    class _ManyBadPaths(_PostScript):
        def __init__(self):
            super().__init__(mode="fixed")

        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if ("THE PHASE TESTS FAILED:" in prompt
                    and "Your previous reply was rejected because:" not in prompt):
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                return self._ok({"edits": [
                    {"path": f"ghost{i}/m.py", "find": "X", "replace": "Y"}
                    for i in range(6)]})
            if ("REPAIR STRATEGY:" in prompt
                    and "Your previous reply was rejected because:" in prompt):
                vals = re.findall(r"VALUE = (\d+)", prompt)
                cur = int(vals[-1]) if vals else 1
                return self._ok({"edits": [{
                    "path": "whack26/value.py",
                    "find": f"VALUE = {cur}", "replace": "VALUE = 3"}]})
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

    script = _ManyBadPaths()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=2)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_BAD_PATH_LIMIT", "6")
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert not rec.get("repair_aborted")
    assert rec["repair_category_counts"].get("bad_path", 0) == 6
    tracking = rec["repair_failure_tracking"]
    assert len(tracking["bad_path_turns"]) == 1
    assert len(tracking["bad_path_invalid"]) == 6


def test_run_long_planner_directives_are_not_truncated_at_300(tmp_path, monkeypatch):
    long_dir = "DIRSTART-" + ("x" * 650) + "-DIREND"

    class _LongDirective(_PostScript):
        def __call__(self, port, prompt, n_predict, timeout=3600, draft_n=None,
                     slot=None, cancel=None):
            if "EXECUTOR QUESTIONS:" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                return self._ok({"directives": [long_dir]})
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

    script = _LongDirective(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0", repair_attempts=1)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1, gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert out["phases"][0]["gate"]["exit"] == 0
    assert any("DIRSTART-" in c["prompt"] and "-DIREND" in c["prompt"]
               for c in script.calls)


def test_phase_applied_fixers_respect_deterministic_opt_in(tmp_path, monkeypatch):
    import contract_repair as cr

    calls: list[list[str]] = []

    class _FakeFixer:
        id = "fake_phase_fixer"
        description = "fake phase fixer"
        metadata = {"attempt_key": "fake_fixes", "log_label": "fake fixer"}

        def fn(self, ws, applied, *a, **k):
            calls.append(list(applied or []))
            return []

    monkeypatch.setattr(cr, "phase_applied_fixers", lambda: (_FakeFixer(),))
    counts = []
    for allow in (False, True):
        sub = tmp_path / f"allow_{allow}"
        sub.mkdir()
        script = _PostScript(mode="fixed")
        _setup_run_env(monkeypatch, sub, script, prefetch="0", repair_attempts=1)
        monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
        if allow:
            monkeypatch.setenv("HARNESS_DETERMINISTIC_FIXERS", "1")
        else:
            monkeypatch.delenv("HARNESS_DETERMINISTIC_FIXERS", raising=False)
        ws, task = _run_ws(sub)
        if allow:
            task["allow_deterministic_fixers"] = True
        rt = _FakeRuntime(npar=3, save_dir=sub / "slots")
        gate, _ = _value_gate()
        before = len(calls)
        try:
            out = ta.run(ws, task, sub / "run", max_phases=1,
                         gate=gate, runtime=rt)
        finally:
            ta._agent_log.reset()
            ta._events.configure(None, None)
        assert out["phases"][0]["gate"]["exit"] == 0
        counts.append(len(calls) - before)
    assert counts[0] == 0
    assert counts[1] > 0


def test_wrong_target_symbol_rejection_identifies_owner_file(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "cache.py").write_text(
        "class Cache:\n    def get(self, key):\n        return None\n",
        encoding="utf-8")
    other = pkg / "other.py"
    other.write_text("VALUE = 1\n", encoding="utf-8")
    before = other.read_text(encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/other.py", "symbol": "Cache.missing",
        "replace": "def missing(self):\n    return 1"}], log=False)
    assert applied == [] and rejected
    why = rejected[0]["why"]
    assert "wrong target file" in why and "pkg/cache.py" in why
    assert ta.classify_rejection(why) == "wrong_target"
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/other.py", "class": "Cache",
        "new_method": "def extra(self):\n    return 2"}], log=False)
    assert applied == [] and rejected
    assert "wrong target file" in rejected[0]["why"]
    assert "pkg/cache.py" in rejected[0]["why"]
    assert other.read_text(encoding="utf-8") == before
    # A truly missing member on the owning file keeps the normal category.
    applied, rejected = ta.apply_edits(ws, [{
        "path": "pkg/cache.py", "symbol": "Cache.extra",
        "replace": "def extra(self):\n    return 2"}], log=False)
    assert applied == [] and rejected
    assert ta.classify_rejection(rejected[0]["why"]) == "missing_symbol"


def test_run_planner_aligns_mismatched_plan_to_task_phases(
        tmp_path, monkeypatch):
    class _BadPlan(_PostScript):
        def __call__(self, port, prompt, n_predict, timeout=3600,
                     draft_n=None, slot=None, cancel=None):
            if "Split the task into 3-5 ordered phases" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                return self._ok({
                    "phases": [
                        {"id": 7, "goal": "wrong", "files": ["whack26/other.py"],
                         "depends_on": []},
                        {"id": 8, "goal": "wrong", "files": ["whack26/other.py"],
                         "depends_on": []},
                        {"id": 9, "goal": "wrong", "files": ["whack26/other.py"],
                         "depends_on": []},
                    ],
                    "invariants": ["x"],
                })
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

    script = _BadPlan(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=1)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert out["phases"][0]["gate"]["exit"] == 0
    assert out["plan_normalized"] is True
    assert out["plan_normalization"] == "aligned_to_task_phases"
    assert [p["id"] for p in out["plan"]["phases"]] == [1, 2, 3]
    assert out["plan"]["phases"][0]["goal"] == "set value"
    assert out["plan"]["phases"][0]["files"] == ["whack26/value.py"]
    plan_prompts = [c["prompt"] for c in script.calls
                    if "Split the task into 3-5 ordered phases" in c["prompt"]]
    assert "EXACTLY 3 phases" in plan_prompts[0]
    assert "[1, 2, 3]" in plan_prompts[0]


def test_run_repair_forbids_find_on_path_after_earlier_attempt_find0(
        tmp_path, monkeypatch):
    class _Script(_PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.primary = 0
            self.retry = 0

        def __call__(self, port, prompt, n_predict, timeout=3600,
                     draft_n=None, slot=None, cancel=None):
            if "THE PHASE TESTS FAILED:" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                if "Your previous reply was rejected because:" in prompt:
                    self.retry += 1
                    if self.retry == 1:
                        return self._ok({"edits": []})
                    return self._ok({"edits": [{
                        "path": "whack26/value.py", "whole_file": True,
                        "content": "VALUE = 3\n"}]})
                self.primary += 1
                if self.primary == 1:
                    return self._ok({"edits": [{
                        "path": "whack26/value.py",
                        "find": "NOPE", "replace": "VALUE = 9"}]})
                return self._ok({"edits": [{
                    "path": "whack26/value.py",
                    "find": "VALUE = 1", "replace": "VALUE = 2"}]})
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

    script = _Script()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=2)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert script.primary == 2 and script.retry == 2
    attempt2 = rec["repair_attempt_records"][1]
    assert any("find/replace disabled" in str(r.get("why"))
               for r in attempt2.get("rejected") or [])
    assert not rec.get("repair_aborted")
    assert (ws / "whack26" / "value.py").read_text(
        encoding="utf-8").strip() == "VALUE = 3"


def test_run_repair_rolls_back_only_retry_edits_on_regression(
        tmp_path, monkeypatch):
    class _Script(_PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.primary = 0
            self.retry = 0

        def __call__(self, port, prompt, n_predict, timeout=3600,
                     draft_n=None, slot=None, cancel=None):
            if "THE PHASE TESTS FAILED:" in prompt:
                self.calls.append({"port": port, "prompt": prompt,
                                   "n_predict": n_predict, "slot": slot})
                if "Your previous reply was rejected because:" in prompt:
                    self.retry += 1
                    if self.retry == 1:
                        return self._ok({"edits": [{
                            "path": "whack26/other.py",
                            "find": "OTHER = 0", "replace": "OTHER = 99"}]})
                    return self._ok({"edits": []})
                self.primary += 1
                if self.primary == 1:
                    return self._ok({"edits": [
                        {"path": "whack26/value.py",
                         "find": "VALUE = 1", "replace": "VALUE = 2"},
                        {"path": "whack26/other.py",
                         "find": "NOPE", "replace": "OTHER = 1"}]})
                return self._ok({"edits": [{
                    "path": "whack26/value.py",
                    "find": "VALUE = 2", "replace": "VALUE = 3"}]})
            return super().__call__(port, prompt, n_predict, timeout, draft_n,
                                    slot, cancel)

    script = _Script()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=2)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    ws, task = _run_ws(tmp_path)
    other = ws / "whack26" / "other.py"
    other.write_text("OTHER = 0\n", encoding="utf-8")
    task["phases"][0]["files"] = ["whack26/value.py", "whack26/other.py"]

    def gate(w):
        vsrc = (Path(w) / "whack26" / "value.py").read_text(encoding="utf-8")
        m = re.search(r"VALUE\s*=\s*(\d+)", vsrc)
        val = int(m.group(1)) if m else -1
        osrc = (Path(w) / "whack26" / "other.py").read_text(encoding="utf-8")
        if "OTHER = 99" in osrc:
            return {"exit": 1, "s": 0.01,
                    "tail": ["E NameError: name 'broken' is not defined",
                             "FAILED tests/test_value.py::test_value - NameError",
                             "1 failed in 0.01s"],
                    "last": "failed"}
        if val >= 3:
            return {"exit": 0, "s": 0.01, "tail": ["1 passed"],
                    "last": "1 passed"}
        return {"exit": 1, "s": 0.01,
                "tail": ["E assert VALUE == 3",
                         f"FAILED tests/test_value.py::test_value - VALUE={val}",
                         "1 failed in 0.01s"],
                "last": "failed"}

    rt = _FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    attempt1 = rec["repair_attempt_records"][0]
    sub = attempt1.get("sub_batch_reverted")
    assert sub, attempt1
    assert "introduced new failure" in sub["reason"]
    assert sub["retry_edits"] == ["whack26/other.py"]
    assert attempt1["applied"] == ["whack26/value.py"]
    assert any(r.get("sub_batch") for r in rec["auto_reverts"])
    assert (ws / "whack26" / "value.py").read_text(
        encoding="utf-8").strip() == "VALUE = 3"
    assert other.read_text(encoding="utf-8").strip() == "OTHER = 0"


def test_apply_gate_deterministic_fixes_missing_exports_require_opt_in(
        tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "retry.py").write_text("FOO = 1\n", encoding="utf-8")
    metrics = pkg / "metrics.py"
    metrics.write_text("def other():\n    return 1\n", encoding="utf-8")
    g = {"exit": 1, "tail": [
        "AttributeError: module 'pkg.metrics' has no attribute 'FOO'"]}
    assert ta.apply_gate_deterministic_fixes(ws, g, phase=1, task={}) == []
    assert "FOO" not in metrics.read_text(encoding="utf-8")
    fixed = ta.apply_gate_deterministic_fixes(
        ws, g, phase=1,
        task={"allow_deterministic_fixers": True,
              "allow_aggressive_fixers": True,
              "required_files": ["pkg/metrics.py"]})
    assert any(f.get("name") == "FOO" for f in fixed), fixed
    assert "FOO" in metrics.read_text(encoding="utf-8")


def test_executor_oracle_contract_fixers_require_opt_in(
        tmp_path, monkeypatch):
    import contract_repair as cr
    import oracle as _oracle_mod

    calls = {"visible": 0, "counter": 0}

    def fake_visible(*a, **k):
        calls["visible"] += 1
        return []

    def fake_counter(*a, **k):
        calls["counter"] += 1
        return []

    monkeypatch.setattr(cr, "fix_visible_contract", fake_visible)
    monkeypatch.setattr(cr, "fix_counter_recording", fake_counter)
    failing = {"verdict": {
        "ok": False, "passed": [], "invariant_failures": [
            {"id": "R1", "evidence": "contract missing"}],
        "pending_deltas": [], "delta_failures": []}}
    monkeypatch.setattr(_oracle_mod, "evaluate", lambda *a, **k: failing)
    rel_file = tmp_path / "relations.py"
    rel_file.write_text("def relation_missing():\n    pass\n",
                        encoding="utf-8")

    for allow in (False, True):
        sub = tmp_path / f"allow_{allow}"
        sub.mkdir()
        script = _PostScript(mode="fixed")
        _setup_run_env(monkeypatch, sub, script, prefetch="0",
                       repair_attempts=1)
        monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
        ws, task = _run_ws(sub)
        if allow:
            task["allow_deterministic_fixers"] = True
            task["allow_aggressive_fixers"] = True
        before = dict(calls)
        rt = _FakeRuntime(npar=2, save_dir=sub / "slots")
        gate, _ = _value_gate()
        try:
            ta.run(ws, task, sub / "run", max_phases=1, gate=gate,
                   oracle={"file": str(rel_file), "gate": None,
                           "classification": None}, runtime=rt)
        finally:
            ta._agent_log.reset()
            ta._events.configure(None, None)
        if allow:
            assert calls["visible"] > before["visible"]
            assert calls["counter"] > before["counter"]
        else:
            assert calls == before


def test_find0_policy_rejection_does_not_consume_limit_or_abort_phase(
        tmp_path, monkeypatch):
    class _PolicyScript(_PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.primary = 0
            self.retry = 0
            self.retry_prompts: list[str] = []

        def _repair(self, prompt):
            if "Your previous reply was rejected because:" in prompt:
                self.retry += 1
                self.retry_prompts.append(prompt)
                if self.retry == 1:
                    return {"edits": []}
                return {"edits": [{
                    "path": "whack26/value.py",
                    "find": "VALUE = 1", "replace": "VALUE = 2"}]}
            self.primary += 1
            if self.primary == 1:
                return {"edits": [{
                    "path": "whack26/value.py",
                    "find": "NOPE", "replace": "VALUE = 9"}]}
            if self.primary == 2:
                return {"edits": []}
            return {"edits": [{
                "path": "whack26/value.py", "whole_file": True,
                "content": "VALUE = 3\n"}]}

    script = _PolicyScript()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=4)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert not rec.get("repair_aborted")
    assert script.primary == 3 and script.retry == 2
    attempt2 = rec["repair_attempt_records"][1]
    assert any("find/replace disabled" in s
               for s in rec["repair_rejections"])
    assert "find0" in attempt2.get("categories", [])
    tracking = rec["repair_failure_tracking"]
    assert tracking["find0_by_path"] == {"whack26/value.py": 1}
    assert tracking["find0_policy_by_path"].get("whack26/value.py") == 1
    assert script.retry_prompts[-1]


def test_retry_find0_beyond_limit_keeps_attempts_alive_with_symbol_mode(
        tmp_path, monkeypatch):
    class _RetryFind0Script(_PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.primary = 0
            self.retry = 0

        def _repair(self, prompt):
            if "Your previous reply was rejected because:" in prompt:
                self.retry += 1
                return {"edits": [{
                    "path": "whack26/value.py",
                    "find": "NOPE_RETRY", "replace": "VALUE = 9"}]}
            self.primary += 1
            if self.primary == 1:
                return {"edits": [{
                    "path": "whack26/value.py",
                    "find": "NOPE_PRIMARY", "replace": "VALUE = 9"}]}
            return {"edits": [{
                "path": "whack26/value.py", "whole_file": True,
                "content": "VALUE = 3\n"}]}

    script = _RetryFind0Script()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=3)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    ws, task = _run_ws(tmp_path)
    rt = _FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert not rec.get("repair_aborted")
    assert script.primary == 2 and script.retry == 1
    assert rec["repair_failure_tracking"]["find0_by_path"] == {
        "whack26/value.py": 2}
    attempt2_prompts = [c["prompt"] for c in script.calls
                        if "THE PHASE TESTS FAILED:" in c["prompt"]
                        and "Your previous reply was rejected because:" not in c["prompt"]]
    assert any("find/replace on this small file already failed once"
               in p for p in attempt2_prompts)


def test_run_repair_targeted_rollback_preserves_valid_file(
        tmp_path, monkeypatch):
    class _TargetedScript(_PostScript):
        def _repair(self, prompt):
            return {"edits": [
                {"path": "whack26/value.py",
                 "find": "VALUE = 1", "replace": "VALUE = 3"},
                {"path": "whack26/other.py",
                 "find": "OTHER = 0", "replace": "OTHER = missing_name"},
            ]}

    script = _TargetedScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=2)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    ws, task = _run_ws(tmp_path)
    other = ws / "whack26" / "other.py"
    other.write_text("OTHER = 0\n", encoding="utf-8")
    task["phases"][0]["files"] = ["whack26/value.py", "whack26/other.py"]
    rt = _FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    attempt1 = rec["repair_attempt_records"][0]
    targeted = attempt1.get("targeted_reverted")
    assert targeted, attempt1
    assert targeted["files"] == ["whack26/other.py"]
    assert attempt1.get("auto_reverted") is None
    assert any(r.get("targeted_files") == ["whack26/other.py"]
               for r in rec["auto_reverts"])
    assert (ws / "whack26" / "value.py").read_text(
        encoding="utf-8").strip() == "VALUE = 3"
    assert other.read_text(encoding="utf-8").strip() == "OTHER = 0"


def test_post_rollback_recomputes_existing_applied_paths_no_missing_file_error(
        tmp_path, monkeypatch):
    class _RecomputeScript(_PostScript):
        def __init__(self):
            super().__init__(mode="fixed")

        def _act(self, prompt):
            if not self.act_done:
                self.act_done = True
                return {"edits": [
                    {"path": "whack26/value.py",
                     "find": "VALUE = 0", "replace": "VALUE = 3"},
                    {"path": "whack26/newmod.py", "whole_file": True,
                     "content": "def broken():\n    return missing_global\n"},
                ]}
            return {"edits": []}

        def _repair(self, prompt):
            return {"edits": [{
                "path": "whack26/newmod.py", "whole_file": True,
                "content": "GOOD = 1\n"}]}

    def gate(w):
        p = Path(w) / "whack26" / "newmod.py"
        if not p.is_file():
            return {"exit": 1, "s": 0.01, "tail": ["E missing newmod"],
                    "last": "missing newmod"}
        if "GOOD = 1" not in p.read_text(encoding="utf-8"):
            return {"exit": 1, "s": 0.01, "tail": ["E assert GOOD == 1"],
                    "last": "failed"}
        return {"exit": 0, "s": 0.01, "tail": ["1 passed"],
                "last": "1 passed"}

    script = _RecomputeScript()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=2)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    ws, task = _run_ws(tmp_path)
    task["phases"][0]["files"] = ["whack26/value.py", "whack26/newmod.py"]
    task["required_files"] = ["whack26/value.py", "whack26/newmod.py"]
    rt = _FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert (ws / "whack26" / "newmod.py").read_text(
        encoding="utf-8").strip() == "GOOD = 1"
    assert "applied file is missing or unsafe" not in json.dumps(rec)
    assert any(r.get("targeted_files") == ["whack26/newmod.py"]
               for r in rec["auto_reverts"])


def test_run_safe_preflight_repair_prevents_initial_rollback(
        tmp_path, monkeypatch):
    class _UndefinedScript(_PostScript):
        def __init__(self):
            super().__init__(mode="fixed")

        def _act(self, prompt):
            if not self.act_done:
                self.act_done = True
                return {"edits": [{
                    "path": "whack26/newmod.py", "whole_file": True,
                    "content": "def broken():\n    return missing_global\n"}]}
            return {"edits": []}

    fixed_paths: list[str] = []

    def fake_bad_import_fix(ws, text=""):
        rel = "whack26/newmod.py"
        p = Path(ws) / rel
        if not p.is_file():
            return []
        src = p.read_text(encoding="utf-8")
        if "missing_global = 1" in src or "missing_global" not in src:
            return []
        p.write_text("missing_global = 1\n" + src, encoding="utf-8")
        fixed_paths.append(rel)
        return [{"path": rel, "name": "missing_global", "kind": "safe"}]

    monkeypatch.setattr(ta, "fix_bad_import_names", fake_bad_import_fix)

    def gate(w):
        p = Path(w) / "whack26" / "newmod.py"
        if not p.is_file():
            return {"exit": 1, "s": 0.01, "tail": ["E missing"], "last": "missing"}
        src = p.read_text(encoding="utf-8")
        if "missing_global = 1" not in src or "def broken" not in src:
            return {"exit": 1, "s": 0.01, "tail": ["E assert fixed"],
                    "last": "failed"}
        return {"exit": 0, "s": 0.01, "tail": ["1 passed"],
                "last": "1 passed"}

    script = _UndefinedScript()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=1)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    ws, task = _run_ws(tmp_path)
    task["phases"][0]["files"] = ["whack26/newmod.py"]
    task["required_files"] = ["whack26/newmod.py"]
    rt = _FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert rec["auto_reverts"] == []
    assert fixed_paths == ["whack26/newmod.py"]
    assert (ws / "whack26" / "newmod.py").read_text(
        encoding="utf-8").startswith("missing_global = 1\n")


def test_run_repeated_edit_validation_failures_constrain_retry_batch(
        tmp_path, monkeypatch):
    class _ValidationFailScript(_PostScript):
        def __init__(self):
            super().__init__(mode="fixed")
            self.primary = 0
            self.retry = 0
            self.small_batch_prompt_seen = False

        def _repair(self, prompt):
            if "Your previous reply was rejected because:" in prompt:
                self.retry += 1
                return {"edits": []}
            self.primary += 1
            if self.primary == 1:
                return {"edits": [{
                    "path": "whack26/value.py",
                    "find": "VALUE = 1", "replace": "VALUE = ("}]}
            if self.primary == 2:
                return {"edits": [{
                    "path": "whack26/value.py",
                    "find": "VALUE = 1", "replace": "VALUE = 1 +"}]}
            if self.primary == 3:
                if "Previous repair turns had repeated edit validation failures" in prompt:
                    self.small_batch_prompt_seen = True
                return {"edits": [
                    {"path": "whack26/value.py",
                     "find": "VALUE = 1", "replace": "VALUE = 2"},
                    {"path": "whack26/other.py",
                     "find": "OTHER = 0", "replace": "OTHER = 1"},
                    {"path": "whack26/value.py",
                     "find": "VALUE = 2", "replace": "VALUE = 3"},
                ]}
            return {"edits": [{
                "path": "whack26/value.py", "whole_file": True,
                "content": "VALUE = 3\n"}]}

    script = _ValidationFailScript()
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=5)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    ws, task = _run_ws(tmp_path)
    other = ws / "whack26" / "other.py"
    other.write_text("OTHER = 0\n", encoding="utf-8")
    task["phases"][0]["files"] = ["whack26/value.py", "whack26/other.py"]
    rt = _FakeRuntime(npar=2, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert script.small_batch_prompt_seen
    attempt3 = rec["repair_attempt_records"][2]
    assert [str(p).replace("\\", "/") for p in attempt3["applied"]] == [
        "whack26/value.py", "whack26/other.py"]
    assert any("batch exceeds 2 edits" in str(r.get("why"))
               for r in attempt3.get("rejected") or [])
