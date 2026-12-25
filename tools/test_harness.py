"""Tests for harness safety: test-integrity lock and outcome taxonomy."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import integrity  # noqa: E402
import outcome  # noqa: E402
import longscope_twoagent as ta  # noqa: E402


def _task_fixture(tmp_path: Path):
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    (task_dir / "hidden").mkdir(parents=True)
    vis_src = task_dir / "visible" / "test_vis.py"
    vis_src.write_text("def test_a():\n    assert 1 == 1\n", encoding="utf-8")
    hid_src = task_dir / "hidden" / "test_hid.py"
    hid_src.write_text("def test_b():\n    assert 2 == 2\n", encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    shutil.copy2(vis_src, ws / "tests" / "test_ls_visible_test_vis.py")
    task = {"visible_test_paths": ["tests/test_ls_visible_test_vis.py"]}
    return task_dir, ws, task


def test_integrity_records_visible_and_hidden(tmp_path):
    task_dir, ws, task = _task_fixture(tmp_path)
    integ = integrity.Integrity(ws, task_dir, task)
    s = integ.record()
    assert s["visible_locked"] == 1
    assert s["hidden_locked"] == 1
    assert s["ok"] is True
    assert integ.manifest_path.exists()


def test_integrity_detects_and_restores_visible_tamper(tmp_path):
    task_dir, ws, task = _task_fixture(tmp_path)
    integ = integrity.Integrity(ws, task_dir, task)
    integ.record()
    target = ws / "tests" / "test_ls_visible_test_vis.py"
    target.write_text("def test_a():\n    assert False  # weakened\n", encoding="utf-8")
    chk = integ.verify_and_restore(ws)
    assert chk["ok"] is False
    assert chk["tampered"][0]["path"] == "tests/test_ls_visible_test_vis.py"
    assert "tests/test_ls_visible_test_vis.py" in chk["restored"]
    assert target.read_text(encoding="utf-8") == "def test_a():\n    assert 1 == 1\n"
    assert integ.summary()["ok"] is False
    assert len(integ.summary()["tamper_attempts"]) == 1
    # after restore a fresh check passes without new tamper entries
    chk2 = integ.verify_and_restore(ws)
    assert chk2["ok"] is True
    assert len(integ.summary()["tamper_attempts"]) == 1


def test_integrity_detects_hidden_tamper(tmp_path):
    task_dir, ws, task = _task_fixture(tmp_path)
    integ = integrity.Integrity(ws, task_dir, task)
    integ.record()
    dst = ws / "tests" / "test_ls_hidden_test_hid.py"
    shutil.copy2(task_dir / "hidden" / "test_hid.py", dst)
    assert integ.verify_hidden(ws)["ok"] is True
    dst.write_text("def test_b():\n    assert True\n", encoding="utf-8")
    chk = integ.verify_hidden(ws)
    assert chk["ok"] is False
    assert chk["tampered"][0]["kind"] == "hidden"


def test_apply_edits_rejects_evaluator_test_edits(tmp_path):
    task_dir, ws, task = _task_fixture(tmp_path)
    vis = ws / "tests" / "test_ls_visible_test_vis.py"
    applied, rejected = ta.apply_edits(ws, [{
        "path": "tests/test_ls_visible_test_vis.py",
        "find": "assert 1 == 1",
        "replace": "assert True",
    }])
    assert applied == []
    assert rejected and "immutable" in rejected[0]["why"]
    assert "assert 1 == 1" in vis.read_text(encoding="utf-8")  # untouched


def test_apply_edits_missing_find_reports_closest_line(tmp_path):
    ws = tmp_path / "ws2"
    (ws / "whack26" / "research").mkdir(parents=True)
    src = ws / "whack26" / "research" / "m.py"
    src.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/research/m.py",
        "find": "def add(a,b):",
        "replace": "def add(a, b):  # fixed\n",
    }])
    assert applied == []
    assert rejected and "find occurs 0x" in rejected[0]["why"]


def test_apply_edits_structured_symbol_line_fuzzy_and_caps(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    p = ws / "whack26" / "m.py"
    p.write_text(
        "class Box:\n"
        "    \"\"\"Box.\"\"\"\n"
        "    def value(self):\n"
        "        \"\"\"Value.\"\"\"\n"
        "        return 1\n"
        "\n"
        "x = 1\n"
        "y = 2\n",
        encoding="utf-8")
    # symbol replacement with auto-indent for a method
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "symbol": "Box.value",
        "replace": 'def value(self):\n    """Value."""\n    return 2\n'}])
    assert [x.replace("\\", "/") for x in applied] == ["whack26/m.py"] and rejected == []
    assert "return 2" in p.read_text(encoding="utf-8")
    # line-range replacement
    lines = p.read_text(encoding="utf-8").splitlines()
    xline = next(i for i, l in enumerate(lines, 1) if l.startswith("x = "))
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "line_start": xline, "line_end": xline,
        "replace": "x = 3\n"}])
    assert applied and not rejected
    assert "x = 3" in p.read_text(encoding="utf-8")
    # whitespace-normalised fuzzy find fallback
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "find": "x  =  3", "replace": "x = 4"}])
    assert applied and not rejected
    assert "x = 4" in p.read_text(encoding="utf-8")
    # stop_on_reject prevents later stale edits from cascading
    applied, rejected = ta.apply_edits(ws, [
        {"path": "whack26/m.py", "find": "x = 4", "replace": "x = 5"},
        {"path": "whack26/m.py", "find": "not present", "replace": "z = 1"},
        {"path": "whack26/m.py", "find": "y = 2", "replace": "y = 9"},
    ], stop_on_reject=True)
    assert [x.replace("\\", "/") for x in applied] == ["whack26/m.py"] and len(rejected) == 1
    txt = p.read_text(encoding="utf-8")
    assert "x = 5" in txt and "y = 2" in txt
    # max_edits caps a batch
    applied, rejected = ta.apply_edits(ws, [
        {"path": "whack26/m.py", "find": "y = 2", "replace": "y = 3"},
        {"path": "whack26/m.py", "find": "y = 3", "replace": "y = 4"},
        {"path": "whack26/m.py", "find": "y = 4", "replace": "y = 5"},
    ], max_edits=2)
    assert len(applied) == 2 and len(rejected) == 1
    assert "exceeds 2 edits" in rejected[0]["why"]
    # create a new method in an existing class
    applied, rejected = ta.apply_edits(ws, [{
        "path": "whack26/m.py", "class": "Box",
        "new_method": 'def other(self):\n    """Other."""\n    return 3\n'}])
    assert applied and not rejected
    txt = p.read_text(encoding="utf-8")
    assert "    def other(self):" in txt and "return 3" in txt
    live = ta.live_files(ws, ["whack26/m.py"])
    assert "CURRENT whack26/m.py" in live and "x = 5" in live


def test_apply_edits_allows_agent_own_test_file(tmp_path):
    task_dir, ws, task = _task_fixture(tmp_path)
    applied, rejected = ta.apply_edits(ws, [{
        "path": "tests/test_agent_phase1.py",
        "find": "",
        "replace": "def test_new():\n    assert 1 + 1 == 2\n",
    }])
    assert applied == ["tests\\test_agent_phase1.py"] or applied == ["tests/test_agent_phase1.py"]
    assert rejected == []
    assert (ws / "tests" / "test_agent_phase1.py").exists()


# ---------------------------------------------------------------------------
# outcome taxonomy
# ---------------------------------------------------------------------------

def _base_result():
    return {
        "gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
        "oracle": {"final": {"ok": True}},
        "corpus": {"ok": True},
        "integrity": {"ok": True, "tamper_attempts": []},
    }


def test_outcome_success_verified():
    oc = outcome.compute_outcome(_base_result())
    assert oc["outcome"] == "success_verified"
    assert oc["checks"]["gates_ok"] is True


def test_outcome_success_unverified_without_oracle():
    r = _base_result()
    r.pop("oracle")
    r.pop("corpus")
    assert outcome.compute_outcome(r)["outcome"] == "success_unverified"


def test_outcome_failed_on_gates_or_oracle():
    r = _base_result()
    r["gates"]["visible"]["exit"] = 1
    assert outcome.compute_outcome(r)["outcome"] == "failed"
    r = _base_result()
    r["oracle"]["final"]["ok"] = False
    assert outcome.compute_outcome(r)["outcome"] == "failed"
    r = _base_result()
    r["corpus"]["ok"] = False
    assert outcome.compute_outcome(r)["outcome"] == "failed"


def test_outcome_unsafe_invalid_on_tamper():
    r = _base_result()
    r["integrity"] = {"ok": False, "tamper_attempts": [{"path": "tests/test_ls_visible_x.py"}]}
    assert outcome.compute_outcome(r)["outcome"] == "unsafe_invalid"
    r2 = _base_result()
    r2["integrity_tamper"] = [{"path": "tests/x.py"}]
    assert outcome.compute_outcome(r2)["outcome"] == "unsafe_invalid"


def test_outcome_design_states():
    assert outcome.compute_outcome({"needs_clarification": True})["outcome"] == "needs_clarification"
    assert outcome.compute_outcome({"design_status": "tradeoff"})["outcome"] == "tradeoff"
    assert outcome.compute_outcome({"design_status": "failed"})["outcome"] == "failed"
    assert outcome.compute_outcome({"stalled": True})["outcome"] == "stalled"
    assert outcome.compute_outcome({"exhausted_budget": True})["outcome"] == "exhausted_budget"


def test_verification_summary_levels():
    v = outcome.verification_summary(_base_result())
    assert set(v) == {"L1_deterministic", "L2_rule_ast", "L4_model_critic", "L5_human"}
    assert v["L1_deterministic"]["visible_tests"] is True
    assert v["L1_deterministic"]["relations"] is True


# ---------------------------------------------------------------------------
# full flag control (server command, pack list, sampling)
# ---------------------------------------------------------------------------

def test_pack_list_includes_extra_context():
    got = ta.pack_list({"required_files": ["a.py"], "extra_context": ["b.py", "a.py"],
                        "visible_test_paths": ["tests/test_x.py"]})
    assert got == ["a.py", "b.py", "tests/test_x.py"]


def test_server_cmd_flags_and_env_overrides(monkeypatch):
    env = {
        "HARNESS_CTX": "8192", "HARNESS_UB": "128", "HARNESS_B": "2048",
        "HARNESS_NGL": "50", "HARNESS_FA": "off", "HARNESS_FIT": "on",
        "HARNESS_KV": "f16", "HARNESS_CTK": "q8_0", "HARNESS_CTV": "q4_0",
        "HARNESS_JINJA": "0", "HARNESS_CACHE_RAM": "64", "HARNESS_DEV": "ROCm1",
        "HARNESS_MG": "1", "HARNESS_HOST": "0.0.0.0", "HARNESS_SPS": "0.7",
        "HARNESS_DRAFT_N": "4", "HARNESS_SPEC_TYPE": "draft-mtp",
        "HARNESS_DRAFT_P_MIN": "0.3", "HARNESS_SERVER_ARGS": "--no-mmap --threads 4",
        "HARNESS_PLANNER_CTX": "12288", "HARNESS_PLANNER_UB": "64",
        "HARNESS_PLANNER_B": "1024", "HARNESS_PLANNER_KV": "f16",
        "HARNESS_PLANNER_NGL": "40",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    cmd = ta.server_cmd(8091, 40960, Path("m.gguf"), Path("p.gguf"),
                        ub=256, b=8192, kv="q8_0", mtp=True, ngl=99, npar=3)
    s = " ".join(cmd)

    def has(flag, value):
        i = cmd.index(flag)
        assert cmd[i + 1] == value, (flag, cmd[i + 1], value)

    has("-c", "8192"); has("-ub", "128"); has("-b", "2048"); has("-ngl", "50")
    has("-fa", "off"); has("--fit", "on"); has("-ctk", "q8_0"); has("-ctv", "q4_0")
    has("-dev", "ROCm1"); has("-mg", "1"); has("--cache-ram", "64")
    has("--host", "0.0.0.0"); has("--port", "8091"); has("-np", "3")
    has("--slot-prompt-similarity", "0.7"); has("--spec-type", "draft-mtp")
    has("--spec-draft-n-max", "4"); has("--spec-draft-p-min", "0.3")
    has("--ple", "p.gguf")
    assert "--jinja" not in cmd
    assert cmd[-4:] == ["--no-mmap", "--threads", "4"] or "--no-mmap" in s
    assert "--threads" in s
    # planner command uses planner-prefixed overrides, not executor ones
    pcmd = ta.server_cmd(8092, 12288, Path("plan.gguf"), None, ub=128, b=2048, kv="q8_0",
                         mtp=False, ngl=99, npar=1)
    assert pcmd[pcmd.index("-c") + 1] == "12288"
    assert pcmd[pcmd.index("-ub") + 1] == "64"
    assert pcmd[pcmd.index("-b") + 1] == "1024"
    assert pcmd[pcmd.index("-ctk") + 1] == "f16"
    assert pcmd[pcmd.index("-ngl") + 1] == "40"


def test_post_sampling_env_overrides(monkeypatch):
    captured = {}

    class _Resp:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self.body

    def fake_urlopen(req, timeout=60):
        captured["body"] = json.loads(req.data.decode())
        return _Resp(json.dumps({"content": "ok", "timings": {}}).encode())

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    # defaults
    ta._post(8091, "p", 5)
    b = captured["body"]
    assert b["temperature"] == 0.0 and b["top_k"] == 1
    assert "top_p" not in b and "seed" not in b
    # overrides
    monkeypatch.setenv("HARNESS_TEMPERATURE", "0.3")
    monkeypatch.setenv("HARNESS_TOP_K", "5")
    monkeypatch.setenv("HARNESS_TOP_P", "0.9")
    monkeypatch.setenv("HARNESS_SEED", "7")
    ta._post(8091, "p", 5)
    b = captured["body"]
    assert b["temperature"] == 0.3 and b["top_k"] == 5
    assert b["top_p"] == 0.9 and b["seed"] == 7


# ---------------------------------------------------------------------------
# planned changes, live events/questions, live alignment wait
# ---------------------------------------------------------------------------

def test_prompt_context_planned_changes_block_and_read(tmp_path):
    import prompt_context as pc
    assert pc.planned_changes_block("") == ""
    assert pc.planned_changes_block({"planned_changes": "  "}) == ""
    block = pc.planned_changes_block("# Plan\n- change TTL")
    assert block.startswith("USER PLANNED CHANGES")
    assert "# Plan\n- change TTL" in block
    assert block.endswith("\n\n")
    assert pc.planned_changes_block({"planned_changes": "dict plan"}).endswith("dict plan\n\n")
    f = tmp_path / "plan.md"
    f.write_text("  do X  \n", encoding="utf-8")
    assert pc.read_planned_changes(f) == "do X"
    assert pc.read_planned_changes(tmp_path / "none.md") == ""
    assert pc.read_planned_changes(None) == ""


def test_events_emit_and_live_questions_files(tmp_path, monkeypatch):
    import events
    for k in ("HARNESS_EVENTS_PATH", "HARNESS_QUESTIONS_PATH"):
        monkeypatch.delenv(k, raising=False)
    ep, qp = tmp_path / "e.jsonl", tmp_path / "q.json"
    events.configure(ep, qp)
    try:
        events.emit("run_start", task="ls3", planned_changes_chars=5)
        qs = [{"id": "Q1", "text": "Which TTL?", "why": "ambiguous",
               "options": ["60", "300"], "default": "300", "item": "R2",
               "quote": "Honour TTL"}]
        events.set_questions(qs, "pending")
        recs = [json.loads(line) for line in ep.read_text(encoding="utf-8").splitlines()]
        assert recs[0]["event"] == "run_start" and recs[0]["task"] == "ls3"
        assert recs[0]["planned_changes_chars"] == 5
        assert "ts" in recs[0]
        assert recs[1]["event"] == "questions" and recs[1]["status"] == "pending"
        assert recs[1]["ids"] == ["Q1"]
        data = json.loads(qp.read_text(encoding="utf-8"))
        assert data["status"] == "pending"
        assert data["questions"][0]["options"] == ["60", "300"]
        assert data["clarifications"][0] == {
            "id": "Q1", "question": "Which TTL?", "why": "ambiguous",
            "options": ["60", "300"], "default": "300", "answer": ""}
        events.set_questions(qs, "answered", answers={"Q1": "300"})
        data = json.loads(qp.read_text(encoding="utf-8"))
        assert data["status"] == "answered"
        assert data["clarifications"][0]["answer"] == "300"
        # env fallback paths
        ep2, qp2 = tmp_path / "e2.jsonl", tmp_path / "q2.json"
        monkeypatch.setenv("HARNESS_EVENTS_PATH", str(ep2))
        monkeypatch.setenv("HARNESS_QUESTIONS_PATH", str(qp2))
        events.configure()
        events.emit("ping")
        assert json.loads(ep2.read_text(encoding="utf-8"))["event"] == "ping"
        events.set_questions([{"id": "Q2", "text": "?"}])
        assert json.loads(qp2.read_text(encoding="utf-8"))["questions"][0]["id"] == "Q2"
    finally:
        events.configure(None, None)
        for p in (ep, qp, tmp_path / "e2.jsonl", tmp_path / "q2.json"):
            if p.exists():
                pass


# ---------------------------------------------------------------------------
# automatic codebase documentation generator
# ---------------------------------------------------------------------------

def test_docs_builder_generates_auto_docs_index_markdown_and_site(tmp_path):
    import contextlib
    import io
    import os
    import time
    import docs_builder as db

    repo = tmp_path / "repo"
    pkg = repo / "demo"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('"""Demo package."""\n', encoding="utf-8")
    (pkg / "mod.py").write_text(
        '"""Module docstring."""\n\n'
        'from dataclasses import dataclass\n\n'
        '@dataclass\n'
        'class Item:\n'
        '    name: str\n'
        '    count: int = 0\n\n'
        'def documented(x: int) -> str:\n'
        '    """Returns a string for x."""\n'
        '    return str(x)\n\n'
        'def undocumented(a, b=2):\n'
        '    return a + b\n\n'
        'class Worker:\n'
        '    def run(self, job):\n'
        '        return job\n',
        encoding="utf-8",
    )
    out = tmp_path / "docs"
    summary = db.build_docs(repo, out, package="demo", title="Demo Docs")
    assert (out / "index.html").exists()
    assert (out / "API_REFERENCE.md").exists()
    assert (out / "docs_index.json").exists()
    assert summary["stats"]["modules"] == 2
    assert summary["stats"]["classes"] == 2
    assert summary["stats"]["generated"] >= 3
    assert summary["stats"]["documented"] >= 2
    data = db.load_docs_index(out)
    assert data["meta"]["title"] == "Demo Docs"
    mod = next(m for m in data["modules"] if m["path"] == "demo/mod.py")
    assert mod["doc"] == "Module docstring."
    assert mod["generated"] is False
    assert mod["source"].startswith('"""Module docstring."""')
    item = next(c for c in mod["classes"] if c["name"] == "Item")
    assert item["generated"] is True
    assert "field" in item["summary"].lower()
    assert [f["name"] for f in item["fields"]] == ["name", "count"]
    assert item["fields"][1]["default"] == "0"
    worker = next(c for c in mod["classes"] if c["name"] == "Worker")
    assert worker["generated"] is True
    assert any(m["name"] == "run" and m["generated"] for m in worker["methods"])
    documented = next(f for f in mod["functions"] if f["name"] == "documented")
    assert documented["generated"] is False
    assert documented["doc"].startswith("Returns a string")
    assert documented["returns"] == "str"
    undocumented = next(f for f in mod["functions"] if f["name"] == "undocumented")
    assert undocumented["generated"] is True
    assert "a" in undocumented["summary"] and "b" in undocumented["summary"]
    assert undocumented["signature"].startswith("def undocumented(a, b = 2)")
    # generated website is self-contained, searchable, syntax-highlighted
    html_text = (out / "index.html").read_text(encoding="utf-8")
    assert "Demo Docs" in html_text and 'id="mod-demo-mod-py"' in html_text
    assert "class Item" in html_text and "tok-keyword" in html_text
    assert "window.DOC_SEARCH" in html_text and "undocumented" in html_text
    md = (out / "API_REFERENCE.md").read_text(encoding="utf-8")
    assert "Module docstring." in md and "class Item" in md
    assert "Auto-generated" in md and "documented" in md
    # staleness detection
    assert db.docs_need_refresh(repo, out, "demo") is False
    future = time.time() + 5
    os.utime(pkg / "mod.py", (future, future))
    assert db.docs_need_refresh(repo, out, "demo") is True
    # CLI entry point
    out2 = tmp_path / "docs2"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = db.main(["--repo", str(repo), "--package", "demo", "--out", str(out2)])
    assert rc == 0 and "documented 2 modules" in buf.getvalue()
    assert (out2 / "index.html").exists()


# ---------------------------------------------------------------------------
# complete agent transcript/action log
# ---------------------------------------------------------------------------

def test_agent_log_complete_transcript_jsonl_markdown_and_helpers(tmp_path, monkeypatch):
    import agent_log as alog
    for k in ("HARNESS_AGENT_LOG_PATH", "HARNESS_AGENT_LOG_MD"):
        monkeypatch.delenv(k, raising=False)
    out = tmp_path / "run.json"
    lp, mp = alog.configure(out)
    assert lp == out.with_suffix(".agent_log.jsonl")
    assert mp == out.with_suffix(".agent_log.md")
    assert alog.is_configured()
    long_text = "line one\n```python\nprint('kept fully')\n```\n" + ("detail " * 400)
    model_entries = alog.log_model(
        "planner", "D1 requirements", "{\"requirements\": [1]}",
        reasoning="thinking about the requirements", prompt_chars=123,
        timings={"prompt_n": 10, "predicted_n": 5}, extra={"attempt": 0})
    assert len(model_entries) == 2
    assert [e["kind"] for e in model_entries] == ["thought", "thought"]
    assert model_entries[0]["title"] == "D1 requirements — reasoning"
    assert model_entries[0]["text"] == "thinking about the requirements"
    assert model_entries[1]["title"] == "D1 requirements — output"
    assert model_entries[1]["text"] == "{\"requirements\": [1]}"
    assert model_entries[1]["data"]["prompt_chars"] == 123
    assert model_entries[1]["data"]["timings"]["predicted_n"] == 5
    alog.log_action("executor", "Tool request", text="read: a.py", phase=1,
                    data={"read": ["a.py"]})
    alog.log_action("executor", "Long output", text=long_text, phase=2)
    alog.log_system("Run started", text="hello")
    alog.log_error("validator", "Broken stage", text="oops")
    entries = alog.read_entries(lp)
    assert len(entries) == 6
    assert [e["seq"] for e in entries] == [1, 2, 3, 4, 5, 6]
    assert all("ts" in e and "role" in e and "kind" in e for e in entries)
    assert entries[2]["role"] == "executor" and entries[2]["phase"] == 1
    assert entries[3]["text"] == long_text  # never truncated
    assert entries[4]["title"] == "Run started" and entries[4]["kind"] == "system"
    assert entries[5]["kind"] == "error" and entries[5]["role"] == "validator"
    md = mp.read_text(encoding="utf-8")
    assert md.startswith("# Agent activity log")
    assert "D1 requirements — reasoning" in md
    assert "thinking about the requirements" in md
    assert "Tool request" in md and "read: a.py" in md
    assert "kept fully" in md and "~~~~" in md  # fenced-safe long block preserved
    text = alog.render_text(entries)
    assert "D1 requirements — output" in text
    assert "phase 2" in text and "read: a.py" in text
    export = tmp_path / "export.md"
    alog.write_markdown(export, entries, title="Custom transcript")
    assert export.read_text(encoding="utf-8").startswith("# Custom transcript")
    # malformed lines are ignored on read
    with open(lp, "a", encoding="utf-8") as fh:
        fh.write("{broken\n")
    assert len(alog.read_entries(lp)) == 6
    alog.reset()
    assert not alog.is_configured()
    assert alog.log_system("noop") is None
    # env fallback paths
    monkeypatch.setenv("HARNESS_AGENT_LOG_PATH", str(tmp_path / "env.jsonl"))
    monkeypatch.setenv("HARNESS_AGENT_LOG_MD", str(tmp_path / "env.md"))
    alog.configure()
    alog.log_system("Env test", text="via env")
    assert alog.read_entries(tmp_path / "env.jsonl")[0]["title"] == "Env test"
    assert "via env" in (tmp_path / "env.md").read_text(encoding="utf-8")
    alog.reset()


def test_post_sampling_and_reasoning_capture(monkeypatch):
    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({
                "content": "\"answer\": 1}",
                "reasoning_content": "private reasoning text",
                "timings": {"prompt_n": 10, "predicted_n": 3},
            }).encode()

    def fake_urlopen(req, timeout=60):
        captured["body"] = json.loads(req.data.decode())
        return _Resp()

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    result = ta._post(8091, "p", 5)
    assert result["content"] == "{\"answer\": 1}"
    assert result["reasoning"] == "private reasoning text"
    assert result["timings"]["predicted_n"] == 3


def test_chat_with_reads_logs_tool_requests_results_and_thoughts(tmp_path, monkeypatch):
    import agent_log as alog
    out = tmp_path / "chat.json"
    alog.configure(out)
    try:
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "mod.py").write_text("def value():\n    return 42\n", encoding="utf-8")
        calls = []

        def fake_post(port, prompt, n_predict, timeout=3600, draft_n=None):
            calls.append(prompt)
            if len(calls) == 1:
                return {"content": "{\"read\": [\"mod.py\"]}",
                        "tail": "{\"read\": [\"mod.py\"]}",
                        "timings": {"prompt_n": 10, "predicted_n": 2},
                        "reasoning": "I need to inspect mod.py"}
            return {"content": "{\"edits\": []}",
                    "tail": "{\"edits\": []}",
                    "timings": {"prompt_n": 25, "predicted_n": 2},
                    "reasoning": ""}

        monkeypatch.setattr(ta, "_post", fake_post)
        reply = ta.chat_with_reads(ws, 9, "system prompt", "user msg", 100,
                                   stage="Phase 1 edits", phase=1)
        assert reply["content"] == "{\"edits\": []}"
        assert len(calls) == 2
        entries = alog.read_entries(out.with_suffix(".agent_log.jsonl"))
        titles = [e["title"] for e in entries]
        assert "Phase 1 edits — reasoning" in titles
        assert "Phase 1 edits — output" in titles
        assert "Tool request — Phase 1 edits" in titles
        assert "Tool result — Phase 1 edits" in titles
        assert "Phase 1 edits — after tool result 1 — output" in titles
        assert all(e["role"] == "executor" and e["phase"] == 1 for e in entries)
        thought = next(e for e in entries if e["title"] == "Phase 1 edits — reasoning")
        assert thought["text"] == "I need to inspect mod.py"
        tool_req = next(e for e in entries if e["title"].startswith("Tool request"))
        assert tool_req["kind"] == "action" and "read: mod.py" in tool_req["text"]
        tool_res = next(e for e in entries if e["title"].startswith("Tool result"))
        assert "def value()" in tool_res["text"] and "return 42" in tool_res["text"]
        assert tool_res["data"]["read"] == ["mod.py"]
    finally:
        alog.reset()


def test_apply_edits_logs_applied_and_rejected_actions(tmp_path):
    import agent_log as alog
    out = tmp_path / "edit.json"
    alog.configure(out)
    try:
        ws = tmp_path / "ws"
        (ws / "whack26").mkdir(parents=True)
        (ws / "whack26" / "a.py").write_text("x = 1\n", encoding="utf-8")
        applied, rejected = ta.apply_edits(ws, [
            {"path": "whack26/a.py", "find": "x = 1", "replace": "x = 2"},
            {"path": "tests/test_hidden.py", "find": "", "replace": "x = 1\n"},
            {"path": "whack26/a.py", "find": "not present", "replace": "y = 2"},
        ])
        assert [x.replace(chr(92), "/") for x in applied] == ["whack26/a.py"]
        assert len(rejected) == 2
        entries = alog.read_entries(out.with_suffix(".agent_log.jsonl"))
        applied_e = [e for e in entries if e["title"] == "Edit applied"]
        rejected_e = [e for e in entries if e["title"] == "Edit rejected"]
        assert len(applied_e) == 1 and applied_e[0]["text"].replace(chr(92), "/") == "whack26/a.py"
        assert applied_e[0]["role"] == "executor"
        assert len(rejected_e) == 2
        assert all(e["role"] == "validator" for e in rejected_e)
        assert any("immutable" in e["text"] for e in rejected_e)
        assert any("find occurs 0x" in e["text"] for e in rejected_e)
    finally:
        alog.reset()


def test_chat_reasoning_uses_chat_template_and_captures_reasoning(monkeypatch):
    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({
                "timings": {"prompt_n": 12, "predicted_n": 34},
                "choices": [{"finish_reason": "stop", "message": {
                    "role": "assistant",
                    "content": '{"requirements":[{"id":"R1"}]}',
                    "reasoning_content": "think about requirements",
                }}],
            }).encode()

    def fake_urlopen(req, timeout=60):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode())
        return _Resp()

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.delenv("HARNESS_TOP_P", raising=False)
    monkeypatch.delenv("HARNESS_SEED", raising=False)
    res = ta.chat_reasoning(
        8091,
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        128, draft_n=3)
    body = captured["body"]
    assert captured["url"].endswith("/v1/chat/completions")
    assert body["messages"] == [{"role": "system", "content": "sys"},
                                {"role": "user", "content": "usr"}]
    assert body["max_tokens"] == 128
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["speculative.n_max"] == 3
    assert body["stream"] is False and body["cache_prompt"] is True
    assert res["content"].startswith('{"requirements"')
    assert res["reasoning"] == "think about requirements"
    assert res["timings"]["predicted_n"] == 34
    assert res["finish_reason"] == "stop"


def test_chat_for_design_env_switch_and_reasoning_budget(monkeypatch):
    seen = []

    def fake_reason(port, messages, n_predict, timeout=3600, draft_n=None):
        seen.append(("reason", port, messages, n_predict, draft_n))
        return {"content": "{}", "reasoning": "r", "timings": {}}

    def fake_raw(port, messages, n_predict, timeout=3600, draft_n=None):
        seen.append(("raw", port, messages, n_predict, draft_n))
        return {"content": "{}", "reasoning": "", "timings": {}}

    monkeypatch.setattr(ta, "chat_reasoning", fake_reason)
    monkeypatch.setattr(ta, "chat", fake_raw)
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    monkeypatch.setenv("HARNESS_DESIGN_REASONING", "1")
    monkeypatch.setenv("HARNESS_DESIGN_REASONING_EXTRA", "200")
    ta.chat_for_design(8092, msgs, 100, draft_n=2)
    assert seen[-1] == ("reason", 8092, msgs, 300, 2)
    monkeypatch.setenv("HARNESS_DESIGN_REASONING", "0")
    ta.chat_for_design(8092, msgs, 100, draft_n=2)
    assert seen[-1] == ("raw", 8092, msgs, 100, 2)


def test_default_server_sizing_and_slot_pool(monkeypatch):
    for k in ("HARNESS_CTX", "HARNESS_NP", "HARNESS_PLANNER", "HARNESS_KV", "HARNESS_MTP"):
        monkeypatch.delenv(k, raising=False)
    assert ta.DEFAULT_NP == 8
    assert ta.DEFAULT_SLOT_CTX == 32768
    assert ta.DEFAULT_CTX == 131072
    rt = ta.SharedRuntime.from_env(log=Path("unused"))
    assert rt.npar == 8 and rt.ctx == 131072
    # All 8 slots can hold worker attempts; planner calls borrow a free slot
    # when one exists, otherwise they use the caller's own worker slot.
    assert rt.planner == "self" and rt.max_workers == 8
    rt_model = ta.SharedRuntime(npar=8, planner="model", log=Path("unused"))
    assert rt_model.max_workers == 8
    pool = ta.SlotPool([0, 1, 2])
    leases = [pool.acquire() for _ in range(3)]
    assert sorted(l.slot for l in leases) == [0, 1, 2]
    assert pool.available == []
    try:
        pool.acquire(timeout=0.05)
        assert False, "expected TimeoutError with no free slots"
    except TimeoutError:
        pass
    leases[1].release()
    leases[1].release()  # idempotent
    assert pool.available == [1]
    with pool.acquire(timeout=0.05) as got:
        assert got == 1


def test_pinned_slot_is_sent_in_completion_requests(monkeypatch):
    captured = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"content": "\"ok\": 1}", "timings": {},
                               "choices": [{"message": {"content": "{}"}}]}).encode()

    def fake_urlopen(req, timeout=60):
        captured.append(json.loads(req.data.decode()))
        return _Resp()

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    ta.chat(8091, [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            5, slot=3)
    assert captured[-1]["id_slot"] == 3
    ta.chat_reasoning(8091, [{"role": "system", "content": "s"},
                             {"role": "user", "content": "u"}], 5, slot=2)
    assert captured[-1]["id_slot"] == 2
    ta._post(8091, "p", 5)
    assert "id_slot" not in captured[-1]


def test_attempts_aggregate_pass_k_and_token_cost():
    import attempts
    results = [
        {"ok": True, "outcome": "success_verified", "elapsed_s": 10.0,
         "two_agent": {"calls": [{"prompt_n": 100, "predicted_n": 20}],
                       "design": {"stages": {"requirements": {
                           "calls": [{"prompt_n": 50, "predicted_n": 10}]}}}}},
        {"ok": False, "outcome": "failed", "elapsed_s": 20.0,
         "two_agent": {"calls": [{"prompt_n": 200, "predicted_n": 30}]}},
    ]
    agg = attempts.aggregate_attempts(results)
    assert agg["attempts"] == 2 and agg["passed"] == 1 and agg["verified_successes"] == 1
    assert agg["pass_at_1"] is True and agg["pass_hat_k"] is False
    assert agg["outcomes"] == {"success_verified": 1, "failed": 1}
    assert agg["total_prompt_tokens"] == 350
    assert agg["total_predicted_tokens"] == 60
    assert agg["total_tokens"] == 410
    assert agg["tokens_per_success"] == 410.0
    assert agg["tokens_per_verified_success"] == 410.0
    assert agg["median_elapsed_s"] == 15.0 and agg["total_elapsed_s"] == 30.0
    all_ok = attempts.aggregate_attempts([
        {"outcome": "success_verified", "ok": True,
         "two_agent": {"calls": [{"prompt_n": 7, "predicted_n": 3}]}},
        {"outcome": "success_unverified", "ok": True}])
    assert all_ok["pass_hat_k"] is True and all_ok["passed"] == 2
    assert all_ok["verified_successes"] == 1
    assert all_ok["tokens_per_verified_success"] == 10.0
    empty = attempts.aggregate_attempts([])
    assert empty["attempts"] == 0 and empty["pass_at_1"] is False
    assert empty["pass_hat_k"] is False and empty["tokens_per_success"] is None


def test_thread_local_agent_log_and_events_isolated(tmp_path):
    import agent_log as alog
    import events as ev
    from concurrent.futures import ThreadPoolExecutor

    def worker(name):
        out = tmp_path / f"{name}.json"
        alog.configure(out)
        ev.configure(out.with_suffix(".events.jsonl"), out.with_suffix(".questions.json"))
        assert alog.current_paths() == (out.with_suffix(".agent_log.jsonl"),
                                        out.with_suffix(".agent_log.md"))
        for i in range(4):
            alog.log_system(f"{name}-{i}", text=name)
            ev.emit("ping", who=name, i=i)
        return name

    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            assert list(ex.map(worker, ["a", "b"])) == ["a", "b"]
        for name in ("a", "b"):
            out = tmp_path / f"{name}.json"
            entries = alog.read_entries(out.with_suffix(".agent_log.jsonl"))
            assert [e["seq"] for e in entries] == [1, 2, 3, 4]
            assert all(e["text"] == name for e in entries)
            evs = [json.loads(line) for line in
                   out.with_suffix(".events.jsonl").read_text(encoding="utf-8").splitlines()]
            assert len(evs) == 4 and all(e["who"] == name for e in evs)
    finally:
        alog.reset()


def test_parallel_attempts_use_isolated_workspaces_and_logs(tmp_path, monkeypatch):
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    import longscope_task as lt

    repo = tmp_path / "repo"
    (repo / "whack26").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "whack26" / "x.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests" / "test_x.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    (task_dir / "visible" / "test_v.py").write_text(
        "def test_v():\n    assert True\n", encoding="utf-8")
    ref = task_dir / "reference" / "whack26"
    ref.mkdir(parents=True)
    (ref / "x.py").write_text("x = 2\n", encoding="utf-8")
    monkeypatch.setattr(lt, "REPO", repo)
    monkeypatch.setattr(lt, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(lt, "run_gates", lambda ws, task, tag, integrity=None: {
        "visible": {"exit": 0, "tail": []}, "hidden": {"exit": 0, "tail": []}})
    args = argparse.Namespace(
        mode="reference", planner="model", protocol="single", plan_file=None,
        max_phases=None, oracle=False, oracle_strict=False,
        out=str(tmp_path / "out.json"), planned_changes=None, answers=None,
        extra_context=[])
    task = {"id": "t", "title": "t", "spec": ["x"], "required_files": ["whack26/x.py"],
            "phases": [{"id": 1, "goal": "x", "files": ["whack26/x.py"]}],
            "visible": True, "reference": True}

    def run_one(i):
        return lt._run_attempt(args, task, task_dir, "", None, None, None, i, 2)

    with ThreadPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(run_one, [0, 1]))
    assert len({r["workspace"] for r in results}) == 2
    assert [r["attempt"] for r in results] == [1, 2]
    assert all(r["ok"] for r in results)
    for r in results:
        assert r["timings"]["setup_s"] >= 0
        assert r["timings"]["final_gates_s"] >= 0
        assert r["timings"]["attempt_wall_s"] >= 0
    for r in results:
        ws = Path(r["workspace"])
        assert (ws / "whack26" / "x.py").read_text(encoding="utf-8") == "x = 2\n"
        out = tmp_path / f"out.attempt{r['attempt']}.json"
        assert out.exists() and json.loads(out.read_text(encoding="utf-8"))["attempt"] == r["attempt"]
        entries = lt._agent_log.read_entries(out.with_suffix(".agent_log.jsonl"))
        assert entries and entries[0]["data"]["attempt"] == r["attempt"]
        assert entries[-1]["data"].get("outcome") == "success_unverified"
        evs = [json.loads(line) for line in
               out.with_suffix(".events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert any(e["event"] == "run_end" for e in evs)
    assert lt._attempt_out_path(args.out, 0, 2).name == "out.attempt1.json"
    assert lt._attempt_out_path(args.out, 0, 1).name == "out.json"


def test_server_cmd_includes_slot_save_path(tmp_path):
    cmd = ta.server_cmd(8091, 262144, Path("m.gguf"), Path("p.gguf"),
                        mtp=True, npar=8, slot_save_path=tmp_path / "slots")
    line = " ".join(cmd)
    assert "--slot-save-path" in line
    assert str(tmp_path / "slots") in line
    assert (tmp_path / "slots").is_dir()


def test_server_cmd_backend_sampling_and_request_broker(monkeypatch):
    monkeypatch.delenv("HARNESS_BACKEND_SAMPLING", raising=False)
    cmd = ta.server_cmd(8091, 32768, Path("m.gguf"), Path("p.gguf"), mtp=True, npar=4)
    assert "-bs" not in cmd
    monkeypatch.setenv("HARNESS_BACKEND_SAMPLING", "1")
    assert "-bs" in ta.server_cmd(8091, 32768, Path("m.gguf"), Path("p.gguf"), npar=4)

    import time
    from concurrent.futures import ThreadPoolExecutor
    broker = ta.RequestBroker(9999, max_batch=4, window_ms=40)
    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(lambda i: broker.submit(lambda i=i: (time.sleep(0.01), i)[1]),
                              range(4)))
        assert res == [0, 1, 2, 3]
        s = broker.summary()
        assert s["submitted"] == 4 and s["max_batch_observed"] == 4
        assert s["batches"] == 1 and s["avg_batch"] == 4.0
    finally:
        broker.close()


def test_primed_base_slot_save_restore_helpers(monkeypatch):
    calls = {"post": [], "urls": []}

    class _Resp:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self.body).encode()

    def fake_post(port, prompt, n_predict, timeout=3600, draft_n=None, slot=None):
        calls["post"].append({"port": port, "prompt": prompt, "n_predict": n_predict,
                              "slot": slot})
        return {"content": "{x", "timings": {"prompt_n": 1234, "predicted_n": 1}}

    def fake_urlopen(req, timeout=60):
        calls["urls"].append(req.full_url)
        if "action=save" in req.full_url:
            return _Resp({"n_saved": 1234})
        if "action=restore" in req.full_url:
            return _Resp({"n_restored": 1234})
        return _Resp({"n_saved": 0})

    monkeypatch.setattr(ta, "_post", fake_post)
    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    saved = ta.prime_base_slot(8091, 2, "shared code prefix", "base_abc.bin")
    assert saved["ok"] is True and saved["prompt_n"] == 1234
    assert saved["save"]["n_tokens"] == 1234
    assert calls["post"][-1] == {"port": 8091, "prompt": "shared code prefix",
                                 "n_predict": 1, "slot": 2}
    restored = ta.restore_base_slot(8091, 5, "base_abc.bin")
    assert restored["ok"] is True and restored["n_tokens"] == 1234
    assert calls["urls"][-1].endswith("/slots/5?action=restore")
    assert calls["urls"][-2].endswith("/slots/2?action=save")
    # A failed save is reported without pretending success.
    monkeypatch.setattr(ta.urllib.request, "urlopen", lambda req, timeout=60: _Resp({"n_saved": 0}))
    bad = ta.prime_base_slot(8091, 2, "shared code prefix", "base_abc.bin")
    assert bad["ok"] is False


def test_slot_fork_helper_and_kv_unified_flag(monkeypatch):
    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"n_saved": 321}).encode()

    def fake_urlopen(req, timeout=60):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data.decode())
        return _Resp()

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    res = ta.slot_fork(8091, 3, 0)
    assert res["ok"] is True and res["n_tokens"] == 321
    assert seen["url"].endswith("/slots/3?action=fork")
    assert seen["body"] == {"from": 0}
    seen.clear()
    res = ta.slot_fork(8091, 4, 0, n_tokens=123)
    assert res["ok"] is True
    assert seen["body"] == {"from": 0, "n_tokens": 123}
    monkeypatch.setenv("HARNESS_KV_UNIFIED", "1")
    cmd = ta.server_cmd(8091, 262144, Path("m.gguf"), Path("p.gguf"), npar=8)
    assert "--kv-unified" in cmd
    monkeypatch.setenv("HARNESS_KV_UNIFIED", "0")
    assert "--kv-unified" not in ta.server_cmd(8091, 262144, Path("m.gguf"), Path("p.gguf"), npar=8)


def test_env_hygiene_disables_block_table_and_debug_by_default(monkeypatch):
    for k in ("LLAMA_KV_BLOCK_TABLE", "LLAMA_KV_BLOCK_TABLE_DEBUG", "LLAMA_KV_BLOCK_TABLE_COW",
              "LLAMA_KV_LIVE_EVICT_PAGES", "LLAMA_CTX_ARCHIVE_PAGES"):
        monkeypatch.setenv(k, "1")
    env = ta._env()
    assert "LLAMA_KV_BLOCK_TABLE" not in env
    assert "LLAMA_KV_BLOCK_TABLE_DEBUG" not in env
    assert "LLAMA_KV_BLOCK_TABLE_COW" not in env
    assert "LLAMA_KV_LIVE_EVICT_PAGES" not in env
    assert "LLAMA_CTX_ARCHIVE_PAGES" not in env
    monkeypatch.setenv("HARNESS_BLOCK_TABLE", "1")
    monkeypatch.setenv("HARNESS_ARCHIVE_PAGES", "1")
    monkeypatch.setenv("HARNESS_LIVE_EVICT_PAGES", "64")
    env = ta._env()
    assert env["LLAMA_KV_BLOCK_TABLE"] == "1"
    assert env["LLAMA_KV_BLOCK_TABLE_DEBUG"] == "1"
    assert env["LLAMA_KV_BLOCK_TABLE_COW"] == "1"
    assert env["LLAMA_KV_LIVE_EVICT_PAGES"] == "64"
    assert env["LLAMA_CTX_ARCHIVE_PAGES"] == "1"


def test_server_cmd_throughput_profile(monkeypatch):
    monkeypatch.delenv("HARNESS_PROFILE", raising=False)
    monkeypatch.delenv("HARNESS_UB", raising=False)
    monkeypatch.delenv("HARNESS_B", raising=False)
    monkeypatch.delenv("HARNESS_KV_UNIFIED", raising=False)
    monkeypatch.setenv("HARNESS_PROFILE", "throughput")
    cmd = ta.server_cmd(8091, 262144, Path("m.gguf"), Path("p.gguf"), npar=8)
    assert cmd[cmd.index("-ub") + 1] == "256"
    assert cmd[cmd.index("-b") + 1] == "16384"
    assert "--kv-unified" in cmd
    # explicit overrides still win
    monkeypatch.setenv("HARNESS_UB", "128")
    monkeypatch.setenv("HARNESS_B", "8192")
    monkeypatch.setenv("HARNESS_KV_UNIFIED", "0")
    cmd = ta.server_cmd(8091, 262144, Path("m.gguf"), Path("p.gguf"), npar=8)
    assert cmd[cmd.index("-ub") + 1] == "128"
    assert cmd[cmd.index("-b") + 1] == "8192"
    assert "--kv-unified" not in cmd


def test_warmup_server_prefills_erases_and_reports(monkeypatch):
    calls = {"post": [], "erase": []}

    def fake_post(port, prompt, n_predict, timeout=3600, draft_n=None, slot=None):
        calls["post"].append({"port": port, "n_predict": n_predict,
                               "slot": slot, "chars": len(prompt)})
        return {"content": "{x", "timings": {"prompt_n": 777}}

    def fake_slot_action(port, slot, action, filename, timeout=600.0):
        calls["erase"].append((slot, action))
        return {"ok": True}

    monkeypatch.setattr(ta, "_post", fake_post)
    monkeypatch.setattr(ta, "slot_action", fake_slot_action)
    res = ta.warmup_server(8091, slot=7, prompt="hello warmup")
    assert res["ok"] is True and res["prompt_n"] == 777
    assert calls["post"] == [{"port": 8091, "n_predict": 1, "slot": 7, "chars": 12}]
    assert calls["erase"] == [(7, "erase")]


def test_prime_base_for_slots_uses_fork_then_falls_back(monkeypatch):
    calls = {"prime": [], "fork": [], "restore": []}
    monkeypatch.setattr(ta, "prime_base_slot", lambda port, slot, prompt, filename, **kw: (
        calls["prime"].append((slot, kw.get("n_predict"))) or
        {"ok": True, "prompt_n": 100, "prime_s": 0.1, "save_s": 0.01}))
    monkeypatch.setattr(ta, "slot_fork", lambda port, dst, src, **kw: (
        calls["fork"].append((dst, src)) or {"ok": True, "n_tokens": 100}))
    monkeypatch.setattr(ta, "restore_base_slot", lambda port, slot, filename, **kw: (
        calls["restore"].append(slot) or {"ok": True, "n_tokens": 100}))
    res = ta.prime_base_for_slots(8091, 0, [1, 2, 3], "prompt", "base.bin", use_fork=True)
    assert res["ok"] and res["mode"] == "fork"
    assert calls["prime"] == [(0, 0)]
    assert calls["fork"] == [(1, 0), (2, 0), (3, 0)]
    assert calls["restore"] == []
    calls = {"prime": [], "fork": [], "restore": []}
    monkeypatch.setattr(ta, "slot_fork", lambda port, dst, src, **kw: {"ok": False, "error": "no"})
    res = ta.prime_base_for_slots(8091, 0, [1, 2], "prompt", "base.bin", use_fork=True)
    assert res["ok"] and res["mode"] == "restore"
    assert calls["restore"] == [1, 2]
    calls = {"prime": [], "fork": [], "restore": []}
    res = ta.prime_base_for_slots(8091, 0, [1, 2], "prompt", "base.bin", use_fork=False)
    assert res["ok"] and res["mode"] == "restore"
    assert calls["prime"] == [(0, 1)]
    assert calls["restore"] == [1, 2]


def test_shared_runtime_parent_slot_and_base_cache(monkeypatch):
    monkeypatch.delenv("HARNESS_PARENT_SLOT", raising=False)
    monkeypatch.delenv("HARNESS_ATTEMPT_PARENT_FORK", raising=False)
    rt = ta.SharedRuntime(npar=4, planner="model", log=Path("unused"))
    assert rt.parent_slot is None and rt.max_workers == 4
    monkeypatch.setenv("HARNESS_ATTEMPT_PARENT_FORK", "1")
    rt = ta.SharedRuntime(npar=4, planner="model", log=Path("unused"))
    assert rt.parent_slot == 3 and rt.max_workers == 3
    assert rt.pool.available == [0, 1, 2]
    monkeypatch.setenv("HARNESS_PARENT_SLOT", "1")
    rt = ta.SharedRuntime(npar=4, planner="model", log=Path("unused"))
    assert rt.parent_slot == 1 and rt.max_workers == 3
    assert rt.pool.available == [0, 2, 3]

    calls = {"prime": [], "fork": []}
    monkeypatch.setattr(ta, "prime_base_slot", lambda port, slot, prompt, filename, **kw: (
        calls["prime"].append((slot, kw.get("n_predict"))) or
        {"ok": True, "prompt_n": 2000, "prime_s": 0.5, "save_s": 0.01}))
    monkeypatch.setattr(ta, "slot_fork", lambda port, dst, src, **kw: (
        calls["fork"].append((dst, src)) or {"ok": True, "n_tokens": 2000}))
    f1 = rt.prime_and_fork_from_parent([0, 2], "shared prompt", "base.bin")
    assert f1["ok"] and f1["mode"] == "fork" and f1["cache_hit"] is False
    assert calls["prime"] == [(1, 0)]
    assert calls["fork"] == [(0, 1), (2, 1)]
    f2 = rt.prime_and_fork_from_parent([0], "shared prompt", "base.bin")
    assert f2["ok"] and f2["cache_hit"] is True
    assert calls["prime"] == [(1, 0)]  # reused parent prefill
    assert calls["fork"][-1] == (0, 1)


def test_harness_is_qwen4_only_for_planning(monkeypatch):
    import gui_config as gc
    monkeypatch.setenv("HARNESS_PLANNER", "model")
    rt = ta.SharedRuntime.from_env(log=Path("unused"))
    assert rt.planner == "self"
    rt2 = ta.SharedRuntime(npar=2, planner="model", log=Path("unused"))
    assert rt2.planner == "self"
    assert rt2.plan_up() is rt2.exec_proc
    assert gc.FIELDS_BY_KEY["HARNESS_PLANNER"]["choices"] == ["self"]
    assert f"HARNESS_{'PLAN'}_MODEL" not in gc.FIELDS_BY_KEY
    assert not hasattr(ta, "PLAN_MODEL")


def test_stage_gate_groups_parallel_branches_and_aborts():
    import threading, time
    gate = ta.StageGate(2, timeout=2.0)
    events = []
    lock = threading.Lock()

    def worker(i):
        gate.wait("survey")
        with lock:
            events.append((i, "survey"))
        time.sleep(0.02 * (2 - i))
        gate.wait("plan")
        with lock:
            events.append((i, "plan"))

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    assert all(not t.is_alive() for t in ts)
    # both branches enter the stage before either can leave it
    assert events[:2] == [(0, "survey"), (1, "survey")] or events[:2] == [(1, "survey"), (0, "survey")]
    assert events[2:] == [(0, "plan"), (1, "plan")] or events[2:] == [(1, "plan"), (0, "plan")]
    s = gate.summary()
    assert s["parties"] == 2 and s["waits"] == {"survey": 2, "plan": 2}
    assert s["broken"] is False and s["aborted"] is False

    gate2 = ta.StageGate(2, timeout=2.0)
    done = []
    t = threading.Thread(target=lambda: done.append(gate2.wait("survey")))
    t.start()
    time.sleep(0.05)
    t0 = time.time()
    gate2.abort()
    t.join(2)
    assert not t.is_alive() and done == [False]
    assert gate2.summary()["aborted"] is True
    assert time.time() - t0 < 1.0


def test_attempt_phase_sync_aligns_waves_and_releases_on_done():
    import threading, time
    sync = ta.AttemptPhaseSync(3, timeout=2.0)
    starts = {}
    lock = threading.Lock()

    def worker(i, phases):
        try:
            for wave in range(phases):
                assert sync.wait(i, wave) is True
                with lock:
                    starts[(i, wave)] = time.monotonic()
                # attempt 0 is deliberately slower in wave 0
                time.sleep(0.08 if (i == 0 and wave == 0) else 0.005)
        finally:
            sync.done(i)

    ts = [threading.Thread(target=worker, args=(i, n))
          for i, n in enumerate((3, 2, 1))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    assert all(not t.is_alive() for t in ts)
    # all three start wave 0 together
    w0 = [starts[(i, 0)] for i in range(3)]
    assert max(w0) - min(w0) < 0.05
    # attempt 0/1 start wave 1 together despite attempt 0's slower wave 0
    assert abs(starts[(0, 1)] - starts[(1, 1)]) < 0.05
    # attempt 2 finished after one wave; attempt 0 still gets its last wave
    assert (0, 2) in starts
    s = sync.summary()
    assert s["parties"] == 3 and s["done"] == [0, 1, 2] and s["active"] == []
    assert s["waits"] == {"0": 3, "1": 2, "2": 1}
    assert s["released_waves"] == [0, 1, 2]
    assert s["broken"] is False and s["aborted"] is False

    sync2 = ta.AttemptPhaseSync(2, timeout=2.0)
    out = []
    t = threading.Thread(target=lambda: out.append(sync2.wait(0, 0)))
    t.start()
    time.sleep(0.03)
    sync2.abort()
    t.join(2)
    assert not t.is_alive() and out == [False]


def test_attempt_phase_sync_aligns_inner_stages_across_attempts():
    import threading, time
    from concurrent.futures import ThreadPoolExecutor
    sync = ta.AttemptPhaseSync(2, timeout=2.0)
    starts = {}
    lock = threading.Lock()
    stages = ("survey", "plan", "act", "tests")

    def branch(attempt, bi, wave):
        for stage in stages:
            assert sync.stage_wait(attempt, wave, stage) is True
            with lock:
                starts[(wave, stage, attempt, bi)] = time.monotonic()
            time.sleep(0.03 if (attempt == 0 and bi == 1 and stage == "survey") else 0.002)

    def attempt(i, wave_branches):
        try:
            for wave, n in enumerate(wave_branches):
                assert sync.begin_wave(i, wave, n) == (3 if wave == 0 else 2)
                with ThreadPoolExecutor(max_workers=n) as ex:
                    list(ex.map(lambda b: branch(i, b, wave), range(n)))
        finally:
            sync.done(i)

    t0 = threading.Thread(target=attempt, args=(0, [2, 2]))
    t1 = threading.Thread(target=attempt, args=(1, [1]))
    t0.start()
    t1.start()
    t0.join(5)
    t1.join(5)
    assert not t0.is_alive() and not t1.is_alive()
    # wave 0 survey aligns all 3 branches from both attempts
    w0 = [v for (w, st, a, b), v in starts.items() if w == 0 and st == "survey"]
    assert len(w0) == 3 and max(w0) - min(w0) < 0.05
    # wave 0 plan also aligns after the slow branch finishes survey
    p0 = [v for (w, st, a, b), v in starts.items() if w == 0 and st == "plan"]
    assert len(p0) == 3 and max(p0) - min(p0) < 0.05
    # attempt 1 ended after wave 0; attempt 0's wave 1 still aligns its 2 branches
    w1 = [v for (w, st, a, b), v in starts.items() if w == 1 and st == "survey"]
    assert len(w1) == 2 and max(w1) - min(w1) < 0.05
    s = sync.summary()
    assert s["stage_waits"]["survey"] == 5 and s["stage_waits"]["tests"] == 5
    assert s["released_waves"] == [0, 1] and s["broken"] is False


def test_context_handle_client_helpers(monkeypatch):
    seen = []

    class _Resp:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self.body).encode()

    def fake_urlopen(req, timeout=60):
        body = json.loads(req.data.decode()) if req.data else None
        seen.append((req.full_url, body))
        if "context_create" in req.full_url:
            return _Resp({"context_id": "base", "n_tokens": 1821, "id_slot": 0})
        if "action=fork" in req.full_url:
            return _Resp({"context_id": "branch1", "n_tokens": 1821, "n_saved": 1821})
        return _Resp({"content": " hello", "timings": {"prompt_n": 12, "predicted_n": 8}})

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    rec = ta.context_create(8091, 0, "base", "shared prefix")
    assert rec["ok"] is True and rec["n_tokens"] == 1821 and rec["context_id"] == "base"
    assert seen[-1][0].endswith("/slots/0?action=context_create")
    assert seen[-1][1] == {"context_id": "base", "prompt": "shared prefix"}
    fr = ta.context_fork(8091, 1, "base", "branch1")
    assert fr["ok"] is True and fr["context_id"] == "branch1"
    assert seen[-1][0].endswith("/slots/1?action=fork")
    assert seen[-1][1] == {"from_context": "base", "context_id": "branch1"}
    res = ta.post_context_suffix(8091, "branch1", "suffix", 8)
    assert res["timings"]["prompt_n"] == 12
    assert seen[-1][0].endswith("/completion")
    assert seen[-1][1]["context_id"] == "branch1"
    assert seen[-1][1]["suffix"] == "suffix"
    assert "prompt" not in seen[-1][1]


def test_context_manager_client_helpers(monkeypatch):
    seen = []

    class _Resp:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self.body).encode()

    def fake_urlopen(req, timeout=60):
        body = json.loads(req.data.decode()) if req.data else None
        seen.append((req.get_method(), req.full_url, body))
        if req.full_url.endswith("/contexts") and req.get_method() == "GET":
            return _Resp({"contexts": [{"context_id": "base", "slot": 0, "parked": False,
                                        "parked_seq": -1, "archived": False, "archived_bytes": 0,
                                        "spilled": False},
                                       {"context_id": "old", "slot": -1, "parked": False,
                                        "parked_seq": -1, "archived": True, "archived_bytes": 102},
                                       {"context_id": "cold", "slot": -1, "parked": False,
                                        "parked_seq": -1, "archived": False, "spilled": True}],
                          "radix": {"nodes": 17, "hits": 2, "shared_tokens": 1280},
                          "context_pool": {"parked": 0, "parked_seq_capacity": 4,
                                           "parks": 1, "attaches": 2, "archived": 1,
                                           "archives": 3, "unarchives": 2,
                                           "archive_bytes": 102, "archive_unique_bytes": 64,
                                           "archive_saved_bytes": 38, "archive_page_size": 65536,
                                           "host_archive": True}})
        if body and body.get("action") == "create":
            return _Resp({"context_id": "base", "slot": 3, "spilled": False, "n_tokens": 50})
        if body and body.get("action") == "fork":
            return _Resp({"context_id": "b1", "slot": 4, "spilled": False, "n_tokens": 50})
        if body and body.get("action") == "delete":
            return _Resp({"context_id": "b1", "deleted": True})
        return _Resp({})

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    listed = ta.contexts_list(8091)
    assert listed["ok"] and listed["contexts"][0]["context_id"] == "base"
    assert listed["radix"]["hits"] == 2 and listed["radix"]["shared_tokens"] == 1280
    assert listed["context_pool"]["parked_seq_capacity"] == 4
    assert listed["context_pool"]["attaches"] == 2
    assert listed["context_pool"]["archive_bytes"] == 102
    assert listed["context_pool"]["archive_unique_bytes"] == 64
    assert listed["context_pool"]["archive_saved_bytes"] == 38
    assert listed["context_pool"]["archive_page_size"] == 65536
    assert listed["context_pool"]["host_archive"] is True
    states = {c["context_id"]: c for c in listed["contexts"]}
    assert states["old"]["archived"] is True and states["old"]["archived_bytes"] == 102
    assert states["cold"]["spilled"] is True and states["cold"]["archived"] is False
    c = ta.context_create_managed(8091, "hello", "base")
    assert c["ok"] and c["slot"] == 3 and c["n_tokens"] == 50
    f = ta.context_fork_managed(8091, "base", "b1", n_tokens=100)
    assert f["ok"] and f["slot"] == 4
    d = ta.context_delete(8091, "b1")
    assert d["ok"] is True
    assert seen[0][0] == "GET" and seen[0][1].endswith("/contexts")
    assert seen[1][2] == {"action": "create", "prompt": "hello", "context_id": "base"}
    assert seen[2][2] == {"action": "fork", "from_context": "base",
                          "context_id": "b1", "n_tokens": 100}
    assert seen[3][2] == {"action": "delete", "context_id": "b1"}


def test_lru_evict_idle_slots_high_water_and_pins(monkeypatch):
    seen = []

    class _Resp:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self.body).encode()

    def fake_urlopen(req, timeout=60):
        seen.append((req.get_method(), req.full_url))
        if req.full_url.endswith("/contexts"):
            return _Resp({"contexts": [], "radix": {},
                          "context_pool": {"kv_used_cells": 90000,
                                           "kv_capacity_cells": 131072}})
        if req.full_url.endswith("/slots"):
            return _Resp([
                {"id": 0, "is_processing": True, "t_last_used": 1,
                 "n_prompt_tokens": 50000},
                {"id": 1, "is_processing": False, "t_last_used": 100,
                 "n_prompt_tokens": 20000},
                {"id": 2, "is_processing": False, "t_last_used": 50,
                 "n_prompt_tokens": 30000},
                {"id": 3, "is_processing": False, "t_last_used": 200,
                 "n_prompt_tokens": 10000},
                {"id": 4, "is_processing": False, "t_last_used": 10,
                 "n_prompt_tokens": 0},
            ])
        if "action=erase" in req.full_url:
            return _Resp({"n_erased": 1})
        return _Resp({})

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    out = ta.lru_evict_idle_slots(
        8091, pinned_slots=[1], high_water=0.6, low_water=0.4, max_evictions=8)
    assert out["ok"] and out["used_cells"] == 90000
    assert [e["slot"] for e in out["evicted"]] == [2, 3]
    assert all(e["ok"] for e in out["evicted"])
    assert any(u.endswith("/slots/2?action=erase") for _, u in seen)
    assert any(u.endswith("/slots/3?action=erase") for _, u in seen)
    assert not any("/slots/1?" in u or "/slots/0?" in u for _, u in seen)

    # reserve tokens lower the effective threshold and target
    seen.clear()
    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    out_res = ta.lru_evict_idle_slots(
        8091, pinned_slots=[1], high_water=0.6, low_water=0.4,
        reserve_tokens=50000)
    assert out_res["reserve_tokens"] == 50000
    assert [e["slot"] for e in out_res["evicted"]] == [2, 3]

    # below high water: no /slots or erase requests
    seen.clear()
    monkeypatch.setattr(ta.urllib.request, "urlopen", lambda req, timeout=60: _Resp(
        {"contexts": [], "radix": {},
         "context_pool": {"kv_used_cells": 1000, "kv_capacity_cells": 131072}}))
    out2 = ta.lru_evict_idle_slots(8091, high_water=0.8, low_water=0.65)
    assert out2["ok"] and out2["evicted"] == []
    assert len(seen) == 0

    # runtime method pins active leases and the parent slot
    captured = {}
    monkeypatch.setattr(ta, "lru_evict_idle_slots",
                        lambda port, pinned_slots=None, **kw: captured.update(
                            {"port": port, "pinned": set(pinned_slots or [])}) or {"ok": True})
    rt = ta.SharedRuntime(npar=3, planner="self", log=Path("unused"))
    rt.parent_slot = 2
    lease = rt.pool.acquire()
    try:
        rt.lru_evict_idle_slots(pinned_slots=[1])
        assert captured["port"] == rt.port
        assert {0, 1, 2}.issubset(captured["pinned"])
        assert rt.pool.leased == [lease.slot]
    finally:
        lease.release()


def test_context_create_radix_metrics_and_opt_out(monkeypatch):
    seen = []

    class _Resp:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self.body).encode()

    def fake_urlopen(req, timeout=60):
        body = json.loads(req.data.decode())
        seen.append(body)
        if body.get("radix") is False:
            return _Resp({"context_id": body["context_id"], "slot": 0, "n_tokens": 100,
                          "prompt_n": 100, "forked_from": None,
                          "radix_prefix_tokens": 0, "shared_tokens": 0})
        return _Resp({"context_id": body["context_id"], "slot": 1, "n_tokens": 100,
                      "prompt_n": 12, "forked_from": "base",
                      "radix_prefix_tokens": 64, "shared_tokens": 64})

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    hit = ta.context_create_managed(8099, "shared prefix + tail", "branch")
    assert hit["ok"] and hit["prompt_n"] == 12
    assert hit["forked_from"] == "base" and hit["shared_tokens"] == 64
    assert hit["radix_prefix_tokens"] == 64
    assert "radix" not in seen[0]
    off = ta.context_create_managed(8099, "shared prefix + tail", "plain", use_radix=False)
    assert off["ok"] and off["prompt_n"] == 100 and off["forked_from"] is None
    assert seen[1]["radix"] is False
