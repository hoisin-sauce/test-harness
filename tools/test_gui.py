"""Tests for the Qt6 harness GUI and its configuration model.

Run with the Qt venv:
    buildchain\\gui-venv\\Scripts\\python.exe -m pytest -q tools\\test_gui.py
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import gui_config as gc  # noqa: E402
import gui_highlight as gh  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    # The Qt GUI is scheduled for a full overhaul; keep non-GUI config/helper
    # tests runnable without PySide6 and skip only window/widget tests.
    pytest.importorskip("PySide6", reason="Qt GUI overhaul pending; PySide6 not installed")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    return app


@pytest.fixture
def win(qapp):
    import harness_gui as hg
    w = hg.MainWindow()
    yield w
    w.close()


def span_texts(text: str, spans) -> list[tuple[str, str]]:
    lines = text.splitlines()
    return [(kind, lines[ln][col:col + length]) for ln, col, length, kind in spans]


# ---------------------------------------------------------------------------
# flags / command / preview
# ---------------------------------------------------------------------------

def test_every_harness_env_flag_is_exposed():
    found: set[str] = set()
    for p in TOOLS.glob("*.py"):
        if p.name in ("gui_config.py", "harness_gui.py", "test_gui.py"):
            continue
        if p.name.startswith("_"):
            # Ad-hoc probe scripts are not harness runtime/GUI code; their
            # stdout labels (e.g. "HARNESS_PROMPT") are not env flags.
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for name in re.findall(r"HARNESS_[A-Z0-9_]+", txt):
            found.add(name)
    exposed = set(gc.ENV_KEYS) | set(gc.DERIVED_ENV_KEYS)
    missing = sorted(n for n in found if n not in exposed and not n.endswith("_"))
    assert not missing, f"harness env flags not exposed in GUI: {missing}"
    # the dynamic executor/planner prefix flags used by start()
    for k in ("HARNESS_CTX", "HARNESS_UB", "HARNESS_B", "HARNESS_NGL", "HARNESS_FA",
              "HARNESS_FIT", "HARNESS_JINJA", "HARNESS_CACHE_RAM", "HARNESS_DEV",
              "HARNESS_MG", "HARNESS_HOST", "HARNESS_CTK", "HARNESS_CTV",
              "HARNESS_PLANNER_CTX", "HARNESS_PLANNER_UB", "HARNESS_PLANNER_B",
              "HARNESS_PLANNER_KV", "HARNESS_PLANNER_NGL", "HARNESS_PLANNER_UNLOAD",
              "HARNESS_TEMPERATURE", "HARNESS_TOP_K", "HARNESS_TOP_P", "HARNESS_SEED"):
        assert k in exposed, k
    for k in ("HARNESS_ALIGN_WAIT_FILE", "HARNESS_ALIGN_WAIT_SEC"):
        assert k in gc.DERIVED_ENV_KEYS


def test_defaults_match_harness_defaults():
    cfg = gc.default_config()
    env = gc.env_for(cfg)
    assert env["HARNESS_CTX"] == "131072"
    assert env["HARNESS_UB"] == "256"
    assert env["HARNESS_B"] == "8192"
    assert env["HARNESS_NGL"] == "99"
    assert env["HARNESS_FA"] == "on"
    assert env["HARNESS_FIT"] == "off"
    assert env["HARNESS_KV"] == "q8_0"
    assert env["HARNESS_JINJA"] == "1"
    assert env["HARNESS_CACHE_RAM"] == "0"
    assert env["HARNESS_MTP"] == "1"
    assert env["HARNESS_DRAFT_N"] == "8"
    assert env["HARNESS_SURVEY_N"] == "400"
    assert env["HARNESS_DESIGN_SUPERVISOR"] == "1"
    assert env["HARNESS_TEMPERATURE"] == "0.0"
    assert env["HARNESS_TOP_K"] == "1"
    # blank optional flags are omitted so the harness falls back to its defaults
    assert "HARNESS_CTK" not in env and "HARNESS_CTV" not in env
    assert "HARNESS_TOP_P" not in env and "HARNESS_SEED" not in env
    # planned changes / live alignment defaults
    assert cfg["planned_changes"] == ""
    assert cfg["live_wait"] is True and cfg["live_wait_timeout"] == 600
    assert env["HARNESS_ALIGN_WAIT_SEC"] == "600"
    assert env["HARNESS_ALIGN_WAIT_FILE"].endswith(".live_answers.json")
    off = gc.env_for(dict(cfg, live_wait=False))
    assert "HARNESS_ALIGN_WAIT_FILE" not in off and "HARNESS_ALIGN_WAIT_SEC" not in off


def test_args_and_launch_command_roundtrip():
    cfg = gc.default_config()
    cfg.update({
        "use_gpuq": False, "task": "ls1", "mode": "reference", "planner": "scripted",
        "protocol": "two-agent", "output": "results/unit.json", "max_phases": 4,
        "oracle": False, "oracle_strict": True, "answers": "results/a.json",
        "extra_context": "whack26/research/base.py, whack26/research/cache.py",
        "planned_changes": "Refactor the cache TTL handling",
        "planned_changes_file": "results/unit_plan.md",
        "HARNESS_CTX": 8192, "HARNESS_FA": "off", "HARNESS_TEMPERATURE": 0.2,
        "HARNESS_SEED": "42",
    })
    args = gc.args_for(cfg)
    s = " ".join(args)
    assert args[0] == cfg["python_exe"]
    assert "--task ls1" in s and "--mode reference" in s
    assert "--planner scripted" in s and "--protocol two-agent" in s
    assert "--max-phases 4" in s and "--no-oracle" in s and "--oracle-strict" in s
    assert "--answers" in s and "a.json" in s
    assert "--planned-changes" in s and "unit_plan.md" in s
    assert s.count("--extra-context") == 2
    assert "whack26/research/base.py" in s and "whack26/research/cache.py" in s
    env = gc.env_for(cfg)
    assert env["HARNESS_CTX"] == "8192"
    assert env["HARNESS_FA"] == "off"
    assert env["HARNESS_TEMPERATURE"] == "0.2"
    assert env["HARNESS_SEED"] == "42"
    assert "HARNESS_TOP_P" not in env
    assert env["HARNESS_ALIGN_WAIT_FILE"].endswith("unit.live_answers.json")
    # gpuq wrapper
    cfg["use_gpuq"] = True
    cfg["job_name"] = "unit-job"
    cfg["timeout_s"] = 1234
    cfg["vram_mb"] = 0
    cmd = gc.launch_command(cfg)
    assert cmd[0].endswith("gpuq.cmd") and "submit" in cmd
    assert "--name" in cmd and "unit-job" in cmd
    assert "--timeout" in cmd and "1234" in cmd
    assert "--env" in cmd and "HARNESS_CTX=8192" in cmd
    assert "--" in cmd and cmd[cmd.index("--") + 1] == cfg["python_exe"]
    assert "--vram" not in cmd
    cfg["vram_mb"] = 9000
    assert "--vram" in gc.launch_command(cfg)
    prev = gc.preview_command(cfg)
    assert "set HARNESS_CTX=8192" in prev
    assert "gpuq" in prev.lower()


def test_planned_changes_helpers_and_prompt_block(tmp_path):
    cfg = gc.default_config()
    cfg["planned_changes_file"] = str(tmp_path / "plan.md")
    cfg["planned_changes"] = "# Plan\n- change TTL"
    p = gc.save_planned_changes(cfg)
    assert p == tmp_path / "plan.md"
    assert p.read_text(encoding="utf-8") == "# Plan\n- change TTL"
    from prompt_context import planned_changes_block, read_planned_changes
    block = planned_changes_block(cfg["planned_changes"])
    assert block.startswith("USER PLANNED CHANGES")
    assert "change TTL" in block
    assert planned_changes_block("") == ""
    assert read_planned_changes(p) == "# Plan\n- change TTL"
    assert read_planned_changes(None) == ""
    assert read_planned_changes(tmp_path / "missing.md") == ""


def test_input_preview_uses_all_inputs_and_tracks_context():
    cfg = gc.default_config()
    cfg.update({"task": "ls3", "protocol": "design", "HARNESS_CTX": 40960,
                "extra_context": "whack26/research/base.py,whack26/research/does_not_exist.py",
                "planned_changes": "Change cache TTL and add tests"})
    info = gc.build_input_preview(cfg, view="executor")
    text = info["text"]
    assert "You are the EXECUTOR" in text
    assert "===== FILE: whack26/research/cache.py =====" in text
    assert "===== FILE: whack26/research/base.py =====" in text
    assert "def cache_key" in text
    assert "USER PLANNED CHANGES" in text and "Change cache TTL and add tests" in text
    # base.py is extra context and is listed as included
    paths = [f["path"] for f in info["files"]]
    assert "whack26/research/cache.py" in paths
    assert "whack26/research/base.py" in paths
    assert any(p.startswith("tests/test_ls_visible_") for p in paths)
    assert "whack26/research/does_not_exist.py" in info["missing"]
    assert any("Missing files" in w for w in info["warnings"])
    assert all("lines" in f for f in info["files"])
    assert info["highlight_blocks"]
    assert info["tokens_est"] == (len(text) + 3) // 4
    assert info["ctx_tokens"] == 40960
    assert 0 < info["raw_usage_pct"] <= 100

    design = gc.build_input_preview(cfg, view="design")
    assert "Extract the requirements" in design["text"]
    assert "Honour TTL on read" in design["text"]  # spec line
    assert "USER PLANNED CHANGES" in design["text"]
    assert any(b.get("path", "").startswith("tests/") for b in design["highlight_blocks"])
    files_view = gc.build_input_preview(cfg, view="files")
    assert "# TASK SPEC" in files_view["text"] and "def cache_key" in files_view["text"]
    assert "Change cache TTL and add tests" in files_view["text"]

    small = dict(cfg, HARNESS_PACK_CAP=1500)
    capped = gc.build_input_preview(small, view="executor")
    assert capped["omitted_for_cap"] is True
    assert any("pack cap" in w for w in capped["warnings"])
    tiny = dict(cfg, HARNESS_CTX=100)
    over = gc.build_input_preview(tiny, view="executor")
    assert over["raw_usage_pct"] > 100
    assert any("exceeds context window" in w for w in over["warnings"])


def test_preview_highlight_blocks_cover_exactly_file_content():
    cfg = gc.default_config()
    cfg.update({"task": "ls3", "protocol": "design", "planned_changes": "# Plan\n- change `cache.py` TTL"})
    info = gc.build_input_preview(cfg, view="executor")
    text = info["text"]
    lines = text.splitlines()
    blocks = info["highlight_blocks"]
    paths = [b.get("path") for b in blocks if b.get("path")]
    assert "whack26/research/cache.py" in paths
    assert "whack26/research/pipeline.py" in paths
    assert any(b.get("lang") == "api" for b in blocks)
    spans = gh.prompt_spans(text, blocks=blocks)
    covered: set[int] = set()
    for b in blocks:
        if b.get("header") is not None:
            covered.add(int(b["header"]))
        covered.update(range(int(b["start"]), int(b["end"])))
    # Python keyword/name spans never leak into prose or the API index prose.
    leaked = [(ln, col, length, kind, lines[ln][col:col + length])
              for ln, col, length, kind in spans
              if kind in ("keyword", "defname", "classname", "builtin")
              and ln not in covered]
    assert leaked == []
    # Each block ends before the next header (no overrun into API INDEX / TASK).
    for b in blocks:
        if b.get("path") and b["end"] < len(lines):
            if b["end"] < len(lines) - 1:
                nxt = lines[b["end"]].strip()
                assert not nxt.startswith("def ") and not nxt.startswith("class "), nxt
    # API index signatures are highlighted as Python tokens.
    api_defs = [(lines[ln][col:col + length], kind) for ln, col, length, kind in spans
                if kind == "defname" and ln >= 990]
    assert any(name == "_utc_now" for name, _ in api_defs)
    # Planned changes markdown is highlighted outside file blocks.
    plan_line = next(i for i, line in enumerate(lines) if line.startswith("# Plan"))
    assert any(ln == plan_line and kind == "heading" for ln, _, _, kind in spans)
    # Design preview highlights embedded visible tests only inside their block.
    d = gc.build_input_preview(cfg, view="design")
    dlines = d["text"].splitlines()
    dspans = gh.prompt_spans(d["text"], blocks=d["highlight_blocks"])
    assert any(kind == "keyword" for _, _, _, kind in dspans)
    dcovered = set()
    for b in d["highlight_blocks"]:
        dcovered.update(range(int(b["start"]), int(b["end"])))
    assert not [s for s in dspans if s[3] == "keyword" and s[0] not in dcovered]
    # Files view highlights task spec/plan markdown.
    fv = gc.build_input_preview(cfg, view="files")
    fspans = gh.prompt_spans(fv["text"], blocks=fv["highlight_blocks"])
    fkinds = {k for *_, k in fspans}
    assert "heading" in fkinds and "bullet" in fkinds


# ---------------------------------------------------------------------------
# syntax highlighting scanners
# ---------------------------------------------------------------------------

def test_python_highlight_spans_accurate():
    text = (
        "@decorator\n"
        "def compute(x: int = 3) -> str:\n"
        "    # comment line\n"
        "    s = f\"value {x}\"\n"
        "    doc = \"\"\"multi\n"
        "line\"\"\"\n"
        "    return s  # tail\n"
    )
    spans = gh.python_spans(text)
    got = span_texts(text, spans)
    kinds = {(kind, txt) for kind, txt in got}
    assert ("keyword", "def") in kinds
    assert ("defname", "compute") in kinds
    assert ("builtin", "int") in kinds and ("builtin", "str") in kinds
    assert ("number", "3") in kinds
    assert ("comment", "# comment line") in kinds
    assert ("comment", "# tail") in kinds
    assert ("keyword", "return") in kinds
    assert ("decorator", "@decorator") in kinds
    assert ("string", "\"\"\"multi") in kinds and ("string", "line\"\"\"") in kinds
    # f-string parts are highlighted as strings; parts of comments never are keywords
    assert any(kind == "string" and col >= 8 for ln, col, length, kind in spans if ln == 3)
    lines = text.splitlines()
    for ln, col, length, kind in spans:
        if "#" in lines[ln][:col] and not lines[ln][col:col + length].startswith("#"):
            assert kind == "comment"


def test_python_highlight_class_self_and_fallback():
    text = "class ResearchCache:\n    def get(self, key):\n        return self.value\n"
    got = set(span_texts(text, gh.python_spans(text)))
    assert ("keyword", "class") in got
    assert ("classname", "ResearchCache") in got
    assert ("defname", "get") in got
    assert ("self", "self") in got
    # incomplete/truncated snippet uses the fallback scanner without raising
    broken = "def broken(x):\n    s = 'unterminated\n    return True\n"
    spans = gh.python_spans(broken)
    got2 = set(span_texts(broken, spans))
    assert ("keyword", "def") in got2 and ("keyword", "return") in got2
    assert any(kind == "string" for kind, _ in got2)


def test_json_highlight_spans_accurate():
    text = "{\n  \"name\": \"abc\",\n  \"n\": -12,\n  \"ok\": true,\n  \"s\": \"true 12\",\n  \"none\": null\n}\n"
    spans = gh.json_spans(text)
    got = span_texts(text, spans)
    assert ("key", "\"name\"") in got
    assert ("string", "\"abc\"") in got
    assert ("number", "-12") in got
    assert ("keyword", "true") in got and ("keyword", "null") in got
    # keywords/numbers inside string values are not mis-coloured
    line = text.splitlines()[4]
    line_spans = [(col, length, kind) for ln, col, length, kind in spans if ln == 4]
    assert [k for _, _, k in line_spans] == ["key", "string"]
    # the whole value is one string span (no keyword/number inside it)
    assert line[line_spans[1][0]:line_spans[1][0] + line_spans[1][1]] == chr(34) + "true 12" + chr(34)


def test_markdown_spans_headings_lists_inline_and_fences():
    text = (
        "# Planned changes\n"
        "- change `cache.py` **TTL**\n"
        "```python\n"
        "def f():\n"
        "    return 42\n"
        "```\n"
        "plain prose with def class words\n"
    )
    spans = gh.markdown_spans(text)
    got = span_texts(text, spans)
    assert ("heading", "# Planned changes") in got
    assert ("bullet", "-") in got
    assert ("code", "`cache.py`") in got
    assert ("bold", "**TTL**") in got
    assert ("code", "```") in got
    assert ("keyword", "def") in got and ("defname", "f") in got
    assert ("number", "42") in got
    assert not [x for x in got if x[0] in ("keyword", "defname") and "prose" in x[1]]


def test_other_language_highlighters():
    toml = "[tool]\nname = \"x\" # c\nflag = true\nn = 12\n"
    tgot = set(span_texts(toml, gh.toml_spans(toml)))
    assert ("label", "[tool]") in tgot and ("key", "name") in tgot
    assert ("comment", "# c") in tgot and ("keyword", "true") in tgot and ("number", "12") in tgot
    yml = "name: test\nenabled: true\nitems:\n  - one\n  - 2 # two\n"
    ygot = set(span_texts(yml, gh.yaml_spans(yml)))
    assert ("key", "name") in ygot and ("keyword", "true") in ygot and ("bullet", "-") in ygot
    csv_text = "name,count\n\"a,b\",12\nc,3.5\n"
    cgot = set(span_texts(csv_text, gh.csv_spans(csv_text)))
    assert ("key", "name") in cgot and ("key", "count") in cgot
    assert ("string", "\"a,b\"") in cgot and ("number", "12") in cgot
    html = "<a href=\"x\" class='y'>hi</a><!-- c -->\n"
    hgot = set(span_texts(html, gh.html_spans(html)))
    assert ("keyword", "a") in hgot and ("key", "href") in hgot
    assert ("string", "\"x\"") in hgot and ("comment", "<!-- c -->") in hgot
    sql = "SELECT id FROM t WHERE name = 'true' -- note\n"
    sgot = set(span_texts(sql, gh.sql_spans(sql)))
    assert ("keyword", "SELECT") in sgot and ("string", "'true'") in sgot
    assert ("comment", "-- note") in sgot
    assert not [x for x in sgot if x == ("keyword", "true")]
    sh = "# comment\n$x = \"hi\"\nif ($x) { return 1 }\n"
    shgot = set(span_texts(sh, gh.shell_spans(sh)))
    assert ("comment", "# comment") in shgot and ("string", "\"hi\"") in shgot
    assert ("keyword", "if") in shgot and ("number", "1") in shgot
    # dispatch by path
    for name, body in (("a.py", "def x(): pass\n"), ("b.json", '{"a": 1}\n'),
                       ("c.md", "# H\n"), ("d.toml", "k = 1\n"), ("e.csv", "h\n1\n"),
                       ("f.html", "<p>x</p>\n"), ("g.sql", "SELECT 1\n"),
                       ("h.ps1", "if ($x) { 1 }\n")):
        assert gh.spans_for_file(name, body), name
    assert gh.spans_for_file("unknown.xyz", "anything") == []


def test_prompt_spans_do_not_color_prose_keywords():
    text = ("TASK:\n"
            "Do not touch def or class words in prose; return True or 123 only in code.\n"
            "===== FILE: whack26/research/cache.py =====\n"
            "def f(x):\n"
            "    return x\n"
            "===== FILE: whack26/research/data.json =====\n"
            "{\"a\": true}\n"
            "===== FILE: tests/test_x.py =====\n"
            "class P:\n"
            "    pass\n")
    spans = gh.prompt_spans(text)
    lines = text.splitlines()
    for ln, col, length, kind in spans:
        if ln < 2:
            assert kind not in ("keyword", "defname", "classname", "builtin", "number"), (ln, kind)
    assert any(kind == "fileheader" for _, _, _, kind in spans)
    assert any(kind == "keyword" and lines[ln][col:col + length] == "def"
               for ln, col, length, kind in spans)
    assert any(kind == "classname" and lines[ln][col:col + length] == "P"
               for ln, col, length, kind in spans)
    assert any(kind == "key" for _, _, _, kind in spans)
    # explicit blocks stop highlighting before trailing prose
    block_text = ("===== FILE: a.py =====\n"
                  "def f():\n"
                  "    return 1\n"
                  "API INDEX:\n"
                  "def prose_word\n")
    bspans = gh.prompt_spans(block_text, blocks=[
        {"path": "a.py", "header": 0, "start": 1, "end": 3}])
    bgot = span_texts(block_text, bspans)
    assert ("keyword", "def") in bgot and ("defname", "f") in bgot
    assert not any(txt == "prose_word" for _, txt in bgot)
    assert not any(ln >= 3 and kind in ("keyword", "defname")
                   for ln, _, _, kind in bspans)


def test_changed_files_and_diff(tmp_path):
    baseline = tmp_path / "baseline"
    (baseline / "whack26" / "research").mkdir(parents=True)
    (baseline / "whack26" / "research" / "cache.py").write_text(
        "def a():\n    return 1\n", encoding="utf-8")
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    (task_dir / "visible" / "test_api.py").write_text(
        "def test_x():\n    assert 1 == 1\n", encoding="utf-8")
    ws = tmp_path / "ws"
    shutil.copytree(baseline, ws)
    (ws / "tests").mkdir()
    shutil.copy2(task_dir / "visible" / "test_api.py",
                 ws / "tests" / "test_ls_visible_test_api.py")
    assert gc.discover_changed_files(ws, task_dir, baseline) == []
    (ws / "whack26" / "research" / "cache.py").write_text(
        "def a():\n    return 2\n\ndef b():\n    return 3\n", encoding="utf-8")
    (ws / "tests" / "test_agent_phase1.py").write_text(
        "def test_new():\n    assert 1 + 1 == 2\n", encoding="utf-8")
    (ws / "tests" / "test_ls_visible_test_api.py").write_text(
        "def test_x():\n    assert 2 == 2\n", encoding="utf-8")
    files = {f["path"]: f for f in gc.discover_changed_files(ws, task_dir, baseline)}
    assert files["whack26/research/cache.py"]["status"] == "M"
    assert files["whack26/research/cache.py"]["added"] >= 1
    assert files["whack26/research/cache.py"]["removed"] >= 1
    assert files["tests/test_agent_phase1.py"]["status"] == "A"
    assert files["tests/test_ls_visible_test_api.py"]["status"] == "M"
    d = gc.compute_diff(ws, task_dir, "whack26/research/cache.py", baseline)
    assert "-    return 1" in d["diff"]
    assert "+    return 2" in d["diff"]
    assert "+def b():" in d["diff"]
    assert "baseline/whack26/research/cache.py" in d["diff"]
    (ws / "whack26" / "research" / "cache.py").unlink()
    files2 = {f["path"]: f for f in gc.discover_changed_files(ws, task_dir, baseline)}
    assert files2["whack26/research/cache.py"]["status"] == "D"


def test_baseline_repo_tests_not_reported_as_added(tmp_path):
    baseline = tmp_path / "baseline"
    (baseline / "whack26").mkdir(parents=True)
    (baseline / "tests").mkdir()
    (baseline / "tests" / "test_agent_loop.py").write_text(
        "def test_existing():\n    assert 1\n", encoding="utf-8")
    ws = tmp_path / "ws"
    shutil.copytree(baseline, ws)
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    assert gc.discover_changed_files(ws, task_dir, baseline) == []
    (ws / "tests" / "test_agent_loop.py").write_text(
        "def test_existing():\n    assert 2\n", encoding="utf-8")
    files = gc.discover_changed_files(ws, task_dir, baseline)
    assert len(files) == 1 and files[0]["path"] == "tests/test_agent_loop.py"
    assert files[0]["status"] == "M"


def test_result_summary_and_answers(tmp_path):
    result = {
        "task": "ls3", "mode": "agent", "ok": False,
        "outcome": "needs_clarification", "elapsed_s": 12.3,
        "workspace": str(tmp_path / "ws"),
        "outcome_detail": {"reasons": ["clarifying questions pending"]},
        "gates": {"visible": {"exit": 1}, "hidden": {"exit": 1}},
        "clarification_questions": [
            {"id": "Q1", "text": "Should invalidate match source?", "why": "ambiguous",
             "options": ["source", "key"], "default": None}],
        "two_agent": {"protocol": "design", "design": {
            "status": "needs_clarification", "rounds": 2, "elapsed_s": 9.0,
            "design": {"requirements": [1, 2], "tests": [1], "phases": [1]},
            "clarifications": []}},
    }
    p = tmp_path / "res.json"
    p.write_text(json.dumps(result), encoding="utf-8")
    s = gc.summarize_run_result(p)
    assert s and s["outcome"] == "needs_clarification"
    assert s["questions"][0]["id"] == "Q1"
    assert s["design_status"] == "needs_clarification"
    ans_path = gc.save_answers(tmp_path / "a.json", {"Q1": "source"}, s["questions"])
    data = json.loads(ans_path.read_text(encoding="utf-8"))
    assert data["clarifications"][0]["answer"] == "source"
    tpl = gc.answers_template(s["questions"])
    assert tpl["clarifications"][0]["answer"] == ""


# ---------------------------------------------------------------------------
# Qt widget tests (offscreen)
# ---------------------------------------------------------------------------

def test_gui_window_builds_all_tabs_and_flags(win, qapp):
    import harness_gui as hg
    assert win.tabs.count() == 8
    assert [win.tabs.tabText(i) for i in range(8)] == [
        "Run", "Flags", "Planned Changes", "Input & Context",
        "Alignment Questions", "Changes", "Agent Log", "Documentation"]
    assert win.docs_tree is not None and win.docs_view is not None
    assert win.docs_stats is not None and win.docs_filter is not None
    assert win.agent_log_list is not None and win.agent_log_detail is not None
    assert win.run_activity_label is not None and win.changes_live_label is not None
    # every declared field has a widget
    assert set(win.widgets) == set(gc.FIELDS_BY_KEY)
    assert win.planned_edit is not None and win.planned_count is not None
    assert win.file_tree is not None and win.alignment_feed is not None
    # changing a widget updates cfg and command preview
    win.widgets["HARNESS_CTX"].setValue(8192)
    qapp.processEvents()
    assert win.cfg["HARNESS_CTX"] == 8192
    assert "set HARNESS_CTX=8192" in win.cmd_preview.toPlainText()
    win.widgets["HARNESS_FA"].setCurrentIndex(win.widgets["HARNESS_FA"].findData("off"))
    qapp.processEvents()
    assert win.cfg["HARNESS_FA"] == "off"
    assert "set HARNESS_FA=off" in win.cmd_preview.toPlainText()
    # planned changes widget updates cfg, count, preview and highlighter
    win.planned_edit.setPlainText("# My plan\n- change cache TTL")
    qapp.processEvents()
    assert win.cfg["planned_changes"].startswith("# My plan")
    assert "chars" in win.planned_count.text()
    win.refresh_input_preview()
    assert "USER PLANNED CHANGES" in win.input_preview.toPlainText()
    assert any(ln == 0 and kind == "heading"
               for ln, _, _, kind in gh.markdown_spans(win.planned_edit.toPlainText()))
    assert win.planned_highlighter._by_line
    # preset round trip
    preset = win.cfg.copy()
    win.reset_defaults()
    assert win.cfg["HARNESS_CTX"] == 131072
    win._load_cfg_into_widgets(preset)
    assert win.cfg["HARNESS_CTX"] == 8192
    assert win.planned_edit.toPlainText().startswith("# My plan")


def test_gui_planned_tab_actions_and_live_wait_controls(win, qapp, tmp_path):
    win.widgets["planned_changes_file"].setText(str(tmp_path / "plan.md"))
    win._on_widget_changed("planned_changes_file")
    win._insert_plan_outline()
    assert "# Planned changes" in win.planned_edit.toPlainText()
    win.planned_edit.setPlainText("Do X then Y")
    qapp.processEvents()
    win._save_planned()
    saved = tmp_path / "plan.md"
    assert saved.read_text(encoding="utf-8") == "Do X then Y"
    assert "plan.md" in win.status_label.text()
    args = gc.args_for(win.cfg)
    assert "--planned-changes" in args
    assert any(str(a).endswith("plan.md") for a in args)
    win.live_wait_cb.setChecked(False)
    qapp.processEvents()
    assert win.cfg["live_wait"] is False
    env = gc.env_for(win.cfg)
    assert "HARNESS_ALIGN_WAIT_FILE" not in env
    assert "HARNESS_EVENTS_PATH" not in env  # internal plumbing only
    win.live_wait_spin.setValue(42)
    qapp.processEvents()
    assert win.cfg["live_wait_timeout"] == 42


def test_tree_is_hierarchical_with_collapsible_folders(win, qapp):
    tree = win.file_tree
    assert tree.topLevelItemCount() >= 3
    labels = [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())]
    assert "whack26" in labels and "tests" in labels and "task" in labels
    root = win._tree_rels["whack26"]
    assert root.childCount() > 0
    assert not root.icon(0).isNull()
    # folder collapse / expand works like a normal directory tree
    root.setExpanded(False)
    assert not root.isExpanded()
    root.setExpanded(True)
    assert root.isExpanded()
    # nested research folder contains subfolders and files
    research = win._tree_rels["whack26/research"]
    assert research.childCount() > 0
    assert research.data(0, hg_role()) == "folder"
    assert any(research.child(i).data(0, hg_role()) == "folder"
               for i in range(research.childCount()))
    research.setExpanded(False)
    assert not research.isExpanded()
    research.setExpanded(True)
    assert research.isExpanded()
    # required file checked, optional file unchecked, folder icons present
    cache = win._tree_rels["whack26/research/cache.py"]
    metrics = win._tree_rels["whack26/research/metrics.py"]
    assert cache.data(0, hg_role()) == "required"
    assert metrics.data(0, hg_role()) == "optional"
    from PySide6.QtCore import Qt
    assert cache.checkState(0) == Qt.Checked
    assert metrics.checkState(0) == Qt.Unchecked


def hg_role():
    from PySide6.QtCore import Qt
    return Qt.UserRole


def test_tree_checkbox_propagates_and_syncs_extra_context(win, qapp):
    from PySide6.QtCore import Qt
    research = win._tree_rels["whack26/research"]
    metrics = win._tree_rels["whack26/research/metrics.py"]
    cache = win._tree_rels["whack26/research/cache.py"]
    # check a single optional file
    metrics.setCheckState(0, Qt.Checked)
    qapp.processEvents()
    assert "whack26/research/metrics.py" in win.cfg["extra_context"]
    assert "whack26/research/metrics.py" in win.widgets["extra_context"].text()
    assert research.checkState(0) == Qt.PartiallyChecked
    # required files cannot be unchecked
    cache.setCheckState(0, Qt.Unchecked)
    qapp.processEvents()
    assert cache.checkState(0) == Qt.Checked
    # folder checkbox checks all optional descendants
    research.setCheckState(0, Qt.Checked)
    qapp.processEvents()
    checked = set(gc.split_extra_context(win.widgets["extra_context"].text()))
    assert "whack26/research/metrics.py" in checked
    assert "whack26/research/cache.py" not in checked  # required already packed
    assert cache.checkState(0) == Qt.Checked
    # unchecking the folder clears optional descendants but keeps required ones
    research.setCheckState(0, Qt.Unchecked)
    qapp.processEvents()
    assert metrics.checkState(0) == Qt.Unchecked
    assert cache.checkState(0) == Qt.Checked
    assert research.checkState(0) == Qt.PartiallyChecked
    assert "whack26/research/metrics.py" not in win.cfg["extra_context"]
    # Clear extra button clears all optionals
    win._set_all_extra(True)
    assert "whack26/research/metrics.py" in win.cfg["extra_context"]
    win._set_all_extra(False)
    assert win.cfg["extra_context"] == ""


def test_tree_filter_and_file_viewer_highlights(win, qapp):
    from PySide6.QtCore import Qt
    # filter keeps matching files and their ancestor folders visible
    win.file_filter.setText("metrics")
    qapp.processEvents()
    metrics = win._tree_rels["whack26/research/metrics.py"]
    assert not metrics.isHidden()
    assert not win._tree_rels["whack26/research"].isHidden()
    win.file_filter.setText("")
    qapp.processEvents()
    assert not metrics.isHidden()
    # Python file selection
    cache = win._tree_rels["whack26/research/cache.py"]
    win.file_tree.setCurrentItem(cache)
    qapp.processEvents()
    assert win.input_view_tabs.currentIndex() == 1
    assert "cache.py" in win.file_view_label.text()
    assert "def cache_key" in win.file_view.toPlainText()
    assert win.file_highlighter._by_line
    cache_spans = gh.spans_for_file("whack26/research/cache.py", win.file_view.toPlainText())
    assert any(kind == "defname" and txt == "cache_key"
               for kind, txt in span_texts(win.file_view.toPlainText(), cache_spans))
    # JSON task info selection gets JSON key spans
    win.file_tree.setCurrentItem(win._tree_rels["task/task.json"])
    qapp.processEvents()
    assert "task.json" in win.file_view_label.text()
    assert any(kind == "key" for entries in win.file_highlighter._by_line.values()
               for _, _, kind in entries)
    # Markdown task spec gets heading spans
    win.file_tree.setCurrentItem(win._tree_rels["task/spec.md"])
    qapp.processEvents()
    assert "spec.md" in win.file_view_label.text()
    assert any(ln == 0 and kind == "heading" for ln, col, length, kind in
               gh.markdown_spans(win.file_view.toPlainText()))
    # visible test file gets Python spans
    vis_rel = next(k for k in win._tree_rels if k.startswith("tests/test_ls_visible_"))
    win.file_tree.setCurrentItem(win._tree_rels[vis_rel])
    qapp.processEvents()
    assert "tests/" in win.file_view_label.text()
    assert win.file_view.toPlainText().strip()
    # selecting a folder does not replace the selected file view
    before = win.file_view.toPlainText()
    win.file_tree.setCurrentItem(win._tree_rels["whack26/research"])
    qapp.processEvents()
    assert win.file_view.toPlainText() == before


def test_gui_input_tab_preview_switches_and_highlighter(win, qapp):
    win.widgets["task"].setCurrentIndex(win.widgets["task"].findData("ls3"))
    win.widgets["extra_context"].setText("whack26/research/base.py")
    win.preview_view.setCurrentIndex(win.preview_view.findData("executor"))
    qapp.processEvents()
    win.refresh_input_preview()
    info = win.input_info
    assert info is not None
    paths = [f["path"] for f in info["files"]]
    assert "whack26/research/cache.py" in paths
    assert "whack26/research/base.py" in paths
    assert "You are the EXECUTOR" in win.input_preview.toPlainText()
    assert "% of context window used" in win.ctx_bar.format()
    assert win.ctx_bar.value() > 0
    assert win.input_highlighter._by_line
    # design preview switch
    win.preview_view.setCurrentIndex(win.preview_view.findData("design"))
    qapp.processEvents()
    assert "Extract the requirements" in win.input_preview.toPlainText()
    # files preview includes task spec + file blocks
    win.preview_view.setCurrentIndex(win.preview_view.findData("files"))
    qapp.processEvents()
    assert "# TASK SPEC" in win.input_preview.toPlainText()


def test_gui_alignment_tab_live_events_and_questions(win, qapp, tmp_path):
    out = tmp_path / "out.json"
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    win.running = True
    win._on_event({"event": "run_start", "task": "ls3", "mode": "agent",
                   "protocol": "design", "planned_changes_chars": 12, "ts": 1.0})
    win._on_event({"event": "alignment", "verdict": "questions", "issues": 0,
                   "questions": 2, "dropped": 0, "ts": 2.0})
    win._on_event({"event": "questions", "status": "pending", "count": 2,
                   "questions": [{"id": "Q1", "text": "Which TTL?"}, {"id": "Q2", "text": "Where?"}],
                   "ts": 3.0})
    win._on_event({"event": "alignment_wait", "timeout_s": 600, "file": str(tmp_path / "a.json"), "ts": 4.0})
    win._on_event({"event": "survey_unknowns", "phase": 1, "unknowns": ["Should cache evict?"], "ts": 5.0})
    feed = win.alignment_feed.toPlainText()
    assert "alignment verdict=questions" in feed
    assert "QUESTIONS (pending): Q1: Which TTL?" in feed
    assert "waiting for live answers" in feed
    assert "survey questions: Should cache evict?" in feed
    win._set_pending_questions([
        {"id": "Q1", "text": "Which TTL?", "why": "ambiguous", "options": ["60", "300"]},
        {"id": "Q2", "text": "Where?", "why": "scope", "options": []},
    ], status="pending")
    assert len(win.pending_questions) == 2
    assert win.tabs.tabText(win._align_tab_idx) == "Alignment Questions (2)"
    assert win.question_edits["Q1"] is not None
    # option button fills the answer field
    win.question_edits["Q1"].setText("300")
    win.question_edits["Q2"].setText("cache.py")
    win.cfg["live_wait"] = True
    win.live_wait_cb.setChecked(True)
    win._save_live_answers()
    lp = gc.live_answers_path(win.cfg)
    assert lp.exists()
    data = json.loads(lp.read_text(encoding="utf-8"))
    answers = {c["id"]: c["answer"] for c in data["clarifications"]}
    assert answers == {"Q1": "300", "Q2": "cache.py"}
    assert win.save_live_btn.isEnabled()
    assert "Answers saved" in win.align_status.text()
    assert "out.live_answers.json" in win.widgets["answers"].text()
    # answered event clears pending questions
    win._on_event({"event": "alignment_answers", "ids": ["Q1", "Q2"], "ts": 6.0})
    win._set_pending_questions([], status="answered")
    assert win.pending_questions == []
    assert win.tabs.tabText(win._align_tab_idx) == "Alignment Questions"


def test_gui_alignment_reads_questions_and_events_files(win, qapp, tmp_path):
    out = tmp_path / "run.json"
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    qfile = out.with_suffix(".questions.json")
    efile = out.with_suffix(".events.jsonl")
    qfile.write_text(json.dumps({
        "status": "pending",
        "questions": [{"id": "Q1", "text": "What TTL?"}],
        "clarifications": [{"id": "Q1", "question": "What TTL?", "answer": ""}],
    }), encoding="utf-8")
    efile.write_text(json.dumps({"ts": 10.0, "event": "design_start",
                                 "clarifications": 0, "planned_changes_chars": 5}) + "\n",
                     encoding="utf-8")
    win._questions_sig = None
    win._event_offset = 0
    win.alignment_feed.clear()
    win.refresh_alignment(force=True)
    from PySide6.QtWidgets import QLabel
    assert len(win.pending_questions) == 1
    assert win.question_edits["Q1"].placeholderText() == "Your answer"
    assert any("What TTL?" in lb.text()
               for lb in win.questions_host.findChildren(QLabel))
    assert "design start" in win.alignment_feed.toPlainText()
    # pending questions + running + live wait gives explicit waiting status
    win.running = True
    win.live_wait_cb.setChecked(True)
    win.refresh_alignment(force=True)
    assert "waiting for your answers" in win.align_status.text()
    assert "run.live_answers.json" in win.align_path_label.text()
    win.running = False
    # appending events only adds new lines (no duplicates)
    with open(efile, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": 11.0, "event": "design_result", "status": "aligned",
                             "rounds": 1, "requirements": 2, "tests": 1, "phases": 1}) + "\n")
    win.refresh_alignment()
    feed = win.alignment_feed.toPlainText()
    assert feed.count("design start") == 1
    assert "design result: status=aligned" in feed
    # answered status clears pending questions
    qfile.write_text(json.dumps({
        "status": "answered",
        "questions": [{"id": "Q1", "text": "What TTL?"}],
        "clarifications": [{"id": "Q1", "question": "What TTL?", "answer": "300"}],
    }), encoding="utf-8")
    win._questions_sig = None
    win.refresh_alignment(force=True)
    assert win.pending_questions == []
    assert "Answers received" in win.align_status.text()


def test_gui_alignment_summary_result_questions(win, qapp, tmp_path):
    out = tmp_path / "res.json"
    out.write_text(json.dumps({
        "task": "ls3", "mode": "agent", "ok": True,
        "outcome": "needs_clarification", "workspace": str(tmp_path),
        "clarification_questions": [{"id": "Q1", "text": "Pick one", "options": ["a", "b"]}],
        "two_agent": {"protocol": "design", "design": {"status": "needs_clarification",
                                                        "design": {}}},
    }), encoding="utf-8")
    win.load_demo(None, str(out))
    qapp.processEvents()
    assert len(win.pending_questions) == 1
    assert win.tabs.tabText(win._align_tab_idx) == "Alignment Questions (1)"
    assert win.answers_btn.isEnabled()
    assert "needs_clarification" in win.result_view.toPlainText()


def test_gui_changes_tab_diff_result_and_answers_dialog(win, qapp, tmp_path):
    import harness_gui as hg
    task_dir = gc.TASKS / "ls3"
    ws = tmp_path / "ws"
    shutil.copytree(gc.REPO / "whack26", ws / "whack26",
                    ignore=shutil.ignore_patterns("__pycache__"))
    cache_p = ws / "whack26" / "research" / "cache.py"
    cache = cache_p.read_text(encoding="utf-8")
    cache_p.write_text(cache + "\n# gui test change\n", encoding="utf-8")
    (ws / "tests").mkdir()
    shutil.copy2(task_dir / "visible" / "test_ls3_api.py",
                 ws / "tests" / "test_ls_visible_test_ls3_api.py")
    (ws / "tests" / "test_agent_phase1.py").write_text(
        "def test_gui():\n    assert 1 + 1 == 2\n", encoding="utf-8")
    result = {
        "task": "ls3", "mode": "agent", "ok": False,
        "outcome": "needs_clarification", "elapsed_s": 5.0, "workspace": str(ws),
        "outcome_detail": {"reasons": ["clarifying questions pending"]},
        "gates": {"visible": {"exit": 1}, "hidden": {"exit": 1}},
        "clarification_questions": [{"id": "Q1", "text": "Which column?",
                                     "options": ["source", "key"], "why": "ambiguous"}],
        "two_agent": {"protocol": "design", "design": {
            "status": "needs_clarification", "rounds": 1, "elapsed_s": 4.0,
            "design": {"requirements": [1], "tests": [1], "phases": [1]}}},
    }
    out = tmp_path / "res.json"
    out.write_text(json.dumps(result), encoding="utf-8")
    win.load_demo(str(ws), str(out))
    qapp.processEvents()
    assert win.changed_list.count() == 2
    items = [win.changed_list.item(i).text() for i in range(win.changed_list.count())]
    assert any("whack26/research/cache.py" in t for t in items)
    assert any("tests/test_agent_phase1.py" in t for t in items)
    win.selected_rel = "whack26/research/cache.py"
    win._diff_sig = None
    win._refresh_selected_diff()
    diff_text = win.diff_view.toPlainText()
    assert "# gui test change" in diff_text
    assert "baseline/whack26/research/cache.py" in diff_text or "baseline\\whack26\\research\\cache.py" in diff_text
    assert "OUTCOME: needs_clarification" in win.result_view.toPlainText()
    assert "Which column?" in win.result_view.toPlainText()
    assert win.answers_btn.isEnabled()
    dlg = hg.AnswersDialog(win.summary["questions"], str(tmp_path / "ans.json"), win)
    dlg.edits["Q1"].setText("source")
    assert dlg.edits["Q1"].text() == "source"
    dlg.close()


def test_gui_direct_launch_and_activity(win, qapp, tmp_path, monkeypatch):
    out = tmp_path / "out.json"
    win.widgets["use_gpuq"].setChecked(False)
    win.widgets["output"].setText(str(out))
    monkeypatch.setattr(gc, "args_for", lambda cfg: [sys.executable, "-c", "print('hello gui')"])
    win.start_run()
    assert win.running
    for _ in range(100):
        qapp.processEvents()
        win._tick()
        if not win.running:
            break
        time.sleep(0.03)
    assert not win.running
    act = win.activity_view.toPlainText()
    assert "hello gui" in act or "process exited rc=0" in act
    assert "Finished" in win.status_label.text()
    win._timer.stop()


def test_gui_gpuq_submit_and_cancel(win, qapp, tmp_path, monkeypatch):
    import harness_gui as hg

    class _R:
        returncode = 0
        stdout = "job-abcd1234\n"
        stderr = ""

    calls = []

    def fake_run(cmd, *a, **k):
        calls.append(list(cmd))
        return _R()

    monkeypatch.setattr(hg.subprocess, "run", fake_run)
    out = tmp_path / "out.json"
    win.widgets["use_gpuq"].setChecked(True)
    win.widgets["output"].setText(str(out))
    win.start_run()
    assert win.running and win.job_id == "job-abcd1234"
    assert any("submit" in c for c in calls)
    monkeypatch.setattr(win, "_api_job",
                        lambda jid: {"status": "succeeded", "exit_code": 0,
                                     "error": None, "log_path": None})
    win._tick()
    assert not win.running
    assert "succeeded" in win.activity_view.toPlainText()
    calls.clear()
    win.start_run()
    assert win.running
    win.stop_run()
    assert any("cancel" in c for c in calls)
    assert any("job-abcd1234" in c for c in calls)
    assert not win.running
    win._timer.stop()


def test_gui_screenshot_rendering(win, qapp, tmp_path):
    win.resize(1440, 900)
    win.show()
    qapp.processEvents()
    outdir = tmp_path / "shots"
    outdir.mkdir()
    files = []
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        qapp.processEvents()
        p_tmp = outdir / f"tab{i}.png"
        assert win.grab().save(str(p_tmp))
        files.append(p_tmp)
    assert all(p.exists() and p.stat().st_size > 3000 for p in files)


def test_pending_question_banner_auto_switch_and_plan_preview_jump(win, qapp, tmp_path):
    from PySide6.QtWidgets import QLabel
    out = tmp_path / "run.json"
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    qfile = out.with_suffix(".questions.json")
    qfile.write_text(json.dumps({
        "status": "pending",
        "questions": [{"id": "Q1", "text": "Which TTL?", "options": ["60", "300"]}],
        "clarifications": [{"id": "Q1", "question": "Which TTL?", "answer": ""}],
    }), encoding="utf-8")
    win.running = True
    win._questions_sig = None
    win._event_offset = 0
    win.tabs.setCurrentIndex(5)  # watching Changes when questions arrive
    win.refresh_alignment(force=True)
    assert len(win.pending_questions) == 1
    # questions pop out in the side panel while the current tab stays put
    assert win.tabs.currentIndex() == 5
    assert not win.question_dock.isHidden()
    assert win.question_dock.windowTitle() == "Alignment Questions (1)"
    for banner in (win.run_alignment_banner, win.changes_alignment_banner):
        assert not banner.isHidden()
        assert any("waiting" in lb.text() for lb in banner.findChildren(QLabel))
    # once pending is already known, refreshing does not yank the user around
    win.tabs.setCurrentIndex(5)
    win.refresh_alignment(force=True)
    assert win.tabs.currentIndex() == 5
    # the banner button focuses the side panel from any tab without changing tabs
    win.tabs.setCurrentIndex(0)
    win._go_to_alignment()
    assert win.tabs.currentIndex() == 0
    assert not win.question_dock.isHidden()
    # opening the Alignment feed tab also brings the panel back if pending
    win.question_dock.hide()
    win.tabs.setCurrentIndex(win._align_tab_idx)
    qapp.processEvents()
    assert not win.question_dock.isHidden()
    # planned changes -> jump to the highlighted model input preview
    win.tabs.setCurrentIndex(2)
    win.planned_edit.setPlainText("# Plan\n- change TTL")
    qapp.processEvents()
    win.plan_preview_btn.click()
    qapp.processEvents()
    assert win.tabs.currentIndex() == 3
    assert win.preview_view.currentData() == "design"
    assert win.input_view_tabs.currentIndex() == 0
    preview = win.input_preview.toPlainText()
    assert "USER PLANNED CHANGES" in preview and "change TTL" in preview
    # answered questions clear the tab counter and both banners
    win._set_pending_questions([], status="answered")
    assert win.tabs.tabText(win._align_tab_idx) == "Alignment Questions"
    assert win.run_alignment_banner.isHidden() and win.changes_alignment_banner.isHidden()
    assert win.question_dock.isHidden()
    win.running = False


# ---------------------------------------------------------------------------
# Modern editor theme/widgets + automatic codebase documentation
# ---------------------------------------------------------------------------

def test_modern_editor_widgets_and_theme(win, qapp):
    import gui_editor as ge
    from PySide6.QtGui import QTextCursor
    assert qapp.property("longscope_dark_theme") is True
    assert qapp.palette().base().color().name() == "#1e1e1e"
    assert "#007acc" in qapp.styleSheet()
    for editor in (win.planned_edit, win.input_preview, win.file_view, win.cmd_preview):
        assert isinstance(editor, ge.CodeEditor)
        assert editor.has_line_numbers()
        assert editor.line_number_area_width() > 0
    # gutter width grows with line count
    before = win.file_view.line_number_area_width()
    win.file_view.setPlainText("\n".join(f"x = {i}" for i in range(120)))
    qapp.processEvents()
    assert win.file_view.blockCount() == 120
    assert win.file_view.line_number_area_width() >= before
    # cursor status updates with line/column/language
    win._viewed_file_rel = "whack26/research/cache.py"
    win.file_view.setPlainText("a = 1\nb = 2\nc = 3")
    cur = win.file_view.textCursor()
    cur.movePosition(QTextCursor.MoveOperation.Down)
    cur.movePosition(QTextCursor.MoveOperation.Right)
    win.file_view.setTextCursor(cur)
    win._update_file_status()
    qapp.processEvents()
    assert "Ln 2, Col 2" in win.editor_status.text()
    assert "3 lines" in win.editor_status.text()
    assert "Python" in win.editor_status.text()
    # planned editor status tracks Markdown and lines
    win.planned_edit.setPlainText("one\ntwo")
    qapp.processEvents()
    assert "2 lines" in win.planned_status.text()
    assert "Markdown" in win.planned_status.text()
    # colored file-type icons + modern primary button property
    assert not win._tree_rels["whack26/research/cache.py"].icon(0).isNull()
    assert win.launch_btn.property("primary") is True
    assert win.status_bar is not None and "Harness" in win.sb_left.text()


def test_docs_tab_auto_generates_and_browses(win, qapp, tmp_path, monkeypatch):
    import harness_gui as hg
    out = tmp_path / "docs"
    win._docs_out = out
    win._docs_repo = gc.REPO
    win.tabs.setCurrentIndex(win._docs_tab_idx)
    qapp.processEvents()
    # auto-generated on first open (no manual build call)
    assert (out / "index.html").exists()
    assert (out / "API_REFERENCE.md").exists()
    assert (out / "docs_index.json").exists()
    assert win._docs_data is not None
    stats = win._docs_data["stats"]
    assert stats["modules"] >= 100
    assert stats["classes"] > 0 and stats["generated"] > 0
    assert "modules" in win.docs_stats.text() and "auto-generated" in win.docs_stats.text()
    assert win.docs_tree.topLevelItemCount() == 1
    root = win.docs_tree.topLevelItem(0)
    assert root.text(0) == "whack26" and root.childCount() > 0
    # cache module rendered with classes, docs, and highlighted source
    cache_item0 = win._docs_module_items["whack26/research/cache.py"]
    win.docs_tree.setCurrentItem(cache_item0)
    qapp.processEvents()
    assert win._docs_current_module == "whack26/research/cache.py"
    body = win.docs_view.toPlainText()
    assert "cache.py" in body and "ResearchCache" in body and "cache_key" in body
    assert win._docs_module_items["whack26/research/cache.py"] is not None
    # selecting a class shows its symbol page
    cls_item = win._docs_symbol_items[
        ("whack26/research/cache.py", "whack26.research.cache.ResearchCache")]
    win.docs_tree.setCurrentItem(cls_item)
    qapp.processEvents()
    assert win._docs_current_symbol.endswith("ResearchCache")
    sym_text = win.docs_view.toPlainText()
    assert "class ResearchCache" in sym_text and "__init__" in sym_text and "get" in sym_text
    assert win.docs_open_source_btn.isEnabled()
    # jump from docs back to the highlighted source file
    win.docs_open_source_btn.click()
    qapp.processEvents()
    assert win.tabs.currentIndex() == 3
    assert win._viewed_file_rel == "whack26/research/cache.py"
    assert "class ResearchCache" in win.file_view.toPlainText()
    assert "Python" in win.editor_status.text()
    # search/filter keeps matching module + symbol and hides unrelated modules
    win.tabs.setCurrentIndex(win._docs_tab_idx)
    win.docs_filter.setText("ResearchCache")
    qapp.processEvents()
    assert not win._docs_module_items["whack26/research/cache.py"].isHidden()
    assert win._docs_module_items["whack26/artifact.py"].isHidden()
    win.docs_filter.setText("")
    qapp.processEvents()
    assert not win._docs_module_items["whack26/artifact.py"].isHidden()
    # external buttons open the generated artifacts
    opened = []
    monkeypatch.setattr(hg.webbrowser, "open", lambda url: opened.append(url))
    win.docs_site_btn.click()
    win.docs_md_btn.click()
    assert len(opened) == 2
    assert opened[0].startswith("file:///") and opened[0].endswith("index.html")
    assert opened[1].endswith("API_REFERENCE.md")
