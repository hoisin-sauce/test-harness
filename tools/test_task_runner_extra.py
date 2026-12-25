"""Extra CPU-only edge-case tests for tools/longscope_task.py.

Complements test_harness.py / test_harness_gates.py / test_harness_repairs.py
without duplicating their assertions: plan validation, visible-test source
quoting, target selection, focus nodes, gate caching/timeouts, hidden snapshot
isolation, unresolved-phase helpers, wall-budget/fail-fast early results,
workspace helpers and the ls3 e2e wrapper's default environment.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402

_ENV_KEYS = (
    "HARNESS_FAIL_FAST_PHASE",
    "HARNESS_MAX_WALL_S",
    "HARNESS_DEADLINE_TS",
    "HARNESS_GATE_TIMEOUT_S",
    "HARNESS_FINAL_GATE_TIMEOUT_S",
    "HARNESS_PYTEST_XDIST",
    "HARNESS_EVENTS_PATH",
    "HARNESS_QUESTIONS_PATH",
    "HARNESS_AGENT_LOG_PATH",
    "HARNESS_AGENT_LOG_MD",
)


@pytest.fixture(autouse=True)
def _isolate_harness(monkeypatch):
    lt._GATE_CACHE.clear()
    lt._XDIST_CACHE.clear()
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(lt, "VISIBLE_TESTS", set())
    lt._agent_log.reset()
    lt._events.configure(None, None)
    yield
    lt._GATE_CACHE.clear()
    lt._XDIST_CACHE.clear()
    lt._agent_log.reset()
    lt._events.configure(None, None)


def _bump_mtime(path: Path, delta_ns: int = 1_000_000_000) -> None:
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + delta_ns))


def _events(out: Path) -> list[dict]:
    path = out.with_suffix(".events.jsonl")
    if not path.exists():
        return []
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _attempt_setup(tmp_path: Path, monkeypatch, *, args_overrides=None,
                   task_overrides=None):
    repo = tmp_path / "repo"
    (repo / "whack26" / "research").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "whack26" / "research" / "x.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "tests" / "test_x.py").write_text(
        "from whack26.research.x import X\n\n"
        "def test_x():\n    assert X == 1\n", encoding="utf-8")
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    (task_dir / "visible" / "test_v.py").write_text(
        "def test_v():\n    assert True\n", encoding="utf-8")
    ref = task_dir / "reference" / "whack26" / "research"
    ref.mkdir(parents=True)
    (ref / "x.py").write_text("X = 2\n", encoding="utf-8")
    monkeypatch.setattr(lt, "REPO", repo)
    monkeypatch.setattr(lt, "RUNS", tmp_path / "runs")
    opts = {
        "mode": "agent",
        "planner": "scripted",
        "protocol": "single",
        "plan_file": None,
        "max_phases": None,
        "oracle": False,
        "oracle_strict": False,
        "out": str(tmp_path / "out.json"),
        "planned_changes": None,
        "answers": None,
        "extra_context": [],
    }
    if args_overrides:
        opts.update(args_overrides)
    args = argparse.Namespace(**opts)
    task = {
        "id": "t",
        "title": "t",
        "spec": ["x"],
        "required_files": ["whack26/research/x.py"],
        "phases": [
            {"id": 1, "goal": "x", "files": ["whack26/research/x.py"]},
            {"id": 2, "goal": "y", "files": ["whack26/research/x.py"],
             "depends_on": [1]},
            {"id": 3, "goal": "z", "files": ["whack26/research/x.py"],
             "depends_on": [2]},
        ],
        "visible": True,
        "reference": True,
    }
    if task_overrides:
        task.update(task_overrides)
    return args, task, task_dir, Path(opts["out"])


# ---------------------------------------------------------------------------
# environment and timeout formatting helpers
# ---------------------------------------------------------------------------

def test_env_float_and_timeout_parsing(monkeypatch):
    assert lt._env_float("LT_MISSING_FLOAT", 1.5) == 1.5
    for raw, expected in (("", 2.0), ("   ", 2.0), ("not-a-number", 2.0),
                          ("2.25", 2.25), ("0", 0.0), ("-3.5", -3.5)):
        monkeypatch.setenv("LT_FLOAT", raw)
        assert lt._env_float("LT_FLOAT", 2.0) == expected
    for raw, expected in (("", 900), ("bad", 900), ("0", 900), ("-4", 900),
                          ("7", 7), ("7.0", 7), ("0.25", 0.25)):
        monkeypatch.setenv("LT_TIMEOUT", raw)
        got = lt._env_timeout("LT_TIMEOUT", 900)
        assert got == expected and type(got) is type(expected)


def test_env_bool_truthy_falsey_and_default(monkeypatch):
    monkeypatch.delenv("LT_BOOL", raising=False)
    assert lt._env_bool("LT_BOOL", True) is True
    assert lt._env_bool("LT_BOOL", False) is False
    for raw in ("", "  ", "0", "false", "FALSE", "no", "off", "  off  "):
        monkeypatch.setenv("LT_BOOL", raw)
        assert lt._env_bool("LT_BOOL", True) is False
    for raw in ("1", "true", "YES", "on", "enabled", "anything"):
        monkeypatch.setenv("LT_BOOL", raw)
        assert lt._env_bool("LT_BOOL", False) is True


def test_format_timeout_tail_blank_keep_dedup_and_limit():
    assert lt._format_timeout_tail(
        5, ["", "  ", "a", "b", "c"], limit=3) == [
            "GATE TIMEOUT after 5s", "b", "c"]
    lines = ["a", "E   x", "> line", "b", "c"]
    kept = ["E   x", "> line"]
    assert lt._format_timeout_tail(5, lines, keep=kept, limit=8) == [
        "GATE TIMEOUT after 5s", "E   x", "> line", "a", "b", "c"]
    many_lines = [f"l{i}" for i in range(10)]
    many_keep = [f"k{i}" for i in range(6)]
    tail = lt._format_timeout_tail(2, many_lines, keep=many_keep, limit=8)
    assert len(tail) == 8
    assert tail[:3] == ["GATE TIMEOUT after 2s", "k4", "k5"]


# ---------------------------------------------------------------------------
# xdist detection/arguments
# ---------------------------------------------------------------------------

def test_xdist_available_caches_rc_and_exception(tmp_path, monkeypatch):
    lt._XDIST_CACHE.clear()
    calls = []
    mode = {"rc": 1}

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if mode["rc"] == "raise":
            raise OSError("boom")
        class _Proc:
            returncode = mode["rc"]
        return _Proc()

    monkeypatch.setattr(lt.subprocess, "run", fake_run)

    py1 = tmp_path / "py1.exe"
    monkeypatch.setattr(lt, "PY", py1)
    assert lt._xdist_available() is False
    assert calls[0][0] == [str(py1), "-c", "import xdist"]
    assert calls[0][1]["timeout"] == 30
    assert calls[0][1]["stdout"] == subprocess.DEVNULL
    assert lt._xdist_available() is False
    assert len(calls) == 1
    assert lt._XDIST_CACHE[str(py1)] is False

    py2 = tmp_path / "py2.exe"
    monkeypatch.setattr(lt, "PY", py2)
    mode["rc"] = "raise"
    assert lt._xdist_available() is False
    assert len(calls) == 2
    assert lt._XDIST_CACHE[str(py2)] is False

    py3 = tmp_path / "py3.exe"
    monkeypatch.setattr(lt, "PY", py3)
    mode["rc"] = 0
    assert lt._xdist_available() is True
    assert lt._xdist_available() is True
    assert len(calls) == 3
    assert lt._XDIST_CACHE[str(py3)] is True


def test_xdist_workers_env_matrix_and_disable_skips_probe(monkeypatch):
    calls = []
    available = {"value": True}

    def fake_available():
        calls.append(1)
        return available["value"]

    monkeypatch.setattr(lt, "_xdist_available", fake_available)
    monkeypatch.delenv("HARNESS_PYTEST_XDIST", raising=False)
    assert lt._xdist_workers() == "auto"
    assert len(calls) == 1
    for raw, expected in (("AUTO", "auto"), ("true", "auto"), ("1", "auto"),
                          ("yes", "auto"), ("enable", "auto"),
                          ("enabled", "auto"), ("on", "auto"),
                          ("2", "2"), ("16", "16"), ("01", None),
                          ("2.0", None), ("-2", None), ("many", None)):
        monkeypatch.setenv("HARNESS_PYTEST_XDIST", raw)
        assert lt._xdist_workers() == expected
    before = len(calls)
    for raw in ("", "  ", "0", "off", "FALSE", "no", "disable", "disabled"):
        monkeypatch.setenv("HARNESS_PYTEST_XDIST", raw)
        assert lt._xdist_workers() is None
    assert len(calls) == before  # disabled values short-circuit before probing
    available["value"] = False
    monkeypatch.setenv("HARNESS_PYTEST_XDIST", "auto")
    assert lt._xdist_workers() is None
    monkeypatch.setenv("HARNESS_PYTEST_XDIST", "3")
    assert lt._xdist_workers() is None


def test_is_full_suite_and_pytest_args():
    for target in (None, "", ".", "tests", "tests/", "tests\\",
                   " tests/ ", "tests//"):
        assert lt._is_full_suite(target) is True
    for target in ("tests/test_x.py", "./tests", "tests/sub", "testsx",
                   "tests/test_x.py::test_a"):
        assert lt._is_full_suite(target) is False
    assert lt._pytest_args("tests/", "auto") == [
        str(lt.PY), "-m", "pytest", "-q", "-x", "--no-header",
        "-n", "auto", "tests/"]
    assert lt._pytest_args("tests/", "4") == [
        str(lt.PY), "-m", "pytest", "-q", "-x", "--no-header",
        "-n", "4", "tests/"]
    assert lt._pytest_args("tests/test_x.py", "auto") == [
        str(lt.PY), "-m", "pytest", "-q", "-x", "--no-header",
        "tests/test_x.py"]
    assert lt._pytest_args("tests/", None) == [
        str(lt.PY), "-m", "pytest", "-q", "-x", "--no-header", "tests/"]


def test_run_pytest_success_tail_timeout_limit_and_defaults(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    seen = []
    responses = [
        (0, [f"line{i}" for i in range(9)], 1.234),
        (0, [], 0.0),
        (-9, [f"t{i}" for i in range(1, 13)], 2.0),
    ]

    def fake_run(cmd, cwd, timeout, log):
        seen.append({"cmd": list(cmd), "cwd": Path(cwd), "timeout": timeout,
                     "log": Path(log)})
        return responses[len(seen) - 1]

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    monkeypatch.setenv("HARNESS_FINAL_GATE_TIMEOUT_S", "not-a-number")
    r1 = lt.run_pytest(ws, "tests/test_x.py")
    assert seen[0]["cwd"] == ws
    assert seen[0]["log"] == ws / ".gate-final.log"
    assert seen[0]["timeout"] == 900
    assert r1 == {"exit": 0, "s": 1.2, "timed_out": False,
                  "tail": ["line3", "line4", "line5", "line6", "line7",
                           "line8"]}

    r2 = lt.run_pytest(ws, "tests/test_x.py")
    assert r2["tail"] == [""] and r2["s"] == 0.0 and r2["exit"] == 0

    monkeypatch.setenv("HARNESS_PYTEST_XDIST", "0")
    r3 = lt.run_pytest(ws, "tests/", timeout=0.5)
    assert seen[2]["cmd"][-1] == "tests/"
    assert seen[2]["timeout"] == 0.5
    assert r3["exit"] == -9 and r3["timed_out"] is True and r3["s"] == 2.0
    assert r3["tail"][0] == "GATE TIMEOUT after 0.5s"
    assert len(r3["tail"]) == 8
    assert r3["tail"][1:] == [f"t{i}" for i in range(6, 13)]


# ---------------------------------------------------------------------------
# check_plan
# ---------------------------------------------------------------------------

def test_check_plan_fewer_than_three_phases(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "whack26" / "a.py").write_text("x = 1\n", encoding="utf-8")
    task = {"required_files": ["whack26/a.py"]}
    plan = {"invariants": ["R1"], "phases": [
        {"id": 1, "files": ["whack26/a.py"]},
        {"id": 2, "files": ["whack26/a.py"], "depends_on": [1]},
    ]}
    assert lt.check_plan(plan, task, ws) == ["plan has 2 phases, need >= 3"]
    assert lt.check_plan({"invariants": ["R1"]}, {"required_files": []},
                         ws) == ["plan has 0 phases, need >= 3"]


def test_check_plan_uses_supplied_two_phase_task_count(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("x = 1\n", encoding="utf-8")
    task = {
        "required_files": ["a.py"],
        "phases": [
            {"id": 1, "goal": "first", "files": ["a.py"]},
            {"id": 2, "goal": "second", "files": ["a.py"],
             "depends_on": [1]},
        ],
    }
    plan = {"invariants": ["I"], "phases": task["phases"]}
    assert lt.check_plan(plan, task, ws) == []
    one = {"invariants": ["I"], "phases": plan["phases"][:1]}
    assert lt.check_plan(one, task, ws) == ["plan has 1 phases, need >= 2"]


def test_check_plan_missing_files_and_required_files_allowance(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "existing.py").write_text("x = 1\n", encoding="utf-8")
    task = {"required_files": ["whack26/new.py"]}
    plan = {"invariants": ["I"], "phases": [
        {"id": 1, "files": ["existing.py"]},
        {"id": 2, "files": ["whack26/new.py"], "depends_on": [1]},
        {"id": 3, "files": ["missing.py"], "depends_on": [2]},
    ]}
    errs = lt.check_plan(plan, task, ws)
    assert errs == ["phase 3: file does not exist: missing.py"]


def test_check_plan_unknown_dependency_and_cycles(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "existing.py").write_text("x = 1\n", encoding="utf-8")
    task = {"required_files": ["existing.py"]}
    plan = {"invariants": ["I"], "phases": [
        {"id": 1, "files": ["existing.py"], "depends_on": [2]},
        {"id": 2, "files": ["existing.py"], "depends_on": [1]},
        {"id": 3, "files": ["existing.py"], "depends_on": [99]},
    ]}
    errs = lt.check_plan(plan, task, ws)
    assert "phase 3: unknown dependency 99" in errs
    cycles = [e for e in errs if e.startswith("dependency cycle:")]
    assert cycles in (["dependency cycle: [1, 2, 1]"],
                      ["dependency cycle: [2, 1, 2]"])
    self_plan = {"invariants": ["I"], "phases": [
        {"id": 10, "files": ["existing.py"], "depends_on": [10]},
        {"id": 11, "files": ["existing.py"]},
        {"id": 12, "files": ["existing.py"], "depends_on": [11]},
    ]}
    self_errs = lt.check_plan(self_plan, task, ws)
    assert "dependency cycle: [10, 10]" in self_errs


def test_check_plan_required_file_coverage_and_invariants(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("a = 1\n", encoding="utf-8")
    (ws / "b.py").write_text("b = 1\n", encoding="utf-8")
    task = {"required_files": ["a.py", "b.py"]}
    plan = {"phases": [
        {"id": 1, "files": ["a.py"]},
        {"id": 2, "files": ["a.py"], "depends_on": [1]},
        {"id": 3, "files": ["a.py"], "depends_on": [2]},
    ]}
    errs = lt.check_plan(plan, task, ws)
    assert "plan does not touch required file: b.py" in errs
    assert "plan has no invariants" in errs
    plan["phases"][2]["files"].append("b.py")
    plan["invariants"] = ["I"]
    assert lt.check_plan(plan, task, ws) == []


# ---------------------------------------------------------------------------
# failing_test_source
# ---------------------------------------------------------------------------

def test_failing_test_source_quotes_visible_and_refuses_others(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    vis = ws / "tests" / "test_ls_visible_test_vis.py"
    vis.write_text(
        "def test_a():\n    assert 1 == 1\n\n"
        "async def test_b():\n    assert True\n", encoding="utf-8")
    (ws / "tests" / "test_ls_hidden_test_hid.py").write_text(
        "def test_b():\n    assert 2 == 2\n", encoding="utf-8")
    (ws / "tests" / "test_unknown.py").write_text(
        "def test_u():\n    assert True\n", encoding="utf-8")
    broken = ws / "tests" / "test_ls_broken.py"
    broken.write_text("def broken(:\n", encoding="utf-8")
    nofunc = ws / "tests" / "test_ls_nofunc.py"
    nofunc.write_text("def test_other():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(lt, "VISIBLE_TESTS", {
        "test_ls_visible_test_vis.py", "test_ls_missing.py",
        "test_ls_broken.py", "test_ls_nofunc.py"})

    out = lt.failing_test_source(
        ws, ["FAILED tests/test_ls_visible_test_vis.py::test_a - assert"])
    assert out.startswith(
        "\n\ntests/test_ls_visible_test_vis.py::test_a "
        "(the failing visible test):\n")
    assert "def test_a():" in out and "assert 1 == 1" in out
    assert "test_b" not in out and out.endswith("\n")
    param_out = lt.failing_test_source(
        ws, "FAILED tests/test_ls_visible_test_vis.py::test_a[1-2]")
    assert "def test_a():" in param_out
    async_out = lt.failing_test_source(
        ws, ["FAILED tests/test_ls_visible_test_vis.py::test_b"])
    assert "async def test_b():" in async_out and "assert True" in async_out

    # Hidden/unknown paths, missing files, missing functions, syntax errors
    # and tails without a node id are all refused.
    refusals = [
        ["FAILED tests/test_ls_hidden_test_hid.py::test_b"],
        ["FAILED tests/test_unknown.py::test_u"],
        ["FAILED tests/test_ls_missing.py::test_x"],
        ["FAILED tests/test_ls_broken.py::test_x"],
        ["FAILED tests/test_ls_nofunc.py::test_wanted"],
        ["FAILED tests/test_ls_visible_test_vis.py::not_a_function"],
        ["no node id here"],
        [],
        None,
    ]
    for tail in refusals:
        assert lt.failing_test_source(ws, tail) == ""


def test_failing_test_source_truncates_long_functions(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    vis = ws / "tests" / "test_ls_visible_long.py"
    vis.write_text(
        "def test_long():\n"
        "    x1 = 1\n"
        "    x2 = 2\n"
        "    x3 = 3\n"
        "    x4 = 4\n"
        "    x5 = 5\n"
        "    return x1\n", encoding="utf-8")
    monkeypatch.setattr(lt, "VISIBLE_TESTS", {"test_ls_visible_long.py"})
    tail = ["FAILED tests/test_ls_visible_long.py::test_long - assert"]
    trunc = lt.failing_test_source(ws, tail, max_lines=3)
    assert "def test_long():" in trunc and "    x1 = 1" in trunc
    assert "    x2 = 2" in trunc and "    x3 = 3" not in trunc
    assert trunc.rstrip("\n").endswith("# ... truncated ...")
    exact = lt.failing_test_source(ws, tail, max_lines=7)
    assert "# ... truncated ..." not in exact
    assert "    return x1" in exact


# ---------------------------------------------------------------------------
# auto_targets and _phase_gate_targets
# ---------------------------------------------------------------------------

def test_auto_targets_visible_existing_only_and_fallback(tmp_path):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_a.py").write_text("def test_a(): pass\n",
                                            encoding="utf-8")
    assert lt.auto_targets(ws, {
        "visible_test_paths": ["tests/test_a.py", "tests/missing.py"]}) == [
            "tests/test_a.py"]
    assert lt.auto_targets(ws, {
        "visible_test_paths": ["tests/missing.py"]}) == ["tests/"]
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    assert lt.auto_targets(ws2, {
        "visible_test_paths": ["tests/test_a.py"]}) == ["tests/"]
    assert lt.auto_targets(ws2, {}) == ["tests/"]


def test_auto_targets_matches_imports_dedups_and_word_boundary(tmp_path):
    ws = tmp_path / "ws"
    (ws / "tests" / "sub").mkdir(parents=True)
    files = {
        "test_visible.py": "import whack26.research.x\n",
        "test_import.py": "from whack26.research import x\n\n"
                          "def test_x():\n    assert True\n",
        "test_dotted.py": "import whack26.research.x as m\n",
        "test_prefix.py": "import whack26.research.xy\n",
        "test_fromprefix.py": "from whack26.research import xy\n",
        "helper.py": "import whack26.research.x\n",
    }
    for name, text in files.items():
        (ws / "tests" / name).write_text(text, encoding="utf-8")
    (ws / "tests" / "sub" / "test_nested.py").write_text(
        "import whack26.research.x\n", encoding="utf-8")
    task = {"visible_test_paths": ["tests/test_visible.py"],
            "required_files": ["whack26/research/x.py"]}
    assert lt.auto_targets(ws, task) == [
        "tests/test_visible.py", "tests/test_dotted.py", "tests/test_import.py"]
    task2 = {"visible_test_paths": [],
             "required_files": ["whack26/research/x.py"]}
    assert lt.auto_targets(ws, task2) == [
        "tests/test_dotted.py", "tests/test_import.py", "tests/test_visible.py"]


def test_auto_targets_skips_modules_with_more_than_eight_hits(tmp_path):
    big = tmp_path / "ws_big"
    (big / "tests").mkdir(parents=True)
    for i in range(9):
        (big / "tests" / f"test_big_{i}.py").write_text(
            "import whack26.research.big\n", encoding="utf-8")
    assert lt.auto_targets(big, {
        "visible_test_paths": [],
        "required_files": ["whack26/research/big.py"]}) == ["tests/"]

    small = tmp_path / "ws_small"
    (small / "tests").mkdir(parents=True)
    for i in range(8):
        (small / "tests" / f"test_small_{i}.py").write_text(
            "import whack26.research.small\n", encoding="utf-8")
    got = lt.auto_targets(small, {
        "visible_test_paths": [],
        "required_files": ["whack26/research/small.py"]})
    assert got == [f"tests/test_small_{i}.py" for i in range(8)]


def test_phase_gate_targets_string_list_and_falsy_fallback(tmp_path):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_auto.py").write_text(
        "import whack26.research.x\n", encoding="utf-8")
    base = {"required_files": ["whack26/research/x.py"],
            "visible_test_paths": []}
    assert lt._phase_gate_targets(ws, base) == ["tests/test_auto.py"]
    assert lt._phase_gate_targets(
        ws, {**base, "phase_tests": "tests/explicit.py"}) == [
            "tests/explicit.py"]
    assert lt._phase_gate_targets(
        ws, {**base, "phase_tests": ["tests/a.py", "", "  ", "tests/b.py"]}) == [
            "tests/a.py", "tests/b.py"]
    assert lt._phase_gate_targets(
        ws, {**base, "phase_tests": []}) == ["tests/test_auto.py"]
    assert lt._phase_gate_targets(
        ws, {**base, "phase_tests": ""}) == ["tests/test_auto.py"]
    assert lt._phase_gate_targets(ws, base) == ["tests/test_auto.py"]


# ---------------------------------------------------------------------------
# focus nodes, run_phase_gate cache/targets/command
# ---------------------------------------------------------------------------

def test_focus_node_valid_file_class_method_and_parameterized(tmp_path):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_x.py").write_text(
        "class TestA:\n"
        "    def test_m(self):\n"
        "        assert True\n\n"
        "def test_param(v):\n"
        "    assert v\n\n"
        "async def test_async():\n"
        "    assert True\n", encoding="utf-8")
    assert lt._focus_node_valid(ws, "") is False
    assert lt._focus_node_valid(ws, "   ") is False
    assert lt._focus_node_valid(ws, "tests/missing.py") is False
    assert lt._focus_node_valid(ws, "tests/missing.py::test_x") is False
    assert lt._focus_node_valid(ws, "tests/test_x.py") is True
    assert lt._focus_node_valid(ws, "tests/test_x.py::test_param") is True
    assert lt._focus_node_valid(ws, "tests/test_x.py::test_param[1-2]") is True
    assert lt._focus_node_valid(ws, "tests/test_x.py::test_async") is True
    assert lt._focus_node_valid(ws, "tests/test_x.py::TestA") is True
    assert lt._focus_node_valid(ws, "tests/test_x.py::TestA::test_m") is True
    assert lt._focus_node_valid(ws, "tests/test_x.py::TestA::test_m[p]") is True
    assert lt._focus_node_valid(ws, "tests/test_x.py::test_missing") is False
    assert lt._focus_node_valid(ws, "tests/test_x.py::TestA::nope") is False
    assert lt._focus_node_valid(ws, "tests/test_x.py::NoClass::test_m") is False
    # A directory cannot be used as a node-bearing test file.
    assert lt._focus_node_valid(ws, "tests::x") is False


def test_run_phase_gate_focus_string_mixed_validity_and_fallback_cache(
        tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_x.py").write_text(
        "def test_one():\n    assert True\n\n"
        "def test_two():\n    assert True\n", encoding="utf-8")
    calls = []

    def fake_run(cmd, cwd, timeout, log):
        calls.append(list(cmd))
        return 0, ["1 passed"], 0.05

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    r1 = lt.run_phase_gate(ws, ["tests/test_x.py"],
                           focus="tests/test_x.py::test_one")
    assert calls[-1][-1] == "tests/test_x.py::test_one"
    assert "cached" not in r1

    r2 = lt.run_phase_gate(
        ws, ["tests/test_x.py"],
        focus=["tests/test_x.py::test_missing", "  ",
               "tests/test_x.py::test_two"])
    assert calls[-1][-1] == "tests/test_x.py::test_two"
    assert "cached" not in r2 and len(calls) == 2

    r3 = lt.run_phase_gate(ws, ["tests/test_x.py"],
                           focus=["tests/test_x.py::missing_a"])
    assert calls[-1][-1] == "tests/test_x.py"
    assert "cached" not in r3 and len(calls) == 3

    # All-invalid focus lists share the unfocused targets cache key.
    r4 = lt.run_phase_gate(ws, ["tests/test_x.py"],
                           focus=["tests/test_x.py::missing_b"])
    assert r4.get("cached") is True and len(calls) == 3
    assert r4["exit"] == 0 and r4["s"] == 0.05


def test_run_phase_gate_target_filtering_and_missing_target_fallback(
        tmp_path, monkeypatch):
    ws1 = tmp_path / "ws1"
    (ws1 / "tests").mkdir(parents=True)
    (ws1 / "tests" / "test_x.py").write_text(
        "def test_x():\n    assert True\n", encoding="utf-8")
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    calls = []

    def fake_run(cmd, cwd, timeout, log):
        calls.append(list(cmd))
        return 0, ["1 passed"], 0.02

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    prefix = [str(lt.PY), "-m", "pytest", "-q", "-x", "--no-header"]
    lt.run_phase_gate(ws1, ["tests/missing.py", "tests/test_x.py"])
    assert calls[-1] == prefix + ["tests/test_x.py"]

    lt.run_phase_gate(ws2, ["tests/missing.py"])
    assert calls[-1] == prefix + ["tests/"]
    assert len(calls) == 2

    lt.run_phase_gate(ws2)
    assert calls[-1] == prefix + ["tests/"]
    assert len(calls) == 3


def test_run_phase_gate_command_env_timeout_tail_filtering(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_x.py").write_text(
        "def test_x():\n    assert True\n", encoding="utf-8")
    monkeypatch.setenv("HARNESS_GATE_TIMEOUT_S", "4.5")
    seen = []
    lines1 = [
        "noise header",
        "E   assert 1 == 2",
        ">   assert x == 2",
        "FAILED tests/test_x.py::test_x - AssertionError",
        "tests/test_x.py:3: AssertionError",
        "____ test_x ____",
        "last nonkeep",
        "1 failed in 0.1s",
    ]
    lines2 = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta",
              "eta", "theta"]

    def fake_run(cmd, cwd, timeout, log):
        seen.append((list(cmd), timeout))
        if cmd[-1].endswith("test_y.py"):
            return 0, list(lines2), 0.5
        return 1, list(lines1), 0.126

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    r1 = lt.run_phase_gate(ws, ["tests/test_x.py"])
    assert seen[0][0] == [str(lt.PY), "-m", "pytest", "-q", "-x",
                          "--no-header", "tests/test_x.py"]
    assert seen[0][1] == 4.5
    assert r1["exit"] == 1 and r1["timed_out"] is False
    assert r1["s"] == round(0.126, 2)
    assert r1["last"] == "1 failed in 0.1s"
    assert r1["tail"] == lines1[1:6]

    ws2 = tmp_path / "ws2"
    (ws2 / "tests").mkdir(parents=True)
    (ws2 / "tests" / "test_y.py").write_text(
        "def test_y():\n    assert True\n", encoding="utf-8")
    r2 = lt.run_phase_gate(ws2, ["tests/test_y.py"])
    assert r2["exit"] == 0 and r2["tail"] == lines2[-6:]
    assert r2["last"] == "theta"


def test_run_phase_gate_cache_failure_source_target_keys_and_invalidation(
        tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    vis = ws / "tests" / "test_ls_visible_test_vis.py"
    vis.write_text("def test_bad():\n    assert 1 == 2\n", encoding="utf-8")
    (ws / "tests" / "test_other.py").write_text(
        "def test_other():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(lt, "VISIBLE_TESTS", {"test_ls_visible_test_vis.py"})
    calls = []

    def fake_run(cmd, cwd, timeout, log):
        calls.append(list(cmd))
        if cmd[-1].endswith("test_other.py"):
            return 0, ["1 passed"], 0.05
        return 1, ["FAILED tests/test_ls_visible_test_vis.py::test_bad - "
                   "AssertionError"], 0.1

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    r1 = lt.run_phase_gate(ws, ["tests/test_ls_visible_test_vis.py"])
    assert r1["exit"] == 1 and "cached" not in r1
    assert "def test_bad():" in r1["failed_test_src"]
    assert "assert 1 == 2" in r1["failed_test_src"]

    r1_again = lt.run_phase_gate(ws, ["tests/test_ls_visible_test_vis.py"])
    assert r1_again.get("cached") is True and len(calls) == 1
    assert "assert 1 == 2" in r1_again["failed_test_src"]

    r_other = lt.run_phase_gate(ws, ["tests/test_other.py"])
    assert r_other["exit"] == 0 and "cached" not in r_other
    assert "failed_test_src" not in r_other and len(calls) == 2

    assert lt.run_phase_gate(
        ws, ["tests/test_ls_visible_test_vis.py"]).get("cached") is True
    assert len(calls) == 2

    vis.write_text("def test_bad():\n    assert 3 == 4\n", encoding="utf-8")
    _bump_mtime(vis)
    r_changed = lt.run_phase_gate(ws, ["tests/test_ls_visible_test_vis.py"])
    assert "cached" not in r_changed and len(calls) == 3
    assert "assert 3 == 4" in r_changed["failed_test_src"]


def test_ws_fingerprint_tracks_content_changes_of_any_observable_file(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "other").mkdir()
    a = ws / "whack26" / "a.py"
    a.write_text("X = 1\n", encoding="utf-8")
    t = ws / "tests" / "test_a.py"
    t.write_text("def test_a(): pass\n", encoding="utf-8")
    (ws / "other" / "b.py").write_text("B = 1\n", encoding="utf-8")
    (ws / "notes.txt").write_text("notes\n", encoding="utf-8")
    fp0 = lt._ws_fingerprint(ws)
    assert lt._ws_fingerprint(ws) == fp0
    _bump_mtime(a)
    assert lt._ws_fingerprint(ws) == fp0  # mtime-only bump with same content
    (ws / "notes.txt").write_text("changed notes\n", encoding="utf-8")
    fp_nonpy = lt._ws_fingerprint(ws)
    assert fp_nonpy != fp0
    (ws / "other" / "b.py").write_text("B = 2\n", encoding="utf-8")
    fp_b = lt._ws_fingerprint(ws)
    assert fp_b != fp_nonpy
    a.write_text("X = 2\n", encoding="utf-8")
    fp1 = lt._ws_fingerprint(ws)
    assert fp1 != fp_b
    new_test = ws / "tests" / "test_new.py"
    new_test.write_text("def test_new(): pass\n", encoding="utf-8")
    fp2 = lt._ws_fingerprint(ws)
    assert fp2 != fp1
    t.write_text("def test_a(): assert False\n", encoding="utf-8")
    fp3 = lt._ws_fingerprint(ws)
    assert fp3 != fp2
    n = ws / "whack26" / "nested" / "c.py"
    n.parent.mkdir(parents=True)
    n.write_text("C = 1\n", encoding="utf-8")
    assert lt._ws_fingerprint(ws) != fp3


# ---------------------------------------------------------------------------
# run_gates: shapes, hidden snapshots, isolation and integrity
# ---------------------------------------------------------------------------

def test_run_gates_visible_only_and_hidden_enabled_without_files(
        tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    monkeypatch.setattr(lt, "TASKS", tasks)
    calls = []

    def fake_run_pytest(path, target, timeout=None):
        calls.append((Path(path), target))
        return {"exit": 0, "s": 0.01, "tail": ["ok"], "timed_out": False}

    monkeypatch.setattr(lt, "run_pytest", fake_run_pytest)
    ws_a = tmp_path / "ws_a"
    ws_a.mkdir()
    out_a = lt.run_gates(ws_a, {"id": "ls9"}, "red")
    assert {"tag", "hidden_files", "visible", "complete", "errors"} <= set(out_a)
    assert out_a["tag"] == "red" and out_a["hidden_files"] == 0
    assert out_a["complete"] is True and "hidden" not in out_a
    assert calls == [(ws_a, "tests/")]
    assert list(tmp_path.glob("ws_a-hidden-*")) == []

    calls.clear()
    ws_b = tmp_path / "ws_b"
    ws_b.mkdir()
    out_b = lt.run_gates(ws_b, {"id": "ls9", "hidden": True}, "agent")
    assert out_b["tag"] == "agent" and out_b["hidden_files"] == 0
    assert out_b["complete"] is False
    assert out_b["hidden"]["state"] == "error" and out_b["hidden"]["exit"] != 0
    assert calls == [(ws_b, "tests/")]
    assert list(tmp_path.glob("ws_b-hidden-*")) == []


def test_run_gates_hidden_count_snapshot_ignores_cache_dirs(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    hidden_dir = tasks / "ls9" / "hidden"
    hidden_dir.mkdir(parents=True)
    (hidden_dir / "test_h1.py").write_text(
        "def test_h1():\n    assert True\n", encoding="utf-8")
    (hidden_dir / "test_h2.py").write_text(
        "def test_h2():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(lt, "TASKS", tasks)
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "whack26").mkdir()
    (ws / "whack26" / "x.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "__pycache__").mkdir()
    (ws / "__pycache__" / "junk.pyc").write_bytes(b"junk")
    (ws / ".pytest_cache").mkdir()
    (ws / ".pytest_cache" / "keep.txt").write_text("keep", encoding="utf-8")
    records = []
    lock = threading.Lock()

    def fake_run_pytest(path, target, timeout=None):
        w = Path(path)
        rec = {
            "path": w, "target": target,
            "has_cache": (w / "__pycache__").exists(),
            "has_pytest_cache": (w / ".pytest_cache").exists(),
            "header": (w / "whack26" / "x.py").exists(),
            "hidden_tests": sorted(
                p.name for p in (w / "tests").glob("test_ls_hidden_test_*.py")),
        }
        with lock:
            records.append(rec)
        return {"exit": 0, "s": 0.01, "tail": ["ok"], "timed_out": False}

    monkeypatch.setattr(lt, "run_pytest", fake_run_pytest)
    out = lt.run_gates(ws, {"id": "ls9", "hidden": True}, "agent")
    assert out["hidden_files"] == 2
    assert out["visible"]["exit"] == 0 and out["hidden"]["exit"] == 0
    assert len(records) == 2
    visible = next(r for r in records if r["path"] == ws)
    hidden = next(r for r in records if r["path"] != ws)
    assert visible["has_cache"] is True
    assert visible["has_pytest_cache"] is True
    assert visible["hidden_tests"] == [] and visible["target"] == "tests/"
    assert hidden["has_cache"] is False and hidden["has_pytest_cache"] is False
    assert hidden["header"] is True and hidden["target"] == "tests/"
    assert hidden["hidden_tests"] == [
        "test_ls_hidden_test_h1.py", "test_ls_hidden_test_h2.py"]
    assert not hidden["path"].parent.exists()
    assert (ws / "__pycache__").exists() and (ws / ".pytest_cache").exists()


def test_run_gates_snapshot_isolation_between_visible_and_hidden(
        tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    hidden_dir = tasks / "ls9" / "hidden"
    hidden_dir.mkdir(parents=True)
    (hidden_dir / "test_hid.py").write_text(
        "def test_hid():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(lt, "TASKS", tasks)
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    visible_wrote = threading.Event()
    hidden_checked = threading.Event()
    records = {}

    def fake_run_pytest(path, target, timeout=None):
        w = Path(path)
        if w == ws:
            (w / "visible-edit.txt").write_text("v", encoding="utf-8")
            visible_wrote.set()
            assert hidden_checked.wait(3.0), "hidden branch did not run"
            assert not (w / "hidden-edit.txt").exists()
            records["visible"] = w
        else:
            assert visible_wrote.wait(3.0), "visible branch did not run"
            assert not (w / "visible-edit.txt").exists()
            (w / "hidden-edit.txt").write_text("h", encoding="utf-8")
            hidden_checked.set()
            records["hidden"] = w
        return {"exit": 0, "s": 0.01, "tail": ["ok"], "timed_out": False}

    monkeypatch.setattr(lt, "run_pytest", fake_run_pytest)
    out = lt.run_gates(ws, {"id": "ls9", "hidden": True}, "agent")
    assert out["hidden_files"] == 1
    assert records["visible"] == ws and records["hidden"] != ws
    assert (ws / "visible-edit.txt").exists()
    assert not (ws / "hidden-edit.txt").exists()
    assert not records["hidden"].parent.exists()


def test_run_gates_visible_only_integrity_tamper_propagates(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    monkeypatch.setattr(lt, "TASKS", tasks)
    ws = tmp_path / "ws"
    ws.mkdir()
    tampered = [{"path": "tests/test_vis.py", "expected": "e", "actual": "a",
                 "restored_from_task": True}]

    class FakeIntegrity:
        def __init__(self):
            self.restore = []
            self.hidden = []

        def verify_and_restore(self, tree):
            self.restore.append(Path(tree))
            return {"ok": False, "tampered": tampered,
                    "restored": ["tests/test_vis.py"]}

        def verify_hidden(self, tree):
            self.hidden.append(Path(tree))
            return {"ok": False, "tampered": [{"path": "not-called",
                                               "kind": "hidden"}]}

    fake = FakeIntegrity()
    monkeypatch.setattr(lt, "run_pytest", lambda path, target, timeout=None: {
        "exit": 0, "s": 0.01, "tail": ["ok"], "timed_out": False})
    out = lt.run_gates(ws, {"id": "ls9"}, "red", integrity=fake)
    assert fake.restore == [ws] and fake.hidden == []
    assert out["integrity_tampered"] == tampered
    assert out["hidden_files"] == 0 and "hidden" not in out
    assert out["visible"]["exit"] == 0


def test_run_gates_fallback_sequential_hidden_tamper_and_cleanup(
        tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    hidden_dir = tasks / "ls9" / "hidden"
    hidden_dir.mkdir(parents=True)
    (hidden_dir / "test_hid.py").write_text(
        "def test_hid():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(lt, "TASKS", tasks)
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)

    def boom(*args, **kwargs):
        raise OSError("snapshot copy failed")

    monkeypatch.setattr(lt.shutil, "copytree", boom)
    hidden_tampered = [{"path": "tests/test_ls_hidden_test_hid.py",
                        "kind": "hidden"}]

    class FakeIntegrity:
        def __init__(self):
            self.restore = []
            self.hidden = []

        def verify_and_restore(self, tree):
            self.restore.append(Path(tree))
            return {"ok": True, "tampered": [], "restored": []}

        def verify_hidden(self, tree):
            self.hidden.append(Path(tree))
            return {"ok": False, "tampered": hidden_tampered}

    fake = FakeIntegrity()
    calls = []

    def fake_run_pytest(path, target, timeout=None):
        w = Path(path)
        calls.append((w, target,
                      (w / "tests" / "test_ls_hidden_test_hid.py").exists()))
        return {"exit": 0, "s": 0.01, "tail": ["ok"], "timed_out": False}

    monkeypatch.setattr(lt, "run_pytest", fake_run_pytest)
    out = lt.run_gates(ws, {"id": "ls9", "hidden": True}, "agent",
                       integrity=fake)
    assert out["hidden_files"] == 0
    assert out["complete"] is False and out["hidden"]["state"] == "error"
    assert calls == [(ws, "tests/", False)]
    assert fake.restore == [ws] and fake.hidden == []
    assert not (ws / "tests" / "test_ls_hidden_test_hid.py").exists()
    assert list(tmp_path.glob("ws-hidden-*")) == []


# ---------------------------------------------------------------------------
# unresolved-phase helpers
# ---------------------------------------------------------------------------

def test_phase_unresolved_reason_variants():
    assert lt._phase_unresolved_reason(None) is None
    assert lt._phase_unresolved_reason("bad") is None
    assert lt._phase_unresolved_reason({}) is None
    assert lt._phase_unresolved_reason({
        "phase": 1, "gate": {"exit": 0},
        "oracle": {"ok": True}}) is None
    assert lt._phase_unresolved_reason({"phase": 1, "gate": {"exit": None}}) is None
    assert lt._phase_unresolved_reason({"phase": 1, "oracle": {"ok": None}}) is None
    assert lt._phase_unresolved_reason({
        "phase": 1, "gate": {"exit": -9, "timed_out": True}}) == (
            "phase 1 unresolved after repair budget: gate exit=-9; "
            "phase gate timed out")
    assert lt._phase_unresolved_reason({
        "phase": 2, "exit": 3, "timed_out": True}) == (
            "phase 2 unresolved after repair budget: gate exit=3; "
            "phase gate timed out")
    assert lt._phase_unresolved_reason({"id": 7, "exit": 1}) == (
        "phase 7 unresolved after repair budget: gate exit=1")
    assert lt._phase_unresolved_reason({
        "phase_id": 8, "gate": {"exit": 1}}) == (
            "phase 8 unresolved after repair budget: gate exit=1")
    assert lt._phase_unresolved_reason({"gate": {"exit": 1}}) == (
        "a phase unresolved after repair budget: gate exit=1")
    oracle_rec = {
        "phase": 3,
        "oracle": {"ok": False, "invariant_failures": [
            {"id": "R1"}, {"id": "R2"}, {"id": "R3"}, {"id": "R4"},
            {"id": "R5"}, {"id": None}, "junk"]},
    }
    assert lt._phase_unresolved_reason(oracle_rec) == (
        "phase 3 unresolved after repair budget: oracle ok=False "
        "(R1, R2, R3, R4)")
    assert lt._phase_unresolved_reason({
        "phase": 4, "oracle": {"ok": False, "invariant_failures": []}}) == (
            "phase 4 unresolved after repair budget: oracle ok=False")
    assert lt._phase_unresolved_reason({
        "phase": 5, "gate": {"exit": 2},
        "oracle": {"ok": False, "invariant_failures": [{"id": "R9"}]},
        "repair_aborted": "deadline exceeded"}) == (
            "phase 5 unresolved after repair budget: gate exit=2; "
            "oracle ok=False (R9); deadline exceeded")
    assert lt._phase_unresolved_reason({
        "phase": 6, "gate": {"exit": 1}, "oracle": {"ok": True},
        "repair_aborted": "budget"}) == (
            "phase 6 unresolved after repair budget: gate exit=1; budget")


def test_describe_unresolved_phase_reason_precedence_and_fallbacks():
    for falsy in (None, "", {}, [], 0):
        assert lt._describe_unresolved_phase(falsy) is None
    assert lt._describe_unresolved_phase("phase 2") == {
        "phase": "phase 2",
        "reason": "phase phase 2 unresolved after repair budget",
        "raw": "phase 2"}
    assert lt._describe_unresolved_phase(5) == {
        "phase": 5,
        "reason": "phase 5 unresolved after repair budget",
        "raw": 5}

    up = {"phase": 2, "reason": "boom", "why": "w", "detail": "d",
          "message": "m"}
    info = lt._describe_unresolved_phase(up)
    assert info == {"phase": 2,
                    "reason": "phase 2 unresolved after repair budget: boom",
                    "raw": up}
    assert info["raw"] is up
    assert lt._describe_unresolved_phase(
        {"phase": 3, "why": "w", "detail": "d", "message": "m"})["reason"] == (
            "phase 3 unresolved after repair budget: w")
    assert lt._describe_unresolved_phase(
        {"phase": 4, "detail": "d", "message": "m"})["reason"] == (
            "phase 4 unresolved after repair budget: d")
    assert lt._describe_unresolved_phase({"message": "m"})["reason"] == (
        "unresolved after repair budget: m")

    rec_up = {"id": 6, "gate": {"exit": 1}}
    before = dict(rec_up)
    info_rec = lt._describe_unresolved_phase(rec_up)
    assert info_rec["phase"] == 6
    assert info_rec["reason"] == (
        "phase 6 unresolved after repair budget: gate exit=1")
    assert info_rec["raw"] is rec_up and rec_up == before
    assert lt._describe_unresolved_phase(
        {"phase": 7, "oracle": {"ok": True}})["reason"] == (
            "phase 7 unresolved after repair budget")
    no_pid = {"x": 1}
    info_none = lt._describe_unresolved_phase(no_pid)
    assert info_none == {"phase": None,
                        "reason": "unresolved after repair budget",
                        "raw": no_pid}


def test_unresolved_phase_info_explicit_and_phase_records():
    for bad in (None, [], "x"):
        assert lt._unresolved_phase_info(bad) is None
    assert lt._unresolved_phase_info({}) is None
    assert lt._unresolved_phase_info({"phases": []}) is None
    passing = {"phase": 1, "gate": {"exit": 0}, "oracle": {"ok": True}}
    failing = {"phase": 2, "gate": {"exit": 1, "timed_out": True}}
    m = {"unresolved_phase": None, "phases": [passing, failing]}
    info = lt._unresolved_phase_info(m)
    assert info["phase"] == 2
    assert info["reason"] == (
        "phase 2 unresolved after repair budget: gate exit=1; "
        "phase gate timed out")
    assert info["raw"] is failing

    explicit = {"phase": 9, "reason": "explicit"}
    m2 = {"unresolved_phase": explicit, "phases": [failing]}
    info2 = lt._unresolved_phase_info(m2)
    assert info2["phase"] == 9
    assert info2["reason"] == (
        "phase 9 unresolved after repair budget: explicit")
    assert info2["raw"] is explicit
    info3 = lt._unresolved_phase_info(
        {"unresolved_phase": {"phase": 8, "gate": {"exit": 2}}})
    assert info3["phase"] == 8
    assert info3["reason"] == (
        "phase 8 unresolved after repair budget: gate exit=2")

    info4 = lt._unresolved_phase_info({
        "unresolved_phase": "",
        "phases": [None, "bad", {"id": 4, "oracle": {"ok": False}}]})
    assert info4["phase"] == 4
    assert info4["reason"] == (
        "phase 4 unresolved after repair budget: oracle ok=False")
    assert lt._unresolved_phase_info({
        "phases": [{"phase": 1, "gate": {"exit": 0}, "oracle": {"ok": True}}]
    }) is None


def test_unresolved_phase_from_result_two_agent_and_phase_gates():
    assert lt._unresolved_phase_from_result({}) is None
    explicit = {"phase": 2, "reason": "two"}
    res1 = {"two_agent": {"unresolved_phase": explicit},
            "phase_gates": [{"phase": 3, "exit": 1}]}
    info1 = lt._unresolved_phase_from_result(res1)
    assert info1["phase"] == 2
    assert info1["reason"] == "phase 2 unresolved after repair budget: two"
    assert info1["raw"] is explicit

    res2 = {"two_agent": {"phases": [
                {"phase": 4, "oracle": {"ok": False}}]},
            "phase_gates": [{"phase": 5, "exit": 1}]}
    info2 = lt._unresolved_phase_from_result(res2)
    assert info2["phase"] == 4
    assert info2["reason"] == (
        "phase 4 unresolved after repair budget: oracle ok=False")

    rec = {"phase": 6, "exit": 1, "tail": ["FAILED"]}
    res3 = {"two_agent": "bad",
            "phase_gates": [{"phase": 1, "exit": 0}, rec]}
    info3 = lt._unresolved_phase_from_result(res3)
    assert info3["phase"] == 6
    assert info3["reason"] == (
        "phase 6 unresolved after repair budget: gate exit=1")
    assert info3["raw"] is rec

    res4 = {"phase_gates": [{"phase": 7, "oracle": {"ok": False}}]}
    assert lt._unresolved_phase_from_result(res4)["reason"] == (
        "phase 7 unresolved after repair budget: oracle ok=False")
    assert lt._unresolved_phase_from_result({
        "two_agent": {"phases": [
            {"phase": 1, "gate": {"exit": 0}, "oracle": {"ok": True}}]},
        "phase_gates": [{"phase": 1, "exit": 0}]}) is None


def test_agent_deadline_exceeded_key_matrix():
    assert lt._agent_deadline_exceeded(None) is False
    assert lt._agent_deadline_exceeded("x") is False
    assert lt._agent_deadline_exceeded([]) is False
    assert lt._agent_deadline_exceeded({}) is False
    for key in ("max_wall_exceeded", "deadline_exceeded", "wall_timeout",
                "wall_budget_exceeded"):
        for truthy in (True, 1, "yes", [0]):
            assert lt._agent_deadline_exceeded({key: truthy}) is True
        for falsy in (False, 0, "", None, []):
            assert lt._agent_deadline_exceeded({key: falsy}) is False
    assert lt._agent_deadline_exceeded({
        "max_wall_exceeded": False, "deadline_exceeded": True}) is True
    assert lt._agent_deadline_exceeded({"other": True}) is False


# ---------------------------------------------------------------------------
# _run_attempt: scripted plans, design early stops, wall budget, fail-fast
# ---------------------------------------------------------------------------

def test_attempt_scripted_plan_sorted_phase_gates_and_overlay(
        tmp_path, monkeypatch):
    args, task, task_dir, out = _attempt_setup(tmp_path, monkeypatch)
    task["phases"] = [
        {"id": 3, "goal": "z", "files": ["whack26/research/x.py"],
         "depends_on": [2]},
        {"id": 1, "goal": "x", "files": ["whack26/research/x.py"]},
        {"id": 2, "goal": "y", "files": ["whack26/research/x.py"],
         "depends_on": [1]},
    ]
    phase_calls = []

    def fake_phase_gate(ws, targets=None, focus=None):
        phase_calls.append((Path(ws), targets, focus))
        return {"exit": 0, "s": 0.01, "tail": ["1 passed"],
                "last": "1 passed", "timed_out": False}

    gate_calls = []

    def fake_gates(ws, task_arg, tag, integrity=None):
        gate_calls.append((Path(ws), tag))
        return {"visible": {"exit": 0, "tail": ["ok"]},
                "hidden": {"exit": 0, "tail": []}}

    monkeypatch.setattr(lt, "run_phase_gate", fake_phase_gate)
    monkeypatch.setattr(lt, "run_gates", fake_gates)
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert res["plan_valid"] is True and res["plan_errors"] == []
    assert [g["phase"] for g in res["phase_gates"]] == [1, 2, 3]
    assert all(g["exit"] == 0 and g["last"] == "1 passed"
               for g in res["phase_gates"])
    ws = Path(res["workspace"])
    assert len(phase_calls) == 3
    assert all(call_ws == ws for call_ws, _, _ in phase_calls)
    assert all(targets and "tests/" not in targets
               for _, targets, _ in phase_calls)
    assert gate_calls == [(ws, "agent")]
    assert res["visible_files"] == 1
    assert res["reference_files"] == 1
    assert (ws / "whack26" / "research" / "x.py").read_text(
        encoding="utf-8") == "X = 2\n"
    assert res["ok"] is True and res["outcome"] == "success_unverified"
    assert out.exists()
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["plan_valid"] is True and disk["ok"] is True
    assert disk["outcome"] == "success_unverified"


def test_attempt_scripted_invalid_plan_skips_phase_gates_and_overlay(
        tmp_path, monkeypatch):
    args, task, task_dir, out = _attempt_setup(tmp_path, monkeypatch)
    task["phases"] = []
    task["required_files"] = []
    phase_calls = []
    monkeypatch.setattr(lt, "run_phase_gate", lambda *a, **k: (
        phase_calls.append(a) or {"exit": 0, "s": 0.0, "tail": [],
                                  "last": "", "timed_out": False}))
    gate_calls = []
    monkeypatch.setattr(lt, "run_gates", lambda ws, task_arg, tag, integrity=None: (
        gate_calls.append(tag) or {
            "visible": {"exit": 0, "tail": []},
            "hidden": {"exit": 0, "tail": []}}))
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert res["plan_valid"] is False
    assert res["plan_errors"] == ["plan has 0 phases, need >= 3"]
    assert res["phase_gates"] == [] and phase_calls == []
    ws = Path(res["workspace"])
    assert (ws / "whack26" / "research" / "x.py").read_text(
        encoding="utf-8") == "X = 1\n"
    assert "reference_files" not in res
    assert gate_calls == ["agent"]
    assert res["ok"] is True and res["outcome"] == "success_unverified"
    assert out.exists()
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["plan_valid"] is False
    assert disk["plan_errors"] == ["plan has 0 phases, need >= 3"]


def test_attempt_design_needs_clarification_writes_questions_and_stops(
        tmp_path, monkeypatch):
    args, task, task_dir, out = _attempt_setup(
        tmp_path, monkeypatch,
        args_overrides={"planner": "model", "protocol": "design"})
    questions = [{"id": "Q1", "text": "Which TTL?", "why": "ambiguous",
                  "options": ["60", "300"], "default": "300"}]
    seen_kwargs = {}

    def fake_run(ws, task_arg, log, **kwargs):
        seen_kwargs.update(kwargs)
        return {"protocol": "design", "phases": [], "calls": [],
                "design": {"status": "needs_clarification",
                           "questions": questions},
                "timings": {}}

    gate_calls = []
    monkeypatch.setattr(ta, "run", fake_run)
    monkeypatch.setattr(lt, "run_gates", lambda *a, **k: (
        gate_calls.append(1) or {}))
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert seen_kwargs.get("protocol") == "design"
    assert res["design_status"] == "needs_clarification"
    assert res["needs_clarification"] is True
    assert res["design_failed"] is False
    assert res["clarification_questions"] == questions
    assert os.path.normcase(res["questions_file"]) == os.path.normcase(
        str(out.with_suffix(".questions.json")))
    qf = Path(res["questions_file"])
    assert qf.exists()
    assert json.loads(qf.read_text(encoding="utf-8")) == {
        "clarifications": [{
            "id": "Q1", "question": "Which TTL?", "why": "ambiguous",
            "options": ["60", "300"], "default": "300", "answer": ""}]}
    assert res["ok"] is False and res["outcome"] == "needs_clarification"
    assert gate_calls == []
    assert res["timings"].get("agent_run_s", 0) >= 0
    assert out.exists()
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["outcome"] == "needs_clarification"
    assert disk["design_failed"] is False


def test_attempt_design_tradeoff_and_failed_statuses(tmp_path, monkeypatch):
    status = {"value": "tradeoff"}
    for name in ("tradeoff", "failed"):
        sub = tmp_path / name
        sub.mkdir()
        args, task, task_dir, out = _attempt_setup(
            sub, monkeypatch,
            args_overrides={"planner": "model", "protocol": "design"})
        status["value"] = name
        monkeypatch.setattr(ta, "run", lambda *a, **k: {
            "protocol": "design", "phases": [], "calls": [],
            "design": {"status": status["value"], "questions": []},
            "timings": {}})
        gate_calls = []
        monkeypatch.setattr(lt, "run_gates", lambda *a, **k: (
            gate_calls.append(1) or {}))
        res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
        assert res["design_status"] == name
        assert res["needs_clarification"] is False
        assert res["design_failed"] is True
        assert "questions_file" not in res
        assert not out.with_suffix(".questions.json").exists()
        assert res["ok"] is False and res["outcome"] == name
        assert gate_calls == []
        assert out.exists()
        assert json.loads(out.read_text(encoding="utf-8"))["outcome"] == name


def test_attempt_agent_deadline_flag_and_invalid_wall_env(
        tmp_path, monkeypatch):
    sub_a = tmp_path / "deadline_flag"
    sub_a.mkdir()
    args, task, task_dir, out = _attempt_setup(
        sub_a, monkeypatch,
        args_overrides={"planner": "model", "protocol": "two-agent"})
    monkeypatch.setattr(ta, "run", lambda *a, **k: {
        "protocol": "two-agent", "phases": [], "calls": [],
        "max_wall_exceeded": True, "timings": {}})
    gate_calls = []
    monkeypatch.setattr(lt, "run_gates", lambda *a, **k: (
        gate_calls.append(1) or {}))
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert gate_calls == []
    assert res["stopped_at"] == "after_agent"
    assert res["max_wall_exceeded"] is True
    assert res["exhausted_budget"] is True
    assert res["skipped_final_gates"] == "after_agent"
    assert res["ok"] is False and res["outcome"] == "exhausted_budget"
    assert any("max wall-time budget exceeded" in r
               for r in res["outcome_detail"]["reasons"])
    assert "HARNESS_DEADLINE_TS" not in os.environ
    assert out.exists()
    assert any(e.get("event") == "wall_budget_exceeded"
               for e in _events(out))

    sub_b = tmp_path / "invalid_env"
    sub_b.mkdir()
    args_b, task_b, task_dir_b, out_b = _attempt_setup(
        sub_b, monkeypatch,
        args_overrides={"mode": "reference", "planner": "model"})
    monkeypatch.setenv("HARNESS_MAX_WALL_S", "not-a-number")
    monkeypatch.setattr(lt, "run_gates", lambda ws, task_arg, tag,
                        integrity=None: {
        "visible": {"exit": 0, "tail": []},
        "hidden": {"exit": 0, "tail": []}})
    res_b = lt._run_attempt(args_b, task_b, task_dir_b, "", None, None, None,
                            0, 1)
    assert "HARNESS_DEADLINE_TS" not in os.environ
    assert "max_wall_exceeded" not in res_b
    assert res_b["reference_files"] == 1
    assert res_b["ok"] is True and res_b["outcome"] == "success_unverified"
    assert out_b.exists()


def test_attempt_fail_fast_from_scripted_phase_gate_records(
        tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_FAIL_FAST_PHASE", "1")
    args, task, task_dir, out = _attempt_setup(tmp_path, monkeypatch)
    phase_calls = []

    def fake_phase_gate(ws, targets=None, focus=None):
        phase_calls.append(1)
        return {"exit": 1, "s": 0.01, "tail": ["FAILED tests/test_x.py::test_x"],
                "last": "FAILED", "timed_out": False}

    gate_calls = []
    monkeypatch.setattr(lt, "run_phase_gate", fake_phase_gate)
    monkeypatch.setattr(lt, "run_gates", lambda *a, **k: (
        gate_calls.append(1) or {}))
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert len(phase_calls) == 3 and len(res["phase_gates"]) == 3
    assert gate_calls == []
    assert res["skipped_final_gates"] == "unresolved_phase"
    reason = "phase 1 unresolved after repair budget: gate exit=1"
    assert res["unresolved_phase_reason"] == reason
    assert res["skipped_final_gates_reason"] == reason
    assert res["unresolved_phase"]["phase"] == 1
    assert res["unresolved_phase"]["exit"] == 1
    assert res["ok"] is False and res["outcome"] == "failed"
    assert out.exists()
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["skipped_final_gates"] == "unresolved_phase"
    assert any(e.get("event") == "fail_fast_phase" for e in _events(out))


# ---------------------------------------------------------------------------
# workspace helpers
# ---------------------------------------------------------------------------

def test_copy_tests_includes_nested_task_test_dirs(tmp_path):
    src = tmp_path / "visible"
    src.mkdir()
    (src / "a.py").write_text("a = 1\n", encoding="utf-8")
    (src / "b.py").write_text("b = 2\n", encoding="utf-8")
    (src / "note.txt").write_text("ignore\n", encoding="utf-8")
    (src / "sub").mkdir()
    (src / "sub" / "c.py").write_text("c = 3\n", encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    n = lt.copy_tests(src, ws)
    assert n == 3
    assert sorted(p.name for p in (ws / "tests").iterdir()) == [
        "test_ls_visible_a.py", "test_ls_visible_b.py",
        "test_ls_visible_sub_c.py"]
    assert (ws / "tests" / "test_ls_visible_a.py").read_text(
        encoding="utf-8") == "a = 1\n"
    assert not (ws / "tests" / "test_ls_visible_note.txt").exists()
    assert (ws / "tests" / "test_ls_visible_sub_c.py").read_text(
        encoding="utf-8") == "c = 3\n"
    assert lt.copy_tests(tmp_path / "missing", ws) == 0
    empty = tmp_path / "empty"
    empty.mkdir()
    assert lt.copy_tests(empty, ws) == 0


def test_overlay_reference_direct_files_and_missing_dir(tmp_path):
    task_dir = tmp_path / "task"
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "whack26" / "x.py").write_text("old\n", encoding="utf-8")
    assert lt.overlay_reference(task_dir, ws) == 0
    ref = task_dir / "reference"
    (ref / "whack26").mkdir(parents=True)
    (ref / "whack26" / "x.py").write_text("new\n", encoding="utf-8")
    nested = ref / "new" / "dir"
    nested.mkdir(parents=True)
    (nested / "data.txt").write_text("data\n", encoding="utf-8")
    n = lt.overlay_reference(task_dir, ws)
    assert n == 2
    assert (ws / "whack26" / "x.py").read_text(encoding="utf-8") == "new\n"
    assert (ws / "new" / "dir" / "data.txt").read_text(
        encoding="utf-8") == "data\n"
    assert not (ws / "reference").exists()


def test_overlay_reference_apply_py_success_and_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(lt, "PY", Path(sys.executable))
    task_dir = tmp_path / "task"
    ref = task_dir / "reference"
    ref.mkdir(parents=True)
    (ref / "apply.py").write_text(
        "from pathlib import Path\n"
        "Path('from_apply.txt').write_text('applied\\n', encoding='utf-8')\n",
        encoding="utf-8")
    (ref / "whack26").mkdir()
    (ref / "whack26" / "x.py").write_text("X = 9\n", encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    n = lt.overlay_reference(task_dir, ws)
    assert n == 2
    assert (ws / "from_apply.txt").read_text(encoding="utf-8") == "applied\n"
    assert (ws / "whack26" / "x.py").read_text(encoding="utf-8") == "X = 9\n"
    assert not (ws / "apply.py").exists()

    task2 = tmp_path / "task2"
    ref2 = task2 / "reference"
    ref2.mkdir(parents=True)
    (ref2 / "apply.py").write_text("raise SystemExit(2)\n", encoding="utf-8")
    (ref2 / "copy_me.txt").write_text("not copied\n", encoding="utf-8")
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    with pytest.raises(subprocess.CalledProcessError) as exc:
        lt.overlay_reference(task2, ws2)
    assert exc.value.returncode == 2
    assert not (ws2 / "copy_me.txt").exists()


def test_load_task_reads_utf8_and_missing(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    d = tasks / "lsX"
    d.mkdir(parents=True)
    payload = {"id": "lsX", "title": "Café ☕", "required_files": []}
    (d / "task.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(lt, "TASKS", tasks)
    assert lt.load_task("lsX") == payload
    with pytest.raises(FileNotFoundError):
        lt.load_task("missing")


def test_seed_workspace_excludes_caches_and_collision_suffixes(
        tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "whack26").mkdir(parents=True)
    (repo / "whack26" / "a.py").write_text("A = 1\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_a.py").write_text(
        "def test_a(): pass\n", encoding="utf-8")
    for name in (".venv", "__pycache__", ".pytest_cache", ".hypothesis",
                 "cache"):
        (repo / name).mkdir()
        (repo / name / "secret.txt").write_text("no\n", encoding="utf-8")
    (repo / "README.txt").write_text("keep\n", encoding="utf-8")
    runs = tmp_path / "runs"
    monkeypatch.setattr(lt, "REPO", repo)
    monkeypatch.setattr(lt, "RUNS", runs)
    monkeypatch.setattr(lt.time, "strftime", lambda fmt: "20260101-120000")

    ws1 = lt.seed_workspace("t1")
    assert ws1 == runs / "lst1-20260101-120000"
    assert (ws1 / "whack26" / "a.py").read_text(encoding="utf-8") == "A = 1\n"
    assert (ws1 / "tests" / "test_a.py").exists()
    assert (ws1 / "README.txt").exists()
    for name in (".venv", "__pycache__", ".pytest_cache", ".hypothesis",
                 "cache"):
        assert not (ws1 / name).exists()
    assert lt.seed_workspace("t1") == runs / "lst1-20260101-120000-2"
    assert lt.seed_workspace("t1", suffix="-a1") == (
        runs / "lst1-20260101-120000-a1")
    assert lt.seed_workspace("t1", suffix="-a1") == (
        runs / "lst1-20260101-120000-a1-2")


def test_ls3_e2e_bench_setdefault_and_override_env_in_temp_copy(tmp_path):
    # Copy the wrapper into a throwaway root with a stub longscope_task so it
    # never touches the real repo or launches a model; only env/config is tested.
    root = tmp_path / "root"
    tools_dir = root / "tools"
    tools_dir.mkdir(parents=True)
    src = (TOOLS / "_ls3_e2e_bench.py").read_text(encoding="utf-8")
    (tools_dir / "_ls3_e2e_bench.py").write_text(src, encoding="utf-8")
    (tools_dir / "longscope_task.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "def main():\n"
        "    out = sys.argv[sys.argv.index('--out') + 1]\n"
        "    env = {k: v for k, v in os.environ.items()\n"
        "           if k.startswith('HARNESS_') or k.startswith('GGML_KVC')\n"
        "           or k.startswith('LLAMA_CTX_')}\n"
        "    Path(out).write_text(json.dumps({'env': env, 'argv': list(sys.argv)}),\n"
        "                          encoding='utf-8')\n"
        "    return 0\n", encoding="utf-8")
    out_file = root / "buildchain" / "ls3_e2e_bench" / "ls3.json"
    base_env = os.environ.copy()
    base_env.pop("PYTHONPATH", None)
    base_env.pop("HARNESS_FAIL_FAST_PHASE", None)
    base_env.pop("HARNESS_MAX_WALL_S", None)
    proc = subprocess.run(
        [sys.executable, str(tools_dir / "_ls3_e2e_bench.py")],
        cwd=str(root), env=base_env, capture_output=True, text=True,
        timeout=20, check=True)
    assert "E2E" in proc.stdout
    rec = json.loads(out_file.read_text(encoding="utf-8"))
    env = rec["env"]
    assert env["HARNESS_FAIL_FAST_PHASE"] == "1"
    assert env["HARNESS_MAX_WALL_S"] == "1500"
    assert env["HARNESS_PROFILE"] == "throughput"
    assert env["HARNESS_KV_UNIFIED"] == "1"
    assert env["HARNESS_MTP"] == "1"
    assert env["HARNESS_DRAFT_N"] == "6"
    assert env["HARNESS_BACKEND_SAMPLING"] == "0"
    assert env["HARNESS_REQUEST_QUEUE"] == "1"
    assert env["HARNESS_BLOCK_TABLE"] == "0"
    assert env["HARNESS_DETERMINISTIC_FIXERS"] == "1"
    assert env["HARNESS_ERROR_ORIGIN_TURN"] == "1"
    assert env["HARNESS_TYPECHECK"] == "mypy"
    assert env["HARNESS_REQUIRE_TYPED"] == "1"
    assert env["HARNESS_LRU_HIGH_WATER"] == "0.70"
    assert env["HARNESS_LRU_LOW_WATER"] == "0.55"
    assert env["LLAMA_CTX_CHECKPOINT_RAM_MAX"] == "8"
    assert env["HARNESS_CTK"] == "q8_0"
    assert env["HARNESS_CTV"] == "q5_1"
    assert env["GGML_KVC_ATTN"] == "1"
    assert env["HARNESS_LIVE_EVICT_PAGES"] == "0"
    assert env["HARNESS_SKELETON"] == "auto"
    assert env["HARNESS_CTX"] == "131072"
    assert env["HARNESS_NP"] == "10"
    assert env["HARNESS_WARMUP"] == "0"
    assert env["HARNESS_PARALLEL_REPAIR"] == "1"
    assert env["HARNESS_REPAIR_PREFETCH"] == "fork"
    assert os.path.normcase(env["HARNESS_EXE"]) == os.path.normcase(str(
        root / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
    assert rec["argv"][:-1] == [
        "longscope_task.py", "--task", "ls3", "--mode", "agent",
        "--planner", "model", "--protocol", "two-agent",
        "--out"]
    assert os.path.normcase(rec["argv"][-1]) == os.path.normcase(str(out_file))
    summary = json.loads(
        (root / "buildchain" / "ls3_e2e_bench" / "summary.json").read_text(
            encoding="utf-8"))
    assert summary["rc"] == 0
    assert os.path.normcase(summary["out"]) == os.path.normcase(str(out_file))

    override_env = base_env.copy()
    override_env["HARNESS_FAIL_FAST_PHASE"] = "0"
    override_env["HARNESS_MAX_WALL_S"] = "42"
    subprocess.run(
        [sys.executable, str(tools_dir / "_ls3_e2e_bench.py")],
        cwd=str(root), env=override_env, capture_output=True, text=True,
        timeout=20, check=True)
    rec2 = json.loads(out_file.read_text(encoding="utf-8"))
    assert rec2["env"]["HARNESS_FAIL_FAST_PHASE"] == "0"
    assert rec2["env"]["HARNESS_MAX_WALL_S"] == "42"


def test_regression_phase_id_preserved_in_unresolved_wrappers():
    info = lt._unresolved_phase_info({"phases": [
        {"phase_id": 4, "gate": {"exit": 1}}]})
    assert info["phase"] == 4
    assert "phase 4 unresolved" in info["reason"]
    info2 = lt._unresolved_phase_from_result({"phase_gates": [
        {"phase_id": 4, "exit": 1}]})
    assert info2["phase"] == 4
    assert "phase 4 unresolved" in info2["reason"]


def test_regression_failing_test_source_skips_hidden_to_first_visible(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_hidden.py").write_text(
        "def test_b():\n    assert False\n", encoding="utf-8")
    (ws / "tests" / "test_ls_visible_x.py").write_text(
        "def test_a():\n    assert 1 == 2\n", encoding="utf-8")
    monkeypatch.setattr(lt, "VISIBLE_TESTS", {"test_ls_visible_x.py"})
    src = lt.failing_test_source(ws, [
        "FAILED tests/test_hidden.py::test_b",
        "FAILED tests/test_ls_visible_x.py::test_a",
    ])
    assert "test_ls_visible_x.py::test_a" in src
    assert "assert 1 == 2" in src
    assert "test_hidden" not in src


def test_regression_whitespace_phase_tests_falls_back_to_auto_targets(tmp_path):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_auto.py").write_text(
        "import whack26.research.x\n", encoding="utf-8")
    base = {"required_files": ["whack26/research/x.py"], "visible_test_paths": []}
    assert lt._phase_gate_targets(ws, {**base, "phase_tests": "   "}) == [
        "tests/test_auto.py"]
    assert lt._phase_gate_targets(ws, {**base, "phase_tests": ["  ", ""]}) == [
        "tests/test_auto.py"]


def test_regression_flat_timed_out_record_is_unresolved():
    reason = lt._phase_unresolved_reason({"phase": 1, "timed_out": True})
    assert reason is not None
    assert "phase 1 unresolved" in reason and "timed out" in reason


def test_seed_workspace_explicit_repo_and_task_identity_preflight(
        tmp_path, monkeypatch):
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    (repo_a / "pkg").mkdir(parents=True)
    (repo_b / "pkg").mkdir(parents=True)
    (repo_a / "pkg" / "only_a.py").write_text("FROM_A = 1\n", encoding="utf-8")
    (repo_b / "pkg" / "only_b.py").write_text("FROM_B = 1\n", encoding="utf-8")
    (repo_b / "notes").mkdir()
    (repo_b / "notes" / "store.py").write_text("class Store: pass\n", encoding="utf-8")
    runs = tmp_path / "runs"
    monkeypatch.setattr(lt, "REPO", repo_a)
    monkeypatch.setattr(lt, "RUNS", runs)
    monkeypatch.setattr(lt.time, "strftime", lambda fmt: "20260101-120000")
    ws = lt.seed_workspace("t", repo=repo_b)
    assert (ws / "pkg" / "only_b.py").is_file()
    assert not (ws / "pkg" / "only_a.py").exists()
    task = {"id": "t", "_repo_root": str(repo_b),
            "required_files": ["pkg/only_b.py", "notes/missing.py"],
            "package": "pkg"}
    assert lt.verify_task_seed(task, ws, repo_b) == []
    issues = lt.verify_task_seed(task, ws, repo_a)
    assert any("does not match task repo" in x for x in issues)


def test_attempt_seeds_task_declared_repo_not_legacy_default(
        tmp_path, monkeypatch):
    args, task, task_dir, out = _attempt_setup(tmp_path, monkeypatch)
    other_repo = tmp_path / "other_repo"
    (other_repo / "whack26" / "research").mkdir(parents=True)
    (other_repo / "whack26" / "research" / "x.py").write_text(
        "X = 9\n", encoding="utf-8")
    (other_repo / "whack26" / "research" / "marker.py").write_text(
        "MARKER_B = 1\n", encoding="utf-8")
    task["_repo_root"] = str(other_repo)
    phase_calls = []

    def fake_phase_gate(ws, targets=None, focus=None):
        phase_calls.append(Path(ws))
        return {"exit": 0, "s": 0.01, "tail": ["1 passed"],
                "last": "1 passed", "timed_out": False}

    monkeypatch.setattr(lt, "run_phase_gate", fake_phase_gate)
    monkeypatch.setattr(lt, "run_gates", lambda *a, **k: {
        "visible": {"exit": 0, "tail": ["ok"]},
        "hidden": {"exit": 0, "tail": []}})
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    ws = Path(res["workspace"])
    assert res["repo_root"] == str(other_repo)
    assert "seed_error" not in res
    assert (ws / "whack26" / "research" / "marker.py").read_text(
        encoding="utf-8") == "MARKER_B = 1\n"
    assert phase_calls and phase_calls[0] == ws
    assert res["ok"] is True
    assert out.exists()


def test_direct_longscope_task_entrypoint_resolves_legacy_globals(tmp_path):
    script = TOOLS / "longscope_task.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--task", "__missing_task__", "--mode", "red"],
        cwd=str(TOOLS.parent), capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    assert "NameError: name 'load_task'" not in combined


def test_seed_workspace_cleanup_on_copy_failure_and_atomic_reservation(
        tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("A = 1\n", encoding="utf-8")
    runs = tmp_path / "runs"
    monkeypatch.setattr(lt, "REPO", repo)
    monkeypatch.setattr(lt, "RUNS", runs)
    monkeypatch.setattr(lt.time, "strftime", lambda fmt: "20260101-120000")
    orig = lt.shutil.copytree
    calls = []

    def flaky(src, dst, *, ignore=None, dirs_exist_ok=False):
        calls.append(Path(dst))
        if len(calls) == 1:
            (Path(dst) / "partial.py").write_text("x = 1\n", encoding="utf-8")
            raise OSError("disk full")
        return orig(src, dst, ignore=ignore, dirs_exist_ok=dirs_exist_ok)

    monkeypatch.setattr(lt.shutil, "copytree", flaky)
    with pytest.raises(OSError):
        lt.seed_workspace("t")
    assert list(runs.iterdir()) == []
    ws = lt.seed_workspace("t")
    assert ws == runs / "lst-20260101-120000"
    assert (ws / "a.py").read_text(encoding="utf-8") == "A = 1\n"


def test_attempt_missing_task_repo_returns_structured_setup_failure(
        tmp_path, monkeypatch):
    args, task, task_dir, out = _attempt_setup(tmp_path, monkeypatch)
    missing = tmp_path / "missing_repo"
    task["_repo_root"] = str(missing)
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert res["setup_failed"] is True
    assert res["setup_error"]["stage"] == "seed_workspace"
    assert res["setup_error"]["repo"] == str(missing)
    assert "does not exist" in res["setup_error"]["error"]
    assert "workspace" in res and res["workspace"] is None
    assert res["ok"] is False and res["outcome"] == "failed"
    assert "setup failed" in res["error"]
    assert out.exists()
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["setup_failed"] is True and disk["outcome"] == "failed"
    assert not (tmp_path / "runs").exists()
