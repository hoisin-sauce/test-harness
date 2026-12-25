"""Tests for the staged mutmut audit helper (no real mutmut runs)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import _mutmut_audit as ma  # noqa: E402


def test_progress_regex_parses_counts():
    line = "⠧ 176/176  🎉 175 🫥 0  ⏰ 0  🤔 0  🙁 1  🔇 0  🧙 0"
    m = ma.PROGRESS_RE.findall(line)
    assert m
    done, total, killed, skipped, timeout, susp, survived, no_tests, failed = map(int, m[-1])
    assert (done, total, killed, survived, timeout) == (176, 176, 175, 1, 0)


def test_write_cfg_uses_relative_mutants_dir(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    mutants = tmp_path / "mutants" / "outcome"
    ma._write_cfg(stage, "outcome.py", ["test_a.py", "test_b.py"], mutants)
    text = (stage / "setup.cfg").read_text(encoding="utf-8")
    assert "source_paths = ." in text
    assert "mutants_dir = ../mutants/outcome" in text
    assert "only_mutate =\n    outcome.py" in text
    assert "test_a.py" in text and "test_b.py" in text


def test_subprocess_env_prepends_pythonpath(monkeypatch):
    monkeypatch.setattr(ma, "MUTMUT_PYTHONPATH", r"C:\mutmut-site")
    monkeypatch.setenv("PYTHONPATH", r"C:\other")
    env = ma._subprocess_env()
    assert env["PYTHONPATH"].startswith(r"C:\mutmut-site")
    assert r"C:\other" in env["PYTHONPATH"]


def test_run_py_executes_and_reports(tmp_path):
    rc, out, err, timed_out = ma._run_py(
        tmp_path, "import sys; print('hello'); sys.exit(3)", timeout=10)
    assert rc == 3 and "hello" in out and err == "" and timed_out is False


def test_run_py_timeout_kills_process(tmp_path, monkeypatch):
    monkeypatch.setattr(ma, "MUTMUT_PY", Path(sys.executable))
    killed = []
    monkeypatch.setattr(ma.subprocess, "run",
                        lambda *a, **k: killed.append(a) or None)
    rc, out, err, timed_out = ma._run_py(
        tmp_path, "import time; time.sleep(30)", timeout=0.2)
    assert timed_out is True and rc == -9 and killed
    args = killed[0][0]
    assert "/PID" in args and args[args.index("/PID") + 1] != "XX/PIDXX"


def test_generate_mutants_reads_meta_keys(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    stage.mkdir()
    mutants_root = tmp_path / "mutants"
    mdir = mutants_root / "attempts"
    mdir.mkdir(parents=True)
    (mdir / "attempts.py.meta").write_text(json.dumps({
        "exit_code_by_key": {"attempts.x_b__mutmut_2": None,
                             "attempts.x_a__mutmut_1": None},
    }), encoding="utf-8")
    monkeypatch.setattr(ma, "MUTANTS_ROOT", mutants_root)
    monkeypatch.setattr(ma, "_run_py", lambda *a, **k: (0, "", "", False))
    assert ma._generate_mutants(stage, "attempts.py") == [
        "attempts.x_a__mutmut_1", "attempts.x_b__mutmut_2"]


def _fake_repo(tmp_path):
    root = tmp_path / "repo"
    (root / "tools").mkdir(parents=True)
    (root / "tools" / "attempts.py").write_text("x = 1\n", encoding="utf-8")
    return root


def test_run_module_sample_writes_result_and_cleans(tmp_path, monkeypatch):
    root = _fake_repo(tmp_path)
    stage = tmp_path / "stage"
    stage.mkdir()
    mutants_root = tmp_path / "mutants"
    results_dir = tmp_path / "results"
    monkeypatch.setattr(ma, "ROOT", root)
    monkeypatch.setattr(ma, "STAGE", stage)
    monkeypatch.setattr(ma, "MUTANTS_ROOT", mutants_root)
    monkeypatch.setattr(ma, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(ma, "_copy_stage", lambda: stage)
    monkeypatch.setattr(ma, "_generate_mutants",
                        lambda st, mod, timeout=120: ["m1", "m2", "m3"])
    calls = []

    def fake_mutmut(st, args, timeout):
        calls.append(list(args))
        if args[:2] == ["results"]:
            return 0, "m2: survived\nm1: killed\n", "", False
        mdir = mutants_root / "attempts"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "attempts.py.meta").write_text("{}", encoding="utf-8")
        return 0, "1/3  🎉 0 🫥 0  ⏰ 0  🤔 0  🙁 1  🔇 0  🧙 0\n", "", False

    monkeypatch.setattr(ma, "_mutmut", fake_mutmut)
    res = ma.run_module("attempts.py", ["test_support_modules.py"],
                        timeout=30, sample=2)
    assert res["touched"] is True
    assert res["mutants_generated"] == 3
    assert res["sampled"] is True
    assert res["progress"]["survived"] == 1
    assert res["survivors"] == ["m2: survived"]
    assert calls[0][:3] == ["run", "--max-children", "1"]
    assert calls[0][3:] == ["m1", "m3"]
    saved = json.loads((results_dir / "attempts.json").read_text(encoding="utf-8"))
    assert saved["module"] == "attempts.py"
    assert not (mutants_root / "attempts").exists()
    assert not stage.exists()


def test_run_module_full_run_parses_survivor_diffs(tmp_path, monkeypatch):
    root = _fake_repo(tmp_path)
    stage = tmp_path / "stage"
    stage.mkdir()
    mutants_root = tmp_path / "mutants"
    results_dir = tmp_path / "results"
    monkeypatch.setattr(ma, "ROOT", root)
    monkeypatch.setattr(ma, "STAGE", stage)
    monkeypatch.setattr(ma, "MUTANTS_ROOT", mutants_root)
    monkeypatch.setattr(ma, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(ma, "_copy_stage", lambda: stage)

    def fake_mutmut(st, args, timeout):
        if args[:2] == ["results"]:
            return 0, "attempts.x_a__mutmut_1: survived\n", "", False
        if args and args[0] == "show":
            return 0, "--- attempts.py\n+++ attempts.py\n@@ -1 +1 @@\n-a\n+b\n", "", False
        mdir = mutants_root / "attempts"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "attempts.py.meta").write_text(json.dumps({
            "exit_code_by_key": {"attempts.x_a__mutmut_1": None}}), encoding="utf-8")
        return 0, "1/1  🎉 0 🫥 0  ⏰ 0  🤔 0  🙁 1  🔇 0  🧙 0\n", "", False

    monkeypatch.setattr(ma, "_mutmut", fake_mutmut)
    res = ma.run_module("attempts.py", ["test_support_modules.py"], timeout=30)
    assert res["sampled"] is False
    assert res["mutants_generated"] == 1
    assert res["survivors"] == ["attempts.x_a__mutmut_1: survived"]
    assert "attempts.x_a__mutmut_1" in res["survivor_diffs"]


def test_run_module_missing_module_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(ma, "ROOT", tmp_path)
    (tmp_path / "tools").mkdir()
    with pytest.raises(FileNotFoundError):
        ma.run_module("does_not_exist.py", ["test_x.py"])


def test_run_fallback_module_counts_kills_and_survivors(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "tools").mkdir(parents=True)
    (root / "tools" / "top.py").write_text("x = 1\n", encoding="utf-8")
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "top.py").write_text("x = 1\n", encoding="utf-8")
    results_dir = tmp_path / "results"
    monkeypatch.setattr(ma, "ROOT", root)
    monkeypatch.setattr(ma, "STAGE", stage)
    monkeypatch.setattr(ma, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(ma, "_copy_stage", lambda: stage)
    import mutation as _mut
    monkeypatch.setattr(_mut, "generate_mutants",
                        lambda src, lines, cap=10: [("line 1: bin mutated", "x = 2"),
                                                    ("line 1: bool mutated", "x = 3")])
    rcs = iter([0, 1, 0])
    calls = []
    class R:
        def __init__(self, rc):
            self.returncode = rc
            self.stdout = ""
            self.stderr = ""
    def fake_run(cmd, **kw):
        calls.append((cmd, kw, (stage / "top.py").read_text(encoding="utf-8")))
        return R(next(rcs))
    monkeypatch.setattr(ma.subprocess, "run", fake_run)
    res = ma.run_fallback_module("top.py", ["test_x.py"], sample=2, timeout=10)
    assert res["engine"] == "ast_fallback"
    assert res["touched"] is True
    assert res["mutants_generated"] == 2
    assert res["tests"] == ["test_x.py"] and "TESTS" not in res
    assert "timeout" in res["progress"] and "XXtimeoutXX" not in res["progress"]
    assert res["progress"]["killed"] == 1
    assert res["progress"]["survived"] == 1
    assert len(res["survivors"]) == 1
    assert (results_dir / "top.json").exists()
    assert [c[2] for c in calls] == ["x = 1\n", "x = 2", "x = 3"]
    assert not stage.exists()
