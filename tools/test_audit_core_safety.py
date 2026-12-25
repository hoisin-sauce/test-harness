"""Regression tests for workspace guard, edit verifier, integrity, generated
tests and long-scope task edge cases (CPU-only, no model/GPU calls)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import edit_verifier as ev  # noqa: E402
import generated_tests as gt  # noqa: E402
import integrity  # noqa: E402
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
import workspace_guard as wg  # noqa: E402


_ENV_KEYS = (
    "HARNESS_FAIL_FAST_PHASE", "HARNESS_MAX_WALL_S", "HARNESS_DEADLINE_TS",
    "HARNESS_GATE_TIMEOUT_S", "HARNESS_FINAL_GATE_TIMEOUT_S",
    "HARNESS_PYTEST_XDIST", "HARNESS_EVENTS_PATH",
    "HARNESS_QUESTIONS_PATH", "HARNESS_AGENT_LOG_PATH",
)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    lt._GATE_CACHE.clear()
    lt._XDIST_CACHE.clear()
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(lt, "VISIBLE_TESTS", set())
    monkeypatch.setattr(lt, "HIDDEN_TESTS", set())
    lt._agent_log.reset()
    lt._events.configure(None, None)
    yield
    lt._GATE_CACHE.clear()
    lt._XDIST_CACHE.clear()
    lt._agent_log.reset()
    lt._events.configure(None, None)


# ---------------------------------------------------------------------------
# 1. workspace_guard: dot-prefixed + Windows case-insensitive paths
# ---------------------------------------------------------------------------

def test_workspace_guard_normalizes_dot_and_case_variants(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "tests").mkdir()
    (ws / "tests" / "test_eval.py").write_text("", encoding="utf-8")
    (ws / "tests" / "test_agent_ok.py").write_text("", encoding="utf-8")
    (ws / ".harness").mkdir()
    (ws / ".harness" / "integrity.json").write_text("{}", encoding="utf-8")
    (ws / "conftest.py").write_text("", encoding="utf-8")

    assert wg.is_evaluator_path("./tests/test_x.py") is True
    assert wg.is_evaluator_path("Tests/test_x.py") is True
    assert wg.is_evaluator_path("TESTS\\sub\\test_x.py") is True
    assert wg.is_evaluator_path("tests/test_agent_ok.py") is False
    assert wg.is_test_infra_path("./conftest.py") is True
    assert wg.is_test_infra_path("Conftest.py") is True
    assert wg.is_test_infra_path("Tests/conftest.py") is True
    assert wg.is_locked_path("./tests/test_eval.py") is True
    assert wg.is_locked_path("Tests/test_eval.py") is True
    assert wg.is_locked_path("./conftest.py") is True
    assert wg.is_locked_path(".Harness/integrity.json") is True
    assert wg.is_locked_path("pkg/../.git/config") is True
    assert wg.is_locked_path("pkg/mod.py") is False
    assert wg.is_locked_path("tests/test_agent_ok.py") is False

    assert wg.resolve_workspace_path(ws, "./pkg/mod.py", must_exist=True) is not None
    assert wg.resolve_workspace_path(ws, "pkg/./mod.py", must_exist=True) is not None
    for bad in (
        "./tests/test_eval.py",
        "Tests/test_eval.py",
        "TESTS/test_eval.py",
        "tests/test_eval.py",
        "./conftest.py",
        "Conftest.py",
        "Tests/conftest.py",
        "./.Harness/integrity.json",
        ".HARNESS/integrity.json",
        "./.git/config",
        "pkg/../pkg/mod.py",
        "pkg/../../secret.py",
    ):
        assert wg.resolve_workspace_path(ws, bad) is None, bad
    assert wg.resolve_workspace_path(ws, "tests/test_agent_ok.py") is not None


# ---------------------------------------------------------------------------
# 2. edit_verifier: NUL ValueError, no-op consistency, duplicate defs, batch
# ---------------------------------------------------------------------------

def test_edit_verifier_nul_valueerror_and_nonpython_noop():
    bad = ev.verify_source("a.py", "x = 1\n", "x = 1\x00\n")
    assert bad["ok"] is False and bad["checks"]["syntax"] is False
    assert any("syntax:" in e for e in bad["errors"])

    same_txt = ev.verify_source("notes.txt", "abc", "abc")
    assert same_txt["ok"] is False and same_txt["checks"]["noop"] is False
    changed_txt = ev.verify_source("notes.txt", "abc", "def")
    assert changed_txt["ok"] is True and changed_txt["checks"]["noop"] is True


def test_edit_verifier_duplicate_decorated_defs_and_legit_patterns():
    dup = "@dec\ndef f():\n    pass\n\n@dec\ndef f():\n    pass\n"
    res = ev.verify_source("a.py", "", dup)
    assert res["ok"] is False and res["checks"]["duplicate_def"] is False
    assert any("duplicate def f" in e for e in res["errors"])

    mixed = "@dec\ndef f():\n    pass\n\ndef f():\n    pass\n"
    res2 = ev.verify_source("a.py", "", mixed)
    assert res2["ok"] is False and res2["checks"]["duplicate_def"] is False

    prop = (
        "class C:\n"
        "    @property\n"
        "    def x(self):\n"
        "        return 1\n\n"
        "    @x.setter\n"
        "    def x(self, v):\n"
        "        self._x = v\n")
    res3 = ev.verify_source("a.py", "", prop)
    assert res3["ok"] is True, res3["errors"]

    overload = (
        "from typing import overload\n\n"
        "@overload\n"
        "def f(x: int) -> int: ...\n\n"
        "@overload\n"
        "def f(x: str) -> str: ...\n\n"
        "def f(x):\n"
        "    return x\n")
    res4 = ev.verify_source("a.py", "", overload)
    assert res4["ok"] is True, res4["errors"]


def test_edit_verifier_batch_missing_workspace_copy_failure_and_ignores(tmp_path,
                                                                        monkeypatch):
    missing = ev.verify_batch(tmp_path / "missing", [
        {"path": "a.py", "find": "x", "replace": "y"}])
    assert missing["ok"] is False and "error" in missing

    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (ws / ".venv").mkdir()
    (ws / ".venv" / "huge.txt").write_text("skip", encoding="utf-8")
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("skip", encoding="utf-8")
    (ws / ".harness").mkdir()
    (ws / ".harness" / "state.json").write_text("{}", encoding="utf-8")
    seen_dirs = []
    orig_apply = ta.apply_edits

    def spy_apply(tws, *a, **k):
        seen_dirs.append((tws / ".venv").exists())
        seen_dirs.append((tws / ".git").exists())
        seen_dirs.append((tws / ".harness").exists())
        return orig_apply(tws, *a, **k)

    monkeypatch.setattr(ta, "apply_edits", spy_apply)
    res = ev.verify_batch(ws, [
        {"path": "pkg/a.py", "find": "x = 1", "replace": "x = 2"}])
    assert res["ok"] is True and seen_dirs == [False, False, False]

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copytree", boom)
    failed = ev.verify_batch(ws, [{"path": "pkg/a.py", "find": "x", "replace": "y"}])
    assert failed["ok"] is False and "disk full" in failed["error"]


# ---------------------------------------------------------------------------
# 3. integrity: missing visible restore, directory/symbolic tamper, collisions
# ---------------------------------------------------------------------------

def test_integrity_restores_deleted_visible_and_handles_directory_target(tmp_path):
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    src = task_dir / "visible" / "test_v.py"
    src.write_text("def test_v():\n    assert True\n", encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    target = ws / "tests" / "test_ls_visible_test_v.py"
    shutil.copy2(src, target)
    integ = integrity.Integrity(ws, task_dir, {
        "visible_test_paths": ["tests/test_ls_visible_test_v.py"]})
    integ.record()

    target.unlink()
    chk = integ.verify_and_restore(ws)
    assert chk["ok"] is False and chk["restored"] == ["tests/test_ls_visible_test_v.py"]
    assert chk["tampered"][0]["actual"] is None
    assert chk["tampered"][0]["restored_from_task"] is True
    assert target.read_text(encoding="utf-8") == "def test_v():\n    assert True\n"

    # Directory replacement is reported as tamper, not a crash; restore works.
    target.unlink()
    target.mkdir()
    (target / "junk.txt").write_text("junk", encoding="utf-8")
    chk2 = integ.verify_and_restore(ws)
    assert chk2["ok"] is False and chk2["tampered"][0]["actual"] is None
    assert target.is_file()
    assert target.read_text(encoding="utf-8") == "def test_v():\n    assert True\n"

    # Hidden verification with a directory replacement also reports tamper.
    (task_dir / "hidden").mkdir()
    hid = task_dir / "hidden" / "test_h.py"
    hid.write_text("def test_h():\n    pass\n", encoding="utf-8")
    integ2 = integrity.Integrity(ws, task_dir, {})
    integ2.record()
    hdst = ws / "tests" / "test_ls_hidden_test_h.py"
    hdst.mkdir()
    hchk = integ2.verify_hidden(ws)
    assert hchk["ok"] is False and hchk["tampered"][0]["actual"] is None


def test_integrity_restores_symlink_replacement_without_touching_outside(tmp_path):
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    src = task_dir / "visible" / "test_v.py"
    src.write_text("def test_v():\n    assert True\n", encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    target = ws / "tests" / "test_ls_visible_test_v.py"
    shutil.copy2(src, target)
    integ = integrity.Integrity(ws, task_dir, {
        "visible_test_paths": ["tests/test_ls_visible_test_v.py"]})
    integ.record()
    outside = tmp_path / "secret.py"
    outside.write_text("SECRET = 'keep'\n", encoding="utf-8")
    target.unlink()
    try:
        os.symlink(outside, target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    chk = integ.verify_and_restore(ws)
    assert chk["ok"] is False and chk["tampered"][0]["actual"] is None
    assert not target.is_symlink() and target.is_file()
    assert target.read_text(encoding="utf-8") == "def test_v():\n    assert True\n"
    assert outside.read_text(encoding="utf-8") == "SECRET = 'keep'\n"


def test_integrity_disambiguates_flattening_collisions_with_copy_tests(tmp_path):
    task_dir = tmp_path / "task"
    (task_dir / "hidden" / "sub").mkdir(parents=True)
    (task_dir / "hidden" / "sub" / "test_h.py").write_text(
        "def test_nested():\n    pass\n", encoding="utf-8")
    (task_dir / "hidden" / "sub_test_h.py").write_text(
        "def test_flat():\n    pass\n", encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    integ = integrity.Integrity(ws, task_dir, {})
    summary = integ.record()
    assert summary["hidden_locked"] == 2

    n = lt.copy_tests(task_dir / "hidden", ws)
    assert n == 2
    copied = sorted(p.name for p in (ws / "tests").iterdir())
    assert len(copied) == 2 and len(set(copied)) == 2
    assert set(f"tests/{name}" for name in copied) == set(integ.hidden)
    contents = {p.read_text(encoding="utf-8") for p in (ws / "tests").iterdir()}
    assert contents == {
        "def test_nested():\n    pass\n",
        "def test_flat():\n    pass\n",
    }
    assert integ.verify_hidden(ws) == {"ok": True, "tampered": []}


# ---------------------------------------------------------------------------
# 4. generated_tests: hash validation, path safety, record_run, refresh
# ---------------------------------------------------------------------------

def test_generated_verify_requires_hash_and_rejects_unsafe_manifest_paths(tmp_path):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    good = ws / "tests" / "test_agent_ok.py"
    good.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    outside = tmp_path / "secret.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")

    assert gt.record(ws, "../secret.py") == {}
    assert gt.record(ws, str(outside)) == {}
    assert gt.active_paths(ws) == []
    ent = gt.record(ws, "./tests/test_agent_ok.py", phase=1)
    assert ent["path"] == "tests/test_agent_ok.py"
    assert gt.active_paths(ws) == ["tests/test_agent_ok.py"]

    nohash = ws / "tests" / "test_agent_nohash.py"
    nohash.write_text("def test_n(): pass\n", encoding="utf-8")
    data = gt.load(ws)
    data["tests"]["../secret.py"] = {"status": "active", "sha256": "deadbeef"}
    data["tests"][str(outside)] = {"status": "active", "sha256": "deadbeef"}
    data["tests"]["tests/test_agent_nohash.py"] = {"status": "active"}
    gt.save(ws, data)
    assert gt.active_paths(ws) == ["tests/test_agent_nohash.py",
                                   "tests/test_agent_ok.py"]
    ver = gt.verify(ws)
    assert ver["ok"] is False
    assert any(i["why"] == "missing_hash"
               and i["path"] == "tests/test_agent_nohash.py"
               for i in ver["issues"])
    assert sum(1 for i in ver["issues"] if i["why"] == "invalid_path") == 2
    assert "tests/test_agent_ok.py" in ver["active"]
    assert "../secret.py" not in ver["active"]


def test_generated_record_run_type_robustness_and_refresh_discarded(tmp_path):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    rel = "tests/test_agent_phase1.py"
    p = ws / rel
    p.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    gt.record(ws, rel, phase=1)
    gt.record_run(ws, None, tail="line1\nline2", elapsed_s="not-a-number")
    ent = gt.load(ws)["tests"][rel]["last_advisory_run"]
    assert ent["exit"] == 1 and ent["passed"] is False
    assert ent["tail"] == ["line1", "line2"] and ent["elapsed_s"] is None
    gt.record_run(ws, 0, tail=123, elapsed_s="1.5")
    ent2 = gt.load(ws)["tests"][rel]["last_advisory_run"]
    assert ent2["exit"] == 0 and ent2["passed"] is True
    assert ent2["tail"] == [] and ent2["elapsed_s"] == 1.5

    gt.mark_discarded(ws, rel, note="stale")
    assert gt.load(ws)["tests"][rel]["status"] == "discarded"
    assert p.exists()
    gt.refresh_after_restore(ws, reason="revert")
    assert not p.exists()
    assert gt.active_paths(ws) == []
    assert gt.verify(ws)["ok"] is True
    assert gt.load(ws)["tests"][rel]["status"] == "discarded"


# ---------------------------------------------------------------------------
# 5. longscope_task: collisions, overlay ordering, gates, focus, phase helpers
# ---------------------------------------------------------------------------

def test_copy_tests_disambiguates_nested_flat_collision(tmp_path):
    src = tmp_path / "visible"
    (src / "sub").mkdir(parents=True)
    (src / "plain.py").write_text("PLAIN = 1\n", encoding="utf-8")
    (src / "sub" / "test_h.py").write_text("NESTED = 1\n", encoding="utf-8")
    (src / "sub_test_h.py").write_text("FLAT = 1\n", encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    assert lt.copy_tests(src, ws) == 3
    names = wg.map_test_names("visible", ["plain.py", "sub/test_h.py",
                                          "sub_test_h.py"])
    assert set(names.values()) == {p.name for p in (ws / "tests").iterdir()}
    assert len(set(names.values())) == 3
    assert names["plain.py"] == "test_ls_visible_plain.py"
    assert (ws / "tests" / names["sub/test_h.py"]).read_text(
        encoding="utf-8") == "NESTED = 1\n"
    assert (ws / "tests" / names["sub_test_h.py"]).read_text(
        encoding="utf-8") == "FLAT = 1\n"


def test_overlay_reference_preserves_nested_apply_and_orders_apply_last(
        tmp_path, monkeypatch):
    monkeypatch.setattr(lt, "PY", Path(sys.executable))
    task_dir = tmp_path / "task"
    ref = task_dir / "reference"
    (ref / "sub").mkdir(parents=True)
    (ref / "data.txt").write_text("static\n", encoding="utf-8")
    (ref / "sub" / "apply.py").write_text("NESTED = 1\n", encoding="utf-8")
    (ref / "apply.py").write_text(
        "from pathlib import Path\n"
        "data = Path('data.txt').read_text(encoding='utf-8').strip()\n"
        "Path('applied.txt').write_text(data + '+applied\\n', encoding='utf-8')\n",
        encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    n = lt.overlay_reference(task_dir, ws)
    assert n == 3
    assert (ws / "data.txt").read_text(encoding="utf-8") == "static\n"
    assert (ws / "sub" / "apply.py").read_text(encoding="utf-8") == "NESTED = 1\n"
    assert not (ws / "apply.py").exists()
    # apply.py ran after the static overlay and therefore saw data.txt.
    assert (ws / "applied.txt").read_text(encoding="utf-8") == "static+applied\n"

    # Failure rolls back static overlays from this call.
    task2 = tmp_path / "task2"
    ref2 = task2 / "reference"
    ref2.mkdir(parents=True)
    (ref2 / "apply.py").write_text("raise SystemExit(4)\n", encoding="utf-8")
    (ref2 / "keep.txt").write_text("new\n", encoding="utf-8")
    (ref2 / "old.txt").write_text("new\n", encoding="utf-8")
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    (ws2 / "old.txt").write_text("old\n", encoding="utf-8")
    with pytest.raises(subprocess.CalledProcessError) as exc:
        lt.overlay_reference(task2, ws2)
    assert exc.value.returncode == 4
    assert not (ws2 / "keep.txt").exists()
    assert (ws2 / "old.txt").read_text(encoding="utf-8") == "old\n"


def test_run_gates_excludes_all_generated_tests_from_authoritative_gates(
        tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_real.py").write_text(
        "def test_real():\n    assert True\n", encoding="utf-8")
    (ws / "tests" / "test_agent_active.py").write_text(
        "def test_a():\n    assert True\n", encoding="utf-8")
    (ws / "tests" / "test_agent_discarded.py").write_text(
        "def test_d():\n    assert True\n", encoding="utf-8")
    (ws / "tests" / "test_agent_untracked.py").write_text(
        "def test_u():\n    assert True\n", encoding="utf-8")
    gt.record(ws, "tests/test_agent_active.py", phase=1)
    gt.record(ws, "tests/test_agent_discarded.py", phase=2)
    gt.mark_discarded(ws, "tests/test_agent_discarded.py", note="stale")
    calls = []

    def fake_run_pytest(path, target, timeout=None, ignore=None):
        calls.append((Path(path), target,
                      sorted(ignore) if ignore is not None else None))
        return {"exit": 0, "s": 0.01, "tail": ["ok"], "timed_out": False}

    monkeypatch.setattr(lt, "run_pytest", fake_run_pytest)
    out = lt.run_gates(ws, {"id": "ls9"}, "agent")
    assert out["complete"] is True and out["visible"]["exit"] == 0
    authoritative = [c for c in calls if c[1] == "tests/"]
    assert len(authoritative) == 1
    assert authoritative[0][2] == [
        "tests/test_agent_active.py", "tests/test_agent_discarded.py",
        "tests/test_agent_untracked.py"]
    advisory = [c for c in calls if isinstance(c[1], list)]
    assert len(advisory) == 1
    assert advisory[0][1] == ["tests/test_agent_active.py"]
    assert out["self_tests"]["files"] == ["tests/test_agent_active.py"]

    # Hidden gate snapshots also ignore generated tests copied from ws.
    tasks = tmp_path / "tasks"
    (tasks / "ls9" / "hidden").mkdir(parents=True)
    (tasks / "ls9" / "hidden" / "test_hid.py").write_text(
        "def test_hid():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(lt, "TASKS", tasks)
    calls.clear()
    out2 = lt.run_gates(ws, {"id": "ls9", "hidden": True}, "agent")
    assert out2["complete"] is True and out2["hidden"]["exit"] == 0
    hidden_calls = [c for c in calls if c[0] != ws and c[1] == "tests/"]
    assert len(hidden_calls) == 1
    assert "tests/test_agent_untracked.py" in hidden_calls[0][2]
    assert "tests/test_agent_active.py" in hidden_calls[0][2]


def test_run_gates_cleans_snapshot_on_verify_hidden_error_and_fails_closed(
        tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    (tasks / "ls9" / "hidden").mkdir(parents=True)
    (tasks / "ls9" / "hidden" / "test_hid.py").write_text(
        "def test_hid():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(lt, "TASKS", tasks)
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)

    class FakeIntegrity:
        def verify_and_restore(self, tree):
            return {"ok": True, "tampered": [], "restored": []}

        def verify_hidden(self, tree):
            raise RuntimeError("verify hidden exploded")

    monkeypatch.setattr(lt, "run_pytest", lambda *a, **k: {
        "exit": 0, "s": 0.01, "tail": ["ok"], "timed_out": False})
    out = lt.run_gates(ws, {"id": "ls9", "hidden": True}, "agent",
                       integrity=FakeIntegrity())
    assert out["complete"] is False
    assert out["hidden"]["state"] == "error"
    assert any("verify hidden exploded" in t for t in out["hidden"]["tail"])
    assert list(tmp_path.glob("ws-hidden-*")) == []

    # Gate runner exceptions become fail-closed error states.
    def boom(*a, **k):
        raise RuntimeError("pytest exploded")

    monkeypatch.setattr(lt, "run_pytest", boom)
    out2 = lt.run_gates(ws, {"id": "ls9", "hidden": True}, "agent")
    assert out2["complete"] is False
    assert out2["visible"]["state"] == "error"
    assert out2["hidden"]["state"] == "error"
    assert out2["visible"]["exit"] != 0 and out2["hidden"]["exit"] != 0
    assert list(tmp_path.glob("ws-hidden-*")) == []


def test_phase_gate_excludes_generated_and_focus_validation_is_safe(tmp_path,
                                                                    monkeypatch):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "pkg" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (ws / "tests" / "test_real.py").write_text(
        "import pkg.mod\n\n# def test_fake():\n"
        "def test_real():\n    assert True\n\n"
        "class TestC:\n    def test_m(self):\n        assert True\n",
        encoding="utf-8")
    (ws / "tests" / "test_agent_generated.py").write_text(
        "def test_gen():\n    assert True\n", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("def test_evil():\n    pass\n", encoding="utf-8")

    base = {"required_files": ["pkg/mod.py"], "visible_test_paths": []}
    assert lt._phase_gate_targets(ws, base) == ["tests/test_real.py"]
    assert lt._phase_gate_targets(ws, {
        **base, "phase_tests": ["tests/test_agent_generated.py",
                                "tests/test_real.py"]}) == ["tests/test_real.py"]
    assert lt._phase_gate_targets(ws, {
        **base, "phase_tests": ["tests/test_agent_generated.py"]}) == [
            "tests/test_real.py"]

    assert lt._focus_node_valid(ws, "tests/test_real.py::test_real") is True
    assert lt._focus_node_valid(ws, "tests/test_real.py::TestC::test_m") is True
    assert lt._focus_node_valid(ws, "tests/test_real.py::test_fake") is False
    assert lt._focus_node_valid(ws, "tests/test_real.py::test_re") is False
    assert lt._focus_node_valid(ws, "tests/test_real.py::") is False
    assert lt._focus_node_valid(ws, "../outside.py::test_evil") is False
    assert lt._focus_node_valid(ws, f"{outside}::test_evil") is False
    assert lt._focus_node_valid(
        ws, "tests/test_agent_generated.py::test_gen") is False

    seen = []

    def fake_run(cmd, cwd, timeout, log):
        seen.append(list(cmd))
        return 0, ["1 passed"], 0.01

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    lt.run_phase_gate(ws, ["tests/"])
    assert "--ignore=tests/test_agent_generated.py" in seen[-1]
    lt.run_phase_gate(ws, ["tests/test_agent_generated.py"])
    assert "tests/" in seen[-1]
    assert "--ignore=tests/test_agent_generated.py" in seen[-1]
    lt.run_phase_gate(ws, ["tests/test_real.py"])
    assert seen[-1][-1] == "tests/test_real.py"


def test_phase_unresolved_helpers_honor_explicit_unresolved_and_reason():
    assert lt._phase_unresolved_reason({
        "phase": 1, "unresolved": True,
        "reason": "repair budget exhausted"}) == (
            "phase 1 unresolved after repair budget: repair budget exhausted")
    assert "marked unresolved" in lt._phase_unresolved_reason({
        "phase": 2, "unresolved": True})
    assert lt._phase_unresolved_reason({
        "phase": 3, "unresolved": False, "reason": "x",
        "gate": {"exit": 0}, "oracle": {"ok": True}}) is None

    info = lt._unresolved_phase_info({"phases": [{
        "phase": 4, "gate": {"exit": 0}, "unresolved": True,
        "reason": "agent tests still failing"}]})
    assert info["phase"] == 4 and "agent tests still failing" in info["reason"]
    info2 = lt._unresolved_phase_from_result({"phase_gates": [{
        "phase": 5, "unresolved": True, "reason": "budget"}]})
    assert info2["phase"] == 5 and "budget" in info2["reason"]
    chk = lt._describe_unresolved_phase({
        "phase": 6, "unresolved": True, "reason": "explicit stop"})
    assert chk["phase"] == 6 and "explicit stop" in chk["reason"]


def test_phase_gate_targets_malformed_phase_tests(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "pkg" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (ws / "tests" / "test_mod.py").write_text(
        "import pkg.mod\n\ndef test_m():\n    pass\n", encoding="utf-8")
    base = {"required_files": ["pkg/mod.py"], "visible_test_paths": []}
    for malformed in ({"bad": 1}, 123, [" ", None, 5], [["nested"]]):
        assert lt._phase_gate_targets(
            ws, {**base, "phase_tests": malformed}) == ["tests/test_mod.py"]
    assert lt._phase_gate_targets(ws, None) == ["tests/"]


def _attempt_env(tmp_path, monkeypatch, *, args_overrides=None,
                 task_overrides=None):
    repo = tmp_path / "repo"
    (repo / "whack26" / "research").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "whack26" / "research" / "x.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "tests" / "test_x.py").write_text(
        "from whack26.research.x import X\n\ndef test_x():\n    assert X == 1\n",
        encoding="utf-8")
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    monkeypatch.setattr(lt, "REPO", repo)
    monkeypatch.setattr(lt, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(lt, "PY", Path(sys.executable))
    out = tmp_path / "out.json"
    opts = {
        "mode": "reference", "planner": "scripted", "protocol": "single",
        "plan_file": None, "max_phases": None, "oracle": False,
        "oracle_strict": False, "out": str(out), "planned_changes": None,
        "answers": None, "extra_context": [],
    }
    if args_overrides:
        opts.update(args_overrides)
    args = argparse.Namespace(**opts)
    task = {
        "id": "t", "title": "t", "spec": ["x"],
        "required_files": ["whack26/research/x.py"],
        "phases": [
            {"id": 1, "goal": "a", "files": ["whack26/research/x.py"]},
            {"id": 2, "goal": "b", "files": ["whack26/research/x.py"],
             "depends_on": [1]},
            {"id": 3, "goal": "c", "files": ["whack26/research/x.py"],
             "depends_on": [2]},
        ],
        "visible": False,
    }
    if task_overrides:
        task.update(task_overrides)
    return args, task, task_dir, out


def test_attempt_oracle_evidence_none_and_missing_planned_changes(
        tmp_path, monkeypatch):
    args, task, task_dir, out = _attempt_env(
        tmp_path, monkeypatch,
        args_overrides={"planned_changes": str(tmp_path / "missing_plan.md")})
    monkeypatch.setattr(lt, "run_gates", lambda *a, **k: {
        "visible": {"exit": 0, "tail": []}, "hidden": {"exit": 0, "tail": []}})
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert res["oracle_ok"] is None and res["corpus_ok"] is None
    assert res["planned_changes_file"] == str(
        (tmp_path / "missing_plan.md").resolve())
    assert res["planned_changes_chars"] == 0
    assert res.get("planned_changes_missing") is True
    assert out.exists()


def test_attempt_early_oracle_gate_timings_and_attempt_sync_done(
        tmp_path, monkeypatch):
    args, task, task_dir, out = _attempt_env(tmp_path, monkeypatch)
    done_calls = []

    class FakeSync:
        def done(self, attempt_id):
            done_calls.append(attempt_id)

    oracle_base = {"gate": {"ok": False}, "classification": {"ok": False},
                   "file": str(tmp_path / "relations.py")}
    res = lt._run_attempt(args, task, task_dir, "", None, oracle_base, None,
                          0, 1, attempt_sync=FakeSync())
    assert done_calls == [0]
    assert res["oracle_ok"] is False and res["corpus_ok"] is None
    assert "elapsed_s" in res and "attempt_wall_s" in res["timings"]
    assert out.exists()
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["oracle_ok"] is False and disk["elapsed_s"] == res["elapsed_s"]

    # Errors inside the attempt still release the barrier slot.
    def boom(*a, **k):
        raise RuntimeError("attempt failed")

    done2 = []
    monkeypatch.setattr(lt, "_run_attempt_impl", boom)
    fake_sync2 = type("Sync", (), {"done": lambda self, i: done2.append(i)})()
    with pytest.raises(RuntimeError):
        lt._run_attempt(args, task, task_dir, "", None, None, None, 2, 3,
                        attempt_sync=fake_sync2)
    assert done2 == [2]


def test_attempt_negative_max_phases_normalized(tmp_path, monkeypatch):
    args, task, task_dir, _out = _attempt_env(
        tmp_path, monkeypatch,
        args_overrides={"mode": "agent", "planner": "model",
                        "protocol": "design", "max_phases": -4})
    captured = {}

    def fake_run(ws, task_arg, log, **kwargs):
        captured.update(kwargs)
        return {"protocol": "design", "phases": [], "calls": [],
                "design": {"status": "failed", "questions": []},
                "timings": {}}

    monkeypatch.setattr(ta, "run", fake_run)
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert captured["max_phases"] == 0
    assert res["design_status"] == "failed"


def test_declared_creation_targets_allow_new_top_level_package(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    assert wg.resolve_workspace_path(
        ws, "newpkg/mod.py", require_root_exists=True) is None
    assert wg.resolve_workspace_path(
        ws, "newpkg/mod.py", require_root_exists=True, allow_create=True) is not None
    new_file = {"path": "newpkg/mod.py", "find": "", "replace": "VALUE = 7\n"}
    applied, rejected = ta.apply_edits(ws, [new_file], log=False)
    assert applied == [] and rejected[0]["why"] == "bad path"
    applied, rejected = ta.apply_edits(
        ws, [new_file], log=False, allow_create_paths={"newpkg/mod.py"})
    assert [p.replace("\\", "/") for p in applied] == ["newpkg/mod.py"]
    assert rejected == []
    assert (ws / "newpkg" / "mod.py").read_text(encoding="utf-8") == "VALUE = 7\n"
    # Path traversal is still rejected even if a caller mis-declares it.
    applied, rejected = ta.apply_edits(
        ws, [{"path": "../evil.py", "find": "", "replace": "X = 1\n"}],
        log=False, allow_create_paths={"../evil.py"})
    assert applied == [] and rejected[0]["why"] == "bad path"
    assert not (tmp_path / "evil.py").exists()


def test_preexisting_agent_named_repo_test_is_locked_but_generated_allowed(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    loop_test = ws / "tests" / "test_agent_loop.py"
    loop_test.write_text("def test_loop():\n    assert True\n", encoding="utf-8")
    applied, rejected = ta.apply_edits(ws, [{
        "path": "tests/test_agent_loop.py",
        "find": "assert True", "replace": "assert False"}], log=False)
    assert applied == []
    assert rejected[0]["why"] == "evaluator test file is immutable"
    assert "assert True" in loop_test.read_text(encoding="utf-8")
    # A brand-new harness-style agent test file is still creatable.
    applied, rejected = ta.apply_edits(ws, [{
        "path": "tests/test_agent_phase1.py", "find": "",
        "replace": "def test_ok():\n    assert True\n"}], log=False)
    assert applied and not rejected
    paths = ta.valid_edit_paths(ws, {"required_files": ["pkg/a.py"]},
                                {"id": 1, "files": ["pkg/a.py"]})
    assert "tests/test_agent_loop.py" not in paths
    assert "tests/test_agent_phase1.py" in paths
    assert "pkg/a.py" in paths
