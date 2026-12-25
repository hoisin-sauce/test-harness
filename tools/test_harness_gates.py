"""CPU-only tests for harness gate throughput, timeouts and fail-fast guards."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
import replay_workspace as rw  # noqa: E402
import run_all_e2e_tasks as rat  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_harness_state(monkeypatch):
    lt._GATE_CACHE.clear()
    lt._XDIST_CACHE.clear()
    for key in (
        "HARNESS_FAIL_FAST_PHASE",
        "HARNESS_MAX_WALL_S",
        "HARNESS_DEADLINE_TS",
        "HARNESS_GATE_TIMEOUT_S",
        "HARNESS_FINAL_GATE_TIMEOUT_S",
        "HARNESS_PYTEST_XDIST",
    ):
        monkeypatch.delenv(key, raising=False)
    yield
    lt._GATE_CACHE.clear()
    lt._XDIST_CACHE.clear()
    lt._agent_log.reset()
    lt._events.configure(None, None)


def _gate_workspace(tmp_path: Path):
    tasks = tmp_path / "tasks"
    task_dir = tasks / "ls9"
    (task_dir / "visible").mkdir(parents=True)
    (task_dir / "hidden").mkdir(parents=True)
    (task_dir / "visible" / "test_vis.py").write_text(
        "def test_a():\n    assert 1 == 1\n", encoding="utf-8")
    (task_dir / "hidden" / "test_hid.py").write_text(
        "def test_b():\n    assert 2 == 2\n", encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "whack26").mkdir(parents=True)
    (ws / "whack26" / "x.py").write_text("x = 1\n", encoding="utf-8")
    shutil.copy2(task_dir / "visible" / "test_vis.py",
                 ws / "tests" / "test_ls_visible_test_vis.py")
    task = {
        "id": "ls9",
        "hidden": True,
        "visible_test_paths": ["tests/test_ls_visible_test_vis.py"],
    }
    return tasks, task_dir, ws, task


def _attempt_fixture(tmp_path: Path, monkeypatch, *, args_overrides=None,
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
        "planner": "model",
        "protocol": "two-agent",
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
        "phases": [{"id": 1, "goal": "x", "files": ["whack26/research/x.py"]}],
        "visible": True,
        "reference": True,
    }
    if task_overrides:
        task.update(task_overrides)
    return args, task, task_dir, tmp_path / "out.json"


def _events(out: Path) -> list[dict]:
    path = out.with_suffix(".events.jsonl")
    if not path.exists():
        return []
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# 7.1 parallel visible/hidden snapshots
# ---------------------------------------------------------------------------

def test_run_gates_runs_visible_and_hidden_in_parallel_on_separate_trees(
        tmp_path, monkeypatch):
    tasks, _task_dir, ws, task = _gate_workspace(tmp_path)
    monkeypatch.setattr(lt, "TASKS", tasks)
    barrier = threading.Barrier(2, timeout=5)
    lock = threading.Lock()
    calls: list[tuple[Path, str, bool]] = []

    def fake_run_pytest(path, target, timeout=None):
        w = Path(path)
        # Both branches must be in flight at the same time; a sequential
        # implementation raises BrokenBarrierError here.
        barrier.wait()
        saw_hidden = (w / "tests" / "test_ls_hidden_test_hid.py").exists()
        with lock:
            calls.append((w, target, saw_hidden))
        return {"exit": 0, "s": 0.01, "tail": [w.name],
                "timed_out": False, "saw_hidden": saw_hidden}

    monkeypatch.setattr(lt, "run_pytest", fake_run_pytest)
    out = lt.run_gates(ws, task, "agent")
    assert out["hidden_files"] == 1
    assert out["visible"]["saw_hidden"] is False
    assert out["hidden"]["saw_hidden"] is True
    visible_ws = [w for w, _, saw_hidden in calls if not saw_hidden]
    hidden_ws = [w for w, _, saw_hidden in calls if saw_hidden]
    assert len(visible_ws) == 1 and len(hidden_ws) == 1
    assert visible_ws[0] == ws
    assert hidden_ws[0] != ws
    assert hidden_ws[0].parent.parent == ws.parent
    # snapshot is cleaned up and the real workspace stays hidden-test-free
    assert not hidden_ws[0].parent.exists()
    assert not (ws / "tests" / "test_ls_hidden_test_hid.py").exists()


def test_run_gates_fails_closed_when_snapshot_copy_fails(
        tmp_path, monkeypatch):
    tasks, _task_dir, ws, task = _gate_workspace(tmp_path)
    monkeypatch.setattr(lt, "TASKS", tasks)

    def boom(*args, **kwargs):
        raise OSError("snapshot copy failed")

    monkeypatch.setattr(lt.shutil, "copytree", boom)
    calls: list[tuple[Path, bool]] = []

    def fake_run_pytest(path, target, timeout=None):
        w = Path(path)
        saw_hidden = (w / "tests" / "test_ls_hidden_test_hid.py").exists()
        calls.append((w, saw_hidden))
        return {"exit": 0, "s": 0.01, "tail": ["ok"], "timed_out": False}

    monkeypatch.setattr(lt, "run_pytest", fake_run_pytest)
    out = lt.run_gates(ws, task, "agent")
    assert out["hidden_files"] == 0
    assert out["complete"] is False
    assert out["hidden"]["state"] == "error" and out["hidden"]["exit"] != 0
    assert calls == [(ws, False)]
    assert not (ws / "tests" / "test_ls_hidden_test_hid.py").exists()


def test_run_gates_snapshot_propagates_visible_and_hidden_tamper(
        tmp_path, monkeypatch):
    tasks, task_dir, ws, task = _gate_workspace(tmp_path)
    monkeypatch.setattr(lt, "TASKS", tasks)
    integ = lt.Integrity(ws, task_dir, task)
    integ.record()
    (ws / "tests" / "test_ls_visible_test_vis.py").write_text(
        "def test_a():\n    assert False\n", encoding="utf-8")
    # Tamper the hidden source after the manifest was recorded; the snapshot
    # copy then fails hidden verification.
    (task_dir / "hidden" / "test_hid.py").write_text(
        "def test_b():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(lt, "run_pytest", lambda *a, **k: {
        "exit": 0, "s": 0.01, "tail": ["ok"], "timed_out": False})
    out = lt.run_gates(ws, task, "agent", integrity=integ)
    tampered = out.get("integrity_tampered") or []
    assert any(t.get("path") == "tests/test_ls_visible_test_vis.py" for t in tampered)
    assert any(t.get("kind") == "hidden" for t in tampered)
    assert "assert 1 == 1" in (ws / "tests" / "test_ls_visible_test_vis.py").read_text(
        encoding="utf-8")


# ---------------------------------------------------------------------------
# 4.1 fail-fast unresolved phase
# ---------------------------------------------------------------------------

def test_fail_fast_unresolved_phase_from_agent_skips_final_gates(
        tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_FAIL_FAST_PHASE", "1")
    args, task, task_dir, out = _attempt_fixture(tmp_path, monkeypatch)

    def fake_run(ws, task_arg, log, **kwargs):
        return {
            "protocol": "two-agent", "calls": [], "phases": [],
            "timings": {"run_wall_s": 0.01},
            "unresolved_phase": {
                "phase": 2, "reason": "gate exit=1 after repair budget"},
        }

    monkeypatch.setattr(ta, "run", fake_run)
    gate_calls = []
    monkeypatch.setattr(lt, "run_gates", lambda *a, **k: (
        gate_calls.append(1) or {"visible": {"exit": 0, "tail": []},
                                 "hidden": {"exit": 0, "tail": []}}))
    pytest_calls = []
    monkeypatch.setattr(lt, "run_pytest", lambda *a, **k: (
        pytest_calls.append(1) or {"exit": 0, "s": 0.1, "tail": [],
                                   "timed_out": False}))
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert res["ok"] is False
    assert res["outcome"] == "failed"
    reasons = res["outcome_detail"]["reasons"]
    assert any("phase 2" in r and "unresolved" in r.lower() for r in reasons)
    assert gate_calls == [] and pytest_calls == []
    assert res["skipped_final_gates"] == "unresolved_phase"
    assert res["unresolved_phase"]["phase"] == 2
    assert out.exists()
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["ok"] is False and disk["outcome"] == "failed"
    events = _events(out)
    assert any(e.get("event") == "fail_fast_phase" for e in events)
    assert any(e.get("event") == "run_end" and e.get("outcome") == "failed"
               for e in events)
    log_entries = lt._agent_log.read_entries(out.with_suffix(".agent_log.jsonl"))
    assert any("Fail-fast" in str(e.get("title")) for e in log_entries)


@pytest.mark.parametrize("record,needle", [
    ({"phase": 1, "gate": {"exit": 1, "tail": ["FAILED tests/test_a.py::test_x"]},
      "oracle": {"ok": True}}, "gate exit=1"),
    ({"phase": 2, "gate": {"exit": 0, "tail": []},
      "oracle": {"ok": False, "invariant_failures": [{"id": "R1"}]},
      "repair_aborted": None}, "oracle ok=False"),
])
def test_fail_fast_unresolved_phase_from_phase_records(
        tmp_path, monkeypatch, record, needle):
    monkeypatch.setenv("HARNESS_FAIL_FAST_PHASE", "1")
    args, task, task_dir, out = _attempt_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(ta, "run", lambda *a, **k: {
        "protocol": "two-agent", "calls": [], "phases": [record],
        "timings": {"run_wall_s": 0.01}})
    gate_calls = []
    monkeypatch.setattr(lt, "run_gates", lambda *a, **k: (
        gate_calls.append(1) or {"visible": {"exit": 0, "tail": []},
                                 "hidden": {"exit": 0, "tail": []}}))
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert gate_calls == []
    assert res["ok"] is False and res["outcome"] == "failed"
    reasons = " ".join(res["outcome_detail"]["reasons"])
    assert f"phase {record['phase']}" in reasons
    assert needle in reasons
    assert res["skipped_final_gates"] == "unresolved_phase"
    assert out.exists()


def test_fail_fast_phase_flag_off_keeps_existing_final_gates(
        tmp_path, monkeypatch):
    args, task, task_dir, _out = _attempt_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(ta, "run", lambda *a, **k: {
        "protocol": "two-agent", "calls": [],
        "phases": [{"phase": 1, "gate": {"exit": 1, "tail": []},
                    "oracle": {"ok": True}}],
        "unresolved_phase": {"phase": 1, "reason": "gate exit=1"},
        "timings": {"run_wall_s": 0.01}})
    gate_calls = []

    def fake_gates(ws, task_arg, tag, integrity=None):
        gate_calls.append(tag)
        return {"visible": {"exit": 0, "tail": []},
                "hidden": {"exit": 0, "tail": []}}

    monkeypatch.setattr(lt, "run_gates", fake_gates)
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert gate_calls == ["agent"]
    assert res["ok"] is True
    assert res["outcome"] == "success_unverified"


# ---------------------------------------------------------------------------
# 4.3 overall wall-time budget
# ---------------------------------------------------------------------------

def test_max_wall_sets_deadline_env_and_stops_after_agent(
        tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_MAX_WALL_S", "0.05")
    args, task, task_dir, out = _attempt_fixture(tmp_path, monkeypatch)
    seen = {}
    t_before = time.time()

    def fake_run(ws, task_arg, log, **kwargs):
        seen["deadline"] = task_arg.get("_deadline_ts")
        time.sleep(0.15)
        return {"protocol": "two-agent", "calls": [], "phases": [],
                "timings": {"run_wall_s": 0.15}}

    monkeypatch.setattr(ta, "run", fake_run)
    gate_calls = []
    monkeypatch.setattr(lt, "run_gates", lambda *a, **k: (
        gate_calls.append(1) or {"visible": {"exit": 0, "tail": []},
                                 "hidden": {"exit": 0, "tail": []}}))
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert seen["deadline"] is not None
    deadline = float(seen["deadline"])
    assert t_before + 0.04 <= deadline <= t_before + 2.0
    assert gate_calls == []
    assert res["max_wall_exceeded"] is True
    assert res["exhausted_budget"] is True
    assert res["ok"] is False
    assert res["outcome"] == "exhausted_budget"
    assert res["stopped_at"] == "after_agent"
    assert out.exists()
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["max_wall_exceeded"] is True
    assert disk["exhausted_budget"] is True
    assert any(e.get("event") == "wall_budget_exceeded" for e in _events(out))


def test_max_wall_stops_before_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_MAX_WALL_S", "0.000001")
    args, task, task_dir, out = _attempt_fixture(tmp_path, monkeypatch)
    called = []
    monkeypatch.setattr(ta, "run", lambda *a, **k: called.append(1) or {
        "protocol": "two-agent", "calls": [], "phases": []})
    gate_calls = []
    monkeypatch.setattr(lt, "run_gates", lambda *a, **k: gate_calls.append(1) or {})
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert called == [] and gate_calls == []
    assert res["stopped_at"] == "before_agent"
    assert res["max_wall_exceeded"] is True and res["exhausted_budget"] is True
    assert res["outcome"] == "exhausted_budget"
    assert out.exists()


def test_max_wall_stops_before_final_gates_in_reference_mode(
        tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_MAX_WALL_S", "0.02")
    args, task, task_dir, out = _attempt_fixture(
        tmp_path, monkeypatch, args_overrides={"mode": "reference"})

    def slow_overlay(task_dir_arg, ws):
        time.sleep(0.08)
        return 1

    monkeypatch.setattr(lt, "overlay_reference", slow_overlay)
    gate_calls = []
    monkeypatch.setattr(lt, "run_gates", lambda *a, **k: gate_calls.append(1) or {})
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert gate_calls == []
    assert res["stopped_at"] == "before_final_gates"
    assert res["max_wall_exceeded"] is True
    assert res["exhausted_budget"] is True
    assert res["ok"] is False
    assert res["outcome"] == "exhausted_budget"
    assert out.exists()


def test_max_wall_stops_before_final_repair(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_MAX_WALL_S", "0.6")
    args, task, task_dir, out = _attempt_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(ta, "run", lambda *a, **k: {
        "protocol": "two-agent", "calls": [], "phases": [],
        "timings": {"run_wall_s": 0.0}})
    gate_calls = []

    def slow_failing_gates(ws, task_arg, tag, integrity=None):
        gate_calls.append(tag)
        time.sleep(0.9)
        return {"visible": {"exit": 1, "tail": ["FAILED tests/test_x.py::test_x"]},
                "hidden": {"exit": 0, "tail": []}}

    monkeypatch.setattr(lt, "run_gates", slow_failing_gates)
    repair_calls = []
    monkeypatch.setattr(ta, "repair_once",
                        lambda *a, **k: repair_calls.append(1) or {})
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert gate_calls == ["agent"]
    assert repair_calls == []
    assert res["stopped_at"] == "before_final_repair"
    assert res["max_wall_exceeded"] is True
    assert res["exhausted_budget"] is True
    assert res["ok"] is False
    assert res["outcome"] == "exhausted_budget"
    assert res["gates"]["visible"]["exit"] == 1
    assert out.exists()


# ---------------------------------------------------------------------------
# 7.2 targeted phase tests, full suite only at final gates
# ---------------------------------------------------------------------------

def test_phase_gate_targets_prefer_phase_tests_then_auto_targets(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26" / "research").mkdir(parents=True)
    (ws / "whack26" / "research" / "x.py").write_text("X = 1\n", encoding="utf-8")
    (ws / "tests").mkdir()
    (ws / "tests" / "test_x.py").write_text(
        "from whack26.research.x import X\n\ndef test_x():\n    assert X == 1\n",
        encoding="utf-8")
    task = {"required_files": ["whack26/research/x.py"],
            "visible_test_paths": []}
    targets = lt._phase_gate_targets(ws, task)
    assert targets == ["tests/test_x.py"]
    assert "tests/" not in targets
    explicit = dict(task, phase_tests=["tests/test_specific.py"])
    assert lt._phase_gate_targets(ws, explicit) == ["tests/test_specific.py"]


def test_run_phase_gate_command_uses_targets_not_full_suite(
        tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_x.py").write_text(
        "def test_x():\n    assert True\n", encoding="utf-8")
    seen = []

    def fake_run(cmd, cwd, timeout, log):
        seen.append((cmd, timeout))
        return 0, ["1 passed"], 0.05

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    res = lt.run_phase_gate(ws, ["tests/test_x.py"])
    cmd, timeout = seen[-1]
    assert cmd[-1] == "tests/test_x.py"
    assert "tests/" not in cmd
    assert timeout == 600
    assert res["exit"] == 0 and res["timed_out"] is False


def test_run_phase_gate_accepts_explicit_held_out_hidden_target(
        tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    hidden = ws / "tests" / "test_ls_hidden_phase1_0_test_p1.py"
    hidden.write_text("def test_hidden():\n    assert True\n", encoding="utf-8")
    (ws / "tests" / "test_visible_future.py").write_text(
        "raise ImportError('future phase')\n", encoding="utf-8")
    seen = []

    def fake_run(cmd, cwd, timeout, log):
        seen.append(cmd)
        return 0, ["1 passed"], 0.05

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    res = lt.run_phase_gate(ws, ["tests/test_ls_hidden_phase1_0_test_p1.py"])
    cmd = seen[-1]
    assert cmd[-1] == "tests/test_ls_hidden_phase1_0_test_p1.py"
    assert "tests/" not in cmd
    assert res["exit"] == 0


def test_ready_phase_order_prefers_declared_phase_id():
    p2 = {"id": 2, "files": ["notes/tags.py", "notes/store.py"]}
    p3 = {"id": 3, "files": ["notes/revisions.py", "notes/store.py"]}
    # Lexicographic file prefix would put revisions.py before tags.py
    ordered = sorted([p3, p2], key=ta._phase_ready_sort_key)
    assert [p["id"] for p in ordered] == [2, 3]
    # Non-numeric ids still sort deterministically by prefix
    p_x = {"id": "x", "files": ["b/mod.py"]}
    p_y = {"id": "y", "files": ["a/mod.py"]}
    ordered2 = sorted([p_x, p_y], key=ta._phase_ready_sort_key)
    assert [p["id"] for p in ordered2] == ["y", "x"]


def test_phase_gate_targets_supports_per_phase_visible_tests(tmp_path):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_p1_visible.py").write_text(
        "def test_p1(): assert True\n", encoding="utf-8")
    (ws / "tests" / "test_p2_visible.py").write_text(
        "def test_p2(): assert True\n", encoding="utf-8")
    task = {
        "phase_tests": ["tests/fallback.py"],
        "phase_tests_by_phase": {
            "1": ["tests/test_p1_visible.py"],
            2: ["tests/test_p2_visible.py"],
        },
    }
    assert lt._phase_gate_targets(ws, task, 1) == [
        "tests/test_p1_visible.py"]
    assert lt._phase_gate_targets(ws, task, "2") == [
        "tests/test_p2_visible.py"]
    # unknown phase falls back to global phase_tests
    assert lt._phase_gate_targets(ws, task, 3) == ["tests/fallback.py"]


def test_run_task_phase_gate_isolates_parallel_phase_ids_per_thread(
        tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(lt, "run_phase_gate",
                        lambda w, targets=None: {"exit": 0, "tail": []})
    captured = {}
    barrier = threading.Barrier(2)

    def fake_hidden(w, task, phase_id):
        time.sleep(0.02)
        captured[threading.current_thread().name] = phase_id
        return None

    monkeypatch.setattr(lt, "run_phase_hidden_gate", fake_hidden)
    shared_task = {"phase_tests": [], "_active_phase": 99}

    def work(pid):
        lt.set_active_phase(pid)
        barrier.wait()
        lt.run_task_phase_gate(ws, shared_task)
        return pid

    try:
        with ThreadPoolExecutor(max_workers=2,
                                thread_name_prefix="phase") as ex:
            list(ex.map(work, [1, 2]))
        assert sorted(captured.values()) == [1, 2]
        # Single-thread path also respects set_active_phase over stale task key
        lt.set_active_phase(7)
        lt.run_task_phase_gate(ws, shared_task)
        assert captured[threading.current_thread().name] == 7
        assert shared_task["_active_phase"] == 99
    finally:
        lt.set_active_phase(None)


def test_cleanup_stale_llama_checkpoints(tmp_path, monkeypatch):
    import os
    import tempfile
    old = tmp_path / "llama-ckpt-1-1.bin"
    fresh = tmp_path / "llama-ckpt-2-2.bin"
    other = tmp_path / "keep.txt"
    old.write_bytes(b"x" * 10)
    fresh.write_bytes(b"y" * 10)
    other.write_text("z", encoding="utf-8")
    now = time.time()
    os.utime(old, (now - 7200, now - 7200))
    os.utime(fresh, (now, now))
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    removed, freed = rat.cleanup_stale_llama_checkpoints(max_age_s=3600)
    assert removed == 1 and freed == 10
    assert not old.exists() and fresh.exists() and other.exists()


def test_fresh_integrity_ignores_new_task_visible_tests_absent_from_checkpoint(
        tmp_path):
    ws = tmp_path / "ws"
    task_dir = tmp_path / "task"
    (ws / "tests").mkdir(parents=True)
    (task_dir / "visible").mkdir(parents=True)
    probe = task_dir / "visible" / "test_probe.py"
    probe.write_text("def test_probe(): assert True\n", encoding="utf-8")
    # Checkpoint predates the newly added visible test; src is absent in ws.
    task = {"visible": True,
            "visible_test_paths": ["tests/test_ls_visible_test_probe.py"]}
    integ = rw._fresh_integrity(ws, task_dir, task, restore=True)
    restored = ws / "tests" / "test_ls_visible_test_probe.py"
    assert restored.is_file()
    assert integ.summary()["ok"] is True
    assert integ.summary()["tamper_attempts"] == []
    # A pre-existing visible file modified by model still counts as tamper.
    other = task_dir / "visible" / "test_keep.py"
    other.write_text("def test_keep(): assert True\n", encoding="utf-8")
    ws2 = tmp_path / "ws2"
    (ws2 / "tests").mkdir(parents=True)
    tampered = ws2 / "tests" / "test_ls_visible_test_keep.py"
    tampered.write_text("def test_keep(): assert False\n", encoding="utf-8")
    task2 = {"visible": True,
             "visible_test_paths": ["tests/test_ls_visible_test_keep.py"]}
    integ2 = rw._fresh_integrity(ws2, task_dir, task2, restore=True)
    assert integ2.summary()["ok"] is False
    assert any(t.get("path") == "tests/test_ls_visible_test_keep.py"
               for t in integ2.summary()["tamper_attempts"])


def test_required_symbol_inventory_ignores_future_phase_specs(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "thing.py").write_text(
        "class Thing:\n    def existing(self):\n        return 1\n",
        encoding="utf-8")
    task = {
        "spec": [
            "Phase 1: add pkg/thing.py with Thing.first helper.",
            "Phase 2: add Thing.second later and store state in Thing._later.",
        ],
        "phase_tests": [],
    }
    inv = ta.required_symbol_inventory(ws, task, {"id": 1})
    symbols = {e["symbol"] for e in inv["items"]}
    assert "Thing.first" in symbols
    assert "Thing.second" not in symbols and "Thing._later" not in symbols
    inv2 = ta.required_symbol_inventory(ws, task, {"id": 2})
    symbols2 = {e["symbol"] for e in inv2["items"]}
    assert "Thing.second" in symbols2 and "Thing._later" in symbols2
    assert "Thing.first" not in symbols2
    # Unphased/general spec lines still apply to every phase.
    task["spec"].append("Global: add Thing.common everywhere.")
    inv3 = ta.required_symbol_inventory(ws, task, {"id": 1})
    assert "Thing.common" in {e["symbol"] for e in inv3["items"]}


def test_required_symbol_inventory_scopes_unphased_spec_lines_by_phase_goal(tmp_path):
    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "cache.py").write_text(
        "class Cache:\n    def get(self, key):\n        return None\n",
        encoding="utf-8")
    task = {
        "spec": [
            "Cache constructor takes schema= and applies it to cache keys.",
            "Add Cache.invalidate for prefix invalidation.",
        ],
        "phases": [
            {"id": 1, "goal": "schema in the cache",
             "files": ["pkg/cache.py"]},
            {"id": 2, "goal": "prefix invalidation",
             "files": ["pkg/cache.py"], "depends_on": [1]},
        ],
        "required_files": ["pkg/cache.py"],
    }
    inv1 = ta.required_symbol_inventory(ws, task, task["phases"][0])
    syms1 = {e["symbol"] for e in inv1["items"]}
    assert "Cache.schema" in syms1
    assert "Cache.invalidate" not in syms1
    # Explicit qualified class mention alone (same class in both phases) must
    # not push a line to another phase when no goal/file/member signal matches.
    task["spec"].append("Cache must remain importable everywhere.")
    inv1b = ta.required_symbol_inventory(ws, task, task["phases"][0])
    inv2 = ta.required_symbol_inventory(ws, task, task["phases"][1])
    syms2 = {e["symbol"] for e in inv2["items"]}
    assert "Cache.invalidate" in syms2
    assert "Cache.schema" not in syms2


def test_plan_phases_prompt_preserves_supplied_task_phases():
    prompt = ta.PLAN_PHASES_SYS
    assert "Exactly 3 or 4 phases" not in prompt
    assert "keep exactly those phases" in prompt
    assert "same count" in prompt
    assert "Split into 3-5 phases unless TASK PHASES are supplied" in prompt


def test_agent_phase_gate_passes_phase_tests_to_gate(tmp_path, monkeypatch):
    args, task, task_dir, _out = _attempt_fixture(
        tmp_path, monkeypatch,
        task_overrides={"phase_tests": ["tests/test_x.py"]})
    captured = []

    def fake_run(ws, task_arg, log, **kwargs):
        gate = kwargs.get("gate")
        assert gate is not None
        g = gate(ws)
        assert g["exit"] == 0
        return {"protocol": "two-agent", "calls": [], "phases": [],
                "timings": {"run_wall_s": 0.0}}

    def fake_phase_gate(ws, targets=None, focus=None):
        captured.append(targets)
        return {"exit": 0, "s": 0.1, "tail": ["ok"], "last": "ok",
                "timed_out": False}

    monkeypatch.setattr(ta, "run", fake_run)
    monkeypatch.setattr(lt, "run_phase_gate", fake_phase_gate)
    monkeypatch.setattr(lt, "run_gates", lambda *a, **k: {
        "visible": {"exit": 0, "tail": []}, "hidden": {"exit": 0, "tail": []}})
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert res["ok"] is True
    assert captured == [["tests/test_x.py"]]
    assert "tests/" not in captured[0]


# ---------------------------------------------------------------------------
# 7.3 xdist detection, arg construction, focus selection and gate cache
# ---------------------------------------------------------------------------

def test_run_pytest_xdist_arg_construction_and_detection(
        tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, cwd, timeout, log):
        calls.append(cmd)
        return 0, ["1 passed"], 0.1

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    monkeypatch.setattr(lt, "_xdist_available", lambda: True)
    # default (env unset) -> auto
    lt.run_pytest(tmp_path, "tests/")
    cmd = calls[-1]
    assert "-n" in cmd and cmd[cmd.index("-n") + 1] == "auto"
    assert cmd[-1] == "tests/"
    # explicit disable
    monkeypatch.setenv("HARNESS_PYTEST_XDIST", "0")
    lt.run_pytest(tmp_path, "tests/")
    assert "-n" not in calls[-1]
    # explicit worker count
    monkeypatch.setenv("HARNESS_PYTEST_XDIST", "3")
    lt.run_pytest(tmp_path, "tests/")
    cmd = calls[-1]
    assert cmd[cmd.index("-n") + 1] == "3"
    # narrower target never gets xdist
    monkeypatch.setenv("HARNESS_PYTEST_XDIST", "auto")
    lt.run_pytest(tmp_path, "tests/test_x.py")
    assert "-n" not in calls[-1]
    # detection false -> no xdist
    monkeypatch.setattr(lt, "_xdist_available", lambda: False)
    lt.run_pytest(tmp_path, "tests/")
    assert "-n" not in calls[-1]


def test_xdist_detection_is_safe_when_xdist_missing(tmp_path, monkeypatch):
    lt._XDIST_CACHE.clear()
    monkeypatch.setattr(lt, "PY", tmp_path / "missing-python.exe")
    assert lt._xdist_available() is False
    assert str(tmp_path / "missing-python.exe") in lt._XDIST_CACHE


def test_phase_gate_does_not_use_xdist(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_x.py").write_text(
        "def test_x():\n    assert True\n", encoding="utf-8")
    calls = []

    def fake_run(cmd, cwd, timeout, log):
        calls.append(cmd)
        return 0, ["1 passed"], 0.05

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    monkeypatch.setattr(lt, "_xdist_available", lambda: True)
    monkeypatch.setenv("HARNESS_PYTEST_XDIST", "auto")
    lt.run_phase_gate(ws, ["tests/test_x.py"])
    assert "-n" not in calls[-1]


def test_run_phase_gate_focus_selection_and_cache_reuse(
        tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "whack26" / "x.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "tests").mkdir()
    (ws / "tests" / "test_x.py").write_text(
        "def test_one():\n    assert True\n\n"
        "def test_two():\n    assert True\n", encoding="utf-8")
    calls = []

    def fake_run(cmd, cwd, timeout, log):
        calls.append(cmd)
        return 0, ["1 passed"], 0.05

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    first = lt.run_phase_gate(ws, ["tests/test_x.py"])
    second = lt.run_phase_gate(ws, ["tests/test_x.py"])
    assert not first.get("cached") and second.get("cached") is True
    assert len(calls) == 1
    # narrowed to an existing node id
    narrow = lt.run_phase_gate(
        ws, ["tests/test_x.py"], focus=["tests/test_x.py::test_one"])
    assert not narrow.get("cached")
    assert calls[-1][-1] == "tests/test_x.py::test_one"
    # source change invalidates the fingerprint cache; a missing focus node id
    # falls back to the regular targets
    (ws / "whack26" / "x.py").write_text("x = 22\n", encoding="utf-8")
    fallback = lt.run_phase_gate(
        ws, ["tests/test_x.py"], focus=["tests/test_x.py::test_missing"])
    assert not fallback.get("cached")
    assert calls[-1][-1] == "tests/test_x.py"
    # the fallback result is cached under the ws/targets key
    again = lt.run_phase_gate(ws, ["tests/test_x.py"])
    assert again.get("cached") is True
    assert len(calls) == 3


# ---------------------------------------------------------------------------
# 7.4 per-gate timeout with diagnostic tail
# ---------------------------------------------------------------------------

def test_run_pytest_timeout_includes_diagnostic_tail(monkeypatch, tmp_path):
    monkeypatch.setenv("HARNESS_FINAL_GATE_TIMEOUT_S", "7")
    monkeypatch.setattr(lt, "_xdist_available", lambda: False)
    seen = {}

    def fake_run(cmd, cwd, timeout, log):
        seen["timeout"] = timeout
        return (-9, [
            "collected 3 items",
            "",
            "E   assert 1 == 2",
            "FAILED tests/test_x.py::test_x",
            "1 failed, 2 passed in 0.4s",
        ], 7.01)

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    res = lt.run_pytest(tmp_path, "tests/")
    assert seen["timeout"] == 7
    assert res["exit"] == -9
    assert res["timed_out"] is True
    assert res["tail"][0] == "GATE TIMEOUT after 7s"
    assert any("FAILED tests/test_x.py::test_x" in line for line in res["tail"])
    assert all(line.strip() for line in res["tail"])


def test_run_phase_gate_timeout_includes_diagnostic_tail(
        monkeypatch, tmp_path):
    monkeypatch.setenv("HARNESS_GATE_TIMEOUT_S", "3")
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_x.py").write_text(
        "def test_x():\n    assert 1 == 2\n", encoding="utf-8")
    seen = {}

    def fake_run(cmd, cwd, timeout, log):
        seen["timeout"] = timeout
        return (-9, [
            "collecting ...",
            "E   assert 1 == 2",
            "tests/test_x.py:1: AssertionError",
            "last nonempty line",
        ], 3.2)

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    res = lt.run_phase_gate(ws, ["tests/test_x.py"])
    assert seen["timeout"] == 3
    assert set(res) >= {"exit", "s", "tail", "last", "timed_out"}
    assert res["exit"] == -9
    assert res["timed_out"] is True
    assert res["tail"][0] == "GATE TIMEOUT after 3s"
    assert any("E   assert 1 == 2" in line for line in res["tail"])
    assert "last nonempty line" in res["tail"]


def test_run_to_file_returns_minus_9_on_real_timeout(tmp_path):
    log = tmp_path / "sleep.log"
    rc, _lines, dt = lt._run_to_file(
        [sys.executable, "-c", "import time; print('started'); time.sleep(5)"],
        tmp_path, 0.2, log)
    assert rc == -9
    assert dt < 4.0


def test_final_repair_visible_hint_and_lost_symbols(tmp_path):
    repo = tmp_path / "repo"
    ws = tmp_path / "ws"
    rel = "whack26/research/pipeline.py"
    (repo / "whack26" / "research").mkdir(parents=True)
    (ws / "whack26" / "research").mkdir(parents=True)
    (repo / rel).write_text(
        "def run_research():\n    return 1\n\ndef helper():\n    return 2\n",
        encoding="utf-8")
    (ws / rel).write_text("def helper():\n    return 2\n", encoding="utf-8")
    gates = {"visible": {"exit": 1, "tail": [
        "from .research.pipeline import run_research",
        "E   ImportError: cannot import name 'run_research' from 'whack26.research.pipeline'",
        "ERROR tests/test_cli.py",
    ]}}
    hint = lt.visible_gate_failure_text(ws, gates)
    assert "VISIBLE GATE FAILURE" in hint
    assert "ImportError" in hint and "pipeline" in hint
    lost = ta.lost_symbols_against_baseline(ws, repo)
    assert lost == [{"path": rel, "lost": ["run_research"]}]
    # a passing visible gate contributes no final-repair failure text
    assert lt.visible_gate_failure_text(ws, {"visible": {"exit": 0, "tail": []}}) == ""


def _final_repair_fixture(tmp_path, monkeypatch, gate_sequence):
    args, task, task_dir, out = _attempt_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(ta, "run", lambda *a, **k: {
        "protocol": "two-agent", "calls": [], "phases": [],
        "timings": {"run_wall_s": 0.01}})
    monkeypatch.setattr(lt, "check_plan", lambda *a, **k: [])
    monkeypatch.setattr(ta, "fix_missing_local_imports", lambda *a, **k: [])
    monkeypatch.setattr(ta, "fix_missing_module_exports", lambda *a, **k: [])
    calls = []

    def fake_run_gates(ws, task_arg, tag, integrity=None):
        calls.append(tag)
        idx = min(len(calls) - 1, len(gate_sequence) - 1)
        return json.loads(json.dumps(gate_sequence[idx]))

    monkeypatch.setattr(lt, "run_gates", fake_run_gates)
    repair_calls = []
    monkeypatch.setattr(ta, "repair_once", lambda *a, **k: (
        repair_calls.append(1) or {"applied": ["whack26/research/x.py"],
                                   "rejected": []}))
    return args, task, task_dir, out, calls, repair_calls


def test_final_repair_updates_authoritative_gates_and_outcome(
        tmp_path, monkeypatch):
    args, task, task_dir, out, calls, repair_calls = _final_repair_fixture(
        tmp_path, monkeypatch, [
            {"visible": {"exit": 1, "tail": ["pre-repair visible failure"]},
             "hidden": {"exit": 0, "tail": ["hidden ok"]}},
            {"visible": {"exit": 0, "tail": ["visible ok"]},
             "hidden": {"exit": 0, "tail": ["hidden ok"]}},
        ])
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert calls == ["agent", "agent"] and repair_calls == [1]
    assert res["gates_pre_repair"]["visible"]["exit"] == 1
    assert res["gates_after_repair"]["visible"]["exit"] == 0
    assert res["gates"]["visible"]["exit"] == 0
    assert res["gates"]["hidden"]["exit"] == 0
    assert res["ok"] is True
    assert res["outcome"] == "success_unverified"
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["gates"]["visible"]["exit"] == 0
    assert disk["outcome"] == "success_unverified"


def test_applied_preflight_paths_ignores_future_missing_phase_files(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "existing.py").write_text("x = 1\n", encoding="utf-8")
    phase_paths = ["pkg/existing.py", "pkg/current.py", "pkg/future.py"]
    touched = {"pkg/touched_removed.py"}
    out = ta.applied_preflight_paths(
        ws, phase_paths, touched, ["pkg/current.py"])
    assert out == [
        "pkg/existing.py",
        "pkg/current.py",
        "pkg/touched_removed.py",
    ]


def test_final_repair_rollback_updates_authoritative_gates(
        tmp_path, monkeypatch):
    args, task, task_dir, out, calls, repair_calls = _final_repair_fixture(
        tmp_path, monkeypatch, [
            {"visible": {"exit": 1, "tail": ["pre-repair visible failure"]},
             "hidden": {"exit": 0, "tail": ["hidden ok"]}},
            {"visible": {"exit": 1, "tail": ["post-repair visible failure"]},
             "hidden": {"exit": 1, "tail": ["post-repair hidden regression"]}},
            {"visible": {"exit": 1, "tail": ["rolled back gate state"]},
             "hidden": {"exit": 0, "tail": ["hidden ok after rollback"]}},
        ])
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert calls == ["agent", "agent", "agent"]
    assert repair_calls == [1]
    assert res["repair_rolled_back"] is True
    assert res["gates"]["visible"]["tail"] == ["rolled back gate state"]
    assert res["gates"]["hidden"]["exit"] == 0
    assert res["gates"]["visible"]["exit"] == 1
    assert res["ok"] is False
    assert res["outcome"] == "failed"
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["gates"]["visible"]["tail"] == ["rolled back gate state"]
    assert disk["outcome"] == "failed"


def test_run_task_phase_gate_collects_full_failed_tests_and_is_thread_local(
        tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_x.py").write_text(
        "def test_a():\n    assert False\n\n"
        "def test_b():\n    assert False\n", encoding="utf-8")
    calls = []

    def fake_run(cmd, cwd, timeout, log):
        calls.append(list(cmd))
        return 1, [
            "FAILED tests/test_x.py::test_a - AssertionError",
            "FAILED tests/test_x.py::test_b - AssertionError",
            "2 failed in 0.1s",
        ], 0.1

    monkeypatch.setattr(lt, "_run_to_file", fake_run)
    from harness.runner import gates as _rg
    task = {"id": "t", "phase_tests": ["tests/test_x.py"],
            "_active_phase": 1}
    res = lt.run_task_phase_gate(ws, task)
    cmd = calls[-1]
    assert "-rf" in cmd and "-x" not in cmd
    assert res["exit"] == 1
    assert res["failed_tests"] == [
        "tests/test_x.py::test_a", "tests/test_x.py::test_b"]
    # direct gate keeps the legacy -x command and no failed_tests field
    direct = lt.run_phase_gate(ws, ["tests/test_x.py"])
    assert calls[-1] == [
        str(lt.PY), "-m", "pytest", "-q", "-x", "--no-header",
        "tests/test_x.py"]
    assert "failed_tests" not in direct
    # context manager is thread-local and restores prior state
    assert not _rg._phase_gate_full_results()
    seen = {}
    with lt.phase_gate_full_results():
        assert _rg._phase_gate_full_results()
        th = threading.Thread(
            target=lambda: seen.setdefault(
                "other", _rg._phase_gate_full_results()))
        th.start()
        th.join()
    assert seen["other"] is False
    assert not _rg._phase_gate_full_results()


def test_run_phase_gate_narrows_unexpected_exceptions(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_x.py").write_text(
        "def test_x():\n    assert True\n", encoding="utf-8")

    def boom(cmd, cwd, timeout, log):
        raise OSError("spawn failed")

    monkeypatch.setattr(lt, "_run_to_file", boom)
    res = lt.run_phase_gate(ws, ["tests/test_x.py"])
    assert res["state"] == "error" and res["exit"] == 1
    assert any("phase gate execution error" in ln for ln in res["tail"])
    lt._GATE_CACHE.clear()

    def bug(cmd, cwd, timeout, log):
        raise AssertionError("unexpected programming bug")

    monkeypatch.setattr(lt, "_run_to_file", bug)
    with pytest.raises(AssertionError):
        lt.run_phase_gate(ws, ["tests/test_x.py"])
