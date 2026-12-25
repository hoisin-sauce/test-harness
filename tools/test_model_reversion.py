"""CPU tests for checkpoint/revert strategies and transactional rollback."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_twoagent as ta  # noqa: E402
import generated_tests as gt  # noqa: E402


def _mkws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "app").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "app" / "a.py").write_text("A = 1\n", encoding="utf-8")
    (ws / "app" / "b.py").write_text("B = 1\n", encoding="utf-8")
    (ws / "tests" / "test_ls_api.py").write_text(
        "def test_api():\n    assert True\n", encoding="utf-8")
    return ws


def test_checkpoint_full_restore_manifest_and_locked_file_preservation(tmp_path):
    ws = _mkws(tmp_path)
    gen_rel = "tests/test_agent_phase1.py"
    (ws / gen_rel).write_text("def test_gen():\n    assert True\n",
                              encoding="utf-8")
    gt.record(ws, gen_rel, phase=1, status="active")
    snap = ta.snapshot_workspace_checkpoint(ws, "good")
    try:
        (ws / "app" / "a.py").write_text("A = 99\n", encoding="utf-8")
        (ws / "app" / "extra.py").write_text("EXTRA = 1\n", encoding="utf-8")
        (ws / gen_rel).write_text("def test_gen():\n    assert 1 == 1\n",
                                  encoding="utf-8")
        # Locked evaluator test must never be reverted.
        (ws / "tests" / "test_ls_api.py").write_text(
            "def test_api():\n    assert 1 == 1\n", encoding="utf-8")
        res = ta.restore_workspace_checkpoint(ws, snap, reason="test_revert")
        assert res["ok"] is True
        assert (ws / "app" / "a.py").read_text(encoding="utf-8") == "A = 1\n"
        assert not (ws / "app" / "extra.py").exists()
        assert "app/extra.py" in res["deleted"]
        assert (ws / gen_rel).read_text(encoding="utf-8") == (
            "def test_gen():\n    assert True\n")
        # Manifest is reconciled to the restored generated test content.
        assert gt.verify(ws)["ok"] is True
        assert (ws / "tests" / "test_ls_api.py").read_text(
            encoding="utf-8") == "def test_api():\n    assert 1 == 1\n"
    finally:
        ta.cleanup_workspace_checkpoint(snap)
    assert not Path(snap).exists()


def test_restore_file_scope_only_and_delete_created_file(tmp_path):
    ws = _mkws(tmp_path)
    snap = ta.snapshot_workspace_checkpoint(ws, "good")
    try:
        (ws / "app" / "a.py").write_text("A = 2\n", encoding="utf-8")
        (ws / "app" / "b.py").write_text("B = 2\n", encoding="utf-8")
        (ws / "app" / "new.py").write_text("NEW = 1\n", encoding="utf-8")
        res = ta.restore_workspace_checkpoint(
            ws, snap, reason="file_scope", files_only=["app/a.py", "app/new.py"])
        assert res["ok"] is True
        assert res["files_only"] == ["app/a.py", "app/new.py"]
        assert (ws / "app" / "a.py").read_text(encoding="utf-8") == "A = 1\n"
        assert (ws / "app" / "b.py").read_text(encoding="utf-8") == "B = 2\n"
        assert not (ws / "app" / "new.py").exists()
        assert res["deleted"] == ["app/new.py"]
    finally:
        ta.cleanup_workspace_checkpoint(snap)


def test_parse_revert_directive_and_self_review_variants():
    assert ta.parse_revert_directive({"revert": "last_good"})["to"] == "last_good"
    assert ta.parse_revert_directive({"undo_last": True})["to"] == "last_edit"
    assert ta.parse_revert_directive({"revert": True})["to"] == "last_good"
    assert ta.parse_revert_directive({"revert": False}) is None
    assert ta.parse_revert_directive({"edits": []}) is None
    d = ta.parse_revert_directive(
        {"revert": {"to": "phase_start", "files": ["app/a.py"]}})
    assert d["to"] == "phase_start" and d["files"] == ["app/a.py"]
    d2 = ta.parse_revert_directive({"revert": "last_good", "path": "app/a.py"})
    assert d2["to"] == "last_good" and d2["path"] == "app/a.py"
    sr = ta.parse_self_review(
        json.dumps({"ok": False, "revert": "last_good", "notes": "undo"}))
    assert sr["parsed"] is True and sr["caught"] is True
    assert sr["revert"] == {"to": "last_good"}
    assert sr["edits"] == []
    assert ta.parse_self_review("not json")["revert"] is None


def test_apply_revert_directive_aliases_scope_and_missing_checkpoint(tmp_path):
    ws = _mkws(tmp_path)
    good = ta.snapshot_workspace_checkpoint(ws, "initial-good")
    (ws / "app" / "a.py").write_text("A = 2\n", encoding="utf-8")
    (ws / "app" / "b.py").write_text("B = 2\n", encoding="utf-8")
    edit = ta.snapshot_workspace_checkpoint(ws, "last-edit")
    try:
        (ws / "app" / "a.py").write_text("A = 3\n", encoding="utf-8")
        (ws / "app" / "b.py").write_text("B = 3\n", encoding="utf-8")
        ckpts = {"last_good": good, "last_edit": edit, "phase_start": good}
        # alias + file scope restores one file and leaves the other edited
        r1 = ta.apply_revert_directive(
            ws, {"to": "last_green", "path": "app/a.py"}, ckpts)
        assert r1["ok"] is True
        assert (ws / "app" / "a.py").read_text(encoding="utf-8") == "A = 1\n"
        assert (ws / "app" / "b.py").read_text(encoding="utf-8") == "B = 3\n"
        # full last_edit revert restores both files
        r2 = ta.apply_revert_directive(ws, {"to": "undo_last"}, ckpts)
        assert r2["ok"] is True
        assert (ws / "app" / "a.py").read_text(encoding="utf-8") == "A = 2\n"
        assert (ws / "app" / "b.py").read_text(encoding="utf-8") == "B = 2\n"
        # unknown checkpoint key fails without touching the workspace
        r3 = ta.apply_revert_directive(ws, {"to": "missing_place"}, ckpts)
        assert r3["ok"] is False
        assert (ws / "app" / "a.py").read_text(encoding="utf-8") == "A = 2\n"
    finally:
        ta.cleanup_workspace_checkpoint(good)
        ta.cleanup_workspace_checkpoint(edit)


def test_batch_regression_reason_detection():
    ok_gate = {"exit": 0, "tail": ["1 passed"], "last": "1 passed"}
    fail_one = {"exit": 1, "tail": [
        "E assert A == 1",
        "FAILED tests/test_x.py::test_x - AssertionError",
        "1 failed in 0.2s"], "last": "failed"}
    fail_one_other = {"exit": 1, "tail": [
        "E assert A == 2",
        "FAILED tests/test_x.py::test_x - AssertionError",
        "1 failed in 0.2s"], "last": "failed"}
    fail_two = {"exit": 1, "tail": [
        "E assert A == 1",
        "2 failed in 0.2s"], "last": "failed"}
    runtime_new = {"exit": 1, "tail": [
        "NameError: name 'missing' is not defined",
        "1 failed in 0.2s"], "last": "failed"}
    timed_out = {"exit": 1, "timed_out": True, "tail": ["timeout"], "last": "timeout"}

    # new fatal preflight error is always a regression
    r = ta.batch_regression_reason(
        ok_gate, fail_one, [], ["app/a.py: syntax error line 1: invalid syntax"])
    assert r and "preflight" in r
    # breaking a passing gate is a regression
    assert "previously passing" in (
        ta.batch_regression_reason(ok_gate, fail_one) or "")
    # introducing a new exception type is a regression
    r = ta.batch_regression_reason(fail_one, runtime_new)
    assert r and "NameError" in r
    # more failed tests is a regression
    r = ta.batch_regression_reason(fail_one, fail_two)
    assert r and "worsened" in r
    # timeout is a regression
    assert "time out" in (
        ta.batch_regression_reason(fail_one, timed_out) or "")
    # same failure count with a different assertion is progress, not regression
    assert ta.batch_regression_reason(fail_one, fail_one_other) is None
    # unchanged failure is not a regression
    assert ta.batch_regression_reason(fail_one, fail_one) is None
    # pre-existing fatal preflight error is not newly introduced
    assert ta.batch_regression_reason(
        ok_gate, ok_gate,
        ["app/a.py: undefined name(s) x"], ["app/a.py: undefined name(s) x"]) is None
    # losing a previously passing oracle relation is a regression
    prev_oracle = {"ok": True, "passed": ["rel_a", "rel_b"], "pending_deltas": ["rel_c"]}
    now_oracle = {"ok": True, "passed": ["rel_a"], "pending_deltas": ["rel_b", "rel_c"]}
    r = ta.batch_regression_reason(ok_gate, ok_gate,
                                   prev_oracle=prev_oracle, now_oracle=now_oracle)
    assert r and "regressed passing oracle" in r and "rel_b" in r
    # a new oracle failure id is also a regression
    now_fail = {"ok": False, "passed": ["rel_a", "rel_b"], "pending_deltas": [],
                "delta_failures": [{"id": "rel_new", "evidence": "boom"}]}
    r = ta.batch_regression_reason(ok_gate, ok_gate,
                                   prev_oracle=prev_oracle, now_oracle=now_fail)
    assert r and "new oracle failure" in r and "rel_new" in r


def test_batch_regression_reason_keeps_fixes_that_surface_latent_failures():
    prev = {
        "exit": 1,
        "tail": [
            "E       AssertionError: assert False",
            "tests/test_visible.py:16: AssertionError",
            "FAILED tests/test_visible.py::test_log_contract",
            "1 failed in 0.3s",
        ],
        "last": "failed",
    }
    now = {
        "exit": 1,
        "tail": [
            "E       ValueError: sqrt target transform requires non-negative values",
            "tests/test_visible.py:69: ValueError",
            "FAILED tests/test_visible.py::test_log_contract",
            "1 failed in 0.3s",
        ],
        "last": "failed",
    }
    # same test, later source line: earlier assertions passed (progress)
    assert ta.batch_regression_reason(prev, now) is None
    # with pytest -x a different test node now failing is progress too
    other_test = {
        "exit": 1,
        "tail": [
            "E       ValueError: latent failure surfaced",
            "tests/test_visible.py:30: ValueError",
            "FAILED tests/test_visible.py::test_other_case",
            "1 failed in 0.3s",
        ],
        "last": "failed",
    }
    assert ta.batch_regression_reason(prev, other_test) is None
    # same test and same location with a new runtime error is still a regression
    broken = {
        "exit": 1,
        "tail": [
            "E       NameError: name 'arr' is not defined",
            "tests/test_visible.py:16: NameError",
            "FAILED tests/test_visible.py::test_log_contract",
            "1 failed in 0.3s",
        ],
        "last": "failed",
    }
    r = ta.batch_regression_reason(prev, broken)
    assert r and "NameError" in r


def test_batch_regression_reason_compares_explicit_failed_test_sets():
    prev = {"exit": 1, "failed_tests": ["tests/test_v.py::test_a"],
            "tail": ["1 failed in 0.1s"], "last": "failed"}
    new_extra = {"exit": 1,
                 "failed_tests": ["tests/test_v.py::test_a",
                                  "tests/test_v.py::test_b"],
                 "tail": ["2 failed in 0.1s"], "last": "failed"}
    r = ta.batch_regression_reason(prev, new_extra)
    assert r and "new failing test" in r and "test_b" in r
    fixed_one = {"exit": 1,
                 "failed_tests": ["tests/test_v.py::test_b"],
                 "tail": ["1 failed in 0.1s"], "last": "failed"}
    assert ta.batch_regression_reason(new_extra, fixed_one) is None
    swapped = {"exit": 1, "failed_tests": ["tests/test_v.py::test_b"],
               "tail": ["1 failed in 0.1s"], "last": "failed"}
    r = ta.batch_regression_reason(prev, swapped)
    assert r and "new failing test" in r and "test_b" in r
