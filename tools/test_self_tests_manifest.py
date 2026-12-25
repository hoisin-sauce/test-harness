"""Tests for generated-test manifest, advisory self-tests and edit_verifier."""
from __future__ import annotations

import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import edit_verifier as ev  # noqa: E402
import generated_tests as gt  # noqa: E402
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
import outcome  # noqa: E402


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_base.py").write_text(
        "def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8")
    return ws


def test_generated_manifest_record_verify_and_discard(tmp_path):
    ws = _ws(tmp_path)
    rel = "tests/test_agent_phase1.py"
    p = ws / rel
    p.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    gt.record(ws, rel, phase=1, result={"passed_now": True})
    assert gt.active_paths(ws) == [rel]
    ver = gt.verify(ws)
    assert ver["ok"] is True and ver["tests"] == 1
    p.write_text("def test_changed():\n    assert True\n", encoding="utf-8")
    bad = gt.verify(ws)
    assert bad["ok"] is False
    assert bad["issues"][0]["why"] == "hash_mismatch"
    gt.mark_discarded(ws, rel, note="stale")
    assert gt.active_paths(ws) == []


def test_run_gates_excludes_generated_tests_and_records_advisory(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    rel = "tests/test_agent_phase1.py"
    p = ws / rel
    p.write_text("def test_bad_self():\n    assert 1 == 2\n", encoding="utf-8")
    gt.record(ws, rel, phase=1, result={"passed_now": True})
    calls = []

    def fake_run_pytest(ws_arg, target, timeout=None, ignore=None):
        calls.append((target, ignore))
        if isinstance(target, list):
            return {"exit": 1, "s": 0.1, "tail": ["FAILED self test"], "timed_out": False}
        return {"exit": 0, "s": 0.1, "tail": ["1 passed"], "timed_out": False}

    monkeypatch.setattr(lt, "run_pytest", fake_run_pytest)
    out = lt.run_gates(ws, {"id": "t"}, "agent")
    assert calls[0] == ("tests/", [rel])
    assert calls[1] == ([rel], None)
    assert out["visible"]["exit"] == 0
    assert out["complete"] is True
    st = out["self_tests"]
    assert st["advisory"] is True and st["state"] == "fail"
    assert st["files"] == [rel] and st["manifest_ok"] is True
    # A failing advisory self-test must not turn green authoritative gates into failure.
    oc = outcome.compute_outcome({"gates": out})
    assert oc["outcome"] == "success_unverified"
    assert oc["checks"]["gates_ok"] is True


def test_reuse_agent_test_records_manifest(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    rel = "tests/test_agent_phase1.py"
    p = ws / rel
    p.write_text("def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8")
    monkeypatch.setattr(ta, "PY_GATE", Path(sys.executable))
    res = ta.reuse_or_generate_agent_tests(ws, None, "", {"id": 1}, "- none", cache={})
    assert res["passed_now"] is True
    assert gt.active_paths(ws) == [rel]


def test_edit_verifier_verify_source_and_batch(tmp_path):
    ok = ev.verify_source("a.py", "x = 1\n", "x = 2\n")
    assert ok["ok"] is True and ok["checks"]["syntax"] is True
    assert "ms" in ok
    bad = ev.verify_source("a.py", "x = 1\n", "def broken(:\n")
    assert bad["ok"] is False and bad["checks"]["syntax"] is False
    noop = ev.verify_source("a.py", "x = 1\n", "x = 1\n")
    assert noop["ok"] is False and noop["checks"]["noop"] is False

    ws = _ws(tmp_path)
    p = ws / "pkg" / "a.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x = 1\n", encoding="utf-8")
    res = ev.verify_batch(ws, [{"path": "pkg/a.py", "find": "x = 1", "replace": "x = 2"}])
    assert res["ok"] is True and res["applied"]
    assert p.read_text(encoding="utf-8") == "x = 1\n"  # dry-run must not mutate ws
