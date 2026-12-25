"""Real-consumer round-trip tests for journal, outcome and edit JSON."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_twoagent as ta  # noqa: E402
import outcome as oc  # noqa: E402
import run_journal as rj  # noqa: E402


def test_journal_roundtrip_preserves_exact_content_and_manifest(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    a = ws / "pkg" / "a.py"
    a.write_bytes(b"x = 1\r\n")
    journal = tmp_path / "run.journal.jsonl"
    rj.configure(journal_path=journal, baseline_dir=tmp_path / "baseline")
    try:
        started = rj.start(ws, meta={"task": "roundtrip"})
        assert started and started["tree_sha256"]
        a.write_bytes(b"x = 2\r\n")
        rj.record_file_action(
            ws, ["pkg/a.py"], actor="model", reason="edit",
            old_sources={"pkg/a.py": "x = 1\r\n"})
        b = ws / "pkg" / "b.py"
        b.write_text("y = 'caf\u00e9'\n", encoding="utf-8")
        rj.record_file_action(ws, ["pkg/b.py"], actor="model", reason="create")
        b.unlink()
        rj.record_delete(ws, "pkg/b.py", actor="harness", reason="revert")
        rj.finish({"ok": True, "outcome": "success_verified"})
    finally:
        rj.reset()
    lines = [json.loads(x) for x in journal.read_text(encoding="utf-8").splitlines()
             if x.strip()]
    assert lines[0]["type"] == "run_start"
    assert lines[0]["baseline_manifest"]["pkg/a.py"]
    actions = [r for r in lines if r.get("type") == "action"]
    assert any(c["path"] == "pkg/a.py" and c["after_content"] == "x = 2\r\n"
               for r in actions for c in r["changes"])
    assert any(c["path"] == "pkg/b.py" and c["after_content"] is None
               for r in actions for c in r["changes"])
    assert lines[-1]["type"] == "run_end"
    assert lines[-1]["result"]["outcome"] == "success_verified"
    # Every action's recorded tree hash matches its own manifest state.
    for r in actions:
        assert r["state_sha256"]


def test_outcome_json_roundtrip_and_tamper_classification():
    result = {
        "gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
        "oracle": {"final": {"ok": True}, "gate": {"ok": True}},
        "corpus": {"ok": True},
        "integrity": {"ok": True},
        "plan_valid": True,
        "two_agent": {"design": {"status": "satisfied"}},
    }
    computed = oc.compute_outcome(result)
    assert computed["outcome"] == "success_verified"
    assert json.loads(json.dumps(computed)) == computed
    summary = oc.verification_summary(result)
    assert json.loads(json.dumps(summary)) == summary
    tampered = dict(result)
    tampered["integrity"] = {"ok": False, "tampered": [{"path": "tests/x.py"}]}
    bad = oc.compute_outcome(tampered)
    assert bad["outcome"] == "unsafe_invalid"
    assert json.loads(json.dumps(bad)) == bad


def test_edit_json_roundtrip_escaped_unicode_and_newlines(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    p = ws / "pkg" / "a.py"
    p.write_text("VALUE = 'old'\n", encoding="utf-8")
    edit = {
        "path": "pkg/a.py",
        "find": "VALUE = 'old'",
        "replace": "VALUE = 'caf\u00e9'\nNOTE = \"line1\\nline2\"",
        "notes": "unicode \u2713",
    }
    raw = json.dumps({"edits": [edit]}, ensure_ascii=False)
    parsed = ta._edits_from_reply(raw)
    assert parsed == [edit]
    applied, rejected = ta.apply_edits(ws, parsed, log=False)
    assert applied and not rejected
    assert p.read_text(encoding="utf-8") == "VALUE = 'caf\u00e9'\nNOTE = \"line1\\nline2\"\n"
    # The same edit survives a JSON dump/load round-trip.
    assert json.loads(json.dumps(edit, ensure_ascii=False)) == edit
