"""Offline replay corpus tests for the generic deterministic repair pipeline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import failure_replay as fr  # noqa: E402


def test_failure_replay_corpus_turns_red_gate_green_offline():
    results = fr.run_corpus()
    assert results, "failure replay corpus must not be empty"
    for res in results:
        assert res["ok"] is True, res
        assert res["initial_gate_exit"] != 0, res
        assert res["final_gate_exit"] == 0, res
        assert res["preflight_ok"] is True, res
    primary = next(r for r in results if r["name"] == "naming_drift_visible_api")
    pre = {(f["name"], f["to"]) for f in primary["preflight_fixes"]}
    assert ("ALPHA_POLICY", "ALPHA_POLICIES") in pre
    fixed = {(f["name"], f["action"], f.get("kind"))
             for f in primary["deterministic_fixes"]}
    assert ("EVENT_COUNTS", "synth_dict", "stub_dict") in fixed
    # callable contract is synthesized as a function, never aliased to the
    # dict constant whose name shares the same tokens
    assert ("event_counts", "synth_callable_dict", "stub_callable_dict") in fixed
    assert not any(name == "event_counts" and action == "alias"
                   for name, action, _ in fixed)
    cats = primary["initial_failure_categories"]
    assert "preflight_undefined_local_reference" in cats
    assert "visible_api_contract" in cats
    assert {f["name"] for f in primary["synthetic_contract_stubs"]} >= {
        "EVENT_COUNTS", "event_counts"}


def test_failure_replay_cli_result_out(tmp_path):
    out = tmp_path / "replay.json"
    rc = fr.main(["--all", "--result-out", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["ok"] is True and payload["count"] >= 1
    assert all(r["final_gate_exit"] == 0 for r in payload["results"])


def test_failure_replay_hidden_semantics_detects_stub_semantic_gap():
    fx = fr.load_fixture(fr.DEFAULT_CORPUS / "naming_drift_visible_api.json")
    fx = json.loads(json.dumps(fx))
    fx["hidden_targets"] = ["tests/test_hidden_semantics.py"]
    fx["files"]["tests/test_hidden_semantics.py"] = (
        "from pkg.metrics import EVENT_COUNTS, event_counts\n\n\n"
        "def test_hidden_counter_semantics():\n"
        "    EVENT_COUNTS.clear()\n"
        "    EVENT_COUNTS['x'] = 1\n"
        "    assert event_counts() == {'x': 1}\n"
    )
    res = fr.replay_fixture(fx, python=sys.executable)
    # Visible gate is green via synthesized contract stubs, but hidden
    # semantics fail: replay must not claim the failure is fully repaired.
    assert res["final_gate_exit"] == 0
    assert res["hidden_gate_exit"] == 1
    assert res["ok"] is False
    assert res["synthetic_contract_stubs"]


def test_failure_replay_opt_out_skips_aggressive_contract_stubs():
    fx = fr.load_fixture(fr.DEFAULT_CORPUS / "naming_drift_visible_api.json")
    fx = json.loads(json.dumps(fx))
    fx["task"]["allow_aggressive_fixers"] = False
    res = fr.replay_fixture(fx, python=sys.executable)
    assert res["preflight_ok"] is True
    assert res["deterministic_fixes"] == []
    assert res["synthetic_contract_stubs"] == []
    assert res["final_gate_exit"] != 0


def test_failure_replay_journal_checkpoint_integration(tmp_path, monkeypatch):
    import replay_journal as rj

    fx = fr.load_fixture(fr.DEFAULT_CORPUS / "naming_drift_visible_api.json")
    restored = tmp_path / "restored_ws"
    fr.write_fixture_files(restored, fx)

    def fake_replay(journal, **kwargs):
        return {"ok": True, "out_dir": str(restored),
                "actions_total": 4, "actions_replayed": 4,
                "stopped_at": None, "model_states": 4, "errors": []}

    monkeypatch.setattr(rj, "replay", fake_replay)
    res = fr.replay_journal_failure(
        tmp_path / "run.journal.jsonl",
        targets=list(fx["targets"]), phase=1,
        preflight_files=list(fx["preflight_files"]),
        hidden_targets=list(fx["hidden_targets"]),
        python=sys.executable)
    assert res["ok"] is True
    assert res["journal_replay"]["actions_replayed"] == 4
    assert res["hidden_gate_exit"] == 0
    assert res["final_gate_exit"] == 0


def test_classify_failure_categories_generic():
    assert "import_name_mismatch" in fr.classify_failure(
        "ImportError: cannot import name 'foo' from 'pkg.mod'")
    assert "duplicate_definition" in fr.classify_failure(
        "pkg/a.py: duplicate def foo: replace the existing definition")
    assert "gate_timeout" in fr.classify_failure("GATE TIMEOUT after 3s")
    assert "visible_test_failure" in fr.classify_failure("E AssertionError: boom")
    assert "preflight_undefined_local_reference" in fr.classify_failure(
        "pkg/a.py: undefined name(s) FOO referenced at runtime", preflight=True)
    assert "visible_api_contract" in fr.classify_failure(
        "assert callable(getattr(m, 'event_counts', None))")


def test_failure_replay_rejects_unsafe_paths(tmp_path):
    fx = {"name": "bad", "files": {"../escape.py": "x = 1\n"},
          "targets": ["tests/"]}
    ws = tmp_path / "ws"
    ws.mkdir()
    try:
        fr.write_fixture_files(ws, fx)
    except ValueError as exc:
        assert "unsafe fixture path" in str(exc)
    else:
        raise AssertionError("unsafe fixture path was accepted")


def test_failure_replay_workspace_mode_copies_and_preserves_source(tmp_path):
    fixture = fr.load_fixture(fr.DEFAULT_CORPUS / "naming_drift_visible_api.json")
    src = tmp_path / "failed_ws"
    fr.write_fixture_files(src, fixture)
    before = (src / "pkg" / "engine.py").read_text(encoding="utf-8")
    out = tmp_path / "fixed_ws"
    res = fr._workspace_replay(
        src, list(fixture["targets"]), phase=1,
        preflight_files=list(fixture["preflight_files"]),
        python=sys.executable, out_dir=out)
    assert res["ok"] is True and res["final_gate_exit"] == 0
    # replay works on a copy; the original failed workspace is untouched
    assert (src / "pkg" / "engine.py").read_text(encoding="utf-8") == before
    fixed_text = (out / "pkg" / "engine.py").read_text(encoding="utf-8")
    assert "ALPHA_POLICY." not in fixed_text
    assert "ALPHA_POLICIES.get(source" in fixed_text
