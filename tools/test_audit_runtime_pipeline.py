"""Regression tests for runtime pipeline audit fixes.

CPU-only and deterministic: synthetic workspaces/journals/results live in
``tmp_path``; model runtimes and subprocesses are faked where needed.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import longscope_task as lt  # noqa: E402
import oracle  # noqa: E402
import outcome  # noqa: E402
import replay_journal as rp  # noqa: E402
import replay_workspace as rw  # noqa: E402
import resume_phase_from_checkpoint as rs  # noqa: E402
import run_all_e2e_tasks as rat  # noqa: E402
import run_journal as rj  # noqa: E402


# ===========================================================================
# outcome.py
# ===========================================================================

def _green_result():
    return {
        "gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
        "oracle": {"final": {"ok": True}, "gate": {"ok": True}},
        "corpus": {"ok": True},
        "integrity": {"ok": True, "tamper_attempts": []},
    }


def test_outcome_integrity_gate_tamper_is_unsafe_invalid():
    r = _green_result()
    r["gates"]["integrity_tampered"] = [
        {"path": "tests/test_ls_visible_x.py", "actual": "changed"}]
    oc = outcome.compute_outcome(r)
    assert oc["outcome"] == "unsafe_invalid"
    assert "tests/test_ls_visible_x.py" in oc["reasons"][0]


def test_outcome_requires_hidden_gate_when_task_declares_hidden():
    r = {"gates": {"visible": {"exit": 0}},
         "oracle": {"final": {"ok": True}}}
    oc = outcome.compute_outcome(r, {"hidden": True})
    assert oc["outcome"] == "failed"
    assert any("hidden gate" in x for x in oc["reasons"]), oc
    assert oc["checks"]["gates_ok"] is False
    # A present-but-empty hidden gate is also not a pass.
    r2 = {"gates": {"visible": {"exit": 0}, "hidden": {}},
          "oracle": {"final": {"ok": True}}}
    assert outcome.compute_outcome(r2, {"hidden": True})["outcome"] == "failed"
    # Without the task declaration, legacy visible-only results remain valid.
    assert outcome.compute_outcome(r)["outcome"] in outcome.SUCCESS_OUTCOMES
    # With both gates green the hidden task is satisfied.
    r3 = {"gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
          "oracle": {"final": {"ok": True}}}
    assert outcome.compute_outcome(r3, {"hidden": True})["outcome"] == "success_verified"


def test_outcome_hidden_gate_failure_is_complete_failure_not_unverified():
    task = {"hidden": True}
    for hidden in (
        {"exit": 1},
        {"exit": 2, "timed_out": False},
        {"exit": 0, "state": "missing"},
        {"exit": 0, "state": "error"},
        {"exit": 0, "timed_out": True},
    ):
        r = {"gates": {"visible": {"exit": 0}, "hidden": hidden}}
        oc = outcome.compute_outcome(r, task)
        assert oc["outcome"] == "failed", (hidden, oc)
        assert oc["checks"]["gates_ok"] is False, (hidden, oc)
        assert not outcome.outcome_allows_ok(oc["outcome"]), (hidden, oc)
    # A green hidden+visible pair on a hidden task still passes (unverified
    # because there is no oracle/corpus evidence, never a silent failure).
    oc = outcome.compute_outcome(
        {"gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}}}, task)
    assert oc["outcome"] == "success_unverified"
    assert oc["checks"]["gates_ok"] is True


def test_outcome_malformed_nested_shapes_fail_closed_without_raising():
    bad_shapes = [
        {"gates": "not-a-dict", "two_agent": "not-a-dict"},
        {"gates": ["not", "a", "dict"], "two_agent": {"design": "bad"},
         "oracle": [], "corpus": "bad", "integrity": "bad"},
        {"gates": {"visible": "bad", "hidden": 7}, "two_agent": {"design": []}},
        {"gates": {"visible": {"exit": 0}, "hidden": "oops"},
         "mutation": [None, "bad"]},
    ]
    for r in bad_shapes:
        oc = outcome.compute_outcome(r)
        assert oc["outcome"] not in outcome.SUCCESS_OUTCOMES, r
        summary = outcome.verification_summary(r)
        assert set(summary) == {"L1_deterministic", "L2_rule_ast",
                                "L4_model_critic", "L5_human"}
    assert outcome.compute_outcome(None)["outcome"] == "failed"
    # Malformed alignment/supervisor/clarifications shapes do not crash summary.
    v = outcome.verification_summary({
        "gates": {"visible": {"exit": 0}},
        "two_agent": {"design": {"status": "satisfied",
                                 "alignment": "bad",
                                 "supervisor": 5,
                                 "clarifications": "not-a-list"}},
    })
    assert v["L4_model_critic"]["alignment_review_issues"] is None
    assert v["L5_human"]["clarification_answers"] == 0


def test_outcome_model_error_fails_even_with_green_gates():
    r = _green_result()
    r["model_error"] = "planner exploded"
    oc = outcome.compute_outcome(r)
    assert oc["outcome"] == "failed"
    assert any("planner exploded" in x for x in oc["reasons"])
    r2 = _green_result()
    r2["error"] = "runtime failure"
    oc2 = outcome.compute_outcome(r2)
    assert oc2["outcome"] == "failed"
    assert any("runtime failure" in x for x in oc2["reasons"])
    oc3 = outcome.compute_outcome({"max_wall_exceeded": True, "gates": {
        "visible": {"exit": 0}, "hidden": {"exit": 0}}})
    assert oc3["outcome"] == "exhausted_budget"


def test_outcome_skipped_mutation_check_is_not_reported_as_true():
    r = _green_result()
    r["mutation"] = {"total": 0, "killed": 0, "survived": [],
                     "uncovered": [], "skipped": "no tests collected"}
    oc = outcome.compute_outcome(r)
    assert oc["checks"]["mutation_ok"] is None
    assert oc["outcome"] == "success_verified"
    v = outcome.verification_summary(r)
    assert v["L1_deterministic"]["mutation_check"] is None
    # A skipped entry inside the two-agent mutation list is also not True.
    r2 = _green_result()
    r2["two_agent"] = {"mutation": [{"total": 0, "killed": 0,
                                     "skipped": "no mutants"}]}
    assert outcome.compute_outcome(r2)["checks"]["mutation_ok"] is None
    assert outcome.verification_summary(r2)["L1_deterministic"]["mutation_check"] is None
    # A real zero-mutant run has no verification evidence either.
    r3 = _green_result()
    r3["mutation"] = {"total": 0, "killed": 0, "survived": [], "uncovered": []}
    assert outcome.compute_outcome(r3)["checks"]["mutation_ok"] is None


# ===========================================================================
# oracle.py
# ===========================================================================

def test_record_corpus_setup_error_fails_even_with_captured_cases(monkeypatch):
    monkeypatch.setattr(oracle, "_corpus_run", lambda *a, **k: (
        {"cases": [{"case": "c", "status": "ok", "output": 1}],
         "setup_error": {"message": "setup failed"}},
        {"rc": 0, "timed_out": False, "tail": []}))
    res = oracle.record_corpus(Path("."), {"boundary": "b"})
    assert res["ok"] is False
    assert res["setup_error"] == {"message": "setup failed"}
    assert res["cases"]
    monkeypatch.setattr(oracle, "_corpus_run", lambda *a, **k: (
        {"cases": [{"case": "c", "status": "ok", "output": 1}],
         "setup_error": None},
        {"rc": 0, "timed_out": False, "tail": []}))
    assert oracle.record_corpus(Path("."), {"boundary": "b"})["ok"] is True


def test_tautology_checks_test_class_methods_negation_and_chains():
    cls_src = ("class TestCache:\n"
               "    def test_same_call(self):\n"
               "        assert cache.get(k) == cache.get(k)\n")
    issues = oracle.tautology_check(cls_src)
    assert any(i["level"] == "error" and "same" in i["why"] for i in issues)

    neg = oracle.tautology_check(
        "def test_a():\n    assert not (value == value)\n")
    assert any(i["level"] == "error" for i in neg), neg
    neg_call = oracle.tautology_check(
        "def test_a():\n    assert not (get(k) == get(k) + 1)\n")
    assert any(i["level"] == "error" and "same call" in i["why"]
               for i in neg_call)

    chained = oracle.tautology_check(
        "def test_a():\n    assert a == a == b\n")
    assert any(i["level"] == "error" and "same expression" in i["why"]
               for i in chained), chained
    chained_call = oracle.tautology_check(
        "def test_a():\n    assert get(k) == get(k) == other\n")
    assert any(i["level"] == "error" for i in chained_call), chained_call
    # A real chained assertion without repeated sides stays clean.
    clean = oracle.tautology_check(
        "def test_a():\n    assert low <= value <= high\n")
    assert not [i for i in clean if i["level"] == "error"]


def test_run_checks_fails_closed_on_none_and_non_dict_results():
    out = oracle._run_checks([
        lambda d: None,
        lambda d: 42,
        lambda d: [None, {"id": "ok", "ok": True}, "named"],
        lambda d: [{"id": "a", "ok": False}],
    ], {})
    assert any("None" in i.get("evidence", "") and i["ok"] is False for i in out)
    assert any("int" in i.get("evidence", "") and i["ok"] is False for i in out)
    assert any("NoneType" in i.get("evidence", "") and i["ok"] is False
               for i in out)
    assert any(i.get("id") == "ok" and i.get("ok") is True for i in out)
    assert any(i.get("id") == "named" and i.get("ok") is True for i in out)
    loop = oracle.adversarial_loop({}, [lambda d: None], max_rounds=1)
    assert loop["status"] == "tradeoff"
    assert loop["failures"] and loop["failures"][0]["ok"] is False


def test_adversarial_loop_repair_exception_returns_structured_tradeoff():
    def check(d):
        return {"id": "coverage", "ok": False, "evidence": "still failing"}

    def repair(d, failures):
        raise RuntimeError("repair blew up")

    res = oracle.adversarial_loop({"n": 0}, [check], repair)
    assert res["status"] == "tradeoff"
    assert "RuntimeError: repair blew up" in res["reason"]
    assert "RuntimeError: repair blew up" in res.get("error", "")
    assert res["failures"][0]["id"] == "coverage"
    assert any(o["id"] == "accept-tradeoff" for o in res["options"])


def test_expected_kinds_annassign_and_unknown_expected_ids_fail_gate(tmp_path):
    rel = tmp_path / "rel.py"
    rel.write_text(
        'EXPECTED_KIND: dict[str, str] = {"relation_a": "invariant", '
        '"relation_b": "delta"}\n', encoding="utf-8")
    assert oracle.expected_kinds(rel) == {
        "relation_a": "invariant", "relation_b": "delta"}
    gate = oracle.classification_gate(
        {"a": {"status": "pass"}},
        expected={"a": "invariant", "ghost": "delta"})
    assert gate["ok"] is False
    assert gate["unknown_expected"] == ["ghost"]
    assert "ghost" in gate["mismatches"]
    assert gate["relations"]["a"]["kind"] == "invariant"


def test_run_python_invalid_interpreter_cleans_scratch_and_fails_closed(tmp_path):
    missing = str(tmp_path / "no-such-python.exe")
    rows, meta, scratch = oracle._run_python(missing, "print('x')", {}, timeout=3)
    assert rows == []
    assert meta.get("error") and "cannot start python" in meta["error"]
    assert meta.get("rc") not in (0, None)
    assert not Path(scratch).exists()
    assert not Path(meta.get("scratch") or "missing").exists()

    tree = tmp_path / "tree"
    tree.mkdir()
    rel = tmp_path / "rel.py"
    rel.write_text("def relation_ok():\n    assert True\n", encoding="utf-8")
    res = oracle.run_relations(tree, rel, py=missing)
    assert "relation_ok" in res
    assert res["relation_ok"]["status"] != "pass"
    assert "python" in res["relation_ok"]["evidence"].lower()


# ===========================================================================
# run_journal.py / replay_journal.py
# ===========================================================================

def _start_journal(tmp_path: Path, ws: Path | None = None):
    ws = ws or (tmp_path / "ws")
    ws.mkdir(parents=True, exist_ok=True)
    journal = tmp_path / "run.journal.jsonl"
    baseline = tmp_path / "run.journal.baseline"
    rj.reset()
    rj.configure(journal_path=journal, baseline_dir=baseline)
    started = rj.start(ws, meta={"task": "t"})
    return ws, journal, baseline, started


def _basic_journal(tmp_path: Path):
    ws, journal, baseline, _ = _start_journal(tmp_path)
    try:
        (ws / "pkg").mkdir(parents=True)
        (ws / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
        # restart baseline now that the file exists
        rj.reset()
        rj.configure(journal_path=journal, baseline_dir=baseline)
        rj.start(ws, meta={"task": "t"})
        (ws / "pkg" / "a.py").write_text("x = 2\n", encoding="utf-8")
        rec = rj.record_file_action(ws, ["pkg/a.py"], actor="model", reason="edit")
        rj.finish({"ok": True})
    finally:
        rj.reset()
    return ws, journal, baseline, int(rec["seq"])


def test_run_journal_record_delete_before_or_after_unlink(tmp_path):
    ws, journal, baseline, _ = _start_journal(tmp_path)
    try:
        (ws / "pkg").mkdir(parents=True)
        b = ws / "pkg" / "b.py"
        b.write_text("y = 1\n", encoding="utf-8")
        rj.reset()
        rj.configure(journal_path=journal, baseline_dir=baseline)
        rj.start(ws, meta={"task": "t"})
        rec = rj.record_delete(ws, "pkg/b.py", actor="harness", reason="before")
        assert rec is not None
        assert rec["changes"][0]["after_sha256"] is None
        assert rec["changes"][0]["before_sha256"]
        b.unlink()
        rj.finish({"ok": True})
    finally:
        rj.reset()
    rep = rp.replay(journal, out_dir=tmp_path / "replay-del")
    assert rep["ok"], rep
    assert not (tmp_path / "replay-del" / "pkg" / "b.py").exists()


def test_run_journal_rejects_workspace_escaping_paths(tmp_path):
    ws, journal, baseline, _ = _start_journal(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("safe\n", encoding="utf-8")
    try:
        (ws / "a.py").write_text("x = 1\n", encoding="utf-8")
        rj.reset()
        rj.configure(journal_path=journal, baseline_dir=baseline)
        rj.start(ws, meta={"task": "t"})
        before = dict(rj._state().manifest)
        assert rj.record_file_action(ws, ["../outside.txt"]) is None
        assert rj.record_file_action(ws, [str(outside)]) is None
        assert rj.record_delete(ws, "../outside.txt") is None
        assert rj.record_delete(ws, str(outside)) is None
        assert rj._state().manifest == before
        rj.finish({"ok": True})
    finally:
        rj.reset()
    assert outside.read_text(encoding="utf-8") == "safe\n"
    lines = [json.loads(x) for x in journal.read_text(encoding="utf-8").splitlines()
             if x.strip()]
    assert not [x for x in lines if x.get("type") == "action"]


def test_run_journal_hash_oserror_is_not_recorded_as_deletion(tmp_path, monkeypatch):
    ws, journal, baseline, _ = _basic_journal(tmp_path)
    # Start a fresh tracked journal so we can intercept hashing.
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    (ws2 / "a.py").write_text("x = 1\n", encoding="utf-8")
    journal2 = tmp_path / "j2.jsonl"
    baseline2 = tmp_path / "j2.baseline"
    rj.reset()
    rj.configure(journal_path=journal2, baseline_dir=baseline2)
    try:
        started = rj.start(ws2, meta={"task": "h"})
        orig_sha = started["manifest"]["a.py"]
        (ws2 / "a.py").write_text("x = 2\n", encoding="utf-8")
        monkeypatch.setattr(rj, "_sha256_file", lambda p: None)
        assert rj.record_file_action(ws2, ["a.py"], reason="unreadable") is None
        rj.finish({"ok": True})
    finally:
        rj.reset()
    lines = [json.loads(x) for x in journal2.read_text(encoding="utf-8").splitlines()
             if x.strip()]
    assert not [x for x in lines if x.get("type") == "action"]
    end = lines[-1]
    assert end["type"] == "run_end"
    assert end["final_manifest"]["a.py"] == orig_sha


def test_run_journal_disables_journal_and_snapshot_inside_workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("x = 1\n", encoding="utf-8")
    inside_journal = ws / "run.journal.jsonl"
    rj.reset()
    rj.configure(journal_path=inside_journal,
                 baseline_dir=tmp_path / "baseline-outside")
    try:
        started = rj.start(ws, meta={"task": "t"})
        assert started and "journal_error" in started
        assert rj.current_path() is None
        assert not inside_journal.exists()
        assert rj.record_file_action(ws, ["a.py"]) is None
        assert rj.finish({"ok": True}) is None
    finally:
        rj.reset()
    assert not inside_journal.exists()

    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    (ws2 / "a.py").write_text("x = 1\n", encoding="utf-8")
    journal2 = tmp_path / "outside.jsonl"
    inside_base = ws2 / "snapshot"
    rj.reset()
    rj.configure(journal_path=journal2, baseline_dir=inside_base)
    try:
        started = rj.start(ws2, meta={"task": "t"})
        assert started and "baseline_error" in started
        assert started["baseline_snapshot"] == ""
        assert not inside_base.exists()
        rj.finish({"ok": True})
    finally:
        rj.reset()


def test_run_journal_binary_files_roundtrip_and_content_error_is_clear(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    binary = ws / "bin.dat"
    first = b"\x00\xffold\r\n"
    second = b"\xff\xfe\x00new\r\n"
    binary.write_bytes(first)
    journal = tmp_path / "bin.jsonl"
    baseline = tmp_path / "bin.baseline"
    rj.reset()
    rj.configure(journal_path=journal, baseline_dir=baseline)
    try:
        rj.start(ws, meta={"task": "t"})
        binary.write_bytes(second)
        rec = rj.record_file_action(ws, ["bin.dat"], reason="binary")
        assert rec is not None
        ch = rec["changes"][0]
        assert ch["after_content"] is None
        assert ch.get("after_content_b64")
        rj.finish({"ok": True})
    finally:
        rj.reset()
    out = tmp_path / "bin-replay"
    rep = rp.replay(journal, out_dir=out)
    assert rep["ok"], rep
    assert (out / "bin.dat").read_bytes() == second

    # A recording error with no content/b64 fails replay with a clear reason.
    manifest = rj.workspace_manifest(baseline)
    bad_journal = tmp_path / "bad-content.jsonl"
    start = {"type": "run_start", "baseline_manifest": manifest,
             "baseline_tree_sha256": rj.manifest_tree_hash(manifest),
             "baseline_snapshot": str(baseline)}
    action = {"type": "action", "seq": 1, "changes": [{
        "path": "bin.dat", "before_sha256": manifest["bin.dat"],
        "after_sha256": rj._sha256_text("replacement"),
        "after_content": None,
        "content_error": "permission denied"}],
        "state_sha256": rj.manifest_tree_hash(manifest)}
    bad_journal.write_text(json.dumps(start) + "\n" + json.dumps(action) + "\n",
                           encoding="utf-8")
    bad = rp.replay(bad_journal, baseline=baseline, out_dir=tmp_path / "bad-out")
    assert bad["ok"] is False
    assert any("missing after_content" in e and "permission denied" in e
               for e in bad.get("errors", []))


def test_replay_journal_rejects_escaping_change_paths_before_writes(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "keep.txt").write_text("keep\n", encoding="utf-8")
    manifest = rj.workspace_manifest(base)
    outside = tmp_path / "outside.txt"
    outside.write_text("safe\n", encoding="utf-8")
    abs_file = tmp_path / "abs.txt"
    abs_file.write_text("abs-safe\n", encoding="utf-8")
    new_escape = tmp_path / "escaped-new.txt"
    journal = tmp_path / "evil.jsonl"
    start = {"type": "run_start", "baseline_manifest": manifest,
             "baseline_tree_sha256": rj.manifest_tree_hash(manifest),
             "baseline_snapshot": str(base)}
    action = {"type": "action", "seq": 1, "changes": [
        {"path": "../outside.txt", "before_sha256": rj._sha256_file(outside),
         "after_sha256": None, "after_content": None},
        {"path": "../escaped-new.txt", "before_sha256": None,
         "after_sha256": rj._sha256_text("owned"), "after_content": "owned"},
        {"path": str(abs_file), "before_sha256": rj._sha256_file(abs_file),
         "after_sha256": None, "after_content": None},
        {"path": "C:/Windows/evil.txt", "before_sha256": None,
         "after_sha256": rj._sha256_text("owned"), "after_content": "owned"},
    ], "state_sha256": rj.manifest_tree_hash(manifest)}
    journal.write_text(json.dumps(start) + "\n" + json.dumps(action) + "\n",
                       encoding="utf-8")
    out = tmp_path / "out"
    res = rp.replay(journal, out_dir=out)
    assert res["ok"] is False
    assert any("escapes or is unsafe" in e for e in res["errors"]), res["errors"]
    assert outside.read_text(encoding="utf-8") == "safe\n"
    assert abs_file.read_text(encoding="utf-8") == "abs-safe\n"
    assert not new_escape.exists()


def test_replay_journal_rejects_out_dir_equal_baseline_or_file(tmp_path):
    ws, journal, baseline, _ = _basic_journal(tmp_path)
    base_before = {p.relative_to(baseline).as_posix(): p.read_bytes()
                   for p in baseline.rglob("*") if p.is_file()}
    res = rp.replay(journal, baseline=baseline, out_dir=baseline, force=True)
    assert res["ok"] is False
    assert "baseline" in res["error"]
    base_after = {p.relative_to(baseline).as_posix(): p.read_bytes()
                  for p in baseline.rglob("*") if p.is_file()}
    assert base_after == base_before

    file_out = tmp_path / "not-a-dir"
    file_out.write_text("keep", encoding="utf-8")
    res2 = rp.replay(journal, out_dir=file_out, force=True)
    assert res2["ok"] is False
    assert "not a directory" in res2["error"]
    assert file_out.read_text(encoding="utf-8") == "keep"


def test_replay_journal_truncated_run_end_and_missing_state_hash(tmp_path):
    ws, journal, baseline, first_seq = _basic_journal(tmp_path)
    lines = [json.loads(x) for x in journal.read_text(encoding="utf-8").splitlines()
             if x.strip()]
    assert lines[-1]["type"] == "run_end"

    truncated = tmp_path / "truncated.jsonl"
    truncated.write_text("\n".join(json.dumps(x) for x in lines[:-1]) + "\n",
                         encoding="utf-8")
    full = rp.replay(truncated, out_dir=tmp_path / "trunc-full")
    assert full["ok"] is False
    assert any("run_end" in e for e in full["errors"])
    # A legitimate stop_before partial replay does not require run_end.
    partial = rp.replay(truncated, out_dir=tmp_path / "trunc-partial",
                        stop_before=first_seq)
    assert partial["ok"] is True, partial
    assert partial["stopped_at"] == first_seq
    # stop_after replaying all actions with no run_end is still partial.
    partial2 = rp.replay(truncated, out_dir=tmp_path / "trunc-partial2",
                         stop_after=first_seq)
    assert partial2["ok"] is True, partial2
    assert partial2["actions_replayed"] == 1

    no_state = []
    for rec in lines:
        rec = dict(rec)
        if rec.get("type") == "action":
            rec.pop("state_sha256", None)
        no_state.append(rec)
    no_state_path = tmp_path / "no-state.jsonl"
    no_state_path.write_text("\n".join(json.dumps(x) for x in no_state) + "\n",
                             encoding="utf-8")
    missing = rp.replay(no_state_path, out_dir=tmp_path / "no-state-out")
    assert missing["ok"] is False
    assert any("state_sha256" in e for e in missing["errors"])


def test_run_journal_config_is_thread_local_limitation(tmp_path):
    ws, journal, baseline, _ = _start_journal(tmp_path)
    try:
        (ws / "a.py").write_text("x = 1\n", encoding="utf-8")
        rj.reset()
        rj.configure(journal_path=journal, baseline_dir=baseline)
        rj.start(ws, meta={"task": "t"})
        (ws / "a.py").write_text("x = 2\n", encoding="utf-8")
        seen = {}

        def worker():
            seen["rec"] = rj.record_file_action(ws, ["a.py"], reason="thread")

        import threading
        t = threading.Thread(target=worker)
        t.start()
        t.join()
        # Documented limitation: worker threads do not inherit journal config.
        assert seen["rec"] is None
        rj.finish({"ok": True})
    finally:
        rj.reset()


# ===========================================================================
# replay_workspace.py
# ===========================================================================

def _make_workspace_task(tmp_path: Path, tid: str = "synth", *,
                         hidden: bool = False, relations: bool = False,
                         corpus: bool = False, phases=None):
    task_dir = tmp_path / "tasks" / tid
    vis = task_dir / "visible"
    vis.mkdir(parents=True)
    clean_src = "def test_ok():\n    assert True\n"
    (vis / "test_vis.py").write_text(clean_src, encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_ls_visible_test_vis.py").write_text(
        clean_src, encoding="utf-8")
    task = {
        "id": tid, "visible": True, "hidden": hidden,
        "visible_test_paths": ["tests/test_ls_visible_test_vis.py"],
        "phases": phases if phases is not None else [{"id": 1, "goal": "g1"}],
    }
    if hidden:
        hid = task_dir / "hidden"
        hid.mkdir()
        (hid / "test_hid.py").write_text(
            "def test_hid():\n    assert True\n", encoding="utf-8")
    if relations:
        task["relations"] = str(task_dir / "relations.py")
        task["oracle_allow_error_delta"] = True
    if corpus:
        task["corpus"] = str(task_dir / "corpus.json")
    return task, task_dir, ws, clean_src


def test_setup_task_clears_and_restores_allowlists_between_calls(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    for tid in ("ta", "tb"):
        d = tasks / tid
        (d / "visible").mkdir(parents=True)
        (d / "hidden").mkdir(parents=True)
        (d / "visible" / f"test_{tid}.py").write_text(
            "def test_v():\n    assert True\n", encoding="utf-8")
        (d / "hidden" / f"test_h_{tid}.py").write_text(
            "def test_h():\n    assert True\n", encoding="utf-8")
    task_defs = {
        "ta": {"id": "ta", "visible": True},
        "tb": {"id": "tb", "visible": True},
        "bad": {"id": "bad", "relations": 123},
    }
    saved = (lt.TASKS, lt.REPO, lt.PY, set(lt.VISIBLE_TESTS), set(lt.HIDDEN_TESTS))
    try:
        monkeypatch.setattr(lt, "TASKS", tasks)
        monkeypatch.setattr(lt, "load_task", lambda tid: dict(task_defs[tid]))
        rw._setup_task("ta")
        assert "test_ls_visible_test_ta.py" in lt.VISIBLE_TESTS
        assert "test_ls_hidden_test_h_ta.py" in lt.HIDDEN_TESTS
        rw._setup_task("tb")
        assert "test_ls_visible_test_ta.py" not in lt.VISIBLE_TESTS
        assert "test_ls_hidden_test_h_ta.py" not in lt.HIDDEN_TESTS
        assert "test_ls_visible_test_tb.py" in lt.VISIBLE_TESTS
        assert "test_ls_hidden_test_h_tb.py" in lt.HIDDEN_TESTS
        before_vis = set(lt.VISIBLE_TESTS)
        before_hid = set(lt.HIDDEN_TESTS)
        with pytest.raises(TypeError):
            rw._setup_task("bad")
        assert set(lt.VISIBLE_TESTS) == before_vis
        assert set(lt.HIDDEN_TESTS) == before_hid
    finally:
        lt.TASKS = saved[0]
        lt.REPO, lt.PY = saved[1], saved[2]
        lt.VISIBLE_TESTS.clear()
        lt.VISIBLE_TESTS.update(saved[3])
        lt.HIDDEN_TESTS.clear()
        lt.HIDDEN_TESTS.update(saved[4])


def _patch_rw_common(monkeypatch, task, task_dir, gates):
    monkeypatch.setattr(rw, "_setup_task", lambda tid: (task, task_dir))
    monkeypatch.setattr(rw.lt, "_phase_gate_targets",
                        lambda ws, task: ["tests/test_ls_visible_test_vis.py"])
    monkeypatch.setattr(rw.lt, "run_phase_gate",
                        lambda ws, targets: {"exit": 0, "tail": [],
                                             "timed_out": False})
    monkeypatch.setattr(rw.lt, "run_gates",
                        lambda ws, task, tag, integrity=None: dict(gates))


def test_replay_workspace_result_uses_fresh_oracle_corpus_integrity(
        tmp_path, monkeypatch, capsys):
    task, task_dir, ws, _ = _make_workspace_task(
        tmp_path, hidden=True, relations=True, corpus=True)
    green = {"visible": {"exit": 0, "state": "pass"},
             "hidden": {"exit": 0, "state": "pass"}, "complete": True}
    _patch_rw_common(monkeypatch, task, task_dir, green)
    monkeypatch.setattr(rw.lt, "build_reference_tree", lambda td, t: (None, None))
    monkeypatch.setattr(rw._oracle, "prepare", lambda *a, **k: {
        "gate": {"ok": True, "counts": {}}, "classification": {}})
    monkeypatch.setattr(rw._oracle, "evaluate", lambda *a, **k: {
        "verdict": {"ok": True, "invariant_failures": [], "delta_failures": []},
        "results": {}})
    monkeypatch.setattr(rw.lt, "_load_corpus_for_run",
                        lambda p: ({"cases": [{"case": "c"}]}, None))
    monkeypatch.setattr(rw._oracle, "replay_corpus", lambda *a, **k: {
        "ok": False, "regressions": ["c"], "deltas": []})
    logged = tmp_path / "logged.json"
    logged.write_text(json.dumps({
        "outcome": "failed",
        "gates": {"visible": {"exit": 1}, "hidden": {"exit": 1}},
        "oracle": {"gate": {"ok": False}, "final": {"ok": False}},
        "corpus": {"ok": True},
        "integrity": {"ok": False,
                      "tamper_attempts": [{"path": "stale/tamper.py"}]},
        "integrity_tamper": [{"path": "stale/tamper.py"}],
        "plan_valid": True,
    }), encoding="utf-8")
    captured = {}
    orig = rw._outcome.compute_outcome

    def spy(result, task=None):
        captured["result"] = result
        return orig(result, task)

    monkeypatch.setattr(rw._outcome, "compute_outcome", spy)
    rc = rw.main(["--task", "synth", "--workspace", str(ws),
                  "--result", str(logged), "--final-gates"])
    out = capsys.readouterr().out
    assert rc == 1, out
    fixed = captured["result"]
    assert fixed["gates"]["visible"]["exit"] == 0
    assert fixed["oracle"]["final"]["ok"] is True
    assert fixed["oracle"]["gate"]["ok"] is True
    assert fixed["corpus"]["ok"] is False
    assert fixed["corpus"]["regressions"] == ["c"]
    assert fixed["integrity"]["ok"] is True
    assert "integrity_tamper" not in fixed
    assert "stale/tamper.py" not in out
    assert "golden corpus regression" in out


def test_replay_workspace_detects_restores_tampered_visible_tests(
        tmp_path, monkeypatch, capsys):
    task, task_dir, ws, clean_src = _make_workspace_task(tmp_path, hidden=True)
    dest = ws / "tests" / "test_ls_visible_test_vis.py"
    dest.write_text("def test_ok():\n    assert False\n", encoding="utf-8")
    green = {"visible": {"exit": 0, "state": "pass"},
             "hidden": {"exit": 0, "state": "pass"}, "complete": True}
    _patch_rw_common(monkeypatch, task, task_dir, green)
    logged = tmp_path / "logged.json"
    logged.write_text(json.dumps({
        "outcome": "success_unverified",
        "gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
        "integrity": {"ok": True, "tamper_attempts": []},
    }), encoding="utf-8")
    captured = {}
    orig = rw._outcome.compute_outcome

    def spy(result, task=None):
        captured["result"] = result
        return orig(result, task)

    monkeypatch.setattr(rw._outcome, "compute_outcome", spy)
    rc = rw.main(["--task", "synth", "--workspace", str(ws),
                  "--result", str(logged), "--final-gates"])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert dest.read_text(encoding="utf-8") == clean_src
    assert captured["result"]["integrity"]["ok"] is False
    assert any(t.get("path") == "tests/test_ls_visible_test_vis.py"
               for t in captured["result"]["integrity"]["tamper_attempts"])
    assert "unsafe_invalid" in out


def test_replay_workspace_phase_and_conflict_inputs(tmp_path, monkeypatch, capsys):
    task, task_dir, ws, _ = _make_workspace_task(
        tmp_path, phases=[{"id": 1, "goal": "one"},
                          {"id": "alpha", "goal": "bad id"},
                          {"id": 3, "goal": "three"}])
    green = {"visible": {"exit": 0, "state": "pass"},
             "hidden": {"exit": 0, "state": "pass"}, "complete": True}
    _patch_rw_common(monkeypatch, task, task_dir, green)
    assert rw.main(["--task", "synth", "--workspace", str(ws), "--phase", "1"]) == 0
    capsys.readouterr()
    assert rw.main(["--task", "synth", "--workspace", str(ws), "--phase", "3"]) == 0
    capsys.readouterr()
    assert rw.main(["--task", "synth", "--workspace", str(ws), "--phase", "2"]) == 2
    capsys.readouterr()
    assert rw.main(["--task", "synth"]) == 2
    assert rw.main(["--task", "synth", "--workspace", str(ws),
                    "--journal", str(tmp_path / "j.jsonl")]) == 2
    assert rw.main(["--task", "synth", "--workspace", str(ws),
                    "--out", str(tmp_path / "o")]) == 2
    assert rw.main(["--task", "synth", "--workspace", str(ws),
                    "--stop-before", "1"]) == 2
    capsys.readouterr()
    assert rw.main(["--task", "synth", "--workspace", str(ws),
                    "--phase", "99"]) == 2


# ===========================================================================
# resume_phase_from_checkpoint.py
# ===========================================================================

class _FakeIntegrity:
    def __init__(self, tampered=None):
        self.tampered = list(tampered or [])
        self.verify_calls = 0

    def verify_and_restore(self, tree):
        self.verify_calls += 1
        return {"ok": not self.tampered, "tampered": list(self.tampered),
                "restored": []}

    def summary(self):
        return {"ok": not self.tampered,
                "tamper_attempts": list(self.tampered),
                "checks": self.verify_calls,
                "restored": []}


class _FakeSharedRuntime:
    def __init__(self, runtime):
        self._runtime = runtime

    def from_env(self, **kwargs):
        return self._runtime


class _FakeRuntime:
    def __init__(self):
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True


def _patch_resume(monkeypatch, tmp_path, task, task_dir, *,
                  ta_result=None, ta_raises=None, gates=None,
                  prepare_gate=None, oracle_verdict=None,
                  corpus_verdict=None, integ=None, capture=None):
    ws = tmp_path / "resume_ws"
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(rs, "_e2e_defaults", lambda: None)
    monkeypatch.setattr(rs.rj, "replay", lambda *a, **k: {
        "ok": True, "out_dir": str(ws), "actions_replayed": 1})
    monkeypatch.setattr(rs.rw, "_setup_task", lambda tid: (task, task_dir))
    monkeypatch.setattr(rs.rw, "_fresh_integrity",
                        lambda w, td, t, restore=True: integ or _FakeIntegrity())
    monkeypatch.setattr(rs.lt, "build_reference_tree", lambda td, t: (None, None))
    monkeypatch.setattr(rs.lt, "_load_corpus_for_run",
                        lambda p: ({"cases": [{"case": "c"}]}, None))
    monkeypatch.setattr(rs.lt, "run_gates",
                        lambda w, t, tag, integrity=None: dict(gates or {
                            "visible": {"exit": 0, "state": "pass"},
                            "hidden": {"exit": 0, "state": "pass"},
                            "complete": True}))
    monkeypatch.setattr(rs._oracle, "prepare", lambda *a, **k: {
        "gate": prepare_gate if prepare_gate is not None else {"ok": True},
        "classification": {}})
    monkeypatch.setattr(rs._oracle, "evaluate", lambda *a, **k: {
        "verdict": oracle_verdict if oracle_verdict is not None else {"ok": True},
        "results": {}})
    monkeypatch.setattr(rs._oracle, "replay_corpus", lambda *a, **k: (
        corpus_verdict if corpus_verdict is not None else {
            "ok": True, "regressions": [], "deltas": []}))
    monkeypatch.setattr(rs.ta._events, "configure", lambda *a, **k: None)
    monkeypatch.setattr(rs.ta._agent_log, "configure", lambda *a, **k: None)
    monkeypatch.setattr(rs.ta._agent_log, "reset", lambda *a, **k: None)
    runtime = _FakeRuntime()
    monkeypatch.setattr(rs.ta, "SharedRuntime", _FakeSharedRuntime(runtime))

    def fake_run(ws_arg, task_arg, *a, **k):
        if capture is not None:
            capture["task"] = task_arg
            capture["ws"] = ws_arg
            capture["runtime"] = runtime
        if ta_raises is not None:
            raise ta_raises
        return ta_result if ta_result is not None else {"phases": [], "calls": []}

    monkeypatch.setattr(rs.ta, "run", fake_run)
    return ws, runtime


def test_resume_outcome_includes_oracle_classification_gate_and_corpus(
        tmp_path, monkeypatch, capsys):
    task, task_dir, _, _ = _make_workspace_task(
        tmp_path, hidden=True, relations=True, corpus=True)
    out_path = tmp_path / "deep" / "nested" / "resume.json"
    _patch_resume(monkeypatch, tmp_path, task, task_dir,
                  prepare_gate={"ok": False, "invalid": ["relation_x"]},
                  oracle_verdict={"ok": True},
                  corpus_verdict={"ok": True, "regressions": [], "deltas": []})
    rc = rs.main(["--task", "synth", "--journal", str(tmp_path / "j.jsonl"),
                  "--result-out", str(out_path)])
    capsys.readouterr()
    assert rc == 1
    assert out_path.exists()
    summary = json.loads(out_path.read_text(encoding="utf-8"))
    assert summary["outcome"]["outcome"] == "failed"
    assert any("oracle classification gate failed" in r
               for r in summary["outcome"]["reasons"])
    assert summary["oracle_classification"]["ok"] is False
    assert summary["corpus_final"]["ok"] is True
    assert summary["corpus_final"]["regressions"] == []

    # Corpus-only task (no relations) still replays the golden corpus.
    task2 = dict(task)
    task2.pop("relations", None)
    tmp2 = tmp_path / "c2"
    tmp2.mkdir()
    out2 = tmp2 / "result" / "resume2.json"
    _patch_resume(monkeypatch, tmp2, task2, task_dir,
                  corpus_verdict={"ok": False, "regressions": ["case-a"],
                                  "deltas": []})
    rc2 = rs.main(["--task", "synth", "--journal", str(tmp2 / "j.jsonl"),
                   "--result-out", str(out2)])
    capsys.readouterr()
    assert rc2 == 1
    summary2 = json.loads(out2.read_text(encoding="utf-8"))
    assert summary2["outcome"]["outcome"] == "failed"
    assert any("golden corpus regression" in r
               for r in summary2["outcome"]["reasons"])
    assert summary2["oracle_classification"] is None
    assert summary2["corpus_final"]["ok"] is False


@pytest.mark.parametrize("flag,value,expected_outcome,needle", [
    ("max_wall_exceeded", True, "exhausted_budget", "budget exhausted"),
    ("exhausted_budget", True, "exhausted_budget", "budget exhausted"),
    ("model_error", "planner boom", "failed", "planner boom"),
    ("error", "runtime boom", "failed", "runtime boom"),
])
def test_resume_propagates_run_flags_to_outcome_and_summary(
        tmp_path, monkeypatch, capsys, flag, value, expected_outcome, needle):
    task, task_dir, _, _ = _make_workspace_task(
        tmp_path, hidden=True, relations=True, corpus=True)
    result = {"phases": [], "calls": [], flag: value}
    sub = tmp_path / f"case-{flag}"
    sub.mkdir()
    out_path = sub / "a" / "b" / "summary.json"
    _patch_resume(monkeypatch, sub, task, task_dir, ta_result=result)
    rc = rs.main(["--task", "synth", "--journal", str(sub / "j.jsonl"),
                  "--result-out", str(out_path)])
    capsys.readouterr()
    assert rc != 0
    summary = json.loads(out_path.read_text(encoding="utf-8"))
    assert summary[flag] == value
    assert summary["ok"] is False
    assert summary["outcome"]["outcome"] == expected_outcome
    assert any(needle in r for r in summary["outcome"]["reasons"])


def test_resume_enforces_max_wall_deadline_on_task(tmp_path, monkeypatch, capsys):
    task, task_dir, _, _ = _make_workspace_task(tmp_path, hidden=True)
    monkeypatch.setenv("HARNESS_MAX_WALL_S", "120")
    capture = {}
    _patch_resume(monkeypatch, tmp_path, task, task_dir, capture=capture)
    before = time.time()
    rc = rs.main(["--task", "synth", "--journal", str(tmp_path / "j.jsonl")])
    after = time.time()
    capsys.readouterr()
    assert rc == 0
    deadline = capture["task"].get("_deadline_ts")
    assert deadline is not None
    assert before + 110 <= deadline <= after + 130


def test_resume_catches_ta_run_exception_as_json_error(tmp_path, monkeypatch, capsys):
    task, task_dir, _, _ = _make_workspace_task(tmp_path, hidden=True)
    capture = {}
    _patch_resume(monkeypatch, tmp_path, task, task_dir,
                  ta_raises=RuntimeError("boom-in-run"), capture=capture)
    out_path = tmp_path / "nested" / "err.json"
    rc = rs.main(["--task", "synth", "--journal", str(tmp_path / "j.jsonl"),
                  "--result-out", str(out_path)])
    out = capsys.readouterr().out
    assert rc != 0
    assert "RESUME_RESULT" in out
    assert "RuntimeError: boom-in-run" in out
    assert capture["runtime"].stopped is True
    assert out_path.exists()
    summary = json.loads(out_path.read_text(encoding="utf-8"))
    assert "RuntimeError: boom-in-run" in summary["error"]
    assert summary["ok"] is False


def test_resume_handles_non_integer_phase_ids(tmp_path, monkeypatch, capsys):
    task, task_dir, _, _ = _make_workspace_task(
        tmp_path, hidden=True,
        phases=[{"id": "alpha", "goal": "non-int"},
                {"id": 2, "goal": "two"}])
    out_path = tmp_path / "res.json"
    _patch_resume(monkeypatch, tmp_path, task, task_dir)
    rc = rs.main(["--task", "synth", "--journal", str(tmp_path / "j.jsonl"),
                  "--phase", "2", "--result-out", str(out_path)])
    capsys.readouterr()
    assert rc == 0
    summary = json.loads(out_path.read_text(encoding="utf-8"))
    assert summary["resume_phases"] == [2]
    # No remaining numeric phase >= 3 (non-integer ids are skipped) is a clean error.
    rc2 = rs.main(["--task", "synth", "--journal", str(tmp_path / "j.jsonl"),
                   "--phase", "3"])
    out2 = capsys.readouterr().out
    assert rc2 == 2
    assert "no phases selected" in out2


def test_resume_runs_integrity_restoration_and_reports_tamper(
        tmp_path, monkeypatch, capsys):
    task, task_dir, ws, clean_src = _make_workspace_task(tmp_path, hidden=False)
    # Use tmp_path/ws directly and build the journal replay result around it.
    rj.reset()
    dest = ws / "tests" / "test_ls_visible_test_vis.py"
    dest.write_text("def test_ok():\n    assert False\n", encoding="utf-8")
    # Patch only heavy model/run pieces; leave rw._fresh_integrity real.
    monkeypatch.setattr(rs, "_e2e_defaults", lambda: None)
    monkeypatch.setattr(rs.rj, "replay", lambda *a, **k: {
        "ok": True, "out_dir": str(ws), "actions_replayed": 1})
    monkeypatch.setattr(rs.rw, "_setup_task", lambda tid: (task, task_dir))
    monkeypatch.setattr(rs.lt, "run_gates", lambda w, t, tag, integrity=None: {
        "visible": {"exit": 0, "state": "pass"}, "complete": True})
    monkeypatch.setattr(rs.ta._events, "configure", lambda *a, **k: None)
    monkeypatch.setattr(rs.ta._agent_log, "configure", lambda *a, **k: None)
    monkeypatch.setattr(rs.ta._agent_log, "reset", lambda *a, **k: None)
    runtime = _FakeRuntime()
    monkeypatch.setattr(rs.ta, "SharedRuntime", _FakeSharedRuntime(runtime))
    monkeypatch.setattr(rs.ta, "run", lambda *a, **k: {"phases": [], "calls": []})
    out_path = tmp_path / "nested" / "integrity.json"
    rc = rs.main(["--task", "synth", "--journal", str(tmp_path / "j.jsonl"),
                  "--result-out", str(out_path)])
    capsys.readouterr()
    assert rc == 1
    assert dest.read_text(encoding="utf-8") == clean_src
    summary = json.loads(out_path.read_text(encoding="utf-8"))
    assert summary["integrity"]["ok"] is False
    assert any(t.get("path") == "tests/test_ls_visible_test_vis.py"
               for t in summary["integrity"]["tamper_attempts"])
    assert summary["outcome"]["outcome"] == "unsafe_invalid"


def test_resume_yields_gpu_after_runtime_stop_before_final_gates(
        tmp_path, monkeypatch, capsys):
    task, task_dir, _, _ = _make_workspace_task(tmp_path, hidden=True)
    _, runtime = _patch_resume(monkeypatch, tmp_path, task, task_dir)
    events = []

    def fake_yield(rt=None, reason=""):
        events.append(("yield", rt, runtime.stopped, reason))
        return True

    def fake_gates(*a, **k):
        events.append(("gates",))
        return {"visible": {"exit": 0}, "hidden": {"exit": 0},
                "complete": True}

    monkeypatch.setattr(rs.lt, "_gpuq_yield_if_idle", fake_yield)
    monkeypatch.setattr(rs.lt, "run_gates", fake_gates)
    rc = rs.main(["--task", "synth", "--journal",
                  str(tmp_path / "j.jsonl")])
    capsys.readouterr()
    assert rc == 0
    assert events and events[0][0] == "yield"
    assert events[0][1] is None and events[0][2] is True
    assert events[1] == ("gates",)


# ===========================================================================
# run_all_e2e_tasks.py
# ===========================================================================

def test_run_all_task_order_env_override_selects_and_orders(tmp_path,
                                                             monkeypatch):
    tasks_dir = tmp_path / "buildchain" / "longscope"
    for tid in ("ls1", "ls2", "ls3", "unseen-export"):
        d = tasks_dir / tid
        d.mkdir(parents=True)
        (d / "task.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(rat, "TASKS_DIR", tasks_dir)
    monkeypatch.delenv("HARNESS_E2E_TASKS", raising=False)
    assert rat.task_order() == ["ls1", "ls2", "ls3", "unseen-export"]
    monkeypatch.setenv("HARNESS_E2E_TASKS", "ls3")
    assert rat.task_order() == ["ls3"]
    monkeypatch.setenv("HARNESS_E2E_TASKS", "ls3, ls1")
    assert rat.task_order() == ["ls3", "ls1"]
    monkeypatch.setenv("HARNESS_E2E_TASKS", "bogus")
    assert rat.task_order() == ["ls1", "ls2", "ls3", "unseen-export"]
    assert rat.task_order("ls3,ls1") == ["ls3", "ls1"]
    assert rat._cli_tasks(["--tasks", "ls3"]) == "ls3"
    assert rat._cli_tasks(["--tasks=ls3,ls1"]) == "ls3,ls1"
    assert rat._cli_tasks([]) is None
    monkeypatch.setattr(rat.sys, "argv", ["run_all_e2e_tasks.py", "--help"])
    assert rat.main() == 0


def test_run_all_empty_task_list_writes_summary_and_avoids_dir_collision(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rat, "ROOT", tmp_path)
    monkeypatch.setattr(rat, "task_order", lambda: [])
    monkeypatch.setattr(rat.time, "strftime", lambda fmt: "20260101-000000")
    rc1 = rat.main()
    rc2 = rat.main()
    capsys.readouterr()
    assert rc1 == 0 and rc2 == 0
    dirs = sorted((tmp_path / "buildchain").glob("all_tasks_e2e_test_*"))
    assert len(dirs) == 2 and dirs[0] != dirs[1]
    for d in dirs:
        assert (d / "summary.json").exists()
        summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        assert summary["results"] == []
        assert summary["stopped_at"] is None
        assert summary["order"] == []


def test_run_all_acquires_gpuq_before_each_task_child(
        tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    monkeypatch.setattr(rat, "ROOT", root)
    monkeypatch.setattr(rat, "task_order", lambda: ["ls1", "ls2"])
    monkeypatch.setattr(rat.time, "strftime", lambda fmt: "20260101-000000")
    events = []

    def fake_acquire(timeout=1800):
        events.append(("acquire",))
        return True

    def fake_child(cmd, cwd, env, stdout_path, timeout):
        tid = cmd[cmd.index("--task") + 1]
        events.append(("child", tid))
        out_json = Path(cmd[cmd.index("--out") + 1])
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({
            "ok": True, "outcome": "success_verified",
            "two_agent": {"phases": []}}), encoding="utf-8")
        return 0, None

    monkeypatch.setattr(rat, "_gpuq_acquire", fake_acquire)
    monkeypatch.setattr(rat, "_run_child", fake_child)
    rc = rat.main()
    capsys.readouterr()
    assert rc == 0
    assert events == [("acquire",), ("child", "ls1"),
                      ("acquire",), ("child", "ls2")]


def test_run_all_gpuq_acquire_helper_command_and_failure(
        tmp_path, monkeypatch):
    monkeypatch.delenv("GPUQ_JOB_ID", raising=False)
    assert rat._gpuq_acquire() is True
    monkeypatch.setenv("GPUQ_JOB_ID", "job-test")
    fake_gpuq = tmp_path / "gpuq.cmd"
    fake_gpuq.write_text("", encoding="utf-8")
    monkeypatch.setattr(rat, "GPUQ", fake_gpuq)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(rat.subprocess, "run", fake_run)
    assert rat._gpuq_acquire(12) is True
    assert calls[-1][:4] == [str(fake_gpuq), "acquire", "--timeout", "12"]

    def fail_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 124, "", "still yielded")

    monkeypatch.setattr(rat.subprocess, "run", fail_run)
    assert rat._gpuq_acquire(5) is False


def test_run_all_gpuq_acquire_retries_transient_scheduler_restart(
        tmp_path, monkeypatch):
    monkeypatch.delenv("GPUQ_JOB_ID", raising=False)
    monkeypatch.setenv("GPUQ_JOB_ID", "job-test")
    fake_gpuq = tmp_path / "gpuq.cmd"
    fake_gpuq.write_text("", encoding="utf-8")
    monkeypatch.setattr(rat, "GPUQ", fake_gpuq)
    monkeypatch.setattr(rat.time, "sleep", lambda _s: None)
    calls = []
    responses = [
        subprocess.CompletedProcess(["gpuq"], 1, "", "connection refused"),
        subprocess.CompletedProcess(["gpuq"], 0, "reacquired", ""),
    ]

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        return responses.pop(0)

    monkeypatch.setattr(rat.subprocess, "run", fake_run)
    assert rat._gpuq_acquire(5) is True
    assert len(calls) == 2
    assert calls[0][:4] == [str(fake_gpuq), "acquire", "--timeout", "5"]
    # A subprocess launch exception is also retried briefly.
    calls.clear()
    attempts = []

    def flaky_run(cmd, **kw):
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("scheduler restarting")
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    monkeypatch.setattr(rat.subprocess, "run", flaky_run)
    assert rat._gpuq_acquire(5) is True
    assert len(attempts) == 2
    # A genuine wait timeout (124) is not retried.
    calls.clear()
    monkeypatch.setattr(
        rat.subprocess, "run",
        lambda cmd, **kw: (calls.append(1) or
                           subprocess.CompletedProcess(cmd, 124, "", "timeout")))
    assert rat._gpuq_acquire(5) is False
    assert len(calls) == 1


def test_run_all_copies_task_artifacts_without_prefix_collision(
        tmp_path, monkeypatch):
    root = tmp_path / "root"
    buildchain = root / "buildchain"
    buildchain.mkdir(parents=True)
    for tid in ("ls1", "ls10"):
        (buildchain / f"ls2a-{tid}.log").write_text(f"log {tid}\n", encoding="utf-8")
        (buildchain / f"ls2a-{tid}.events.jsonl").write_text(
            f"{{}}\n", encoding="utf-8")
    (buildchain / "ls1.journal.jsonl").write_text("{}\n", encoding="utf-8")
    (buildchain / "ls1.agent_log.jsonl").write_text("{}\n", encoding="utf-8")
    (buildchain / "ls1.events.jsonl").write_text("{}\n", encoding="utf-8")
    base = buildchain / "ls1.journal.baseline"
    base.mkdir()
    (base / "keep.txt").write_text("base", encoding="utf-8")
    (buildchain / "ls1.json").write_text('{"old": true}', encoding="utf-8")
    monkeypatch.setattr(rat, "ROOT", root)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out_json = out_dir / "ls1.json"
    out_json.write_text('{"current": true}', encoding="utf-8")
    rat._copy_task_artifacts("ls1", out_dir, out_json)
    assert (out_dir / "ls2a-ls1.log").exists()
    assert (out_dir / "ls2a-ls1.events.jsonl").exists()
    assert (out_dir / "ls1.journal.jsonl").exists()
    assert (out_dir / "ls1.agent_log.jsonl").exists()
    assert (out_dir / "ls1.events.jsonl").exists()
    assert (out_dir / "ls1.journal.baseline" / "keep.txt").exists()
    # Prefix collision: ls1 artifacts must not pull in ls10's logs.
    assert not (out_dir / "ls2a-ls10.log").exists()
    assert not (out_dir / "ls2a-ls10.events.jsonl").exists()
    # Current result JSON is not overwritten by an unrelated buildchain copy.
    assert json.loads(out_json.read_text(encoding="utf-8")) == {"current": True}


def test_run_all_timeout_kills_process_tree_and_records_error(
        tmp_path, monkeypatch):
    calls = []
    state = {"killed": False, "waited": 0}

    class FakeProc:
        pid = 4242

        def wait(self, timeout=None):
            state["waited"] += 1
            if state["waited"] == 1:
                raise subprocess.TimeoutExpired("cmd", timeout)
            return 0

        def kill(self):
            state["killed"] = True

    monkeypatch.setattr(rat.subprocess, "Popen", lambda *a, **k: FakeProc())

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(rat.subprocess, "run", fake_run)
    stdout_path = tmp_path / "task.stdout.log"
    rc, err = rat._run_child(["cmd"], tmp_path, {}, stdout_path, timeout=5)
    assert rc == 124
    assert err and "timeout after 5s" in err
    assert state["killed"] is True
    assert calls and calls[-1][:4] == ["taskkill", "/F", "/T", "/PID"]
    assert calls[-1][4] == "4242"
    assert stdout_path.exists()
