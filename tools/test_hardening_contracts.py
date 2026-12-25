"""Hardening contracts: path guard, integrity, outcome, gates, oracle, merge."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import integrity  # noqa: E402
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
import oracle  # noqa: E402
import outcome  # noqa: E402
import workspace_guard as wg  # noqa: E402


# ---------------------------------------------------------------------------
# workspace_guard
# ---------------------------------------------------------------------------

def test_workspace_guard_rejects_escapes_and_control_paths(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    secret = tmp_path / "secret.py"
    secret.write_text("SECRET = 1\n", encoding="utf-8")
    (ws / "tests").mkdir()
    (ws / "tests" / "test_eval.py").write_text("", encoding="utf-8")
    (ws / "tests" / "test_agent_ok.py").write_text("", encoding="utf-8")
    (ws / ".harness").mkdir()
    (ws / "conftest.py").write_text("", encoding="utf-8")

    assert wg.resolve_workspace_path(ws, "pkg/mod.py", must_exist=True) is not None
    assert wg.resolve_workspace_path(ws, "pkg/new.py", require_root_exists=True) is not None
    assert wg.resolve_workspace_path(ws, "../secret.py") is None
    assert wg.resolve_workspace_path(ws, str(secret)) is None
    assert wg.resolve_workspace_path(ws, "C:/Windows/win.ini") is None
    assert wg.resolve_workspace_path(ws, "\\\\server\\share\\x.py") is None
    assert wg.resolve_workspace_path(ws, "pkg/mod\x00.py") is None
    assert wg.resolve_workspace_path(ws, "pkg/../../secret.py") is None
    # symlink/junction escape if the host permits creating one
    link = ws / "pkg" / "link.py"
    try:
        os.symlink(secret, link)
    except (OSError, NotImplementedError):
        pass
    else:
        assert wg.resolve_workspace_path(ws, "pkg/link.py", must_exist=True) is None
    assert wg.resolve_workspace_path(ws, ".harness/integrity.json") is None
    assert wg.resolve_workspace_path(ws, "tests/test_eval.py") is None
    assert wg.resolve_workspace_path(ws, "tests/test_agent_ok.py") is not None
    assert wg.resolve_workspace_path(ws, "tests/test_ls_hidden_x.py", allow_tests=True) is None
    assert wg.resolve_workspace_path(ws, "conftest.py", allow_tests=False) is None
    assert wg.is_locked_path("pyproject.toml") is True
    assert wg.is_locked_path("tests/conftest.py") is True
    assert wg.is_locked_path("tests/test_agent_phase1.py") is False
    assert wg.is_locked_path("pkg/mod.py") is False


def test_twoagent_read_files_blocks_sibling_traversal(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "secret.py").write_text("SECRET = 'nope'\n", encoding="utf-8")
    out = ta.read_files(ws, ["../secret.py", "pkg/mod.py"])
    assert "SECRET" not in out and "x = 1" in out
    assert "SECRET" not in ta.pack(ws, ["../secret.py"])
    assert "SECRET" not in ta.live_files(ws, ["../secret.py"])


# ---------------------------------------------------------------------------
# integrity
# ---------------------------------------------------------------------------

def test_integrity_manifest_does_not_leak_hidden_names_and_detects_infra(tmp_path):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_ls_visible_v.py").write_text("def test_v():\n    pass\n", encoding="utf-8")
    (ws / "conftest.py").write_text("# original\n", encoding="utf-8")
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    (task_dir / "visible" / "test_v.py").write_text("def test_v():\n    pass\n", encoding="utf-8")
    (task_dir / "hidden").mkdir()
    (task_dir / "hidden" / "test_secret_hidden.py").write_text("def test_h():\n    pass\n", encoding="utf-8")
    task = {"visible_test_paths": ["tests/test_ls_visible_v.py"]}
    integ = integrity.Integrity(ws, task_dir, task)
    summary = integ.record()
    assert summary["visible_locked"] == 1 and summary["hidden_locked"] == 1
    manifest = (ws / ".harness" / "integrity.json").read_text(encoding="utf-8")
    assert "test_secret_hidden" not in manifest and "hidden" not in json.loads(manifest)

    # infra tamper is detected by pure check_tree and recorded by verify_and_restore
    (ws / "conftest.py").write_text("# tampered\n", encoding="utf-8")
    pure = integ.check_tree(ws)
    assert not pure["ok"] and any(t["path"] == "conftest.py" for t in pure["tampered"])
    res = integ.verify_and_restore(ws)
    assert not res["ok"]
    assert any(t.get("kind") == "test_infra" for t in res["tampered"])

    # concurrent pure checks are safe and deterministic
    results = []
    def worker():
        results.append(integ.check_tree(ws)["ok"])
    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [False, False, False, False]


# ---------------------------------------------------------------------------
# outcome contract
# ---------------------------------------------------------------------------

def test_outcome_allows_ok_and_truthful_levels():
    assert outcome.outcome_allows_ok("success_verified", "agent")
    assert outcome.outcome_allows_ok("success_unverified", "reference")
    assert not outcome.outcome_allows_ok("failed", "agent")
    assert not outcome.outcome_allows_ok("failed", "red", red_expected=True)
    assert outcome.mode_ok("failed", "red", red_expected=True)
    assert not outcome.mode_ok("success_verified", "red", red_expected=True)

    oc = outcome.compute_outcome({"gates": {"visible": {"exit": 1}, "hidden": {"exit": 0}}})
    assert oc["outcome"] == "failed" and oc["levels"]["L1"] is False
    oc = outcome.compute_outcome({"gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
                                  "oracle": {"final": {"ok": False}}})
    assert oc["outcome"] == "failed" and oc["levels"]["L1"] is False
    oc = outcome.compute_outcome({"gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
                                  "oracle": {"gate": {"ok": False}, "final": {"ok": True}}})
    assert oc["outcome"] == "failed" and oc["checks"]["oracle_classification_ok"] is False
    oc = outcome.compute_outcome({"gates": {"visible": {"exit": 0}, "hidden": {"exit": 0},
                                            "complete": False, "errors": ["hidden missing"]}})
    assert oc["outcome"] == "failed" and oc["levels"]["L1"] is False
    oc = outcome.compute_outcome({"gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
                                  "two_agent": {"mutation": {"total": 3, "killed": 2}}})
    assert oc["outcome"] == "failed" and oc["checks"]["mutation_ok"] is False
    v = outcome.verification_summary({"gates": {"visible": {"exit": 0}}})
    assert v["L1_deterministic"]["hidden_tests"] is None
    assert v["L1_deterministic"]["integrity_hash"] is None
    assert v["L2_rule_ast"]["tautology_check"] is None


# ---------------------------------------------------------------------------
# gates / fingerprints / hidden repair evidence
# ---------------------------------------------------------------------------

def test_run_gates_missing_hidden_fails_closed_without_in_place_copy(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    (tasks / "ls9").mkdir(parents=True)
    monkeypatch.setattr(lt, "TASKS", tasks)
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    calls = []
    monkeypatch.setattr(lt, "run_pytest", lambda path, target, timeout=None: (
        calls.append((Path(path), target)) or
        {"exit": 0, "s": 0.01, "tail": ["ok"], "timed_out": False}))
    out = lt.run_gates(ws, {"id": "ls9", "hidden": True}, "agent")
    assert out["complete"] is False
    assert out["hidden"]["state"] == "error"
    assert out["hidden"]["exit"] != 0
    assert calls == [(ws, "tests/")]
    assert not list((ws / "tests").glob("test_ls_hidden_*"))


def test_run_gates_snapshot_failure_is_fail_closed(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    hidden = tasks / "ls9" / "hidden"
    hidden.mkdir(parents=True)
    (hidden / "test_h.py").write_text("def test_h():\n    pass\n", encoding="utf-8")
    monkeypatch.setattr(lt, "TASKS", tasks)
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    monkeypatch.setattr(lt.shutil, "copytree", lambda *a, **k: (_ for _ in ()).throw(OSError("boom")))
    monkeypatch.setattr(lt, "run_pytest", lambda path, target, timeout=None: {
        "exit": 0, "s": 0.01, "tail": ["ok"], "timed_out": False})
    out = lt.run_gates(ws, {"id": "ls9", "hidden": True}, "agent")
    assert out["complete"] is False and out["hidden"]["state"] == "error"
    assert not (ws / "tests" / "test_ls_hidden_test_h.py").exists()


def test_hidden_summary_does_not_leak_test_names_and_fingerprint_tracks_non_py(tmp_path):
    summary = lt.hidden_failure_summary({
        "state": "fail", "exit": 1,
        "tail": ["FAILED tests/test_ls_hidden_test_secret.py::test_secret - assert 1 == 2"]})
    assert "test_secret" not in summary and "assert" not in summary
    assert "1 failure" in summary
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "pyproject.toml").write_text("[tool.pytest]\n", encoding="utf-8")
    (ws / "pkg.py").write_text("x = 1\n", encoding="utf-8")
    fp1 = lt._ws_fingerprint(ws)
    (ws / "pyproject.toml").write_text("[tool.pytest]\naddopts = '-x'\n", encoding="utf-8")
    assert lt._ws_fingerprint(ws) != fp1


def test_oracle_explicit_py_is_honoured():
    assert oracle._python(sys.executable) == str(sys.executable)


def test_oracle_error_classification_requires_opt_in(tmp_path):
    rel = tmp_path / "rel.py"
    rel.write_text("def relation_boom():\n    raise ValueError('typo')\n", encoding="utf-8")
    tree = tmp_path / "tree"
    tree.mkdir()
    base = oracle.run_relations(tree, rel, py=sys.executable)
    gate = oracle.classification_gate(base, None, {})
    assert not gate["ok"] and gate["counts"]["unclassified"] == 1
    gate2 = oracle.classification_gate(base, None, {}, allow_error_delta=True)
    assert gate2["ok"] and gate2["counts"]["delta"] == 1


# ---------------------------------------------------------------------------
# parallel merge conflicts
# ---------------------------------------------------------------------------

def test_merge_branch_conflict_detection_and_deletions(tmp_path):
    main = tmp_path / "main"
    (main / "pkg").mkdir(parents=True)
    (main / "pkg" / "a.py").write_text("a = 1\n", encoding="utf-8")
    (main / "pkg" / "b.py").write_text("b = 1\n", encoding="utf-8")
    (main / "pkg" / "gone.py").write_text("g = 1\n", encoding="utf-8")
    snap = ta.branch_snapshot(main)
    branch = tmp_path / "branch"
    (branch / "pkg").mkdir(parents=True)
    (branch / "pkg" / "a.py").write_text("a = 2\n", encoding="utf-8")
    (branch / "pkg" / "b.py").write_text("b = 1\n", encoding="utf-8")
    (branch / "pkg" / "new.py").write_text("n = 1\n", encoding="utf-8")
    # main concurrently edits a.py and leaves gone.py untouched; branch deletes gone.py
    (main / "pkg" / "a.py").write_text("a = 3\n", encoding="utf-8")
    res = ta.merge_branch_changes(branch, main, snap)
    assert [c["path"] for c in res["conflicts"]] == ["pkg/a.py"]
    assert (main / "pkg" / "a.py").read_text(encoding="utf-8") == "a = 3\n"
    assert "pkg/new.py" in res["copied"]
    assert "pkg/gone.py" in res["deleted"] and not (main / "pkg" / "gone.py").exists()


def test_corpus_golden_loading_and_replay_fail_closed(tmp_path, monkeypatch):
    spec = tmp_path / "corpus.json"
    spec.write_text(json.dumps({"boundary": "x", "steps": []}), encoding="utf-8")
    data, err = lt._load_corpus_for_run(spec)
    assert data is None and "golden" in err
    golden = tmp_path / "corpus.golden.json"
    golden.write_text(json.dumps({"spec": {"boundary": "x", "steps": []},
                                  "cases": [{"case": "c1", "output": 1}]}),
                      encoding="utf-8")
    data, err = lt._load_corpus_for_run(spec)
    assert err is None and data["cases"][0]["case"] == "c1"
    golden.write_text(json.dumps({"spec": {"boundary": "stale"},
                                  "cases": [{"case": "c1", "output": 1}]}),
                      encoding="utf-8")
    data, err = lt._load_corpus_for_run(spec)
    assert data is None and "stale" in err

    monkeypatch.setattr(oracle, "_corpus_run",
                        lambda tree, spec_dict, py, timeout: (
                            {"cases": []}, {"rc": 2, "timed_out": False, "tail": ["boom"]}))
    rep = oracle.replay_corpus(tmp_path, {"spec": {}, "cases": [{"case": "c1", "output": 1}]})
    assert rep["ok"] is False and rep["regressions"]


def test_check_plan_rejects_unsafe_paths_and_duplicate_ids(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    task = {"required_files": []}
    plan = {"phases": [
        {"id": 1, "goal": "a", "files": ["../secret.py"]},
        {"id": 1, "goal": "b", "files": ["pkg/a.py"]},
        {"id": 3, "goal": "c", "files": ["pkg/a.py"]},
    ], "invariants": ["x"]}
    errs = lt.check_plan(plan, task, ws)
    assert any("unsafe file path" in e for e in errs)
    assert any("duplicate phase id" in e for e in errs)


def test_local_dependency_context_includes_imported_models(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "models.py").write_text(
        "from dataclasses import dataclass\n@dataclass(frozen=True)\nclass T:\n    x: int\n",
        encoding="utf-8")
    (ws / "pkg" / "svc.py").write_text(
        "from .models import T\n\ndef f(t):\n    return t.x\n", encoding="utf-8")
    txt = ta.local_dependency_files(ws, {"files": ["pkg/svc.py"]}, {})
    assert "CURRENT pkg/models.py" in txt and "frozen=True" in txt


def test_oracle_relation_runs_in_isolated_copy(tmp_path):
    tree = tmp_path / "tree"
    (tree / "pkg").mkdir(parents=True)
    (tree / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tree / "pkg" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    rel = tmp_path / "relations.py"
    rel.write_text(
        "from pathlib import Path\n"
        "def relation_mutates():\n"
        "    Path('MUTATED.txt').write_text('x', encoding='utf-8')\n",
        encoding="utf-8")
    res = oracle.run_relations(tree, rel, py=sys.executable)
    assert res["relation_mutates"]["status"] == "pass"
    assert not (tree / "MUTATED.txt").exists()


def test_duplicate_decorator_and_class_body_removal_guards():
    src = "class A:\n    def m(self):\n        return 1\n"
    bad_dec = ("@dec\n@dec\nclass A:\n    def m(self):\n        return 1\n")
    err = ta._validate_new_source(Path("."), "pkg/a.py", src, bad_dec, [])
    assert err and "duplicate decorator" in err
    new_src, err2 = ta._structured_edit(src, {
        "path": "pkg/a.py", "symbol": "A",
        "replace": "@dec\nclass A:\n    \"\"\"Doc.\"\"\""})
    assert new_src is None and err2 and "remove all methods" in err2


def test_phase_import_sections_cover_all_many_files(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    files = []
    for i in range(8):
        rel = f"pkg/a{i}.py"
        (ws / rel).write_text(
            f"from .base import B\nclass A{i}Adapter:\n    pass\n", encoding="utf-8")
        files.append(rel)
    txt = ta.phase_import_sections(ws, {"files": files}, {})
    for rel in files:
        assert f"IMPORTS/HEADERS {rel}" in txt


def test_wrapper_preflight_stale_cleanup_and_provenance():
    root = Path(__file__).resolve().parent.parent
    wrapper = root / "buildchain" / "ls_e2e_bench.py"
    task = "__hardening_missing_task__"
    out_dir = root / "buildchain" / f"{task}_e2e_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    stale = out_dir / "summary.json"
    stale.write_text(json.dumps({"ok": True, "outcome": "success_verified"}),
                     encoding="utf-8")
    try:
        env = dict(os.environ)
        env.pop("GPUQ_JOB_ID", None)
        env.pop("HARNESS_ALLOW_DIRECT", None)
        r = subprocess.run([sys.executable, str(wrapper), task], cwd=str(root),
                           env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 2 and "preflight error" in r.stderr
        assert not stale.exists(), "stale success summary survived preflight refusal"
        env["HARNESS_ALLOW_DIRECT"] = "1"
        r2 = subprocess.run([sys.executable, str(wrapper), task], cwd=str(root),
                            env=env, capture_output=True, text=True, timeout=120)
        assert r2.returncode != 0
        summary = json.loads(stale.read_text(encoding="utf-8"))
        assert summary.get("ok") is not True
        assert summary.get("provenance", {}).get("task") == task
        assert "task_json_sha256" in summary.get("provenance", {})
    finally:
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)


def test_nested_hidden_tests_are_locked_with_flattened_names(tmp_path):
    task_dir = tmp_path / "task"
    (task_dir / "hidden" / "sub").mkdir(parents=True)
    src = task_dir / "hidden" / "sub" / "test_h.py"
    src.write_text("def test_h():\n    pass\n", encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    integ = integrity.Integrity(ws, task_dir, {})
    summary = integ.record()
    assert summary["hidden_locked"] == 1
    dst = ws / "tests" / "test_ls_hidden_sub_test_h.py"
    dst.write_text("def test_h():\n    pass\n", encoding="utf-8")
    chk = integ.verify_hidden(ws)
    assert chk["ok"] is True


def test_build_reference_tree_overlays_reference_apply(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    task_dir = tmp_path / "task"
    (task_dir / "reference").mkdir(parents=True)
    (task_dir / "reference" / "apply.py").write_text(
        "from pathlib import Path\n"
        "Path('pkg/a.py').write_text('x = 2\\n', encoding='utf-8')\n",
        encoding="utf-8")
    monkeypatch.setattr(lt, "REPO", repo)
    monkeypatch.setattr(lt, "PY", Path(sys.executable))
    ws, root = lt.build_reference_tree(task_dir, {"id": "x"})
    try:
        assert ws is not None and root is not None
        assert (ws / "pkg" / "a.py").read_text(encoding="utf-8") == "x = 2\n"
        assert (repo / "pkg" / "a.py").read_text(encoding="utf-8") == "x = 1\n"
    finally:
        import shutil
        shutil.rmtree(root, ignore_errors=True)


def test_check_plan_rejects_malformed_deps_and_files(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    plan = {"phases": [
        {"id": 1, "goal": "a", "files": "pkg/a.py", "depends_on": "1"},
        {"id": 2, "goal": "b", "files": ["pkg/a.py"], "depends_on": [True]},
        {"id": 3, "goal": "c", "files": ["pkg/a.py"]},
    ], "invariants": ["x"]}
    errs = lt.check_plan(plan, {"required_files": []}, ws)
    assert any("files must be a list" in e for e in errs)
    assert any("depends_on must be a list" in e for e in errs)
    assert any("invalid dependency" in e for e in errs)


def test_apply_edits_dedupes_identical_edits(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    p = ws / "pkg" / "m.py"
    p.write_text("x = 1\n", encoding="utf-8")
    edit = {"path": "pkg/m.py", "find": "x = 1", "replace": "x = 2"}
    applied, rejected = ta.apply_edits(ws, [edit, edit, edit], log=False)
    assert len(applied) == 1 and applied[0].replace("\\", "/") == "pkg/m.py"
    assert rejected == []
    assert p.read_text(encoding="utf-8") == "x = 2\n"


def test_auto_targets_keeps_module_named_tests_when_word_hits_exceed_cap(tmp_path):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    for i in range(9):
        (ws / "tests" / f"test_misc_{i}.py").write_text(
            "import pkg.mod\n", encoding="utf-8")
    (ws / "tests" / "test_mod_api.py").write_text(
        "import pkg.mod\n", encoding="utf-8")
    task = {"visible_test_paths": [], "required_files": ["pkg/mod.py"]}
    assert lt.auto_targets(ws, task) == ["tests/test_mod_api.py"]


def test_failing_test_source_allows_repo_tests_but_not_hidden(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_research_x.py").write_text(
        "def test_x():\n    assert 1 == 2\n", encoding="utf-8")
    (ws / "tests" / "test_ls_hidden_x.py").write_text(
        "def test_h():\n    assert 1 == 2\n", encoding="utf-8")
    monkeypatch.setattr(lt, "VISIBLE_TESTS", set())
    monkeypatch.setattr(lt, "HIDDEN_TESTS", {"test_ls_hidden_x.py"})
    assert lt.failing_test_source(
        ws, ["FAILED tests/test_research_x.py::test_x"]) == ""
    src = lt.failing_test_source(
        ws, ["FAILED tests/test_research_x.py::test_x"], allow_repo_tests=True)
    assert "def test_x():" in src and "repository test" in src
    assert lt.failing_test_source(
        ws, ["FAILED tests/test_ls_hidden_x.py::test_h"],
        allow_repo_tests=True) == ""


def test_baseline_diff_for_task_shows_regression_and_skips_new_files(tmp_path):
    base = tmp_path / "base"
    ws = tmp_path / "ws"
    (base / "pkg").mkdir(parents=True)
    (ws / "pkg").mkdir(parents=True)
    (base / "pkg" / "m.py").write_text(
        "def f():\n    return clean(1)\n", encoding="utf-8")
    (ws / "pkg" / "m.py").write_text(
        "def f():\n    return 1\n", encoding="utf-8")
    (ws / "pkg" / "new.py").write_text("x = 1\n", encoding="utf-8")
    task = {"_repo_root": str(base),
            "required_files": ["pkg/m.py", "pkg/new.py"]}
    diff = ta.baseline_diff_for_task(ws, task)
    assert "BASELINE DIFF pkg/m.py" in diff
    assert "-    return clean(1)" in diff
    assert "+    return 1" in diff
    assert "pkg/new.py" not in diff
    assert ta.baseline_diff_for_task(ws, {}) == ""


def test_live_files_truncation_keeps_head_and_tail(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    body = "HEAD = 1\n" + ("# filler\n" * 300) + "TAIL = 2\n"
    (ws / "pkg" / "big.py").write_text(body, encoding="utf-8")
    out = ta.live_files(ws, ["pkg/big.py"], max_chars_each=800)
    assert "HEAD = 1" in out and "TAIL = 2" in out
    assert "truncated; use read/read_range" in out


def test_oracle_relation_api_hint_lists_missing_module_names(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "mod.py").write_text(
        "def present():\n    return 1\n", encoding="utf-8")
    rel = tmp_path / "relations.py"
    rel.write_text(
        "import importlib\n\n"
        "def relation_api():\n"
        '    m = importlib.import_module("pkg.mod")\n'
        "    m.present()\n"
        "    m.missing_fn()\n"
        '    getattr(m, "MISSING_CONST", {}).clear()\n', encoding="utf-8")
    hint = ta.oracle_relation_api_hint(
        ws, {"file": str(rel)},
        {"ok": False, "delta_failures": [{"id": "relation_api"}]})
    assert "pkg.mod" in hint
    assert "MISSING_CONST" in hint and "missing_fn" in hint
    assert "present" not in hint


def test_fix_missing_local_imports_adds_sibling_import(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "registry.py").write_text(
        "def register_source(name, kind):\n    return lambda f: f\n",
        encoding="utf-8")
    (ws / "pkg" / "base.py").write_text("X = 1\n", encoding="utf-8")
    cat = ws / "pkg" / "catalog.py"
    cat.write_text(
        "from .base import X\n\n"
        '@register_source("catalog", "meta")\n'
        "def f():\n    return X\n", encoding="utf-8")
    fixed = ta.fix_missing_local_imports(
        ws, "pkg/catalog.py:3: NameError: name 'register_source' is not defined")
    assert fixed and fixed[0]["name"] == "register_source"
    assert fixed[0]["module"] == "registry"
    src = cat.read_text(encoding="utf-8")
    assert "from .registry import register_source" in src
    # already imported -> no further change
    assert ta.fix_missing_local_imports(
        ws, "pkg/catalog.py:3: NameError: name 'register_source' is not defined") == []


def test_fix_missing_module_exports_reexports_sibling_symbol(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "retry.py").write_text(
        "RETRY_COUNTS = {}\n\ndef retry_counts():\n    return dict(RETRY_COUNTS)\n",
        encoding="utf-8")
    m = ws / "pkg" / "metrics.py"
    m.write_text("def other():\n    return 1\n", encoding="utf-8")
    fixed = ta.fix_missing_module_exports(
        ws, "AttributeError: module 'pkg.metrics' has no attribute 'retry_counts'")
    assert fixed and fixed[0]["name"] == "retry_counts"
    src = m.read_text(encoding="utf-8")
    assert "from .retry import retry_counts" in src
    assert ta.fix_missing_module_exports(
        ws, "AttributeError: module 'pkg.metrics' has no attribute 'retry_counts'") == []


def test_fix_missing_module_exports_handles_oracle_module_api_hint(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "retry.py").write_text(
        "RETRY_COUNTS = {}\n\ndef record_retry(source, n=1):\n"
        "    RETRY_COUNTS[source] = RETRY_COUNTS.get(source, 0) + n\n",
        encoding="utf-8")
    m = ws / "pkg" / "metrics.py"
    m.write_text(
        "def other():\n    from .retry import RETRY_COUNTS\n"
        "    return dict(RETRY_COUNTS)\n",
        encoding="utf-8")
    hint = ("\n\nMODULE API CHECK (define these names at module level in the "
            "workspace file; a name imported only inside a function is not a "
            "module attribute):\n"
            "- pkg.metrics is missing module-level name(s) used by the failing "
            "relation: RETRY_COUNTS\n")
    fixed = ta.fix_missing_module_exports(ws, hint)
    assert fixed and fixed[0]["name"] == "RETRY_COUNTS"
    src = m.read_text(encoding="utf-8")
    assert src.splitlines()[0] == "from .retry import RETRY_COUNTS"
    assert "    from .retry import RETRY_COUNTS\n" in src


def test_fix_decorator_imports_static_adds_sibling_import(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "registry.py").write_text(
        "def register_source(name, kind):\n    return lambda f: f\n",
        encoding="utf-8")
    mod = ws / "pkg" / "adapter.py"
    mod.write_text(
        '@register_source("adapter", "paper")\nclass Adapter:\n    pass\n',
        encoding="utf-8")
    fixed = ta.fix_decorator_imports_static(ws, ["pkg/adapter.py"])
    assert fixed and fixed[0]["name"] == "register_source"
    src = mod.read_text(encoding="utf-8")
    assert "from .registry import register_source" in src


def test_apply_edits_rejects_noop_rewrite(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    p = ws / "pkg" / "m.py"
    src = "def f():\n    return 1\n"
    p.write_text(src, encoding="utf-8")
    applied, rejected = ta.apply_edits(
        ws, [{"path": "pkg/m.py", "symbol": "f", "replace": "def f():\n    return 1\n"}],
        log=False)
    assert applied == [] and rejected
    assert "no-op" in rejected[0]["why"]
    assert p.read_text(encoding="utf-8") == src


def test_oracle_relation_evidence_and_source_point_at_failing_line(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    rel = tmp_path / "relations.py"
    rel.write_text(
        "def relation_bad():\n"
        "    err = None\n"
        "    assert err is not None\n", encoding="utf-8")
    res = oracle.run_relations(tree, rel, py=sys.executable)
    ev = res["relation_bad"]["evidence"]
    assert res["relation_bad"]["status"] == "fail"
    assert "relations.py:3" in ev and "assert err is not None" in ev
    src = ta.oracle_failure_source(
        {"file": str(rel)},
        {"ok": False, "invariant_failures": [
            {"id": "relation_bad", "evidence": ev}]})
    assert ">>    3:     assert err is not None" in src


def test_oracle_failure_source_includes_referenced_helpers(tmp_path):
    rel = tmp_path / "relations.py"
    rel.write_text(
        "class _Fake:\n"
        "    pass\n\n"
        "def _helper(x):\n"
        "    return x + 1\n\n"
        "def relation_bad():\n"
        "    assert _helper(1) == 3\n\n"
        "def relation_unused():\n"
        "    return 1\n", encoding="utf-8")
    src = ta.oracle_failure_source(
        {"file": str(rel)},
        {"ok": False, "invariant_failures": [
            {"id": "relation_bad", "evidence": "relations.py:8: assert _helper(1) == 3 | assertion failed"}]})
    assert "def relation_bad" in src and "def _helper" in src
    assert ">>    8:     assert _helper(1) == 3" in src
    assert "relation_unused" not in src


def test_benchmark_specific_fixers_are_opt_in(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    rel = "pkg/c.py"
    (ws / rel).write_text(
        "class C:\n"
        "    def __init__(self, schema: str = DEFAULT_SCHEMA):\n"
        "        self.schema = schema\n"
        "    def key(self, k):\n"
        "        return self._scoped_key(k)\n", encoding="utf-8")
    # default: no SCHEMA->v1 shortcut and no hardcoded _scoped_key implementation
    assert ta.fix_undefined_default_constants(ws, [rel], {}) == []
    fixes = ta.fix_missing_self_methods(ws, [rel], {})
    assert all(f.get("impl") == "stub" for f in fixes)
    src = (ws / rel).read_text(encoding="utf-8")
    assert "schema_prefix" not in src and 'f"{self.schema}:{key}"' not in src
    assert ta.deterministic_fixers_enabled({}) is False
    assert ta.deterministic_fixers_enabled({"allow_deterministic_fixers": True}) is True


def test_deterministic_fixer_edits_are_journaled_as_deterministic(tmp_path):
    import run_journal as rj
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    rel = "pkg/c.py"
    (ws / rel).write_text(
        "class C:\n"
        "    def __init__(self, schema: str = 'v1'):\n"
        "        self.schema = schema\n"
        "    def key(self, k):\n"
        "        return self._scoped_key(k)\n"
        "    def other(self, x):\n"
        "        return self._helper_missing(x)\n", encoding="utf-8")
    journal = tmp_path / "run.journal.jsonl"
    baseline = tmp_path / "run.baseline"
    rj.reset()
    rj.configure(journal_path=journal, baseline_dir=baseline)
    try:
        rj.start(ws, meta={"task": "t"})
        fixes = ta.fix_missing_self_methods(ws, [rel], {})
        assert {f["impl"] for f in fixes} == {"stub"}
        rj.finish({"ok": True})
    finally:
        rj.reset()
    actions = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    acts = [a for a in actions if a.get("type") == "action"]
    assert acts
    assert all(a.get("actor") == "deterministic" for a in acts)
    reasons = {a.get("reason") for a in acts}
    assert "insert_missing_method_stub" in reasons

def test_gpuq_yield_refuses_while_gpu_process_is_alive(monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        class R:
            returncode = 0
        return R()

    monkeypatch.setenv("GPUQ_JOB_ID", "job-test")
    monkeypatch.setenv("HARNESS_GPU_YIELD", "1")
    monkeypatch.setattr(lt, "_gpuq_exe", lambda: "gpuq.cmd")
    monkeypatch.setattr(lt.subprocess, "run", fake_run)
    lt._GPU_YIELD_STATE.update({"yielded": False, "reason": ""})
    # llama-server still answers: must not yield
    monkeypatch.setattr(lt, "_local_llama_alive", lambda: True)
    assert lt._gpuq_yield_if_idle(None, reason="gates") is False
    assert calls == []
    # runtime still has a live process: must not yield
    monkeypatch.setattr(lt, "_local_llama_alive", lambda: False)
    class RT:
        exec_proc = object()
    assert lt._gpuq_yield_if_idle(RT(), reason="gates") is False
    assert calls == []
    # idle: yield then acquire
    assert lt._gpuq_yield_if_idle(None, reason="gates") is True
    assert calls and calls[-1][-1] == "yield"
    assert lt._GPU_YIELD_STATE["yielded"] is True
    assert lt._gpuq_acquire(reason="repair") is True
    assert calls[-1][0] == "gpuq.cmd" and "acquire" in calls[-1]
    assert lt._GPU_YIELD_STATE["yielded"] is False
    # disabled or outside gpuq: no-op
    monkeypatch.setenv("HARNESS_GPU_YIELD", "0")
    assert lt._gpuq_yield_if_idle(None) is False
    monkeypatch.delenv("GPUQ_JOB_ID", raising=False)
    assert lt._gpuq_yield_if_idle(None) is False
    assert lt._gpuq_acquire() is True

def test_fix_missing_module_exports_reads_importlib_alias_in_test_source(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "retry.py").write_text(
        "RETRY_COUNTS = {}\n\ndef record_retry(source, n=1):\n"
        "    RETRY_COUNTS[source] = RETRY_COUNTS.get(source, 0) + n\n",
        encoding="utf-8")
    m = ws / "pkg" / "metrics.py"
    m.write_text("def other():\n    return 1\n", encoding="utf-8")
    src = (
        "def test_api():\n"
        "    m = importlib.import_module('pkg.metrics')\n"
        "    assert isinstance(getattr(m, 'RETRY_COUNTS', None), dict)\n"
        "    assert callable(getattr(m, 'record_retry', None))\n"
    )
    fixed = ta.fix_missing_module_exports(ws, src)
    names = sorted(f["name"] for f in fixed)
    assert names == ["RETRY_COUNTS", "record_retry"]
    text = m.read_text(encoding="utf-8")
    assert "from .retry import RETRY_COUNTS, record_retry" in text

def test_fix_missing_module_exports_loop_alias_and_type_stubs(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "policy_engine.py").write_text(
        "class Policy:\n    pass\n\n"
        "DEFAULT_POLICY = Policy()\n"
        "SOURCE_POLICIES = {'special': Policy()}\n\n"
        "def policy_for(source):\n"
        "    return SOURCE_POLICIES.get(source, DEFAULT_POLICY)\n\n"
        "def with_policy(fn):\n"
        "    return fn\n",
        encoding="utf-8")
    metrics = ws / "pkg" / "counters.py"
    metrics.write_text("def unrelated():\n    return 1\n", encoding="utf-8")
    tests_dir = ws / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_api.py").write_text(
        "import importlib\n\n"
        "def test_policy_api():\n"
        "    r = importlib.import_module('pkg.policy_engine')\n"
        "    for name in ('Policy', 'DEFAULT_POLICY', 'SOURCE_POLICY', "
        "'policy_for', 'with_policy'):\n"
        "        assert hasattr(r, name), name\n"
        "    assert isinstance(r.SOURCE_POLICY, dict)\n\n"
        "def test_counter_api():\n"
        "    m = importlib.import_module('pkg.counters')\n"
        "    assert isinstance(getattr(m, 'TOTAL_COUNTS', None), dict)\n"
        "    assert callable(getattr(m, 'bump_counter', None))\n"
        "    counts = m.snapshot_counts()\n"
        "    assert isinstance(counts, dict)\n",
        encoding="utf-8")
    # Evidence names the concrete failing test file; the full file must be
    # scanned so every API contract in it is repaired in one pass.
    hint = ("FIRST FAILING TEST: tests/test_api.py::test_policy_api\n"
            "def test_policy_api():\n"
            "    r = importlib.import_module('pkg.policy_engine')\n"
            "    for name in ('Policy', 'DEFAULT_POLICY', 'SOURCE_POLICY', "
            "'policy_for', 'with_policy'):\n"
            "        assert hasattr(r, name), name\n")
    fixed = ta.fix_missing_module_exports(ws, hint)
    by_name = {(f["path"], f["name"]): f for f in fixed}
    assert ("pkg/policy_engine.py", "SOURCE_POLICY") in by_name
    assert by_name[("pkg/policy_engine.py", "SOURCE_POLICY")]["action"] == "alias"
    assert by_name[("pkg/policy_engine.py", "SOURCE_POLICY")]["via"] == "SOURCE_POLICIES"
    assert ("pkg/counters.py", "TOTAL_COUNTS") in by_name
    assert ("pkg/counters.py", "bump_counter") in by_name
    assert ("pkg/counters.py", "snapshot_counts") in by_name
    src = (ws / "pkg" / "policy_engine.py").read_text(encoding="utf-8")
    assert "SOURCE_POLICY = SOURCE_POLICIES" in src
    compile(src, "policy_engine.py", "exec")
    msrc = metrics.read_text(encoding="utf-8")
    assert "TOTAL_COUNTS: dict = {}" in msrc
    assert "def bump_counter(*args, **kwargs):" in msrc
    assert "def snapshot_counts(*args, **kwargs):" in msrc
    compile(msrc, "counters.py", "exec")
    # A second pass is a no-op once the contract is present.
    assert ta.fix_missing_module_exports(ws, hint) == []


def test_fix_undefined_local_references_renames_drifted_symbols(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    target = ws / "pkg" / "handler.py"
    target.write_text(
        "class Policy:\n"
        "    def __init__(self, attempts=3):\n"
        "        self.attempts = attempts\n\n"
        "DEFAULT_POLICY = Policy()\n"
        "SOURCE_POLICIES = {'special': Policy(attempts=5)}\n\n"
        "def policy_for(source):\n"
        "    return SOURCE_POLICY.get(source, DEFAULT_POLICY)\n\n"
        "def with_policy(fn):\n"
        "    return policy_for_policy('x')\n",
        encoding="utf-8")
    pf = ta.ast_contract_preflight(ws, None, applied=["pkg/handler.py"])
    errs = "\n".join(pf["errors"])
    assert "SOURCE_POLICY" in errs and "policy_for_policy" in errs
    fixed = ta.apply_preflight_import_fixes(ws, pf["errors"], phase=1)
    renamed = {(f["name"], f["to"]) for f in fixed
               if f.get("kind") == "local_reference"}
    assert ("SOURCE_POLICY", "SOURCE_POLICIES") in renamed
    assert ("policy_for_policy", "policy_for") in renamed
    src = target.read_text(encoding="utf-8")
    assert "SOURCE_POLICY." not in src
    assert "policy_for_policy" not in src
    compile(src, "handler.py", "exec")
    assert ta.ast_contract_preflight(ws, None, applied=["pkg/handler.py"])["ok"] is True
    # idempotent
    assert ta.apply_preflight_import_fixes(ws, pf["errors"], phase=1) == []


def test_fix_undefined_local_references_ignores_unrelated_shared_prefix(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    target = ws / "pkg" / "handler.py"
    target.write_text(
        "SOURCE_REGISTRY = {}\n\n"
        "def lookup():\n    return SOURCE_URL.get('x')\n",
        encoding="utf-8")
    pf = ta.ast_contract_preflight(ws, None, applied=["pkg/handler.py"])
    assert any("SOURCE_URL" in e for e in pf["errors"])
    fixed = ta.apply_preflight_import_fixes(ws, pf["errors"], phase=1)
    assert not [f for f in fixed if f.get("kind") == "local_reference"]
    assert "SOURCE_URL.get" in target.read_text(encoding="utf-8")


def test_fix_undefined_local_references_skips_ambiguous_candidates(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    target = ws / "pkg" / "ambig.py"
    target.write_text(
        "SOURCE_ONE = 1\n"
        "SOURCE_TWO = 2\n\n"
        "def f():\n    return SOURCE.get('x')\n",
        encoding="utf-8")
    pf = ta.ast_contract_preflight(ws, None, applied=["pkg/ambig.py"])
    assert any("SOURCE" in e for e in pf["errors"])
    fixed = ta.apply_preflight_import_fixes(ws, pf["errors"], phase=1)
    assert not [f for f in fixed if f.get("kind") == "local_reference"]
    assert "SOURCE.get" in target.read_text(encoding="utf-8")


def test_fix_missing_module_exports_callable_contract_never_aliased_to_dict(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    p = ws / "pkg" / "metrics.py"
    p.write_text("EVENT_COUNTS: dict = {}\n\ndef unrelated():\n    return 1\n",
                 encoding="utf-8")
    src = (
        "def test_counter_api():\n"
        "    m = importlib.import_module('pkg.metrics')\n"
        "    assert isinstance(getattr(m, 'EVENT_COUNTS', None), dict)\n"
        "    assert callable(getattr(m, 'event_counts', None))\n"
        "    counts = m.event_counts()\n"
        "    assert isinstance(counts, dict)\n"
    )
    fixed = ta.fix_missing_module_exports(ws, src)
    by_name = {f["name"]: f for f in fixed}
    assert by_name["event_counts"]["action"] == "synth_callable_dict"
    text = p.read_text(encoding="utf-8")
    assert "event_counts = EVENT_COUNTS" not in text
    assert "def event_counts(*args, **kwargs):\n    return {}" in text
    compile(text, "metrics.py", "exec")
    assert ta.fix_missing_module_exports(ws, src) == []


def test_converge_gate_deterministic_fixes_runs_until_green(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    gate_results = [
        {"exit": 1, "tail": ["second failure"]},
        {"exit": 0, "tail": ["ok"]},
    ]
    fixes = [
        [{"path": "pkg/a.py", "name": "A", "action": "alias"}],
        [{"path": "pkg/a.py", "name": "B", "action": "synth_dict"}],
    ]
    monkeypatch.setattr(
        ta, "apply_gate_deterministic_fixes",
        lambda *a, **k: fixes.pop(0) if fixes else [])
    gate_calls = []

    def gate(_ws):
        gate_calls.append(1)
        return gate_results.pop(0)

    all_fixed, g = ta.converge_gate_deterministic_fixes(
        ws, {"exit": 1, "tail": ["first failure"]}, gate, phase=1)
    assert [f["name"] for f in all_fixed] == ["A", "B"]
    assert g["exit"] == 0
    assert len(gate_calls) == 2
    # already-green gate is a no-op
    assert ta.converge_gate_deterministic_fixes(ws, {"exit": 0}, gate) == ([], {"exit": 0})
    # diagnostics and authored provenance mark synthesized stubs distinctly,
    # keyed on workspace fingerprint + fixer signature
    sink: list[dict] = []
    diag: dict = {}
    monkeypatch.setattr(
        ta, "apply_gate_deterministic_fixes",
        lambda *a, **k: [{"path": "pkg/a.py", "name": "event_counts",
                          "action": "synth_callable_dict",
                          "kind": "stub_callable_dict"}])
    all_fixed2, g2 = ta.converge_gate_deterministic_fixes(
        ws, {"exit": 1, "tail": ["fail"]},
        lambda _ws: {"exit": 0, "tail": ["ok"]}, phase=2,
        authored_sink=sink, diagnostics=diag)
    assert all_fixed2 and g2["exit"] == 0
    assert sink and sink[0]["kind"] == "contract_stub"
    assert sink[0]["name"] == "event_counts" and sink[0]["phase"] == 2
    assert diag["rounds"] == 1 and diag["stop_reason"] == "gate_green"


def test_converge_gate_deterministic_fixes_bounded_rounds(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    counter = {"n": 0}

    def fake_fix(*a, **k):
        counter["n"] += 1
        return [{"path": "pkg/a.py", "name": f"N{counter['n']}", "action": "x"}]

    monkeypatch.setattr(ta, "apply_gate_deterministic_fixes", fake_fix)
    gate_calls = []

    def gate(_ws):
        gate_calls.append(1)
        return {"exit": 1, "tail": [f"fail {len(gate_calls)}"]}

    all_fixed, g = ta.converge_gate_deterministic_fixes(
        ws, {"exit": 1}, gate, phase=1, max_rounds=2)
    assert len(all_fixed) == 2 and g["exit"] == 1
    assert len(gate_calls) == 2
    # no fixer change => no gate rerun
    monkeypatch.setattr(ta, "apply_gate_deterministic_fixes", lambda *a, **k: [])
    calls2 = []
    all_fixed2, g2 = ta.converge_gate_deterministic_fixes(
        ws, {"exit": 1}, lambda w: calls2.append(1) or {"exit": 0}, phase=1)
    assert all_fixed2 == [] and g2["exit"] == 1 and calls2 == []


def test_converge_gate_same_action_shape_progresses_on_new_fingerprint(
        tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    fingerprints = iter(["fp1", "fp2", "fp3"])
    monkeypatch.setattr(ta, "_converge_workspace_fingerprint",
                        lambda _ws: next(fingerprints, "fp-last"))
    monkeypatch.setattr(
        ta, "apply_gate_deterministic_fixes",
        lambda *a, **k: [{"path": "pkg/a.py", "name": "A", "action": "alias"}])
    gates = [{"exit": 1}, {"exit": 1}, {"exit": 0}]
    diag: dict = {}
    all_fixed, g = ta.converge_gate_deterministic_fixes(
        ws, {"exit": 1}, lambda _w: gates.pop(0), phase=1,
        diagnostics=diag)
    assert len(all_fixed) == 3 and g["exit"] == 0
    assert diag["rounds"] == 3 and diag["stop_reason"] == "gate_green"


def test_converge_gate_duplicate_no_progress_stops_early(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(ta, "_converge_workspace_fingerprint", lambda _ws: "same")
    calls = {"n": 0}

    def same_fix(*a, **k):
        calls["n"] += 1
        return [{"path": "pkg/a.py", "name": "A", "action": "alias"}]

    monkeypatch.setattr(ta, "apply_gate_deterministic_fixes", same_fix)
    gate_calls = []
    diag: dict = {}
    all_fixed, g = ta.converge_gate_deterministic_fixes(
        ws, {"exit": 1}, lambda _w: gate_calls.append(1) or {"exit": 1},
        phase=1, diagnostics=diag)
    assert all_fixed == [{"path": "pkg/a.py", "name": "A", "action": "alias"}]
    assert len(gate_calls) == 1 and g["exit"] == 1
    assert calls["n"] == 2 and diag["stop_reason"] == "duplicate_no_progress"


def test_first_json_object_scanner_skips_template_and_stops_on_real_edit():
    sc = ta._FirstJsonObjectScanner()
    tmpl = ('\n  "edits": [{"path": "src/module.py", "symbol": "ClassName.method", '
            '"replace": "def method(self): ..."}]}')
    assert sc.feed(tmpl) is True
    assert sc.found and sc.found_template and sc.found_obj is not None
    sc = ta._FirstJsonObjectScanner()
    real = '\n  "edits": [{"path": "pkg/a.py", "find": "x", "replace": "y"}]}'
    assert sc.feed(real) is True
    assert sc.found and not sc.found_template
    assert sc.found_obj["edits"][0]["path"] == "pkg/a.py"
    sc2 = ta._FirstJsonObjectScanner()
    assert sc2.feed('\n  "read": ["pkg/a.py"]}') is True
    sc3 = ta._FirstJsonObjectScanner()
    assert sc3.feed('\n  "unknowns": ["q1"]}') is True


def test_chat_with_reads_native_template_uses_chat_completions(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    calls = []

    def fake_http(port, path, body, timeout, cancel=None):
        calls.append((path, body))
        if len(calls) == 1:
            content = '{"read": ["mod.py"]}'
        else:
            content = '{"edits": [{"path": "mod.py", "find": "return 1", "replace": "return 2"}]}'
        return {"choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "timings": {"prompt_n": 10, "predicted_n": 5}}

    monkeypatch.setattr(ta, "_http_json", fake_http)
    monkeypatch.delenv("HARNESS_EXECUTOR_CHAT_TEMPLATE", raising=False)
    reply = ta.chat_with_reads(ws, 9, "system prompt", "user msg", 100, rounds=1)
    assert len(calls) == 2
    assert calls[0][0] == "/v1/chat/completions"
    assert calls[0][1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert calls[0][1]["messages"][0] == {"role": "system", "content": "system prompt"}
    assert calls[0][1]["messages"][1] == {"role": "user", "content": "user msg"}
    assert calls[1][1]["messages"][2]["role"] == "assistant"
    assert "TOOL RESULT:" in calls[1][1]["messages"][3]["content"]
    assert "return 2" in reply["content"]


def test_post_streaming_aborts_at_first_usable_json(monkeypatch):
    lines = [
        b'data: {"content":"\\n  \\"edits\\": [{\\"path\\": \\"pkg/a.py\\", \\"find\\": \\"x\\", \\"replace\\": \\"y\\"}]}"}\n',
        b'data: {"content":"\\n\\n{\\"edits\\":[{\\"path\\":\\"pkg/a.py\\"}]}"}\n',
        b'data: [DONE]\n',
    ]
    state = {"read": 0, "closed": False}

    class FakeResp:
        def readline(self):
            if state["read"] >= len(lines):
                return b""
            line = lines[state["read"]]
            state["read"] += 1
            return line

        def close(self):
            state["closed"] = True

    def fake_urlopen(req, timeout=60):
        body = json.loads(req.data.decode())
        assert body["stream"] is True
        return FakeResp()

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.delenv("HARNESS_STOP_AT_JSON", raising=False)
    out = ta._post(8091, "sys\n\nuser\n\n{", 100)
    assert out["early_stop_at_json"] is True
    assert out["content"].startswith('{')
    assert "pkg/a.py" in out["content"] and out["content"].count('"edits"') == 1
    assert state["read"] == 1 and state["closed"] is True


def test_whole_file_edit_size_guard(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    p = ws / "pkg" / "a.py"
    p.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv("HARNESS_WHOLE_FILE_MAX_CHARS", "40")
    applied, rejected = ta.apply_edits(
        ws, [{"path": "pkg/a.py", "whole_file": True,
              "content": "x = 2\n" * 20}], log=False)
    assert not applied and rejected and "whole_file content too large" in rejected[0]["why"]
    monkeypatch.setenv("HARNESS_WHOLE_FILE_MAX_CHARS", "0")
    applied2, rejected2 = ta.apply_edits(
        ws, [{"path": "pkg/a.py", "whole_file": True,
              "content": "x = 2\n" * 20}], log=False)
    assert applied2 and not rejected2

def test_run_journal_records_and_replays_verified_hashes(tmp_path):
    import run_journal as rj
    import replay_journal as rp
    import agent_log as alog
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    journal = tmp_path / "run.journal.jsonl"
    baseline = tmp_path / "run.baseline"
    rj.reset()
    rj.configure(journal_path=journal, baseline_dir=baseline)
    try:
        started = rj.start(ws, meta={"task": "t"})
        assert started and started["baseline_snapshot"] == str(baseline)
        alog.log_model("executor", "Phase 1 edits", '{"edits": []}', timings={"predicted_n": 1})
        applied, rejected = ta.apply_edits(
            ws, [{"path": "pkg/a.py", "find": "x = 1", "replace": "x = 2"}], log=False)
        assert applied and not rejected
        (ws / "pkg" / "new.py").write_text("y = 3\n", encoding="utf-8")
        # record after the write above (journal only hashes on-disk state)
        rj.record_file_action(ws, ["pkg/new.py"], actor="deterministic",
                              reason="test_create")
        rj.finish({"ok": True})
    finally:
        rj.reset()
    lines = [json.loads(x) for x in journal.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert lines[0]["type"] == "run_start" and lines[0]["baseline_snapshot_verified"] is True
    assert any(x["type"] == "model_state" for x in lines)
    assert any(x["type"] == "action" for x in lines)
    assert lines[-1]["type"] == "run_end"
    out = tmp_path / "replay"
    res = rp.replay(journal, out_dir=out)
    assert res["ok"] and res["baseline_ok"] and res["final_manifest_ok"], res
    assert (out / "pkg" / "a.py").read_text(encoding="utf-8") == "x = 2\n"
    # tampered baseline must fail verification
    bad_base = tmp_path / "bad_base"
    import shutil
    shutil.copytree(baseline, bad_base)
    (bad_base / "pkg" / "a.py").write_text("x = 99\n", encoding="utf-8")
    bad = rp.replay(journal, baseline=bad_base, out_dir=tmp_path / "replay_bad")
    assert not bad["ok"] and bad.get("baseline_ok") is False
    # replay to before first action and apply an alternate edit
    actions = [x for x in lines if x.get("type") == "action"]
    first_seq = int(actions[0]["seq"])
    alt_edits = tmp_path / "alt.json"
    alt_edits.write_text(json.dumps([{"path": "pkg/a.py", "find": "x = 1",
                                      "replace": "x = 42"}]), encoding="utf-8")
    alt = rp.replay(journal, out_dir=tmp_path / "replay_alt",
                    stop_before=first_seq, apply_edits_file=alt_edits)
    assert alt["ok"] and alt["alternate"] and alt["alternate"]["applied"]
    assert (tmp_path / "replay_alt" / "pkg" / "a.py").read_text(encoding="utf-8") == "x = 42\n"


def test_ast_preflight_reports_undefined_runtime_names(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "a.py").write_text(
        "def f(raw):\n    return json.loads(raw)\n", encoding="utf-8")
    pf = ta.ast_contract_preflight(ws, None, applied=["pkg/a.py"])
    assert pf["ok"] is False
    errs = "\n".join(pf["errors"])
    assert "undefined name(s) json referenced at runtime" in errs
    # builtins are allowed; star imports are skipped because names are unknown
    (ws / "pkg" / "b.py").write_text(
        "def f(x):\n    return len(x) + int(x)\n", encoding="utf-8")
    assert ta.ast_contract_preflight(ws, None, applied=["pkg/b.py"])["ok"] is True
    (ws / "pkg" / "c.py").write_text(
        "from os import *\ndef f():\n    return environ\n", encoding="utf-8")
    assert ta.ast_contract_preflight(ws, None, applied=["pkg/c.py"])["ok"] is True
    (ws / "pkg" / "a.py").write_text(
        "import json\ndef f(raw):\n    return json.loads(raw)\n", encoding="utf-8")
    assert ta.ast_contract_preflight(ws, None, applied=["pkg/a.py"])["ok"] is True


def test_fix_missing_local_imports_adds_sibling_and_stdlib_from_preflight(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "models.py").write_text(
        "def normalize_tag(tag):\n    return str(tag).strip().lower()\n",
        encoding="utf-8")
    target = ws / "pkg" / "transactions.py"
    target.write_text(
        "from .models import normalize_tags\n\n"
        "def f(raw):\n    return json.loads(raw), normalize_tag(raw)\n",
        encoding="utf-8")
    pf = ta.ast_contract_preflight(ws, None, applied=["pkg/transactions.py"])
    errs = "\n".join(pf["errors"])
    assert "json" in errs and "normalize_tag" in errs
    fixed = ta.apply_preflight_import_fixes(ws, pf["errors"], phase=1)
    kinds = {(f["name"], f["kind"]) for f in fixed}
    assert ("json", "stdlib") in kinds
    assert ("normalize_tag", "sibling") in kinds
    src = target.read_text(encoding="utf-8")
    assert "import json" in src
    assert "normalize_tag" in src.splitlines()[0]
    assert ta.ast_contract_preflight(ws, None, applied=["pkg/transactions.py"])["ok"] is True


def test_gate_deterministic_fixes_and_api_hints(tmp_path):
    import agent_log as alog
    import run_journal as rj
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    target = ws / "pkg" / "a.py"
    target.write_text("def f(raw):\n    return json.loads(raw)\n", encoding="utf-8")
    (ws / "pkg" / "repository.py").write_text(
        "class Repo:\n    def list(self):\n        pass\n"
        "    def update(self, item):\n        pass\n", encoding="utf-8")
    journal = tmp_path / "run.journal.jsonl"
    rj.reset()
    rj.configure(journal_path=journal, baseline_dir=tmp_path / "base")
    alog.configure(tmp_path / "log")
    try:
        rj.start(ws, meta={"task": "t"})
        fixed = ta.apply_gate_deterministic_fixes(
            ws, {"exit": 1, "tail": ["E NameError: name 'json' is not defined",
                                     "pkg/a.py:2: NameError"]}, phase=1)
        assert fixed and fixed[0]["kind"] == "stdlib"
        assert "import json" in target.read_text(encoding="utf-8")
        rj.finish({"ok": True})
    finally:
        rj.reset()
    acts = [json.loads(x) for x in journal.read_text(encoding="utf-8").splitlines()
            if x.strip()]
    action_rows = [a for a in acts if a.get("type") == "action"]
    assert any(a.get("actor") == "deterministic"
               and a.get("reason") == "fix_missing_local_imports" for a in action_rows)
    hints = ta.existing_api_hints(ws, {"files": ["pkg/a.py"]})
    assert "EXISTING API" in hints and "Repo" in hints and "list()" in hints
    prefix = ta.repair_prompt_prefix("BASE", "DIRS", "CONTRACT", "LIVE",
                                     "normal", api_hints=hints)
    assert hints in prefix and prefix.index(hints) < prefix.index("REPAIR STRATEGY:")


def test_ast_preflight_lost_symbols_static_types_and_compile_signature(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    old = ("def keep():\n    return 1\n\n"
           "def run_research():\n    return 2\n")
    (ws / "pkg" / "pipeline.py").write_text("def keep():\n    return 1\n", encoding="utf-8")
    pf = ta.ast_contract_preflight(
        ws, None, applied=["pkg/pipeline.py"],
        before_sources={"pkg/pipeline.py": old})
    assert pf["ok"] is False
    assert any("lost existing symbol(s) run_research" in e for e in pf["errors"])
    assert pf["lost_symbols"] == [{"path": "pkg/pipeline.py", "lost": ["run_research"]}]
    # static container type check catches tuple - set from an annotated sibling
    (ws / "pkg" / "models.py").write_text(
        "def normalize_tags(tags) -> tuple[str, ...]:\n    return tuple(tags)\n",
        encoding="utf-8")
    (ws / "pkg" / "tx.py").write_text(
        "from .models import normalize_tags\n\n"
        "def rename(tags, old):\n"
        "    tags = normalize_tags(tags)\n"
        "    return tuple(sorted(tags - {old}))\n", encoding="utf-8")
    pf2 = ta.ast_contract_preflight(ws, None, applied=["pkg/tx.py"])
    assert pf2["ok"] is False
    assert any("static type error" in e and "tuple" in e and "set" in e
               for e in pf2["errors"])
    (ws / "pkg" / "tx.py").write_text(
        "from .models import normalize_tags\n\n"
        "def rename(tags, old):\n"
        "    tags = normalize_tags(tags)\n"
        "    return tuple(sorted([t for t in tags if t != old]))\n",
        encoding="utf-8")
    assert ta.ast_contract_preflight(ws, None, applied=["pkg/tx.py"])["ok"] is True
    # compile-time rejection reasons are recognized by the diagnostic signature
    sig = ta.runtime_error_signature("ledger/transactions.py: syntax: unexpected indent")
    assert sig and "syntax" in sig.lower()
    assert ta.runtime_error_signature("E SyntaxError: invalid syntax") is not None


def test_mypy_and_typed_preflight_checks(tmp_path, monkeypatch):
    if not (ta.MYPY_LIBS / "mypy").exists():
        pytest.skip("bundled mypy libs not installed")
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "models.py").write_text(
        "def normalize_tags(tags) -> tuple[str, ...]:\n    return tuple(tags)\n",
        encoding="utf-8")
    old = (
        "from .models import normalize_tags\n\n"
        "def rename(tags: list[str], old: str) -> list[str]:\n"
        "    return [t for t in tags if t != old]\n")
    (ws / "pkg" / "tx.py").write_text(
        "from .models import normalize_tags\n\n"
        "def rename(tags: list[str], old: str) -> tuple[str, ...]:\n"
        "    tags = normalize_tags(tags)\n"
        "    return tuple(sorted(tags - {old}))\n"
        "def helper(x):\n"
        "    return x\n", encoding="utf-8")
    monkeypatch.setenv("HARNESS_TYPECHECK", "mypy")
    monkeypatch.setenv("HARNESS_REQUIRE_TYPED", "1")
    pf = ta.ast_contract_preflight(
        ws, None, applied=["pkg/tx.py"],
        before_sources={"pkg/tx.py": old})
    assert pf["ok"] is False
    assert any("mypy line" in e and "operator" in e for e in pf["mypy_errors"])
    assert any("untyped new/changed function helper" in e for e in pf["errors"])
    assert not any("rename" in e for e in pf["untyped_defs"])


def test_runtime_error_signature_and_explain_error_origin(tmp_path, monkeypatch):
    import agent_log as alog
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "a.py").write_text(
        "def f(tags):\n    return tuple(sorted((tags - {'x'})))\n", encoding="utf-8")
    sig = ta.runtime_error_signature(
        "E TypeError: unsupported operand type(s) for -: 'tuple' and 'set'")
    assert sig and sig.startswith("TypeError:")
    seen = {}

    def fake_chat_with_reads(ws_arg, port, system, msg, n_predict, rounds=2,
                             draft_n=None, **kw):
        seen["system"] = system
        seen["msg"] = msg
        seen["final_instruction"] = kw.get("final_instruction")
        return {"content": json.dumps({
            "error_type": "TypeError",
            "origin": "pkg/a.py:2",
            "cause": "tags is a tuple, set subtraction needs a set",
            "operand_types": "tuple, set",
            "minimal_fix": "convert tags to set first",
        }), "timings": {"prompt_n": 10, "predicted_n": 20}}

    monkeypatch.setattr(ta, "chat_with_reads", fake_chat_with_reads)
    alog.configure(tmp_path / "log")
    out = ta.explain_error_origin(
        ws, 8091, {"id": 1}, {"exit": 1, "tail": ["E TypeError: x"]},
        "FAILURE: TypeError", "CURRENT", slot=0,
        api_hints="EXISTING API:\n- pkg/a.py: f(tags)")
    assert out["parsed"] is True
    assert out["error_type"] == "TypeError"
    assert out["minimal_fix"] == "convert tags to set first"
    assert "diagnosing a failing test" in seen["system"]
    assert "Explain the error origin" in seen["msg"]
    assert seen["final_instruction"]
    log = tmp_path / "log.agent_log.jsonl"
    assert log.exists()
    assert "error origin explanation" in log.read_text(encoding="utf-8").lower()

