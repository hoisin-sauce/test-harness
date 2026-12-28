"""Regression tests for the Phase 0-4 harness refactor.

Covers central configuration/context, dynamic repository roots, contract
repair package registry/legacy API, and extracted editing module facades.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import harness
from harness.config import HarnessConfig, default_harness_root
from harness.context import CancelToken, PhaseContext, RunContext, RunState

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent


def test_config_defaults_and_dynamic_root(monkeypatch):
    for key in list(os.environ):
        if key.startswith("HARNESS_"):
            monkeypatch.delenv(key, raising=False)
    cfg = HarnessConfig.from_env()
    assert default_harness_root() == ROOT
    assert cfg.paths.root == ROOT
    assert cfg.paths.tasks_dir == ROOT / "buildchain" / "longscope"
    assert cfg.server.exec_port == 8091
    assert cfg.server.plan_port == 8092
    assert cfg.execution.repair_attempts == 4
    assert cfg.execution.repair_prefetch == "fork"
    assert cfg.execution.self_review is False
    assert cfg.execution.typecheck == "fast"
    assert cfg.execution.deterministic_fixers is False
    assert cfg.execution.deadline_ts is None


def test_config_parses_env_and_compatibility_semantics(monkeypatch):
    monkeypatch.setenv("HARNESS_REPAIR_ATTEMPTS", "7")
    monkeypatch.setenv("HARNESS_SELF_REVIEW", "1")
    monkeypatch.setenv("HARNESS_REPAIR_PREFETCH", "off")
    monkeypatch.setenv("HARNESS_NEXT_PHASE_PREFETCH", "1")
    monkeypatch.setenv("HARNESS_TYPECHECK", "invalid-mode")
    monkeypatch.setenv("HARNESS_DEADLINE_TS", "1234.5")
    _root_env = "HARNESS_" + "ROOT"
    monkeypatch.setenv(_root_env, str(ROOT))
    cfg = HarnessConfig.from_env()
    assert cfg.execution.repair_attempts == 7
    assert cfg.execution.self_review is True
    assert cfg.execution.repair_prefetch == "off"
    assert cfg.execution.next_phase_prefetch is True
    assert cfg.execution.typecheck == "fast"
    assert cfg.execution.deadline_ts == 1234.5
    assert cfg.paths.root == ROOT.resolve()

    # legacy next-phase alias applies only when primary flag is unset/default
    monkeypatch.delenv("HARNESS_REPAIR_PREFETCH", raising=False)
    monkeypatch.setenv("HARNESS_NEXT_PHASE_PREFETCH", "1")
    assert HarnessConfig.from_env().execution.repair_prefetch == "next_phase"

    # invalid/negative deadline is disabled, matching legacy deadline_ts()
    monkeypatch.setenv("HARNESS_DEADLINE_TS", "-5")
    assert HarnessConfig.from_env().execution.deadline_ts is None


def test_twoagent_legacy_env_helpers_use_config(monkeypatch):
    import longscope_twoagent as ta
    monkeypatch.setenv("HARNESS_REPAIR_ATTEMPTS", "6")
    monkeypatch.setenv("HARNESS_SELF_REVIEW", "yes")
    monkeypatch.setenv("HARNESS_REPAIR_PREFETCH", "next")
    monkeypatch.setenv("HARNESS_FAIL_FAST_PHASE", "1")
    monkeypatch.setenv("HARNESS_TYPECHECK", "mypy")
    monkeypatch.setenv("HARNESS_REQUIRE_TYPED", "true")
    monkeypatch.setenv("HARNESS_ERROR_ORIGIN_TURN", "on")
    monkeypatch.setenv("HARNESS_ERROR_ORIGIN_MAX", "5")
    assert ta.repair_max_attempts() == 6
    assert ta.self_review_enabled() is True
    assert ta.prefetch_mode() == "next_phase"
    assert ta.fail_fast_phase_enabled() is True
    assert ta.typecheck_mode() == "mypy"
    assert ta.require_typed_enabled() is True
    assert ta.error_origin_turn_enabled() is True
    assert ta.error_origin_max_per_phase() == 5
    assert ta.deadline_passed() is False


def test_harness_package_lives_at_repo_root_and_direct_entrypoints_bootstrap():
    assert (ROOT / "harness" / "__init__.py").is_file()
    assert (ROOT / "harness" / "config.py").is_file()
    assert not (TOOLS / "harness").exists()
    assert default_harness_root() == ROOT
    for script in (TOOLS / "longscope_task.py",
                   ROOT / "harness" / "runner" / "task_lint.py"):
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=str(ROOT.parent), capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, f"{script}: {proc.stderr}"


def test_core_roots_are_dynamic_and_not_hardcoded():
    import longscope_task as lt
    import longscope_twoagent as ta
    import oracle

    assert ta.ROOT == default_harness_root() == ROOT
    assert lt.ROOT == default_harness_root() == ROOT
    assert oracle.ROOT == default_harness_root() == ROOT
    for rel in ("longscope_twoagent.py", "longscope_task.py", "oracle.py"):
        text = (TOOLS / rel).read_text(encoding="utf-8")
        assert "Z:\\ivy-harness" not in text, rel


def test_run_context_cancel_and_deadline():
    cfg = HarnessConfig.from_env({"HARNESS_DEADLINE_TS": "1"})
    ctx = RunContext.create(ROOT, {"phases": [{"id": 1}]}, "/tmp/log.md",
                            config=cfg)
    assert isinstance(ctx.state, RunState)
    assert ctx.state.phases == [{"id": 1}]
    assert ctx.deadline_passed(now=2.0) is True
    assert ctx.deadline_passed(now=0.5) is False
    tok = CancelToken()
    hits = []
    tok.on_cancel(lambda: hits.append("cancelled"))
    assert tok.cancel() is True
    assert tok.cancel() is False
    assert tok.cancelled() is True and tok.is_cancelled() is True
    assert hits == ["cancelled"]
    assert tok.wait(0.01) is True
    tok.reset()
    assert tok.cancelled() is False
    pc = PhaseContext(phase_id=2, phase_paths=["a.py"])
    assert pc.phase_id == 2 and pc.phase_paths == ["a.py"]
    # top-level package exports stay available
    assert harness.RunContext is RunContext


def test_contract_repair_package_registry_and_legacy_api():
    import contract_repair as cr
    from contract_repair import registry

    names = set(cr.fixer_names())
    assert len(cr.FIXERS) == 19
    assert len(names) == 19
    assert {
        "fix_visible_contract", "fix_counter_recording",
        "fix_reused_cursor_fetch",
        "fix_self_attribute_and_row_key_typos",
        "fix_unknown_self_mapping_attribute",
        "fix_annotated_object_attribute_typos",
        "fix_method_keyword_argument_names",
        "fix_missing_method_call_names",
        "fix_function_local_undefined_references",
        "fix_tuple_dataclass_replace_fields",
        "fix_container_membership_branch_key",
        "fix_object_container_delegation",
        "fix_return_accumulator_typo",
        "fix_identity_comprehension_flattening",
        "fix_loop_guard_iterable_bug",
        "fix_index_helper_record_sync",
        "fix_nonpositive_id_validation",
        "fix_prefix_rewrite_uses_old_prefix",
        "fix_prefix_rewrite_missing_separator",
    } <= names
    assert "fix_sqlite_cache_contract" not in names
    for spec in cr.iter_fixers():
        assert isinstance(spec, registry.FixerSpec)
        assert callable(spec.fn)
        assert spec.group in {"api", "retry", "storage", "names",
                              "containers", "patterns"}
        assert cr.get_fixer(spec.id) is spec
        # legacy exports are the same callable objects
        assert getattr(cr, spec.id) is spec.fn
    assert cr.get_fixer("missing_fixer") is None
    applied = cr.phase_applied_fixers()
    assert [s.id for s in applied] == [
        "fix_tuple_dataclass_replace_fields",
        "fix_container_membership_branch_key",
        "fix_identity_comprehension_flattening",
        "fix_return_accumulator_typo",
        "fix_method_keyword_argument_names",
        "fix_missing_method_call_names",
        "fix_annotated_object_attribute_typos",
    ]
    assert all(s.metadata.get("attempt_key") and s.metadata.get("log_label")
               for s in applied)
    aggressive = cr.phase_applied_fixers(aggressive=True)
    assert {s.id for s in aggressive} - {s.id for s in applied} == {
        "fix_object_container_delegation",
        "fix_nonpositive_id_validation",
        "fix_index_helper_record_sync",
        "fix_loop_guard_iterable_bug",
        "fix_prefix_rewrite_missing_separator",
        "fix_prefix_rewrite_uses_old_prefix",
    }
    assert cr.run_named_fixers(ROOT, ["missing_fixer"], context={}) == []


def test_editing_extraction_preserves_legacy_facades(tmp_path):
    import longscope_twoagent as ta
    from harness import editing

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "pkg").mkdir()
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "m.py").write_text("def f(x):\n    return x + 1\n",
                                     encoding="utf-8")
    ckpt = ta.snapshot_workspace_checkpoint(ws, "t")
    (ws / "pkg" / "m.py").write_text("def f(x):\n    return x + 2\n",
                                     encoding="utf-8")
    res = ta.restore_workspace_checkpoint(ws, ckpt)
    assert res.get("ok") is True
    assert "return x + 1" in (ws / "pkg" / "m.py").read_text(encoding="utf-8")
    ta.cleanup_workspace_checkpoint(ckpt)
    # wrappers delegate to the extracted module implementation
    assert ta.snapshot_workspace_checkpoint is not editing.snapshot_workspace_checkpoint
    problems, _warnings = ta.doc_audit("def f(a):\n    pass\n",
                                       "def f(a, b):\n    pass\n")
    assert problems == []
    assert ta._strip_dot_slash("./a/b.py") == "a/b.py"


def test_phase8_design_and_gui_packages_and_headless_controller():
    import design
    import gui_config as gc
    from harness.design import stage as design_stage
    from harness.gui import config as gui_cfg
    from harness.gui import controller

    assert design.norm_kind("White_Box") == "white"
    assert design_stage.norm_oracle("metamorphic") == "relation"
    assert gc.default_config().get("HARNESS_EXEC_PORT") in (8091, "8091")
    assert gui_cfg.available_tasks()  # linter/task tree is readable via facade
    plan = controller.build_launch_plan({})
    assert plan["args"] and plan["command"] and plan["preview"]
    assert "HARNESS" in " ".join(plan["env"]) or plan["env"]
    assert controller.summarize_result(ROOT / "missing-result.json") is None
    assert controller.answers_for_questions(
        [{"id": "q1", "text": "why?", "why": "w"}])["clarifications"][0]["id"] == "q1"


def test_gui_controller_headless_services_and_thin_ui(tmp_path, monkeypatch):
    from harness.gui import controller

    # thin UI facade + Qt widgets module split
    gui_src = (TOOLS / "harness_gui.py").read_text(encoding="utf-8")
    assert len(gui_src.splitlines()) < 100
    assert "harness.gui.widgets" in gui_src
    assert (ROOT / "harness" / "gui" / "widgets.py").is_file()

    assert "Starting run" in controller.live_status_for_event({
        "event": "run_start", "task": "ls1", "mode": "agent",
        "protocol": "two-agent", "planner": "model"})
    line = controller.event_feed_line({
        "event": "run_end", "outcome": "success_verified", "ok": True,
        "elapsed_s": 1.2}, ts="12:00:00")
    assert line and line.startswith("[12:00:00] RUN END")

    entries = [
        {"seq": 1, "role": "planner", "kind": "thought",
         "title": "plan", "text": "draft phases", "data": {"n": 3}},
        {"seq": 2, "role": "executor", "kind": "action",
         "title": "edit", "text": "applied patch", "data": {"path": "a.py"}},
    ]
    assert [e["seq"] for e in controller.filter_agent_log_entries(entries)] == [1, 2]
    assert [e["seq"] for e in controller.filter_agent_log_entries(
        entries, query="PATCH", role="executor", kind="action")] == [2]
    assert controller.filter_agent_log_entries(entries, query="missing") == []

    html_text = controller.diff_html("--- a\n+++ b\n@@ -1 +1 @@\n-x\n+y <z>")
    assert "#b5f4c0" in html_text and "&lt;z&gt;" in html_text
    summary = {
        "outcome": "success_verified", "ok": True, "elapsed_s": 2,
        "reasons": ["ok"], "task": "t", "mode": "agent",
        "protocol": "two-agent", "phases": [],
        "mutation": {"killed": 1, "total": 1, "survived": [],
                     "uncovered": []}, "questions": [],
    }
    text = controller.format_result_text(summary)
    assert "OUTCOME: success_verified" in text and "mutation: killed=1/1" in text

    root = tmp_path / "repo"
    runs = root / "agent" / "runs"
    (runs / "lsx-old").mkdir(parents=True)
    (runs / "lsx-new").mkdir(parents=True)
    (runs / "lsx-base").mkdir(parents=True)
    now = 1_700_000_000.0
    import os as _os
    _os.utime(runs / "lsx-old", (now - 1, now - 1))
    _os.utime(runs / "lsx-new", (now + 1, now + 1))
    _os.utime(runs / "lsx-base", (now + 5, now + 5))
    assert controller.find_workspace("x", now, root=root).name == "lsx-new"

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".gate-phase.log").write_text("a\nb\nc\n", encoding="utf-8")
    name, tail, total = controller.gate_log_tail(ws)
    assert name == ".gate-phase.log" and tail[-1] == "c" and total == 3
    log = tmp_path / "run.log"
    log.write_text("one\ntwo\nthree\n", encoding="utf-8")
    assert controller.run_log_tail(log) == "two | three"
    assert controller.run_log_tail(tmp_path / "missing.log") == ""


def test_broad_exception_ratchet_does_not_regress():
    from harness.quality_ratchet import check_ratchet
    report = check_ratchet()
    assert report["ok"] is True, report["violations"]
    assert report["total"] <= sum(
        __import__("harness.quality_ratchet", fromlist=["x"]).BROAD_EXCEPT_BASELINE.values())


def test_task_bundle_linter_accepts_all_bundles_and_rejects_bad(tmp_path):
    from harness.runner import task_lint

    report = task_lint.lint_all(ROOT / "buildchain" / "longscope")
    assert report["ok"] is True, report["errors"]
    assert len(report["tasks"]) == 11
    for rec in report["tasks"]:
        assert rec["ok"] is True, rec
        assert rec["errors"] == []

    bad = tmp_path / "bad"
    (bad / "visible").mkdir(parents=True)
    (bad / "task.json").write_text(json.dumps({
        "id": "wrong-id",
        "title": "bad",
        "spec": [],
        "required_files": ["../escape.py"],
        "phases": [
            {"id": 1, "goal": "", "files": ["a.py"], "depends_on": [2]},
            {"id": 2, "goal": "b", "files": ["b.py"], "depends_on": [1]},
        ],
        "visible": True,
        "hidden": True,
    }), encoding="utf-8")
    res = task_lint.lint_task_bundle(bad)
    assert res["ok"] is False
    joined = "\n".join(res["errors"])
    assert "does not match directory" in joined
    assert "spec must be a non-empty list" in joined
    assert "unsafe or invalid required_files" in joined
    assert "hidden/ directory missing" in joined
    assert "cycle" in joined

    # closure checks reject missing repo/phase files, absent imports and
    # undeclared package export edits.
    repo = tmp_path / "repo"
    (repo / "notes").mkdir(parents=True)
    (repo / "notes" / "store.py").write_text("class Store: pass\n",
                                             encoding="utf-8")
    closure = tmp_path / "closure"
    (closure / "visible").mkdir(parents=True)
    (closure / "visible" / "test_closure.py").write_text(
        "from notes.absent import thing\n", encoding="utf-8")
    (closure / "task.json").write_text(json.dumps({
        "id": "closure", "title": "closure", "repo": str(repo),
        "package": "notes",
        "spec": ["Phase 1: add notes/missing.py.", "Re-export helpers from notes/__init__.py."],
        "required_files": ["notes/store.py"],
        "phases": [{"id": 1, "goal": "add", "files": ["notes/missing.py"]}],
        "visible": True, "hidden": True, "hidden/tests": [],
    }), encoding="utf-8")
    (closure / "hidden").mkdir()
    (closure / "hidden" / "test_h.py").write_text(
        "def test_h():\n    assert True\n", encoding="utf-8")
    res2 = task_lint.lint_task_bundle(closure)
    assert res2["ok"] is False
    joined2 = "\n".join(res2["errors"])
    assert "neither in the task repo nor declared" in joined2
    assert "hidden test" not in joined2
    assert "imports notes.absent" in joined2
    assert "notes/__init__.py" in joined2


def test_runtime_prompting_extraction_proxy_monkeypatch_compat(monkeypatch):
    import longscope_twoagent as ta
    from harness.prompting import parsing as pr_parsing
    from harness.prompting import protocol as pr_protocol
    from harness.runtime import transport as rt_transport

    assert ta._post is ta._RAW_POST
    assert ta._safe_reply({"content": "{}"}) == pr_parsing._safe_reply.__wrapped__(
        {"content": "{}"})
    # captured facade keeps original behavior even after ta.* is monkeypatched
    orig_safe_reply = ta._safe_reply
    expected_safe_reply = orig_safe_reply({"content": "{}"})
    assert expected_safe_reply["content"] == "{}"
    monkeypatch.setattr(ta, "_safe_reply", lambda reply: {"patched": True})
    assert orig_safe_reply({"content": "{}"}) == expected_safe_reply
    assert ta._safe_reply({"content": "{}"}) == {"patched": True}
    # moved internals resolve monkeypatched ta._post (native template disabled)
    monkeypatch.setattr(ta, "_post", lambda *a, **k: {"content": "{}", "timings": {}})
    assert ta.executor_native_enabled() is False
    assert rt_transport._post is pr_protocol._post  # shared proxy object


def test_import_name_and_oracle_contract_generalized_matching(tmp_path):
    from harness import analysis

    assert analysis._closest_import_name(
        "send_message", {"send_payload", "read_value"}) == "send_payload"
    assert analysis._closest_import_name(
        "RoadVehicle", {"BaseVehicle", "CachedVehicle"}) is None
    assert analysis._closest_import_name(
        "LookupFault", {"ResourceFault"}) == "ResourceFault"
    assert analysis._closest_import_name(
        "CompletelyDifferent", {"send_payload"}) is None

    ws = tmp_path / "ws"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "red.py").write_text("X = 1\n", encoding="utf-8")
    (pkg / "blue.py").write_text("X = 2\n", encoding="utf-8")
    rel = pkg / "relations.py"
    rel.write_text(
        "KIND_MAP = {'red': 'primary', 'blue': 'secondary'}\n"
        "TAGS = {}\n"
        "for _name in ('red', 'blue'):\n"
        "    for _spec in [object()]:\n"
        "        if 'fast' in _spec.attributes:\n"
        "            TAGS.setdefault(_name, set()).add('fast')\n",
        encoding="utf-8")
    kinds, tags, prefix = analysis._oracle_source_contract(
        ws, {"file": str(rel)})
    assert kinds == {"red": "primary", "blue": "secondary"}
    assert tags == {"red": {"fast"}, "blue": {"fast"}}
    assert prefix == ""


def test_prompt_path_grammar_default_and_valid_edit_paths_priority(
        tmp_path, monkeypatch):
    import inspect
    import longscope_twoagent as ta
    from harness import editing

    monkeypatch.delenv("HARNESS_PATH_GRAMMAR", raising=False)
    assert HarnessConfig.from_env().prompt.path_grammar == "always"
    assert ta.path_grammar_mode() == "always"
    assert inspect.signature(editing.valid_edit_paths).parameters[
        "max_paths"].default == 400

    ws = tmp_path / "ws"
    ws.mkdir()
    for i in range(8):
        (ws / f"f{i}.py").write_text("x = 1\n", encoding="utf-8")
    task = {"required_files": ["z_declared.py"]}
    ph = {"files": ["a_declared.py"]}
    paths = ta.valid_edit_paths(ws, task, ph, max_paths=4)
    assert paths[:2] == ["a_declared.py", "z_declared.py"]
    assert len(paths) == 4


def test_task_bundle_linter_escalates_unowned_new_required_target(tmp_path):
    from harness.runner import task_lint

    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "existing.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "pkg" / "owned.py").write_text("y = 2\n", encoding="utf-8")
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    (task_dir / "visible" / "test_v.py").write_text(
        "def test_v():\n    assert True\n", encoding="utf-8")
    (task_dir / "task.json").write_text(json.dumps({
        "id": "task", "title": "t", "repo": str(repo), "package": "pkg",
        "spec": ["Phase 1: do the task."],
        "required_files": ["pkg/existing.py", "pkg/new_target.py"],
        "phases": [{"id": 1, "goal": "do", "files": ["pkg/owned.py"]}],
        "visible": True, "hidden": False,
    }), encoding="utf-8")
    res = task_lint.lint_task_bundle(task_dir)
    assert res["ok"] is False
    joined = "\n".join(res["errors"])
    assert "required new file pkg/new_target.py is not owned" in joined
    assert any("required file pkg/existing.py is not directly owned" in w
               for w in res["warnings"])


def test_module_size_ratchet_caps_new_modules_and_freezes_legacy(tmp_path):
    from harness import quality_ratchet as qr

    root = tmp_path
    h = root / "harness"
    h.mkdir(parents=True)
    (h / "small.py").write_text("x = 1\n", encoding="utf-8")
    (h / "big.py").write_text("x = 1\n" * 6, encoding="utf-8")
    (h / "legacy.py").write_text("x = 1\n" * 5, encoding="utf-8")
    rep = qr.check_module_size(
        root, cap=5, baseline={"harness/legacy.py": 5})
    assert rep["ok"] is False
    assert any("big.py" in v and "module cap 5" in v for v in rep["violations"])
    assert not any("legacy.py" in v or "small.py" in v
                   for v in rep["violations"])
    (h / "legacy.py").write_text("x = 1\n" * 6, encoding="utf-8")
    rep2 = qr.check_module_size(
        root, cap=5, baseline={"harness/legacy.py": 5})
    assert any("legacy.py" in v and "frozen legacy baseline" in v
               for v in rep2["violations"])

    real = qr.check_ratchet()
    assert real["ok"] is True, (real["violations"], real["line_violations"])
    assert real["line_cap"] == 1000
    assert (real["line_baseline"]["harness/phase/executor.py"]
            >= real["line_counts"]["harness/phase/executor.py"])
