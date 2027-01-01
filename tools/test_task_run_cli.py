"""CPU-only regression tests for the centralized task-run CLI and restore flow."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import replay_journal as replay_journal_mod  # noqa: E402
import run_cpu_checks as run_cpu_checks_mod  # noqa: E402
import run_journal as run_journal_mod  # noqa: E402
from harness.runner import batch, batch_cli, kernels, profiles, restore_points  # noqa: E402


@pytest.fixture(autouse=True)
def fake_kernel_version(monkeypatch):
    monkeypatch.setattr(
        kernels, "probe_kernel_version",
        lambda exe: {"text": "test-version", "returncode": 0, "error": None})


def make_task(root: Path, tid: str) -> Path:
    task_dir = root / "buildchain" / "longscope" / tid
    task_dir.mkdir(parents=True)
    (task_dir / "task.json").write_text(json.dumps({
        "id": tid,
        "title": f"Task {tid}",
        "spec": ["Phase 1: implement pkg/a.py."],
        "required_files": ["pkg/a.py"],
        "phases": [{"id": 1, "goal": "implement file", "files": ["pkg/a.py"]}],
        "visible": False,
        "hidden": False,
    }), encoding="utf-8")
    return task_dir


def make_kernel(root: Path, name: str, *, manifest: dict | None = None,
                nested: bool = True) -> Path:
    build_dir = root / "buildchain" / name
    exe_dir = build_dir / "bin" if nested else build_dir
    exe_dir.mkdir(parents=True)
    exe = exe_dir / "llama-server.exe"
    exe.write_bytes(f"fake-server-{name}".encode("utf-8"))
    if manifest is not None:
        (build_dir / "kernel.json").write_text(
            json.dumps(manifest), encoding="utf-8")
    return exe


def write_journal(path: Path, *, task: str = "task_a",
                  baseline_snapshot: str = "/missing/old-baseline",
                  phases: tuple[int, ...] = (1, 2),
                  baseline_exists: bool = True) -> Path:
    if baseline_exists:
        sibling = path.with_name(path.name[:-len(".jsonl")] + ".baseline")
        sibling.mkdir(parents=True, exist_ok=True)
        (sibling / "pkg").mkdir(parents=True, exist_ok=True)
        (sibling / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    records: list[dict] = [{
        "type": "run_start",
        "seq": 0,
        "meta": {"task": task},
        "baseline_snapshot": baseline_snapshot,
    }]
    seq = 1
    for pid in phases:
        records.append({
            "type": "model_state", "seq": seq, "role": "executor",
            "stage": f"Phase {pid} edits", "phase": pid,
        })
        seq += 1
        for _ in range(2):
            records.append({
                "type": "action", "seq": seq, "actor": "model",
                "reason": "apply_edits",
                "changes": [{"path": "pkg/a.py"}],
            })
            seq += 1
    records.append({"type": "run_end", "seq": seq, "ok": False})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n",
                    encoding="utf-8")
    return path


def test_kernel_discovery_resolution_and_provenance(tmp_path):
    exe_a = make_kernel(tmp_path, "build-alpha",
                        manifest={"label": "alpha-v1", "commit": "abc123"})
    exe_b = make_kernel(tmp_path, "build-beta", nested=False)
    (tmp_path / "buildchain" / "no-binary").mkdir(parents=True)
    found = kernels.discover_kernels(tmp_path)
    assert [item["name"] for item in found] == ["build-alpha", "build-beta"]

    resolved = kernels.resolve_kernel("build-alpha", tmp_path)
    expected_sha = hashlib.sha256(exe_a.read_bytes()).hexdigest()
    assert resolved["label"] == "alpha-v1"
    assert resolved["slug"] == "alpha-v1"
    assert resolved["exe"] == str(exe_a.resolve())
    assert resolved["sha256"] == expected_sha
    assert resolved["version"]["text"] == "test-version"
    assert resolved["manifest"]["commit"] == "abc123"
    assert resolved["manifest_error"] is None

    resolved_path = kernels.resolve_kernel(str(exe_b), tmp_path)
    assert resolved_path["label"] == "build-beta"
    assert resolved_path["exe"] == str(exe_b.resolve())
    assert kernels.resolve_kernels(
        ["build-alpha", "build-alpha"], tmp_path)[0]["label"] == "alpha-v1"
    assert len(kernels.resolve_kernels(
        ["build-alpha", "build-alpha"], tmp_path)) == 1
    with pytest.raises(kernels.KernelError):
        kernels.resolve_kernel("missing-build", tmp_path)


def test_kernel_bad_manifest_is_recorded_not_fatal(tmp_path):
    exe = make_kernel(tmp_path, "build-broken")
    (exe.parent.parent / "kernel.json").write_text("{bad json", encoding="utf-8")
    resolved = kernels.resolve_kernel("build-broken", tmp_path,
                                       probe_version=False)
    assert resolved["label"] == "build-broken"
    assert resolved["manifest_error"]
    assert resolved["version"]["error"] == "skipped"


def test_profiles_sanitize_and_legacy_compatibility():
    ambient = {
        "PATH": "/bin",
        "HARNESS_CTX": "999",
        "HARNESS_MODEL": "old-model",
        "HARNESS_REPAIR_ATTEMPTS": "3",
        "GGML_KVC_ATTN": "0",
        "GPUQ_JOB_ID": "job-1",
    }
    env, stripped = profiles.profile_env(
        "root", "e2e", ambient=ambient, sanitize=True)
    assert env["PATH"] == "/bin"
    assert env["GPUQ_JOB_ID"] == "job-1"
    assert env["HARNESS_CTX"] == "131072"
    assert env["HARNESS_REPAIR_ATTEMPTS"] == "6"
    assert env["GGML_KVC_ATTN"] == "1"
    assert "HARNESS_MODEL" not in env
    assert stripped == ["GGML_KVC_ATTN", "HARNESS_CTX", "HARNESS_MODEL",
                        "HARNESS_REPAIR_ATTEMPTS"]

    legacy, _ = profiles.profile_env(
        "root", "e2e", ambient=ambient, sanitize=False)
    assert legacy["HARNESS_REPAIR_ATTEMPTS"] == "3"
    assert "HARNESS_MODEL" not in legacy
    assert legacy["HARNESS_CTX"] == "131072"
    bare, stripped_bare = profiles.profile_env(
        "root", "bare", ambient=ambient, sanitize=True)
    assert "HARNESS_CTX" not in bare
    assert stripped_bare == stripped
    with pytest.raises(ValueError):
        profiles.profile_env("root", "bogus", ambient={})
    assert profiles.relevant_env(env)["HARNESS_CTX"] == "131072"
    assert "PATH" not in profiles.relevant_env(env)


def test_restore_point_inspection_and_selectors(tmp_path):
    journal = tmp_path / "run" / "task_a.journal.jsonl"
    write_journal(journal, task="task_a", phases=(1, 2))
    info = restore_points.inspect_journal(journal)
    assert info["task"] == "task_a"
    assert info["baseline_exists"] is True
    assert info["baseline_source"] == "sibling"
    assert info["actions_total"] == 4
    assert info["model_states"] == 2
    phases = {p["id"]: p for p in info["phases"]}
    # phase 1: model_state seq1, actions 2/3; phase 2: model_state seq4, actions 5/6
    assert phases[1]["start"]["stop_before"] == 1
    assert phases[1]["gate"]["stop_before"] == 4
    assert phases[2]["start"]["stop_before"] == 4
    assert phases[2]["gate"]["stop_after"] == 6

    point = restore_points.select_restore_point(
        info, restore_at="phase:1:start")
    assert point == {
        "selector": "phase:1:start", "stop_before": 1,
        "stop_after": None, "phase": 1, "repair_only": False}
    gate = restore_points.select_restore_point(
        info, restore_at="phase:1:gate")
    assert gate["stop_before"] == 4
    assert gate["phase"] == 1 and gate["repair_only"] is True
    action = restore_points.select_restore_point(info, restore_at="action:5")
    assert action["stop_after"] == 5 and action["phase"] is None
    with pytest.raises(restore_points.RestoreError):
        restore_points.select_restore_point(info, restore_at="phase:9:start")
    with pytest.raises(restore_points.RestoreError):
        restore_points.select_restore_point(
            info, restore_at="action:5", stop_after=4)
    with pytest.raises(restore_points.RestoreError):
        restore_points.select_restore_point(info, stop_before=-1)


def test_restore_source_resolution_and_sibling_baseline_replay(tmp_path):
    run_dir = tmp_path / "historical"
    journal_a = write_journal(run_dir / "task_a.journal.jsonl", task="task_a")
    journal_b = write_journal(run_dir / "task_b.journal.jsonl", task="task_b")
    assert journal_a.exists() and journal_b.exists()
    infos = restore_points.resolve_restore_sources(run_dir)
    assert sorted(i["task"] for i in infos) == ["task_a", "task_b"]
    filtered = restore_points.resolve_restore_sources(run_dir, task="task_b")
    assert len(filtered) == 1 and filtered[0]["task"] == "task_b"
    result_file = run_dir / "task_a.json"
    result_file.write_text("{}", encoding="utf-8")
    assert restore_points.find_journals(result_file) == [journal_a]

    # Legacy baseline_snapshot points elsewhere; sibling fallback restores it.
    base = tmp_path / "sibling.journal.baseline"
    base.mkdir()
    (base / "pkg").mkdir()
    (base / "pkg" / "a.py").write_text("value = 1\n", encoding="utf-8")
    manifest = run_journal_mod.workspace_manifest(base)
    tree_sha = run_journal_mod.manifest_tree_hash(manifest)
    journal = tmp_path / "sibling.journal.jsonl"
    journal.write_text("\n".join([
        json.dumps({
            "type": "run_start", "seq": 0, "meta": {"task": "task_a"},
            "baseline_manifest": manifest,
            "baseline_tree_sha256": tree_sha,
            "baseline_snapshot": "Z:/missing/legacy/path.journal.baseline",
        }),
        json.dumps({
            "type": "run_end", "seq": 1,
            "final_manifest": manifest,
            "final_tree_sha256": tree_sha,
        }),
    ]) + "\n", encoding="utf-8")
    out = tmp_path / "restored"
    replay = replay_journal_mod.replay(journal, out_dir=out)
    assert replay["ok"] is True, replay
    assert replay["baseline_ok"] is True
    assert replay["final_manifest_ok"] is True
    assert (out / "pkg" / "a.py").read_text(encoding="utf-8") == "value = 1\n"


def test_batch_engine_keep_going_failure_accounting_and_manifest(tmp_path):
    out_dir = tmp_path / "run"
    manifest = {"schema_version": 1, "mode": "fresh"}
    kernels_meta = [{"label": "k-one", "slug": "k-one", "exe": "k.exe"}]
    called: list[str] = []
    copied: list[str] = []
    progress: list[tuple[int, int]] = []
    acquired: list[str] = []

    def builder(kernel, task, kdir):
        assert kernel["label"] == "k-one"
        assert kdir == out_dir / "k-one"
        return {
            "cmd": ["child", task],
            "cwd": tmp_path,
            "result_path": kdir / f"{task}.json",
            "stdout_path": kdir / f"{task}.stdout.log",
        }

    def fake_child(cmd, cwd, env, stdout_path, timeout):
        task = cmd[1]
        called.append(task)
        result = {
            "ok": task == "task_b",
            "outcome": "success_unverified" if task == "task_b" else "failed",
            "outcome_detail": {"reasons": [] if task == "task_b" else ["bad"]},
            "two_agent": {"phases": [{"phase": 1, "repair_attempts": 2}]},
        }
        Path(builder(kernels_meta[0], task, out_dir / "k-one")["result_path"]
             ).write_text(json.dumps(result), encoding="utf-8")
        return 0, None

    opts = batch.BatchOptions(
        root=tmp_path, out_dir=out_dir, task_ids=["task_a", "task_b"],
        kernels=kernels_meta, env={"HARNESS_CTX": "10"}, python=Path("py"),
        fail_fast=False, manifest=manifest, cleanup_stale=True)
    summary, rc = batch.run_batch(
        opts, command_builder=builder,
        acquire_fn=lambda: (acquired.append("yes") or True),
        child_fn=fake_child,
        copy_artifacts_fn=lambda tid, kdir, out: copied.append(tid),
        cleanup_fn=lambda: (0, 0),
        progress_fn=lambda cur, total, task: progress.append((cur, total)))
    assert rc == 1
    assert called == ["task_a", "task_b"]
    assert acquired == ["yes", "yes"]
    assert copied == ["task_a", "task_b"]
    assert progress == [(1, 2), (2, 2)]
    assert summary["ok"] is False
    assert summary["failed"] == ["task_a"]
    assert summary["stopped_at"] is None
    assert len(summary["results"]) == 2
    first, second = summary["results"]
    assert first["task"] == "task_a" and first["passed"] is False
    assert first["reasons"] == ["bad"]
    assert second["task"] == "task_b" and second["passed"] is True
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "k-one" / "task_a.json").is_file()


def test_batch_engine_fail_fast_and_resume_summary_normalization(tmp_path):
    out_dir = tmp_path / "fast"
    called: list[str] = []

    def builder(kernel, task, kdir):
        return {
            "cmd": ["child", task], "cwd": tmp_path,
            "result_path": kdir / f"{task}.json",
            "stdout_path": kdir / f"{task}.stdout.log",
            "record": {"restore": {"stop_before": 4}},
        }

    def fake_child(cmd, cwd, env, stdout_path, timeout):
        task = cmd[1]
        called.append(task)
        kdir = Path(cmd[2]) if len(cmd) > 2 else out_dir / "k"
        if task == "task_a":
            (out_dir / "k" / f"{task}.json").write_text(json.dumps({
                "ok": False,
                "outcome": {"outcome": "failed", "reasons": ["unresolved"]},
                "phase_records": [{"phase": 1}],
            }), encoding="utf-8")
        return 0, None

    opts = batch.BatchOptions(
        root=tmp_path, out_dir=out_dir, task_ids=["task_a", "task_b"],
        kernels=[{"label": "k", "slug": "k", "exe": "k.exe"}],
        env={}, python=Path("py"), fail_fast=True, mode="resume")
    summary, rc = batch.run_batch(
        opts, command_builder=builder, acquire_fn=lambda: True,
        child_fn=fake_child, cleanup_fn=lambda: (0, 0))
    assert rc == 1
    assert called == ["task_a"]
    assert summary["stopped_at"] == "task_a"
    rec = summary["results"][0]
    assert rec["outcome"] == "failed"
    assert rec["reasons"] == ["unresolved"]
    assert rec["phases"] == 1
    assert rec["restore"] == {"stop_before": 4}

    resumed = out_dir / "k" / "summary.json"
    resumed.write_text(json.dumps({
        "ok": True,
        "outcome": {"outcome": "success_unverified", "reasons": ["ok"]},
        "phase_records": [{"phase": 1}, {"phase": 2}],
    }), encoding="utf-8")
    rec2 = batch.summarize_result(
        resumed, task="task_a", kernel={"label": "k"}, rc=0, wall_s=1.0,
        error=None)
    assert rec2["passed"] is True
    assert rec2["outcome"] == "success_unverified"
    assert rec2["reasons"] == ["ok"]
    assert rec2["phases"] == 2


def test_cli_list_and_run_dry_run_are_side_effect_free(tmp_path, monkeypatch,
                                                        capsys):
    make_task(tmp_path, "task_a")
    make_task(tmp_path, "task_b")
    make_kernel(tmp_path, "build-alpha", manifest={"label": "alpha"})
    run_dir = tmp_path / "history"
    write_journal(run_dir / "task_a.journal.jsonl", task="task_a")
    monkeypatch.setattr(batch_cli, "ROOT", tmp_path)

    rc = batch_cli.main(["list", "--restore-from", str(run_dir)])
    assert rc == 0
    listed = json.loads(capsys.readouterr().out)
    assert [t["id"] for t in listed["tasks"]] == ["task_a", "task_b"]
    assert [k["name"] for k in listed["kernels"]] == ["build-alpha"]
    assert listed["restore_points"][0]["task"] == "task_a"
    assert listed["restore_points"][0]["baseline_exists"] is True

    monkeypatch.setenv("HARNESS_CTX", "777")
    out_root = tmp_path / "results" / "task_runs"
    rc = batch_cli.main([
        "run", "--kernel", "build-alpha", "--tasks", "task_*",
        "--out-root", str(out_root), "--dry-run",
        "--env", "FOO=bar", "--unset", "HARNESS_WARMUP",
    ])
    assert rc == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned["dry_run"] is True
    assert planned["tasks"] == ["task_a", "task_b"]
    assert planned["kernels"][0]["label"] == "alpha"
    assert len(planned["commands"]) == 2
    assert "tools" in planned["commands"][0]["cmd"][1].replace("\\", "/")
    assert planned["env_overrides"]["FOO"] == "bar"
    assert planned["env_unset"] == ["HARNESS_WARMUP"]
    assert planned["env"]["HARNESS_CTX"] == "131072"
    assert "HARNESS_WARMUP" not in planned["env"]
    assert "HARNESS_CTX" in planned["ambient_stripped"]
    assert not out_root.exists()


def test_cli_run_executes_and_writes_manifest_and_summary(tmp_path, monkeypatch,
                                                           capsys):
    make_task(tmp_path, "task_a")
    make_task(tmp_path, "task_b")
    exe = make_kernel(tmp_path, "build-alpha", manifest={"label": "alpha"})
    monkeypatch.setattr(batch_cli, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "cleanup_stale_llama_checkpoints",
                        lambda max_age_s=6 * 3600: (0, 0))
    monkeypatch.setattr(batch, "gpuq_progress", lambda *a, **k: None)
    monkeypatch.setattr(batch, "gpuq_acquire", lambda *a, **k: True)
    seen_env: list[dict] = []

    def fake_child(cmd, cwd, env, stdout_path, timeout):
        seen_env.append(dict(env))
        task = cmd[cmd.index("--task") + 1]
        out_json = Path(cmd[cmd.index("--out") + 1])
        out_json.write_text(json.dumps({
            "ok": True, "outcome": "success_unverified",
            "two_agent": {"phases": []},
        }), encoding="utf-8")
        return 0, None

    monkeypatch.setattr(batch, "run_child", fake_child)
    out_dir = tmp_path / "explicit-run"
    rc = batch_cli.main([
        "run", "--kernel", "build-alpha", "--tasks", "task_a,task_b",
        "--out-dir", str(out_dir), "--python", sys.executable,
        "--env", "HARNESS_CTX=4096",
    ])
    assert rc == 0
    capsys.readouterr()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "fresh"
    assert manifest["tasks"] == ["task_a", "task_b"]
    assert manifest["kernels"][0]["label"] == "alpha"
    assert manifest["kernels"][0]["sha256"] == hashlib.sha256(
        exe.read_bytes()).hexdigest()
    assert manifest["env"]["HARNESS_CTX"] == "4096"
    assert len(manifest["commands"]) == 2
    assert summary["ok"] is True
    assert [r["passed"] for r in summary["results"]] == [True, True]
    assert (out_dir / "alpha" / "task_a.json").is_file()
    assert seen_env and seen_env[0]["HARNESS_EXE"] == str(exe.resolve())
    assert seen_env[0]["HARNESS_CTX"] == "4096"


def test_cli_resume_dry_run_selects_phase_gate_and_rejects_ambiguous_action(
        tmp_path, monkeypatch, capsys):
    make_task(tmp_path, "task_a")
    make_kernel(tmp_path, "build-alpha", manifest={"label": "alpha"})
    run_dir = tmp_path / "history"
    write_journal(run_dir / "task_a.journal.jsonl", task="task_a")
    monkeypatch.setattr(batch_cli, "ROOT", tmp_path)

    rc = batch_cli.main([
        "resume", "--restore-from", str(run_dir), "--tasks", "task_a",
        "--restore-at", "phase:1:gate", "--kernel", "build-alpha", "--dry-run",
    ])
    assert rc == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned["mode"] == "resume"
    assert planned["restore"]["sources"]["task_a"]["point"]["repair_only"] is True
    assert planned["restore"]["sources"]["task_a"]["point"]["stop_before"] == 4
    cmd = planned["commands"][0]["cmd"]
    assert "resume_phase_from_checkpoint.py" in cmd[1].replace("\\", "/")
    assert "--repair-only" in cmd
    assert cmd[cmd.index("--phase") + 1] == "1"
    assert cmd[cmd.index("--stop-before") + 1] == "4"

    # Ambiguous raw action selector across multiple task journals must fail
    # before any model work starts.
    write_journal(run_dir / "task_b.journal.jsonl", task="task_b")
    make_task(tmp_path, "task_b")
    rc2 = batch_cli.main([
        "resume", "--restore-from", str(run_dir),
        "--restore-at", "action:5", "--kernel", "build-alpha", "--dry-run",
    ])
    assert rc2 == 2
    assert "action-level selectors require a single task" in capsys.readouterr().err


def test_cli_invariants_dispatches_to_cpu_check_runner(
        tmp_path, monkeypatch):
    (tmp_path / "tools").mkdir()
    script = tmp_path / "tools" / "run_cpu_checks.py"
    script.write_text("# test stub\n", encoding="utf-8")
    calls: list[dict] = []

    def fake_call(cmd, cwd=None):
        calls.append({"cmd": list(cmd), "cwd": cwd})
        return 0

    monkeypatch.setattr(batch_cli, "ROOT", tmp_path)
    monkeypatch.setattr(batch_cli.subprocess, "call", fake_call)
    rc = batch_cli.main([
        "invariants", "-k", "guard", "--pytest-arg=-q",
        "--python", str(tmp_path / "py.exe"),
    ])
    assert rc == 0
    first = calls[-1]
    assert first["cwd"] == str(tmp_path)
    assert first["cmd"][0].endswith("py.exe")
    assert first["cmd"][1] == str(script)
    assert "--invariants-only" in first["cmd"]
    assert "-k" in first["cmd"]
    assert first["cmd"][first["cmd"].index("-k") + 1] == "guard"
    assert "-q" in first["cmd"]

    rc = batch_cli.main([
        "invariants", "--with-core", "--collect-only",
    ])
    assert rc == 0
    second = calls[-1]
    assert "--with-invariants" in second["cmd"]
    assert "--invariants-only" not in second["cmd"]
    assert "--collect-only" in second["cmd"]


def test_cli_invariants_fails_closed_when_runner_missing(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(batch_cli, "ROOT", tmp_path)
    rc = batch_cli.main(["invariants"])
    assert rc == 2
    assert "invariant test runner not found" in capsys.readouterr().err


def test_run_cpu_checks_invariants_only_filters_suite(monkeypatch):
    seen: dict = {}

    def fake_call(cmd, cwd=None):
        seen["cmd"] = list(cmd)
        seen["cwd"] = cwd
        return 0

    monkeypatch.setattr(run_cpu_checks_mod.subprocess, "call", fake_call)
    rc = run_cpu_checks_mod.main(["--invariants-only", "--collect-only"])
    assert rc == 0
    cmd = seen["cmd"]
    assert any("test_invariant_tests.py" in item for item in cmd)
    assert not any(item.endswith("test_harness.py") for item in cmd)
    assert "--collect-only" in cmd


def test_cli_queue_builds_inner_command_and_submits(tmp_path, monkeypatch,
                                                     capsys):
    make_task(tmp_path, "task_a")
    make_kernel(tmp_path, "build-alpha", manifest={"label": "alpha"})
    monkeypatch.setattr(batch_cli, "ROOT", tmp_path)
    captured = {}

    def fake_submit(cmd, *, cwd, name, timeout, notify=False, gpuq_path=None):
        captured.update({
            "cmd": list(cmd), "cwd": cwd, "name": name,
            "timeout": timeout, "notify": notify})
        return {"job_id": "job-test123", "output": "queued"}

    monkeypatch.setattr(batch, "submit_gpuq", fake_submit)
    rc = batch_cli.main([
        "run", "--kernel", "build-alpha", "--tasks", "task_a",
        "--queue", "--notify", "--job-name", "custom-job",
        "--job-timeout", "999",
    ])
    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["queued"] is True and result["job_id"] == "job-test123"
    assert captured["name"] == "custom-job"
    assert captured["timeout"] == 999 and captured["notify"] is True
    assert "run_tasks.py" in captured["cmd"][1].replace("\\", "/")
    assert "--queue" not in captured["cmd"]
    assert "--notify" not in captured["cmd"]
    assert "--job-timeout" not in captured["cmd"]
    assert "999" not in captured["cmd"]
    assert "--kernel" in captured["cmd"] and "build-alpha" in captured["cmd"]
