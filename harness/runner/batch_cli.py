"""Central CLI for listing, running, and restoring longscope tasks."""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from harness.runner import batch
from harness.runner.batch import BatchError, BatchOptions
from harness.runner.kernels import (
    KernelError,
    discover_kernels,
    resolve_kernels,
    make_slug,
)
from harness.runner.profiles import (
    PROFILE_NAMES,
    profile_env,
    relevant_env,
)
from harness.runner.restore_points import (
    RestoreError,
    resolve_restore_sources,
    select_restore_point,
)

ROOT = Path(__file__).resolve().parents[2]
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _split_values(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for raw in values or []:
        for item in str(raw).replace(";", ",").split(","):
            item = item.strip()
            if item:
                out.append(item)
    return out


def _kernel_specs(args: argparse.Namespace) -> list[str]:
    specs = _split_values(getattr(args, "kernels", None))
    specs += _split_values(getattr(args, "kernel", None))
    if not specs:
        env_exe = os.environ.get("HARNESS_EXE", "").strip()
        if env_exe:
            specs = [env_exe]
    if not specs:
        raise BatchError(
            "no kernel selected; pass --kernel <build-name|path> "
            "(run `list` to discover builds)")
    return specs


def _parse_env_overrides(args: argparse.Namespace) -> tuple[dict[str, str], list[str]]:
    overrides: dict[str, str] = {}
    for raw in getattr(args, "env", None) or []:
        key, sep, value = str(raw).partition("=")
        if not sep or not _ENV_KEY_RE.match(key):
            raise BatchError(f"invalid --env entry {raw!r}; expected KEY=VALUE")
        if key == "HARNESS_EXE":
            raise BatchError("HARNESS_EXE is controlled by --kernel, not --env")
        overrides[key] = value
    unsets: list[str] = []
    for raw in getattr(args, "unset", None) or []:
        key = str(raw).strip()
        if not _ENV_KEY_RE.match(key):
            raise BatchError(f"invalid --unset key {raw!r}")
        if key == "HARNESS_EXE":
            raise BatchError("HARNESS_EXE is controlled by --kernel, not --unset")
        unsets.append(key)
    return overrides, unsets


def _apply_env_overrides(env: dict[str, str],
                         overrides: dict[str, str],
                         unsets: list[str]) -> dict[str, str]:
    out = dict(env)
    for key, value in overrides.items():
        out[key] = value
    for key in unsets:
        out.pop(key, None)
    return out


def _select_tasks(args: argparse.Namespace, root: Path) -> tuple[list[str], list[dict[str, Any]]]:
    specs = _split_values(getattr(args, "tasks", None))
    specs += _split_values(getattr(args, "task", None))
    if not specs:
        specs = ["all"]
    tasks_dir = root / "buildchain" / "longscope"
    task_ids = batch.select_task_ids(tasks_dir, specs, allow_all=True)
    reports = batch.validate_tasks(tasks_dir, task_ids)
    return task_ids, reports


def _prepare_resume(args: argparse.Namespace, root: Path) -> tuple[
        list[str], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    infos = resolve_restore_sources(
        args.restore_from, task=None, baseline=args.baseline)
    specs = _split_values(getattr(args, "tasks", None))
    specs += _split_values(getattr(args, "task", None))
    tasks_dir = root / "buildchain" / "longscope"
    available_tasks = batch.task_directories(tasks_dir)
    if specs and not any(t.lower() == "all" for t in specs):
        selected_filter: list[str] = []
        for token in specs:
            if token in available_tasks:
                matches = [token]
            elif any(ch in token for ch in "*?["):
                matches = [n for n in available_tasks
                           if fnmatch.fnmatchcase(n, token)]
            else:
                matches = []
            if not matches:
                raise BatchError(
                    f"unknown task {token!r}; available: {', '.join(available_tasks)}")
            for name in matches:
                if name not in selected_filter:
                    selected_filter.append(name)
        infos = [info for info in infos
                 if info.get("task") in selected_filter]
    by_task: dict[str, dict[str, Any]] = {}
    for info in infos:
        task = str(info.get("task") or "").strip()
        if not task:
            raise RestoreError(
                f"journal has no task metadata: {info.get('journal')}")
        if task in by_task:
            raise RestoreError(
                f"multiple journals match task {task!r}; pass the journal file "
                "directly with --restore-from")
        by_task[task] = info
    if not by_task:
        raise RestoreError("no matching task journals found")
    raw_selector = bool(
        args.stop_before is not None or args.stop_after is not None
        or (args.restore_at and str(args.restore_at).startswith("action:")))
    if raw_selector and len(by_task) > 1:
        raise RestoreError(
            "action-level selectors require a single task; pass --tasks <id> "
            "or a direct journal path")
    task_ids = list(by_task)
    reports = batch.validate_tasks(tasks_dir, task_ids)
    selected: dict[str, dict[str, Any]] = {}
    for task in task_ids:
        info = by_task[task]
        if not info.get("baseline_exists"):
            raise RestoreError(
                f"restore baseline snapshot unavailable for {task}: "
                f"{info.get('baseline')} ({info.get('baseline_source')})")
        point = select_restore_point(
            info,
            restore_at=args.restore_at,
            stop_before=args.stop_before,
            stop_after=args.stop_after,
            phase=args.phase,
            repair_only=bool(args.repair_only),
        )
        selected[task] = point
    return task_ids, reports, {"infos": by_task, "points": selected}


def _fresh_command_builder(root: Path, child_python: Path,
                           args: argparse.Namespace):
    def build(kernel: dict[str, Any], task: str, kdir: Path) -> dict[str, Any]:
        out_json = kdir / f"{task}.json"
        stdout_path = kdir / f"{task}.stdout.log"
        cmd = [
            str(child_python), str(root / "tools" / "longscope_task.py"),
            "--task", task,
            "--mode", args.mode,
            "--planner", args.planner,
            "--protocol", args.protocol,
            "--out", str(out_json),
        ]
        if args.max_phases is not None:
            cmd += ["--max-phases", str(args.max_phases)]
        if args.answers:
            cmd += ["--answers", str(args.answers)]
        for item in args.extra_context or []:
            cmd += ["--extra-context", str(item)]
        if args.planned_changes:
            cmd += ["--planned-changes", str(args.planned_changes)]
        if not args.oracle:
            cmd.append("--no-oracle")
        if args.oracle_strict:
            cmd.append("--oracle-strict")
        if args.record_corpus:
            cmd.append("--record-corpus")
        cmd += ["--attempts", str(args.attempts)]
        cmd += ["--parallel", str(args.parallel)]
        return {
            "cmd": cmd,
            "cwd": root,
            "result_path": out_json,
            "stdout_path": stdout_path,
        }
    return build


def _resume_command_builder(root: Path, child_python: Path,
                            args: argparse.Namespace,
                            prepared: dict[str, dict[str, Any]]):
    infos = prepared["infos"]
    points = prepared["points"]

    def build(kernel: dict[str, Any], task: str, kdir: Path) -> dict[str, Any]:
        info = infos[task]
        point = points[task]
        workspace = kdir / f"{task}.workspace"
        result_out = kdir / f"{task}.json"
        stdout_path = kdir / f"{task}.stdout.log"
        cmd = [
            str(child_python),
            str(root / "tools" / "resume_phase_from_checkpoint.py"),
            "--task", task,
            "--journal", str(info["journal"]),
            "--out", str(workspace),
            "--result-out", str(result_out),
        ]
        if args.baseline:
            cmd += ["--baseline", str(args.baseline)]
        if point.get("stop_before") is not None:
            cmd += ["--stop-before", str(point["stop_before"])]
        if point.get("stop_after") is not None:
            cmd += ["--stop-after", str(point["stop_after"])]
        if point.get("phase") is not None:
            cmd += ["--phase", str(point["phase"])]
        if point.get("repair_only"):
            cmd.append("--repair-only")
        if args.skip_final_gates:
            cmd.append("--skip-final-gates")
        if args.force:
            cmd.append("--force")
        restore_record = {
            "source_task": task,
            "source_journal": info["journal"],
            "source_baseline": info.get("baseline"),
            "restore_selector": point.get("selector"),
            "stop_before": point.get("stop_before"),
            "stop_after": point.get("stop_after"),
            "resume_phase": point.get("phase"),
            "repair_only": bool(point.get("repair_only")),
        }
        return {
            "cmd": cmd,
            "cwd": root,
            "result_path": result_out,
            "stdout_path": stdout_path,
            "record": {"restore": restore_record},
        }
    return build


def _resolve_kernels_for_run(args: argparse.Namespace, root: Path) -> list[dict[str, Any]]:
    specs = _kernel_specs(args)
    return resolve_kernels(specs, root, probe_version=not args.dry_run)


def _resolve_out_dir(args: argparse.Namespace, root: Path,
                     kernels: list[dict[str, Any]],
                     task_ids: list[str], *, create: bool) -> Path:
    if args.out_dir:
        path = Path(args.out_dir)
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if path.exists():
            if not path.is_dir():
                raise BatchError(f"--out-dir is not a directory: {path}")
            if any(path.iterdir()):
                raise BatchError(f"--out-dir is not empty: {path}")
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path
    out_root = args.out_root or (root / "results" / "task_runs")
    out_root_path = Path(out_root)
    if not out_root_path.is_absolute():
        out_root_path = (root / out_root_path).resolve()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    labels = [str(k.get("label")) for k in kernels]
    if create:
        return batch.make_run_dir(out_root_path, stamp,
                                  kernel_labels=labels, task_ids=task_ids)
    kernel_part = make_slug("-".join(labels), fallback="kernels")[:40]
    task_part = make_slug("-".join(task_ids), fallback="tasks")[:40]
    candidate = out_root_path / f"{stamp}_{kernel_part}_{task_part}"
    n = 2
    while candidate.exists():
        candidate = out_root_path / f"{stamp}_{kernel_part}_{task_part}_{n}"
        n += 1
    return candidate


def _manifest(args: argparse.Namespace, root: Path, *, mode: str,
              out_dir: Path, kernels: list[dict[str, Any]],
              task_ids: list[str], reports: list[dict[str, Any]],
              env_base: dict[str, str], stripped: list[str],
              overrides: dict[str, str], unsets: list[str],
              restore_meta: dict[str, Any] | None = None,
              raw_argv: list[str] | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": 1,
        "run_id": out_dir.name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "argv": list(sys.argv[1:] if raw_argv is None else raw_argv),
        "cwd": str(Path.cwd()),
        "mode": mode,
        "out_dir": str(out_dir),
        "harness": batch.capture_git_state(root),
        "profile": args.profile,
        "env": relevant_env(env_base),
        "env_overrides": overrides,
        "env_unset": unsets,
        "ambient_stripped": stripped,
        "kernels": kernels,
        "tasks": task_ids,
        "task_lint": reports,
    }
    if restore_meta is not None:
        data["restore"] = restore_meta
    return data


def _planned_commands(kernels: list[dict[str, Any]],
                      task_ids: list[str], out_dir: Path,
                      command_builder) -> list[dict[str, Any]]:
    planned: list[dict[str, Any]] = []
    used: dict[str, int] = {}
    for kernel in kernels:
        slug = str(kernel.get("slug") or make_slug(kernel.get("label")))
        used[slug] = used.get(slug, 0) + 1
        if used[slug] > 1:
            slug = f"{slug}_{used[slug]}"
        kdir = out_dir / slug
        for task in task_ids:
            spec = command_builder(kernel, task, kdir)
            planned.append({
                "kernel": kernel.get("label"),
                "task": task,
                "cmd": spec["cmd"],
                "cwd": str(spec.get("cwd")),
                "result": str(spec.get("result_path")),
                "stdout": str(spec.get("stdout_path")),
            })
    return planned


def _queue_command(root: Path, args: argparse.Namespace,
                   kernels: list[dict[str, Any]],
                   task_ids: list[str],
                   raw_argv: list[str] | None = None) -> tuple[list[str], int, str]:
    inner = [sys.executable, str(root / "tools" / "run_tasks.py")]
    raw = list(sys.argv[1:] if raw_argv is None else raw_argv)
    skip_next = False
    for item in raw:
        if skip_next:
            skip_next = False
            continue
        if item in ("--queue", "--notify"):
            continue
        if item == "--job-timeout":
            skip_next = True
            continue
        if item.startswith("--job-timeout="):
            continue
        inner.append(item)
    timeout = args.job_timeout or max(
        600, int(args.timeout) * max(1, len(kernels) * len(task_ids)) + 300)
    return inner, int(timeout), str(args.job_name or "")


def _run_list(args: argparse.Namespace, root: Path) -> int:
    tasks = []
    for name in batch.task_directories(root / "buildchain" / "longscope"):
        task_dir = root / "buildchain" / "longscope" / name
        task = {"id": name, "path": str(task_dir)}
        meta_path = task_dir / "task.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            meta = {}
        if isinstance(meta, dict) and meta.get("title"):
            task["title"] = str(meta["title"])
        tasks.append(task)
    data: dict[str, Any] = {
        "tasks": tasks,
        "kernels": discover_kernels(root),
    }
    if args.restore_from:
        data["restore_points"] = resolve_restore_sources(
            args.restore_from, task=args.task, baseline=args.baseline)
    print(json.dumps(data, indent=1, default=str))
    return 0


def _run_invariants(args: argparse.Namespace, root: Path) -> int:
    script = root / "tools" / "run_cpu_checks.py"
    if not script.is_file():
        raise BatchError(f"invariant test runner not found: {script}")
    python = (Path(args.python).resolve() if args.python
              else Path(sys.executable))
    cmd = [str(python), str(script)]
    if args.with_core:
        cmd.append("--with-invariants")
    else:
        cmd.append("--invariants-only")
    if args.k:
        cmd += ["-k", str(args.k)]
    if args.collect_only:
        cmd.append("--collect-only")
    cmd += [str(item) for item in (args.pytest_arg or [])]
    return int(subprocess.call(cmd, cwd=str(root)))


def _execute(args: argparse.Namespace, root: Path, *, mode: str,
             raw_argv: list[str] | None = None) -> int:
    if mode == "resume":
        task_ids, reports, prepared = _prepare_resume(args, root)
        restore_meta = {
            "sources": {
                task: {
                    "journal": prepared["infos"][task]["journal"],
                    "baseline": prepared["infos"][task].get("baseline"),
                    "baseline_source": prepared["infos"][task].get("baseline_source"),
                    "point": prepared["points"][task],
                }
                for task in task_ids
            }
        }
    else:
        task_ids, reports = _select_tasks(args, root)
        prepared = {}
        restore_meta = None
    kernels = _resolve_kernels_for_run(args, root)
    overrides, unsets = _parse_env_overrides(args)
    sanitized = not bool(args.inherit_env)
    env_base, stripped = profile_env(
        root, args.profile, ambient=dict(os.environ), sanitize=sanitized)
    env_base = _apply_env_overrides(env_base, overrides, unsets)
    child_python = Path(args.python).resolve() if args.python else batch.default_child_python(root)
    if mode == "resume":
        command_builder = _resume_command_builder(root, child_python, args, prepared)
    else:
        command_builder = _fresh_command_builder(root, child_python, args)

    out_dir = _resolve_out_dir(args, root, kernels, task_ids, create=False)
    planned = _planned_commands(kernels, task_ids, out_dir, command_builder)

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "mode": mode,
            "out_dir": str(out_dir),
            "profile": args.profile,
            "env": relevant_env(env_base),
            "env_overrides": overrides,
            "env_unset": unsets,
            "ambient_stripped": stripped,
            "kernels": kernels,
            "tasks": task_ids,
            "commands": planned,
            "restore": restore_meta,
        }, indent=1, default=str))
        return 0

    if args.queue and not os.environ.get("GPUQ_JOB_ID"):
        inner, job_timeout, explicit_name = _queue_command(
            root, args, kernels, task_ids, raw_argv)
        if explicit_name:
            job_name = explicit_name
        else:
            labels = "-".join(str(k.get("label")) for k in kernels)
            tasks_part = "-".join(task_ids)
            job_name = f"tasks-{make_slug(labels)}_{make_slug(tasks_part)}"[:80]
        result = batch.submit_gpuq(
            inner, cwd=root, name=job_name, timeout=job_timeout,
            notify=bool(args.notify))
        print(json.dumps({"queued": True, **result}, indent=1))
        return 0
    if args.queue and os.environ.get("GPUQ_JOB_ID"):
        print(f"already inside gpuq job {os.environ.get('GPUQ_JOB_ID')}; "
              "running in place", file=sys.stderr, flush=True)

    out_dir = _resolve_out_dir(args, root, kernels, task_ids, create=True)
    manifest = _manifest(
        args, root, mode=mode, out_dir=out_dir, kernels=kernels,
        task_ids=task_ids, reports=reports, env_base=env_base,
        stripped=stripped, overrides=overrides, unsets=unsets,
        restore_meta=restore_meta, raw_argv=raw_argv)
    manifest["commands"] = [
        {"kernel": item["kernel"], "task": item["task"],
         "cmd": item["cmd"], "result": item["result"]}
        for item in _planned_commands(kernels, task_ids, out_dir, command_builder)
    ]
    opts = BatchOptions(
        root=root,
        out_dir=out_dir,
        task_ids=task_ids,
        kernels=kernels,
        env=env_base,
        python=child_python,
        timeout=int(args.timeout),
        fail_fast=bool(args.fail_fast),
        mode=mode,
        per_kernel_subdirs=True,
        cleanup_stale=True,
        manifest=manifest,
    )
    summary, rc = batch.run_batch(
        opts,
        command_builder=command_builder,
        progress_fn=lambda cur, total, _task: batch.gpuq_progress(
            cur, total, "tasks"),
    )
    print(json.dumps({
        "out_dir": str(out_dir),
        "summary": str(out_dir / "summary.json"),
        "manifest": str(out_dir / "manifest.json"),
        "ok": bool(summary.get("ok")),
        "passed": [r["task"] for r in summary.get("results") or []
                   if r.get("passed")],
        "failed": summary.get("failed") or [],
    }, indent=1))
    return rc


def _add_common_run_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--kernel", action="append", default=[],
                    help="kernel build name, build directory, or llama-server path")
    ap.add_argument("--kernels", action="append", default=[],
                    help="comma-separated kernel build names/paths")
    ap.add_argument("--profile", choices=PROFILE_NAMES, default="e2e")
    ap.add_argument("--env", action="append", default=[],
                    help="explicit KEY=VALUE override (repeatable)")
    ap.add_argument("--unset", action="append", default=[],
                    help="remove a profile/ambient env key (repeatable)")
    ap.add_argument("--inherit-env", action="store_true",
                    help="do not sanitize ambient HARNESS_*/GGML_KVC_* vars")
    ap.add_argument("--out-root", default=None,
                    help="root directory for timestamped run folders")
    ap.add_argument("--out-dir", default=None,
                    help="explicit empty/new output run directory")
    ap.add_argument("--python", default=None,
                    help="python executable used for per-task child processes")
    ap.add_argument("--timeout", type=int, default=1800,
                    help="per-task child timeout in seconds")
    ap.add_argument("--fail-fast", action="store_true",
                    help="stop after the first failed task (default: keep going)")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate and print resolved plan without running")
    ap.add_argument("--queue", action="store_true",
                    help="submit this run to gpuq instead of running inline")
    ap.add_argument("--notify", action="store_true",
                    help="register a gpuq completion notification when queuing")
    ap.add_argument("--job-name", default=None, help="gpuq job name")
    ap.add_argument("--job-timeout", type=int, default=None,
                    help="gpuq job timeout in seconds")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="run_tasks.py",
        description="List, run, and restore longscope tasks with explicit kernels.")
    sub = ap.add_subparsers(dest="command", required=True)
    inv_p = sub.add_parser(
        "invariants", help="run the invariant-generator CPU test suite")
    inv_p.add_argument("--with-core", action="store_true",
                       help="also run core CPU checks (run_cpu_checks "
                            "--with-invariants)")
    inv_p.add_argument("-k", default="", help="pytest -k expression")
    inv_p.add_argument("--collect-only", action="store_true",
                       help="collect tests without running them")
    inv_p.add_argument("--pytest-arg", action="append", default=[],
                       help="extra argument forwarded to pytest (repeatable)")
    inv_p.add_argument("--python", default=None,
                       help="python executable used for the CPU check runner")
    list_p = sub.add_parser("list", help="list tasks, kernels, and restore points")
    list_p.add_argument("--restore-from", "--runs", "--journal",
                        dest="restore_from", default=None,
                        help="run directory, result JSON, or journal to inspect")
    list_p.add_argument("--task", default=None)
    list_p.add_argument("--baseline", default=None)

    run_p = sub.add_parser("run", help="run fresh tasks on selected kernels")
    _add_common_run_args(run_p)
    run_p.add_argument("--tasks", action="append", default=[],
                       help="task ids, comma list, glob, or all")
    run_p.add_argument("--task", action="append", default=[],
                       help="alias for --tasks")
    run_p.add_argument("--mode", choices=["red", "reference", "agent"],
                       default="agent")
    run_p.add_argument("--planner", choices=["scripted", "model"],
                       default="model")
    run_p.add_argument("--protocol", choices=["single", "two-agent", "design"],
                       default="two-agent")
    run_p.add_argument("--max-phases", type=int, default=None)
    run_p.add_argument("--answers", default=None)
    run_p.add_argument("--extra-context", action="append", default=[])
    run_p.add_argument("--planned-changes", default=None)
    run_p.add_argument("--no-oracle", dest="oracle", action="store_false",
                       default=True)
    run_p.add_argument("--oracle-strict", action="store_true")
    run_p.add_argument("--record-corpus", action="store_true")
    run_p.add_argument("--attempts", type=int, default=1)
    run_p.add_argument("--parallel", type=int, default=0)

    resume_p = sub.add_parser(
        "resume", help="restore a historical checkpoint and continue")
    _add_common_run_args(resume_p)
    resume_p.add_argument("--restore-from", "--runs", "--journal",
                          dest="restore_from", required=True,
                          help="run directory, result JSON, or journal path")
    resume_p.add_argument("--tasks", action="append", default=[],
                          help="task ids, comma list, glob, or all")
    resume_p.add_argument("--task", action="append", default=[],
                          help="alias for --tasks")
    resume_p.add_argument("--baseline", default=None,
                          help="explicit baseline snapshot directory")
    resume_p.add_argument("--restore-at", default=None,
                          help="phase:<id>:start|gate or action:<seq>")
    resume_p.add_argument("--stop-before", type=int, default=None)
    resume_p.add_argument("--stop-after", type=int, default=None)
    resume_p.add_argument("--phase", type=int, default=None)
    resume_p.add_argument("--repair-only", action="store_true")
    resume_p.add_argument("--skip-final-gates", action="store_true")
    resume_p.add_argument("--force", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            return _run_list(args, ROOT)
        if args.command == "invariants":
            return _run_invariants(args, ROOT)
        if args.command == "run":
            return _execute(args, ROOT, mode="fresh", raw_argv=raw_argv)
        if args.command == "resume":
            return _execute(args, ROOT, mode="resume", raw_argv=raw_argv)
        raise BatchError(f"unknown command: {args.command}")
    except (BatchError, KernelError, RestoreError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
