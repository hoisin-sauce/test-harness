"""Central batch execution engine for fresh and restored task runs.

This module owns task selection, clean environment profiles, kernel-specific
child execution, gpuq helpers, artifact copying, and summary/manifest output.
Legacy orchestration scripts can delegate here while preserving their public
helper names and result fields.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from harness.runner.kernels import make_slug
from harness.runner.task_lint import lint_task_bundle


class BatchError(ValueError):
    """Raised for invalid batch selection or run configuration."""


@dataclass
class BatchOptions:
    root: Path
    out_dir: Path
    task_ids: list[str]
    kernels: list[dict[str, Any]]
    env: dict[str, str]
    python: Path
    timeout: int = 1800
    fail_fast: bool = False
    mode: str = "fresh"
    per_kernel_subdirs: bool = True
    cleanup_stale: bool = True
    manifest: dict[str, Any] | None = None
    extra_summary: dict[str, Any] = field(default_factory=dict)


CommandBuilder = Callable[[dict[str, Any], str, Path], dict[str, Any]]


def default_child_python(root: str | Path) -> Path:
    root_path = Path(root)
    gui_py = root_path / "buildchain" / "gui-venv" / "Scripts" / "python.exe"
    if gui_py.is_file():
        return gui_py
    return Path(sys_executable())


def sys_executable() -> str:
    import sys
    return sys.executable


def task_directories(tasks_dir: str | Path) -> list[str]:
    base = Path(tasks_dir)
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir()
                  if p.is_dir() and (p / "task.json").is_file())


def order_tasks(tasks_dir: str | Path, requested: str | None = None,
                *, ambient: dict[str, str] | None = None) -> list[str]:
    """Legacy ordering rule: requested/env tokens select and order tasks.

    Unknown tokens are ignored; if no token matches, all tasks are returned.
    """
    found = task_directories(tasks_dir)
    raw = requested
    if raw is None:
        env = os.environ if ambient is None else ambient
        raw = env.get("HARNESS_E2E_TASKS") or ""
    raw = str(raw or "").strip()
    if raw:
        wanted = [t.strip() for t in raw.replace(";", ",").split(",") if t.strip()]
        chosen = [t for t in wanted if t in found]
        if chosen:
            return chosen
    return found


def select_task_ids(tasks_dir: str | Path, specs: list[str] | None = None,
                    *, allow_all: bool = True) -> list[str]:
    """Resolve explicit task names, comma lists, globs, or ``all``.

    Unknown task tokens fail closed with the available task names.
    """
    found = task_directories(tasks_dir)
    if not found:
        raise BatchError(f"no task bundles found under {tasks_dir}")
    tokens: list[str] = []
    for raw in specs or []:
        for token in str(raw).replace(";", ",").split(","):
            token = token.strip()
            if token:
                tokens.append(token)
    if not tokens:
        if allow_all:
            return found
        raise BatchError("no tasks selected")
    if allow_all and any(t.lower() == "all" for t in tokens):
        return found
    selected: list[str] = []
    import fnmatch
    for token in tokens:
        if token in found:
            matches = [token]
        elif any(ch in token for ch in "*?["):
            matches = [name for name in found if fnmatch.fnmatchcase(name, token)]
        else:
            matches = []
        if not matches:
            raise BatchError(
                f"unknown task {token!r}; available: {', '.join(found)}")
        for name in matches:
            if name not in selected:
                selected.append(name)
    return selected


def validate_tasks(tasks_dir: str | Path, task_ids: list[str]) -> list[dict[str, Any]]:
    """Lint selected task bundles and return their reports, failing on errors."""
    base = Path(tasks_dir)
    reports: list[dict[str, Any]] = []
    problems: list[str] = []
    for tid in task_ids:
        report = lint_task_bundle(base / tid)
        reports.append(report)
        if not report.get("ok"):
            for error in report.get("errors") or []:
                problems.append(f"{tid}: {error}")
    if problems:
        raise BatchError("task lint failed:\n" + "\n".join(problems))
    return reports


def find_gpuq() -> str | None:
    env_cmd = os.environ.get("GPUQ_CMD", "").strip()
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd
    found = shutil.which("gpuq")
    if found:
        return found
    default = Path(r"Z:\gpu-schedule\bin\gpuq.cmd")
    if default.is_file():
        return str(default)
    return None


def gpuq_acquire(timeout: int = 1800, *, gpuq_path: str | Path | None = None) -> bool:
    if not os.environ.get("GPUQ_JOB_ID"):
        return True
    gpuq = str(gpuq_path) if gpuq_path else find_gpuq()
    if not gpuq:
        return True
    for attempt in range(3):
        result = None
        try:
            result = subprocess.run(
                [gpuq, "acquire", "--timeout", str(int(timeout))],
                capture_output=True, text=True, timeout=int(timeout) + 60)
        except subprocess.TimeoutExpired:
            result = None
        except (OSError, subprocess.SubprocessError):
            result = None
        if result is not None and result.returncode == 0:
            return True
        if result is not None and result.returncode == 124:
            return False
        if attempt < 2:
            try:
                time.sleep(2 * (attempt + 1))
            except OSError:
                pass
    return False


def gpuq_progress(current: int, total: int, unit: str = "tasks") -> None:
    if not os.environ.get("GPUQ_JOB_ID") or total <= 0:
        return
    gpuq = find_gpuq()
    if not gpuq:
        return
    try:
        subprocess.run(
            [gpuq, "progress", "--current", str(int(current)),
             "--total", str(int(total)), "--unit", unit],
            capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return


def submit_gpuq(
    cmd: list[str],
    *,
    cwd: Path,
    name: str,
    timeout: int,
    notify: bool = False,
    gpuq_path: str | Path | None = None,
) -> dict[str, Any]:
    gpuq = str(gpuq_path) if gpuq_path else find_gpuq()
    if not gpuq:
        raise BatchError("gpuq executable not found; pass --no-queue or install gpuq")
    args = [gpuq, "submit"]
    if notify:
        args.append("--notify")
    args += ["--name", name, "--cwd", str(cwd),
             "--timeout", str(int(timeout)), "--", *cmd]
    try:
        proc = subprocess.run(args, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
    except OSError as exc:
        raise BatchError(f"failed to launch gpuq: {exc}") from exc
    if proc.returncode != 0:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        raise BatchError(f"gpuq submit failed (rc={proc.returncode}): {tail}")
    output = (proc.stdout or "").strip()
    match = re.search(r"\b(job-[0-9a-f]+)\b", output)
    return {"job_id": match.group(1) if match else None, "output": output}


def kill_process_tree(proc: Any) -> None:
    pid = getattr(proc, "pid", None)
    if pid is not None:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        proc.kill()
    except (OSError, AttributeError):
        pass
    try:
        proc.wait(timeout=10)
    except (OSError, AttributeError, subprocess.TimeoutExpired):
        pass


def run_child(cmd: list[str], cwd: Path, env: dict[str, str],
              stdout_path: Path, timeout: int) -> tuple[int, str | None]:
    rc = 1
    err = None
    try:
        fh = open(stdout_path, "w", encoding="utf-8", errors="replace")
    except OSError as exc:
        return 1, f"cannot open stdout log: {exc}"
    try:
        try:
            proc = subprocess.Popen(
                cmd, cwd=str(cwd), env=env, stdout=fh,
                stderr=subprocess.STDOUT)
        except OSError as exc:
            return 1, f"spawn failed: {type(exc).__name__}: {exc}"
        try:
            code = proc.wait(timeout=timeout)
            rc = int(code) if code is not None else 1
        except subprocess.TimeoutExpired:
            kill_process_tree(proc)
            rc = 124
            err = f"timeout after {timeout}s"
        except (OSError, ValueError) as exc:
            kill_process_tree(proc)
            rc = 1
            err = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            fh.close()
        except OSError:
            pass
    return rc, err


def cleanup_stale_llama_checkpoints(max_age_s: float = 6 * 3600) -> tuple[int, int]:
    removed = 0
    freed = 0
    try:
        root = Path(tempfile.gettempdir())
        now = time.time()
        for path in root.glob("llama-ckpt-*.bin"):
            try:
                stat = path.stat()
                if now - stat.st_mtime < float(max_age_s):
                    continue
                path.unlink()
                removed += 1
                freed += int(stat.st_size)
            except OSError:
                continue
    except OSError:
        return removed, freed
    return removed, freed


def copy_artifact(src: Path, dst: Path) -> None:
    try:
        if src.resolve() == dst.resolve():
            return
    except OSError:
        pass
    if dst.exists():
        return
    try:
        if src.is_dir():
            shutil.copytree(src, dst)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    except OSError:
        pass


def copy_task_artifacts(tid: str, out_dir: Path, out_json: Path,
                        *, root: Path,
                        copy_fn: Any = None) -> None:
    """Copy legacy/out-of-band task artifacts without prefix collisions."""
    copy_one = copy_fn or copy_artifact
    buildchain = Path(root) / "buildchain"
    if buildchain.is_dir():
        prefixes = (f"ls2a-{tid}", tid)
        for path in sorted(buildchain.iterdir()):
            matched = False
            for prefix in prefixes:
                if path.name == prefix or path.name.startswith(prefix + ".") \
                        or path.name.startswith(prefix + "-") \
                        or path.name.startswith(prefix + "_"):
                    matched = True
                    break
            if not matched:
                continue
            if path.is_dir():
                if ".baseline" not in path.name:
                    continue
            elif path.name.endswith(".jsonl") or path.name.endswith(".log") \
                    or path.name.endswith(".md") or ".baseline" in path.name \
                    or (path.name.endswith(".json") and "questions" in path.name.lower()):
                pass
            else:
                continue
            copy_one(path, Path(out_dir) / path.name)
    for suffix in (".journal.jsonl", ".questions.json", ".events.jsonl",
                   ".agent_log.jsonl", ".agent_log.md", ".stdout.log"):
        src = out_json.with_suffix(suffix)
        if src.exists():
            copy_one(src, Path(out_dir) / src.name)
    base_dir = out_json.with_suffix(".journal.baseline")
    if base_dir.exists():
        copy_one(base_dir, Path(out_dir) / base_dir.name)


def capture_git_state(root: str | Path) -> dict[str, Any]:
    root_path = Path(root)
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(root_path),
            capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return {"head": None, "dirty": None, "dirty_count": None}
    if proc.returncode != 0:
        return {"head": None, "dirty": None, "dirty_count": None}
    head = (proc.stdout or "").strip() or None
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(root_path),
            capture_output=True, text=True, timeout=15)
        dirty_lines = [ln for ln in (status.stdout or "").splitlines() if ln.strip()]
        dirty = bool(dirty_lines)
        count = len(dirty_lines)
    except (OSError, subprocess.SubprocessError):
        dirty = None
        count = None
    return {"head": head, "dirty": dirty, "dirty_count": count}


def make_run_dir(out_root: str | Path, stamp: str, *,
                 kernel_labels: list[str], task_ids: list[str]) -> Path:
    base_root = Path(out_root)
    base_root.mkdir(parents=True, exist_ok=True)
    kernel_part = make_slug("-".join(kernel_labels), fallback="kernels")[:40]
    task_part = make_slug("-".join(task_ids), fallback="tasks")[:40]
    stem = f"{stamp}_{kernel_part}_{task_part}"
    candidate = base_root / stem
    n = 2
    while candidate.exists():
        candidate = base_root / f"{stem}_{n}"
        n += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")


def _normalize_outcome(data: dict[str, Any]) -> tuple[str | None, list[str]]:
    outcome_obj = data.get("outcome")
    reasons: list[str] = []
    if isinstance(outcome_obj, dict):
        outcome = outcome_obj.get("outcome")
        raw_reasons = outcome_obj.get("reasons")
        if isinstance(raw_reasons, list):
            reasons = [str(x) for x in raw_reasons]
        detail = data.get("outcome_detail")
        if isinstance(detail, dict) and isinstance(detail.get("reasons"), list):
            if not reasons:
                reasons = [str(x) for x in detail["reasons"]]
    else:
        outcome = outcome_obj
        detail = data.get("outcome_detail")
        if isinstance(detail, dict) and isinstance(detail.get("reasons"), list):
            reasons = [str(x) for x in detail["reasons"]]
        raw = data.get("reasons")
        if not reasons and isinstance(raw, list):
            reasons = [str(x) for x in raw]
    return (str(outcome) if outcome is not None else None), reasons


def summarize_result(result_path: Path, *, task: str, kernel: dict[str, Any],
                     rc: int, wall_s: float, error: str | None,
                     extra: dict[str, Any] | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "task": task,
        "kernel": kernel.get("label"),
        "rc": rc,
        "wall_s": wall_s,
        "error": error,
        "out": str(result_path),
        "passed": False,
    }
    data: dict[str, Any] = {}
    if result_path.is_file():
        try:
            loaded = json.loads(result_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
            else:
                record["parse_error"] = "result JSON is not an object"
        except (OSError, ValueError, TypeError) as exc:
            record["parse_error"] = repr(exc)[:200]
    else:
        record["error"] = error or f"result file missing: {result_path}"
    if data:
        two_agent = data.get("two_agent") if isinstance(data.get("two_agent"), dict) else {}
        outcome, reasons = _normalize_outcome(data)
        phases = data.get("phases")
        if not isinstance(phases, list):
            phases = two_agent.get("phases")
        if not isinstance(phases, list):
            phases = data.get("phase_records")
        if not isinstance(phases, list):
            phases = []
        gates = data.get("gates") if isinstance(data.get("gates"), dict) else {}
        record.update({
            "ok": data.get("ok"),
            "outcome": outcome,
            "plan_valid": data.get("plan_valid"),
            "phases": len(phases),
            "elapsed_s": data.get("elapsed_s"),
            "reasons": reasons[:5],
            "gates": gates or None,
            "self_tests": gates.get("self_tests") if gates else None,
            "generated_tests": data.get("generated_tests"),
            "oracle_ok": data.get("oracle_ok"),
            "corpus_ok": data.get("corpus_ok"),
            "phase_repairs": [
                {"phase": ph.get("phase"),
                 "repair_attempts": ph.get("repair_attempts"),
                 "repair_aborted": ph.get("repair_aborted"),
                 "unresolved": ph.get("unresolved")}
                for ph in phases
                if isinstance(ph, dict)
            ],
        })
    if extra:
        record.update(extra)
    record["passed"] = bool(
        rc == 0 and record.get("ok") is True
        and record.get("outcome") in ("success_verified", "success_unverified"))
    return record


def run_batch(
    opts: BatchOptions,
    *,
    command_builder: CommandBuilder,
    acquire_fn: Callable[[], bool] | None = None,
    child_fn: Callable[[list[str], Path, dict[str, str], Path, int], tuple[int, str | None]] | None = None,
    copy_artifacts_fn: Callable[[str, Path, Path], None] | None = None,
    cleanup_fn: Callable[[], tuple[int, int]] | None = None,
    progress_fn: Callable[[int, int, str], None] | None = None,
) -> tuple[dict[str, Any], int]:
    acquire_fn = acquire_fn or gpuq_acquire
    child_fn = child_fn or run_child
    cleanup_fn = cleanup_fn or cleanup_stale_llama_checkpoints
    root = Path(opts.root)
    out_dir = Path(opts.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if opts.manifest is not None:
        _write_json(out_dir / "manifest.json", opts.manifest)

    total = max(1, len(opts.kernels) * len(opts.task_ids))
    results: list[dict[str, Any]] = []
    stopped_at: str | None = None
    failed_tasks: list[str] = []
    used_slugs: dict[str, int] = {}

    def write_summary() -> dict[str, Any]:
        summary = {
            "order": list(opts.task_ids),
            "out_dir": str(out_dir),
            "results": results,
            "stopped_at": stopped_at,
            "ok": not failed_tasks,
            "mode": opts.mode,
            "failed": failed_tasks,
            "kernels": [k.get("label") for k in opts.kernels],
        }
        summary.update(opts.extra_summary)
        _write_json(out_dir / "summary.json", summary)
        return summary

    for kernel in opts.kernels:
        if opts.per_kernel_subdirs:
            slug = str(kernel.get("slug") or make_slug(kernel.get("label")))
            count = used_slugs.get(slug, 0) + 1
            used_slugs[slug] = count
            if count > 1:
                slug = f"{slug}_{count}"
            kernel_dir = out_dir / slug
        else:
            kernel_dir = out_dir
        kernel_dir.mkdir(parents=True, exist_ok=True)
        if opts.per_kernel_subdirs:
            print(f"KERNEL_START {kernel.get('label')} exe={kernel.get('exe')}",
                  flush=True)
        env_kernel = dict(opts.env)
        if kernel.get("exe"):
            env_kernel["HARNESS_EXE"] = str(kernel["exe"])
        for task in opts.task_ids:
            if opts.cleanup_stale:
                removed, freed = cleanup_fn()
                if removed:
                    print(
                        f"CLEANUP_BEFORE_TASK stale llama checkpoints "
                        f"removed={removed} freed_gb={freed / (1024 ** 3):.2f}",
                        flush=True)
            spec = command_builder(kernel, task, kernel_dir)
            cmd = list(spec["cmd"])
            cwd = Path(spec.get("cwd") or root)
            result_path = Path(spec["result_path"])
            stdout_path = Path(spec["stdout_path"])
            stdout_path.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            print(f"TASK_START {task}", flush=True)
            if acquire_fn():
                rc, err = child_fn(cmd, cwd, env_kernel, stdout_path,
                                   int(opts.timeout))
            else:
                rc, err = 1, "gpuq acquire failed before task start"
            wall = round(time.time() - t0, 2)
            extra = dict(spec.get("record") or {})
            rec = summarize_result(
                result_path, task=task, kernel=kernel, rc=rc,
                wall_s=wall, error=err, extra=extra)
            if copy_artifacts_fn is not None:
                copy_artifacts_fn(task, kernel_dir, result_path)
            results.append(rec)
            if not rec.get("passed"):
                if task not in failed_tasks:
                    failed_tasks.append(task)
            current = len(results)
            if progress_fn is not None:
                progress_fn(current, total, task)
            print("TASK_DONE " + json.dumps(
                {k: rec.get(k) for k in (
                    "task", "passed", "rc", "outcome", "wall_s",
                    "phases", "reasons")}), flush=True)
            if not rec.get("passed") and opts.fail_fast:
                stopped_at = task
                write_summary()
                print(f"TASK_FAILED {task}; stopping", flush=True)
                break
            write_summary()
        if stopped_at is not None:
            break
    summary = write_summary()
    failed_any = stopped_at or (failed_tasks[0] if failed_tasks else None)
    print("ALL_TASKS_DONE " + json.dumps(
        {"passed": [r["task"] for r in results if r.get("passed")],
         "failed": failed_any, "out_dir": str(out_dir)}), flush=True)
    return summary, (0 if not failed_tasks else 1)
