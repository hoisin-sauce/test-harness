"""Generic path/task metadata resolution for the harness.

Task-specific values (repository path, package name, default task) live in
task metadata under buildchain/longscope/<task>/task.json or in environment
variables; core harness modules never name a benchmark scenario.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "buildchain" / "longscope"


def read_task_json(task_dir: Path | str | None) -> dict:
    if task_dir is None:
        return {}
    p = Path(task_dir)
    try:
        data = json.loads((p / "task.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def available_tasks(tasks_dir: Path | None = None) -> list[str]:
    base = Path(tasks_dir) if tasks_dir is not None else TASKS
    try:
        if not base.exists():
            return []
        return sorted(p.name for p in base.iterdir()
                      if (p / "task.json").is_file())
    except OSError:
        return []


def task_package(task_dir: Path | str | None) -> str:
    task = read_task_json(task_dir)
    pkg = str(task.get("package") or "").strip()
    if pkg:
        return pkg
    for rel in task.get("required_files") or []:
        first = str(rel or "").replace("\\", "/").lstrip("/").split("/", 1)[0]
        if first and "." not in first:
            return first
    return ""


def task_package_from_dict(task: dict | None) -> str:
    task = task or {}
    pkg = str(task.get("package") or "").strip()
    if pkg:
        return pkg
    for rel in task.get("required_files") or []:
        first = str(rel or "").replace("\\", "/").lstrip("/").split("/", 1)[0]
        if first and "." not in first:
            return first
    return ""


def task_repo(task_dir: Path | str | None) -> Path | None:
    task = read_task_json(task_dir)
    raw = str(task.get("repo") or "").strip()
    if not raw:
        return None
    rp = Path(raw)
    if not rp.is_absolute():
        for base in (ROOT, ROOT.parent):
            cand = base / rp
            if cand.exists():
                return cand.resolve()
        return (ROOT.parent / rp).resolve()
    return rp.resolve()


def default_task_id(tasks_dir: Path | None = None) -> str:
    env = os.environ.get("HARNESS_DEFAULT_TASK", "").strip()
    if env:
        return env
    tids = available_tasks(tasks_dir)
    base = Path(tasks_dir) if tasks_dir is not None else TASKS
    for tid in tids:
        task = read_task_json(base / tid)
        if task.get("gui_default") or task.get("default_task"):
            return tid
    return tids[0] if tids else ""


def default_task_dir(tasks_dir: Path | None = None) -> Path:
    base = Path(tasks_dir) if tasks_dir is not None else TASKS
    tid = default_task_id(tasks_dir)
    return base / tid if tid else base


def default_repo_root(tasks_dir: Path | None = None) -> Path:
    env = os.environ.get("HARNESS_DEFAULT_REPO", "").strip()
    if env:
        return Path(env)
    rp = task_repo(default_task_dir(tasks_dir))
    return rp if rp is not None else ROOT.parent


def default_package(tasks_dir: Path | None = None) -> str:
    return task_package(default_task_dir(tasks_dir))
