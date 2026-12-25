"""Headless GUI controller/service layer.

Pure data-in/data-out helpers that the Qt widgets can call without touching
widgets or Qt imports. Separates launch/preview/diff/summary logic from the
Qt main window (harness_gui.py) and keeps it unit-testable without PySide6.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def build_launch_plan(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Coerce GUI config and return args, wrapped command, preview and env."""
    import gui_config as gc

    cfg = gc.coerce_config(config or {})
    return {
        "config": cfg,
        "args": gc.args_for(cfg),
        "command": gc.launch_command(cfg),
        "preview": gc.preview_command(cfg),
        "env": gc.env_for(cfg),
    }


def build_input_preview(config: dict[str, Any] | None = None,
                        view: str | None = None,
                        repo: str | Path | None = None,
                        task_dir: str | Path | None = None) -> dict[str, Any]:
    """Headless model input preview for the selected GUI config."""
    import gui_config as gc

    cfg = gc.coerce_config(config or {})
    return gc.build_input_preview(
        cfg, view=view,
        repo=Path(repo) if repo is not None else None,
        task_dir=Path(task_dir) if task_dir is not None else None)


def summarize_result(out_path: str | Path) -> dict[str, Any] | None:
    """Load and summarise a run result JSON file without any Qt dependency."""
    import gui_config as gc

    return gc.summarize_run_result(out_path)


def changed_files(ws: str | Path | None, task_dir: str | Path,
                  baseline_repo: str | Path | None = None) -> list[dict[str, Any]]:
    """List changed files for a workspace via the headless config service."""
    import gui_config as gc

    return gc.discover_changed_files(
        Path(ws) if ws is not None else None, Path(task_dir),
        baseline_repo=Path(baseline_repo) if baseline_repo is not None else None)


def file_diff(ws: str | Path | None, task_dir: str | Path, rel: str,
              baseline_repo: str | Path | None = None) -> dict[str, Any]:
    """Compute a unified diff for one changed file."""
    import gui_config as gc

    return gc.compute_diff(
        Path(ws) if ws is not None else None, Path(task_dir), rel,
        baseline_repo=Path(baseline_repo) if baseline_repo is not None else None)


def answers_for_questions(questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Build an empty answers template for pending clarification questions."""
    import gui_config as gc

    return gc.answers_template(questions)
