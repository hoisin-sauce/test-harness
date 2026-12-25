"""Phase-scoped test selection and planner alignment helpers."""
from __future__ import annotations

import copy


def _path_list(value) -> list[str]:
    if isinstance(value, str):
        s = value.strip()
        return [s] if s else []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                rel = item.strip().replace("\\", "/").lstrip("/")
                if rel and rel not in out:
                    out.append(rel)
        return out
    return []


def phase_visible_test_paths(task: dict | None, ph: dict | None) -> list[str]:
    """Visible test paths relevant to one phase (mapping-aware, legacy-compatible)."""
    task = task or {}
    ph = ph or {}
    pid = ph.get("id")
    mapping = task.get("phase_tests_by_phase")
    selected: list[str] = []
    mapped = False
    if isinstance(mapping, dict) and pid is not None:
        for key, value in mapping.items():
            if str(key) == str(pid):
                selected = _path_list(value)
                mapped = True
                break
    if not selected:
        selected = _path_list(task.get("phase_tests"))
    if not mapped:
        for rel in _path_list(task.get("visible_test_paths")):
            if rel not in selected:
                selected.append(rel)
    return selected


def align_plan_to_task_phases(planned: dict, task_phases: list[dict]) -> tuple[dict, bool]:
    """Keep model plan phases aligned with supplied task phases.

    Returns ``(planned, changed)``. When returned phases have the same IDs in
    the same order, supplied goals/files/dependencies are merged for missing
    fields; otherwise the supplied phase list is authoritative.
    """
    if not isinstance(planned, dict) or not task_phases:
        return planned, False
    supplied = [p for p in task_phases if isinstance(p, dict) and p.get("id") is not None]
    if not supplied:
        return planned, False
    returned = planned.get("phases")
    changed = False
    if not isinstance(returned, list) or len(returned) != len(supplied):
        new_plan = dict(planned)
        new_plan["phases"] = copy.deepcopy(supplied)
        return new_plan, True
    merged: list[dict] = []
    supplied_ids = [str(p.get("id")) for p in supplied]
    returned_ids = [str(p.get("id")) if isinstance(p, dict) else None
                    for p in returned]
    if returned_ids != supplied_ids:
        new_plan = dict(planned)
        new_plan["phases"] = copy.deepcopy(supplied)
        return new_plan, True
    for got, want in zip(returned, supplied):
        row = dict(got) if isinstance(got, dict) else {}
        if not str(row.get("goal") or "").strip() and want.get("goal"):
            row["goal"] = want.get("goal")
            changed = True
        got_files = _path_list(row.get("files"))
        want_files = _path_list(want.get("files"))
        missing = [f for f in want_files if f not in got_files]
        if missing:
            row["files"] = got_files + missing
            changed = True
        elif "files" not in row and want_files:
            row["files"] = want_files
            changed = True
        if row.get("depends_on") is None and want.get("depends_on") is not None:
            row["depends_on"] = list(want.get("depends_on") or [])
            changed = True
        merged.append(row)
    if changed:
        new_plan = dict(planned)
        new_plan["phases"] = merged
        return new_plan, True
    return planned, False
