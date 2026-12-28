"""Historical run restore-point discovery and selection.

Journals written by ``run_journal`` contain a baseline snapshot, file-action
records with hash chains, and model-state records.  This module turns those
records into inspectable restore points and translates friendly selectors
(``phase:2:start``, ``phase:2:gate``, ``action:7``) into the replay stop
arguments used by ``replay_journal``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class RestoreError(ValueError):
    """Raised for missing or malformed restore sources/selectors."""


_PHASE_AT_RE = re.compile(r"^phase:(\d+):(start|gate|end)$")
_ACTION_AT_RE = re.compile(r"^action:(\d+)$")


def _int_phase(value: object) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _read_records(journal_path: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]], int]:
    try:
        text = journal_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise RestoreError(f"cannot read journal {journal_path}: {exc}") from exc
    start: dict[str, Any] | None = None
    records: list[dict[str, Any]] = []
    malformed = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except (ValueError, TypeError):
            malformed += 1
            continue
        if not isinstance(rec, dict):
            malformed += 1
            continue
        if rec.get("type") == "run_start":
            start = rec
        records.append(rec)
    return start, records, malformed


def sibling_baseline(journal_path: Path) -> Path | None:
    name = journal_path.name
    if name.endswith(".jsonl"):
        return journal_path.with_name(name[:-len(".jsonl")] + ".baseline")
    return None


def resolve_baseline(journal_path: Path, start: dict[str, Any] | None,
                     baseline: str | Path | None = None) -> tuple[Path | None, str]:
    """Resolve a baseline snapshot path without assuming machine layout."""
    if baseline:
        explicit = Path(baseline)
        if not explicit.is_absolute():
            explicit = (Path.cwd() / explicit).resolve()
        return explicit, "argument"
    snap = str((start or {}).get("baseline_snapshot") or "")
    if snap:
        candidate = Path(snap)
        if not candidate.is_absolute():
            candidate = (journal_path.parent / candidate).resolve()
        if candidate.is_dir():
            return candidate, "journal"
        sibling = sibling_baseline(journal_path)
        if sibling is not None and sibling.is_dir():
            return sibling.resolve(), "sibling"
        return candidate, "journal-missing"
    sibling = sibling_baseline(journal_path)
    if sibling is not None and sibling.is_dir():
        return sibling.resolve(), "sibling"
    return None, "missing"


def _phase_metadata(records: list[dict[str, Any]]) -> tuple[
        list[dict[str, Any]], list[dict[str, Any]]]:
    """Infer phase boundaries from model-state phase labels and action seqs."""
    current_phase: int | None = None
    phases: dict[int, dict[str, Any]] = {}
    actions: list[dict[str, Any]] = []

    def ensure(pid: int) -> dict[str, Any]:
        return phases.setdefault(pid, {
            "id": pid,
            "first_seq": None,
            "last_seq": None,
            "model_states": 0,
            "actions": [],
        })

    for rec in records:
        rtype = rec.get("type")
        seq = rec.get("seq")
        try:
            seq_int = int(seq)
        except (TypeError, ValueError):
            seq_int = None
        if rtype == "model_state":
            pid = _int_phase(rec.get("phase"))
            if pid is not None:
                current_phase = pid
                item = ensure(pid)
                item["model_states"] += 1
                if seq_int is not None:
                    item["first_seq"] = seq_int if item["first_seq"] is None else min(item["first_seq"], seq_int)
                    item["last_seq"] = seq_int if item["last_seq"] is None else max(item["last_seq"], seq_int)
            continue
        if rtype != "action":
            continue
        assigned = current_phase
        if assigned is None:
            reason = str(rec.get("reason") or "")
            m = re.search(r"phase(\d+)", reason)
            if m:
                assigned = int(m.group(1))
        action = {
            "seq": seq_int,
            "phase": assigned,
            "actor": rec.get("actor"),
            "reason": rec.get("reason"),
            "files": [c.get("path") for c in (rec.get("changes") or [])
                      if isinstance(c, dict)],
        }
        actions.append(action)
        if assigned is not None and seq_int is not None:
            item = ensure(assigned)
            item["actions"].append(seq_int)
            item["first_seq"] = seq_int if item["first_seq"] is None else min(item["first_seq"], seq_int)
            item["last_seq"] = seq_int if item["last_seq"] is None else max(item["last_seq"], seq_int)

    action_seqs = sorted(a["seq"] for a in actions if a["seq"] is not None)
    ordered = sorted(phases.values(), key=lambda item: item["id"])
    points: list[dict[str, Any]] = []
    for idx, phase in enumerate(ordered):
        pid = phase["id"]
        start_seq = phase["first_seq"]
        next_start = ordered[idx + 1]["first_seq"] if idx + 1 < len(ordered) else None
        if next_start is not None:
            cutoff = max((seq for seq in action_seqs if seq < next_start), default=None)
            gate_stop_before = next_start
            gate_stop_after = None
        else:
            cutoff = max(action_seqs, default=None)
            gate_stop_before = None
            gate_stop_after = cutoff if cutoff is not None else 0
        points.append({
            "id": pid,
            "first_seq": start_seq,
            "last_seq": phase["last_seq"],
            "model_states": phase["model_states"],
            "actions": sorted(phase["actions"]),
            "start": {
                "selector": f"phase:{pid}:start",
                "stop_before": start_seq,
                "stop_after": None,
                "phase": pid,
                "repair_only": False,
            },
            "gate": {
                "selector": f"phase:{pid}:gate",
                "stop_before": gate_stop_before,
                "stop_after": gate_stop_after,
                "phase": pid,
                "repair_only": True,
                "cutoff_action": cutoff,
            },
        })
    return points, actions


def inspect_journal(
    journal_path: str | Path,
    *,
    baseline: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect a journal and return its metadata plus restore points."""
    path = Path(journal_path)
    if not path.is_file():
        raise RestoreError(f"journal not found: {path}")
    start, records, malformed = _read_records(path)
    if start is None:
        raise RestoreError(f"journal has no run_start record: {path}")
    meta = start.get("meta") if isinstance(start.get("meta"), dict) else {}
    task = str(meta.get("task") or "").strip()
    baseline_path, baseline_source = resolve_baseline(path, start, baseline)
    phase_points, actions = _phase_metadata(records)
    run_end = next((r for r in reversed(records) if r.get("type") == "run_end"), None)
    model_states = sum(1 for r in records if r.get("type") == "model_state")
    return {
        "task": task or None,
        "journal": str(path.resolve()),
        "baseline": str(baseline_path.resolve()) if baseline_path is not None else None,
        "baseline_source": baseline_source,
        "baseline_exists": bool(baseline_path is not None and baseline_path.is_dir()),
        "actions_total": len(actions),
        "model_states": model_states,
        "malformed_lines": malformed,
        "has_run_end": run_end is not None,
        "run_end": run_end if isinstance(run_end, dict) else None,
        "actions": actions,
        "phases": phase_points,
    }


def find_journals(source: str | Path) -> list[Path]:
    """Find task journals in a journal/result file or run directory."""
    path = Path(source)
    if not path.exists():
        raise RestoreError(f"restore source not found: {path}")
    if path.is_file():
        if path.name.endswith(".jsonl"):
            return [path]
        if path.suffix == ".json":
            candidate = path.with_name(path.stem + ".journal.jsonl")
            if candidate.is_file():
                return [candidate]
            raise RestoreError(
                f"result file has no sibling journal: {candidate}")
        raise RestoreError(f"restore source is not a journal: {path}")
    direct = sorted(path.glob("*.journal.jsonl"))
    if direct:
        return direct
    nested = sorted(path.rglob("*.journal.jsonl"))
    if nested:
        return nested
    raise RestoreError(f"no *.journal.jsonl found under: {path}")


def resolve_restore_sources(
    source: str | Path,
    *,
    task: str | None = None,
    baseline: str | Path | None = None,
) -> list[dict[str, Any]]:
    journals = find_journals(source)
    infos: list[dict[str, Any]] = []
    for journal in journals:
        info = inspect_journal(journal, baseline=baseline)
        if task and info.get("task") != task:
            continue
        infos.append(info)
    if not infos:
        shown = ", ".join(sorted({str(i.get("task")) for i in
                                  [inspect_journal(j) for j in journals]}))
        raise RestoreError(
            f"no restore journal for task {task!r} under {source} "
            f"(available: {shown or 'none'})")
    return infos


def parse_restore_at(info: dict[str, Any], selector: str) -> dict[str, Any]:
    selector = str(selector or "").strip()
    m = _PHASE_AT_RE.match(selector)
    if m:
        pid = int(m.group(1))
        which = m.group(2)
        phase = next((p for p in info.get("phases") or []
                      if int(p.get("id")) == pid), None)
        if phase is None:
            available = ", ".join(str(p.get("id")) for p in info.get("phases") or [])
            raise RestoreError(
                f"phase {pid} not found in journal (available: {available or 'none'})")
        point = dict(phase["gate"] if which in ("gate", "end") else phase["start"])
        point["selector"] = selector
        return point
    m = _ACTION_AT_RE.match(selector)
    if m:
        seq = int(m.group(1))
        return {
            "selector": selector,
            "stop_before": None,
            "stop_after": seq,
            "phase": None,
            "repair_only": False,
        }
    raise RestoreError(
        f"invalid --restore-at selector {selector!r}; expected "
        "'phase:<id>:start', 'phase:<id>:gate', or 'action:<seq>'")


def select_restore_point(
    info: dict[str, Any],
    *,
    restore_at: str | None = None,
    stop_before: int | None = None,
    stop_after: int | None = None,
    phase: int | None = None,
    repair_only: bool = False,
) -> dict[str, Any]:
    if restore_at is not None and (stop_before is not None or stop_after is not None):
        raise RestoreError(
            "--restore-at cannot be combined with --stop-before/--stop-after")
    if restore_at is not None:
        point = parse_restore_at(info, restore_at)
    else:
        if stop_before is not None and stop_before < 0:
            raise RestoreError("--stop-before must be non-negative")
        if stop_after is not None and stop_after < 0:
            raise RestoreError("--stop-after must be non-negative")
        point = {
            "selector": None,
            "stop_before": stop_before,
            "stop_after": stop_after,
            "phase": None,
            "repair_only": bool(repair_only),
        }
    if phase is not None:
        point["phase"] = int(phase)
    elif point.get("phase") is None:
        point["phase"] = None
    point["repair_only"] = bool(point.get("repair_only") or repair_only)
    return point
