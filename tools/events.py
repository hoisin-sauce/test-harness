"""Live run events (JSONL) and pending alignment questions for the GUI.

The harness calls ``configure`` once per run, then ``emit`` and
``set_questions`` at meaningful checkpoints.  The Qt GUI tails the JSONL file
and renders pending questions while the run is still going.  All functions are
best-effort: a missing/unwritable event path must never fail a run.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

_lock = threading.Lock()
_events_path: Path | None = None
_questions_path: Path | None = None
# Per-thread paths so parallel attempts can stream separate event files.
_local = threading.local()


def configure(events_path=None, questions_path=None) -> None:
    """Set output paths for this run (truncating any previous files)."""
    global _events_path, _questions_path
    ep = Path(events_path) if events_path else None
    qp = Path(questions_path) if questions_path else None
    if ep is None:
        env = os.environ.get("HARNESS_EVENTS_PATH", "").strip()
        if env:
            ep = Path(env)
    if qp is None:
        env = os.environ.get("HARNESS_QUESTIONS_PATH", "").strip()
        if env:
            qp = Path(env)
    _local.active = True
    _local.events_path = ep
    _local.questions_path = qp
    _events_path, _questions_path = ep, qp
    for p in (ep, qp):
        if p is None:
            continue
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists():
                p.unlink()
        except OSError:
            pass


def _state() -> tuple[Path | None, Path | None]:
    if getattr(_local, "active", False):
        return _local.events_path, _local.questions_path
    return _events_path, _questions_path


def emit(event: str, **data) -> None:
    """Append one timestamped event to the JSONL stream."""
    ep, _ = _state()
    if ep is None:
        return
    rec = {"ts": round(time.time(), 3), "event": event, **data}
    try:
        with _lock, open(ep, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
    except OSError:
        pass


def questions_template(questions: list[dict]) -> dict:
    """Template accepted by design.load_clarifications and the GUI."""
    return {"clarifications": [
        {"id": q.get("id"), "question": q.get("text") or q.get("question", ""),
         "why": q.get("why", ""), "options": q.get("options") or [],
         "default": q.get("default"), "answer": ""}
        for q in (questions or [])]}


def set_questions(questions: list[dict], status: str = "pending",
                  path=None, answers: dict | None = None) -> None:
    """Write the pending-questions document and emit a questions event."""
    qs = list(questions or [])
    tpl = questions_template(qs)
    if answers:
        for entry in tpl["clarifications"]:
            entry["answer"] = str(answers.get(entry["id"], "") or "")
    payload = {
        "status": status,
        "questions": [
            {"id": q.get("id"), "text": q.get("text") or q.get("question", ""),
             "why": q.get("why", ""), "options": q.get("options") or [],
             "default": q.get("default"), "item": q.get("item"),
             "quote": q.get("quote", "")}
            for q in qs
        ],
        "clarifications": tpl["clarifications"],
    }
    _, qp = _state()
    target = Path(path) if path else qp
    if target is not None:
        try:
            target = Path(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        except OSError:
            pass
    emit("questions", status=status, count=len(qs),
         ids=[q.get("id") for q in qs],
         questions=payload["questions"], path=str(target) if target else "")
