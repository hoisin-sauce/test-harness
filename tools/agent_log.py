"""Complete per-run agent transcript and action log.

Every model output (including optional reasoning/thought fields), every tool
request/result, edit application/rejection, test/gate/oracle/repair outcome and
run lifecycle event can be written to two files beside ``--out``:

    <out>.agent_log.jsonl   machine-readable, one complete entry per line
    <out>.agent_log.md      human-readable Markdown transcript

The Qt "Agent Log" tab tails the JSONL file live and lets the user filter,
read full entries, copy the transcript or export Markdown.  Nothing is
truncated here; best-effort no-op if a run did not configure logging.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import threading
import time
from pathlib import Path

_lock = threading.Lock()
_path: Path | None = None
_md_path: Path | None = None
_out_hint: str = ""
_seq = 0
# Per-thread configuration lets parallel attempts keep separate transcripts
# while the module still works without an explicit configure() call.
_local = threading.local()

ROLE_ORDER = ["system", "designer", "planner", "executor", "supervisor",
              "validator", "harness"]
KINDS = ["thought", "action", "system", "error"]


def paths_for_out(out_path: str | Path) -> tuple[Path, Path]:
    base = Path(out_path)
    return base.with_suffix(".agent_log.jsonl"), base.with_suffix(".agent_log.md")


def configure(out_path: str | Path | None = None, log_path: str | Path | None = None,
              md_path: str | Path | None = None) -> tuple[Path | None, Path | None]:
    """Select (and truncate) this run's agent-log files."""
    global _path, _md_path, _out_hint, _seq
    with _lock:
        lp = Path(log_path) if log_path else None
        mp = Path(md_path) if md_path else None
        hint = ""
        if out_path:
            d_lp, d_mp = paths_for_out(out_path)
            lp = lp or d_lp
            mp = mp or d_mp
            hint = str(out_path)
        if lp is None and os.environ.get("HARNESS_AGENT_LOG_PATH", "").strip():
            lp = Path(os.environ["HARNESS_AGENT_LOG_PATH"].strip())
        if mp is None and os.environ.get("HARNESS_AGENT_LOG_MD", "").strip():
            mp = Path(os.environ["HARNESS_AGENT_LOG_MD"].strip())
        _local.active = True
        _local.path = lp
        _local.md_path = mp
        _local.out_hint = hint
        _local.seq = 0
        _path, _md_path, _out_hint, _seq = lp, mp, hint, 0
        if lp is not None:
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text("", encoding="utf-8")
        if mp is not None:
            mp.parent.mkdir(parents=True, exist_ok=True)
            header = ["# Agent activity log", ""]
            if hint:
                header.append(f"- Run output: `{hint}`")
            header.append(f"- Started: {_dt.datetime.now().isoformat(timespec='seconds')}")
            header.append("")
            mp.write_text("\n".join(header), encoding="utf-8")
        return lp, mp


def _state() -> tuple[Path | None, Path | None]:
    if getattr(_local, "active", False):
        return _local.path, _local.md_path
    return _path, _md_path


def current_paths() -> tuple[Path | None, Path | None]:
    return _state()


def is_configured() -> bool:
    lp, mp = _state()
    return lp is not None or mp is not None


def _md_escape_block(text: str) -> str:
    text = str(text)
    if "```" in text:
        return "~~~~\n" + text + "\n~~~~"
    return "```\n" + text + "\n```"


def _render_markdown_entry(e: dict) -> str:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(e.get("ts") or 0)))
    role = str(e.get("role") or "harness")
    kind = str(e.get("kind") or "action")
    title = str(e.get("title") or "")
    lines = [f"## [{e.get('seq', 0)}] {ts} · {role.upper()} · {kind.upper()} · {title}", ""]
    if e.get("phase") not in (None, ""):
        lines.append(f"- Phase: {e['phase']}")
    if e.get("text"):
        lines.append("")
        lines.append(_md_escape_block(e["text"]))
        lines.append("")
    if e.get("data"):
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(e["data"], indent=1, default=str, ensure_ascii=False))
        lines.append("```")
        lines.append("")
    lines.append("")
    return "\n".join(lines)


def log(role: str, kind: str, title: str, text: str = "", phase=None,
        data: dict | None = None) -> dict | None:
    """Append one complete entry to the JSONL and Markdown logs."""
    lp, mp = _state()
    if lp is None and mp is None:
        return None
    with _lock:
        if getattr(_local, "active", False):
            _local.seq += 1
            seq = _local.seq
        else:
            global _seq
            _seq += 1
            seq = _seq
        entry = {
            "seq": seq,
            "ts": round(time.time(), 3),
            "role": str(role or "harness"),
            "kind": str(kind or "action"),
            "title": str(title or ""),
            "phase": phase,
            "text": "" if text is None else str(text),
            "data": data or {},
        }
        if lp is not None:
            try:
                with open(lp, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, default=str, ensure_ascii=False) + "\n")
                    fh.flush()
            except OSError:
                pass
        if mp is not None:
            try:
                with open(mp, "a", encoding="utf-8") as fh:
                    fh.write(_render_markdown_entry(entry))
                    fh.flush()
            except OSError:
                pass
        return entry


def _clean_reply(content, reasoning, timings) -> tuple[str, str, dict]:
    return ("" if content is None else str(content),
            "" if reasoning is None else str(reasoning),
            dict(timings or {}))


def log_model(role: str, stage: str, content, reasoning="", *, prompt_chars: int = 0,
              timings: dict | None = None, phase=None, extra: dict | None = None) -> list[dict]:
    """Log a model turn's complete output (and reasoning, when the server sends it)."""
    content, reasoning, timings = _clean_reply(content, reasoning, timings)
    e = dict(extra or {})
    if prompt_chars:
        e["prompt_chars"] = int(prompt_chars)
    if timings:
        e["timings"] = timings
    e.setdefault("stage", stage)
    entries: list[dict] = []
    if reasoning.strip():
        r = log(role, "thought", f"{stage} — reasoning", reasoning,
                phase=phase, data=dict(e))
        if r:
            entries.append(r)
    out = log(role, "thought", f"{stage} — output",
              content if content else "(empty output)", phase=phase, data=dict(e))
    if out:
        entries.append(out)
    try:
        import run_journal as _rj
        _rj.note_model(role, stage, content, reasoning, timings=timings,
                       phase=phase, extra=extra)
    except Exception:
        pass
    return entries


def log_action(role: str, title: str, text: str = "", *, phase=None,
               data: dict | None = None) -> dict | None:
    return log(role, "action", title, text, phase=phase, data=data)


def log_system(title: str, text: str = "", *, data: dict | None = None) -> dict | None:
    return log("harness", "system", title, text, data=data)


def log_error(role: str, title: str, text: str = "", *, phase=None,
              data: dict | None = None) -> dict | None:
    return log(role, "error", title, text, phase=phase, data=data)


def read_entries(path: str | Path) -> list[dict]:
    p = Path(path)
    out: list[dict] = []
    if not p.exists():
        return out
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def render_text(entries: list[dict]) -> str:
    """Plain-text transcript of entries (used by copy/export)."""
    blocks = []
    for e in entries:
        ts = time.strftime("%H:%M:%S", time.localtime(float(e.get("ts") or 0)))
        head = (f"[{e.get('seq', '?')}] {ts} {str(e.get('role', '')).upper()}/"
                f"{str(e.get('kind', '')).upper()} {e.get('title', '')}")
        if e.get("phase") not in (None, ""):
            head += f" (phase {e['phase']})"
        parts = [head]
        if e.get("text"):
            parts.append(str(e["text"]))
        if e.get("data"):
            parts.append(json.dumps(e["data"], indent=1, default=str, ensure_ascii=False))
        blocks.append("\n".join(parts))
    return "\n\n".join(blocks)


def render_markdown(entries: list[dict], title: str = "Agent activity log") -> str:
    lines = [f"# {title}", ""]
    for e in entries:
        lines.append(_render_markdown_entry(e).rstrip())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_markdown(path: str | Path, entries: list[dict], title: str = "Agent activity log") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_markdown(entries, title=title), encoding="utf-8")
    return p


def reset() -> None:
    global _path, _md_path, _out_hint, _seq
    with _lock:
        _path = None
        _md_path = None
        _out_hint = ""
        _seq = 0
        _local.active = False
        _local.path = None
        _local.md_path = None
        _local.out_hint = ""
        _local.seq = 0
