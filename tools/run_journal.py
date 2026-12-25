"""Replayable run journal: baseline hash manifest, model states, file actions.

Every harness mutation is recorded as an action with per-file before/after
SHA-256 hashes and exact after-content bytes (UTF-8 text, or base64 for
non-UTF8/binary files), plus a unified diff when available.  A baseline snapshot
can be stored beside the journal so the run can be replayed from a verified
baseline and the resulting hashes checked with ``tools/replay_journal.py``.

Logging is best-effort: an unwritable journal never fails a run.

Parallel-thread limitation: journal configuration/state lives in thread-local
storage and is not inherited by worker threads.  Each thread that needs to
journal must call ``configure`` itself; records appended by different threads
to the same path are serialized by a lock but their sequence numbers and
manifests are independent, so a single shared journal across threads is not a
consistent snapshot.
"""
from __future__ import annotations

import base64
import difflib
import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path, PurePosixPath, PureWindowsPath

_IGNORE_DIRS = frozenset({".harness", ".git", ".hg", ".svn", ".venv",
                          ".pytest_cache", "__pycache__", ".hypothesis"})
_IGNORE_NAMES = frozenset({".gate-phase.log", ".gate-final.log"})

_lock = threading.RLock()
_local = threading.local()


def _safe_rel_path(raw: object) -> str | None:
    """Normalise a workspace-relative POSIX path or return None if unsafe."""
    if raw is None:
        return None
    s = str(raw).replace("\\", "/")
    if not s or s.startswith("/"):
        return None
    if len(s) >= 2 and s[1] == ":":
        return None
    try:
        if PureWindowsPath(s).drive or PurePosixPath(s).is_absolute():
            return None
    except (TypeError, ValueError):
        return None
    parts = s.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    return s


def _path_within(parent: Path, child: Path) -> bool:
    try:
        return Path(child).resolve(strict=False).is_relative_to(
            Path(parent).resolve(strict=False))
    except Exception:
        return False


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(str(text).encode("utf-8", "replace"))


def _sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _ignored(rel_parts: tuple[str, ...], name: str) -> bool:
    if any(p in _IGNORE_DIRS for p in rel_parts):
        return True
    if name in _IGNORE_NAMES or name.endswith(".pyc"):
        return True
    return False


def workspace_manifest(ws: str | Path) -> dict[str, str]:
    """Hash every non-control file in the workspace (POSIX relative paths)."""
    ws = Path(ws)
    out: dict[str, str] = {}
    if not ws.is_dir():
        return out
    for dirpath, dirnames, filenames in os.walk(ws):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORE_DIRS)
        base = Path(dirpath)
        for name in sorted(filenames):
            p = base / name
            try:
                rel = p.relative_to(ws).as_posix()
            except ValueError:
                continue
            if _ignored(tuple(rel.split("/")), name):
                continue
            h = _sha256_file(p)
            if h is not None:
                out[rel] = h
    return dict(sorted(out.items()))


def manifest_tree_hash(manifest: dict[str, str] | None) -> str:
    payload = json.dumps(manifest or {}, sort_keys=True, separators=(",", ":"))
    return _sha256_text(payload)


def _copy_ignore(_dirpath: str, names: list[str]) -> set[str]:
    return {n for n in names
            if n in _IGNORE_DIRS or n in _IGNORE_NAMES or n.endswith(".pyc")}


def _read_exact(path: Path) -> str:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return fh.read()


def _write_exact(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def _content_fields(path: Path) -> tuple[str | None, str | None, str | None]:
    """Return ``(text, base64, error)`` for a file's exact bytes."""
    try:
        return _read_exact(path), None, None
    except UnicodeError:
        try:
            data = path.read_bytes()
        except OSError as exc:
            return None, None, f"binary read failed: {exc}"
        return None, base64.b64encode(data).decode("ascii"), None
    except OSError as exc:
        return None, None, str(exc)


def _state():
    if not getattr(_local, "active", False):
        return None
    return _local


def configure(out_path: str | Path | None = None,
              journal_path: str | Path | None = None,
              baseline_dir: str | Path | None = None) -> Path | None:
    """Select this thread's journal output path (does not write yet)."""
    jp = Path(journal_path) if journal_path else None
    if jp is None and out_path:
        jp = Path(out_path).with_suffix(".journal.jsonl")
    bd = Path(baseline_dir) if baseline_dir else None
    if bd is None and jp is not None:
        bd = jp.with_suffix(".baseline")
    _local.active = True
    _local.path = jp
    _local.baseline_dir = bd
    _local.ws = None
    _local.manifest = {}
    _local.seq = 0
    _local.started = False
    _local.finished = False
    _local.disabled_reason = None
    return jp


def reset() -> None:
    _local.active = False
    _local.path = None
    _local.baseline_dir = None
    _local.ws = None
    _local.manifest = {}
    _local.seq = 0
    _local.started = False
    _local.finished = False
    _local.disabled_reason = None


def current_path() -> Path | None:
    st = _state()
    return st.path if st is not None else None


def _append(rec: dict) -> None:
    st = _state()
    if st is None or st.path is None:
        return
    try:
        st.path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, open(st.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
            fh.flush()
    except OSError:
        pass


def _next_seq(st) -> int:
    st.seq = int(st.seq) + 1
    return st.seq


def start(ws: str | Path, meta: dict | None = None) -> dict | None:
    """Record the baseline manifest (and snapshot) for a workspace."""
    st = _state()
    if st is None or st.path is None:
        return None
    ws = Path(ws)
    journal_error = None
    if _path_within(ws, st.path):
        journal_error = f"journal path is inside workspace; disabled: {st.path}"
        st.path = None
        st.disabled_reason = journal_error
    baseline_error = None
    if st.baseline_dir is not None and _path_within(ws, st.baseline_dir):
        baseline_error = f"baseline dir is inside workspace; snapshot disabled: {st.baseline_dir}"
        st.baseline_dir = None
    manifest = workspace_manifest(ws)
    tree = manifest_tree_hash(manifest)
    snapshot_path = ""
    snapshot_ok = None
    if st.baseline_dir is not None:
        try:
            bd = Path(st.baseline_dir)
            if bd.exists():
                shutil.rmtree(bd, ignore_errors=True)
            shutil.copytree(ws, bd, ignore=_copy_ignore)
            snap_manifest = workspace_manifest(bd)
            snapshot_ok = (snap_manifest == manifest)
            snapshot_path = str(bd)
        except Exception:
            snapshot_path = ""
            snapshot_ok = False
    if st.path is not None:
        try:
            st.path.parent.mkdir(parents=True, exist_ok=True)
            st.path.write_text("", encoding="utf-8")
        except OSError:
            pass
    st.ws = ws
    st.manifest = dict(manifest)
    st.seq = 0
    st.started = True
    st.finished = False
    rec = {"type": "run_start", "seq": 0, "ts": round(time.time(), 3),
           "workspace": str(ws), "baseline_manifest": manifest,
           "baseline_tree_sha256": tree,
           "baseline_snapshot": snapshot_path,
           "baseline_snapshot_verified": snapshot_ok,
           "meta": meta or {}}
    _append(rec)
    out = {"manifest": manifest, "tree_sha256": tree,
           "baseline_snapshot": snapshot_path}
    if journal_error:
        out["journal_error"] = journal_error
    if baseline_error:
        out["baseline_error"] = baseline_error
    return out


def _change_record(ws: Path, rel: str, before_sha: str | None,
                   after_sha: str | None, *, old_src: str | None = None,
                   after_content: str | None = None,
                   after_content_b64: str | None = None,
                   content_error: str | None = None) -> dict:
    diff = ""
    if old_src is not None and after_content is not None:
        try:
            diff = "".join(difflib.unified_diff(
                old_src.splitlines(True), after_content.splitlines(True),
                fromfile=f"a/{rel}", tofile=f"b/{rel}"))
        except Exception:
            diff = ""
    rec = {"path": rel, "before_sha256": before_sha,
           "after_sha256": after_sha, "diff": diff,
           "after_content": after_content}
    if after_content_b64 is not None:
        rec["after_content_b64"] = after_content_b64
    if content_error:
        rec["content_error"] = str(content_error)[:200]
    return rec


def record_file_action(ws: str | Path, rels: list[str] | str, *,
                       actor: str = "model", reason: str = "",
                       phase=None, stage=None,
                       old_sources: dict[str, str | None] | None = None,
                       extra: dict | None = None) -> dict | None:
    """Record changes already written to the workspace for ``rels``.

    Hashes are taken from the on-disk bytes; ``after_content`` is exact text
    (newlines preserved) or ``after_content_b64`` for non-UTF8/binary files, so
    replay reproduces the same hashes.
    """
    st = _state()
    if st is None or st.path is None or not getattr(st, "started", False):
        return None
    ws = Path(ws)
    if isinstance(rels, str):
        rels = [rels]
    old_sources = old_sources or {}
    changes = []
    for raw in rels:
        rel = _safe_rel_path(raw)
        if rel is None:
            continue
        p = ws / rel
        if not _path_within(ws, p):
            continue
        before_sha = (st.manifest or {}).get(rel)
        after_content = after_content_b64 = content_error = None
        if p.is_file():
            try:
                after_sha = _sha256_file(p)
            except OSError:
                after_sha = None
            if after_sha is None:
                # A hash read error is not evidence that the file was deleted.
                continue
            after_content, after_content_b64, content_error = _content_fields(p)
        elif p.exists():
            # Directories / special files are not journaled as file deletions.
            continue
        else:
            after_sha = None
        if before_sha == after_sha:
            # still record if the caller explicitly reports a mutation? no-op
            # edits should not exist; skip identical hashes only when both same
            continue
        changes.append(_change_record(
            ws, rel, before_sha, after_sha,
            old_src=old_sources.get(rel), after_content=after_content,
            after_content_b64=after_content_b64,
            content_error=content_error))
        if after_sha is None:
            st.manifest.pop(rel, None)
        else:
            st.manifest[rel] = after_sha
    if not changes:
        return None
    seq = _next_seq(st)
    rec = {"type": "action", "seq": seq, "ts": round(time.time(), 3),
           "actor": actor, "reason": reason, "phase": phase, "stage": stage,
           "changes": changes,
           "state_sha256": manifest_tree_hash(st.manifest),
           "extra": extra or {}}
    _append(rec)
    return rec


def record_delete(ws: str | Path, rel: str, *, actor: str = "harness",
                  reason: str = "", phase=None, stage=None) -> dict | None:
    """Record a file deletion (call *before* or *after* unlink; content unused)."""
    st = _state()
    if st is None or st.path is None or not getattr(st, "started", False):
        return None
    ws = Path(ws)
    rel_n = _safe_rel_path(rel)
    if rel_n is None:
        return None
    p = ws / rel_n
    if not _path_within(ws, p):
        return None
    before_sha = (st.manifest or {}).get(rel_n)
    if before_sha is None and p.is_file():
        try:
            before_sha = _sha256_file(p)
        except OSError:
            before_sha = None
        if before_sha is None:
            return None
    if before_sha is None:
        return None
    change = _change_record(ws, rel_n, before_sha, None,
                            old_src=None, after_content=None)
    st.manifest.pop(rel_n, None)
    seq = _next_seq(st)
    rec = {"type": "action", "seq": seq, "ts": round(time.time(), 3),
           "actor": actor, "reason": reason, "phase": phase, "stage": stage,
           "changes": [change], "state_sha256": manifest_tree_hash(st.manifest),
           "extra": {}}
    _append(rec)
    return rec


def record_tree_sync(ws: str | Path, before_manifest: dict[str, str], *,
                     actor: str = "harness", reason: str = "",
                     phase=None, stage=None) -> dict | None:
    """Record all differences between ``before_manifest`` and current workspace."""
    st = _state()
    if st is None or st.path is None or not getattr(st, "started", False):
        return None
    ws = Path(ws)
    after = workspace_manifest(ws)
    changed: list[dict] = []
    for rel in sorted(set(before_manifest) | set(after)):
        safe = _safe_rel_path(rel)
        if safe is None or safe != rel:
            continue
        b = before_manifest.get(rel)
        a = after.get(rel)
        if b == a:
            continue
        p = ws / rel
        if b is not None and a is None and p.exists():
            # Still present but not hashed: a read/hash failure, not a deletion.
            continue
        content = after_content_b64 = content_error = None
        if a is not None:
            content, after_content_b64, content_error = _content_fields(p)
        changed.append({"path": rel, "before_sha256": b, "after_sha256": a,
                        "diff": "", "after_content": content,
                        **({"after_content_b64": after_content_b64}
                           if after_content_b64 is not None else {}),
                        **({"content_error": content_error[:200]}
                           if content_error else {})})
    if not changed:
        return None
    st.manifest = dict(after)
    seq = _next_seq(st)
    rec = {"type": "action", "seq": seq, "ts": round(time.time(), 3),
           "actor": actor, "reason": reason, "phase": phase, "stage": stage,
           "changes": changed, "state_sha256": manifest_tree_hash(st.manifest),
           "extra": {"tree_sync": True}}
    _append(rec)
    return rec


def note_model(role: str, stage: str, content: str, reasoning: str = "", *,
               timings: dict | None = None, phase=None,
               extra: dict | None = None) -> dict | None:
    """Record a model state snapshot linked to the current workspace state."""
    st = _state()
    if st is None or st.path is None or not getattr(st, "started", False):
        return None
    seq = _next_seq(st)
    rec = {"type": "model_state", "seq": seq, "ts": round(time.time(), 3),
           "role": role, "stage": stage, "phase": phase,
           "content_sha256": _sha256_text(content or ""),
           "reasoning_sha256": _sha256_text(reasoning or ""),
           "content": content or "", "reasoning": reasoning or "",
           "timings": timings or {},
           "workspace_tree_sha256": manifest_tree_hash(st.manifest),
           "extra": extra or {}}
    _append(rec)
    return rec


def finish(result: dict | None = None) -> dict | None:
    st = _state()
    if st is None or st.path is None or not getattr(st, "started", False):
        return None
    if getattr(st, "finished", False):
        return None
    st.finished = True
    rec = {"type": "run_end", "seq": _next_seq(st), "ts": round(time.time(), 3),
           "final_manifest": dict(st.manifest or {}),
           "final_tree_sha256": manifest_tree_hash(st.manifest or {}),
           "result": result or {}}
    _append(rec)
    return rec
