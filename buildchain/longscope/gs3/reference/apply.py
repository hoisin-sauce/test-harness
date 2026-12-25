from pathlib import Path
WS=Path("."); N=WS/"notes"
(N/"batch.py").write_text(r"""from __future__ import annotations
from dataclasses import replace
def _note_dict(raw):
    return {"id": int(raw["id"]), "title": str(raw["title"]), "body": str(raw["body"]),
            "tags": sorted({str(t).strip() for t in (raw.get("tags") or ()) if str(t).strip()}),
            "pinned": bool(raw.get("pinned", False))}
def apply_batch(store, ops):
    if not isinstance(ops, (list, tuple)): raise ValueError("ops must be a list")
    work = {i: n for i, n in store._notes.items()}
    nxt = store._next_id
    ids = []
    for op in ops:
        if not isinstance(op, dict) or "op" not in op: raise ValueError("bad op")
        kind = op["op"]
        if kind == "add":
            if "title" not in op: raise ValueError("title required")
            nid = int(op.get("id", nxt))
            if nid in work or nid < 1: raise ValueError("id collision")
            from .store import Note
            title = str(op["title"]).strip()
            tags = tuple(sorted({str(t).strip() for t in (op.get("tags") or ()) if str(t).strip()}))
            work[nid] = Note(id=nid, title=title, body=str(op.get("body", "")), tags=tags, pinned=bool(op.get("pinned", False)))
            nxt = max(nxt, nid + 1); ids.append(nid)
        elif kind == "update":
            nid = int(op.get("id", 0))
            if nid not in work: raise ValueError("unknown id")
            n = work[nid]
            tags = n.tags if "tags" not in op else tuple(sorted({str(t).strip() for t in (op.get("tags") or ()) if str(t).strip()}))
            work[nid] = replace(n,
                title=n.title if "title" not in op else str(op["title"]).strip(),
                body=n.body if "body" not in op else str(op["body"]),
                tags=tags,
                pinned=n.pinned if "pinned" not in op else bool(op["pinned"]))
            ids.append(nid)
        elif kind == "delete":
            nid = int(op.get("id", 0))
            if nid not in work: raise ValueError("unknown id")
            del work[nid]; ids.append(nid)
        else: raise ValueError(f"unknown op {kind!r}")
    store._notes = work; store._next_id = nxt
    return ids
""", encoding="utf-8")
(N/"snapshot.py").write_text(r"""from __future__ import annotations
import json
from .store import Note
def snapshot(store):
    rows = []
    for n in sorted(store._notes.values(), key=lambda x: x.id):
        rows.append({"id": n.id, "title": n.title, "body": n.body,
                     "tags": sorted(n.tags), "pinned": bool(n.pinned)})
    return {"version": 1, "notes": rows}
def restore(store, snap):
    if not isinstance(snap, dict) or snap.get("version") != 1: raise ValueError("bad snapshot")
    notes = {}
    for raw in snap.get("notes") or []:
        nid = int(raw["id"])
        if nid in notes or nid < 1: raise ValueError("bad snapshot id")
        notes[nid] = Note(id=nid, title=str(raw["title"]), body=str(raw["body"]),
                          tags=tuple(sorted(set(raw.get("tags") or ()))), pinned=bool(raw.get("pinned", False)))
    store._notes = notes; store._next_id = (max(notes) + 1) if notes else 1
def _by_id(snap): return {int(n["id"]): n for n in (snap or {}).get("notes") or []}
def diff_snapshots(a, b):
    A, B = _by_id(a), _by_id(b)
    added = sorted(set(B) - set(A)); removed = sorted(set(A) - set(B))
    changed = sorted(i for i in set(A) & set(B) if json.dumps(A[i], sort_keys=True) != json.dumps(B[i], sort_keys=True))
    return {"added": added, "removed": removed, "changed": changed}
""", encoding="utf-8")
(N/"merge.py").write_text(r"""from __future__ import annotations
import copy, json
from .snapshot import diff_snapshots
def _key(n): return json.dumps(n, sort_keys=True, separators=(",", ":"))
def merge_snapshots(base, local, remote):
    base = copy.deepcopy(base or {}); local = copy.deepcopy(local or {}); remote = copy.deepcopy(remote or {})
    B = {int(n["id"]): n for n in base.get("notes") or []}
    L = {int(n["id"]): n for n in local.get("notes") or []}
    R = {int(n["id"]): n for n in remote.get("notes") or []}
    merged = {}; conflicts = []
    for nid in sorted(set(B) | set(L) | set(R)):
        b, l, r = B.get(nid), L.get(nid), R.get(nid)
        if l == r: chosen = l
        elif l == b: chosen = r
        elif r == b: chosen = l
        else:
            conflicts.append({"id": nid, "kind": "conflict"})
            chosen = l
        if chosen is not None: merged[nid] = chosen
    state = copy.deepcopy(local if "version" in local else base)
    state["version"] = 1; state["notes"] = [merged[i] for i in sorted(merged)]
    return {"state": state, "conflicts": conflicts,
            "applied": sorted(set(merged) ^ set(L)) + []}
""", encoding="utf-8")
(N/"__init__.py").write_text("""from __future__ import annotations
from .search import search_notes
from .store import Note, NoteStore
from .batch import apply_batch
from .snapshot import snapshot, restore, diff_snapshots
from .merge import merge_snapshots
__all__ = ["Note", "NoteStore", "search_notes", "apply_batch", "snapshot", "restore", "diff_snapshots", "merge_snapshots"]
""", encoding="utf-8")
