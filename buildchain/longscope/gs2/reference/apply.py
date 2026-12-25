from pathlib import Path
WS=Path("."); N=WS/"notes"
(N/"query.py").write_text(r"""from __future__ import annotations
def filter_notes(notes, expr):
    tokens = str(expr or "").split()
    out = []
    for n in notes:
        valid = True
        for tok in tokens:
            if ":" not in tok: raise ValueError(f"bad filter {tok!r}")
            key, val = tok.split(":", 1)
            if key == "tag":
                if str(val).strip().lower() not in [str(t).lower() for t in n.tags]:
                    valid = False
            elif key == "pinned":
                if str(val).lower() not in ("true", "false"): raise ValueError("bad pinned")
                if bool(n.pinned) != (str(val).lower() == "true"): valid = False
            elif key == "body":
                if str(val).lower() not in str(n.body).lower(): valid = False
            else:
                raise ValueError(f"unknown filter {key!r}")
        if valid: out.append(n)
    return out

def sort_notes(notes, key="id", reverse=False):
    notes = list(notes)
    if key == "id": kf = lambda n: (n.id,)
    elif key == "title": kf = lambda n: (str(n.title).lower(), n.id)
    elif key == "pinned": kf = lambda n: (bool(n.pinned), n.id)
    else: raise ValueError(f"unknown sort key {key!r}")
    return sorted(notes, key=kf, reverse=bool(reverse))
""", encoding="utf-8")
(N/"pages.py").write_text(r"""from __future__ import annotations
from .query import filter_notes, sort_notes
def page_notes(store, expr="", limit=2, cursor=None, sort="id", reverse=False):
    limit = int(limit)
    if limit <= 0: raise ValueError("limit must be positive")
    notes = sort_notes(filter_notes(store.list(), expr), key=sort, reverse=reverse)
    if cursor is not None:
        try: cid = int(cursor)
        except (TypeError, ValueError): raise ValueError("invalid cursor")
        if cid <= 0: raise ValueError("invalid cursor")
        notes = [n for n in notes if n.id > cid]
    page = notes[:limit]
    nxt = str(page[-1].id) if len(notes) > limit and page else None
    return page, nxt
""", encoding="utf-8")
(N/"audit.py").write_text(r"""from __future__ import annotations
import copy, hashlib, json
from dataclasses import replace
def _hash(seq, kind, data, prev):
    raw = json.dumps({"seq": seq, "kind": kind, "data": data, "prev": prev},
                     sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
def record_event(store, kind: str, data=None):
    log = getattr(store, "_audit", None)
    if log is None:
        log = []; store._audit = log
    seq = len(log) + 1
    prev = log[-1]["hash"] if log else "0" * 64
    data = {} if data is None else dict(data)
    ev = {"seq": seq, "kind": str(kind), "data": data, "prev": prev,
          "hash": _hash(seq, str(kind), data, prev)}
    log.append(ev); return seq
def audit_log(store):
    return [copy.deepcopy(e) for e in getattr(store, "_audit", [])]
def verify_chain(store):
    prev = "0" * 64
    for i, ev in enumerate(getattr(store, "_audit", []), 1):
        if ev.get("seq") != i or ev.get("prev") != prev: return False
        try: h = _hash(ev["seq"], ev["kind"], ev["data"], ev["prev"])
        except Exception: return False
        if ev.get("hash") != h: return False
        prev = h
    return True
""", encoding="utf-8")
(N/"__init__.py").write_text("""from __future__ import annotations
from .search import search_notes
from .store import Note, NoteStore
from .query import filter_notes, sort_notes
from .pages import page_notes
from .audit import record_event, audit_log, verify_chain
__all__ = ["Note", "NoteStore", "search_notes", "filter_notes", "sort_notes", "page_notes", "record_event", "audit_log", "verify_chain"]
""", encoding="utf-8")
