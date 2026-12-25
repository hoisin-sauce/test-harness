from pathlib import Path
WS=Path(".")
N=WS/"notes"
N.mkdir(parents=True, exist_ok=True)
(N/"store.py").write_text('''"""In-memory note store with simple stable ids and graph/revision state."""
from __future__ import annotations
from dataclasses import dataclass, field, replace

@dataclass(frozen=True)
class Note:
    id: int
    title: str
    body: str
    tags: tuple[str, ...] = field(default_factory=tuple)
    pinned: bool = False

class NoteStore:
    def __init__(self) -> None:
        self._notes: dict[int, Note] = {}
        self._next_id = 1
        self._links: set[tuple[int, int]] = set()
        self._revisions: dict[int, list[dict]] = {}

    def add(self, title: str, body: str = "", *, tags=(), pinned: bool = False) -> Note:
        note = Note(id=self._next_id, title=str(title).strip(), body=str(body),
                    tags=tuple(str(t) for t in (tags or ()) if str(t).strip()),
                    pinned=bool(pinned))
        self._notes[note.id] = note; self._next_id += 1
        self._revisions.setdefault(note.id, [])
        return note

    def get(self, note_id: int) -> Note | None:
        return self._notes.get(int(note_id))

    def list(self, *, tag: str | None = None) -> list[Note]:
        notes = sorted(self._notes.values(), key=lambda n: (not n.pinned, n.id))
        if tag is None:
            return notes
        return [n for n in notes if tag in n.tags]

    def delete(self, note_id: int) -> bool:
        nid = int(note_id)
        if nid not in self._notes:
            return False
        del self._notes[nid]
        self._links = {(a, b) for (a, b) in self._links if a != nid and b != nid}
        self._revisions.pop(nid, None)
        return True

    def __len__(self) -> int:
        return len(self._notes)

    def _put(self, note: Note) -> Note:
        self._notes[note.id] = note
        self._next_id = max(self._next_id, note.id + 1)
        return note
''', encoding="utf-8")
(N/"links.py").write_text('''"""Directed note links with cascade cleanup."""
from __future__ import annotations
def _check(store, i):
    if store.get(int(i)) is None: raise ValueError(f"unknown note {i}")
def link(store, source_id: int, target_id: int) -> bool:
    s, t = int(source_id), int(target_id)
    _check(store, s); _check(store, t)
    if s == t: raise ValueError("self link")
    if (s, t) in store._links: return False
    store._links.add((s, t)); return True
def unlink(store, source_id: int, target_id: int) -> bool:
    s, t = int(source_id), int(target_id)
    _check(store, s); _check(store, t)
    if s == t: raise ValueError("self link")
    key = (s, t)
    if key in store._links:
        store._links.remove(key); return True
    return False
def outlinks(store, note_id: int) -> tuple[int, ...]:
    return tuple(sorted(b for a, b in store._links if a == int(note_id)))
def backlinks(store, note_id: int) -> tuple[int, ...]:
    return tuple(sorted(a for a, b in store._links if b == int(note_id)))
''', encoding="utf-8")
(N/"tags.py").write_text('''"""Normalised hierarchical slash tags and store helpers."""
from __future__ import annotations
from dataclasses import replace
def normalize_tag(tag: str) -> str:
    raw = str(tag or "").strip().lower()
    if not raw: raise ValueError("empty tag")
    parts = [p.strip() for p in raw.split("/")]
    if any(not p for p in parts): raise ValueError(f"invalid tag {tag!r}")
    return "/".join(parts)
def _norm_tags(tags):
    out = []
    for t in tags or ():
        try: n = normalize_tag(t)
        except ValueError: continue
        if n not in out: out.append(n)
    return tuple(sorted(out))
def add_tag(store, note_id: int, tag: str):
    note = store.get(note_id)
    if note is None: raise ValueError("unknown note")
    n = normalize_tag(tag)
    tags = _norm_tags(note.tags)
    if n not in tags: tags = tuple(sorted(tags + (n,)))
    return store._put(replace(note, tags=tags))
def remove_tag(store, note_id: int, tag: str):
    note = store.get(note_id)
    if note is None: raise ValueError("unknown note")
    try: n = normalize_tag(tag)
    except ValueError: return note
    tags = tuple(t for t in _norm_tags(note.tags) if t != n)
    return store._put(replace(note, tags=tags))
def rename_tag(store, old_prefix: str, new_prefix: str) -> int:
    old = normalize_tag(old_prefix); new = normalize_tag(new_prefix)
    changed = 0
    for note in list(store.list()):
        hits = [t for t in _norm_tags(note.tags) if t == old or t.startswith(old + "/")]
        if not hits: continue
        tags = []
        for t in _norm_tags(note.tags):
            if t == old or t.startswith(old + "/"):
                t = new + t[len(old):]
            if t not in tags: tags.append(t)
        store._put(replace(note, tags=tuple(sorted(tags))))
        changed += 1
    return changed
def by_tag(store, tag: str) -> tuple[int, ...]:
    want = normalize_tag(tag)
    out = []
    for note in store.list():
        for t in _norm_tags(note.tags):
            if t == want or t.startswith(want + "/"):
                out.append(note.id); break
    return tuple(sorted(out))
''', encoding="utf-8")
(N/"revisions.py").write_text('''"""Revision snapshots, update, history and restore."""
from __future__ import annotations
from dataclasses import replace
from .tags import _norm_tags
def _snap(note):
    return {"title": note.title, "body": note.body,
            "tags": list(note.tags), "pinned": note.pinned}
def update_note(store, note_id: int, *, title=None, body=None, tags=None, pinned=None):
    note = store.get(note_id)
    if note is None: raise ValueError("unknown note")
    hist = store._revisions.setdefault(note.id, [])
    hist.append(_snap(note))
    new_tags = note.tags if tags is None else _norm_tags(tags)
    new = replace(note,
                  title=note.title if title is None else str(title).strip(),
                  body=note.body if body is None else str(body),
                  tags=new_tags,
                  pinned=note.pinned if pinned is None else bool(pinned))
    return store._put(new)
def history(store, note_id: int) -> list[dict]:
    if int(note_id) not in store._notes: raise ValueError("unknown note")
    return [{"title": h["title"], "body": h["body"],
             "tags": list(h.get("tags") or []), "pinned": bool(h.get("pinned", False))}
            for h in store._revisions.get(int(note_id), [])]
def restore(store, note_id: int, index: int):
    note = store.get(note_id)
    if note is None: raise ValueError("unknown note")
    hist = store._revisions.get(int(note_id), [])
    if index < 0 or index >= len(hist): raise IndexError("bad revision")
    snap = hist[index]
    hist.append(_snap(note))
    new = replace(note, title=snap["title"], body=snap["body"],
                  tags=tuple(snap["tags"]), pinned=bool(snap["pinned"]))
    return store._put(new)
''', encoding="utf-8")
(N/"export.py").write_text('''"""Deterministic JSON/markdown export and import."""
from __future__ import annotations
import json
from .store import Note, NoteStore
def to_json(store) -> str:
    notes = []
    for n in sorted(store.list(), key=lambda x: x.id):
        notes.append({"id": n.id, "title": n.title, "body": n.body,
                      "tags": list(sorted(n.tags)), "pinned": bool(n.pinned),
                      "revisions": [dict(r) for r in store._revisions.get(n.id, [])]})
    obj = {"version": 1, "notes": notes,
           "links": [[a, b] for a, b in sorted(store._links)]}
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))
def from_json(text: str) -> NoteStore:
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        raise ValueError("unsupported export")
    if not isinstance(obj, dict) or obj.get("version") != 1:
        raise ValueError("unsupported export")
    if not isinstance(obj.get("notes", []), list):
        raise ValueError("unsupported export")
    store = NoteStore()
    store._notes = {}
    seen = set()
    for raw in obj.get("notes") or []:
        if not isinstance(raw, dict): raise ValueError("unsupported export")
        try:
            nid = raw["id"]
            if isinstance(nid, bool) or not isinstance(nid, int) or nid < 1:
                raise ValueError("bad id")
            if nid in seen: raise ValueError("duplicate id")
            seen.add(nid)
            n = Note(id=nid, title=str(raw["title"]),
                     body=str(raw["body"]), tags=tuple(sorted(raw.get("tags") or ())),
                     pinned=bool(raw.get("pinned", False)))
        except (KeyError, TypeError, ValueError):
            raise ValueError("unsupported export")
        store._put(n)
        store._revisions[n.id] = [
            {"title": r.get("title", ""), "body": r.get("body", ""),
             "tags": list(r.get("tags") or []), "pinned": bool(r.get("pinned", False))}
            for r in (raw.get("revisions") or []) if isinstance(r, dict)]
    store._links = {(int(a), int(b)) for a, b in (obj.get("links") or [])}
    return store
def to_markdown(store) -> str:
    out = []
    for n in sorted(store.list(), key=lambda x: x.id):
        out.append(f"# {n.title}\\n\\n{n.body}\\n")
    return "\\n".join(out)
''', encoding="utf-8")
(N/"__init__.py").write_text('''"""Note library exports."""
from __future__ import annotations
from .search import search_notes
from .store import Note, NoteStore
from .links import link, unlink, outlinks, backlinks
from .tags import normalize_tag, add_tag, remove_tag, rename_tag, by_tag
from .revisions import update_note, history, restore
from .export import to_json, from_json, to_markdown
__all__ = ["Note", "NoteStore", "search_notes", "link", "unlink", "outlinks", "backlinks",
           "normalize_tag", "add_tag", "remove_tag", "rename_tag", "by_tag",
           "update_note", "history", "restore", "to_json", "from_json", "to_markdown"]
''', encoding="utf-8")
