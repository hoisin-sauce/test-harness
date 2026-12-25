"""Reference implementation for unseen-tags."""
from __future__ import annotations

from pathlib import Path

store_p = Path("notes/store.py")
s = store_p.read_text(encoding="utf-8")
s = s.replace(
    "from dataclasses import dataclass, field\n",
    "from dataclasses import dataclass, field\n\n\ndef _norm_tag(tag: object) -> str:\n"
    "    return str(tag or \"\").strip().lower()\n",
    1,
)
s = s.replace(
    "            tags=tuple(str(t) for t in (tags or ()) if str(t).strip()),",
    "            tags=tuple(sorted({_norm_tag(t) for t in (tags or ()) if _norm_tag(t)})),",
    1,
)
s = s.replace(
    "        if tag is None:\n            return notes\n        return [n for n in notes if tag in n.tags]",
    "        if tag is None:\n            return notes\n        wanted = _norm_tag(tag)\n"
    "        return [n for n in notes if wanted in n.tags]",
    1,
)
if "def tags(self)" not in s:
    s = s.rstrip() + "\n\n    def tags(self) -> tuple[str, ...]:\n" \
        "        return tuple(sorted({t for n in self._notes.values() for t in n.tags}))\n"
store_p.write_text(s, encoding="utf-8")

search_p = Path("notes/search.py")
s = search_p.read_text(encoding="utf-8")
s = s.replace(
    "    for note in store.list():\n        hay = f\"{note.title}\\n{note.body}\".lower()\n"
    "        if needle and needle not in hay:\n            continue\n"
    "        if tag is not None and tag not in note.tags:\n            continue\n        out.append(note)",
    "    for note in store.list(tag=tag):\n        hay = f\"{note.title}\\n{note.body}\".lower()\n"
    "        if needle and needle not in hay:\n            continue\n        out.append(note)",
    1,
)
search_p.write_text(s, encoding="utf-8")
print("unseen-tags reference applied")
