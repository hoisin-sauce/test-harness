"""Reference implementation for unseen-export."""
from __future__ import annotations

import json
from pathlib import Path

Path("notes/export.py").write_text(
    '"""Markdown and JSON export helpers for NoteStore."""\n'
    "from __future__ import annotations\n\n"
    "import json\n\n"
    "from .store import NoteStore\n\n\n"
    "def _rows(store: NoteStore, tag: str | None = None) -> list[dict]:\n"
    "    return [\n"
    "        {\n"
    "            \"id\": n.id,\n"
    "            \"title\": n.title,\n"
    "            \"body\": n.body,\n"
    "            \"tags\": list(n.tags),\n"
    "            \"pinned\": n.pinned,\n"
    "        }\n"
    "        for n in store.list(tag=tag)\n"
    "    ]\n\n\n"
    "def to_json(store: NoteStore, tag: str | None = None) -> str:\n"
    "    return json.dumps(_rows(store, tag), indent=2)\n\n\n"
    "def to_markdown(store: NoteStore, tag: str | None = None) -> str:\n"
    "    blocks = []\n"
    "    for n in store.list(tag=tag):\n"
    "        blocks.append(f\"# {n.title}\\n\\n{n.body}\\n\")\n"
    "    return \"\\n\".join(blocks)\n",
    encoding="utf-8",
)

p = Path("notes/__init__.py")
s = p.read_text(encoding="utf-8")
if "from .export import" not in s:
    s = s.replace(
        "from .search import search_notes\n",
        "from .export import to_json, to_markdown\nfrom .search import search_notes\n",
        1,
    )
    s = s.replace(
        '__all__ = ["Note", "NoteStore", "search_notes"]',
        '__all__ = ["Note", "NoteStore", "search_notes", "to_json", "to_markdown"]',
        1,
    )
    p.write_text(s, encoding="utf-8")
print("unseen-export reference applied")
