import json

from notes import NoteStore
from notes.export import to_json, to_markdown


def test_markdown_and_json_export():
    store = NoteStore()
    store.add("Alpha", "first", tags=("work",))
    store.add("Beta", "second", pinned=True)
    assert to_markdown(store) == "# Beta\n\nsecond\n\n# Alpha\n\nfirst\n"
    rows = json.loads(to_json(store))
    assert [r["title"] for r in rows] == ["Beta", "Alpha"]
    assert rows[1] == {"id": 1, "title": "Alpha", "body": "first",
                       "tags": ["work"], "pinned": False}
