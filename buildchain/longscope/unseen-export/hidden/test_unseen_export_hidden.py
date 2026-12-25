import json

import notes
from notes import NoteStore


def test_package_exports_and_tag_filtering():
    store = NoteStore()
    store.add("Alpha", "first", tags=("work",))
    store.add("Beta", "second", tags=("home",))
    assert notes.to_markdown(store, tag="work") == "# Alpha\n\nfirst\n"
    rows = json.loads(notes.to_json(store, tag="home"))
    assert [r["title"] for r in rows] == ["Beta"]
    assert rows[0]["tags"] == ["home"]


def test_exports_are_the_implementations_and_preserve_order():
    import notes.export as export_mod

    assert notes.to_markdown is export_mod.to_markdown
    assert notes.to_json is export_mod.to_json
    store = NoteStore()
    a = store.add("First", "body one", tags=("work",))
    b = store.add("Second", "body two", tags=("home", "work"))
    store.add("Third", "body three", pinned=True)
    assert notes.to_markdown(store) == (
        "# Third\n\nbody three\n\n"
        "# First\n\nbody one\n\n"
        "# Second\n\nbody two\n")
    rows = json.loads(notes.to_json(store))
    assert [r["title"] for r in rows] == ["Third", "First", "Second"]
    assert rows[1] == {"id": a.id, "title": "First", "body": "body one",
                       "tags": ["work"], "pinned": False}
    assert rows[2] == {"id": b.id, "title": "Second", "body": "body two",
                       "tags": ["home", "work"], "pinned": False}
    work_rows = json.loads(notes.to_json(store, tag="work"))
    work_ids = [r["id"] for r in work_rows]
    assert work_ids == [a.id, b.id]
    assert set(work_rows[0]) == {
        "id", "title", "body", "tags", "pinned"}


def test_empty_store_exports_empty_outputs():
    store = NoteStore()
    assert notes.to_markdown(store) == ""
    assert json.loads(notes.to_json(store)) == []
