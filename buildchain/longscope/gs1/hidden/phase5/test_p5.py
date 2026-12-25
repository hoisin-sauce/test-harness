import json
import pytest
from notes import NoteStore
from notes.links import link
from notes.tags import add_tag
from notes.revisions import update_note, history
from notes.export import to_json, from_json, to_markdown
from notes import to_json as pkg_to_json, from_json as pkg_from_json, to_markdown as pkg_to_markdown


def test_export_roundtrip_deterministic():
    s = NoteStore()
    a = s.add("B", "body", tags=("x",))
    b = s.add("A", "body2", pinned=True)
    add_tag(s, a.id, "Work/Urgent")
    link(s, a.id, b.id)
    update_note(s, a.id, body="new")
    t1 = to_json(s)
    t2 = to_json(s)
    assert isinstance(t1, str) and t1 == t2
    obj = json.loads(t1)
    assert obj["version"] == 1
    assert [n["id"] for n in obj["notes"]] == sorted(n["id"] for n in obj["notes"])
    assert obj["links"] == [[a.id, b.id]]
    s2 = from_json(t1)
    assert to_json(s2) == t1
    assert s2.get(a.id).body == "new" and "work/urgent" in s2.get(a.id).tags
    assert s2.get(b.id).pinned is True
    assert len(s2) == 2
    # revision snapshots survive the export/import round trip
    assert history(s2, a.id)[0]["body"] == "body"
    md = to_markdown(s)
    assert "B" in md and "A" in md
    assert pkg_to_json is to_json
    assert pkg_from_json is from_json
    assert pkg_to_markdown is to_markdown
    with pytest.raises(ValueError):
        from_json('{"version": 2, "notes": []}')
    with pytest.raises(ValueError):
        from_json("[]")


def test_phase5_export_validation_and_copy_semantics():
    import json
    from notes import NoteStore
    from notes.export import to_json, from_json, to_markdown
    s = NoteStore(); b = s.add("Zed", "body z"); a = s.add("Alpha", "body a")
    obj = json.loads(to_json(s))
    assert [n["id"] for n in obj["notes"]] == sorted(n["id"] for n in obj["notes"])
    assert obj["notes"][0]["tags"] == sorted(obj["notes"][0]["tags"])
    md = to_markdown(s)
    assert md == to_markdown(s)
    assert md.index("Zed") < md.index("Alpha")
    assert "body a" in md and "body z" in md
    for bad in ("not json", "[]", '{"version": 2, "notes": []}',
                '{"version": 1, "notes": [{"id": 0, "title": "x", "body": ""}]}',
                '{"version": 1, "notes": [{"id": 1, "title": "x", "body": ""}, {"id": 1, "title": "y", "body": ""}]}'):
        try:
            from_json(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid export accepted: {bad!r}")


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "not json",
        '{"notes": []}',
        '{"version": "1", "notes": []}',
        '{"version": 1, "notes": [1]}',
        '{"version": 1, "notes": [{"id": true, "title": "x", "body": ""}]}',
    ],
)
def test_phase5_from_json_invalid_matrix(bad):
    from notes.export import from_json
    with pytest.raises(ValueError):
        from_json(bad)


def test_phase5_roundtrip_complex_and_next_id():
    import json
    from notes import NoteStore
    from notes.links import link
    from notes.tags import add_tag
    from notes.revisions import update_note, history
    from notes.export import to_json, from_json
    s = NoteStore()
    a = s.add("Alpha", "body a", tags=("base",), pinned=True)
    b = s.add("Beta", "body b")
    c = s.add("Gamma", "body c")
    add_tag(s, a.id, "Work/Urgent")
    add_tag(s, b.id, "Work/Backlog")
    link(s, a.id, b.id); link(s, a.id, c.id); link(s, c.id, a.id)
    update_note(s, a.id, body="body a2")
    update_note(s, a.id, title="Alpha2", pinned=False)
    text = to_json(s)
    assert text == to_json(s)
    obj = json.loads(text)
    assert obj["version"] == 1
    assert obj["links"] == sorted(obj["links"])
    s2 = from_json(text)
    assert to_json(s2) == text
    assert history(s2, a.id) == history(s, a.id)
    assert len(history(s2, a.id)) == 2
    d = s2.add("Delta", "new")
    assert d.id == max(a.id, b.id, c.id) + 1
    assert len(s2) == 4


def test_phase5_empty_export_and_markdown_order():
    import json
    from notes import NoteStore
    from notes.export import to_json, from_json, to_markdown
    empty = NoteStore()
    text = to_json(empty)
    assert text == to_json(empty)
    obj = json.loads(text)
    assert obj.get("version") == 1
    assert obj.get("notes") == [] and obj.get("links") == []
    restored = from_json(text)
    assert len(restored) == 0 and restored.list() == []
    assert to_markdown(empty) == to_markdown(empty)

    s = NoteStore()
    a = s.add("First", "body one")
    b = s.add("Second", "body two", pinned=True)
    c = s.add("Third", "body three")
    md = to_markdown(s)
    assert md == to_markdown(s)
    assert md.index("First") < md.index("Second") < md.index("Third")
    assert "body one" in md and "body two" in md and "body three" in md


def test_phase5_package_exports_all_public_helpers():
    import notes
    from notes import store, links, tags, revisions, export
    expected = {
        "Note": store.Note,
        "NoteStore": store.NoteStore,
        "search_notes": notes.search_notes,
        "link": links.link,
        "unlink": links.unlink,
        "outlinks": links.outlinks,
        "backlinks": links.backlinks,
        "normalize_tag": tags.normalize_tag,
        "add_tag": tags.add_tag,
        "remove_tag": tags.remove_tag,
        "rename_tag": tags.rename_tag,
        "by_tag": tags.by_tag,
        "update_note": revisions.update_note,
        "history": revisions.history,
        "restore": revisions.restore,
        "to_json": export.to_json,
        "from_json": export.from_json,
        "to_markdown": export.to_markdown,
    }
    for name, obj in expected.items():
        assert hasattr(notes, name), f"notes missing {name}"
        assert getattr(notes, name) is obj
    for name in expected:
        assert name in notes.__all__
