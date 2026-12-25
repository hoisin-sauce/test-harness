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
