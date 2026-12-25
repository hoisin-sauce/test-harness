import pytest
from notes.store import NoteStore
from notes.revisions import update_note, history, restore


def test_revisions_and_restore():
    s = NoteStore()
    a = s.add("title", "v1")
    orig = s.get(a.id)
    assert history(s, a.id) == []
    n1 = update_note(s, a.id, body="v2")
    assert n1.body == "v2" and history(s, a.id)[0]["body"] == "v1"
    n2 = update_note(s, a.id, title="new", body="v3", pinned=True)
    assert n2.title == "new" and n2.body == "v3" and n2.pinned is True
    assert len(history(s, a.id)) == 2
    assert history(s, a.id)[1]["body"] == "v2"
    r = restore(s, a.id, 0)
    assert r.title == "title" and r.body == "v1" and r.tags == () and r.pinned is False
    assert s.get(a.id) == orig
    # history returns copies, not internal state
    hh = history(s, a.id)
    hh[0]["body"] = "mutated"
    assert history(s, a.id)[0]["body"] == "v1"
    # failed operations leave state and history unchanged
    before_hist = list(history(s, a.id))
    before_note = s.get(a.id)
    with pytest.raises(ValueError):
        update_note(s, 999, body="z")
    with pytest.raises(ValueError):
        restore(s, 999, 0)
    with pytest.raises(IndexError):
        restore(s, a.id, 99)
    assert list(history(s, a.id)) == before_hist
    assert s.get(a.id) == before_note


def test_phase4_revision_edges_defaults_and_copy_isolation():
    from notes import NoteStore
    from notes.revisions import update_note, history, restore
    s = NoteStore(); a = s.add("title", "v1", tags=("x",), pinned=False)
    with pytest.raises(ValueError):
        update_note(s, 999, body="x")
    with pytest.raises(ValueError):
        history(s, 999)
    with pytest.raises(ValueError):
        restore(s, 999, 0)
    with pytest.raises(IndexError):
        restore(s, a.id, -1)
    with pytest.raises(IndexError):
        restore(s, a.id, 0)
    n0 = update_note(s, a.id)
    assert n0.title == "title" and n0.body == "v1" and n0.tags == ("x",)
    assert len(history(s, a.id)) == 1
    update_note(s, a.id, title="t2", body="v2", tags=("y",), pinned=True)
    h = history(s, a.id)
    assert [x["body"] for x in h] == ["v1", "v1"]
    h[0]["tags"].append("mutated")
    assert history(s, a.id)[0]["tags"] == ["x"]
    # failed restore leaves state and history untouched
    before_note = s.get(a.id); before_hist = history(s, a.id)
    with pytest.raises(IndexError):
        restore(s, a.id, 99)
    assert s.get(a.id) == before_note and history(s, a.id) == before_hist
    r = restore(s, a.id, 0)
    assert r.title == "title" and r.body == "v1" and r.tags == ("x",) and r.pinned is False


@pytest.mark.parametrize(
    "kwargs,expected_title,expected_body,expected_tags,expected_pinned",
    [
        ({}, "Title", "body", ("x",), True),
        ({"body": "b2"}, "Title", "b2", ("x",), True),
        ({"title": "T2"}, "T2", "body", ("x",), True),
        ({"tags": ("y",)}, "Title", "body", ("y",), True),
        ({"tags": ()}, "Title", "body", (), True),
        ({"pinned": False}, "Title", "body", ("x",), False),
        ({"title": "T3", "body": "b3", "tags": ("z",), "pinned": False},
         "T3", "b3", ("z",), False),
    ],
)
def test_phase4_update_field_matrix(kwargs, expected_title, expected_body, expected_tags, expected_pinned):
    from notes import NoteStore
    from notes.revisions import update_note, history
    s = NoteStore()
    a = s.add("Title", "body", tags=("x",), pinned=True)
    original_snapshot = {"title": "Title", "body": "body", "tags": ["x"], "pinned": True}
    updated = update_note(s, a.id, **kwargs)
    assert updated.id == a.id
    assert updated.title == expected_title
    assert updated.body == expected_body
    assert updated.tags == expected_tags
    assert updated.pinned is expected_pinned
    assert s.get(a.id) == updated
    assert history(s, a.id) == [original_snapshot]


@pytest.mark.parametrize(
    "index,expected_title,expected_body,expected_tags,expected_pinned,raises",
    [
        (0, "v0", "b0", ("x",), True, None),
        (1, "v0", "b1", ("x",), True, None),
        (2, None, None, None, None, IndexError),
    ],
)
def test_phase4_restore_index_matrix(index, expected_title, expected_body,
                                     expected_tags, expected_pinned, raises):
    from notes import NoteStore
    from notes.revisions import update_note, history, restore
    s = NoteStore()
    a = s.add("v0", "b0", tags=("x",), pinned=True)
    update_note(s, a.id, body="b1")
    update_note(s, a.id, title="v2", body="b2", tags=("y",), pinned=False)
    before_note = s.get(a.id)
    before_hist = history(s, a.id)
    if raises is not None:
        with pytest.raises(raises):
            restore(s, a.id, index)
        assert s.get(a.id) == before_note
        assert history(s, a.id) == before_hist
        return
    restored = restore(s, a.id, index)
    assert restored.title == expected_title
    assert restored.body == expected_body
    assert restored.tags == expected_tags and isinstance(restored.tags, tuple)
    assert restored.pinned is expected_pinned
    assert restored == s.get(a.id)


def test_phase4_history_copy_isolation_and_failed_ops():
    from notes import NoteStore
    from notes.revisions import update_note, history, restore
    s = NoteStore()
    a = s.add("a", "one", tags=("x",))
    other = s.add("other", "two")
    update_note(s, a.id, body="changed")
    h1 = history(s, a.id)
    h2 = history(s, a.id)
    assert h1 == h2 and h1 is not h2 and h1[0] is not h2[0]
    h1[0]["body"] = "mutated"
    h1[0]["tags"].append("bad")
    h1[0]["pinned"] = True
    assert history(s, a.id)[0] == {"title": "a", "body": "one", "tags": ["x"], "pinned": False}
    before_a = s.get(a.id)
    before_hist = history(s, a.id)
    assert history(s, other.id) == []
    with pytest.raises(ValueError):
        update_note(s, 999, body="nope")
    with pytest.raises(ValueError):
        restore(s, 999, 0)
    with pytest.raises(IndexError):
        restore(s, a.id, 5)
    assert s.get(a.id) == before_a
    assert history(s, a.id) == before_hist
    assert history(s, other.id) == []
    assert len(s) == 2
