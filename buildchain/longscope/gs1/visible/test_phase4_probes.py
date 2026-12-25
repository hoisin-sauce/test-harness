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
