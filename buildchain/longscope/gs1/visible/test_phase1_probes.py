import pytest
from notes.store import NoteStore
from notes.links import link, unlink, outlinks, backlinks


def test_links_roundtrip_and_cascade():
    s = NoteStore()
    a = s.add("a")
    b = s.add("b")
    c = s.add("c")
    assert link(s, a.id, b.id) is True
    assert link(s, a.id, b.id) is False  # idempotent duplicate
    assert link(s, b.id, c.id) is True
    assert link(s, a.id, c.id) is True
    with pytest.raises(ValueError):
        link(s, a.id, a.id)
    with pytest.raises(ValueError):
        link(s, a.id, 999)
    with pytest.raises(ValueError):
        link(s, 999, a.id)
    assert outlinks(s, a.id) == (b.id, c.id)
    assert outlinks(s, b.id) == (c.id,)
    assert backlinks(s, c.id) == (a.id, b.id)
    assert backlinks(s, 999) == () and outlinks(s, 999) == ()
    assert unlink(s, a.id, c.id) is True
    assert unlink(s, a.id, c.id) is False
    assert outlinks(s, a.id) == (b.id,)
    assert s.delete(b.id) is True
    assert outlinks(s, a.id) == ()
    assert backlinks(s, c.id) == ()
    assert backlinks(s, b.id) == ()
    # deleting a note prunes edges only; other notes must survive
    assert s.get(a.id) is not None and s.get(c.id) is not None
    assert s.delete(999) is False


def test_link_errors_idempotence_and_sorted_boundaries():
    from notes import NoteStore
    from notes.links import link, unlink, outlinks, backlinks
    s = NoteStore(); a = s.add("a"); b = s.add("b"); c = s.add("c")
    assert outlinks(s, 999) == () and backlinks(s, 999) == ()
    assert unlink(s, a.id, b.id) is False
    with pytest.raises(ValueError):
        unlink(s, a.id, a.id)
    with pytest.raises(ValueError):
        unlink(s, 999, a.id)
    with pytest.raises(ValueError):
        unlink(s, a.id, 999)
    assert link(s, c.id, a.id) is True
    assert link(s, b.id, a.id) is True
    assert outlinks(s, a.id) == ()
    assert backlinks(s, a.id) == (b.id, c.id)
    assert s.delete(999) is False
    assert s.delete(b.id) is True and s.get(b.id) is None
    assert s.get(a.id) is not None and s.get(c.id) is not None
    assert backlinks(s, a.id) == (c.id,)


def test_store_defaults_and_sequence_matrix():
    from notes import NoteStore
    s = NoteStore()
    n = s.add(" title ")
    assert n.title == "title" and n.body == "" and n.tags == () and n.pinned is False
    assert len(s) == 1 and s.get(999) is None
    b = s.add("b", "body", tags=("x",), pinned=True)
    assert [x.id for x in s.list()] == [b.id, n.id]
    assert [x.id for x in s.list(tag="x")] == [b.id]
    assert s.list(tag="missing") == []
    assert s.delete(n.id) is True and len(s) == 1
    assert s.delete(n.id) is False
    c = s.add("c")
    assert c.id == b.id + 1
