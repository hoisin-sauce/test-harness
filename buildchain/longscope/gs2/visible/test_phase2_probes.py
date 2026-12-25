import pytest
from notes import NoteStore
from notes.pages import page_notes


def test_cursor_paging_stable():
    s = NoteStore()
    a = s.add("a", tags=("Work",))
    b = s.add("b", tags=("Work",))
    c = s.add("c", tags=("Work",))
    p1, cur1 = page_notes(s, limit=2)
    assert [n.id for n in p1] == [a.id, b.id] and cur1 == str(b.id)
    p2, cur2 = page_notes(s, limit=2, cursor=cur1)
    assert [n.id for n in p2] == [c.id] and cur2 is None
    # filter expression applies before paging
    pf, curf = page_notes(s, expr="tag:work", limit=1)
    assert [n.id for n in pf] == [a.id] and curf == str(a.id)
    pf2, curf2 = page_notes(s, expr="tag:work", limit=5, cursor=curf)
    assert [n.id for n in pf2] == [b.id, c.id] and curf2 is None
    # newly added note after cursor is included on next page
    d = s.add("d", tags=("Work",))
    p2b, cur2b = page_notes(s, limit=2, cursor=cur1)
    assert [n.id for n in p2b] == [c.id, d.id] and cur2b is None
    # paging past the end
    pend, cur_end = page_notes(s, limit=10, cursor=str(d.id))
    assert pend == [] and cur_end is None
    with pytest.raises(ValueError):
        page_notes(s, cursor="bad")
    with pytest.raises(ValueError):
        page_notes(s, cursor="-1")
    with pytest.raises(ValueError):
        page_notes(s, limit=0)
    with pytest.raises(ValueError):
        page_notes(s, limit=-3)
    with pytest.raises(ValueError):
        page_notes(s, sort="bogus")


def test_phase2_pages_defaults_bounds_and_empty_store():
    from notes import NoteStore
    from notes.pages import page_notes
    empty = NoteStore()
    assert page_notes(empty) == ([], None)
    s = NoteStore(); a = s.add("a"); b = s.add("b"); c = s.add("c")
    page, cur = page_notes(s)
    assert [n.id for n in page] == [a.id, b.id] and cur == str(b.id)
    page2, cur2 = page_notes(s, cursor=cur)
    assert [n.id for n in page2] == [c.id] and cur2 is None
    assert page_notes(s, limit=10, cursor=str(c.id)) == ([], None)
    assert [n.id for n in page_notes(s, limit=1, sort="title")[0]] == [a.id]
    assert [n.id for n in page_notes(s, limit=1, sort="title", reverse=True)[0]] == [c.id]
    for bad_cursor in ("0", "-1", "bad", " 3.5"):
        with pytest.raises(ValueError):
            page_notes(s, cursor=bad_cursor)
    with pytest.raises(ValueError):
        page_notes(s, limit=-1)
    with pytest.raises(ValueError):
        page_notes(s, sort="missing")
