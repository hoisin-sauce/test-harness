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


def _p2_fixture():
    from notes import NoteStore
    s = NoteStore()
    a = s.add("alpha", "one", tags=("Work",))
    b = s.add("beta", "two", tags=("Work",), pinned=True)
    c = s.add("gamma", "three", tags=("Home",))
    d = s.add("delta", "four", tags=("Work", "Home"), pinned=True)
    e = s.add("epsilon", "five", tags=("Work",))
    return s, [a, b, c, d, e]


@pytest.mark.parametrize("limit,cursor,expr,sort,reverse,expected_ids,expected_next", [
    (1, None, "", "id", False, [1], "1"),
    (2, None, "", "id", False, [1, 2], "2"),
    (3, None, "", "id", False, [1, 2, 3], "3"),
    (5, None, "", "id", False, [1, 2, 3, 4, 5], None),
    (2, "2", "", "id", False, [3, 4], "4"),
    (2, "4", "", "id", False, [5], None),
    (2, "5", "", "id", False, [], None),
    (2, None, "", "id", True, [5, 4], "4"),
    (2, "4", "", "id", True, [5], None),
    (2, None, "tag:work", "id", False, [1, 2], "2"),
    (2, "2", "tag:work", "id", False, [4, 5], None),
    (1, "3", "pinned:false", "id", False, [5], None),
    (1, None, "pinned:true tag:work", "id", False, [2], "2"),
    (2, None, "", "title", False, [1, 2], "2"),
    (2, "4", "", "title", False, [5], None),
    (2, None, "", "title", True, [3, 5], "5"),
    (3, None, "", "pinned", False, [1, 3, 5], "5"),
    (2, None, "", "pinned", True, [4, 2], "2"),
])
def test_phase2_page_matrix(limit, cursor, expr, sort, reverse, expected_ids, expected_next):
    from notes.pages import page_notes
    s, _ = _p2_fixture()
    page, nxt = page_notes(s, expr=expr, limit=limit, cursor=cursor, sort=sort, reverse=reverse)
    assert [n.id for n in page] == expected_ids
    assert nxt == expected_next
    if nxt is not None:
        assert isinstance(nxt, str)


@pytest.mark.parametrize("cursor", ["bad", "-1", "0", "1.5", ""])
def test_phase2_page_rejects_bad_cursor(cursor):
    from notes.pages import page_notes
    s, _ = _p2_fixture()
    with pytest.raises(ValueError):
        page_notes(s, cursor=cursor)


@pytest.mark.parametrize("limit", [0, -1, "abc"])
def test_phase2_page_rejects_bad_limit(limit):
    from notes.pages import page_notes
    s, _ = _p2_fixture()
    with pytest.raises(ValueError):
        page_notes(s, limit=limit)


@pytest.mark.parametrize("sort", ["missing", "Title"])
def test_phase2_page_rejects_bad_sort(sort):
    from notes.pages import page_notes
    s, _ = _p2_fixture()
    with pytest.raises(ValueError):
        page_notes(s, sort=sort)


def test_phase2_page_rejects_bad_filter_expression():
    from notes.pages import page_notes
    s, _ = _p2_fixture()
    with pytest.raises(ValueError):
        page_notes(s, expr="bogus:x")


def test_phase2_page_defaults_and_empty_store():
    from notes import NoteStore
    from notes.pages import page_notes
    s, _ = _p2_fixture()
    page, cur = page_notes(s)
    assert [n.id for n in page] == [1, 2] and cur == "2"
    first, _ = page_notes(s, limit=1)
    assert [n.id for n in first] == [1]
    assert page_notes(NoteStore()) == ([], None)


def test_phase2_page_does_not_mutate_store_or_return_store_list():
    from notes.pages import page_notes
    s, _ = _p2_fixture()
    before = [(n.id, n.title, n.body, n.tags, n.pinned) for n in s.list()]
    next_id = s._next_id
    page, _ = page_notes(s, limit=3)
    page.append(s.get(1))
    assert [(n.id, n.title, n.body, n.tags, n.pinned) for n in s.list()] == before
    assert s._next_id == next_id
    assert len(s) == 5


def test_phase2_page_can_walk_all_pages_with_cursor():
    from notes.pages import page_notes
    s, _ = _p2_fixture()
    seen = []
    cursor = None
    for _ in range(10):
        page, cursor = page_notes(s, limit=1, cursor=cursor)
        seen.extend(n.id for n in page)
        if cursor is None:
            break
    assert seen == [1, 2, 3, 4, 5]


def test_phase2_page_cursor_tracks_adds_and_deletes():
    from notes.pages import page_notes
    s, _ = _p2_fixture()
    page, cur = page_notes(s, limit=2)
    assert [n.id for n in page] == [1, 2] and cur == "2"
    assert s.delete(4) is True
    f = s.add("zeta", "six")
    page2, cur2 = page_notes(s, limit=2, cursor=cur)
    assert [n.id for n in page2] == [3, 5] and cur2 == "5"
    page3, cur3 = page_notes(s, limit=2, cursor=cur2)
    assert [n.id for n in page3] == [f.id] and cur3 is None
