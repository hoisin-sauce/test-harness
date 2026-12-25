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


@pytest.mark.parametrize(
    "case",
    ["link_self", "link_unknown_src", "link_unknown_dst",
     "unlink_self", "unlink_unknown_src", "unlink_unknown_dst"],
)
def test_phase1_error_matrix(case):
    from notes import NoteStore
    from notes.links import link, unlink, outlinks, backlinks
    s = NoteStore()
    a = s.add("a")
    b = s.add("b")
    before = (outlinks(s, a.id), backlinks(s, a.id), outlinks(s, b.id), backlinks(s, b.id))
    if case == "link_self":
        with pytest.raises(ValueError):
            link(s, a.id, a.id)
    elif case == "link_unknown_src":
        with pytest.raises(ValueError):
            link(s, 999, b.id)
    elif case == "link_unknown_dst":
        with pytest.raises(ValueError):
            link(s, a.id, 999)
    elif case == "unlink_self":
        with pytest.raises(ValueError):
            unlink(s, b.id, b.id)
    elif case == "unlink_unknown_src":
        with pytest.raises(ValueError):
            unlink(s, 999, b.id)
    else:
        with pytest.raises(ValueError):
            unlink(s, a.id, 999)
    assert (outlinks(s, a.id), backlinks(s, a.id), outlinks(s, b.id), backlinks(s, b.id)) == before
    assert len(s) == 2


@pytest.mark.parametrize(
    "edges",
    [
        [(3, 1), (1, 3), (2, 3), (1, 2)],
        [(2, 1), (3, 1)],
        [(1, 2), (1, 2)],
        [],
    ],
)
def test_phase1_sorted_adjacency(edges):
    from notes import NoteStore
    from notes.links import link, outlinks, backlinks
    s = NoteStore()
    a = s.add("a"); b = s.add("b"); c = s.add("c")
    ids = {1: a.id, 2: b.id, 3: c.id}
    seen = set()
    for src, dst in edges:
        first = (src, dst) not in seen
        assert link(s, ids[src], ids[dst]) is first
        seen.add((src, dst))
    unique = {(src, dst) for src, dst in edges}
    for node in (1, 2, 3):
        assert outlinks(s, ids[node]) == tuple(sorted(ids[dst] for src, dst in unique if src == node))
        assert backlinks(s, ids[node]) == tuple(sorted(ids[src] for src, dst in unique if dst == node))


@pytest.mark.parametrize(
    "edges,deleted,remaining",
    [
        ([(1, 2), (2, 3), (3, 4)], 2, [(3, 4)]),
        ([(1, 2), (2, 3), (3, 4)], 1, [(2, 3), (3, 4)]),
        ([(1, 2), (2, 3), (3, 4)], 4, [(1, 2), (2, 3)]),
        ([(1, 3), (2, 3), (3, 1)], 3, []),
        ([(1, 2), (3, 4)], 2, [(3, 4)]),
    ],
)
def test_phase1_cascade_delete_matrix(edges, deleted, remaining):
    from notes import NoteStore
    from notes.links import link, outlinks, backlinks
    s = NoteStore()
    notes = {i: s.add(f"n{i}") for i in range(1, 5)}
    ids = {i: notes[i].id for i in notes}
    for src, dst in edges:
        link(s, ids[src], ids[dst])
    assert s.delete(ids[deleted]) is True
    assert s.get(ids[deleted]) is None
    assert outlinks(s, ids[deleted]) == () and backlinks(s, ids[deleted]) == ()
    for node in ids:
        if node == deleted:
            continue
        assert s.get(ids[node]) is not None
        assert outlinks(s, ids[node]) == tuple(sorted(ids[d] for src, d in remaining if src == node))
        assert backlinks(s, ids[node]) == tuple(sorted(ids[src] for src, d in remaining if d == node))
    assert s.delete(ids[deleted]) is False


@pytest.mark.parametrize("case", ["relink", "unlink_twice", "delete_twice"])
def test_phase1_idempotent_mutations(case):
    from notes import NoteStore
    from notes.links import link, unlink, outlinks, backlinks
    s = NoteStore()
    a = s.add("a"); b = s.add("b"); c = s.add("c")
    link(s, a.id, b.id)
    link(s, b.id, c.id)
    if case == "relink":
        assert link(s, a.id, b.id) is False
        assert outlinks(s, a.id) == (b.id,)
        assert backlinks(s, b.id) == (a.id,)
    elif case == "unlink_twice":
        assert unlink(s, a.id, b.id) is True
        assert unlink(s, a.id, b.id) is False
        assert outlinks(s, a.id) == () and backlinks(s, b.id) == ()
        assert outlinks(s, b.id) == (c.id,)
    else:
        assert s.delete(b.id) is True
        assert s.delete(b.id) is False
        assert s.get(b.id) is None
        assert outlinks(s, a.id) == () and backlinks(s, c.id) == ()
        assert s.get(a.id) is not None and s.get(c.id) is not None


@pytest.mark.parametrize("case", ["defaults", "pin_order", "tag_filter", "filter_blank_tags", "monotonic_ids"])
def test_phase1_store_semantics(case):
    from notes import NoteStore
    s = NoteStore()
    if case == "defaults":
        a = s.add("  spaced title  ")
        assert a.title == "spaced title" and a.body == ""
        assert a.tags == () and a.pinned is False
        assert len(s) == 1
    elif case == "pin_order":
        a = s.add("a")
        b = s.add("b")
        c = s.add("c", pinned=True)
        d = s.add("d", pinned=True)
        assert [n.id for n in s.list()] == [c.id, d.id, a.id, b.id]
    elif case == "tag_filter":
        a = s.add("a", tags=("Work", "home"))
        b = s.add("b", tags=("work",))
        assert [n.id for n in s.list(tag="work")] == [b.id]
        assert [n.id for n in s.list(tag="Work")] == [a.id]
        assert [n.id for n in s.list(tag="home")] == [a.id]
    elif case == "filter_blank_tags":
        a = s.add("a", tags=("x", "", "   ", "y"))
        assert a.tags == ("x", "y")
    else:
        a = s.add("a"); b = s.add("b")
        assert s.delete(a.id) is True
        assert s.delete(a.id) is False
        assert s.delete(999) is False
        c = s.add("c")
        assert c.id == b.id + 1
        assert s.get(a.id) is None
