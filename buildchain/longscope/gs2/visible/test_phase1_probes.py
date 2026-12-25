import pytest
from notes import NoteStore
from notes.query import filter_notes, sort_notes


def test_query_and_sort():
    s = NoteStore()
    a = s.add("Alpha", "hello world", tags=("Work",))
    b = s.add("beta", "WORLD", pinned=True)
    c = s.add("Gamma", "Hello there", tags=("Work",))
    assert [n.id for n in filter_notes(s.list(), "")] == [n.id for n in s.list()]
    assert [n.id for n in filter_notes(s.list(), "tag:work")] == [a.id, c.id]
    assert [n.id for n in filter_notes(s.list(), "tag:WORK")] == [a.id, c.id]
    assert [n.id for n in filter_notes(s.list(), "body:world")] == [b.id, a.id]
    assert [n.id for n in filter_notes(s.list(), "body:world pinned:true")] == [b.id]
    assert [n.id for n in filter_notes(s.list(), "pinned:false")] == [a.id, c.id]
    assert [n.id for n in filter_notes(s.list(), "tag:work body:hello")] == [a.id, c.id]
    for bad in ("bogus:x", "pinned:maybe", "nocolon"):
        with pytest.raises(ValueError):
            filter_notes(s.list(), bad)
    assert [n.title for n in sort_notes([a, b], key="title", reverse=True)] == ["beta", "Alpha"]
    assert [n.id for n in sort_notes([b, a, c], key="id")] == [a.id, b.id, c.id]
    assert [n.id for n in sort_notes([b, a, c], key="pinned")] == [a.id, c.id, b.id]
    assert [n.id for n in sort_notes([c, a, b], key="title")] == [a.id, b.id, c.id]
    original = [b, a]
    sorted_notes = sort_notes(original, key="id")
    assert [n.id for n in sorted_notes] == [a.id, b.id]
    assert [n.id for n in original] == [b.id, a.id]
    with pytest.raises(ValueError):
        sort_notes([a], key="bogus")


def test_phase1_query_defaults_errors_and_immutability():
    from notes import NoteStore
    from notes.query import filter_notes, sort_notes
    s = NoteStore(); a = s.add("a", "Body A", tags=("Tag",)); b = s.add("b", "body b", pinned=True)
    assert filter_notes([], "") == []
    assert filter_notes(s.list(), "   ") == s.list()
    for bad_expr in ("tag: tag", "TAG:Tag", "missing:x"):
        try:
            filter_notes(s.list(), bad_expr)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid filter accepted: {bad_expr!r}")
    assert [n.id for n in filter_notes(s.list(), "pinned:TRUE")] == [b.id]
    assert [n.id for n in filter_notes(s.list(), "body:BODY")] == [b.id, a.id]
    all_notes = [b, a]
    out = sort_notes(all_notes)
    assert [n.id for n in out] == [a.id, b.id]
    assert [n.id for n in all_notes] == [b.id, a.id]
    assert sort_notes([], key="title") == []
    assert [n.id for n in sort_notes([b, a], key="title", reverse=True)] == [b.id, a.id]
    with pytest.raises(ValueError):
        sort_notes([a], key="missing")
