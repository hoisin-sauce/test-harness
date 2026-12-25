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
        with pytest.raises(ValueError):
            filter_notes(s.list(), bad_expr)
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


def _p1_fixture():
    from notes import NoteStore
    s = NoteStore()
    a = s.add("Alpha", "hello world", tags=("Work", "Home"))
    b = s.add("beta", "WORLD news", tags=("work", "Urgent"), pinned=True)
    c = s.add("Gamma", "Hello there", tags=("Home",))
    d = s.add("delta", "no match", pinned=True, tags=())
    e = s.add("alpha", "Upper Body", tags=("WORK",))
    return s, [a, b, c, d, e]


@pytest.mark.parametrize("expr,expected", [
    ("", [1, 2, 3, 4, 5]),
    ("   ", [1, 2, 3, 4, 5]),
    ("tag:work", [1, 2, 5]),
    ("tag:WORK", [1, 2, 5]),
    ("tag:home", [1, 3]),
    ("tag:work tag:home", [1]),
    ("pinned:true", [2, 4]),
    ("pinned:false", [1, 3, 5]),
    ("pinned:FaLsE", [1, 3, 5]),
    ("body:world", [1, 2]),
    ("body:HELLO", [1, 3]),
    ("tag:work body:world", [1, 2]),
    ("tag:home pinned:false body:hello", [1, 3]),
    ("body:world pinned:TRUE", [2]),
])
def test_phase1_filter_accepts_valid_expressions(expr, expected):
    from notes.query import filter_notes
    _, notes = _p1_fixture()
    assert [n.id for n in filter_notes(notes, expr)] == expected


@pytest.mark.parametrize("expr", [
    "bogus:x",
    "TAG:work",
    "author:me",
    "nocolon",
    "tag:work nocolon",
    "pinned:maybe",
    "pinned:1",
    "pinned:",
    "pinned:true bogus:x",
])
def test_phase1_filter_rejects_invalid_expressions(expr):
    from notes.query import filter_notes
    _, notes = _p1_fixture()
    with pytest.raises(ValueError):
        filter_notes(notes, expr)


def test_phase1_filter_preserves_input_order_and_returns_new_list():
    from notes.query import filter_notes
    _, notes = _p1_fixture()
    reversed_notes = list(reversed(notes))
    out = filter_notes(reversed_notes, "tag:work")
    assert [n.id for n in out] == [5, 2, 1]
    assert out is not reversed_notes
    out.append(notes[2])
    assert len(reversed_notes) == 5


def test_phase1_filter_empty_notes_and_tuple_input():
    from notes.query import filter_notes
    _, notes = _p1_fixture()
    empty = filter_notes([], "")
    assert empty == [] and isinstance(empty, list)
    out = filter_notes(tuple(notes), "pinned:true")
    assert isinstance(out, list)
    assert [n.id for n in out] == [2, 4]


def test_phase1_filter_tokenizes_on_whitespace():
    from notes.query import filter_notes
    _, notes = _p1_fixture()
    assert [n.id for n in filter_notes(notes, "  body:hello   pinned:false  ")] == [1, 3]
    assert [n.id for n in filter_notes(notes, "tag:")] == []


def _p1_sort_fixture():
    from notes import NoteStore
    s = NoteStore()
    a = s.add("beta")
    b = s.add("Alpha")
    c = s.add("alpha")
    d = s.add("ALPHA", pinned=True)
    e = s.add("gamma", pinned=True)
    f = s.add("Beta", pinned=True)
    return s, [a, b, c, d, e, f]


@pytest.mark.parametrize("key,reverse,expected", [
    ("id", False, [1, 2, 3, 4, 5, 6]),
    ("id", True, [6, 5, 4, 3, 2, 1]),
    ("title", False, [2, 3, 4, 1, 6, 5]),
    ("title", True, [5, 6, 1, 4, 3, 2]),
    ("pinned", False, [1, 2, 3, 4, 5, 6]),
    ("pinned", True, [6, 5, 4, 3, 2, 1]),
])
def test_phase1_sort_key_and_direction_matrix(key, reverse, expected):
    from notes.query import sort_notes
    _, notes = _p1_sort_fixture()
    shuffled = [notes[5], notes[4], notes[3], notes[2], notes[1], notes[0]]
    assert [n.id for n in sort_notes(shuffled, key=key, reverse=reverse)] == expected


def test_phase1_sort_returns_new_list_without_mutating_input():
    from notes.query import sort_notes
    _, notes = _p1_sort_fixture()
    original = list(notes)
    out = sort_notes(notes, key="title")
    assert [n.id for n in out] == [2, 3, 4, 1, 6, 5]
    assert [n.id for n in notes] == [n.id for n in original]
    assert out is not notes
    out.append(notes[0])
    assert len(notes) == 6


def test_phase1_sort_accepts_tuple_and_handles_empty():
    from notes.query import sort_notes
    _, notes = _p1_sort_fixture()
    out = sort_notes(tuple(notes), key="pinned", reverse=True)
    assert isinstance(out, list)
    assert [n.id for n in out] == [6, 5, 4, 3, 2, 1]
    for key in ("id", "title", "pinned"):
        assert sort_notes([], key=key, reverse=True) == []


@pytest.mark.parametrize("key", ["ID", "Title", "tags", "", None])
def test_phase1_sort_rejects_unknown_key(key):
    from notes.query import sort_notes
    _, notes = _p1_sort_fixture()
    with pytest.raises(ValueError):
        sort_notes(notes, key=key)


def test_phase1_sort_defaults():
    from notes.query import sort_notes
    _, notes = _p1_sort_fixture()
    out = sort_notes(list(reversed(notes)))
    assert [n.id for n in out] == [1, 2, 3, 4, 5, 6]
