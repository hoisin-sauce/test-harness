import pytest
from notes import NoteStore
from notes.batch import apply_batch


def test_batch_atomic():
    s = NoteStore()
    a = s.add("a", "1")
    before = (s.get(a.id), len(s), s._next_id)
    with pytest.raises(ValueError):
        apply_batch(s, [{"op": "add", "title": "b"}, {"op": "update", "id": 999, "body": "x"}])
    assert len(s) == before[1] and s.get(a.id) == before[0] and s._next_id == before[2]
    for bad_batch in (
        [{"op": "bogus"}],
        [{"op": "add"}],
        [{"op": "update", "id": a.id, "body": "x"}, {"op": "delete", "id": 999}],
        [{"op": "add", "title": "b", "id": a.id}],
        [{"op": "add", "title": "b", "id": 0}],
        "not-a-list",
        [42],
    ):
        with pytest.raises(ValueError):
            apply_batch(s, bad_batch)
        assert len(s) == before[1] and s.get(a.id) == before[0]
    r = apply_batch(s, [
        {"op": "add", "title": "b", "body": "2", "tags": ("Work", " work "), "pinned": True},
        {"op": "update", "id": a.id, "title": "A2", "tags": (" Home ",)},
    ])
    assert len(r) == 2 and s.get(a.id).title == "A2" and s.get(a.id).tags == ("Home",)
    b = s.get(2)
    assert b.title == "b" and b.body == "2" and b.tags == ("Work", "work") and b.pinned is True
    assert len(s) == 2
    r2 = apply_batch(s, [{"op": "delete", "id": 2}])
    assert s.get(2) is None and len(r2) == 1 and len(s) == 1
    with pytest.raises(ValueError):
        apply_batch(s, [{"op": "delete", "id": 2}])
    # an explicit add id is respected and advances the id counter
    r3 = apply_batch(s, [{"op": "add", "id": 10, "title": "ten"}])
    assert r3 == [10] and s.get(10).title == "ten"
    r4 = apply_batch(s, [{"op": "add", "title": "eleven"}])
    assert r4 == [11] and s.get(11).title == "eleven"


def test_phase1_batch_all_error_branches_and_atomicity():
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore(); a = s.add("a", "1")
    base_state = (s.get(a.id), len(s), s._next_id)
    invalid_batches = [
        ("not a list",),
        [None],
        [{"op": "bogus"}],
        [{"op": "add"}],
        [{"op": "update", "body": "x"}],
        [{"op": "delete"}],
        [{"op": "update", "id": 999, "body": "x"}],
        [{"op": "delete", "id": 999}],
        [{"op": "add", "id": 0, "title": "z"}],
        [{"op": "add", "id": -1, "title": "z"}],
        [{"op": "add", "id": 2, "title": "z"}, {"op": "add", "id": 2, "title": "y"}],
        [{"op": "update", "id": a.id, "body": "ok"}, {"op": "delete", "id": 999}],
    ]
    for batch in invalid_batches:
        with pytest.raises(ValueError):
            apply_batch(s, batch)
        assert (s.get(a.id), len(s), s._next_id) == base_state
    r = apply_batch(s, [
        {"op": "add", "title": "b", "body": "2", "tags": (" b ", "a", "a", ""), "pinned": True},
        {"op": "update", "id": a.id, "title": " A2 ", "tags": ("Z", " z ", "a"), "pinned": True},
    ])
    assert r == [2, a.id]
    b = s.get(2)
    assert b.tags == ("a", "b") and b.pinned is True
    assert s.get(a.id).tags == ("Z", "a", "z") and s.get(a.id).pinned is True
    r2 = apply_batch(s, ({"op": "delete", "id": 2},))
    assert r2 == [2] and s.get(2) is None


@pytest.mark.parametrize("batch", [
    "not-a-list",
    None,
    {"op": "add", "title": "x"},
    42,
    [None],
    [42],
    [{}],
    [{"op": "bogus"}],
    [{"op": "add"}],
    [{"op": "update", "body": "x"}],
    [{"op": "delete"}],
    [{"op": "update", "id": 999, "body": "x"}],
    [{"op": "delete", "id": 999}],
    [{"op": "add", "id": 1, "title": "z"}],
    [{"op": "add", "id": 0, "title": "z"}],
    [{"op": "add", "id": 2, "title": "z"}, {"op": "add", "id": 2, "title": "y"}],
    [{"op": "update", "id": 1, "title": "ok"}, {"op": "delete", "id": 3}],
    [{"op": "add", "title": "ok"}, {"op": "add"}],
    [{"op": "add", "id": "abc", "title": "z"}],
    [{"op": "delete", "id": 1}, {"op": "delete", "id": 1}],
])
def test_phase1_batch_invalid_is_atomic(batch):
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore()
    s.add("a", "1")
    before_notes = dict(s._notes)
    before_next = s._next_id
    before_rows = [(n.id, n.title, n.body, n.tags, n.pinned) for n in s.list()]
    with pytest.raises(ValueError):
        apply_batch(s, batch)
    assert dict(s._notes) == before_notes
    assert s._next_id == before_next
    assert [(n.id, n.title, n.body, n.tags, n.pinned) for n in s.list()] == before_rows


@pytest.mark.parametrize("tags,expected", [
    ((), ()),
    (None, ()),
    (("B", "a", " a ", ""), ("B", "a")),
    (("work", "Work", "WORK"), ("WORK", "Work", "work")),
    ((" b ", "b", "A", "a", " "), ("A", "a", "b")),
])
def test_phase1_batch_add_tag_normalization(tags, expected):
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore()
    assert apply_batch(s, [{"op": "add", "title": "t", "tags": tags}]) == [1]
    note = s.get(1)
    assert note.tags == expected and isinstance(note.tags, tuple)


def test_phase1_batch_add_defaults():
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore()
    assert apply_batch(s, [{"op": "add", "title": "hello"}]) == [1]
    note = s.get(1)
    assert note.title == "hello" and note.body == "" and note.tags == ()
    assert note.pinned is False and s._next_id == 2


def test_phase1_batch_add_title_stripped_body_preserved():
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore()
    r = apply_batch(s, [
        {"op": "add", "title": "  T  ", "body": "  B  ", "pinned": True},
        {"op": "add", "title": "", "body": "raw"},
    ])
    assert r == [1, 2]
    assert s.get(1).title == "T" and s.get(1).body == "  B  " and s.get(1).pinned is True
    assert s.get(2).title == "" and s.get(2).body == "raw" and s.get(2).pinned is False


def test_phase1_batch_explicit_id_advances_counter():
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore()
    assert apply_batch(s, [{"op": "add", "id": 10, "title": "ten"}]) == [10]
    assert s.get(10).title == "ten" and s._next_id == 11
    assert apply_batch(s, [{"op": "add", "title": "eleven"}]) == [11]
    assert s.get(11).id == 11 and s._next_id == 12


def test_phase1_batch_explicit_gap_id_does_not_reduce_counter():
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore()
    s.add("one")
    assert apply_batch(s, [{"op": "add", "id": 5, "title": "five"}]) == [5]
    assert s._next_id == 6
    assert apply_batch(s, [{"op": "add", "id": 3, "title": "three"}]) == [3]
    assert s._next_id == 6
    assert apply_batch(s, [{"op": "add", "title": "six"}]) == [6]


def _b1_update_store():
    from notes import NoteStore
    s = NoteStore()
    s.add("Title", "Body", tags=("a", "b"), pinned=False)
    return s


@pytest.mark.parametrize("patch,expected_title,expected_body,expected_tags,expected_pinned", [
    ({"title": " New "}, "New", "Body", ("a", "b"), False),
    ({"body": "  B2  "}, "Title", "  B2  ", ("a", "b"), False),
    ({"tags": ("Z", " a ", "Z", " ")}, "Title", "Body", ("Z", "a"), False),
    ({"tags": ()}, "Title", "Body", (), False),
    ({"tags": None}, "Title", "Body", (), False),
    ({"pinned": True}, "Title", "Body", ("a", "b"), True),
])
def test_phase1_batch_update_partial_fields(patch, expected_title, expected_body,
                                             expected_tags, expected_pinned):
    from notes.batch import apply_batch
    s = _b1_update_store()
    op = {"op": "update", "id": 1}
    op.update(patch)
    assert apply_batch(s, [op]) == [1]
    note = s.get(1)
    assert note.title == expected_title
    assert note.body == expected_body
    assert note.tags == expected_tags
    assert note.pinned is expected_pinned


def test_phase1_batch_update_noop_and_pinned_clear():
    from notes.batch import apply_batch
    s = _b1_update_store()
    assert apply_batch(s, [{"op": "update", "id": 1}]) == [1]
    note = s.get(1)
    assert (note.title, note.body, note.tags, note.pinned) == ("Title", "Body", ("a", "b"), False)
    assert apply_batch(s, [{"op": "update", "id": 1, "pinned": True}]) == [1]
    assert s.get(1).pinned is True
    assert apply_batch(s, [{"op": "update", "id": 1, "pinned": False}]) == [1]
    assert s.get(1).pinned is False


def test_phase1_batch_delete_preserves_counter():
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore()
    a = s.add("a")
    b = s.add("b")
    assert apply_batch(s, [{"op": "delete", "id": a.id}, {"op": "delete", "id": b.id}]) == [1, 2]
    assert len(s) == 0 and s._next_id == 3
    assert apply_batch(s, [{"op": "add", "title": "c"}]) == [3]


def test_phase1_batch_add_then_update_same_batch():
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore()
    s.add("one")
    r = apply_batch(s, [
        {"op": "add", "title": "new"},
        {"op": "update", "id": 2, "title": " New2 ", "body": "B"},
    ])
    assert r == [2, 2]
    assert s.get(2).title == "New2" and s.get(2).body == "B" and s._next_id == 3


def test_phase1_batch_add_then_delete_same_batch():
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore()
    s.add("one")
    r = apply_batch(s, [
        {"op": "add", "title": "temp"},
        {"op": "delete", "id": 2},
    ])
    assert r == [2, 2]
    assert s.get(2) is None and len(s) == 1 and s._next_id == 3


def test_phase1_batch_repeated_ids_returned_in_op_order():
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore()
    s.add("one")
    r = apply_batch(s, [
        {"op": "update", "id": 1, "body": "x"},
        {"op": "add", "title": "b"},
        {"op": "update", "id": 1, "title": "T"},
        {"op": "delete", "id": 2},
    ])
    assert r == [1, 2, 1, 2]
    assert s.get(1).title == "T" and s.get(1).body == "x"
    assert s.get(2) is None and len(s) == 1 and s._next_id == 3


def test_phase1_batch_empty_sequences():
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore()
    a = s.add("a")
    for ops in ([], ()):
        assert apply_batch(s, ops) == []
        assert s.get(a.id) == a and len(s) == 1 and s._next_id == 2


def test_phase1_batch_accepts_nonempty_tuple():
    from notes import NoteStore
    from notes.batch import apply_batch
    s = NoteStore()
    assert apply_batch(s, ({"op": "add", "title": "t"},)) == [1]
    assert s.get(1).title == "t"
