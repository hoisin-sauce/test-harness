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
