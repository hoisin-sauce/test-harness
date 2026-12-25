import pytest
from notes import NoteStore
from notes.batch import apply_batch
from notes.snapshot import snapshot, restore, diff_snapshots


def test_snapshot_diff_restore():
    s = NoteStore()
    s.add("a", "1")
    s.add("b", "2", tags=("x",))
    snap = snapshot(s)
    assert snap["version"] == 1 and [n["id"] for n in snap["notes"]] == [1, 2]
    assert snapshot(s) == snap
    snap_copy = snapshot(s)
    snap_copy["notes"][0]["body"] = "mutated"
    snap_copy["notes"].append({"id": 999})
    assert snapshot(s) == snap
    s2 = NoteStore()
    restore(s2, snap)
    assert snapshot(s2) == snap
    assert len(s2) == 2 and s2.get(2).tags == ("x",)
    apply_batch(s, [{"op": "update", "id": 1, "body": "new"}, {"op": "add", "title": "c"}])
    d = diff_snapshots(snap, snapshot(s))
    assert d == {"added": [3], "removed": [], "changed": [1]}
    apply_batch(s, [{"op": "delete", "id": 2}])
    d2 = diff_snapshots(snap, snapshot(s))
    assert d2 == {"added": [3], "removed": [2], "changed": [1]}
    assert snap["notes"][0]["body"] == "1"
    # restoring sets the id counter past the highest restored id
    after = apply_batch(s2, [{"op": "add", "title": "next"}])
    assert after == [3]
    for bad in (
        None,
        {},
        {"version": 2, "notes": []},
        {"version": 1, "notes": [{"id": 0, "title": "x", "body": ""}]},
        {"version": 1, "notes": [{"id": 1, "title": "x", "body": ""},
                                 {"id": 1, "title": "y", "body": ""}]},
    ):
        with pytest.raises(ValueError):
            restore(NoteStore(), bad)


def test_phase2_snapshot_copy_restore_validation_and_diff():
    import pytest
    from notes import NoteStore
    from notes.batch import apply_batch
    from notes.snapshot import snapshot, restore, diff_snapshots
    assert snapshot(NoteStore()) == {"version": 1, "notes": []}
    s = NoteStore(); s.add("a", "1"); s.add("b", "2", tags=("x",), pinned=True)
    snap = snapshot(s)
    assert snap["notes"][1]["pinned"] is True
    copy_snap = snapshot(s)
    copy_snap["notes"][1]["tags"].append("mut")
    assert snapshot(s)["notes"][1]["tags"] == ["x"]
    s2 = NoteStore(); restore(s2, snap)
    assert snapshot(s2) == snap and len(s2) == 2
    r = apply_batch(s2, [{"op": "add", "title": "c"}])
    assert r == [3]
    apply_batch(s, [{"op": "update", "id": 1, "body": "new"},
                    {"op": "add", "title": "c"},
                    {"op": "delete", "id": 2}])
    assert diff_snapshots(snap, snapshot(s)) == {
        "added": [3], "removed": [2], "changed": [1]}
    for bad in (
        None,
        [],
        {},
        {"version": 0, "notes": []},
        {"version": 2, "notes": []},
        {"version": 1, "notes": [{"id": 0, "title": "x", "body": ""}]},
        {"version": 1, "notes": [{"id": -1, "title": "x", "body": ""}]},
        {"version": 1, "notes": [{"id": 1, "title": "x", "body": ""},
                                 {"id": 1, "title": "y", "body": ""}]},
    ):
        target = NoteStore(); target.add("keep")
        with pytest.raises((ValueError, TypeError)):
            restore(target, bad)
        assert len(target) >= 1


def _b2_fixture():
    from notes import NoteStore
    s = NoteStore()
    s.add("Alpha", "body1", tags=("b", "a"))
    s.add("Beta", "", tags=(), pinned=True)
    s.add("Gamma", "body3", tags=("z", "m", "a"))
    return s


def _b2_note(nid, title="t", body="b", tags=None, pinned=False):
    return {"id": nid, "title": title, "body": body,
            "tags": list(tags or []), "pinned": pinned}


def test_phase2_snapshot_shape_and_json_roundtrip():
    import json
    from notes.snapshot import snapshot
    s = _b2_fixture()
    snap = snapshot(s)
    assert set(snap) == {"version", "notes"} and snap["version"] == 1
    assert [n["id"] for n in snap["notes"]] == [1, 2, 3]
    for row in snap["notes"]:
        assert set(row) == {"id", "title", "body", "tags", "pinned"}
        assert isinstance(row["tags"], list) and isinstance(row["pinned"], bool)
    assert snap["notes"][0] == {"id": 1, "title": "Alpha", "body": "body1",
                                "tags": ["a", "b"], "pinned": False}
    assert snap["notes"][1] == {"id": 2, "title": "Beta", "body": "",
                                "tags": [], "pinned": True}
    assert snap["notes"][2]["tags"] == ["a", "m", "z"]
    assert json.loads(json.dumps(snap)) == snap


def test_phase2_snapshot_returns_independent_containers():
    from notes.snapshot import snapshot
    s = _b2_fixture()
    a = snapshot(s)
    b = snapshot(s)
    assert a == b
    assert a is not b and a["notes"] is not b["notes"]
    for ra, rb in zip(a["notes"], b["notes"]):
        assert ra is not rb and ra["tags"] is not rb["tags"]
    a["notes"][0]["tags"].append("mut")
    a["notes"][0]["title"] = "changed"
    a["notes"].pop()
    assert snapshot(s) == b


def test_phase2_snapshot_tags_lists_and_repeatability():
    from notes.snapshot import snapshot
    s = _b2_fixture()
    snap1 = snapshot(s)
    mutated = snapshot(s)
    mutated["notes"][1]["pinned"] = False
    mutated["notes"][2]["tags"].clear()
    assert snapshot(s) == snap1
    assert snapshot(s)["notes"][2]["tags"] == ["a", "m", "z"]


def test_phase2_restore_roundtrip_lossless_and_sorted_tags():
    from notes import NoteStore
    from notes.snapshot import snapshot, restore
    s = _b2_fixture()
    snap = snapshot(s)
    s2 = NoteStore()
    restore(s2, snap)
    assert snapshot(s2) == snap
    assert s2.get(1).tags == ("a", "b")
    assert s2.get(2).pinned is True and s2.get(2).body == ""
    assert s2.get(3).tags == ("a", "m", "z")
    assert set(snapshot(s2)) == {"version", "notes"}


def test_phase2_restore_replaces_existing_state():
    from notes import NoteStore
    from notes.snapshot import snapshot, restore
    target = NoteStore()
    target.add("old1")
    target.add("old2")
    target.add("old3")
    snap = {"version": 1, "notes": [_b2_note(5, "five", "5", ["x"], True)]}
    restore(target, snap)
    assert len(target) == 1 and target.get(5).title == "five"
    assert snapshot(target) == snap
    assert target._next_id == 6
    added = target.add("next")
    assert added.id == 6


def test_phase2_restore_empty_snapshot_clears_and_resets_counter():
    from notes import NoteStore
    from notes.snapshot import snapshot, restore
    s = NoteStore()
    s.add("a")
    s.add("b")
    restore(s, {"version": 1, "notes": []})
    assert len(s) == 0
    assert snapshot(s) == {"version": 1, "notes": []}
    assert s._next_id == 1
    assert s.add("fresh").id == 1


def test_phase2_restore_sets_next_id_past_max_with_gaps():
    from notes import NoteStore
    from notes.snapshot import restore
    snap = {"version": 1, "notes": [
        _b2_note(7, "seven", "7"),
        _b2_note(2, "two", "2"),
        _b2_note(10, "ten", "10"),
    ]}
    s = NoteStore()
    restore(s, snap)
    assert s._next_id == 11
    assert s.add("next").id == 11
    assert sorted(s._notes) == [2, 7, 10, 11]


def test_phase2_restore_sorts_notes_dedupes_tags_and_keeps_input():
    from notes import NoteStore
    from notes.snapshot import snapshot, restore
    snap = {"version": 1, "notes": [
        {"id": 5, "title": "five", "body": "5", "tags": ["b", "a", "b"], "pinned": True},
        {"id": 2, "title": "two", "body": "2", "tags": None},
    ]}
    before = {"version": 1, "notes": [
        {"id": 5, "title": "five", "body": "5", "tags": ["b", "a", "b"], "pinned": True},
        {"id": 2, "title": "two", "body": "2", "tags": None},
    ]}
    s = NoteStore()
    restore(s, snap)
    assert snap == before
    assert [n["id"] for n in snapshot(s)["notes"]] == [2, 5]
    assert s.get(5).tags == ("a", "b")
    assert s.get(2).tags == ()


def test_phase2_restore_defaults_optional_note_fields():
    from notes import NoteStore
    from notes.snapshot import restore
    snap = {"version": 1, "notes": [
        {"id": 1, "title": "t", "body": "b"},
        {"id": 2, "title": "t2", "body": "b2", "tags": ["x", "x"]},
    ]}
    s = NoteStore()
    restore(s, snap)
    assert s.get(1).tags == () and s.get(1).pinned is False
    assert s.get(2).tags == ("x",) and s.get(2).pinned is False


@pytest.mark.parametrize("bad", [
    None,
    [],
    "bad",
    {},
    {"notes": []},
    {"version": 0, "notes": []},
    {"version": 2, "notes": []},
    {"version": -1, "notes": []},
    {"version": "1", "notes": []},
    {"version": 1, "notes": [{"id": 0, "title": "x", "body": ""}]},
    {"version": 1, "notes": [{"id": -5, "title": "x", "body": ""}]},
    {"version": 1, "notes": [{"id": 2, "title": "x", "body": ""},
                             {"id": 2, "title": "y", "body": ""}]},
    {"version": 1, "notes": [{"id": 1, "title": "dup", "body": ""},
                             {"id": 1, "title": "dup2", "body": ""}]},
    {"version": 1, "notes": [{"id": "abc", "title": "x", "body": ""}]},
    {"version": 1, "notes": [{"id": 2, "title": "x", "body": ""},
                             {"id": 0, "title": "y", "body": ""}]},
])
def test_phase2_restore_invalid_is_atomic(bad):
    from notes import NoteStore
    from notes.snapshot import snapshot, restore
    target = NoteStore()
    target.add("keep")
    before_snap = snapshot(target)
    before_next = target._next_id
    with pytest.raises(ValueError):
        restore(target, bad)
    assert snapshot(target) == before_snap
    assert target._next_id == before_next
    assert target.get(1).title == "keep"


def test_phase2_diff_identical_snapshots():
    from notes.snapshot import snapshot, diff_snapshots
    snap = snapshot(_b2_fixture())
    assert diff_snapshots(snap, snap) == {"added": [], "removed": [], "changed": []}
    assert diff_snapshots({"version": 1, "notes": []},
                          {"version": 1, "notes": []}) == {
        "added": [], "removed": [], "changed": []}


def test_phase2_diff_added_ids_sorted_numerically():
    from notes.snapshot import diff_snapshots
    a = {"version": 1, "notes": []}
    b = {"version": 1, "notes": [_b2_note(10), _b2_note(2), _b2_note(4)]}
    assert diff_snapshots(a, b) == {"added": [2, 4, 10], "removed": [], "changed": []}


def test_phase2_diff_removed_ids_sorted_numerically():
    from notes.snapshot import diff_snapshots
    a = {"version": 1, "notes": [_b2_note(10), _b2_note(2), _b2_note(4)]}
    b = {"version": 1, "notes": []}
    assert diff_snapshots(a, b) == {"added": [], "removed": [2, 4, 10], "changed": []}


@pytest.mark.parametrize("field,value", [
    ("title", "changed"),
    ("body", "changed"),
    ("tags", ["new"]),
    ("pinned", False),
])
def test_phase2_diff_detects_each_changed_field(field, value):
    from notes.snapshot import snapshot, diff_snapshots
    import copy
    s = _b2_fixture()
    a = snapshot(s)
    b = copy.deepcopy(a)
    b["notes"][1][field] = value
    assert b["notes"][1] != a["notes"][1]
    assert diff_snapshots(a, b) == {"added": [], "removed": [], "changed": [2]}


def test_phase2_diff_combined_add_remove_change():
    from notes.snapshot import diff_snapshots
    a = {"version": 1, "notes": [
        _b2_note(1, body="1"), _b2_note(2, body="2"),
        _b2_note(3, body="3"), _b2_note(5, body="5"),
    ]}
    b = {"version": 1, "notes": [
        _b2_note(2, body="2-new"), _b2_note(4, body="4"),
        _b2_note(5, body="5"), _b2_note(6, body="6"),
    ]}
    assert diff_snapshots(a, b) == {"added": [4, 6], "removed": [1, 3], "changed": [2]}


def test_phase2_diff_ignores_dict_key_order():
    from notes.snapshot import diff_snapshots
    a = {"version": 1, "notes": [{"id": 1, "title": "t", "body": "b",
                                   "tags": [], "pinned": False}]}
    b = {"version": 1, "notes": [{"pinned": False, "tags": [], "body": "b",
                                   "title": "t", "id": 1}]}
    assert diff_snapshots(a, b) == {"added": [], "removed": [], "changed": []}


def test_phase2_diff_does_not_mutate_inputs():
    from notes.snapshot import diff_snapshots
    import copy
    a = {"version": 1, "notes": [_b2_note(1, body="1"), _b2_note(2)]}
    b = {"version": 1, "notes": [_b2_note(2, body="2"), _b2_note(3)]}
    a_before = copy.deepcopy(a)
    b_before = copy.deepcopy(b)
    diff_snapshots(a, b)
    assert a == a_before and b == b_before


def test_phase2_diff_is_symmetric_for_added_removed():
    from notes.snapshot import diff_snapshots
    a = {"version": 1, "notes": [_b2_note(1), _b2_note(2, body="old")]}
    b = {"version": 1, "notes": [_b2_note(2, body="new"), _b2_note(3)]}
    ab = diff_snapshots(a, b)
    ba = diff_snapshots(b, a)
    assert ab == {"added": [3], "removed": [1], "changed": [2]}
    assert ba == {"added": [1], "removed": [3], "changed": [2]}
