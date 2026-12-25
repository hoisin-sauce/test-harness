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
