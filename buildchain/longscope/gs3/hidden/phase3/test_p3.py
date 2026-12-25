import copy
from notes import NoteStore
from notes.batch import apply_batch
from notes.snapshot import snapshot
from notes.merge import merge_snapshots


def _st():
    s = NoteStore()
    s.add("a", "1")
    s.add("b", "2")
    s.add("c", "3")
    return snapshot(s)


def test_merge_threeway():
    base = _st()
    local = copy.deepcopy(base)
    remote = copy.deepcopy(base)
    local["notes"][0]["body"] = "L"
    remote["notes"][1]["body"] = "R"
    base_copy = copy.deepcopy(base)
    local_copy = copy.deepcopy(local)
    remote_copy = copy.deepcopy(remote)
    out = merge_snapshots(base, local, remote)
    assert out["conflicts"] == []
    by = {n["id"]: n for n in out["state"]["notes"]}
    assert by[1]["body"] == "L" and by[2]["body"] == "R" and by[3]["body"] == "3"
    assert out["state"]["version"] == 1
    assert isinstance(out["applied"], list)
    assert base == base_copy and local == local_copy and remote == remote_copy
    # same change both sides is not conflict
    remote2 = copy.deepcopy(local)
    assert merge_snapshots(base, local, remote2)["conflicts"] == []
    # conflicting edits keep local in state
    remote3 = copy.deepcopy(local)
    remote3["notes"][0]["body"] = "R"
    out3 = merge_snapshots(base, local, remote3)
    assert out3["conflicts"] and out3["state"]["notes"][0]["body"] == "L"
    # delete vs modify conflict
    local_del = copy.deepcopy(base)
    local_del["notes"] = [n for n in local_del["notes"] if n["id"] != 3]
    remote_mod = copy.deepcopy(base)
    remote_mod["notes"][2]["body"] = "M"
    out4 = merge_snapshots(base, local_del, remote_mod)
    ids = [n["id"] for n in out4["state"]["notes"]]
    assert out4["conflicts"] and 3 not in ids
    # addition on one side applies; identical addition on both sides agrees
    local_add = copy.deepcopy(base)
    local_add["notes"].append({"id": 4, "title": "d", "body": "4", "tags": [], "pinned": False})
    remote_add = copy.deepcopy(base)
    remote_add["notes"].append({"id": 5, "title": "e", "body": "5", "tags": [], "pinned": False})
    out5 = merge_snapshots(base, local_add, remote_add)
    by5 = {n["id"]: n for n in out5["state"]["notes"]}
    assert out5["conflicts"] == [] and set(by5) == {1, 2, 3, 4, 5}
    both_add = copy.deepcopy(base)
    both_add["notes"].append(copy.deepcopy(local_add["notes"][-1]))
    assert merge_snapshots(base, local_add, both_add)["conflicts"] == []
    # same-id differing additions conflict deterministically keeping local
    clash = copy.deepcopy(base)
    clash["notes"].append({"id": 4, "title": "other", "body": "x", "tags": [], "pinned": False})
    out6 = merge_snapshots(base, local_add, clash)
    by6 = {n["id"]: n for n in out6["state"]["notes"]}
    assert out6["conflicts"] and by6[4]["body"] == "4"
    # deletion only on local applies without conflict
    out7 = merge_snapshots(base, local_del, copy.deepcopy(base))
    assert out7["conflicts"] == [] and 3 not in {n["id"] for n in out7["state"]["notes"]}
    # deletion on both sides applies without conflict
    remote_del = copy.deepcopy(local_del)
    out8 = merge_snapshots(base, local_del, remote_del)
    assert out8["conflicts"] == [] and 3 not in {n["id"] for n in out8["state"]["notes"]}
    # inputs unchanged after all calls
    assert base == base_copy and local == local_copy and remote == remote_copy
    assert out5["state"]["notes"] is not local_add["notes"]
    # merge state roundtrips through a store
    s2 = NoteStore()
    from notes.snapshot import restore
    restore(s2, out5["state"])
    assert snapshot(s2) == out5["state"]

import pytest


def test_phase3_merge_all_branch_combinations():
    import copy
    from notes import NoteStore
    from notes.snapshot import snapshot, restore
    from notes.merge import merge_snapshots
    base = _st()
    # unchanged notes retained on both sides
    out = merge_snapshots(base, copy.deepcopy(base), copy.deepcopy(base))
    assert [n["id"] for n in out["state"]["notes"]] == [1, 2, 3]
    assert out["conflicts"] == []
    # same modification on both sides is not a conflict
    same = copy.deepcopy(base); same["notes"][0]["body"] = "same"
    out_same = merge_snapshots(base, copy.deepcopy(same), copy.deepcopy(same))
    assert out_same["conflicts"] == []
    assert out_same["state"]["notes"][0]["body"] == "same"
    # remote deletes while local unchanged: deletion applies without conflict
    remote_del = copy.deepcopy(base)
    remote_del["notes"] = [n for n in remote_del["notes"] if n["id"] != 3]
    out_rd = merge_snapshots(base, copy.deepcopy(base), remote_del)
    assert out_rd["conflicts"] == [] and 3 not in [n["id"] for n in out_rd["state"]["notes"]]
    # remote deletes while local modifies: conflict keeps local modified note
    local_mod = copy.deepcopy(base); local_mod["notes"][2]["body"] = "local"
    out_rm = merge_snapshots(base, local_mod, remote_del)
    assert out_rm["conflicts"]
    by_rm = {n["id"]: n for n in out_rm["state"]["notes"]}
    assert by_rm[3]["body"] == "local"
    # local deletes while remote unchanged: deletion applies without conflict
    local_del = copy.deepcopy(base)
    local_del["notes"] = [n for n in local_del["notes"] if n["id"] != 3]
    out_ld = merge_snapshots(base, local_del, copy.deepcopy(base))
    assert out_ld["conflicts"] == [] and 3 not in [n["id"] for n in out_ld["state"]["notes"]]
    # inputs and returned state do not alias
    base_before = copy.deepcopy(base); local_before = copy.deepcopy(local_mod); remote_before = copy.deepcopy(remote_del)
    out_alias = merge_snapshots(base, local_mod, remote_del)
    out_alias["state"]["notes"][0]["body"] = "mutated"
    assert base == base_before and local_mod == local_before and remote_del == remote_before
    assert isinstance(out_alias["applied"], list)
    # merged state round-trips through restore
    s2 = NoteStore(); restore(s2, out_same["state"])
    assert snapshot(s2) == out_same["state"]


def _b3_note(nid, title=None, body=None, tags=None, pinned=False):
    return {"id": nid, "title": title if title is not None else f"n{nid}",
            "body": body if body is not None else f"{nid}",
            "tags": list(tags or []), "pinned": pinned}


def _b3_by(snap):
    return {n["id"]: n for n in snap["notes"]}


def test_phase3_merge_identity_retains_all_notes():
    from notes.merge import merge_snapshots
    base = _st()
    out = merge_snapshots(base, copy.deepcopy(base), copy.deepcopy(base))
    assert out["conflicts"] == []
    assert out["state"] == base
    assert [n["id"] for n in out["state"]["notes"]] == [1, 2, 3]
    assert isinstance(out["applied"], list)


@pytest.mark.parametrize("nid,patch,field,expected", [
    (1, {"body": "L-body"}, "body", "L-body"),
    (2, {"tags": ["x", "y"]}, "tags", ["x", "y"]),
])
def test_phase3_merge_local_only_edit_applies(nid, patch, field, expected):
    from notes.merge import merge_snapshots
    base = _st()
    local = copy.deepcopy(base)
    remote = copy.deepcopy(base)
    _b3_by(local)[nid].update(patch)
    out = merge_snapshots(base, local, remote)
    assert out["conflicts"] == []
    assert out["state"]["notes"] == local["notes"]
    assert _b3_by(out["state"])[nid][field] == expected


@pytest.mark.parametrize("nid,patch,field,expected", [
    (1, {"title": "R-title"}, "title", "R-title"),
    (3, {"pinned": True}, "pinned", True),
])
def test_phase3_merge_remote_only_edit_applies(nid, patch, field, expected):
    from notes.merge import merge_snapshots
    base = _st()
    local = copy.deepcopy(base)
    remote = copy.deepcopy(base)
    _b3_by(remote)[nid].update(patch)
    out = merge_snapshots(base, local, remote)
    assert out["conflicts"] == []
    assert out["state"]["notes"] == remote["notes"]
    assert _b3_by(out["state"])[nid][field] == expected


@pytest.mark.parametrize("nid,patch,field,expected", [
    (1, {"body": "same"}, "body", "same"),
    (2, {"tags": ["t1", "t2"], "pinned": True}, "pinned", True),
])
def test_phase3_merge_identical_edit_both_sides_no_conflict(nid, patch, field, expected):
    from notes.merge import merge_snapshots
    base = _st()
    local = copy.deepcopy(base)
    remote = copy.deepcopy(base)
    _b3_by(local)[nid].update(patch)
    _b3_by(remote)[nid].update(patch)
    out = merge_snapshots(base, local, remote)
    assert out["conflicts"] == []
    assert _b3_by(out["state"])[nid][field] == expected
    assert out["state"]["notes"] == local["notes"]


@pytest.mark.parametrize("local_patch,remote_patch", [
    ({"body": "L"}, {"body": "R"}),
    ({"title": "Lt"}, {"title": "Rt"}),
    ({"body": "Lb"}, {"title": "Rt"}),
])
def test_phase3_merge_differing_edits_conflict_keep_local(local_patch, remote_patch):
    from notes.merge import merge_snapshots
    base = _st()
    local = copy.deepcopy(base)
    remote = copy.deepcopy(base)
    _b3_by(local)[2].update(local_patch)
    _b3_by(remote)[2].update(remote_patch)
    out = merge_snapshots(base, local, remote)
    assert len(out["conflicts"]) == 1
    by = _b3_by(out["state"])
    assert by[2] == _b3_by(local)[2]
    assert by[1] == _b3_by(base)[1] and by[3] == _b3_by(base)[3]


@pytest.mark.parametrize("local_notes,remote_notes,expected_ids,has_conflict,expected_body", [
    ([_b3_note(4, body="L4")], [], [1, 2, 3, 4], False, "L4"),
    ([], [_b3_note(4, body="R4")], [1, 2, 3, 4], False, "R4"),
    ([_b3_note(4, body="same")], [_b3_note(4, body="same")], [1, 2, 3, 4], False, "same"),
    ([_b3_note(4, body="L4")], [_b3_note(4, body="R4")], [1, 2, 3, 4], True, "L4"),
])
def test_phase3_merge_addition_branches(local_notes, remote_notes, expected_ids,
                                         has_conflict, expected_body):
    from notes.merge import merge_snapshots
    base = _st()
    local = copy.deepcopy(base)
    remote = copy.deepcopy(base)
    local["notes"].extend(copy.deepcopy(local_notes))
    remote["notes"].extend(copy.deepcopy(remote_notes))
    out = merge_snapshots(base, local, remote)
    ids = [n["id"] for n in out["state"]["notes"]]
    assert ids == expected_ids
    assert _b3_by(out["state"])[4]["body"] == expected_body
    if has_conflict:
        assert len(out["conflicts"]) == 1
    else:
        assert out["conflicts"] == []


@pytest.mark.parametrize("mode", [
    "local_delete_remote_unchanged",
    "remote_delete_local_unchanged",
    "both_delete",
    "local_delete_remote_modify",
    "local_modify_remote_delete",
])
def test_phase3_merge_deletion_branches(mode):
    from notes.merge import merge_snapshots
    base = _st()
    local = copy.deepcopy(base)
    remote = copy.deepcopy(base)
    if mode in ("local_delete_remote_unchanged", "both_delete",
                "local_delete_remote_modify"):
        local["notes"] = [n for n in local["notes"] if n["id"] != 2]
    if mode in ("remote_delete_local_unchanged", "both_delete",
                "local_modify_remote_delete"):
        remote["notes"] = [n for n in remote["notes"] if n["id"] != 2]
    if mode == "local_delete_remote_modify":
        _b3_by(remote)[2]["body"] = "R"
    if mode == "local_modify_remote_delete":
        _b3_by(local)[2]["body"] = "L"
    out = merge_snapshots(base, local, remote)
    by = _b3_by(out["state"])
    if mode in ("local_delete_remote_unchanged", "remote_delete_local_unchanged",
                "both_delete"):
        assert 2 not in by
        assert out["conflicts"] == []
    elif mode == "local_delete_remote_modify":
        assert 2 not in by
        assert len(out["conflicts"]) == 1
    else:
        assert by[2]["body"] == "L"
        assert len(out["conflicts"]) == 1


def test_phase3_merge_mixed_operations_across_ids():
    from notes.merge import merge_snapshots
    base = _st()
    local = copy.deepcopy(base)
    local["notes"] = [n for n in local["notes"] if n["id"] != 2]
    _b3_by(local)[1]["body"] = "L1"
    local["notes"].append(_b3_note(4, body="L4"))
    remote = copy.deepcopy(base)
    remote["notes"] = [n for n in remote["notes"] if n["id"] != 2]
    _b3_by(remote)[3]["body"] = "R3"
    remote["notes"].append(_b3_note(5, body="R5"))
    out = merge_snapshots(base, local, remote)
    assert out["conflicts"] == []
    by = _b3_by(out["state"])
    assert sorted(by) == [1, 3, 4, 5]
    assert by[1]["body"] == "L1" and by[3]["body"] == "R3"
    assert by[4]["body"] == "L4" and by[5]["body"] == "R5"
    assert out["state"]["notes"] == [by[i] for i in sorted(by)]


def test_phase3_merge_multiple_conflicts_and_delete_vs_modify():
    from notes.merge import merge_snapshots
    base = _st()
    local = copy.deepcopy(base)
    remote = copy.deepcopy(base)
    _b3_by(local)[1]["body"] = "L1"
    _b3_by(remote)[1]["body"] = "R1"
    _b3_by(local)[2]["body"] = "L2"
    _b3_by(remote)[2]["body"] = "R2"
    local["notes"] = [n for n in local["notes"] if n["id"] != 3]
    _b3_by(remote)[3]["body"] = "R3"
    out = merge_snapshots(base, local, remote)
    assert len(out["conflicts"]) == 3
    by = _b3_by(out["state"])
    assert sorted(by) == [1, 2]
    assert by[1]["body"] == "L1" and by[2]["body"] == "L2"


def test_phase3_merge_does_not_mutate_or_alias_inputs():
    from notes.merge import merge_snapshots
    base = _st()
    local = copy.deepcopy(base)
    remote = copy.deepcopy(base)
    _b3_by(local)[1]["body"] = "L"
    _b3_by(remote)[2]["body"] = "R"
    _b3_by(local)[3]["tags"] = ["x"]
    before = (copy.deepcopy(base), copy.deepcopy(local), copy.deepcopy(remote))
    out = merge_snapshots(base, local, remote)
    assert out["state"]["notes"] is not local["notes"]
    assert out["state"]["notes"][0] is not local["notes"][0]
    out["state"]["notes"][0]["body"] = "mutated"
    out["state"]["notes"][0]["tags"].append("mut")
    out["conflicts"].append({"id": 99, "kind": "conflict"})
    out["applied"].append(999)
    assert base == before[0]
    assert local == before[1]
    assert remote == before[2]


def test_phase3_merge_applied_is_list_of_ids():
    from notes.merge import merge_snapshots
    base = _st()
    scenarios = []
    scenarios.append((copy.deepcopy(base), copy.deepcopy(base)))
    local = copy.deepcopy(base)
    local["notes"].append(_b3_note(4))
    scenarios.append((local, copy.deepcopy(base)))
    local = copy.deepcopy(base)
    local["notes"] = [n for n in local["notes"] if n["id"] != 2]
    scenarios.append((local, copy.deepcopy(base)))
    local = copy.deepcopy(base)
    remote = copy.deepcopy(base)
    _b3_by(local)[1]["body"] = "L"
    _b3_by(remote)[1]["body"] = "R"
    scenarios.append((local, remote))
    for l_snap, r_snap in scenarios:
        out = merge_snapshots(base, l_snap, r_snap)
        assert isinstance(out["applied"], list)
        assert all(isinstance(x, int) and not isinstance(x, bool) for x in out["applied"])


def test_phase3_merge_state_structure_sorted_ids_and_version():
    from notes.merge import merge_snapshots
    base = {"version": 1, "notes": [_b3_note(5), _b3_note(2)]}
    local = copy.deepcopy(base)
    local["notes"].append(_b3_note(1))
    remote = copy.deepcopy(base)
    remote["notes"].append(_b3_note(3))
    out = merge_snapshots(base, local, remote)
    assert set(out) == {"state", "conflicts", "applied"}
    assert out["state"]["version"] == 1
    assert [n["id"] for n in out["state"]["notes"]] == [1, 2, 3, 5]
    assert out["conflicts"] == []
    assert isinstance(out["state"]["notes"], list)


def test_phase3_merge_empty_and_fully_deleted_scenarios():
    from notes.merge import merge_snapshots
    empty = {"version": 1, "notes": []}
    out_empty = merge_snapshots(empty, copy.deepcopy(empty), copy.deepcopy(empty))
    assert out_empty["state"] == {"version": 1, "notes": []}
    assert out_empty["conflicts"] == [] and isinstance(out_empty["applied"], list)
    local = copy.deepcopy(empty)
    local["notes"].append(_b3_note(1))
    out_add = merge_snapshots(empty, local, copy.deepcopy(empty))
    assert out_add["conflicts"] == []
    assert [n["id"] for n in out_add["state"]["notes"]] == [1]
    base = {"version": 1, "notes": [_b3_note(1)]}
    out_del = merge_snapshots(base, copy.deepcopy(empty), copy.deepcopy(empty))
    assert out_del["conflicts"] == []
    assert out_del["state"]["notes"] == []
    assert out_del["state"]["version"] == 1
