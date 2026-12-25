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
