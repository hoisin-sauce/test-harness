import copy
import hashlib
import json
from notes import NoteStore
from notes.audit import record_event, audit_log, verify_chain


def test_audit_chain_tamper():
    s = NoteStore()
    s.add("a")
    assert verify_chain(NoteStore()) is True
    assert record_event(s, "add", {"id": 1}) == 1
    assert record_event(s, "tag", {"id": 1, "tag": "x"}) == 2
    assert record_event(s, "noop") == 3
    log = audit_log(s)
    assert [e["seq"] for e in log] == [1, 2, 3]
    assert log[0]["prev"] == "0" * 64
    assert log[1]["prev"] == log[0]["hash"]
    assert log[2]["prev"] == log[1]["hash"]
    assert log[2]["data"] == {}
    raw = json.dumps({"seq": 1, "kind": "add", "data": {"id": 1}, "prev": "0" * 64},
                     sort_keys=True, separators=(",", ":"))
    assert log[0]["hash"] == hashlib.sha256(raw.encode("utf-8")).hexdigest()
    assert verify_chain(s) is True
    # mutating returned copies must not affect the store
    log2 = audit_log(s)
    log2.append({"bad": 1})
    log[0]["kind"] = "evil"
    assert audit_log(s)[0]["kind"] == "add"
    assert verify_chain(s) is True
    for mutate in (
        lambda e: e.__setitem__("kind", "tampered"),
        lambda e: e.__setitem__("data", {"id": 999}),
        lambda e: e.__setitem__("hash", "0" * 64),
        lambda e: e.__setitem__("prev", "1" * 64),
        lambda e: e.__setitem__("seq", 99),
    ):
        s2 = NoteStore()
        record_event(s2, "add", {"id": 1})
        record_event(s2, "tag", {"id": 1, "tag": "x"})
        mutate(s2._audit[1])
        assert verify_chain(s2) is False
    s3 = NoteStore()
    record_event(s3, "add", {"id": 1})
    del s3._audit[0]["hash"]
    assert verify_chain(s3) is False

import pytest


def test_phase3_audit_edges_and_deep_copy():
    import copy
    import hashlib
    import json
    from notes import NoteStore
    from notes.audit import record_event, audit_log, verify_chain
    s = NoteStore()
    assert verify_chain(s) is True
    assert record_event(s, "add") == 1
    assert record_event(s, "tag", {"tag": "x"}) == 2
    assert audit_log(s)[0]["data"] == {}
    shown = audit_log(s)
    shown[0]["data"]["mutated"] = True
    shown.append({"seq": 99})
    assert audit_log(s)[0]["data"] == {}
    assert len(audit_log(s)) == 2
    log = audit_log(s)
    assert log[1]["prev"] == log[0]["hash"]
    for bad_mut in (
        lambda e: e.pop("data"),
        lambda e: e.pop("prev"),
        lambda e: e.__setitem__("prev", "1" * 64),
        lambda e: e.__setitem__("seq", 7),
        lambda e: e.__setitem__("hash", "f" * 64),
    ):
        s2 = NoteStore(); record_event(s2, "k", {"n": 1}); bad_mut(s2._audit[0])
        assert verify_chain(s2) is False
    s3 = NoteStore(); record_event(s3, "k", {"n": 1})
    s3._audit[0]["data"]["n"] = 2
    assert verify_chain(s3) is False


def _p3_hash(seq, kind, data, prev):
    import hashlib
    import json
    raw = json.dumps({"seq": seq, "kind": kind, "data": data, "prev": prev},
                     sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("kind,data", [
    ("add", {"id": 1}),
    ("nested", {"nested": {"b": 2, "a": 1}, "list": [3, 1]}),
    ("unicode", {"text": "héllo"}),
])
def test_phase3_record_event_canonical_hash(kind, data):
    from notes import NoteStore
    from notes.audit import record_event, audit_log
    s = NoteStore()
    assert record_event(s, kind, data) == 1
    log = audit_log(s)
    assert len(log) == 1
    ev = log[0]
    assert set(ev) == {"seq", "kind", "data", "prev", "hash"}
    assert ev["seq"] == 1
    assert ev["kind"] == kind
    assert ev["data"] == data
    assert ev["prev"] == "0" * 64
    assert ev["hash"] == _p3_hash(1, kind, data, "0" * 64)


@pytest.mark.parametrize("count", [1, 2, 5])
def test_phase3_chain_sequence_and_linkage(count):
    from notes import NoteStore
    from notes.audit import record_event, audit_log, verify_chain
    s = NoteStore()
    results = [record_event(s, "evt", {"i": i}) for i in range(count)]
    assert results == list(range(1, count + 1))
    log = audit_log(s)
    assert [e["seq"] for e in log] == list(range(1, count + 1))
    assert log[0]["prev"] == "0" * 64
    for prev, cur in zip(log, log[1:]):
        assert cur["prev"] == prev["hash"]
    for ev in log:
        assert ev["hash"] == _p3_hash(ev["seq"], ev["kind"], ev["data"], ev["prev"])
    assert verify_chain(s) is True


@pytest.mark.parametrize("data", [None, {}])
def test_phase3_record_event_default_data(data):
    from notes import NoteStore
    from notes.audit import record_event, audit_log, verify_chain
    s = NoteStore()
    assert record_event(s, "noop", data) == 1
    assert audit_log(s)[0]["data"] == {}
    assert verify_chain(s) is True


def test_phase3_record_event_copies_input_dict():
    from notes import NoteStore
    from notes.audit import record_event, audit_log
    s = NoteStore()
    payload = {"id": 1}
    record_event(s, "add", payload)
    payload["id"] = 99
    assert audit_log(s)[0]["data"] == {"id": 1}


def test_phase3_audit_log_empty_and_independent_containers():
    from notes import NoteStore
    from notes.audit import record_event, audit_log, verify_chain
    empty = NoteStore()
    first = audit_log(empty)
    assert first == []
    first.append({"seq": 1})
    assert audit_log(empty) == []
    s = NoteStore()
    record_event(s, "add", {"id": 1})
    a = audit_log(s)
    b = audit_log(s)
    assert a == b and a is not b and a[0] is not b[0]
    a.clear()
    assert audit_log(s)[0]["seq"] == 1
    assert verify_chain(s) is True


@pytest.mark.parametrize("field", ["kind", "data", "hash"])
def test_phase3_audit_log_mutation_does_not_touch_store(field):
    from notes import NoteStore
    from notes.audit import record_event, audit_log, verify_chain
    s = NoteStore()
    record_event(s, "add", {"id": 1})
    record_event(s, "tag", {"id": 1, "tag": "x"})
    copied = audit_log(s)
    if field == "kind":
        copied[0]["kind"] = "tampered"
    elif field == "data":
        copied[0]["data"]["id"] = 999
    else:
        copied[0]["hash"] = "0" * 64
    assert audit_log(s)[0]["kind"] == "add"
    assert audit_log(s)[0]["data"] == {"id": 1}
    assert verify_chain(s) is True


def test_phase3_audit_log_deep_copies_nested_data():
    from notes import NoteStore
    from notes.audit import record_event, audit_log, verify_chain
    s = NoteStore()
    record_event(s, "add", {"nested": {"items": [1, 2]}})
    copied = audit_log(s)
    copied[0]["data"]["nested"]["items"].append(3)
    copied[0]["data"]["nested"]["extra"] = True
    assert audit_log(s)[0]["data"] == {"nested": {"items": [1, 2]}}
    assert verify_chain(s) is True


def test_phase3_verify_chain_ignores_unrelated_notes():
    from notes import NoteStore
    from notes.audit import verify_chain
    s = NoteStore()
    s.add("a", "body", tags=("x",), pinned=True)
    assert verify_chain(s) is True


@pytest.mark.parametrize("key", ["seq", "kind", "data", "prev", "hash"])
def test_phase3_verify_chain_missing_required_key(key):
    from notes import NoteStore
    from notes.audit import record_event, verify_chain
    s = NoteStore()
    record_event(s, "add", {"id": 1})
    del s._audit[0][key]
    assert verify_chain(s) is False


def test_phase3_verify_chain_reordered_events():
    from notes import NoteStore
    from notes.audit import record_event, verify_chain
    s = NoteStore()
    record_event(s, "a", {"n": 1})
    record_event(s, "b", {"n": 2})
    s._audit[0], s._audit[1] = s._audit[1], s._audit[0]
    assert verify_chain(s) is False


def test_phase3_verify_chain_duplicate_event_append():
    from notes import NoteStore
    from notes.audit import record_event, verify_chain
    import copy
    s = NoteStore()
    record_event(s, "a", {"n": 1})
    s._audit.append(copy.deepcopy(s._audit[0]))
    assert verify_chain(s) is False


def test_phase3_verify_chain_deleted_middle_event():
    from notes import NoteStore
    from notes.audit import record_event, verify_chain
    s = NoteStore()
    record_event(s, "a", {"n": 1})
    record_event(s, "b", {"n": 2})
    record_event(s, "c", {"n": 3})
    del s._audit[1]
    assert verify_chain(s) is False


def test_phase3_verify_chain_deleted_first_event():
    from notes import NoteStore
    from notes.audit import record_event, verify_chain
    s = NoteStore()
    record_event(s, "a", {"n": 1})
    record_event(s, "b", {"n": 2})
    del s._audit[0]
    assert verify_chain(s) is False


def test_phase3_verify_chain_nested_data_tamper():
    from notes import NoteStore
    from notes.audit import record_event, verify_chain
    s = NoteStore()
    record_event(s, "add", {"nested": {"x": 1}})
    s._audit[0]["data"]["nested"]["x"] = 2
    assert verify_chain(s) is False


def test_phase3_verify_chain_does_not_mutate_log():
    from notes import NoteStore
    from notes.audit import record_event, audit_log, verify_chain
    s = NoteStore()
    record_event(s, "add", {"id": 1})
    record_event(s, "tag", {"id": 1, "tag": "x"})
    before = audit_log(s)
    assert verify_chain(s) is True
    assert audit_log(s) == before


def test_phase3_hash_deterministic_across_stores_and_data():
    from notes import NoteStore
    from notes.audit import record_event, audit_log
    s1 = NoteStore()
    s2 = NoteStore()
    record_event(s1, "add", {"a": 1, "b": 2})
    record_event(s2, "add", {"b": 2, "a": 1})
    h1 = audit_log(s1)[0]["hash"]
    h2 = audit_log(s2)[0]["hash"]
    assert h1 == h2
    s3 = NoteStore()
    record_event(s3, "add", {"a": 1, "b": 3})
    assert audit_log(s3)[0]["hash"] != h1
    s4 = NoteStore()
    record_event(s4, "other", {"a": 1, "b": 2})
    assert audit_log(s4)[0]["hash"] != h1


def test_phase3_events_interleave_with_store_mutations():
    from notes import NoteStore
    from notes.audit import record_event, audit_log, verify_chain
    s = NoteStore()
    a = s.add("a")
    assert record_event(s, "add", {"id": a.id}) == 1
    apply_batch_like = s.add("b", tags=("Work",), pinned=True)
    assert record_event(s, "add", {"id": apply_batch_like.id}) == 2
    assert s.delete(a.id) is True
    assert record_event(s, "delete", {"id": a.id}) == 3
    log = audit_log(s)
    assert [e["seq"] for e in log] == [1, 2, 3]
    assert [e["kind"] for e in log] == ["add", "add", "delete"]
    assert verify_chain(s) is True
