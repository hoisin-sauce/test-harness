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
