"""Fourth gold white-box fixture: journal sequencing, filtering and redaction.

Self-contained (does not import the other gold modules).  Same standard: the
white-box tests must be `enforced` against the hand-written mutant set, with
mutation score 1.0 and target coverage reached.

Run: python -m pytest tools/test_invariant_gold2.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import invariant_tests as it

JOURNAL_SRC = '''\
SECRET_KEYS = ("api_key", "token", "password")


def redact(obj):
    if isinstance(obj, dict):
        return {k: ("***" if any(s in k.lower() for s in SECRET_KEYS) else redact(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(x) for x in obj]
    return obj


class Journal:
    def __init__(self):
        self.events = []
        self._seq = 0

    def append(self, kind, payload=None):
        if not str(kind).strip():
            raise ValueError("kind must not be blank")
        self._seq += 1
        self.events.append({"seq": self._seq, "kind": kind,
                            "payload": redact(payload or {})})
        return self._seq

    def list_events(self, after_seq=0, limit=100):
        out = [e for e in self.events if e["seq"] > after_seq]
        return out[:limit]

    def latest(self, kind=None):
        for e in reversed(self.events):
            if kind is None or e["kind"] == kind:
                return e
        return None
'''

JOURNAL_INVARIANT = {
    "id": "G4",
    "statement": (
        "Journal.append assigns strictly increasing seq starting at 1, rejects "
        "blank kinds with ValueError without consuming a seq, stores a copied "
        "payload with secret-like keys redacted recursively (case-insensitive), "
        "list_events is seq-ordered and honours after_seq and limit, and latest "
        "returns the highest-seq event, optionally filtered by kind"
    ),
    "target": "journalpkg.journal:Journal.append",
}

JOURNAL_CODE = '''\
from journalpkg.journal import Journal


def test_seq_starts_at_one_and_increases():
    j = Journal()
    assert j.append("a") == 1
    assert j.append("b") == 2
    assert [e["seq"] for e in j.list_events()] == [1, 2]


def test_blank_kind_rejected_without_consuming_seq():
    j = Journal()
    raised = False
    try:
        j.append("   ")
    except ValueError:
        raised = True
    assert raised, "blank kind must raise"
    assert j.append("a") == 1


def test_payload_redacted_recursively_and_copied():
    j = Journal()
    payload = {"api_key": "sk-1", "nested": {"token": "t", "ok": 1},
               "items": [{"password": "p"}]}
    j.append("e", payload)
    stored = j.list_events()[0]["payload"]
    assert stored["api_key"] == "***"
    assert stored["nested"]["token"] == "***"
    assert stored["nested"]["ok"] == 1
    assert stored["items"][0]["password"] == "***"
    payload["nested"]["ok"] = 999
    assert j.list_events()[0]["payload"]["nested"]["ok"] == 1


def test_redaction_is_case_insensitive():
    j = Journal()
    j.append("e", {"API_KEY": "x", "AccessToken": "y", "plain": "z"})
    stored = j.list_events()[0]["payload"]
    assert stored["API_KEY"] == "***"
    assert stored["AccessToken"] == "***"
    assert stored["plain"] == "z"


def test_list_events_after_seq_and_limit():
    j = Journal()
    for _ in range(5):
        j.append("k")
    assert [e["seq"] for e in j.list_events(after_seq=2)] == [3, 4, 5]
    assert [e["seq"] for e in j.list_events(limit=2)] == [1, 2]
    assert [e["seq"] for e in j.list_events(after_seq=1, limit=2)] == [2, 3]
    assert j.list_events(limit=0) == []
    assert j.list_events(after_seq=99) == []


def test_list_root_payload_redacted():
    j = Journal()
    j.append("e", [{"token": "t"}, {"ok": 2}])
    stored = j.list_events()[0]["payload"]
    assert stored[0]["token"] == "***"
    assert stored[1]["ok"] == 2


def test_latest_filters_by_kind():
    j = Journal()
    assert j.latest() is None
    j.append("a", {"n": 1})
    j.append("b", {"n": 2})
    j.append("a", {"n": 3})
    assert j.latest()["payload"]["n"] == 3
    assert j.latest("b")["payload"]["n"] == 2
    assert j.latest("zzz") is None


def test_matrix_property():
    j = Journal()
    ref = []
    for i, k in enumerate(["a", "b", "a", "c"]):
        seq = j.append(k, {"i": i, "token": f"t{i}"})
        ref.append({"seq": i + 1, "kind": k})
        assert seq == i + 1
        assert j.latest(k)["seq"] == seq
    got = [(e["seq"], e["kind"]) for e in j.list_events()]
    assert got == [(r["seq"], r["kind"]) for r in ref]
    for e in j.list_events():
        assert e["payload"]["token"] == "***"
    for cut in range(len(ref) + 1):
        assert [e["seq"] for e in j.list_events(after_seq=cut)] == [
            r["seq"] for r in ref if r["seq"] > cut]
'''

JOURNAL_MUTATIONS = [
    {"description": "seq increments by two",
     "edits": [{"path": "journalpkg/journal.py", "find": "self._seq += 1",
                "replace": "self._seq += 2"}]},
    {"description": "blank kind accepted",
     "edits": [{"path": "journalpkg/journal.py", "find": "if not str(kind).strip():",
                "replace": "if False:"}]},
    {"description": "whitespace-only kind accepted (no strip)",
     "edits": [{"path": "journalpkg/journal.py", "find": "if not str(kind).strip():",
                "replace": "if not kind:"}]},
    {"description": "nested values not redacted",
     "edits": [{"path": "journalpkg/journal.py", "find": "else redact(v)",
                "replace": "else v"}]},
    {"description": "redaction is case-sensitive",
     "edits": [{"path": "journalpkg/journal.py", "find": "s in k.lower()",
                "replace": "s in k"}]},
    {"description": "list items not redacted",
     "edits": [{"path": "journalpkg/journal.py",
                "find": "return [redact(x) for x in obj]",
                "replace": "return obj"}]},
    {"description": "after_seq ignored",
     "edits": [{"path": "journalpkg/journal.py", "find": "e[\"seq\"] > after_seq",
                "replace": "True"}]},
    {"description": "limit ignored",
     "edits": [{"path": "journalpkg/journal.py", "find": "return out[:limit]",
                "replace": "return out"}]},
    {"description": "limit off-by-one",
     "edits": [{"path": "journalpkg/journal.py", "find": "return out[:limit]",
                "replace": "return out[:limit - 1]"}]},
    {"description": "latest returns the payload instead of the event",
     "edits": [{"path": "journalpkg/journal.py", "find": "                return e",
                "replace": "                return e[\"payload\"]"}]},
    {"description": "latest scans oldest first",
     "edits": [{"path": "journalpkg/journal.py", "find": "for e in reversed(self.events):",
                "replace": "for e in self.events:"}]},
    {"description": "latest ignores the kind filter",
     "edits": [{"path": "journalpkg/journal.py",
                "find": "if kind is None or e[\"kind\"] == kind:",
                "replace": "if kind is None:"}]},
    {"description": "payload stored unredacted and aliased",
     "edits": [{"path": "journalpkg/journal.py",
                "find": "\"payload\": redact(payload or {})",
                "replace": "\"payload\": payload or {}"}]},
]


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def test_gold_journal(tmp_path):
    ws = tmp_path / "journalws"
    (ws / "journalpkg").mkdir(parents=True)
    (ws / "journalpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "journalpkg" / "journal.py").write_text(JOURNAL_SRC, encoding="utf-8")
    invs = it.normalize_invariants([JOURNAL_INVARIANT])
    payload = {"tests": [{"name": "test_journal_white_box", "kind": "positive",
                          "code": JOURNAL_CODE}],
               "mutations": JOURNAL_MUTATIONS}
    gen = it.generate_tests(_chat(payload), invs, ws)
    r = it.validate_generated(gen, ws, coverage=True, min_valid_mutants=3)[0]
    assert r["verdict"] == "enforced", r
    assert r["mutation_score"] == 1.0, [m for m in r["mutations"] if not m["caught"]]
    assert r["valid_mutants"] >= 8
    assert r["coverage"]["target_reached"] is True
