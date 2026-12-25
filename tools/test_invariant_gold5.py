"""Seventh gold white-box fixture: recursive secret redaction.

Self-contained (does not import the other gold modules).  Same standard: the
white-box tests must be `enforced` against the hand-written mutant set, with
mutation score 1.0 and target coverage reached.

Run: python -m pytest tools/test_invariant_gold5.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import invariant_tests as it

REDACT_SRC = '''\
"""Recursive secret redaction for structured payloads and free text."""
import re

SECRET_KEYS = ("api_key", "token", "password")

_BEARER = re.compile(r"(?i)bearer +[A-Za-z0-9._~+/=-]+")
_SK_KEY = re.compile(r"sk-[A-Za-z0-9_-]+")


def _is_secret(key):
    low = str(key).lower()
    return any(secret in low for secret in SECRET_KEYS)


def redact(obj):
    if isinstance(obj, dict):
        return {k: ("***" if _is_secret(k) else redact(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(x) for x in obj]
    return obj


def redact_text(text):
    out = _BEARER.sub("***", str(text))
    return _SK_KEY.sub("***", out)
'''

REDACT_INVARIANT = {
    "id": "G7",
    "statement": (
        "redact never mutates its input and rebuilds containers: a dict becomes "
        "a new dict where a value is replaced by '***' when any of SECRET_KEYS "
        "is a case-insensitive substring of str(key) (without recursing into "
        "that value) and every other value is recursively redacted; a list "
        "becomes a new list with every item recursively redacted; any other "
        "value is returned unchanged, so non-secret values survive; redact is "
        "idempotent: redact(redact(x)) == redact(x); redact_text masks every "
        "'sk-...' API key and every case-insensitive 'bearer' + spaces + token "
        "credential in a string with '***'"
    ),
    "target": "redactpkg.redact:redact",
    "covers": ["redact", "redact_text", "SECRET_KEYS"],
}

REDACT_CODE_A = '''\
from redactpkg.redact import SECRET_KEYS, redact, redact_text


def test_secret_keys_constant():
    assert SECRET_KEYS == ("api_key", "token", "password")


def test_nested_dict_and_list_are_redacted():
    data = {"api_key": "sk-1", "nested": {"token": "t", "ok": 1},
            "items": [{"password": "p"}, {"ok": [{"token": "deep"}]}]}
    got = redact(data)
    assert got["api_key"] == "***"
    assert got["nested"]["token"] == "***"
    assert got["nested"]["ok"] == 1
    assert got["items"][0]["password"] == "***"
    assert got["items"][1]["ok"][0]["token"] == "***"
    assert isinstance(got["items"], list)


def test_matching_is_case_insensitive_and_substring():
    got = redact({"API_KEY": "x", "Access-Token": "y", "my_password": "z",
                  "plain": "w"})
    assert got["API_KEY"] == "***"
    assert got["Access-Token"] == "***"
    assert got["my_password"] == "***"
    assert got["plain"] == "w"


def test_secret_values_are_not_recursed_into():
    got = redact({"token": {"inner": "value"}, "ok": {"token": "t"}})
    assert got["token"] == "***"
    assert got["ok"] == {"token": "***"}


def test_input_is_never_mutated():
    data = {"token": "t", "nested": {"password": "p"},
            "items": [{"api_key": "k"}]}
    before = {"token": "t", "nested": {"password": "p"},
              "items": [{"api_key": "k"}]}
    out = redact(data)
    assert data == before
    assert out is not data
    assert out["nested"] is not data["nested"]
    assert out["items"] is not data["items"]
    assert out["items"][0] is not data["items"][0]


def test_empty_containers_and_scalars():
    assert redact({}) == {}
    assert redact([]) == []
    assert redact(None) is None
    assert redact(7) == 7
    assert redact("plain") == "plain"
    assert redact({1: "x"}) == {1: "x"}


def test_redact_is_idempotent():
    data = {"api_key": "a", "nested": {"token": "t"},
            "items": [{"password": "p"}, 3]}
    once = redact(data)
    assert redact(once) == once


def test_redact_text_masks_credentials():
    assert redact_text("auth: Bearer abc.def-123") == "auth: ***"
    assert redact_text("bearer sk-abc") == "***"
    assert redact_text("key sk-live_42 end") == "key *** end"
    assert redact_text("Bearer sk-abc") == "***"
    assert redact_text("nothing to hide") == "nothing to hide"
    assert redact_text("") == ""
    assert redact_text("sk-") == "sk-"
    assert redact_text("Bearer") == "Bearer"
'''

REDACT_CODE_B = '''\
import copy
import re

from redactpkg.redact import redact, redact_text

_SECRETS = ("api_key", "token", "password")


def _ref(obj):
    if isinstance(obj, dict):
        out = {}
        for key, val in obj.items():
            if any(s in str(key).lower() for s in _SECRETS):
                out[key] = "***"
            else:
                out[key] = _ref(val)
        return out
    if isinstance(obj, list):
        out = []
        for item in obj:
            out.append(_ref(item))
        return out
    return obj


def _ref_text(text):
    text = str(text)
    text = re.sub(r"(?i)bearer +[A-Za-z0-9._~+/=-]+", "***", text)
    return re.sub(r"sk-[A-Za-z0-9_-]+", "***", text)


_CASES = [
    {},
    [],
    {"api_key": "a"},
    {"API_KEY": "a", "ok": 1},
    {"nested": {"token": "t", "password": {"deep": "p"}},
     "items": [{"password": "p"}, "token", 3, None, True]},
    [{"token": "t"}, [{"api_key": "k"}], "plain", 0],
    {"mixed": [1, {"password": "p"}, ["token", {"api_key": "k"}]],
     "keep": {"plain": "value"}, 2: {"token": "int-key"}},
    {"empty_dict": {}, "empty_list": []},
]

_TEXT_CASES = [
    "",
    "plain text",
    "Bearer abc123",
    "bearer abc123",
    "prefix Bearer a.b-c_1 suffix",
    "sk-abc",
    "key=sk-live_42; other",
    "Bearer sk-abc",
    "sk-",
]


def test_matrix_matches_reference():
    for case in _CASES:
        snapshot = copy.deepcopy(case)
        got = redact(case)
        assert got == _ref(case), case
        assert case == snapshot, case
        assert redact(got) == got, case


def test_text_matrix_matches_reference():
    for text in _TEXT_CASES:
        assert redact_text(text) == _ref_text(text), text
'''

REDACT_MUTATIONS = [
    {"description": "case-sensitive secret matching",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "    low = str(key).lower()",
                "replace": "    low = str(key)"}]},
    {"description": "only exact key names are secret (no substring matching)",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "    return any(secret in low for secret in SECRET_KEYS)",
                "replace": "    return low in SECRET_KEYS"}]},
    {"description": "nested dict values are not recursed",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "\"***\" if _is_secret(k) else redact(v)",
                "replace": "\"***\" if _is_secret(k) else v"}]},
    {"description": "list items are returned unredacted",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "        return [redact(x) for x in obj]",
                "replace": "        return obj"}]},
    {"description": "input is mutated in place",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "    if isinstance(obj, dict):\n"
                        "        return {k: (\"***\" if _is_secret(k) else redact(v))\n"
                        "                for k, v in obj.items()}",
                "replace": "    if isinstance(obj, dict):\n"
                           "        for k in list(obj):\n"
                           "            obj[k] = \"***\" if _is_secret(k) else redact(obj[k])\n"
                           "        return obj"}]},
    {"description": "secret values are kept instead of masked",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "\"***\" if _is_secret(k) else redact(v)",
                "replace": "v if _is_secret(k) else redact(v)"}]},
    {"description": "secret key is renamed in the output",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "        return {k: (\"***\" if _is_secret(k) else redact(v))\n"
                        "                for k, v in obj.items()}",
                "replace": "        return {\"masked_\" + str(k): (\"***\" if _is_secret(k) else redact(v))\n"
                           "                for k, v in obj.items()}"}]},
    {"description": "password is no longer a secret key",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "SECRET_KEYS = (\"api_key\", \"token\", \"password\")",
                "replace": "SECRET_KEYS = (\"api_key\", \"token\")"}]},
    {"description": "dicts always redact to an empty dict",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "    if isinstance(obj, dict):",
                "replace": "    if isinstance(obj, dict):\n        return {}"}]},
    {"description": "scalars are masked too (non-secret values dropped)",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "    return obj",
                "replace": "    return \"***\""}]},
    {"description": "redact_text leaves bearer credentials untouched",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "    out = _BEARER.sub(\"***\", str(text))",
                "replace": "    out = str(text)"}]},
    {"description": "redact_text leaves sk- API keys untouched",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "    return _SK_KEY.sub(\"***\", out)",
                "replace": "    return out"}]},
    {"description": "bearer matching is case-sensitive",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "_BEARER = re.compile(r\"(?i)bearer +[A-Za-z0-9._~+/=-]+\")",
                "replace": "_BEARER = re.compile(r\"bearer +[A-Za-z0-9._~+/=-]+\")"}]},
    {"description": "redaction is not idempotent (mask is re-applied)",
     "edits": [{"path": "redactpkg/redact.py",
                "find": "\"***\" if _is_secret(k) else redact(v)",
                "replace": "(\"*\" + str(v) if _is_secret(k) else redact(v))"}]},
]


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def test_gold_redact(tmp_path):
    ws = tmp_path / "redactws"
    (ws / "redactpkg").mkdir(parents=True)
    (ws / "redactpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "redactpkg" / "redact.py").write_text(REDACT_SRC, encoding="utf-8")
    invs = it.normalize_invariants([REDACT_INVARIANT])
    payload = {"tests": [
        {"name": "test_redact_white_box", "kind": "positive",
         "code": REDACT_CODE_A},
        {"name": "test_redact_matrix", "kind": "property",
         "code": REDACT_CODE_B},
    ], "mutations": REDACT_MUTATIONS}
    gen = it.generate_tests(_chat(payload), invs, ws)
    r = it.validate_generated(gen, ws, coverage=True, min_valid_mutants=3)[0]
    assert r["verdict"] == "enforced", r
    assert r["mutation_score"] == 1.0, [m for m in r["mutations"] if not m["caught"]]
    assert r["valid_mutants"] >= 8
    assert all(m["applied"] for m in r["mutations"]), [
        m for m in r["mutations"] if not m["applied"]]
    assert r["coverage"]["target_reached"] is True
