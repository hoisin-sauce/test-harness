"""CPU-only tests for tools/invariant_obligations.py."""
from __future__ import annotations

from pathlib import Path

import invariant_obligations as ob
import invariant_tests as it


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "class MyError(ValueError):\n    pass\n\n\n"
        "def f(x, *, limit=5, flag=False):\n"
        "    if x < 0:\n"
        "        raise MyError('negative')\n"
        "    if x >= limit:\n"
        "        return limit\n"
        "    if flag:\n"
        "        return 0\n"
        "    return x\n", encoding="utf-8")
    return ws


def _inv() -> dict:
    return it.normalize_invariants([{
        "id": "I1", "statement": "f clamps x to limit, rejects negative x, flag returns zero",
        "target": "mypkg.core:f"}])[0]


def test_extract_obligations_kinds_and_conditions(tmp_path):
    ws = _ws(tmp_path)
    obs = ob.extract_obligations(_inv(), ws)
    kinds = {o["kind"] for o in obs}
    assert kinds == {"raise", "branch", "default"}
    raise_txt = [o["text"] for o in obs if o["kind"] == "raise"]
    assert any("MyError" in t and "x < 0" in t for t in raise_txt), raise_txt
    branch_txt = " ".join(o["text"] for o in obs if o["kind"] == "branch")
    assert "x < 0" in branch_txt
    assert "boundary around" in branch_txt
    assert "-" not in branch_txt or "0" in branch_txt
    def_txt = " ".join(o["text"] for o in obs if o["kind"] == "default")
    assert "`f` called without `limit`" in def_txt
    assert "default 5" in def_txt
    assert "`f` called without `flag`" in def_txt
    assert "default False" in def_txt


def test_obligation_card_numbered_and_limited(tmp_path):
    ws = _ws(tmp_path)
    obs = ob.extract_obligations(_inv(), ws, max_items=2)
    assert len(obs) == 2
    # raises and defaults have priority over branches
    assert {o["kind"] for o in obs} <= {"raise", "default", "branch"}
    card = ob.obligation_card(obs)
    assert "SOURCE OBLIGATIONS" in card
    assert "1. [" in card
    assert "2. [" in card


def test_build_obligation_prompt_appends_card_before_reply(tmp_path):
    ws = _ws(tmp_path)
    msgs = ob.build_obligation_prompt(_inv(), ws, 2, include_source=True)
    assert msgs[0]["content"] == it.GENERATOR_SYS
    user = msgs[1]["content"]
    assert "SOURCE OBLIGATIONS" in user
    assert "raise MyError" in user
    assert "x < 0" in user
    assert "def f(x, *, limit=5, flag=False):" in user  # source included
    assert user.rstrip().endswith(
        "Reply with the tests and counterexample mutations as JSON now.")


def test_extract_obligations_schema_keys(tmp_path):
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def f(rec):\n    if rec.get('doi'):\n        return rec['doi']\n"
        "    return rec.get('title', 'x')\n", encoding="utf-8")
    inv = it.normalize_invariants([{
        "id": "I3", "statement": "f uses doi then title",
        "target": "mypkg.core:f"}])[0]
    obs = ob.extract_obligations(inv, ws)
    schema = [o["text"] for o in obs if o["kind"] == "schema"]
    assert schema and "'doi'" in schema[0] and "'title'" in schema[0], obs


def test_extract_obligations_sequence_and_composition(tmp_path):
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "class Box:\n"
        "    def put(self, k, v):\n        self.d = getattr(self, 'd', {}); self.d[k] = v\n"
        "    def get(self, k):\n        return getattr(self, 'd', {}).get(k)\n\n\n"
        "def f(x):\n    return x\n\n\n"
        "def g(x):\n    return f(x)\n", encoding="utf-8")
    inv = it.normalize_invariants([{
        "id": "I4", "statement": "Box put/get and f/g compose",
        "target": "mypkg.core:f"}])[0]
    obs = ob.extract_obligations(inv, ws)
    kinds = {o["kind"] for o in obs}
    assert "sequence" in kinds and "composition" in kinds, obs
    seq = " ".join(o["text"] for o in obs if o["kind"] == "sequence")
    comp = " ".join(o["text"] for o in obs if o["kind"] == "composition")
    assert "Box" in seq and "reference model" in seq
    assert "f" in comp and "g" in comp


def test_public_callables_and_prompt_line(tmp_path):
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "class Box:\n"
        "    def put(self, k, v):\n        return None\n"
        "    def get(self, k):\n        return None\n"
        "    def _secret(self):\n        return None\n\n\n"
        "def helper(x):\n    return x\n", encoding="utf-8")
    inv = it.normalize_invariants([{
        "id": "I5", "statement": "Box put/get and helper",
        "target": "mypkg.core:helper"}])[0]
    calls = ob.public_callables(inv, ws)
    assert calls == ["Box.put", "Box.get", "helper"], calls
    msgs = ob.build_obligation_prompt(inv, ws, 2)
    assert "REQUIRED PUBLIC CALLABLES" in msgs[1]["content"]
    assert "Box.put" in msgs[1]["content"]


def test_extract_obligations_perturbation_card(tmp_path):
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def norm(x, limit=None, flag=False):\n"
        "    if isinstance(x, bool):\n        raise ValueError('bool')\n"
        "    if limit is None or limit < 0:\n        limit = max(0, limit or 0)\n"
        "    s = str(x).strip().lower()\n"
        "    return sorted([s])[:limit] if limit else [s]\n", encoding="utf-8")
    inv = it.normalize_invariants([{
        "id": "I7", "statement": "norm lowercases/strips and sorts; clamp limit",
        "target": "mypkg.core:norm"}])[0]
    obs = ob.extract_obligations(inv, ws)
    pts = [o["text"] for o in obs if o["kind"] == "perturbation"]
    assert pts and len(pts) <= 6, obs
    blob = " ".join(pts)
    assert "case" in blob and "order discriminator" in blob
    assert "clamp boundaries" in blob or "falsy vs None" in blob


def test_audit_suite_gaps_and_repair(tmp_path):
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "class MyError(ValueError):\n    pass\n\n\n"
        "class Box:\n"
        "    def put(self, k):\n        if k == '':\n            raise MyError('empty')\n"
        "        return k\n"
        "    def remove(self, k):\n        return k\n", encoding="utf-8")
    inv = it.normalize_invariants([{
        "id": "I6", "statement": "Box put/remove and MyError",
        "target": "mypkg.core:Box.put"}])[0]
    initial = [{"name": "test_put", "kind": "positive",
                "code": "from mypkg.core import Box\n\n\ndef test_put():\n"
                        "    assert Box().put('a') == 'a'\n"}]
    gaps = ob.audit_suite_gaps(inv, ws, initial)
    assert any("Box.remove" in g for g in gaps), gaps
    assert any("MyError" in g for g in gaps), gaps

    new_test = {"name": "test_remove_and_error", "kind": "negative",
                "code": ("import pytest\nfrom mypkg.core import Box, MyError\n\n\n"
                         "def test_remove_and_error():\n"
                         "    assert Box().remove('a') == 'a'\n"
                         "    with pytest.raises(MyError):\n"
                         "        Box().put('')\n")}
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        assert "DETERMINISTIC GAPS" in msgs[1]["content"]
        assert "Box.remove" in msgs[1]["content"]
        return {"content": __import__("json").dumps({"tests": [new_test]})}

    out = ob.repair_gaps(chat, inv, {"tests": initial, "mutations": []}, ws,
                         rounds=1)
    assert calls["n"] == 1
    assert out["n_added"] == 1
    assert out["history"][0]["gaps"] == len(gaps)
    assert out["gaps"] == []
    assert [t["name"] for t in out["generation"]["tests"]] == [
        "test_put", "test_remove_and_error"]


def test_extract_obligations_empty_for_missing_target(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{
        "id": "I2", "statement": "x", "target": "missingpkg.mod:f"}])[0]
    assert ob.extract_obligations(inv, ws) == []
    assert ob.obligation_card([]) == ""
