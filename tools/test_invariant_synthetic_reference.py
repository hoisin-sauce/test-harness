"""CPU-only tests for synthetic reference material + critique."""
from __future__ import annotations

import json
from pathlib import Path

import invariant_checklist_critic
import invariant_obligations as ob
import invariant_synthetic_reference as sr
import invariant_tests as it


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def clamp(x, lo=0, hi=10):\n"
        "    if lo > hi:\n        raise ValueError('bounds')\n"
        "    return max(lo, min(x, hi))\n", encoding="utf-8")
    return ws


def _inv() -> dict:
    return it.normalize_invariants([{
        "id": "I1", "statement": "clamp(x, lo, hi) clamps x into [lo, hi]; lo>hi raises ValueError",
        "target": "mypkg.core:clamp"}])[0]


REF = {"semantics": "clamp returns min(max(x,lo),hi)",
       "public_contract": ["clamp(x, lo=0, hi=10)"],
       "state_model": "none",
       "edge_cases": [{"input": "clamp(5,0,10)", "expected": "5", "why": "inside"},
                      {"input": "clamp(5,10,0)", "expected": "ValueError", "why": "lo>hi"}],
       "uncertainties": []}


def test_parse_and_prompts(tmp_path):
    ws = _ws(tmp_path)
    parsed = sr.parse_reference(json.dumps(REF))
    assert parsed["semantics"] == REF["semantics"]
    assert len(parsed["edge_cases"]) == 2
    synth_msgs = sr.build_synthesis_prompt(_inv(), ws, include_source=True)
    assert "SYNTHETIC REFERENCE" in synth_msgs[0]["content"]
    assert "def clamp" in synth_msgs[1]["content"]
    plain = sr.build_synthesis_prompt(_inv(), ws, include_source=False)
    assert "TARGET SOURCE" not in plain[1]["content"]
    assert "MINIMAL CORRECT API USAGE" in plain[1]["content"]
    crit_msgs = sr.build_reference_critic_prompt(_inv(), ws, parsed,
                                                 include_source=True)
    assert "clamp returns" in crit_msgs[1]["content"]
    assert "TARGET SOURCE" in crit_msgs[1]["content"]


def test_generate_and_critique_loop(tmp_path):
    ws = _ws(tmp_path)
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        if "audit" in msgs[1]["content"] or "AUDIT" in msgs[0]["content"]:
            corrected = dict(REF, edge_cases=REF["edge_cases"] + [
                {"input": "clamp(5, 5, 5)", "expected": "5", "why": "lo==hi"}])
            return {"content": json.dumps({"issues": ["missing lo==hi case"],
                                           "corrected_reference": corrected})}
        return {"content": json.dumps(REF)}

    first = sr.generate_synthetic_reference(chat, _inv(), ws, n_predict=100)
    assert first["reference"]["semantics"] == REF["semantics"]
    auth = sr.critique_and_revise_reference(chat, _inv(), first["reference"], ws,
                                             n_predict=100)
    assert auth["status"] == "revised"
    assert auth["issues"] == ["missing lo==hi case"]
    assert len(auth["reference"]["edge_cases"]) == 3
    assert calls["n"] == 2


def test_prompt_with_reference_includes_material(tmp_path):
    ws = _ws(tmp_path)
    msgs = sr.build_prompt_with_reference(_inv(), ws, 2, REF,
                                          include_source=True)
    user = msgs[1]["content"]
    assert "SYNTHETIC REFERENCE SPEC" in user
    assert "clamp returns" in user
    assert "def clamp" in user  # source grounding still present
    assert user.rstrip().endswith(
        "Reply with the tests and counterexample mutations as JSON now.")


def _code() -> str:
    return ("def clamp(x, lo=0, hi=10):\n"
            "    if lo > hi:\n        raise ValueError(\"bounds\")\n"
            "    if x < lo:\n        return lo\n"
            "    if x > hi:\n        return hi\n"
            "    return x\n")


def test_strip_code_response_and_validation():
    fenced = "Here is the module:\n```python\n" + _code() + "```\n"
    got = sr.strip_code_response(fenced)
    assert got.strip() == _code().strip()
    assert sr.validate_implementation(_inv(), got) == []
    bad = sr.strip_code_response("def wrong():\n    pass\n")
    errs = sr.validate_implementation(_inv(), bad)
    assert any("missing target symbol clamp" in e for e in errs)
    # Statement-named symbols are allowed public names (above) but missing
    # ones are non-fatal: the synthetic module is still runnable and tests
    # will not reference absent symbols. Do not block generation on them.
    # Concept/parameter tokens and urllib.parse must not be false positives.
    inv3 = {"id": "I3",
            "statement": "f(base, relative) returns normalized "
                         "base_norm/relative_norm string; window_index is int",
            "target": "mypkg.core:f", "covers": []}
    code3 = ("from urllib.parse import quote\n"
             "def f(base, relative):\n"
             "    window_index = 0\n"
             "    return quote(str(base) + str(relative))\n")
    assert sr.validate_implementation(inv3, code3) == []
    # Banned network imports are rejected for synthetic modules.
    inv4 = {"id": "I4", "statement": "f(x) fetches status",
            "target": "mypkg.core:f", "covers": []}
    errs4 = sr.validate_implementation(
        inv4, "import httpx\ndef f(x):\n    return httpx.get(x)\n")
    assert any("non-stdlib/network import httpx" in e for e in errs4)


def test_blind_bundle_two_phase_and_repair(tmp_path):
    ws = _ws(tmp_path)
    seen = []
    state = {"code_calls": 0}

    def chat(msgs, n):
        sysmsg = msgs[0]["content"]
        user = msgs[1]["content"]
        seen.append(user)
        if sysmsg.startswith("You audit a synthetic Python module"):
            return {"content": "# ISSUE: clamp edge reviewed\n" + _code()}
        if sysmsg.startswith("You write a complete"):
            state["code_calls"] += 1
            if state["code_calls"] == 1:
                return {"content": "def wrong():\n    pass\n"}
            return {"content": "```python\n" + _code() + "```"}
        if "SYNTHETIC REFERENCE MATERIAL" in sysmsg:
            return {"content": json.dumps(REF)}
        return {"content": json.dumps({"issues": ["one issue"],
                                       "corrected_reference": REF})}

    bundle = sr.build_blind_bundle(chat, _inv(), ws, include_source=False,
                                   include_api_card=False,
                                   n_spec=100, n_code=100)
    assert bundle["reference"]["semantics"] == REF["semantics"]
    assert bundle["implementation_ok"] is True
    assert "def clamp" in bundle["implementation_source"]
    assert bundle["implementation_critique"]["status"] == "revised"
    assert bundle["implementation_critique"]["issues"] == [
        "clamp edge reviewed"]
    impl_attempts = bundle["implementation"]["attempts"]
    assert [a["stage"] for a in impl_attempts] == ["initial", "repair"]
    # Blind context must not contain the target source body or API card.
    for user in seen:
        assert "TARGET SOURCE" not in user
        assert "MINIMAL CORRECT API USAGE" not in user
        assert "raise ValueError('bounds')" not in user


def test_demote_extra_public_helpers(tmp_path):
    inv = {"id": "I5",
           "statement": "dedupe(records) sorts by identity_key using SOURCE_RANK",
           "target": "mypkg.core:dedupe", "covers": []}
    code = ("SOURCE_RANK = {'a': 1}\n"
            "def normalize_title(t):\n    return t.lower()\n"
            "def identity_key(rec):\n    return normalize_title(rec['t'])\n"
            "def dedupe(records):\n    return [identity_key(r) for r in records]\n")
    dem, names = sr.demote_extra_public_helpers(code, inv)
    assert "normalize_title" in names
    assert "def _normalize_title(" in dem
    assert "_normalize_title(rec" in dem
    assert "def identity_key(" in dem  # explicitly named identifier allowed
    assert sr.validate_implementation(inv, dem) == []
    assert "extra public helper Store.add" in str(sr.validate_implementation(
        {"id": "I6", "statement": "invalidate(prefix) clears rows",
         "target": "storepkg.store:Store.invalidate", "covers": ["R3"]},
        "class Store:\n    def add(self, row):\n        self.rows = [row]\n"
        "    def invalidate(self, prefix):\n        self.rows = []\n"))
    # Extra public classes and exception classes named in statement are allowed
    # only if named/exception-like; other top-level classes are demoted.
    inv7 = {"id": "I7", "statement": "fetch raises FetchError",
            "target": "mypkg.core:fetch", "covers": []}
    dem7, names7 = sr.demote_extra_public_helpers(
        "class FetchError(Exception):\n    pass\n"
        "class Response:\n    pass\n"
        "def fetch():\n    raise FetchError()\n", inv7)
    assert "Response" in names7
    assert "class _Response" in dem7
    assert "class FetchError" in dem7
    # Trailing markdown fence after plain code must not break validation.
    fenced_tail = _code() + "```\n"
    stripped = sr.strip_code_response(fenced_tail)
    assert "```" not in stripped
    assert sr.validate_implementation(_inv(), stripped) == []


def test_phrase_words_do_not_derive_allowed_public_identifiers():
    inv = {"id": "I8",
           "statement": "dedupe(records) sorts by identity key using SOURCE_RANK",
           "target": "mypkg.core:dedupe", "covers": []}
    code = ("SOURCE_RANK = {'a': 1}\n"
            "def identity_key(rec):\n    return rec.get('t', '')\n"
            "def dedupe(records):\n"
            "    return [identity_key(r) for r in records]\n")
    dem, names = sr.demote_extra_public_helpers(code, inv)
    assert "identity_key" in names
    assert "def _identity_key(" in dem
    assert "def identity_key(" not in dem
    assert sr.validate_implementation(inv, dem) == []


def test_blind_bundle_demotes_extra_public_helper(tmp_path):
    ws = _ws(tmp_path)
    inv = {"id": "I7",
           "statement": "dedupe keeps one record per identity_key ranked by "
                        "SOURCE_RANK; rank_records never emits duplicate "
                        "identities; titles are normalised",
           "target": "mypkg.core:dedupe", "covers": []}
    spec = {"semantics": "dedupe by identity key", "public_contract": ["dedupe"],
            "state_model": "none", "edge_cases": [], "uncertainties": []}
    g3_code = (
        "SOURCE_RANK = {'a': 1, 'b': 2}\n\n"
        "def normalize_title(t):\n    return ' '.join(t.lower().split())\n\n"
        "def identity_key(rec):\n    return normalize_title(rec.get('title', ''))\n\n"
        "def dedupe(records):\n"
        "    seen = {}\n"
        "    for r in records:\n"
        "        seen.setdefault(identity_key(r), r)\n"
        "    return [seen[k] for k in sorted(seen)]\n\n"
        "def rank_records(records):\n"
        "    return sorted(dedupe(records), key=lambda r: (-SOURCE_RANK.get(r.get('source'), 0), identity_key(r)))\n")

    def chat(msgs, n):
        sysmsg = msgs[0]["content"]
        if sysmsg.startswith("You audit a synthetic Python module"):
            return {"content": g3_code}
        if sysmsg.startswith("You write a complete"):
            return {"content": g3_code}
        if "SYNTHETIC REFERENCE MATERIAL" in sysmsg:
            return {"content": json.dumps(spec)}
        return {"content": json.dumps({"issues": [], "corrected_reference": spec})}

    bundle = sr.build_blind_bundle(chat, inv, ws, include_source=False,
                                   include_api_card=False, n_spec=80,
                                   n_code=80)
    assert bundle["implementation_ok"] is True
    src = bundle["implementation_source"]
    assert "def _normalize_title(" in src
    assert "def identity_key(" in src
    assert "def rank_records(" in src
    assert "SOURCE_RANK" in src


def test_synthetic_source_labelling_in_prompts(tmp_path):
    ws = _ws(tmp_path)
    inv = _inv()
    gen = it.build_generation_prompt(
        inv, ws, 2, include_source=True, include_api_card=False,
        synthetic_source=True)
    assert "BLIND-MODE CAVEAT" in gen[0]["content"]
    assert "SYNTHETIC REFERENCE MODULE SOURCE" in gen[1]["content"]
    assert "SOURCE OF THE TARGET MODULE (use the exact APIs" not in gen[1]["content"]
    obm = ob.build_obligation_prompt(
        inv, ws, 2, include_source=True, include_api_card=False,
        synthetic_source=True)
    assert "SYNTHETIC-SOURCE OBLIGATIONS" in obm[1]["content"]
    assert "BLIND-MODE CAVEAT" in obm[0]["content"]
    cp = invariant_checklist_critic.build_checklist_prompt(
        inv, [{"name": "t", "kind": "positive", "code": "def test_t():\n pass\n"}],
        ws, include_source=True, synthetic_source=True)
    assert "SYNTHETIC REFERENCE SOURCE" in cp[1]["content"]
    gp = ob.build_gap_repair_prompt(
        inv, [{"name": "t"}], ["gap"], ws, synthetic_source=True)
    assert "SYNTHETIC REFERENCE MODULE SOURCE" in gp[1]["content"]
    # Default (grounded) behaviour unchanged.
    grounded = it.build_generation_prompt(inv, ws, 2, include_source=True,
                                          include_api_card=True)
    assert "SOURCE OF THE TARGET MODULE (use the exact APIs" in grounded[1]["content"]
    assert "BLIND-MODE CAVEAT" not in grounded[0]["content"]
