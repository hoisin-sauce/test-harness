"""Held-out gold leakage audit: generation/critic prompts must never contain
gold white-box test names/code or gold mutant descriptions."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import invariant_checklist_critic as icc
import invariant_obligations as ob
import invariant_tests as it

BENCH = (Path(__file__).resolve().parent.parent / "buildchain" /
         "invariant_allfixtures_bench.py")


def _load():
    spec = importlib.util.spec_from_file_location("allfix_leak_test", BENCH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _prompt_texts(m, inv, ws, gold_tests, gold_mutations):
    msgs = []
    msgs += it.build_generation_prompt(inv, ws, 2, include_source=True,
                                       include_exemplar=False)
    msgs += it.build_generation_prompt(inv, ws, 2, include_source=True,
                                       include_exemplar=True)
    msgs += ob.build_obligation_prompt(inv, ws, 3, include_source=True)
    msgs += icc.build_checklist_prompt(inv, [], ws)
    msgs += ob.build_gap_repair_prompt(inv, [], ["gap"], ws)
    return "\n".join(str(x.get("content") or "") for x in msgs)


def test_gold_tests_and_mutants_absent_from_generation_prompts(tmp_path,
                                                                monkeypatch):
    m = _load()
    monkeypatch.setattr(m, "WS_ROOT", tmp_path / "ws")
    cases = m.discover_cases()
    m.materialise(cases)
    for c in cases:
        public = {k: v for k, v in c.items() if k not in ("tests", "mutations")}
        assert "tests" not in public and "mutations" not in public
        inv = it.normalize_invariants([c["invariant"]])[0]
        txt = _prompt_texts(m, inv, c["ws"], c["tests"], c["mutations"])
        # Gold test function names must never be shown as examples/feedback.
        gold_names = set()
        for t in c["tests"]:
            if isinstance(t, dict):
                gold_names.update(re.findall(r"def\s+(test_[A-Za-z0-9_]+)",
                                             str(t.get("code") or "")))
        for name in gold_names:
            assert name not in txt, (c["id"], name)
        # Gold mutant descriptions must never enter prompts.
        for mut in c["mutations"]:
            if isinstance(mut, dict):
                desc = str(mut.get("description") or "").strip()
                if len(desc) >= 8:
                    assert desc not in txt, (c["id"], desc)
        # Legacy G1 worked-example identifiers must be gone from the exemplar.
        assert "storepkg.store" not in it.GOLD_EXEMPLAR
        assert "invalidate(prefix)" not in it.GOLD_EXEMPLAR


def test_heldout_design_benchmark_prompts_do_not_leak_gold(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "design_heldout_leak_test",
        Path(__file__).resolve().parent.parent / "buildchain" /
        "design_heldout_bench.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for case in m.discover_cases():
        ws = m.materialise_implementation(case, tmp_path / case["id"])
        contract = m.reference_contract(case)
        prompt_fn = m.build_invariant_prompt_fn(contract)
        for inv in it.normalize_invariants(m.reference_invariants(case)):
            msgs = prompt_fn(inv, ws, 2)
            txt = "\n".join(str(x.get("content") or "") for x in msgs)
            audit = m.audit_leakage(case, [txt, json_public(case, m)])
            assert audit["ok"], (case["id"], audit)
            for t in case["gold_tests"]:
                for name in re.findall(r"def\s+(test_[A-Za-z0-9_]+)",
                                       str(t.get("code") or "")):
                    assert name not in txt, (case["id"], name)
            for mut in case["gold_mutations"]:
                desc = str(mut.get("description") or "").strip()
                if len(desc) >= 8:
                    assert desc not in txt, (case["id"], desc)


def json_public(case: dict, mod) -> str:
    import json
    return json.dumps(mod.hc.public_payload(case), sort_keys=True)
