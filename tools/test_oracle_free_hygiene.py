"""Hygiene guard: no held-out fixture tailoring in blind prompt builders.

This test is intentionally strict about *string constants and prompt text*
in the modules that build source-blind prompts/obligations. It is the
automated defense against re-introducing gold-fixture conventions (masks,
constants, signatures, schema fields, ordering rules, examples) into the
generic oracle-free constructor.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

# Fixture-specific vocabulary/literals that must not appear in prompt
# builders. Generic English words are deliberately not included.
FORBIDDEN_BLIND_TERMS = (
    "SECRET_KEYS",
    "SOURCE_RANK",
    "CAPABILITIES",
    "BACKOFF_SEQUENCE",
    "RETRYABLE_STATUSES",
    "api_key",
    "redact_text",
    "rank_records",
    "identity_key",
    "WindowLimiter",
    "PaginationError",
    "QueryError",
    "PathTraversal",
    "LRUCache",
    "TTLCache",
    "RingBuffer",
    "BudgetExceeded",
    "window_index",
    "next_cursor",
    "after_seq",
    "safe_join",
    "canonicalize",
    "select_sources",
    "invalidate",
    "refresh=True",
    "default ttl",
    "cursor=0",
    "limit=5",
    "ttl=60",
    "prefix None",
    "client, url",
    "sleep=<",
    "retries=<",
    "sk-",
    "bearer",
    "arxiv",
    "DOI",
    "'***'",
)

BLIND_PROMPT_MODULES = (
    "design.py",
    "design_contract.py",
    "harness/design/stage.py",
    "harness/design/semantic_defect_guidance.py",
    "harness/design/audit_grounding.py",
    "harness/design/test_audit.py",
    "harness/invariant/prompts.py",
    "harness/invariant/support/contract_card.py",
    "harness/invariant/support/case_obligations.py",
    "harness/invariant/support/branch_isolation.py",
    "harness/invariant/support/branch_audit.py",
    "harness/invariant/support/invariant_contract.py",
    "harness/invariant/support/invariant_obligations.py",
    "harness/invariant/support/invariant_prompt_variants.py",
    "harness/invariant/support/invariant_retry_prompt.py",
    "harness/invariant/support/invariant_synthetic_reference.py",
    "invariant_synthetic_reference.py",
    "invariant_contract.py",
    "invariant_tests.py",
    "invariant_retry_prompt.py",
    "invariant_prompt_variants.py",
    "invariant_clause_split.py",
    "invariant_clause_critic.py",
    "invariant_checklist_critic.py",
    "invariant_obligations.py",
    "invariant_adversarial.py",
    "invariant_adversarial_repair.py",
    "invariant_mutation_repair.py",
    "invariant_plan_first.py",
    "invariant_repair_think.py",
    "invariant_repair_v2.py",
    "invariant_selection.py",
    "invariant_source_mutants.py",
    "harness/invariant/support/static_recovery.py",
    "harness/invariant/support/public_contract_checks.py",
    "harness/invariant/support/pure_assertion_checks.py",
    "harness/invariant/support/public_family_checks.py",

    "harness/invariant/support/deterministic_semantics.py",
    "harness/invariant/support/constraint_model.py",
    "harness/invariant/support/case_coverage.py",
    "harness/invariant/support/public_validator.py",
    "harness/invariant/support/local_attribute_guards.py",
    "harness/invariant/support/logic_verifier_provider.py",
    "harness/invariant/support/test_preprocess.py",
    "harness/invariant/support/test_quality.py",
    "harness/invariant/support/test_sizing.py",
    "harness/invariant/support/assertion_quality.py",
)


def _prompt_module_path(name: str) -> Path:
    return (ROOT / name) if "/" in name else (TOOLS / name)


def _string_constants(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append(node.value)
    return out


def test_blind_prompt_builders_have_no_fixture_tailoring_terms():
    hits: list[tuple[str, str]] = []
    for name in BLIND_PROMPT_MODULES:
        path = _prompt_module_path(name)
        assert path.is_file(), f"missing prompt module: {name}"
        # Inspect string constants only: identifiers/comments are code, while
        # prompts/caveats/cards are built from string constants.
        for s in _string_constants(path):
            low = s.lower()
            for term in FORBIDDEN_BLIND_TERMS:
                if term == "sk-":
                    if re.search(r"(?<![a-z0-9_])sk-", low):
                        hits.append((name, term))
                elif term.lower() in low:
                    hits.append((name, term))
    assert not hits, f"fixture-specific tailoring terms in prompt strings: {hits}"
    # No fixture IDs in prompt-builder string constants.
    for name in BLIND_PROMPT_MODULES:
        path = _prompt_module_path(name)
        assert path.is_file(), f"missing prompt module: {name}"
        for s in _string_constants(path):
            assert not re.search(r"\b(?:G(?:[1-9]|1[0-4])|H(?:[1-9]|1\d|2[0-4]))\b", s), (
                f"fixture ID in prompt string of {name}: {s[:120]!r}")


def test_neutral_blind_prompts_contain_no_fixture_terms(tmp_path):
    import invariant_checklist_critic as cc
    import invariant_contract as ic
    import invariant_obligations as ob
    import invariant_synthetic_reference as sr
    import invariant_tests as it

    ws = tmp_path / "ws"
    (ws / "demopkg").mkdir(parents=True)
    (ws / "demopkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "demopkg" / "clamp.py").write_text(
        "def clamp(x, lo=0, hi=10):\n"
        "    if lo > hi:\n        raise ValueError('lo>hi')\n"
        "    return max(lo, min(x, hi))\n", encoding="utf-8")
    inv = it.normalize_invariants([{
        "id": "NEUTRAL1",
        "statement": "clamp(x, lo, hi) returns x clamped into [lo, hi]; "
                     "lo > hi raises ValueError",
        "target": "demopkg.clamp:clamp",
        "covers": ["clamp"],
    }])[0]
    ref = sr.parse_reference(json.dumps({
        "semantics": "clamp x to bounds", "public_contract": ["clamp(x, lo, hi)"],
        "state_model": "none",
        "edge_cases": [{"input": "clamp(5,0,10)", "expected": "5", "why": "in"}],
        "uncertainties": [],
    }))
    prompts = []
    prompts.append(("synth", sr.build_synthesis_prompt(inv, None, include_source=False,
                                                       include_api_card=False)))
    prompts.append(("code", sr.build_implementation_prompt(inv, ref, None,
                                                           include_source=False,
                                                           include_api_card=False)))
    prompts.append(("code_critic", sr.build_implementation_critic_prompt(
        inv, ref, "def clamp(x, lo=0, hi=10):\n    return x\n", None,
        include_source=False, include_api_card=False)))
    prompts.append(("gen", it.build_generation_prompt(
        inv, ws, 2, include_source=False, include_api_card=False,
        synthetic_source=True)))
    prompts.append(("contract", ic.build_statement_obligation_prompt(
        inv, ws, 2, include_source=False, include_api_card=False,
        synthetic_source=True)))
    prompts.append(("obligations", ob.build_obligation_prompt(
        inv, ws, 2, include_source=False, include_api_card=False,
        synthetic_source=True)))
    prompts.append(("checklist", cc.build_checklist_prompt(
        inv, [{"name": "test_clamp", "kind": "positive",
               "code": "def test_clamp():\n    assert True\n"}],
        ws, include_source=False, synthetic_source=True)))
    blob = "\n".join(m.get("content", "") for _, msgs in prompts for m in msgs)
    low = blob.lower()
    hits = [t for t in FORBIDDEN_BLIND_TERMS if t.lower() in low]
    assert not hits, f"fixture terms in neutral blind prompt: {hits}"
    # Gold test/mutant function names must not appear either.
    assert "test_prefix_deletes_only_matching_rows" not in blob
    assert "lowest source rank wins" not in low
    ph, manifest = _vocab_manifest()
    contamination = ph.find_contamination(blob, manifest)
    assert contamination["ok"], contamination


def _vocab_manifest():
    from harness.design import prompt_hygiene as ph
    return ph, ph.load_vocabulary_manifest(
        ROOT / "buildchain" / "design_heldout_vocab.json")


def test_all_prompt_modules_have_zero_heldout_vocabulary_contamination():
    ph, manifest = _vocab_manifest()
    hits = []
    for name in BLIND_PROMPT_MODULES:
        path = _prompt_module_path(name)
        assert path.is_file(), f"missing prompt module: {name}"
        for text in ph.prompt_module_strings(path):
            res = ph.find_contamination(text, manifest)
            if not res["ok"]:
                hits.append((name, res["hits"]))
    assert not hits, f"held-out vocabulary in prompt modules: {hits}"


def test_manifest_sync_and_injected_token_negative_controls():
    from pathlib import Path as _Path
    buildchain = str(_Path(__file__).resolve().parent.parent / "buildchain")
    if buildchain not in sys.path:
        sys.path.insert(0, buildchain)
    import design_heldout_bench as dh
    raw = json.loads(
        (_Path(__file__).resolve().parent.parent / "buildchain" /
         "design_heldout_vocab.json").read_text(encoding="utf-8"))
    for key in ("answer_phrases", "constants", "error_names",
                "gold_test_names", "modules", "mutant_descriptions",
                "packages", "symbols"):
        assert raw.get(key), f"manifest key {key} is empty"
    cases = dh.discover_cases()
    assert {c.get("package") for c in cases} <= set(raw["packages"])
    gold_names = set()
    mutations = set()
    for c in cases:
        for t in c.get("gold_tests") or []:
            gold_names.update(re.findall(
                r"def\s+(test_[A-Za-z0-9_]+)", str(t.get("code") or "")))
        for m in c.get("gold_mutations") or []:
            desc = str(m.get("description") or "").strip()
            if desc:
                mutations.add(desc)
    assert gold_names <= set(raw["gold_test_names"])
    assert mutations <= set(raw["mutant_descriptions"])
    ph, manifest = _vocab_manifest()
    probes = [
        str(raw["gold_test_names"][0]),
        str(raw["packages"][0]),
        str(raw["symbols"][0]),
        str(raw["constants"][0]),
        str(raw["answer_phrases"][0]),
        str(raw["mutant_descriptions"][0]),
    ]
    for probe in probes:
        assert ph.find_contamination(
            "injected fixture text: " + probe, manifest)["ok"] is False


def test_prompt_contamination_gate_rejects_literal_and_semantic_leaks():
    ph, manifest = _vocab_manifest()
    controls = [
        "Use slugify on queuepkg.window for the fixture.",
        "The RETRYABLE set and BACKOFF tuple drive retries.",
        "Client responses expose status_code and support get_with_retries.",
    ]
    assert manifest["answer_phrases"]
    assert manifest["mutant_descriptions"]
    controls.append(str(manifest["answer_phrases"][0]))
    controls.append(str(manifest["mutant_descriptions"][0]))
    for text in controls:
        res = ph.find_contamination(text, manifest)
        assert res["ok"] is False, (text, res)
        assert res["total_hits"] > 0
    clean = "Return a schema-valid contract with complete observable behavior."
    assert ph.find_contamination(clean, manifest)["ok"] is True
