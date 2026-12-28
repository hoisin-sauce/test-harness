"""Frozen held-out fixture manifest and oracle/spec separation regressions."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
BUILDCHAIN = TOOLS.parent / "buildchain"
for p in (str(TOOLS), str(BUILDCHAIN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import design_heldout_cases as hc  # noqa: E402
import design_heldout_freeze as fr  # noqa: E402


def test_frozen_fixture_manifest_matches_all_artifacts():
    assert fr.MANIFEST_PATH.is_file()
    result = fr.verify_manifest()
    assert result["ok"], result
    manifest = json.loads(fr.MANIFEST_PATH.read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in hc.discover_cases()}
    assert set(manifest["cases"]) == set(cases)
    for cid, fields in manifest["cases"].items():
        for key in ("spec", "visible_tests", "gold_files", "gold_contract",
                    "reference_invariants", "gold_tests", "gold_mutations"):
            assert key in fields and len(fields[key]) == 64, (cid, key)
    assert set((manifest.get("answers") or {})) == set(cases)
    assert manifest["answers"]["H3_slugify"] not in (None, "")
    assert manifest["answers"].get("H2_discount_cents") is None


def test_freeze_check_detects_spec_and_oracle_drift(monkeypatch):
    original = hc.discover_cases()

    def drifted():
        items = copy.deepcopy(original)
        items[0]["spec"].append("A drifted public requirement line.")
        return items

    monkeypatch.setattr(hc, "discover_cases", drifted)
    result = fr.verify_manifest()
    assert result["ok"] is False
    assert any(d.get("case") == "H1_recent_window" and d.get("field") == "spec"
               for d in result["diffs"])


def test_answer_oracles_are_separate_from_frozen_public_specs():
    for case in hc.discover_cases():
        ap = fr.ANSWERS_DIR / f"{case['id']}.json"
        if not ap.is_file():
            continue
        answers = json.loads(ap.read_text(encoding="utf-8"))
        assert fr.oracle_separation_problems(case, answers) == []
        public_blob = json.dumps(hc.public_payload(case), sort_keys=True)
        for entry in answers.get("clarifications") or []:
            answer = str(entry.get("answer") or "")
            assert answer not in public_blob
            assert answer not in " ".join(case.get("spec") or [])


def test_oracle_spec_copy_check_has_negative_control():
    case = next(c for c in hc.discover_cases() if c["id"] == "H3_slugify")
    answers = json.loads((fr.ANSWERS_DIR / "H3_slugify.json").read_text(
        encoding="utf-8"))
    phrase = answers["clarifications"][0]["answer"]
    # Copy a long answer fragment verbatim into the public spec.
    bad = copy.deepcopy(case)
    bad["spec"].append(str(phrase))
    problems = fr.oracle_separation_problems(bad, answers)
    assert problems
    assert any("copied into spec" in p for p in problems)
