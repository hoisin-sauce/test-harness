"""Generic prompt-guidance purity and semantic-lookup configuration tests."""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
for _p in (str(ROOT), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harness.design import audit_grounding as ag  # noqa: E402
from harness.design import prompt_hygiene as ph  # noqa: E402
from harness.design import semantic_defect_guidance as sdg  # noqa: E402
from harness.design import semantic_lookup as sl  # noqa: E402
from harness.invariant.support import branch_audit as ba  # noqa: E402

OWNED_PROMPT_MODULES = (
    "harness/design/audit_grounding.py",
    "harness/design/semantic_defect_guidance.py",
    "harness/invariant/support/branch_audit.py",
)

# Fixture-shaped failure-taxonomy phrases that must stay out of generic
# guidance; categories are expressed structurally instead.
FIXTURE_SHAPED_PHRASES = (
    "state/window",
    "same state/window",
    "duplicate/full/missing/empty",
    "truncation/trim",
    "delimiter",
    "post-normalization",
    "status class",
    "state-neighbor",
    "non-grid",
    "fractional",
    "rejected/denied/duplicate",
    "symbol/type/status",
)

GUIDANCE_TEXTS = (
    *ag.PARTITION_CHECKLIST_ITEMS,
    ag.PARTITION_LENS_INSTRUCTIONS,
    ag.partition_checklist_text(),
    ba.BRANCH_LENS_INSTRUCTIONS,
    sdg.SEMANTIC_LENS_INSTRUCTIONS,
    sdg.SEMANTIC_USER_REMINDER,
)

# Structural category cues every partition/branch guidance surface should keep.
CORE_CATEGORIES = (
    "one-fault",
    "branch",
    "boundary",
    "type/class",
    "transformation",
    "sequential",
    "partition grid",
    "parametriz",
)


def test_generic_guidance_has_no_fixture_shaped_taxonomy_phrases():
    for text in GUIDANCE_TEXTS:
        low = text.lower()
        for phrase in FIXTURE_SHAPED_PHRASES:
            assert phrase not in low, (phrase, text[:160])


def test_generic_guidance_covers_structural_partition_categories():
    checklist = " ".join(ag.PARTITION_CHECKLIST_ITEMS).lower()
    assert len(ag.PARTITION_CHECKLIST_ITEMS) >= 6
    for cue in CORE_CATEGORIES:
        assert cue in checklist, cue

    for name, text in (
            ("partition_lens", ag.PARTITION_LENS_INSTRUCTIONS),
            ("branch_lens", ba.BRANCH_LENS_INSTRUCTIONS),
            ("semantic_lens", sdg.SEMANTIC_LENS_INSTRUCTIONS)):
        low = text.lower()
        for cue in CORE_CATEGORIES:
            assert cue in low, (name, cue)
        assert "spec_quote" in low, name
        assert "ambiguous" in low or "uncertain" in low, name

    reminder = sdg.SEMANTIC_USER_REMINDER.lower()
    for cue in ("one-fault", "branch masking", "boundary",
                "type/class", "transformation", "sequential",
                "partition-grid"):
        assert cue in reminder, cue

    # Fail-closed and grounding language stays intact.
    assert "conditional or empty-state clause" in \
        sdg.SEMANTIC_LENS_INSTRUCTIONS.lower()
    assert "do not treat a conditional or empty-state clause" in \
        ba.BRANCH_LENS_INSTRUCTIONS.lower()
    assert "never invent" in ba.BRANCH_LENS_INSTRUCTIONS.lower()
    assert "yields no finding" in ag.PARTITION_LENS_INSTRUCTIONS.lower()
    assert "yields no finding" in ba.BRANCH_LENS_INSTRUCTIONS.lower()
    assert "omit the finding" in sdg.SEMANTIC_LENS_INSTRUCTIONS.lower()


def test_owned_guidance_modules_pass_purity_and_hygiene_gates():
    import test_oracle_free_hygiene as hygiene

    manifest = ph.load_vocabulary_manifest(
        ROOT / "buildchain" / "design_heldout_vocab.json")
    for rel in OWNED_PROMPT_MODULES:
        path = ROOT / rel
        assert rel.split("/")[-1] in {
            name.split("/")[-1] for name in hygiene.BLIND_PROMPT_MODULES}
        for text in ph.prompt_module_strings(path):
            result = ph.find_contamination(text, manifest)
            assert result["ok"], (rel, result["hits"])
            low = text.lower()
            for term in hygiene.FORBIDDEN_BLIND_TERMS:
                if term == "sk-":
                    assert not re.search(r"(?<![a-z0-9_])sk-", low), (
                        rel, term)
                else:
                    assert term.lower() not in low, (rel, term)
        source = path.read_text(encoding="utf-8")
        for phrase in FIXTURE_SHAPED_PHRASES:
            assert phrase not in source.lower(), (rel, phrase)


def test_semantic_lookup_cutoff_is_generic_and_validated(monkeypatch):
    source = Path(sl.__file__).read_text(encoding="utf-8").lower()
    for forbidden in ("calibration", "calibrat", "41/52", "0/28", "0.345",
                      "held-out", "heldout", "per-case"):
        assert forbidden not in source, forbidden
    cutoff = sl.DEFAULT_MAX_DISTANCE
    assert isinstance(cutoff, float)
    assert 0.0 < cutoff < 1.0
    assert sl.MAX_DISTANCE_LIMIT == 2.0

    monkeypatch.delenv(sl.CUTOFF_ENV, raising=False)
    assert sl.configured_max_distance() == cutoff
    monkeypatch.setenv(sl.CUTOFF_ENV, "0.25")
    assert sl.configured_max_distance() == 0.25
    monkeypatch.setenv(sl.CUTOFF_ENV, "0")
    assert sl.configured_max_distance() == 0.0
    monkeypatch.setenv(sl.CUTOFF_ENV, "2")
    assert sl.configured_max_distance() == 2.0
    for bad in ("nan", "inf", "-inf", "-0.1", "2.5", "not-a-number", " "):
        monkeypatch.setenv(sl.CUTOFF_ENV, bad)
        assert sl.configured_max_distance() == cutoff, bad
    monkeypatch.setenv(sl.CUTOFF_ENV, "0.4")
    assert sl.configured_max_distance(default=0.5) == 0.4
    monkeypatch.delenv(sl.CUTOFF_ENV, raising=False)
    assert sl.configured_max_distance(default=0.5) == 0.5
    assert sl.configured_max_distance(default=float("nan")) == cutoff


def test_match_questions_fails_closed_on_non_finite_cutoff():
    questions = [{"id": "Q1", "text": "question"}]
    candidates = [{"id": "D1", "question": "question", "answer": "answer"}]
    for bad in (0, -0.1, float("nan"), float("inf"), float("-inf")):
        assert sl.match_questions(
            questions, candidates, max_distance=bad) == []
    assert math.isfinite(sl.DEFAULT_MAX_DISTANCE)
