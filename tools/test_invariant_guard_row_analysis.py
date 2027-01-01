"""Synthetic tests for conditional pruning and helper binding in row checks."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.design import revision_guard_checks as rg  # noqa: E402


def _entries(code):
    tree = ast.parse(code)
    return tree, rg._parametrize_entries(tree)


def _last_analysis(code):
    tree, entries = _entries(code)
    entry = entries[-1]
    return entry, rg._analyze_row(tree, entry)


def _verify(original, patched, findings=None, name="test_split_rows"):
    candidate = {
        "name": name,
        "original_code": original,
        "code": patched,
    }
    return rg.verify_added_rows(candidate, findings or [])


CONDITIONAL_ORIGINAL = (
    'import pytest\n'
    'from pkg.demo import split_parts\n'
    'def _reference(text):\n'
    '    return [part for part in text.split(",") if part]\n'
    '@pytest.mark.parametrize("text, expected", [("", [])])\n'
    'def test_split_rows(text, expected):\n'
    '    if not text:\n'
    '        assert split_parts(text) == []\n'
    '    assert split_parts(text) == expected\n'
    '    assert split_parts(text) == _reference(text)\n'
)
CONDITIONAL_PATCH_OK = CONDITIONAL_ORIGINAL.replace(
    '[("", [])]', '[("", []), ("a,a", ["a", "a"])]')
CONDITIONAL_PATCH_BAD = CONDITIONAL_ORIGINAL.replace(
    '[("", [])]', '[("", []), ("a,a", ["a"])]')


def test_conditional_empty_case_with_matching_helper_accepts_duplicate_row():
    entry, analysis = _last_analysis(CONDITIONAL_PATCH_OK)
    assert entry["text"] == "('a,a', ['a', 'a'])"
    assert analysis["conflict"] == ""
    assert analysis["verified_helper"] is True
    assert analysis["expected_value"] == ["a", "a"]
    assert analysis["helper_results"] == [("_reference", ["a", "a"])]
    verdicts = _verify(CONDITIONAL_ORIGINAL, CONDITIONAL_PATCH_OK)
    assert verdicts[0]["status"] == "helper"
    assert verdicts[0]["reason"] == ""


@pytest.mark.parametrize(
    "condition",
    [
        "if not text:",
        'if text == "":',
        'if text in ("", ","):',
        'if not text or text in (",", " "):',
    ],
)
def test_deterministic_inactive_conditions_are_pruned(condition):
    code = CONDITIONAL_PATCH_OK.replace("if not text:", condition)
    _entry, analysis = _last_analysis(code)
    assert analysis["conflict"] == ""
    assert analysis["verified_helper"] is True


def test_uncertain_condition_keeps_assertion_conservatively():
    code = (
        'import pytest\n'
        'from pkg.demo import split_parts\n'
        'def _reference(text):\n'
        '    return [part for part in text.split(",") if part]\n'
        '@pytest.mark.parametrize("text", ["a,a"])\n'
        'def test_split_rows(text):\n'
        '    if RUNTIME_FLAG:\n'
        '        assert split_parts(text) == []\n'
        '    assert split_parts(text) == _reference(text)\n'
    )
    _entry, analysis = _last_analysis(code)
    assert "conflicting expected values" in analysis["conflict"]
    assert analysis["verified_helper"] is False


def test_active_conditional_branch_still_enforces_conflict():
    code = CONDITIONAL_ORIGINAL.replace(
        '[("", [])]', '[(",", []), ("", ["not-empty"])]')
    _entry, analysis = _last_analysis(code)
    assert "conflicting expected values" in analysis["conflict"]


def test_real_helper_literal_conflict_still_rejected():
    entry, analysis = _last_analysis(CONDITIONAL_PATCH_BAD)
    assert "conflicting expected values" in analysis["conflict"]
    assert analysis["verified_helper"] is False
    verdicts = _verify(CONDITIONAL_ORIGINAL, CONDITIONAL_PATCH_BAD)
    assert verdicts[0]["status"] == "conflict"


def test_reference_helper_fallback_conflict_still_rejected():
    code = (
        'import pytest\n'
        'from pkg.demo import split_parts\n'
        'def _reference(text):\n'
        '    return [part for part in text.split(",") if part]\n'
        '@pytest.mark.parametrize("text, expected", '
        '[("a,a", ["a", "a"])])\n'
        'def test_split_rows(text, expected):\n'
        '    assert split_parts(text) == expected\n'
    )
    patched = code.replace(
        '[("a,a", ["a", "a"])]',
        '[("a,a", ["a", "a"]), ("b,b", ["b"])]')
    _entry, analysis = _last_analysis(patched)
    assert "reference helper" in analysis["conflict"]
    assert "_reference" in analysis["conflict"]
    assert analysis["verified_helper"] is False


def test_active_direct_literal_vs_helper_conflict_rejected():
    code = (
        'import pytest\n'
        'from pkg.demo import split_parts\n'
        'def _reference(text):\n'
        '    return [part for part in text.split(",") if part]\n'
        '@pytest.mark.parametrize("text", ["b,b"])\n'
        'def test_split_rows(text):\n'
        '    assert split_parts(text) == _reference(text)\n'
        '    assert split_parts(text) == ["b"]\n'
    )
    _entry, analysis = _last_analysis(code)
    assert "conflicting expected values" in analysis["conflict"]


def test_unrelated_module_helpers_do_not_conflict():
    code = (
        'import pytest\n'
        'from pkg.demo import split_parts\n'
        'def _reference(text):\n'
        '    return [part for part in text.split(",") if part]\n'
        'def _other(ch):\n'
        '    return ch.upper()\n'
        'def _counts(text):\n'
        '    return {"a": 1}\n'
        '@pytest.mark.parametrize("text, expected", [("a,a", ["a", "a"])])\n'
        'def test_split_rows(text, expected):\n'
        '    assert split_parts(text) == expected\n'
    )
    patched = code.replace(
        '[("a,a", ["a", "a"])]',
        '[("a,a", ["a", "a"]), ("b,b", ["b", "b"])]')
    entry, analysis = _last_analysis(patched)
    assert entry["text"] == "('b,b', ['b', 'b'])"
    assert analysis["conflict"] == ""
    assert analysis["verified_helper"] is True
    assert analysis["helper_results"] == [("_reference", ["b", "b"])]


def test_unrelated_local_helper_in_other_assertion_does_not_conflict():
    code = (
        'import pytest\n'
        'from pkg.demo import split_parts\n'
        'def _reference(text):\n'
        '    return [part for part in text.split(",") if part]\n'
        '@pytest.mark.parametrize("text, expected", '
        '[("a,a", ["a", "a"])])\n'
        'def test_split_rows(text, expected):\n'
        '    def _local_noise(value):\n'
        '        return value + "!"\n'
        '    assert split_parts(text) == expected\n'
        '    assert _local_noise(text) == text + "!"\n'
    )
    patched = code.replace(
        '[("a,a", ["a", "a"])]',
        '[("a,a", ["a", "a"]), ("b,b", ["b", "b"])]')
    _entry, analysis = _last_analysis(patched)
    assert analysis["conflict"] == ""
    assert analysis["verified_helper"] is True
    assert ("_local_noise", "b,b!") not in analysis["helper_results"]


def test_unreferenced_nested_helper_does_not_conflict():
    code = (
        'import pytest\n'
        'from pkg.demo import split_parts\n'
        'def _reference(text):\n'
        '    return [part for part in text.split(",") if part]\n'
        '@pytest.mark.parametrize("text, expected", '
        '[("a,a", ["a", "a"])])\n'
        'def test_split_rows(text, expected):\n'
        '    def _local_noise(value):\n'
        '        return value + "!"\n'
        '    assert split_parts(text) == expected\n'
    )
    patched = code.replace(
        '[("a,a", ["a", "a"])]',
        '[("a,a", ["a", "a"]), ("b,b", ["b", "b"])]')
    _entry, analysis = _last_analysis(patched)
    assert analysis["conflict"] == ""
    assert analysis["verified_helper"] is True


def test_target_assertion_conflict_skips_inactive_and_unrelated_helper():
    template = (
        'import pytest\n'
        'from pkg.demo import split_parts\n'
        'def _reference(text):\n'
        '    return [part for part in text.split(",") if part]\n'
        'def _other(ch):\n'
        '    return ch.upper()\n'
        '@pytest.mark.parametrize("text, expected", '
        '[("a,a", ["a", "a"])])\n'
        'def test_split_rows(text, expected):\n'
        '    assert split_parts(text) == expected\n'
        'BODY\n'
    )
    cases = [
        ('    assert split_parts("b,b") == ["b", "b"]\n', ""),
        ('    assert split_parts("b,b") == ["b"]\n',
         "reference helper"),
        ('    if False:\n'
         '        assert split_parts("b,b") == ["b"]\n', ""),
    ]
    for body, expected in cases:
        code = template.replace('BODY', body)
        tree = ast.parse(code)
        fn = rg._test_functions(tree)[0]
        helpers = rg._local_helpers(tree, fn)
        _t, entries = _entries(code)
        entry = entries[0]
        asserts = [n for n in ast.walk(fn) if isinstance(n, ast.Assert)]
        target_assert = max(asserts, key=lambda n: n.lineno)
        conflict = rg.target_assertion_conflict(
            tree, fn, target_assert, entry, helpers)
        if expected:
            assert expected in conflict
        else:
            assert conflict == ""


def test_quote_and_unverified_guard_checks_preserved():
    original = (
        'import pytest\n'
        'from pkg.demo import split_parts\n'
        '@pytest.mark.parametrize("text, expected", [("a", ["a"])])\n'
        'def test_split_rows(text, expected):\n'
        '    assert split_parts(text) == expected\n'
    )
    patched = original.replace(
        '[("a", ["a"])]', '[("a", ["a"]), ("b", ["b"])]')
    assert rg.quote_has_rule(["split_parts should work"]) is False
    assert rg.quote_has_rule(
        ["split_parts returns the split parts"]) is False
    assert rg.quote_has_rule(
        ["split_parts is true when the helper returns equal values"]) is False
    assert rg.quote_has_rule(
        ["the helper gives a result that equals true or false for each row"
         " and returns the split parts"]) is False
    assert rg.quote_has_rule(
        ["split_parts(text) returns the split parts for input text"]) is False
    assert rg.quote_has_rule(["split_parts(text) returns True"]) is False
    assert rg.quote_has_rule(
        ["scale(x) returns x * 2 for integer x"]) is True
    assert rg.quote_has_rule(
        ["scale(x) == x + x"]) is True
    assert rg.quote_has_rule(
        ["split_parts(text) raises ValueError for invalid input"]) is True
    verdicts = _verify(original, patched)
    assert verdicts[0]["status"] == "unverified"
    assert "lacks a deterministic public formula" in verdicts[0]["reason"]
    vague = [{
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_split_rows"],
        "spec_quote": "split_parts should work",
        "problem": "row lacks coverage",
        "fix": "add a row",
    }]
    assert _verify(original, patched, vague)[0]["status"] == "unverified"
    quoted = [{
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_split_rows"],
        "spec_quote": "split_parts returns the split parts for input text",
        "problem": "row lacks coverage",
        "fix": "add a row",
    }]
    assert _verify(original, patched, quoted)[0]["status"] == "unverified"
    generic_long = [{
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_split_rows"],
        "spec_quote": (
            "the helper returns a result that is true for valid inputs and "
            "gives equal values for each row"),
        "problem": "row lacks coverage",
        "fix": "add a row",
    }]
    assert _verify(original, patched, generic_long)[0]["status"] == \
        "unverified"


def test_real_formula_quote_marks_rule_and_still_requires_full_guard():
    original = (
        'import pytest\n'
        'from pkg.demo import double\n'
        '@pytest.mark.parametrize("x, expected", [(1, 2)])\n'
        'def test_double_rows(x, expected):\n'
        '    assert double(x) == expected\n'
    )
    patched = original.replace('[(1, 2)]', '[(1, 2), (2, 4)]')
    formula_finding = [{
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_double_rows"],
        "spec_quote": "double(x) returns 2 * x for integer x",
        "problem": "row lacks coverage",
        "fix": "add a row",
    }]
    verdict = _verify(
        original, patched, formula_finding, name="test_double_rows")[0]
    assert verdict["status"] == "rule"
    assert "full safety guard" in verdict["reason"]
    assert "required" in verdict["reason"]
    generic_finding = [{
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_double_rows"],
        "spec_quote": "double gives a value that is true for each row",
        "problem": "row lacks coverage",
        "fix": "add a row",
    }]
    assert _verify(
        original, patched, generic_finding,
        name="test_double_rows")[0]["status"] == "unverified"


def test_formula_quote_row_still_routes_to_full_guard():
    from harness.design import audit_speedups as sp
    from harness.design import test_audit as ta
    original = (
        'import pytest\n'
        'from pkg.demo import double\n'
        '@pytest.mark.parametrize("x, expected", [(1, 2)])\n'
        'def test_double_rows(x, expected):\n'
        '    assert double(x) == expected\n'
    )
    patched = original.replace('[(1, 2)]', '[(1, 2), (2, 4)]')
    cand = {
        "name": "test_double_rows",
        "original_code": original,
        "code": patched,
        "semantic_changes": ta._semantic_changes(original, patched),
        "weakening": ta._weakening_deltas(original, patched),
    }
    finding = {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_double_rows"],
        "spec_quote": "double(x) returns 2 * x for integer x",
        "problem": "row lacks coverage",
        "fix": "add a row",
    }
    verdict = rg.verify_added_rows(cand, [finding])[0]
    assert verdict["status"] == "rule"
    assert sp.guard_review_route(cand) == "full"


def test_single_unrelated_same_signature_helper_does_not_conflict():
    code = (
        'import pytest\n'
        'from pkg.demo import split_parts\n'
        'def _count_tokens(text):\n'
        '    return {"tokens": len(text)}\n'
        '@pytest.mark.parametrize("text, expected", '
        '[("a,a", ["a", "a"])])\n'
        'def test_split_rows(text, expected):\n'
        '    assert split_parts(text) == expected\n'
    )
    patched = code.replace(
        '[("a,a", ["a", "a"])]',
        '[("a,a", ["a", "a"]), ("b,b", ["b", "b"])]')
    _entry, analysis = _last_analysis(patched)
    assert analysis["conflict"] == ""
    assert analysis["verified_helper"] is False
    assert analysis["helper_results"] == []
    verdicts = _verify(code, patched)
    assert verdicts[0]["status"] == "unverified"


def test_unrelated_helper_does_not_override_real_reference_conflict():
    code = (
        'import pytest\n'
        'from pkg.demo import split_parts\n'
        'def _reference(text):\n'
        '    return [part for part in text.split(",") if part]\n'
        'def _decoy(text):\n'
        '    return ["b"]\n'
        '@pytest.mark.parametrize("text, expected", '
        '[("a,a", ["a", "a"])])\n'
        'def test_split_rows(text, expected):\n'
        '    assert split_parts(text) == expected\n'
    )
    patched = code.replace(
        '[("a,a", ["a", "a"])]',
        '[("a,a", ["a", "a"]), ("b,b", ["b"])]')
    _entry, analysis = _last_analysis(patched)
    assert "reference helper `_reference`" in analysis["conflict"]
    assert "_decoy" not in analysis["conflict"]


def test_target_assertion_conflict_ignores_untrusted_same_signature_helper():
    code = (
        'import pytest\n'
        'from pkg.demo import split_parts\n'
        'def _count_tokens(text):\n'
        '    return {"tokens": len(text)}\n'
        '@pytest.mark.parametrize("text, expected", '
        '[("a,a", ["a", "a"])])\n'
        'def test_split_rows(text, expected):\n'
        '    assert split_parts(text) == expected\n'
        '    assert split_parts("b,b") == ["b", "b"]\n'
    )
    tree = ast.parse(code)
    fn = rg._test_functions(tree)[0]
    helpers = rg._local_helpers(tree, fn)
    _t, entries = _entries(code)
    entry = entries[0]
    asserts = [n for n in ast.walk(fn) if isinstance(n, ast.Assert)]
    target_assert = max(asserts, key=lambda n: n.lineno)
    assert rg.target_assertion_conflict(
        tree, fn, target_assert, entry, helpers) == ""


def test_helper_conflict_not_overridden_by_public_quote():
    original = (
        'import pytest\n'
        'from pkg.demo import split_parts\n'
        'def _reference(text):\n'
        '    return [part for part in text.split(",") if part]\n'
        '@pytest.mark.parametrize("text, expected", '
        '[("a,a", ["a", "a"])])\n'
        'def test_split_rows(text, expected):\n'
        '    assert split_parts(text) == expected\n'
    )
    wrong = original.replace(
        '[("a,a", ["a", "a"])]',
        '[("a,a", ["a", "a"]), ("b,b", ["b"])]')
    finding = {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_split_rows"],
        "spec_quote": "split_parts(text) returns the split parts",
        "problem": "row mismatch",
        "fix": "add a row",
    }
    verdicts = _verify(original, wrong, [finding])
    assert verdicts[0]["status"] == "conflict"
    assert "reference helper" in verdicts[0]["reason"]
