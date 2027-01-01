"""Generic public-only recovery hints for static test diagnostics.

Hints describe authoring repairs only and never reference held-out source,
gold tests, mutants, or evaluation outcomes.
"""
from __future__ import annotations

_HINTS = {
    "false_pure_assertion": (
        "snapshot nested inputs before the call preserving each container's "
        "exact type instead of rebuilding lists/tuples; assert only documented "
        "non-mutation/copy behavior"),
    "contradictory_expected_values": (
        "recompute the expected value from the stated public rule; keep one "
        "value per call/row and remove guessed values"),
    "contradictory_result_assertions": (
        "reconcile conflicting assertions for the same result/row against the "
        "stated public rule; do not add another independent expectation"),
    "contradictory_secondary_assertion": (
        "reconcile or remove the conflicting secondary assertion against the "
        "stated public rule"),
    "missing_case_obligation": (
        "add the exact missing boundary/class case named in the diagnostic as "
        "a row in the named test while satisfying all other preconditions"),
    "masked_negative": (
        "use the isolating input value named in the diagnostic so only the "
        "targeted predicate fails and all other preconditions hold"),
    "missing_partition_obligation": (
        "add the named threshold/boundary pair rows so each partition cell is "
        "covered"),
    "uncovered_obligation": (
        "add a compact case covering the named obligation id and update its "
        "covers/intent metadata"),
    "parametrize_row_shape": (
        "make every parametrize row match the declared parameter count "
        "exactly"),
    "unknown_test_fixture": (
        "remove the undeclared function argument or add it to the parametrize "
        "names"),
    "test_internal_expression_error": (
        "simplify the test-local helper/setup expression; for builtin "
        "subclasses use a pass-through class or __new__ rather than __init__ "
        "calling super().__init__, and avoid unsupported helper constructs"),
    "contract_argument_shape_mismatch": (
        "pass arguments in the public signature shape/type required by the "
        "contract"),
    "parse_or_empty": (
        "return one complete valid JSON tests object with compact test "
        "functions"),
}


def hint_for(issue: object) -> str:
    if not isinstance(issue, dict):
        return ""
    rule = str(issue.get("rule") or "").strip().lower()
    return _HINTS.get(rule, "")


def decorate_diagnostic(line: str, issue: object) -> str:
    hint = hint_for(issue)
    return f"{line} | hint: {hint}" if hint else line
