"""Generic prompt guidance for semantic test defects and minimal patches.

All guidance here is abstract and public-only. It describes assertion shapes,
parameter/argument mapping, helper consistency, and scripted call sequences
without task-specific vocabulary. The text is folded into existing
generation, semantic-audit, revision, guard, and retry prompts; it never adds
an extra model pass or call.
"""
from __future__ import annotations

SEMANTIC_LENS_INSTRUCTIONS = (
    " Semantic-defect lens (apply within this same verification pass; do not "
    "request another pass): check EVERY assertion and condition in each test "
    "body, including assertions nested inside if/loop blocks or test-local "
    "helpers, not only top-level assert statements. Flag (a) secondary "
    "assertions or conditions that contradict the public rule or the test's own "
    "pure reference helper, including overgeneralized boundary statements that "
    "strengthen a public clause into a broader property; (b) unstated "
    "constraints with no explicit public clause, such as uniqueness or "
    "deduplication, dictionary key iteration order, or exact concrete type "
    "checks; (c) test-local reference helpers whose transformations "
    "(deduplication, sorting, filtering, normalization, or similar) are not "
    "stated in the public rule. For derived, permutation, or symmetry calls, "
    "bind each argument to the public signature's parameter name/position, "
    "verify transformed inputs remain in the documented input domain before "
    "checking any result relation, and flag calls that pass invalid documented "
    "inputs even when the intended relation looks plausible. Partition and "
    "isolation gaps: check (d) negative cases that violate the targeted "
    "condition only because another precondition also fails (missing one-fault "
    "isolation); (e) stated condition branches (accept/reject, true/false, "
    "error/success) where another branch masks the one under test; "
    "(f) boundary neighborhoods missing below/exact/above, immediate neighbor, "
    "or just-outside/far-beyond values when public rules imply a range, size, "
    "or count limit; (g) type/class partitions missing zero/one/multiple "
    "occurrences or a stated allowed/excluded category; (h) transformation "
    "edges missing inputs at the boundary of a stated parsing, formatting, or "
    "normalization rule and the resulting output value; (i) sequential "
    "operations missing repeats within a state or interleaved calls that "
    "expose state reset; (j) partition grids missing a relevant cell and rows "
    "not consolidated with parametrization. Bind every finding to any quoted "
    "precondition or state instead of treating a conditional or empty-state "
    "clause as an unconditional constant rule. "
    "Report findings only in the existing finding schema with an exact verbatim "
    "public spec_quote; when wording is ambiguous mark uncertain and omit the "
    "finding. "
)

SEMANTIC_USER_REMINDER = (
    "Reminder: inspect nested assertions/conditions and test-local reference "
    "helpers, not only top-level asserts; flag contradictory secondary "
    "assertions, overgeneralized boundary claims, unstated constraints, and "
    "derived calls outside the documented domain. Also check one-fault "
    "negative isolation, branch masking, boundary neighborhoods, type/class "
    "partitions, transformation edges, sequential state operations and "
    "partition-grid cells; bind each finding to its quoted precondition or "
    "state instead of assuming a constant rule. Cite an exact public quote per "
    "finding; when uncertain, omit the finding."
)

REVISION_MINIMAL_INSTRUCTIONS = (
    " Keep each patch minimal: fix only the assertions or blocks needed for the "
    "cited finding, and never bundle unrelated exact-type, key-order, "
    "uniqueness/deduplication, extra-validation, or additional assertions. If a "
    "finding concerns a contradictory secondary assertion or secondary block, "
    "explicitly correct or remove that contradictory block instead of adding "
    "another independent assertion."
)

GUARD_MINIMAL_INSTRUCTIONS = (
    " Reject patches that add exact type(...) checks, dictionary key-order "
    "checks, or uniqueness/deduplication assertions without an explicit public "
    "clause. Reject a valid fix bundled with any unrelated extra assertion or "
    "check so the revision can return a minimal replacement that drops only "
    "the unjustified extra check."
)

RETRY_MINIMAL_INSTRUCTIONS = (
    " Return a minimal replacement patch that fixes the cited finding and "
    "drops any unjustified extra assertion, check, or bundled change; do not "
    "resubmit the rejected extra checks."
)

__all__ = [
    "SEMANTIC_LENS_INSTRUCTIONS",
    "SEMANTIC_USER_REMINDER",
    "REVISION_MINIMAL_INSTRUCTIONS",
    "GUARD_MINIMAL_INSTRUCTIONS",
    "RETRY_MINIMAL_INSTRUCTIONS",
]
