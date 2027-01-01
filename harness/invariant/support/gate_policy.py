"""Generic hard-vs-advisory blocker classification.

Coverage and metadata issues keep their historical ``severity="coverage"`` /
``"advisory"`` / ``"warning"`` values for compatibility.  Hard blockers are
explicitly marked with ``hard_blocking=True`` (or have a non-advisory severity
such as ``"blocking"``).  Advisory coverage hints remain soft so callers can
downgrade them on recovery exhaustion or ignore them during patch reversion.
"""
from __future__ import annotations

_SOFT_SEVERITIES = frozenset({
    "coverage", "advisory", "warning", "warn", "info", "hint",
})
# Explicit, contract-grounded coverage rule families that are hard even when
# produced by modules that predate the explicit ``hard_blocking`` field.
_HARD_COVERAGE_RULES = frozenset({
    "uncovered_obligation",
    "missing_branch_obligation",
    "unexercised_export",
    "unexercised_clause",
    "unexercised_raises",
})
# Purely advisory/metadata hints stay soft even without an explicit field.
_SOFT_COVERAGE_RULES = frozenset({
    "missing_test_metadata",
    "case_obligation_warning",
    "uncovered_advisory_hint",
    "hint_only_test",
    "unmapped_test",
    "single_row_parametrize",
    "single_row_loop",
    "parametrize_auxiliary_unused",
    "loop_mutates_outer_object",
})


def _text(value: object) -> str:
    return str(value or "").strip().lower()


def is_hard_blocker(issue: object) -> bool:
    """Return True when ``issue`` is a hard/blocking obligation."""
    if not isinstance(issue, dict):
        return True
    explicit = issue.get("hard_blocking")
    if isinstance(explicit, bool):
        return explicit
    if issue.get("advisory") is True:
        return False
    rule = _text(issue.get("rule"))
    if rule in _HARD_COVERAGE_RULES:
        return True
    if rule in _SOFT_COVERAGE_RULES:
        return False
    severity = _text(issue.get("severity"))
    if severity in _SOFT_SEVERITIES:
        return False
    return True


def is_soft_blocker(issue: object) -> bool:
    """Return True when ``issue`` is advisory/soft coverage debt."""
    return not is_hard_blocker(issue)


def split_hard_soft(issues: object) -> tuple[list, list]:
    """Split an issue iterable into ``(hard_items, soft_items)``."""
    items = list(issues) if isinstance(issues, (list, tuple)) else (
        [issues] if issues else [])
    hard: list = []
    soft: list = []
    for item in items:
        (hard if is_hard_blocker(item) else soft).append(item)
    return hard, soft


def hard_blockers(issues: object) -> list:
    """Return only hard blockers from ``issues``."""
    return split_hard_soft(issues)[0]


def soft_blockers(issues: object) -> list:
    """Return only soft/advisory issues from ``issues``."""
    return split_hard_soft(issues)[1]


def all_soft(issues: object) -> bool:
    """True when ``issues`` is non-empty and every item is soft/advisory."""
    items = list(issues) if isinstance(issues, (list, tuple)) else (
        [issues] if issues else [])
    return bool(items) and all(not is_hard_blocker(item) for item in items)
