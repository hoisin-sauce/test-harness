"""Separate overall and per-issue repair budgets for static recovery.

Static recovery has several repair strategies (targeted recovery, fresh
rewrite, syntax-only repair, coverage-only repair).  This module keeps budget
accounting independent from those strategies:

* one overall repair budget caps the total number of repair attempts; and
* each normalized issue family has its own budget chosen by issue class
  (syntax, coverage, semantic, or other), with optional exact-rule overrides.

An attempt consumes one unit of the overall budget and one unit for every
currently active issue that still has per-issue budget remaining.  A new issue
introduced by a repair therefore gets its own budget instead of being starved
by attempts spent on a different issue, while the overall budget still bounds
total model calls.
"""
from __future__ import annotations

import os
import re

from . import gate_policy as _gp

OVERALL_BUDGET_ENV = "DESIGN_HELDOUT_STATIC_RECOVERY_OVERALL_BUDGET"
ISSUE_BUDGETS_ENV = "DESIGN_HELDOUT_STATIC_RECOVERY_ISSUE_BUDGETS"
DEFAULT_OVERALL_BUDGET = 6
DEFAULT_ISSUE_BUDGETS = {
    "syntax": 1,
    "coverage": 2,
    "semantic": 2,
    "other": 1,
}

SYNTAX_RULES = frozenset({
    "syntax_error", "parse_error", "syntaxerror", "invalid_syntax",
})
COVERAGE_RULES = frozenset({
    "missing_case_obligation",
    "case_obligation_warning",
    "missing_branch_obligation",
    "uncovered_obligation",
    "missing_test_metadata",
})


def _text(value: object) -> str:
    return str(value or "").strip()


def signature_message(item: dict) -> str:
    message = str(item.get("message") or "")
    line = item.get("line")
    if line and message.endswith(f" (line {line})"):
        message = message[:-len(f" (line {line})")]
    excerpt = item.get("excerpt")
    if excerpt and message.endswith(f" [code: {excerpt}]"):
        message = message[:-len(f" [code: {excerpt}]")]
    return message


def normalize_signature_message(message: str) -> str:
    text = re.sub(r"\s*\(line\s+\d+\)", "", str(message or ""))
    text = re.sub(r"\s*\[code:.*?\]\s*$", "", text)
    text = re.sub(r"\bline\s*[:#]?\s*\d+\b", "line #", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def signature_key(item: dict) -> tuple:
    rule = _text(item.get("rule") or item.get("id") or "static_validation")
    oid = item.get("obligation_id")
    family = item.get("family", "")
    if oid:
        return (rule, "obligation", oid, family)
    if item.get("test"):
        return (rule, "test", item["test"], family)
    return (rule, "suite", family,
            normalize_signature_message(signature_message(item)))


def signature(compact_items: list[dict]) -> tuple:
    return tuple(sorted({signature_key(item) for item in compact_items
                         if isinstance(item, dict)}))


def blocker_family_keys(compact_items: list[dict]) -> set[tuple]:
    out: set[tuple] = set()
    for item in compact_items:
        if not isinstance(item, dict):
            continue
        rule = _text(item.get("rule") or item.get("id") or "static_validation")
        oid = item.get("obligation_id") or ""
        family = item.get("family") or ""
        if oid:
            out.add((rule, "obligation", oid, family))
        else:
            out.add((
                rule, "test", item.get("test") or "", family,
                normalize_signature_message(
                    str(item.get("message") or "")),
            ))
    return out


def blocker_family_labels(keys: set[tuple]) -> list[str]:
    return sorted(":".join(_text(x) for x in key if _text(x))
                  for key in keys)[:12]


def is_syntax_issue(item: object) -> bool:
    if not isinstance(item, dict):
        return False
    rule = _text(item.get("rule")).lower()
    if rule in SYNTAX_RULES:
        return True
    msg = _text(item.get("message")).lower()
    return rule in ("ast_guard", "parse_error") and (
        "syntax" in msg or "parseable" in msg or "parse error" in msg)


def classify_issue(item: dict) -> str:
    if is_syntax_issue(item):
        return "syntax"
    rule = _text(item.get("rule")).lower()
    severity = _text(item.get("severity")).lower()
    if rule in COVERAGE_RULES or severity == "coverage":
        return "coverage"
    if _gp.is_hard_blocker(item):
        return "semantic"
    return "other"


def _parse_nonnegative_int(raw: object, default: int) -> int:
    if raw is None or not str(raw).strip():
        return int(default)
    try:
        return max(0, int(str(raw).strip()))
    except (TypeError, ValueError):
        return int(default)


def resolve_overall_budget(override: int | None = None, env=None) -> int:
    if override is not None:
        try:
            return max(0, int(override))
        except (TypeError, ValueError):
            return DEFAULT_OVERALL_BUDGET
    src = os.environ if env is None else env
    return _parse_nonnegative_int(
        src.get(OVERALL_BUDGET_ENV), DEFAULT_OVERALL_BUDGET)


def _apply_issue_budget_text(raw: object, budgets: dict[str, int]) -> None:
    if raw is None or not str(raw).strip():
        return
    for part in re.split(r"[,;\s]+", str(raw).strip()):
        if "=" not in part:
            continue
        name, value = part.split("=", 1)
        name = name.strip().lower()
        if not name:
            continue
        try:
            budgets[name] = max(0, int(value.strip()))
        except ValueError:
            continue


def resolve_issue_budgets(override: dict | None = None, env=None) -> dict[str, int]:
    budgets = dict(DEFAULT_ISSUE_BUDGETS)
    src = os.environ if env is None else env
    _apply_issue_budget_text(src.get(ISSUE_BUDGETS_ENV), budgets)
    if isinstance(override, dict):
        for key, value in override.items():
            name = _text(key).lower()
            if not name:
                continue
            try:
                budgets[name] = max(0, int(value))
            except (TypeError, ValueError):
                continue
    return budgets


def render_key(key: tuple) -> str:
    return ":".join(_text(part) for part in key if _text(part))


class RepairBudget:
    """Overall + per-issue budget accounting for repair attempts."""

    def __init__(self, overall_budget: int | None = None,
                 issue_budgets: dict | None = None, env=None):
        self.overall_limit = resolve_overall_budget(overall_budget, env)
        self.limits = resolve_issue_budgets(issue_budgets, env)
        self.overall_used = 0
        self.issue_used: dict[tuple, int] = {}
        self.issue_classes: dict[tuple, str] = {}
        self.stop_reason: str | None = None
        self.last_spent: list[str] = []

    def _entries(self, compact_items: list[dict]) -> dict[tuple, str]:
        out: dict[tuple, str] = {}
        for item in compact_items:
            if not isinstance(item, dict):
                continue
            key = signature_key(item)
            cls = classify_issue(item)
            out.setdefault(key, cls)
            self.issue_classes.setdefault(key, cls)
        return out

    def limit_for(self, key: tuple, issue_class: str) -> int:
        rule = _text(key[0] if key else "").lower()
        if rule in self.limits:
            return int(self.limits[rule])
        if issue_class in self.limits:
            return int(self.limits[issue_class])
        return int(self.limits.get("other", 0))

    def remaining_for(self, key: tuple) -> int:
        cls = self.issue_classes.get(key, "other")
        return max(0, self.limit_for(key, cls) - self.issue_used.get(key, 0))

    def can_repair(self, compact_items: list[dict]) -> bool:
        if self.overall_used >= self.overall_limit:
            self.stop_reason = "overall_budget_exhausted"
            return False
        entries = self._entries(compact_items)
        if not entries:
            self.stop_reason = "no_repairable_issue"
            return False
        if not any(self.remaining_for(key) > 0 for key in entries):
            self.stop_reason = "issue_budget_exhausted"
            return False
        self.stop_reason = None
        return True

    def spend(self, compact_items: list[dict]) -> bool:
        if not self.can_repair(compact_items):
            self.last_spent = []
            return False
        entries = self._entries(compact_items)
        self.overall_used += 1
        spent: list[str] = []
        for key in sorted(entries, key=repr):
            if self.remaining_for(key) <= 0:
                continue
            self.issue_used[key] = self.issue_used.get(key, 0) + 1
            spent.append(render_key(key))
        self.last_spent = spent
        return True

    def snapshot(self) -> dict:
        usage: dict[str, dict] = {}
        for key in sorted(self.issue_classes, key=repr):
            cls = self.issue_classes[key]
            used = int(self.issue_used.get(key, 0))
            limit = self.limit_for(key, cls)
            usage[render_key(key)] = {
                "class": cls,
                "used": used,
                "limit": limit,
                "remaining": max(0, limit - used),
            }
        return {
            "overall_budget": self.overall_limit,
            "overall_used": self.overall_used,
            "overall_remaining": max(0, self.overall_limit - self.overall_used),
            "issue_budgets": dict(self.limits),
            "issue_usage": usage,
            "stop_reason": self.stop_reason,
        }
