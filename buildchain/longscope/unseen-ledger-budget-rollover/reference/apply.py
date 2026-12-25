"""Reference implementation for unseen-ledger-budget-rollover."""
from __future__ import annotations

from pathlib import Path

p = Path("ledger/budgets.py")
s = p.read_text(encoding="utf-8")
old = '''    def status(self, month: str) -> list[dict]:
        """Return one status row per budget configured for ``month``."""
        rows = []
        for budget in self.budgets.list(month):
            spent = self.spent_cents(budget.category_id, month)
            category = self.categories.get(budget.category_id)
            rows.append({
                "category_id": budget.category_id,
                "category": category.name if category else str(budget.category_id),
                "month": budget.month,
                "limit_cents": budget.limit_cents,
                "spent_cents": spent,
                "remaining_cents": budget.limit_cents - spent,
                "over_budget": spent > budget.limit_cents,
            })
        return rows'''
new = '''    def _previous_month(self, month: str) -> str:
        from .dates import add_months, parse_month

        year, mon = parse_month(month)
        prev = add_months(date(year, mon, 1), -1)
        return f"{prev.year:04d}-{prev.month:02d}"

    def _effective_limit_cents(self, category_id: int, month: str, _depth: int = 0) -> int:
        budget = self.budgets.get_for_category(category_id, month)
        if budget is None:
            return 0
        if not budget.rollover or _depth > 120:
            return budget.limit_cents
        prev_month = self._previous_month(month)
        prev = self.budgets.get_for_category(category_id, prev_month)
        if prev is None:
            return budget.limit_cents
        prev_limit = self._effective_limit_cents(category_id, prev_month, _depth + 1)
        prev_spent = self.spent_cents(category_id, prev_month)
        carry = max(0, prev_limit - prev_spent)
        return budget.limit_cents + carry

    def _rollover_cents(self, category_id: int, month: str) -> int:
        prev_month = self._previous_month(month)
        prev = self.budgets.get_for_category(category_id, prev_month)
        if prev is None:
            return 0
        prev_limit = self._effective_limit_cents(category_id, prev_month)
        prev_spent = self.spent_cents(category_id, prev_month)
        return max(0, prev_limit - prev_spent)

    def status(self, month: str) -> list[dict]:
        """Return one status row per budget configured for ``month``."""
        rows = []
        for budget in self.budgets.list(month):
            spent = self.spent_cents(budget.category_id, month)
            category = self.categories.get(budget.category_id)
            row = {
                "category_id": budget.category_id,
                "category": category.name if category else str(budget.category_id),
                "month": budget.month,
                "limit_cents": budget.limit_cents,
                "spent_cents": spent,
                "remaining_cents": budget.limit_cents - spent,
                "over_budget": spent > budget.limit_cents,
            }
            if budget.rollover:
                carry = self._rollover_cents(budget.category_id, month)
                effective = budget.limit_cents + carry
                row["rollover_cents"] = carry
                row["effective_limit_cents"] = effective
                row["remaining_cents"] = effective - spent
                row["over_budget"] = spent > effective
            rows.append(row)
        return rows'''
assert old in s
s = s.replace(old, new, 1)
if "from datetime import date" not in s:
    s = s.replace("import sqlite3\n", "import sqlite3\nfrom datetime import date\n", 1)
p.write_text(s, encoding="utf-8")
print("unseen-ledger-budget-rollover reference applied")
