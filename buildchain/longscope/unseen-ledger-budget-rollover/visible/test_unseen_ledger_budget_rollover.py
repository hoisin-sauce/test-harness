from ledger.accounts import AccountService
from ledger.budgets import BudgetService
from ledger.categories import CategoryService
from ledger.db import open_db
from ledger.transactions import TransactionService


def test_rollover_adds_previous_unspent():
    conn = open_db(":memory:")
    account = AccountService(conn).create("Main", opening_balance_cents=100000)
    cats = CategoryService(conn)
    food = cats.create("Food")
    txs = TransactionService(conn)
    txs.add(account.id, "2026-01-10", -6000, payee="Shop", category_id=food.id)
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 10000, rollover=True)
    budgets.set_budget(food.id, "2026-02", 5000, rollover=True)
    row = budgets.status("2026-02")[0]
    assert row["limit_cents"] == 5000
    assert row["rollover_cents"] == 4000
    assert row["effective_limit_cents"] == 9000
    assert row["spent_cents"] == 0
    assert row["remaining_cents"] == 9000
    assert row["over_budget"] is False


def test_non_rollover_row_shape_unchanged():
    conn = open_db(":memory:")
    cats = CategoryService(conn)
    food = cats.create("Food")
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 10000)
    row = budgets.status("2026-01")[0]
    assert row == {
        "category_id": food.id,
        "category": "Food",
        "month": "2026-01",
        "limit_cents": 10000,
        "spent_cents": 0,
        "remaining_cents": 10000,
        "over_budget": False,
    }


def test_rollover_without_previous_budget_keeps_limit():
    conn = open_db(":memory:")
    cats = CategoryService(conn)
    food = cats.create("Food")
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 10000, rollover=True)
    row = budgets.status("2026-01")[0]
    assert row["rollover_cents"] == 0
    assert row["effective_limit_cents"] == 10000
    assert row["remaining_cents"] == 10000
