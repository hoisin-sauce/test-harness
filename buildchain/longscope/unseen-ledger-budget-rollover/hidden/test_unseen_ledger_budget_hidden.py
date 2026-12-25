from ledger.accounts import AccountService
from ledger.budgets import BudgetService
from ledger.categories import CategoryService
from ledger.db import open_db
from ledger.transactions import TransactionService


def _setup():
    conn = open_db(":memory:")
    account = AccountService(conn).create("Main", opening_balance_cents=100000)
    cats = CategoryService(conn)
    food = cats.create("Food")
    return conn, account, cats, food


def test_rollover_chains_across_three_months():
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    txs.add(account.id, "2026-01-10", -6000, payee="Shop", category_id=food.id)
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 10000, rollover=True)
    budgets.set_budget(food.id, "2026-02", 5000, rollover=True)
    budgets.set_budget(food.id, "2026-03", 5000, rollover=True)
    feb = budgets.status("2026-02")[0]
    assert feb["rollover_cents"] == 4000
    assert feb["effective_limit_cents"] == 9000
    mar = budgets.status("2026-03")[0]
    assert mar["rollover_cents"] == 9000
    assert mar["effective_limit_cents"] == 14000
    assert mar["remaining_cents"] == 14000


def test_over_budget_and_missing_previous_month_do_not_carry():
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    txs.add(account.id, "2026-01-10", -12000, payee="Shop", category_id=food.id)
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 10000, rollover=True)
    budgets.set_budget(food.id, "2026-02", 5000, rollover=True)
    budgets.set_budget(food.id, "2026-04", 5000, rollover=True)
    feb = budgets.status("2026-02")[0]
    assert feb["rollover_cents"] == 0
    assert feb["effective_limit_cents"] == 5000
    assert feb["over_budget"] is False
    apr = budgets.status("2026-04")[0]
    assert apr["rollover_cents"] == 0
    assert apr["effective_limit_cents"] == 5000


def test_non_rollover_current_ignores_previous_surplus():
    conn, account, cats, food = _setup()
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 10000, rollover=True)
    budgets.set_budget(food.id, "2026-02", 5000, rollover=False)
    feb = budgets.status("2026-02")[0]
    assert "rollover_cents" not in feb
    assert feb["remaining_cents"] == 5000


def test_non_rollover_previous_month_limits_carry_and_categories_isolated():
    conn, account, cats, food = _setup()
    rent = cats.create("Rent")
    txs = TransactionService(conn)
    txs.add(account.id, "2026-01-15", -2000, payee="Shop", category_id=food.id)
    budgets = BudgetService(conn)
    # January non-rollover surplus 8000; February rollover carries that 8000.
    budgets.set_budget(food.id, "2026-01", 10000, rollover=False)
    budgets.set_budget(food.id, "2026-02", 5000, rollover=True)
    budgets.set_budget(rent.id, "2026-01", 40000, rollover=True)
    budgets.set_budget(rent.id, "2026-02", 30000, rollover=True)
    rows = {r["category"]: r for r in budgets.status("2026-02")}
    assert rows["Food"]["rollover_cents"] == 8000
    assert rows["Food"]["effective_limit_cents"] == 13000
    assert rows["Food"]["spent_cents"] == 0
    assert rows["Food"]["remaining_cents"] == 13000
    assert rows["Rent"]["rollover_cents"] == 40000
    assert rows["Rent"]["effective_limit_cents"] == 70000


def test_rollover_with_over_budget_previous_month_reports_over_budget():
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    txs.add(account.id, "2026-02-10", -7000, payee="Shop", category_id=food.id)
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 10000, rollover=True)
    budgets.set_budget(food.id, "2026-02", 5000, rollover=True)
    feb = budgets.status("2026-02")[0]
    # January spent 0 -> carry 10000; effective 15000; spent 7000 -> remaining 8000.
    assert feb["rollover_cents"] == 10000
    assert feb["effective_limit_cents"] == 15000
    assert feb["remaining_cents"] == 8000
    assert feb["over_budget"] is False
    budgets.set_budget(food.id, "2026-03", 5000, rollover=True)
    mar = budgets.status("2026-03")[0]
    # February effective 15000, spent 7000 -> carry 8000; effective March 13000.
    assert mar["rollover_cents"] == 8000
    assert mar["effective_limit_cents"] == 13000


import pytest


@pytest.mark.parametrize(
    "prev_limit,prev_spend,curr_limit,curr_spend",
    [
        (10000, 0, 5000, 0),
        (10000, 2500, 5000, 0),
        (10000, 10000, 5000, 0),
        (10000, 12000, 5000, 0),
        (10000, 4000, 5000, 1000),
        (25000, 5000, 7500, 2000),
        (0, 0, 5000, 0),
        (0, 1, 5000, 0),
        (5000, 0, 0, 0),
        (5000, 1000, 0, 4000),
        (12345, 6789, 1000, 2345),
        (1, 0, 1, 0),
        (1, 1, 1, 1),
        (99999, 99998, 50, 49),
        (100, 50, 200, 250),
        (300, 300, 100, 101),
    ],
)
def test_param_two_month_rollover(prev_limit, prev_spend, curr_limit, curr_spend):
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    if prev_spend:
        txs.add(account.id, "2026-01-15", -prev_spend, payee="Shop", category_id=food.id)
    if curr_spend:
        txs.add(account.id, "2026-02-15", -curr_spend, payee="Shop", category_id=food.id)
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", prev_limit, rollover=True)
    budgets.set_budget(food.id, "2026-02", curr_limit, rollover=True)
    row = budgets.status("2026-02")[0]
    carry = max(0, prev_limit - prev_spend)
    effective = curr_limit + carry
    assert row["rollover_cents"] == carry
    assert row["effective_limit_cents"] == effective
    assert row["limit_cents"] == curr_limit
    assert row["spent_cents"] == curr_spend
    assert row["remaining_cents"] == effective - curr_spend
    assert row["over_budget"] is (curr_spend > effective)


@pytest.mark.parametrize(
    "limits,spends",
    [
        ([10000, 5000], [6000, 0]),
        ([10000, 5000], [6000, 8000]),
        ([10000, 5000], [10000, 0]),
        ([10000, 5000], [12000, 0]),
        ([10000, 5000, 5000], [6000, 0, 0]),
        ([10000, 5000, 5000], [6000, 1000, 0]),
        ([10000, 5000, 5000], [0, 0, 0]),
        ([10000, 5000, 5000], [10000, 5000, 5000]),
        ([20000, 10000], [5000, 9000]),
        ([20000, 10000, 3000], [5000, 9000, 12000]),
        ([20000, 10000, 3000], [5000, 9000, 4000]),
        ([5000, 5000, 5000, 5000], [0, 1000, 0, 1000]),
        ([12000, 8000, 6000, 4000, 2000], [2000, 1000, 500, 250, 125]),
        ([1000, 2000, 3000, 4000], [1500, 500, 3500, 500]),
    ],
)
def test_param_multi_month_rollover_chain(limits, spends):
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    budgets = BudgetService(conn)
    months = [f"2026-{m:02d}" for m in range(1, len(limits) + 1)]
    for month, limit, spend in zip(months, limits, spends):
        if spend:
            day = f"{month}-10"
            txs.add(account.id, day, -spend, payee="Shop", category_id=food.id)
        budgets.set_budget(food.id, month, limit, rollover=True)
    prev_effective = None
    for i, (month, limit, spend) in enumerate(zip(months, limits, spends)):
        if i == 0:
            carry = 0
        else:
            carry = max(0, prev_effective - spends[i - 1])
        effective = limit + carry
        row = budgets.status(month)[0]
        assert row["month"] == month
        assert row["rollover_cents"] == carry
        assert row["effective_limit_cents"] == effective
        assert row["spent_cents"] == spend
        assert row["remaining_cents"] == effective - spend
        assert row["over_budget"] is (spend > effective)
        prev_effective = effective


@pytest.mark.parametrize(
    "prev_rollover,prev_limit,prev_spend,curr_limit,curr_spend",
    [
        (True, 10000, 0, 5000, 0),
        (True, 10000, 6000, 5000, 0),
        (True, 10000, 10000, 5000, 0),
        (True, 10000, 12000, 5000, 0),
        (False, 10000, 0, 5000, 0),
        (False, 10000, 6000, 5000, 2000),
        (False, 10000, 12000, 5000, 6000),
        (False, 0, 0, 5000, 0),
        (True, 0, 0, 0, 0),
        (False, 5000, 5000, 3000, 3000),
        (True, 5000, 1000, 3000, 4000),
        (False, None, None, 8000, 1000),
        (True, None, None, 8000, 9000),
        (False, None, None, 8000, 8000),
    ],
)
def test_param_non_rollover_row_shape_unchanged(
    prev_rollover, prev_limit, prev_spend, curr_limit, curr_spend
):
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    budgets = BudgetService(conn)
    if prev_limit is not None:
        budgets.set_budget(food.id, "2026-01", prev_limit, rollover=prev_rollover)
        if prev_spend:
            txs.add(account.id, "2026-01-10", -prev_spend, payee="Shop", category_id=food.id)
    budgets.set_budget(food.id, "2026-02", curr_limit, rollover=False)
    if curr_spend:
        txs.add(account.id, "2026-02-10", -curr_spend, payee="Shop", category_id=food.id)
    row = budgets.status("2026-02")[0]
    assert row == {
        "category_id": food.id,
        "category": "Food",
        "month": "2026-02",
        "limit_cents": curr_limit,
        "spent_cents": curr_spend,
        "remaining_cents": curr_limit - curr_spend,
        "over_budget": curr_spend > curr_limit,
    }
    assert "rollover_cents" not in row
    assert "effective_limit_cents" not in row


@pytest.mark.parametrize(
    "prev_limit,prev_spend,curr_limit,curr_spend,expected_over",
    [
        (10000, 0, 5000, 15000, False),
        (10000, 0, 5000, 15001, True),
        (10000, 0, 5000, 14000, False),
        (10000, 2500, 5000, 12500, False),
        (10000, 2500, 5000, 12501, True),
        (0, 0, 5000, 5000, False),
        (0, 0, 5000, 5001, True),
        (5000, 1000, 0, 4000, False),
        (5000, 1000, 0, 4001, True),
        (10000, 12000, 5000, 5000, False),
    ],
)
def test_param_rollover_over_budget_threshold(
    prev_limit, prev_spend, curr_limit, curr_spend, expected_over
):
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", prev_limit, rollover=False)
    if prev_spend:
        txs.add(account.id, "2026-01-10", -prev_spend, payee="Shop", category_id=food.id)
    budgets.set_budget(food.id, "2026-02", curr_limit, rollover=True)
    txs.add(account.id, "2026-02-10", -curr_spend, payee="Shop", category_id=food.id)
    row = budgets.status("2026-02")[0]
    carry = max(0, prev_limit - prev_spend)
    effective = curr_limit + carry
    assert row["rollover_cents"] == carry
    assert row["effective_limit_cents"] == effective
    assert row["remaining_cents"] == effective - curr_spend
    assert row["over_budget"] is expected_over


@pytest.mark.parametrize(
    "prev_month,curr_month,expected_carry",
    [
        ("2025-12", "2026-01", 5000),
        ("2026-01", "2026-02", 5000),
        ("2026-11", "2026-12", 5000),
        ("2026-12", "2027-01", 5000),
        ("2026-01", "2026-03", 0),
        ("2026-02", "2026-01", 0),
        (None, "2026-01", 0),
        ("2025-12", "2026-02", 0),
    ],
)
def test_param_missing_or_non_adjacent_previous_budget_has_zero_carry(
    prev_month, curr_month, expected_carry
):
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    budgets = BudgetService(conn)
    if prev_month is not None:
        budgets.set_budget(food.id, prev_month, 7000, rollover=True)
        txs.add(account.id, f"{prev_month}-10", -2000, payee="Shop", category_id=food.id)
    budgets.set_budget(food.id, curr_month, 3000, rollover=True)
    row = budgets.status(curr_month)[0]
    assert row["rollover_cents"] == expected_carry
    assert row["effective_limit_cents"] == 3000 + expected_carry
    assert row["remaining_cents"] == 3000 + expected_carry


@pytest.mark.parametrize(
    "jan_limit,jan_spend,feb_limit,feb_spend,mar_limit",
    [
        (10000, 12000, 5000, 0, 5000),
        (10000, 15000, 5000, 1000, 5000),
        (5000, 5001, 3000, 3000, 2000),
        (1, 2, 1000, 0, 1000),
        (0, 1000, 4000, 1000, 4000),
        (20000, 25000, 10000, 9999, 1000),
        (7000, 7001, 0, 0, 3000),
        (3000, 4000, 1500, 500, 2500),
    ],
)
def test_param_previous_overspend_yields_zero_carry(
    jan_limit, jan_spend, feb_limit, feb_spend, mar_limit
):
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", jan_limit, rollover=True)
    budgets.set_budget(food.id, "2026-02", feb_limit, rollover=True)
    budgets.set_budget(food.id, "2026-03", mar_limit, rollover=True)
    txs.add(account.id, "2026-01-10", -jan_spend, payee="Shop", category_id=food.id)
    if feb_spend:
        txs.add(account.id, "2026-02-10", -feb_spend, payee="Shop", category_id=food.id)
    feb = budgets.status("2026-02")[0]
    assert feb["rollover_cents"] == 0
    assert feb["effective_limit_cents"] == feb_limit
    mar_carry = max(0, feb_limit - feb_spend)
    mar = budgets.status("2026-03")[0]
    assert mar["rollover_cents"] == mar_carry
    assert mar["effective_limit_cents"] == mar_limit + mar_carry


@pytest.mark.parametrize(
    "prev_limit,prev_spend,curr_limit,curr_spend,expected_carry",
    [
        (10000, 10000, 5000, 0, 0),
        (10000, 10000, 5000, 5000, 0),
        (0, 0, 0, 0, 0),
        (0, 5000, 5000, 0, 0),
        (5000, 0, 0, 0, 5000),
        (5000, 0, 5000, 5000, 5000),
    ],
)
def test_param_exact_zero_remaining_boundaries(
    prev_limit, prev_spend, curr_limit, curr_spend, expected_carry
):
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", prev_limit, rollover=True)
    budgets.set_budget(food.id, "2026-02", curr_limit, rollover=True)
    if prev_spend:
        txs.add(account.id, "2026-01-10", -prev_spend, payee="Shop", category_id=food.id)
    if curr_spend:
        txs.add(account.id, "2026-02-10", -curr_spend, payee="Shop", category_id=food.id)
    row = budgets.status("2026-02")[0]
    effective = curr_limit + expected_carry
    assert row["rollover_cents"] == expected_carry
    assert row["effective_limit_cents"] == effective
    assert row["remaining_cents"] == effective - curr_spend
    assert row["over_budget"] is (curr_spend > effective)


@pytest.mark.parametrize(
    "limit_a,spend_a,limit_b,spend_b,feb_a,feb_b",
    [
        (10000, 2000, 40000, 10000, 5000, 30000),
        (10000, 10000, 40000, 50000, 5000, 30000),
        (10000, 12000, 40000, 0, 5000, 30000),
        (0, 0, 1, 0, 0, 1),
        (25000, 0, 15000, 5000, 10000, 10000),
    ],
)
def test_param_categories_isolated_in_rollover(
    limit_a, spend_a, limit_b, spend_b, feb_a, feb_b
):
    conn, account, cats, food = _setup()
    rent = cats.create("Rent")
    txs = TransactionService(conn)
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", limit_a, rollover=True)
    budgets.set_budget(food.id, "2026-02", feb_a, rollover=True)
    budgets.set_budget(rent.id, "2026-01", limit_b, rollover=True)
    budgets.set_budget(rent.id, "2026-02", feb_b, rollover=True)
    if spend_a:
        txs.add(account.id, "2026-01-10", -spend_a, payee="Shop", category_id=food.id)
    if spend_b:
        txs.add(account.id, "2026-01-12", -spend_b, payee="Landlord", category_id=rent.id)
    rows = {r["category"]: r for r in budgets.status("2026-02")}
    assert rows["Food"]["rollover_cents"] == max(0, limit_a - spend_a)
    assert rows["Food"]["effective_limit_cents"] == feb_a + max(0, limit_a - spend_a)
    assert rows["Rent"]["rollover_cents"] == max(0, limit_b - spend_b)
    assert rows["Rent"]["effective_limit_cents"] == feb_b + max(0, limit_b - spend_b)


@pytest.mark.parametrize(
    "initial_limit,initial_rollover,new_limit,new_rollover",
    [
        (5000, False, 8000, True),
        (5000, True, 8000, False),
        (5000, True, 0, True),
        (0, False, 1000, True),
    ],
)
def test_param_upsert_budget_changes_rollover_status(
    initial_limit, initial_rollover, new_limit, new_rollover
):
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 10000, rollover=True)
    txs.add(account.id, "2026-01-10", -3000, payee="Shop", category_id=food.id)
    budgets.set_budget(food.id, "2026-02", initial_limit, rollover=initial_rollover)
    first = budgets.status("2026-02")[0]
    assert first["limit_cents"] == initial_limit
    assert ("rollover_cents" in first) is initial_rollover
    budgets.set_budget(food.id, "2026-02", new_limit, rollover=new_rollover)
    second = budgets.status("2026-02")[0]
    assert second["limit_cents"] == new_limit
    if new_rollover:
        assert second["rollover_cents"] == 7000
        assert second["effective_limit_cents"] == new_limit + 7000
        assert second["remaining_cents"] == new_limit + 7000
    else:
        assert "rollover_cents" not in second
        assert second["remaining_cents"] == new_limit


def test_status_empty_month_returns_empty_list():
    conn, account, cats, food = _setup()
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 10000, rollover=True)
    assert budgets.status("2026-02") == []
    assert budgets.status("2025-12") == []


def test_budget_get_and_list_roundtrip_rollover_flags():
    conn, account, cats, food = _setup()
    rent = cats.create("Rent")
    budgets = BudgetService(conn)
    a = budgets.set_budget(food.id, "2026-01", 10000, rollover=True)
    b = budgets.set_budget(rent.id, "2026-01", 20000, rollover=False)
    got_a = budgets.get(food.id, "2026-01")
    got_b = budgets.get(rent.id, "2026-01")
    assert got_a.id == a.id and got_a.rollover is True
    assert got_b.id == b.id and got_b.rollover is False
    assert budgets.get(food.id, "2026-02") is None
    listed = budgets.list("2026-01")
    assert [(x.category_id, x.limit_cents, x.rollover) for x in listed] == [
        (food.id, 10000, True),
        (rent.id, 20000, False),
    ]


def test_rollover_status_persists_across_db_reopen(tmp_path):
    db = str(tmp_path / "ledger.db")
    conn = open_db(db)
    account = AccountService(conn).create("Main", opening_balance_cents=100000)
    food = CategoryService(conn).create("Food")
    TransactionService(conn).add(
        account.id, "2026-01-10", -6000, payee="Shop", category_id=food.id
    )
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 10000, rollover=True)
    budgets.set_budget(food.id, "2026-02", 5000, rollover=True)
    before = budgets.status("2026-02")[0]
    conn.close()
    conn2 = open_db(db)
    after = BudgetService(conn2).status("2026-02")[0]
    assert after == before
    assert after["rollover_cents"] == 4000
    assert after["effective_limit_cents"] == 9000
    conn2.close()


def test_status_returns_rows_ordered_by_category_id():
    conn, account, cats, food = _setup()
    rent = cats.create("Rent")
    budgets = BudgetService(conn)
    budgets.set_budget(rent.id, "2026-01", 40000, rollover=True)
    budgets.set_budget(food.id, "2026-01", 10000, rollover=True)
    rows = budgets.status("2026-01")
    assert [r["category_id"] for r in rows] == [food.id, rent.id]


@pytest.mark.parametrize(
    "amounts,expected_spent",
    [
        ([-1000], 1000),
        ([-1000, 500], 1000),
        ([500], 0),
        ([-100, -200, -300], 600),
        ([-1000, -1000, 2000], 2000),
        ([-5, -10, -25, 100], 40),
    ],
)
def test_param_spent_cents_counts_only_negative_expenses(amounts, expected_spent):
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    for i, amount in enumerate(amounts):
        txs.add(
            account.id, f"2026-01-{i + 1:02d}", amount,
            payee="Counterparty", category_id=food.id,
        )
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 5000, rollover=True)
    row = budgets.status("2026-01")[0]
    assert row["spent_cents"] == expected_spent
    assert row["remaining_cents"] == 5000 - expected_spent
    assert row["over_budget"] is (expected_spent > 5000)


def test_spending_outside_month_and_category_ignored_in_rollover():
    conn, account, cats, food = _setup()
    rent = cats.create("Rent")
    txs = TransactionService(conn)
    txs.add(account.id, "2025-12-31", -9000, payee="Shop", category_id=food.id)
    txs.add(account.id, "2026-01-01", -1000, payee="Shop", category_id=food.id)
    txs.add(account.id, "2026-01-31", -2000, payee="Shop", category_id=food.id)
    txs.add(account.id, "2026-02-01", -8000, payee="Shop", category_id=food.id)
    txs.add(account.id, "2026-01-15", -3000, payee="Landlord", category_id=rent.id)
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 10000, rollover=True)
    budgets.set_budget(food.id, "2026-02", 5000, rollover=True)
    feb = budgets.status("2026-02")[0]
    # January spending is 3000 (1000 + 2000), so February carries 7000.
    assert feb["rollover_cents"] == 7000
    assert feb["effective_limit_cents"] == 12000
    assert feb["spent_cents"] == 8000
    assert feb["remaining_cents"] == 4000


def test_large_currency_integer_cents_precision():
    conn, account, cats, food = _setup()
    txs = TransactionService(conn)
    txs.add(account.id, "2026-01-10", -1234567, payee="Shop", category_id=food.id)
    budgets = BudgetService(conn)
    budgets.set_budget(food.id, "2026-01", 2000000, rollover=True)
    budgets.set_budget(food.id, "2026-02", 1500000, rollover=True)
    feb = budgets.status("2026-02")[0]
    carry = 2000000 - 1234567
    assert isinstance(feb["rollover_cents"], int)
    assert isinstance(feb["effective_limit_cents"], int)
    assert feb["rollover_cents"] == carry
    assert feb["effective_limit_cents"] == 1500000 + carry


def test_unsorted_budgets_and_transactions_still_roll_over():
    conn, account, cats, food = _setup()
    rent = cats.create("Rent")
    txs = TransactionService(conn)
    txs.add(account.id, "2026-02-20", -1000, payee="Shop", category_id=food.id)
    txs.add(account.id, "2026-01-25", -2500, payee="Landlord", category_id=rent.id)
    txs.add(account.id, "2026-01-05", -3000, payee="Shop", category_id=food.id)
    budgets = BudgetService(conn)
    budgets.set_budget(rent.id, "2026-03", 5000, rollover=True)
    budgets.set_budget(rent.id, "2026-01", 10000, rollover=True)
    budgets.set_budget(food.id, "2026-02", 4000, rollover=True)
    budgets.set_budget(rent.id, "2026-02", 6000, rollover=True)
    budgets.set_budget(food.id, "2026-01", 8000, rollover=True)
    mar = {r["category"]: r for r in budgets.status("2026-03")}
    assert mar["Rent"]["rollover_cents"] == 13500
    assert mar["Rent"]["effective_limit_cents"] == 18500
    feb_food = budgets.status("2026-02")[0]
    assert feb_food["rollover_cents"] == 5000
    assert feb_food["effective_limit_cents"] == 9000
    assert feb_food["spent_cents"] == 1000
    assert feb_food["remaining_cents"] == 8000
