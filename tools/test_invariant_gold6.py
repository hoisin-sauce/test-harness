"""Eighth gold white-box fixture: exact budget accounting and refusal semantics.

Self-contained (does not import the other gold modules).  Same standard: the
white-box tests must be `enforced` against the hand-written mutant set, with
mutation score 1.0 and target coverage reached.

Run: python -m pytest tools/test_invariant_gold6.py -q
"""

import json
from pathlib import Path

import invariant_tests as it

BUDGET_SRC = '''\
"""Deterministic token-budget counter with exact accounting semantics."""


class BudgetExceeded(Exception):
    """Raised when a charge would exceed the remaining budget."""


class Budget:
    def __init__(self, limit):
        self.limit = limit
        self.spent = 0

    def remaining(self):
        return self.limit - self.spent

    def charge(self, amount):
        if amount < 0:
            raise ValueError("charge amount must be non-negative")
        if amount > self.remaining():
            raise BudgetExceeded("charge exceeds remaining budget")
        self.spent += amount
        return self.remaining()

    def refund(self, amount):
        if amount < 0:
            raise ValueError("refund amount must be non-negative")
        if amount > self.spent:
            raise ValueError("refund exceeds spent")
        self.spent -= amount
        return self.spent
'''

BUDGET_INVARIANT = {
    "id": "G8",
    "statement": (
        "Budget(limit) stores limit and starts with spent == 0, so remaining() "
        "== limit - spent and is never negative; charge(amount) raises "
        "ValueError for amount < 0, raises BudgetExceeded for amount > "
        "remaining() while leaving spent and remaining unchanged, allows "
        "amount == 0 as a no-op returning the current remaining, allows the "
        "exact boundary amount == remaining(), and otherwise adds amount to "
        "spent and returns the new remaining; refund(amount) raises ValueError "
        "for amount < 0 and for amount > spent while leaving state unchanged, "
        "allows amount == 0 as a no-op, otherwise subtracts amount from spent "
        "and returns the new spent"
    ),
    "target": "budgetpkg.budget:Budget.charge",
    "covers": ["Budget", "BudgetExceeded", "remaining", "charge", "refund"],
}

BUDGET_CODE_A = '''\
from budgetpkg.budget import Budget, BudgetExceeded


def _raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    return False


def test_initial_state_and_zero_limit():
    b = Budget(0)
    assert b.limit == 0
    assert b.spent == 0
    assert b.remaining() == 0
    assert b.charge(0) == 0
    assert b.spent == 0
    assert b.remaining() == 0
    assert _raises(BudgetExceeded, lambda: b.charge(1))
    assert b.spent == 0
    assert b.remaining() == 0


def test_exact_fit_charge_is_allowed():
    b = Budget(10)
    assert b.charge(10) == 0
    assert b.spent == 10
    assert b.remaining() == 0


def test_charge_over_limit_refused_and_state_unchanged():
    b = Budget(10)
    assert b.charge(4) == 6
    assert _raises(BudgetExceeded, lambda: b.charge(7))
    assert b.spent == 4
    assert b.remaining() == 6
    assert b.charge(6) == 0
    assert b.spent == 10
    assert b.remaining() == 0


def test_zero_charge_is_noop():
    b = Budget(5)
    assert b.charge(5) == 0
    assert b.charge(0) == 0
    assert b.spent == 5
    assert b.remaining() == 0
    b2 = Budget(5)
    assert b2.charge(0) == 5
    assert b2.spent == 0
    assert b2.remaining() == 5


def test_negative_charge_rejected_without_change():
    b = Budget(5)
    assert b.charge(2) == 3
    assert _raises(ValueError, lambda: b.charge(-1))
    assert b.spent == 2
    assert b.remaining() == 3


def test_refund_basics_and_return_value():
    b = Budget(10)
    assert b.charge(9) == 1
    assert b.refund(2) == 7
    assert b.spent == 7
    assert b.remaining() == 3
    assert b.refund(7) == 0
    assert b.spent == 0
    assert b.remaining() == 10
    assert b.refund(0) == 0
    assert b.spent == 0


def test_refund_validation_and_refusal_state():
    b = Budget(10)
    assert _raises(ValueError, lambda: b.refund(1))
    assert b.spent == 0
    assert b.remaining() == 10
    assert b.charge(6) == 4
    assert _raises(ValueError, lambda: b.refund(-1))
    assert b.spent == 6
    assert b.remaining() == 4
    assert _raises(ValueError, lambda: b.refund(7))
    assert b.spent == 6
    assert b.remaining() == 4
    assert b.refund(6) == 0
    assert b.remaining() == 10


def test_repeated_charge_refund_cycles():
    b = Budget(10)
    for charge, refund in [(3, 0), (4, 1), (3, 3), (10, 10), (0, 0)]:
        before = b.spent
        expected_after_charge = before + charge
        assert b.charge(charge) == 10 - expected_after_charge
        assert b.remaining() == 10 - expected_after_charge
        assert b.spent == expected_after_charge
        assert b.refund(refund) == expected_after_charge - refund
        assert b.spent == expected_after_charge - refund
        assert b.remaining() == 10 - (expected_after_charge - refund)
'''

BUDGET_CODE_B = '''\
from budgetpkg.budget import Budget, BudgetExceeded

_SEQUENCES = [
    (0, [("charge", 0), ("charge", 1), ("refund", 0), ("refund", 1)]),
    (5, [("charge", 2), ("charge", 3), ("charge", 1), ("charge", 0),
         ("refund", 5), ("refund", 1), ("charge", 5), ("charge", 0)]),
    (10, [("charge", 9), ("charge", 2), ("refund", 2), ("refund", 8),
          ("refund", -1), ("charge", -3), ("charge", 7), ("refund", 0),
          ("charge", 3), ("charge", 1), ("refund", 7)]),
    (3, [("refund", 1), ("charge", -1), ("charge", 3), ("refund", 2),
         ("refund", -2), ("charge", 1), ("refund", 3), ("charge", 3),
         ("refund", 0), ("refund", 1)]),
]


def test_matrix_matches_reference():
    for limit, ops in _SEQUENCES:
        b = Budget(limit)
        ref_limit = limit
        ref_spent = 0
        assert b.limit == ref_limit
        assert b.spent == ref_spent
        assert b.remaining() == ref_limit - ref_spent
        for op, amount in ops:
            ref_err = None
            ref_result = None
            if op == "charge":
                if amount < 0:
                    ref_err = ValueError
                elif amount > ref_limit - ref_spent:
                    ref_err = BudgetExceeded
                else:
                    ref_spent += amount
                    ref_result = ref_limit - ref_spent
            else:
                if amount < 0:
                    ref_err = ValueError
                elif amount > ref_spent:
                    ref_err = ValueError
                else:
                    ref_spent -= amount
                    ref_result = ref_spent
            got_err = None
            got_result = None
            try:
                got_result = getattr(b, op)(amount)
            except Exception as exc:
                got_err = type(exc)
            assert got_err is ref_err, (limit, op, amount, got_err, ref_err)
            assert got_result == ref_result, (
                limit, op, amount, got_result, ref_result)
            assert b.spent == ref_spent, (limit, op, amount, b.spent, ref_spent)
            assert b.remaining() == ref_limit - ref_spent
            assert b.remaining() >= 0
'''

BUDGET_MUTATIONS = [
    {"description": "charge allows overspending beyond the limit",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        if amount > self.remaining():",
                "replace": "        if False:"}]},
    {"description": "exact-fit charge rejected (boundary off-by-one >=)",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        if amount > self.remaining():",
                "replace": "        if amount >= self.remaining():"}]},
    {"description": "charge deducts amount before raising BudgetExceeded on refusal",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "            raise BudgetExceeded(\"charge exceeds remaining budget\")",
                "replace": "            self.spent += amount\n"
                           "            raise BudgetExceeded(\"charge exceeds remaining budget\")"}]},
    {"description": "zero amount is rejected by charge (<= 0 validation)",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        if amount < 0:\n"
                        "            raise ValueError(\"charge amount must be non-negative\")",
                "replace": "        if amount <= 0:\n"
                           "            raise ValueError(\"charge amount must be non-negative\")"}]},
    {"description": "charge accepts negative amounts",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        if amount < 0:\n"
                        "            raise ValueError(\"charge amount must be non-negative\")",
                "replace": "        if False:\n"
                           "            raise ValueError(\"charge amount must be non-negative\")"}]},
    {"description": "refund ignores negativity and accepts negative amounts",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        if amount < 0:\n"
                        "            raise ValueError(\"refund amount must be non-negative\")",
                "replace": "        if False:\n"
                           "            raise ValueError(\"refund amount must be non-negative\")"}]},
    {"description": "refund allows exceeding spent",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        if amount > self.spent:",
                "replace": "        if False:"}]},
    {"description": "refund adds amount to spent instead of subtracting",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        self.spent -= amount",
                "replace": "        self.spent += amount"}]},
    {"description": "remaining is off-by-one (subtracts an extra 1)",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        return self.limit - self.spent",
                "replace": "        return self.limit - self.spent - 1"}]},
    {"description": "remaining ignores spent and always returns the limit",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        return self.limit - self.spent",
                "replace": "        return self.limit"}]},
    {"description": "remaining has inverted sign (negative when budget remains)",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        return self.limit - self.spent",
                "replace": "        return -(self.limit - self.spent)"}]},
    {"description": "limit is not stored (always zero)",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        self.limit = limit",
                "replace": "        self.limit = 0"}]},
    {"description": "charge returns None instead of the new remaining",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        return self.remaining()",
                "replace": "        return None"}]},
    {"description": "charge returns spent instead of remaining",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        return self.remaining()",
                "replace": "        return self.spent"}]},
    {"description": "refund returns remaining instead of spent",
     "edits": [{"path": "budgetpkg/budget.py",
                "find": "        self.spent -= amount\n        return self.spent",
                "replace": "        self.spent -= amount\n        return self.remaining()"}]},
]


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def test_gold_budget(tmp_path):
    ws = tmp_path / "budgetws"
    (ws / "budgetpkg").mkdir(parents=True)
    (ws / "budgetpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "budgetpkg" / "budget.py").write_text(BUDGET_SRC, encoding="utf-8")
    invs = it.normalize_invariants([BUDGET_INVARIANT])
    payload = {"tests": [
        {"name": "test_budget_white_box", "kind": "positive",
         "code": BUDGET_CODE_A},
        {"name": "test_budget_matrix", "kind": "property",
         "code": BUDGET_CODE_B},
    ], "mutations": BUDGET_MUTATIONS}
    gen = it.generate_tests(_chat(payload), invs, ws)
    r = it.validate_generated(gen, ws, coverage=True, min_valid_mutants=3)[0]
    assert r["verdict"] == "enforced", r
    assert r["mutation_score"] == 1.0, [
        m for m in r["mutations"] if not m["caught"]]
    assert r["valid_mutants"] >= 8
    assert all(m["applied"] for m in r["mutations"]), [
        m for m in r["mutations"] if not m["applied"]]
    assert r["coverage"]["target_reached"] is True
