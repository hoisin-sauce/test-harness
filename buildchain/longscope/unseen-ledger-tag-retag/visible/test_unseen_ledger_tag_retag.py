import pytest

from ledger.accounts import AccountService
from ledger.db import open_db
from ledger.transactions import TransactionService


def test_rename_tag_updates_matching_transactions():
    conn = open_db(":memory:")
    account = AccountService(conn).create("Main")
    txs = TransactionService(conn)
    a = txs.add(account.id, "2026-01-02", -500, payee="Cafe", tags=["Work", "urgent"])
    b = txs.add(account.id, "2026-01-03", -700, payee="Shop", tags=["work"])
    c = txs.add(account.id, "2026-01-04", -900, payee="Bus", tags=["home"])
    assert txs.rename_tag(" Work ", " Job ") == 2
    assert txs.get(a.id).tags == ("job", "urgent")
    assert txs.get(b.id).tags == ("job",)
    assert txs.get(c.id).tags == ("home",)
    assert txs.rename_tag("missing", "other") == 0
    with pytest.raises(ValueError):
        txs.rename_tag("  ", "x")
