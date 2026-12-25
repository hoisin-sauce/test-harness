import pytest

from ledger.accounts import AccountService
from ledger.cli import main
from ledger.db import open_db
from ledger.reports import ReportService
from ledger.transactions import TransactionService


def test_rename_tag_dedupes_and_can_remove():
    conn = open_db(":memory:")
    account = AccountService(conn).create("Main")
    txs = TransactionService(conn)
    a = txs.add(account.id, "2026-01-02", -500, payee="Cafe", tags=["A", "b"])
    b = txs.add(account.id, "2026-01-03", -700, payee="Shop", tags=["a"])
    assert txs.rename_tag("A", "B") == 2
    assert txs.get(a.id).tags == ("b",)
    assert txs.get(b.id).tags == ("b",)
    assert txs.rename_tag("b", "") == 2
    assert txs.get(a.id).tags == ()
    assert txs.get(b.id).tags == ()
    assert txs.rename_tag("b", "c") == 0
    assert txs.rename_tag("B", "b") == 0


def test_cli_retag_persists_and_report_reflects_change(tmp_path, capsys):
    db = str(tmp_path / "ledger.db")
    assert main(["--db", db, "account", "add", "Main"]) == 0
    assert main(["--db", db, "tx", "add", "Main", "2026-01-05", "-12.50",
                 "--payee", "Cafe", "--tag", "work"]) == 0
    assert main(["--db", db, "tx", "retag", " Work ", "job"]) == 0
    out = capsys.readouterr().out
    assert "retagged 1 transactions" in out
    conn = open_db(db)
    txs = TransactionService(conn).list()
    assert txs[0].tags == ("job",)
    tags = ReportService(conn).tag_summary("2026-01")
    assert [row["tag"] for row in tags] == ["job"]
    conn.close()


def test_rename_tag_validation_and_missing_cases():
    conn = open_db(":memory:")
    account = AccountService(conn).create("Main")
    txs = TransactionService(conn)
    a = txs.add(account.id, "2026-01-02", -500, payee="Cafe",
                tags=["urgent", "work"])
    with pytest.raises(ValueError):
        txs.rename_tag("   ", "job")
    assert txs.rename_tag("missing", "job") == 0
    assert txs.rename_tag("WORK", "work") == 0
    assert txs.rename_tag(" Work ", " Job ") == 1
    assert txs.get(a.id).tags == ("job", "urgent")
    conn.close()


def test_cli_retag_no_match_reports_zero(tmp_path, capsys):
    db = str(tmp_path / "ledger.db")
    assert main(["--db", db, "account", "add", "Main"]) == 0
    assert main(["--db", db, "tx", "add", "Main", "2026-01-05", "-5.00",
                 "--payee", "Cafe", "--tag", "work"]) == 0
    capsys.readouterr()
    assert main(["--db", db, "tx", "retag", "missing", "job"]) == 0
    assert "retagged 0 transactions" in capsys.readouterr().out
    conn = open_db(db)
    assert TransactionService(conn).list()[0].tags == ("work",)
    conn.close()


def _tag_setup():
    conn = open_db(":memory:")
    account = AccountService(conn).create("Main")
    return conn, account, TransactionService(conn)


@pytest.mark.parametrize(
    "old,new,initial_tags,expected_tags",
    [
        ("work", "job", ["WORK"], ("job",)),
        (" Work ", " JOB ", ["work"], ("job",)),
        ("WORK", " job ", ["work", "urgent"], ("job", "urgent")),
        ("Urgent", " HOME ", ["urgent", "work"], ("home", "work")),
        ("a", "B", ["a", "c"], ("b", "c")),
        (" Tag ", " Next ", ["tag"], ("next",)),
        ("MIXED", " Mixed2 ", ["mixed", "other"], ("mixed2", "other")),
        ("  Old  ", "   NEW   ", ["old"], ("new",)),
    ],
)
def test_param_rename_tag_normalises_both_names(old, new, initial_tags, expected_tags):
    conn, account, txs = _tag_setup()
    tx = txs.add(account.id, "2026-01-02", -500, payee="Cafe", tags=initial_tags)
    assert txs.rename_tag(old, new) == 1
    assert txs.get(tx.id).tags == expected_tags
    conn.close()


@pytest.mark.parametrize("blank_old", ["", "   ", "\t", "\n", " \t\n "])
def test_param_rename_tag_blank_old_raises(blank_old):
    conn, account, txs = _tag_setup()
    tx = txs.add(account.id, "2026-01-02", -500, payee="Cafe", tags=["work"])
    with pytest.raises(ValueError):
        txs.rename_tag(blank_old, "job")
    assert txs.get(tx.id).tags == ("work",)
    conn.close()


@pytest.mark.parametrize(
    "initial_tags,old,new,expected_tags",
    [
        (["work"], "work", "", ()),
        (["work", "urgent"], "WORK", "   ", ("urgent",)),
        (["a", "b", "c"], "b", "\t", ("a", "c")),
        (["a", "b", "c"], "a", "\n", ("b", "c")),
        (["a"], "a", " \t ", ()),
        (["b", "a"], "B", "  ", ("a",)),
        (["z", "m", "a"], "m", "\r\n", ("a", "z")),
        (["x", "y"], " x ", "", ("y",)),
        (["x", "y"], "y", "   ", ("x",)),
        (["a", "b", "c", "d"], "c", "", ("a", "b", "d")),
    ],
)
def test_param_rename_tag_blank_new_removes_tag(initial_tags, old, new, expected_tags):
    conn, account, txs = _tag_setup()
    tx = txs.add(account.id, "2026-01-02", -500, payee="Cafe", tags=initial_tags)
    assert txs.rename_tag(old, new) == 1
    assert txs.get(tx.id).tags == expected_tags
    conn.close()


@pytest.mark.parametrize(
    "old,new,initial_tags,expected_tags",
    [
        ("work", "work", ["work", "urgent"], ("urgent", "work")),
        (" Work ", "work", ["work"], ("work",)),
        ("WORK", " work ", ["work", "other"], ("other", "work")),
        ("job", "JOB", ["job"], ("job",)),
        (" tag ", "TAG", ["tag", "x"], ("tag", "x")),
        ("a", "A", ["a", "b", "c"], ("a", "b", "c")),
    ],
)
def test_param_rename_tag_same_after_normalisation_returns_zero(
    old, new, initial_tags, expected_tags
):
    conn, account, txs = _tag_setup()
    tx = txs.add(account.id, "2026-01-02", -500, payee="Cafe", tags=initial_tags)
    before = txs.get(tx.id)
    assert txs.rename_tag(old, new) == 0
    after = txs.get(tx.id)
    assert after.tags == expected_tags
    assert after == before
    conn.close()


@pytest.mark.parametrize(
    "initial_tags,old",
    [
        ((), "work"),
        (("home",), "work"),
        (("work",), "jobs"),
        (("a", "b"), "c"),
        (("a", "b"), "d"),
        (("urgent", "work"), "urgent2"),
        (("home",), "home2"),
        (("x",), "y"),
        (("x", "y"), "z"),
        (("a",), "a2"),
    ],
)
def test_param_rename_tag_missing_tag_returns_zero(initial_tags, old):
    conn, account, txs = _tag_setup()
    tx = txs.add(account.id, "2026-01-02", -500, payee="Cafe", tags=initial_tags)
    before = txs.get(tx.id)
    assert txs.rename_tag(old, "newtag") == 0
    after = txs.get(tx.id)
    assert after.tags == initial_tags
    assert after == before
    conn.close()


@pytest.mark.parametrize(
    "initial_tags,old,new,expected_tags",
    [
        (["a", "b"], "a", "b", ("b",)),
        (["b", "a"], "b", "a", ("a",)),
        (["a", "b", "c"], "b", "c", ("a", "c")),
        (["a", "b", "c"], "a", "c", ("b", "c")),
        (["x", "y"], "x", "z", ("y", "z")),
        (["z", "a"], "z", "m", ("a", "m")),
        (["a", "b"], "a", "c", ("b", "c")),
        (["one", "two", "three"], "two", "one", ("one", "three")),
        (["one", "two", "three"], "three", "two", ("one", "two")),
        (["b", "d"], "b", "d", ("d",)),
        (["m", "n", "o"], "n", "o", ("m", "o")),
        (["alpha", "beta"], "alpha", "gamma", ("beta", "gamma")),
    ],
)
def test_param_rename_tag_dedupes_and_sorts_tuples(
    initial_tags, old, new, expected_tags
):
    conn, account, txs = _tag_setup()
    tx = txs.add(account.id, "2026-01-02", -500, payee="Cafe", tags=initial_tags)
    assert txs.rename_tag(old, new) == 1
    assert txs.get(tx.id).tags == expected_tags
    assert list(txs.get(tx.id).tags) == sorted(txs.get(tx.id).tags)
    conn.close()


@pytest.mark.parametrize(
    "tag_lists,old,new,expected_count,expected_final",
    [
        (
            [["work"], ["work"], ["home"]],
            "work", "job", 2,
            [("job",), ("job",), ("home",)],
        ),
        (
            [["work"], ["home"], ["WORK", "urgent"]],
            " Work ", "job", 2,
            [("job",), ("home",), ("job", "urgent")],
        ),
        (
            [["a", "b"], ["a"], ["b"], []],
            "a", "b", 2,
            [("b",), ("b",), ("b",), ()],
        ),
        (
            [["x"], ["y"], ["x", "y"], ["z"]],
            "x", "z", 2,
            [("z",), ("y",), ("y", "z"), ("z",)],
        ),
        (
            [["a"], ["a"], ["a"]],
            "a", "", 3,
            [(), (), ()],
        ),
        (
            [["a", "b"], ["b"], ["c"]],
            "a", "", 1,
            [("b",), ("b",), ("c",)],
        ),
        (
            [["old"], ["older"]],
            "old", "new", 1,
            [("new",), ("older",)],
        ),
        (
            [["tag"], ["TAG"], [" Tag "]],
            "tag", "x", 3,
            [("x",), ("x",), ("x",)],
        ),
        (
            [["a", "z"], ["z"], ["a"]],
            "z", "a", 2,
            [("a",), ("a",), ("a",)],
        ),
        (
            [["m"], ["n"], ["m", "n"], []],
            "n", "m", 2,
            [("m",), ("m",), ("m",), ()],
        ),
    ],
)
def test_param_rename_tag_counts_and_updates_matching_transactions(
    tag_lists, old, new, expected_count, expected_final
):
    conn, account, txs = _tag_setup()
    ids = []
    for i, tags in enumerate(tag_lists):
        tx = txs.add(
            account.id, f"2026-01-{i + 1:02d}", -500,
            payee=f"Payee{i + 1}", tags=tags,
        )
        ids.append(tx.id)
    assert txs.rename_tag(old, new) == expected_count
    assert [txs.get(tx_id).tags for tx_id in ids] == expected_final
    conn.close()


@pytest.mark.parametrize(
    "old,new",
    [
        ("missing", "job"),
        ("work", "WORK"),
        (" work ", " WORK "),
    ],
)
def test_param_rename_tag_noop_leaves_transactions_unchanged(old, new):
    conn, account, txs = _tag_setup()
    from ledger.categories import CategoryService

    category = CategoryService(conn).create("Food")
    tx = txs.add(
        account.id, "2026-01-02", -500, payee="Cafe",
        description="Lunch", category_id=category.id,
        tags=["work", "urgent"], cleared=False,
    )
    before_list = txs.list()
    before_tx = txs.get(tx.id)
    assert txs.rename_tag(old, new) == 0
    assert txs.list() == before_list
    assert txs.get(tx.id) == before_tx
    conn.close()


def test_rename_tag_preserves_other_transaction_fields():
    conn, account, txs = _tag_setup()
    from ledger.categories import CategoryService

    category = CategoryService(conn).create("Food")
    tx = txs.add(
        account.id, "2026-01-02", -500, payee="Cafe",
        description="Lunch", category_id=category.id,
        tags=["work", "urgent"], cleared=False,
    )
    assert txs.rename_tag("work", "job") == 1
    after = txs.get(tx.id)
    assert after.id == tx.id
    assert after.account_id == account.id
    assert str(after.date) == "2026-01-02"
    assert after.amount_cents == -500
    assert after.payee == "Cafe"
    assert after.description == "Lunch"
    assert after.category_id == category.id
    assert after.tags == ("job", "urgent")
    assert after.cleared is False
    conn.close()


@pytest.mark.parametrize(
    "steps,initial_tags,expected_counts,final_tags",
    [
        ([("a", "b"), ("b", "c")], ["a"], [1, 1], ("c",)),
        ([("a", "b"), ("b", "c")], ["a", "x"], [1, 1], ("c", "x")),
        ([("a", "b"), ("b", "")], ["a", "b"], [1, 1], ()),
        ([("a", "b"), ("b", "c")], ["c", "a"], [1, 1], ("c",)),
        ([(" Work ", "job"), ("JOB", "done")], ["work", "other"], [1, 1], ("done", "other")),
    ],
)
def test_param_sequential_rename_tag_steps(steps, initial_tags, expected_counts, final_tags):
    conn, account, txs = _tag_setup()
    tx = txs.add(account.id, "2026-01-02", -500, payee="Cafe", tags=initial_tags)
    counts = [txs.rename_tag(old, new) for old, new in steps]
    assert counts == expected_counts
    assert txs.get(tx.id).tags == final_tags
    conn.close()


@pytest.mark.parametrize(
    "initial_tags,old,new,expected_tags",
    [
        (["work"], "work", "job", ("job",)),
        (["work", "home"], "WORK", " JOB ", ("home", "job")),
        (["work", "job"], "work", "job", ("job",)),
        (["a"], "a", "b", ("b",)),
    ],
)
def test_param_rename_tag_list_filter_uses_new_tag(
    initial_tags, old, new, expected_tags
):
    conn, account, txs = _tag_setup()
    tx = txs.add(account.id, "2026-01-02", -500, payee="Cafe", tags=initial_tags)
    assert txs.rename_tag(old, new) == 1
    assert list(txs.list(tag=old)) == []
    assert [t.id for t in txs.list(tag=new)] == [tx.id]
    assert txs.get(tx.id).tags == expected_tags
    conn.close()


def test_rename_tag_applies_across_accounts():
    conn = open_db(":memory:")
    accounts = AccountService(conn)
    main = accounts.create("Main")
    savings = accounts.create("Savings")
    txs = TransactionService(conn)
    a = txs.add(main.id, "2026-01-02", -500, payee="Cafe", tags=["work"])
    b = txs.add(savings.id, "2026-01-03", 500, payee="Refund", tags=["work"])
    assert txs.rename_tag("work", "job") == 2
    assert txs.get(a.id).tags == ("job",)
    assert txs.get(b.id).tags == ("job",)
    assert len(txs.list(tag="job")) == 2
    assert txs.list(tag="work") == []
    conn.close()


def test_rename_tag_persists_across_db_reopen(tmp_path):
    db = str(tmp_path / "ledger.db")
    conn = open_db(db)
    account = AccountService(conn).create("Main")
    txs = TransactionService(conn)
    tx = txs.add(account.id, "2026-01-02", -500, payee="Cafe", tags=["work", "urgent"])
    assert TransactionService(conn).rename_tag("work", "job") == 1
    conn.close()
    conn2 = open_db(db)
    txs2 = TransactionService(conn2)
    assert txs2.get(tx.id).tags == ("job", "urgent")
    assert [t.id for t in txs2.list(tag="job")] == [tx.id]
    assert txs2.list(tag="work") == []
    conn2.close()


@pytest.mark.parametrize(
    "initial_tags,old,new,expected_tags",
    [
        (["work", "urgent"], "work", "job", ("job", "urgent")),
        (["work", "urgent"], "urgent", "", ("work",)),
        (["a", "b"], "a", "b", ("b",)),
    ],
)
def test_param_rename_tag_visible_through_new_service_and_repository(
    initial_tags, old, new, expected_tags
):
    conn, account, txs = _tag_setup()
    tx = txs.add(account.id, "2026-01-02", -500, payee="Cafe", tags=initial_tags)
    assert txs.rename_tag(old, new) == 1
    assert txs.transactions.get(tx.id).tags == expected_tags
    fresh = TransactionService(conn)
    assert fresh.get(tx.id).tags == expected_tags
    conn.close()


def test_rename_tag_updates_report_tag_summary():
    conn, account, txs = _tag_setup()
    txs.add(account.id, "2026-01-05", -500, payee="Cafe", tags=["work"])
    txs.add(account.id, "2026-01-06", -700, payee="Shop", tags=["work", "home"])
    assert txs.rename_tag("work", "job") == 2
    rows = ReportService(conn).tag_summary("2026-01")
    by_tag = {r["tag"]: r for r in rows}
    assert set(by_tag) == {"job", "home"}
    assert by_tag["job"]["count"] == 2
    assert by_tag["job"]["total_cents"] == -1200
    assert by_tag["home"]["count"] == 1
    conn.close()


@pytest.mark.parametrize(
    "seed_txs,old,new,expected_out,expected_tags",
    [
        (
            [("2026-01-05", "-12.50", "Cafe", ["work"])],
            " Work ", "job", "retagged 1 transactions", [("job",)],
        ),
        (
            [("2026-01-05", "-10.00", "Cafe", ["work"]),
             ("2026-01-06", "-20.00", "Shop", ["WORK"])],
            "work", "job", "retagged 2 transactions", [("job",), ("job",)],
        ),
        (
            [("2026-01-05", "-10.00", "Cafe", ["work"]),
             ("2026-01-06", "-20.00", "Shop", ["home"])],
            "work", "job", "retagged 1 transactions", [("job",), ("home",)],
        ),
        (
            [("2026-01-05", "-10.00", "Cafe", ["work", "urgent"])],
            "work", "", "retagged 1 transactions", [("urgent",)],
        ),
        (
            [("2026-01-05", "-10.00", "Cafe", ["work"])],
            "missing", "job", "retagged 0 transactions", [("work",)],
        ),
        (
            [("2026-01-05", "-10.00", "Cafe", ["work", "job"])],
            "work", "job", "retagged 1 transactions", [("job",)],
        ),
        (
            [("2026-01-05", "-10.00", "Cafe", ["a", "b", "c"])],
            "B", "", "retagged 1 transactions", [("a", "c")],
        ),
        (
            [("2026-01-05", "-10.00", "Cafe", ["WORK"])],
            "work", "WORK", "retagged 0 transactions", [("work",)],
        ),
        (
            [("2026-01-05", "-10.00", "Cafe", ["urgent", "work"])],
            "urgent", "job", "retagged 1 transactions", [("job", "work")],
        ),
        (
            [("2026-01-05", "-10.00", "Cafe", [])],
            "a", "b", "retagged 0 transactions", [()],
        ),
        (
            [("2026-01-05", "-10.00", "Cafe", ["x", "y"])],
            "x", "z", "retagged 1 transactions", [("y", "z")],
        ),
        (
            [("2026-01-05", "-10.00", "Cafe", ["x"]),
             ("2026-01-06", "-20.00", "Shop", ["x", "z"])],
            "x", "z", "retagged 2 transactions", [("z",), ("z",)],
        ),
    ],
)
def test_param_cli_retag_outputs_and_persists(
    tmp_path, capsys, seed_txs, old, new, expected_out, expected_tags
):
    db = str(tmp_path / "ledger.db")
    assert main(["--db", db, "account", "add", "Main"]) == 0
    for date, amount, payee, tags in seed_txs:
        argv = ["--db", db, "tx", "add", "Main", date, amount, "--payee", payee]
        for tag in tags:
            argv += ["--tag", tag]
        assert main(argv) == 0
    capsys.readouterr()
    assert main(["--db", db, "tx", "retag", old, new]) == 0
    out = capsys.readouterr().out
    assert out.strip() == expected_out
    conn = open_db(db)
    txs = TransactionService(conn).list()
    assert [tx.tags for tx in txs] == expected_tags
    conn.close()


@pytest.mark.parametrize("blank_old", ["", "   ", "\t", "\n"])
def test_param_cli_retag_blank_old_returns_error(tmp_path, capsys, blank_old):
    db = str(tmp_path / "ledger.db")
    assert main(["--db", db, "account", "add", "Main"]) == 0
    assert main(["--db", db, "tx", "add", "Main", "2026-01-05", "-5.00",
                 "--payee", "Cafe", "--tag", "work"]) == 0
    capsys.readouterr()
    assert main(["--db", db, "tx", "retag", blank_old, "job"]) == 1
    captured = capsys.readouterr()
    assert captured.err.strip() != ""
    assert "error" in captured.err.lower()
    conn = open_db(db)
    assert TransactionService(conn).list()[0].tags == ("work",)
    conn.close()


@pytest.mark.parametrize(
    "retag_args",
    [
        ["retag", "work"],
        ["retag"],
    ],
)
def test_param_cli_retag_missing_arguments_exits_parser_error(tmp_path, capsys, retag_args):
    db = str(tmp_path / "ledger.db")
    with pytest.raises(SystemExit) as excinfo:
        main(["--db", db, "tx"] + retag_args)
    assert excinfo.value.code == 2
    assert capsys.readouterr().err.strip() != ""


@pytest.mark.parametrize(
    "seed_txs,steps,expected_outputs,expected_tags",
    [
        (
            [("2026-01-05", "-10.00", "Cafe", ["a", "b"])],
            [("a", "b"), ("b", "c")],
            ["retagged 1 transactions", "retagged 1 transactions"],
            [("c",)],
        ),
        (
            [("2026-01-05", "-10.00", "Cafe", ["x", "y"])],
            [("x", "z"), ("z", "")],
            ["retagged 1 transactions", "retagged 1 transactions"],
            [("y",)],
        ),
    ],
)
def test_param_cli_retag_multiple_sequential_calls(
    tmp_path, capsys, seed_txs, steps, expected_outputs, expected_tags
):
    db = str(tmp_path / "ledger.db")
    assert main(["--db", db, "account", "add", "Main"]) == 0
    for date, amount, payee, tags in seed_txs:
        argv = ["--db", db, "tx", "add", "Main", date, amount, "--payee", payee]
        for tag in tags:
            argv += ["--tag", tag]
        assert main(argv) == 0
    capsys.readouterr()
    outputs = []
    for old, new in steps:
        assert main(["--db", db, "tx", "retag", old, new]) == 0
        outputs.append(capsys.readouterr().out.strip())
    assert outputs == expected_outputs
    conn = open_db(db)
    assert [tx.tags for tx in TransactionService(conn).list()] == expected_tags
    conn.close()
