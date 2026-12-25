"""Tenth gold white-box fixture: deterministic pagination over a sequence.

Self-contained (does not import the other gold modules).  Same standard: the
white-box tests must be `enforced` against the hand-written mutant set, with
mutation score 1.0 and target coverage reached.

Run: python -m pytest tools/test_invariant_gold8.py -q
"""
import json
from pathlib import Path

import invariant_tests as it

PAGE_SRC = '''\
"""Deterministic pagination over an immutable sequence."""


class PaginationError(ValueError):
    """Raised when cursor or limit is invalid."""


def paginate(items, *, cursor=0, limit=5):
    """Return one page of `items` as {"rows": [...], "next_cursor": ...}.

    Semantics:
    - `items` is any sequence (list, tuple, str, ...). It is never mutated.
      The returned rows are a new list in the same order as the slice.
    - `cursor` must be an int >= 0 and `limit` must be an int >= 1; bool is
      not accepted as an int for either argument. Any other value raises
      PaginationError (a ValueError subclass).
    - rows = list(items[cursor:cursor + limit]); order is stable.
    - next_cursor = cursor + len(rows) if cursor + len(rows) < len(items)
      else None. Thus cursor + len(rows) never exceeds len(items).
    - Walking pages from cursor=0 by following next_cursor until None yields
      every item exactly once, in original order.
    - Empty items or cursor >= len(items) gives rows == [] and
      next_cursor is None. A huge limit is valid and simply returns up to the
      end of the sequence.
    - Returning value is a dict with exactly the keys "rows" and
      "next_cursor".
    """
    if (isinstance(cursor, bool) or not isinstance(cursor, int)
            or cursor < 0):
        raise PaginationError("cursor must be an integer >= 0")
    if (isinstance(limit, bool) or not isinstance(limit, int)
            or limit < 1):
        raise PaginationError("limit must be an integer >= 1")
    rows = list(items[cursor:cursor + limit])
    end = cursor + len(rows)
    next_cursor = end if end < len(items) else None
    return {"rows": rows, "next_cursor": next_cursor}
'''

PAGE_INVARIANT = {
    "id": "G10",
    "statement": (
        "paginate(items, *, cursor=0, limit=5) accepts any sequence for items "
        "and never mutates it; cursor must be an int >= 0 and limit an int >= 1 "
        "with bool rejected for either argument, otherwise PaginationError (a "
        "ValueError subclass) is raised; rows is the new list "
        "list(items[cursor:cursor + limit]) preserving stable original order; "
        "next_cursor is cursor + len(rows) if cursor + len(rows) < len(items) "
        "else None, so cursor + len(rows) never exceeds len(items); walking "
        "pages from cursor=0 by following next_cursor until None yields every "
        "item exactly once in original order; empty items or cursor >= "
        "len(items) yields rows [] and next_cursor None; a huge limit is valid "
        "and returns up to the end; the return value is a dict with exactly "
        "keys rows and next_cursor"
    ),
    "target": "pagepkg.paginate:paginate",
    "covers": ["PaginationError", "paginate"],
}

PAGE_CODE_A = '''\
from pagepkg.paginate import PaginationError, paginate


def _raises_pagination_error(fn):
    try:
        fn()
    except PaginationError:
        return True
    except Exception:
        return False
    return False


def _walk(items, limit):
    out = []
    pages = []
    cursor = 0
    for _ in range(len(items) + 2):
        res = paginate(items, cursor=cursor, limit=limit)
        assert isinstance(res, dict), res
        assert set(res.keys()) == {"rows", "next_cursor"}, res
        rows = res["rows"]
        assert isinstance(rows, list), rows
        pages.append(rows)
        out.extend(rows)
        cursor = res["next_cursor"]
        if cursor is None:
            break
    else:
        raise AssertionError("pagination did not terminate")
    return out, pages


def test_walk_all_pages_concatenation_and_last_cursor_none():
    items = [10, 20, 30, 40, 50, 60, 70]
    out, pages = _walk(items, 3)
    assert out == items
    assert pages == [[10, 20, 30], [40, 50, 60], [70]]
    assert paginate(items, cursor=0, limit=3) == {
        "rows": [10, 20, 30], "next_cursor": 3}
    assert paginate(items, cursor=6, limit=3) == {
        "rows": [70], "next_cursor": None}
    assert paginate(("a", "b", "c"), cursor=0, limit=2) == {
        "rows": ["a", "b"], "next_cursor": 2}
    assert paginate(("a", "b", "c"), cursor=2, limit=2) == {
        "rows": ["c"], "next_cursor": None}
    out2, pages2 = _walk([1, 2, 3, 4, 5, 6], 1)
    assert out2 == [1, 2, 3, 4, 5, 6]
    assert pages2 == [[1], [2], [3], [4], [5], [6]]


def test_exact_fit_page_has_none_next_cursor():
    items = [1, 2, 3, 4, 5, 6]
    assert paginate(items, cursor=0, limit=3) == {
        "rows": [1, 2, 3], "next_cursor": 3}
    assert paginate(items, cursor=3, limit=3) == {
        "rows": [4, 5, 6], "next_cursor": None}
    assert paginate([1, 2, 3, 4, 5], cursor=0, limit=5) == {
        "rows": [1, 2, 3, 4, 5], "next_cursor": None}


def test_default_limit_is_five():
    items = list(range(12))
    assert paginate(items) == {
        "rows": [0, 1, 2, 3, 4], "next_cursor": 5}
    assert paginate(items, cursor=5) == {
        "rows": [5, 6, 7, 8, 9], "next_cursor": 10}
    assert paginate(items, cursor=10) == {
        "rows": [10, 11], "next_cursor": None}


def test_empty_and_cursor_at_or_beyond_len_and_huge_limit():
    assert paginate([]) == {"rows": [], "next_cursor": None}
    assert paginate([], cursor=0, limit=5) == {
        "rows": [], "next_cursor": None}
    assert paginate([], cursor=3, limit=5) == {
        "rows": [], "next_cursor": None}
    items = [1, 2, 3]
    assert paginate(items, cursor=3, limit=2) == {
        "rows": [], "next_cursor": None}
    assert paginate(items, cursor=4, limit=2) == {
        "rows": [], "next_cursor": None}
    assert paginate(items, cursor=100, limit=2) == {
        "rows": [], "next_cursor": None}
    assert paginate(items, cursor=0, limit=10 ** 9) == {
        "rows": [1, 2, 3], "next_cursor": None}
    assert paginate(items, cursor=1, limit=10 ** 9) == {
        "rows": [2, 3], "next_cursor": None}


def test_cursor_validation_and_exception_type():
    assert issubclass(PaginationError, ValueError)
    for bad in [-1, -3, -100, True, False, 1.0, "0", None]:
        assert _raises_pagination_error(
            lambda bad=bad: paginate([1, 2, 3], cursor=bad)), bad
    assert _raises_pagination_error(
        lambda: paginate([], cursor=-1))
    assert _raises_pagination_error(
        lambda: paginate([1], cursor=-1, limit=1))


def test_limit_validation():
    for bad in [0, -1, -10, True, False, 1.0, "2", None]:
        assert _raises_pagination_error(
            lambda bad=bad: paginate([1, 2, 3], limit=bad)), bad
    assert _raises_pagination_error(
        lambda: paginate([1, 2, 3], cursor=0, limit=0))


def test_items_not_mutated_and_rows_are_new_list():
    items = [1, 2, 3, 4, 5]
    snapshot = list(items)
    res = paginate(items, cursor=1, limit=2)
    assert res == {"rows": [2, 3], "next_cursor": 3}
    assert items == snapshot
    res["rows"].append(99)
    assert items == snapshot
    assert paginate(items, cursor=1, limit=2) == {
        "rows": [2, 3], "next_cursor": 3}
    assert paginate(tuple(items), cursor=1, limit=2) == {
        "rows": [2, 3], "next_cursor": 3}
'''

PAGE_CODE_B = '''\
from pagepkg.paginate import PaginationError, paginate


class _Invalid(Exception):
    pass


def _reference(items, cursor, limit):
    if type(cursor) is not int or cursor < 0:
        raise _Invalid
    if type(limit) is not int or limit < 1:
        raise _Invalid
    seq = tuple(items)
    rows = list(seq[cursor:cursor + limit])
    nxt = cursor + len(rows)
    return {"rows": rows, "next_cursor": nxt if nxt < len(seq) else None}


_SEQUENCES = [
    [],
    [7],
    [1, 2, 3],
    [1, 2, 3, 4, 5],
    [10, 20, 30, 40, 50, 60, 70],
    (1, 2, 3, 4),
    "abcdef",
]

_PARAMS = [
    (0, 1), (0, 2), (0, 5), (0, 100),
    (1, 1), (1, 2), (1, 5),
    (2, 2), (2, 3), (2, 10),
    (3, 1), (3, 4), (4, 2), (4, 4),
    (5, 2), (6, 3), (7, 1), (7, 5),
    (99, 5), (1000, 2),
]

_BAD_ARGS = [
    (-1, 2), (-5, 1), (0, 0), (0, -1), (2, -3),
    (True, 2), (False, 2), (0, True), (0, False),
    (1.0, 2), (0, 2.0), ("0", 2), (0, "2"),
    (None, 2), (0, None),
]


def test_matrix_matches_reference():
    for items in _SEQUENCES:
        for cursor, limit in _PARAMS:
            expected = _reference(items, cursor, limit)
            got = paginate(items, cursor=cursor, limit=limit)
            assert got == expected, (items, cursor, limit, got, expected)
            assert isinstance(got, dict), (items, cursor, limit, got)
            assert set(got.keys()) == {"rows", "next_cursor"}
            assert got["rows"] == expected["rows"]
            assert len(got["rows"]) <= limit
            assert len(got["rows"]) <= max(0, len(items) - cursor)
            if got["next_cursor"] is not None:
                assert got["next_cursor"] <= len(items)
                assert got["next_cursor"] == cursor + len(got["rows"])
                assert got["next_cursor"] < len(items)
                assert got["next_cursor"] > cursor


def test_matrix_invalid_arguments_raise_pagination_error():
    for cursor, limit in _BAD_ARGS:
        try:
            paginate([1, 2, 3], cursor=cursor, limit=limit)
        except PaginationError:
            continue
        except Exception as exc:
            raise AssertionError((cursor, limit, exc))
        raise AssertionError((cursor, limit))


def test_matrix_multipage_walks_match_reference():
    for items in _SEQUENCES:
        for limit in [1, 2, 3, 5, 10, 1000]:
            collected = []
            cursor = 0
            for _ in range(len(items) + 2):
                got = paginate(items, cursor=cursor, limit=limit)
                expected = _reference(items, cursor, limit)
                assert got == expected, (items, cursor, limit, got, expected)
                collected.extend(got["rows"])
                assert len(collected) <= len(items), (items, limit, collected)
                cursor = got["next_cursor"]
                if cursor is None:
                    break
            else:
                raise AssertionError(("pagination did not terminate", items, limit))
            assert collected == list(items), (items, limit, collected)
            if items:
                last = paginate(items, cursor=len(items) - 1, limit=limit)
                assert last == _reference(items, len(items) - 1, limit)
                assert last["next_cursor"] is None


def test_matrix_default_limit_five():
    for items in _SEQUENCES:
        expected = _reference(items, 0, 5)
        got = paginate(items)
        assert got == expected, (items, got, expected)
'''

PAGE_MUTATIONS = [
    {"description": "off-by-one slice uses items[cursor:limit] instead of cursor+limit",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "    rows = list(items[cursor:cursor + limit])",
                "replace": "    rows = list(items[cursor:limit])"}]},
    {"description": "includes one extra item at the end (slice limit + 1)",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "    rows = list(items[cursor:cursor + limit])",
                "replace": "    rows = list(items[cursor:cursor + limit + 1])"}]},
    {"description": "limit ignored, returns every remaining item",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "    rows = list(items[cursor:cursor + limit])",
                "replace": "    rows = list(items[cursor:])"}]},
    {"description": "next_cursor is always cursor + limit",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "    next_cursor = end if end < len(items) else None",
                "replace": "    next_cursor = cursor + limit"}]},
    {"description": "next_cursor is always None",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "    next_cursor = end if end < len(items) else None",
                "replace": "    next_cursor = None"}]},
    {"description": "next_cursor returns len(items) instead of None at the end",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "    next_cursor = end if end < len(items) else None",
                "replace": "    next_cursor = end if end < len(items) else len(items)"}]},
    {"description": "next_cursor off-by-one (end + 1 when more pages remain)",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "    next_cursor = end if end < len(items) else None",
                "replace": "    next_cursor = (end + 1) if end < len(items) else None"}]},
    {"description": "negative cursor is not rejected",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "    if (isinstance(cursor, bool) or not isinstance(cursor, int)\n"
                        "            or cursor < 0):",
                "replace": "    if (isinstance(cursor, bool) or not isinstance(cursor, int)):"}]},
    {"description": "limit below 1 is not rejected",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "    if (isinstance(limit, bool) or not isinstance(limit, int)\n"
                        "            or limit < 1):",
                "replace": "    if (isinstance(limit, bool) or not isinstance(limit, int)):"}]},
    {"description": "bool accepted as an int for cursor and limit",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "isinstance(cursor, bool) or not isinstance(cursor, int)",
                "replace": "not isinstance(cursor, int)"},
               {"path": "pagepkg/paginate.py",
                "find": "isinstance(limit, bool) or not isinstance(limit, int)",
                "replace": "not isinstance(limit, int)"}]},
    {"description": "rows mutated by pop before returning",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "    return {\"rows\": rows, \"next_cursor\": next_cursor}",
                "replace": "    rows.pop()\n"
                           "    return {\"rows\": rows, \"next_cursor\": next_cursor}"}]},
    {"description": "cursor at or beyond len wraps to the last item",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "    rows = list(items[cursor:cursor + limit])",
                "replace": "    start = cursor if cursor < len(items) else (len(items) - 1 if items else 0)\n"
                           "    rows = list(items[start:start + limit])"}]},
    {"description": "raises plain ValueError instead of PaginationError for bad cursor",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "        raise PaginationError(\"cursor must be an integer >= 0\")",
                "replace": "        raise ValueError(\"cursor must be an integer >= 0\")"}]},
    {"description": "PaginationError is no longer a ValueError subclass",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "class PaginationError(ValueError):",
                "replace": "class PaginationError(Exception):"}]},
    {"description": "returns tuple (rows, next_cursor) instead of dict",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "    return {\"rows\": rows, \"next_cursor\": next_cursor}",
                "replace": "    return (rows, next_cursor)"}]},
    {"description": "default limit is 10 instead of 5",
     "edits": [{"path": "pagepkg/paginate.py",
                "find": "def paginate(items, *, cursor=0, limit=5):",
                "replace": "def paginate(items, *, cursor=0, limit=10):"}]},
]


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def test_gold_paginate(tmp_path):
    ws = tmp_path / "pagews"
    (ws / "pagepkg").mkdir(parents=True)
    (ws / "pagepkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pagepkg" / "paginate.py").write_text(PAGE_SRC, encoding="utf-8")
    invs = it.normalize_invariants([PAGE_INVARIANT])
    payload = {"tests": [
        {"name": "test_paginate_white_box", "kind": "positive",
         "code": PAGE_CODE_A},
        {"name": "test_paginate_matrix", "kind": "property",
         "code": PAGE_CODE_B},
    ], "mutations": PAGE_MUTATIONS}
    gen = it.generate_tests(_chat(payload), invs, ws)
    r = it.validate_generated(gen, ws, coverage=True, min_valid_mutants=3)[0]
    assert r["verdict"] == "enforced", r
    assert r["mutation_score"] == 1.0, [
        m for m in r["mutations"] if not m["caught"]]
    assert r["valid_mutants"] >= 8
    assert all(m["applied"] for m in r["mutations"]), [
        m for m in r["mutations"] if not m["applied"]]
    assert all(m["valid"] and m["caught"] for m in r["mutations"]), [
        m for m in r["mutations"] if not (m["valid"] and m["caught"])]
    assert r["coverage"]["target_reached"] is True
