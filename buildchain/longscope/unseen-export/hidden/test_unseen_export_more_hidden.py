"""Additional hidden coverage for unseen-export (appended via a new file)."""
import json

import pytest


SINGLE_NOTE_CASES = [
    ("Simple", "Body text", (), False),
    ("Pinned", "Pinned body", ("work",), True),
    ("Blank body", "", (), False),
    ("   Trimmed Title  ", "trimmed", (), False),
    ("   ", "body", (), False),
    ("Unicode \u00e9\u00e9", "caf\u00e9 \u2603", ("caf\u00e9",), False),
    ("Line one\nLine two", "body\nline2\n", (), False),
    ('Quotes "and" \'single\'', 'body with "quotes" and \\slash', (), False),
    ("Markdown", "# heading\n- item\n**bold**", (), False),
    ("Multi Tags", "tags", ("zeta", "alpha", "beta"), False),
    ("Spacey Tags", "tags", (" work ", "home"), False),
    ("Number", "123", (), False),
    ("Tab\tTitle", "body\tval", (), False),
    ("Trailing spaces   ", "trailing body   ", ("a",), False),
    ("Long", "x" * 200, (), True),
    ("Pinned tags", "body", ("one", "two"), True),
    ("Extra newlines", "\n\nlead and trail\n\n", (), False),
    ("Empty-ish", " ", (), False),
    ("Tag with unicode", "body", ("\u00fcber", "tag-1"), False),
    ("Pinned blank", "", ("done",), True),
]


@pytest.mark.parametrize("title,body,tags,pinned", SINGLE_NOTE_CASES)
def test_single_note_markdown_and_json_exact(title, body, tags, pinned):
    from notes import NoteStore
    import notes

    store = NoteStore()
    note = store.add(title, body, tags=tags, pinned=pinned)
    expected_title = title.strip()
    expected_tags = [str(t) for t in tags if str(t).strip()]
    assert notes.to_markdown(store) == f"# {expected_title}\n\n{body}\n"
    rows = json.loads(notes.to_json(store))
    assert rows == [{
        "id": note.id,
        "title": expected_title,
        "body": body,
        "tags": expected_tags,
        "pinned": pinned,
    }]


MULTI_NOTE_CASES = [
    ([("Solo", "b", (), False)], ["Solo"]),
    ([("A", "a", (), False), ("B", "b", (), False)], ["A", "B"]),
    ([("A", "a", (), False), ("B", "b", (), True)], ["B", "A"]),
    ([("A", "a", (), True), ("B", "b", (), False)], ["A", "B"]),
    ([("A", "a", (), True), ("B", "b", (), True)], ["A", "B"]),
    ([("A", "a", (), False), ("B", "b", (), True), ("C", "c", (), False)],
     ["B", "A", "C"]),
    ([("A", "a", (), True), ("B", "b", (), False), ("C", "c", (), True)],
     ["A", "C", "B"]),
    ([("A", "a", (), True), ("B", "b", (), True), ("C", "c", (), True)],
     ["A", "B", "C"]),
    ([("A", "a", ("x",), False), ("B", "b", ("y",), False),
      ("C", "c", ("x", "y"), False)], ["A", "B", "C"]),
    ([("A", "a", ("x",), False), ("B", "b", ("x",), True),
      ("C", "c", ("x",), False)], ["B", "A", "C"]),
    ([("First", "1", (), True), ("Second", "2", (), False),
      ("Third", "3", (), False), ("Fourth", "4", (), True)],
     ["First", "Fourth", "Second", "Third"]),
    ([("Only Pinned", "p", (), True)], ["Only Pinned"]),
    ([("A", "x\ny", (), False), ("B", "z", (), False)], ["A", "B"]),
    ([("", "blank", (), False), ("B", "b", (), False)], ["", "B"]),
]


@pytest.mark.parametrize("specs,expected_titles", MULTI_NOTE_CASES)
def test_multiple_notes_order_and_markdown_separators(specs, expected_titles):
    import notes
    from notes import NoteStore

    store = NoteStore()
    info = {}
    for title, body, tags, pinned in specs:
        note = store.add(title, body, tags=tags, pinned=pinned)
        info[note.title] = (note, body)

    expected_md = "\n".join(
        f"# {t}\n\n{info[t][1]}\n" for t in expected_titles)
    assert notes.to_markdown(store) == expected_md

    rows = json.loads(notes.to_json(store))
    assert [r["title"] for r in rows] == expected_titles
    assert [r["id"] for r in rows] == [info[t][0].id for t in expected_titles]


def _filter_store():
    from notes import NoteStore

    store = NoteStore()
    store.add("Pinned Work", "pw", tags=("work",), pinned=True)       # 1
    store.add("Work One", "w1", tags=("work",))                       # 2
    store.add("Home One", "h1", tags=("home",))                       # 3
    store.add("Both", "wh", tags=("work", "home"))                    # 4
    store.add("Pinned Home", "ph", tags=("home",), pinned=True)       # 5
    store.add("No Tags", "none")                                      # 6
    store.add("Case Tag", "Case", tags=("Work",))                     # 7
    store.add("Spaced", "sp", tags=(" work ",))                       # 8
    store.add("Urgent Work", "uw", tags=("work", "urgent"))           # 9
    return store


ALL_TITLES = [
    "Pinned Work", "Pinned Home", "Work One", "Home One", "Both",
    "No Tags", "Case Tag", "Spaced", "Urgent Work",
]

TAG_FILTER_CASES = [
    (None, ALL_TITLES),
    ("work", ["Pinned Work", "Work One", "Both", "Urgent Work"]),
    ("home", ["Pinned Home", "Home One", "Both"]),
    ("Work", ["Case Tag"]),
    (" work ", ["Spaced"]),
    ("missing", []),
    ("", []),
    ("   ", []),
    ("work ", []),
    ("WORK", []),
    ("urgent", ["Urgent Work"]),
    ("urgent ", []),
    ("both", []),
    ("no", []),
    ("Case Tag", []),
    ("home", ["Pinned Home", "Home One", "Both"]),
]


@pytest.mark.parametrize("tag,expected_titles", TAG_FILTER_CASES)
def test_tag_filtering_markdown_and_json_order(tag, expected_titles):
    import notes

    store = _filter_store()
    notes_by_title = {n.title: n for n in store.list()}
    expected_md = "\n".join(
        f"# {t}\n\n{notes_by_title[t].body}\n" for t in expected_titles)
    assert notes.to_markdown(store, tag=tag) == expected_md

    rows = json.loads(notes.to_json(store, tag=tag))
    assert [r["title"] for r in rows] == expected_titles
    assert [r["id"] for r in rows] == [
        notes_by_title[t].id for t in expected_titles]


JSON_DETERMINISM_CASES = [
    [],
    [("One", "body", (), False)],
    [("One", "body", ("a", "b"), True), ("Two", "body2", ("b",), False)],
    [("Pinned", "p", (), True), ("Plain", "q", (), False)],
    [("Unicode \u00e9", "\u2603", ("tag",), False)],
    [("Blank", "", (), False), ("   ", "  ", (), True)],
]


@pytest.mark.parametrize("specs", JSON_DETERMINISM_CASES)
def test_to_json_is_valid_deterministic_and_parses_to_list(specs):
    import notes
    from notes import NoteStore

    store = NoteStore()
    for title, body, tags, pinned in specs:
        store.add(title, body, tags=tags, pinned=pinned)
    first = notes.to_json(store)
    second = notes.to_json(store)
    assert isinstance(first, str)
    assert first == second
    parsed = json.loads(first)
    assert isinstance(parsed, list)
    assert parsed == json.loads(second)
    assert len(parsed) == len(specs)


JSON_ROW_TYPE_CASES = [
    ("A", "body", (), False),
    ("B", "body", ("work",), True),
    ("C", "", ("x", "y"), True),
    ("D", "multi\nline", (), False),
    ("E", "unicode \u00e9", ("caf\u00e9",), False),
    ("F", "x" * 50, (" work ",), True),
]


@pytest.mark.parametrize("title,body,tags,pinned", JSON_ROW_TYPE_CASES)
def test_to_json_row_schema_and_types(title, body, tags, pinned):
    import notes
    from notes import NoteStore

    store = NoteStore()
    note = store.add(title, body, tags=tags, pinned=pinned)
    (row,) = json.loads(notes.to_json(store))
    assert set(row) == {"id", "title", "body", "tags", "pinned"}
    assert type(row["id"]) is int and row["id"] == note.id
    assert type(row["title"]) is str
    assert type(row["body"]) is str
    assert type(row["tags"]) is list
    assert all(type(t) is str for t in row["tags"])
    assert type(row["pinned"]) is bool
    assert row["pinned"] is pinned


JSON_FILTER_ROW_CASES = [
    ("work", {"Pinned Work", "Work One", "Both", "Urgent Work"}),
    ("home", {"Pinned Home", "Home One", "Both"}),
    ("Work", {"Case Tag"}),
    ("nope", set()),
]


@pytest.mark.parametrize("tag,expected_titles", JSON_FILTER_ROW_CASES)
def test_to_json_filtered_rows_match_notes(tag, expected_titles):
    import notes

    store = _filter_store()
    rows = json.loads(notes.to_json(store, tag=tag))
    assert {r["title"] for r in rows} == expected_titles
    for row in rows:
        note = store.get(row["id"])
        assert note is not None
        assert row == {
            "id": note.id,
            "title": note.title,
            "body": note.body,
            "tags": list(note.tags),
            "pinned": note.pinned,
        }


MARKDOWN_WHITESPACE_CASES = [
    ([("T", "line\n", (), False)], "# T\n\nline\n\n"),
    ([("T", "\nline", (), False)], "# T\n\n\nline\n"),
    ([("T", "p1\n\np2", (), False)], "# T\n\np1\n\np2\n"),
    ([("T", "", (), False)], "# T\n\n\n"),
    ([("A", "a", (), False), ("B", "b", (), False)],
     "# A\n\na\n\n# B\n\nb\n"),
    ([("A", "a", (), False), ("B", "b", (), False), ("C", "c", (), False)],
     "# A\n\na\n\n# B\n\nb\n\n# C\n\nc\n"),
    ([("T", "body   ", (), False)], "# T\n\nbody   \n"),
    ([("T   ", "body", (), False)], "# T\n\nbody\n"),
    ([("# Hashtag", "body", (), False)], "# # Hashtag\n\nbody\n"),
    ([("Caf\u00e9", "na\u00efve \u2603", (), False)],
     "# Caf\u00e9\n\nna\u00efve \u2603\n"),
    ([("T", "\n\n", (), False)], "# T\n\n\n\n\n"),
    ([("A", "a", ("x",), False), ("B", "b", ("y",), False)],
     "# A\n\na\n\n# B\n\nb\n"),
]


@pytest.mark.parametrize("specs,expected", MARKDOWN_WHITESPACE_CASES)
def test_markdown_exact_newlines_and_unicode(specs, expected):
    import notes
    from notes import NoteStore

    store = NoteStore()
    for title, body, tags, pinned in specs:
        store.add(title, body, tags=tags, pinned=pinned)
    assert notes.to_markdown(store) == expected


def test_package_has_callable_to_markdown():
    import notes
    from notes import NoteStore

    assert callable(notes.to_markdown)
    assert isinstance(notes.to_markdown(NoteStore()), str)


def test_package_has_callable_to_json():
    import notes
    from notes import NoteStore

    assert callable(notes.to_json)
    assert isinstance(notes.to_json(NoteStore()), str)


def test_package_reexports_exact_markdown_object():
    import notes
    import notes.export as export_mod

    assert notes.to_markdown is export_mod.to_markdown


def test_package_reexports_exact_json_object():
    import notes
    import notes.export as export_mod

    assert notes.to_json is export_mod.to_json


def test_package_all_lists_both_export_helpers():
    import notes

    assert "to_markdown" in notes.__all__
    assert "to_json" in notes.__all__


def test_star_import_exposes_both_export_helpers():
    ns = {}
    exec("from notes import *", ns)
    assert callable(ns["to_markdown"])
    assert callable(ns["to_json"])


def test_export_module_exposes_both_functions():
    import notes.export as export_mod

    assert callable(export_mod.to_markdown)
    assert callable(export_mod.to_json)


def test_markdown_accepts_positional_tag_argument():
    import notes
    from notes import NoteStore

    store = _filter_store()
    assert notes.to_markdown(store, "work") == notes.to_markdown(store, tag="work")
    assert notes.to_markdown(store, "missing") == ""


def test_json_accepts_positional_tag_argument():
    import notes
    from notes import NoteStore

    store = _filter_store()
    assert notes.to_json(store, "home") == notes.to_json(store, tag="home")
    assert json.loads(notes.to_json(store, "missing")) == []


def test_export_signatures_have_optional_tag_default_none():
    import inspect
    import notes

    for fn in (notes.to_markdown, notes.to_json):
        params = inspect.signature(fn).parameters
        assert list(params)[:2] == ["store", "tag"]
        assert params["tag"].default is None


STATE_PRESERVATION_CASES = [
    ("to_markdown", None),
    ("to_markdown", "work"),
    ("to_markdown", "missing"),
    ("to_markdown", "home"),
    ("to_json", None),
    ("to_json", "work"),
    ("to_json", "missing"),
    ("to_json", "home"),
]


@pytest.mark.parametrize("fn_name,tag", STATE_PRESERVATION_CASES)
def test_export_does_not_mutate_store_state(fn_name, tag):
    import notes

    store = _filter_store()
    before_ids = [n.id for n in store.list()]
    before_notes = list(store.list())
    before_len = len(store)
    before_tags = [n.tags for n in store.list()]
    before_pinned = [n.pinned for n in store.list()]
    before_get = store.get(2)

    getattr(notes, fn_name)(store, tag=tag)

    assert [n.id for n in store.list()] == before_ids
    assert list(store.list()) == before_notes
    assert len(store) == before_len
    assert [n.tags for n in store.list()] == before_tags
    assert [n.pinned for n in store.list()] == before_pinned
    assert store.get(2) == before_get
    added = store.add("After", "export")
    assert added.id == before_len + 1


EMPTY_SINGLE_CASES = [
    ("md_empty", lambda s: __import__("notes").to_markdown(s), ""),
    ("md_empty_tag", lambda s: __import__("notes").to_markdown(s, tag="x"), ""),
    ("md_single_pinned", lambda s: __import__("notes").to_markdown(s),
     "# Pinner\n\npbody\n"),
    ("md_single_tag", lambda s: __import__("notes").to_markdown(s, tag="work"),
     "# Worker\n\nwbody\n"),
    ("md_single_blank_body", lambda s: __import__("notes").to_markdown(s),
     "# Blank\n\n\n"),
]


@pytest.mark.parametrize("name,fn,expected", EMPTY_SINGLE_CASES)
def test_markdown_empty_and_single_boundaries(name, fn, expected):
    from notes import NoteStore

    if name == "md_empty" or name == "md_empty_tag":
        store = NoteStore()
    elif name == "md_single_pinned":
        store = NoteStore()
        store.add("Pinner", "pbody", pinned=True)
    elif name == "md_single_tag":
        store = NoteStore()
        store.add("Worker", "wbody", tags=("work",))
    else:
        store = NoteStore()
        store.add("Blank", "")
    assert fn(store) == expected


JSON_EMPTY_SINGLE_CASES = [
    ("empty", [], None),
    ("empty_tag", [], "x"),
    ("single_plain", [("A", "a", (), False)], None),
    ("single_tags", [("Worker", "wbody", ("work",), True)], "work"),
    ("single_blank_title", [("   ", "body", (), False)], None),
]


@pytest.mark.parametrize("name,specs,tag", JSON_EMPTY_SINGLE_CASES)
def test_json_empty_and_single_boundaries(name, specs, tag):
    import notes
    from notes import NoteStore

    store = NoteStore()
    for title, body, tags, pinned in specs:
        store.add(title, body, tags=tags, pinned=pinned)
    rows = json.loads(notes.to_json(store, tag=tag))
    assert isinstance(rows, list)
    assert len(rows) == len(specs)
    if name == "empty_tag":
        assert rows == []
    elif specs:
        (row,) = rows
        assert row["title"] == specs[0][0].strip()
        assert row["body"] == specs[0][1]
        assert row["pinned"] is specs[0][3]
