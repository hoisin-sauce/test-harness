"""Additional hidden coverage for unseen-tags (appended via a new file)."""
import pytest


ADD_NORMALISATION_CASES = [
    ((), ()),
    (("",), ()),
    (("   ",), ()),
    (("\t\n",), ()),
    (("Work",), ("work",)),
    ((" Work ",), ("work",)),
    (("  URGENT  ",), ("urgent",)),
    (("work", "WORK"), ("work",)),
    (("b", "a"), ("a", "b")),
    (("zeta", "alpha", "middle"), ("alpha", "middle", "zeta")),
    (("alpha", "ALPHA", "Alpha"), ("alpha",)),
    (("home", "work", "home"), ("home", "work")),
    ((" Zeta ", "beta", "alpha"), ("alpha", "beta", "zeta")),
    (("tag-1", "tag_2", "tag 3"), ("tag 3", "tag-1", "tag_2")),
    (("caf\u00e9", "CAF\u00c9"), ("caf\u00e9",)),
    (("A", "a", "B", "b", "A "), ("a", "b")),
    (("  ", "Work", "", " REMOVE "), ("remove", "work")),
    (("urgent", "home", "work"), ("home", "urgent", "work")),
]


@pytest.mark.parametrize("raw_tags,expected", ADD_NORMALISATION_CASES)
def test_add_normalises_tags_sorted_unique(raw_tags, expected):
    from notes import NoteStore

    store = NoteStore()
    note = store.add("Title", "body", tags=raw_tags)
    assert note.tags == expected
    assert isinstance(note.tags, tuple)
    assert store.get(note.id).tags == expected
    assert store.list()[0].tags == expected
    assert store.tags() == expected


FILTER_STORE_ALL = [
    "Pinned Work", "Pinned Home", "Work One", "Home One", "Both",
    "No Tags", "Mixed Case",
]

LIST_FILTER_CASES = [
    (None, FILTER_STORE_ALL),
    ("work", ["Pinned Work", "Work One", "Both", "Mixed Case"]),
    (" WORK ", ["Pinned Work", "Work One", "Both", "Mixed Case"]),
    ("Work", ["Pinned Work", "Work One", "Both", "Mixed Case"]),
    ("home", ["Pinned Home", "Home One", "Both"]),
    ("HOME", ["Pinned Home", "Home One", "Both"]),
    (" Home ", ["Pinned Home", "Home One", "Both"]),
    ("urgent", ["Mixed Case"]),
    (" URGENT\t", ["Mixed Case"]),
    ("mixed", []),
    ("", []),
    ("   ", []),
    ("missing", []),
    ("no", []),
    ("both", []),
    ("work\t", ["Pinned Work", "Work One", "Both", "Mixed Case"]),
]


def _tag_filter_store():
    from notes import NoteStore

    store = NoteStore()
    store.add("Pinned Work", "pw", tags=("work",), pinned=True)      # 1
    store.add("Work One", "w1", tags=("work",))                      # 2
    store.add("Home One", "h1", tags=("home",))                      # 3
    store.add("Both", "wh", tags=("work", "home"))                   # 4
    store.add("Pinned Home", "ph", tags=("home",), pinned=True)      # 5
    store.add("No Tags", "none")                                     # 6
    store.add("Mixed Case", "mc", tags=("Work", " URGENT "))         # 7
    return store


@pytest.mark.parametrize("tag,expected_titles", LIST_FILTER_CASES)
def test_list_filters_by_normalised_tag_case_insensitively(tag, expected_titles):
    store = _tag_filter_store()
    notes = store.list(tag=tag)
    assert [n.title for n in notes] == expected_titles
    assert all(isinstance(n.tags, tuple) for n in notes)


AGGREGATE_CASES = [
    ([], [], ()),
    ([("A", ("Work",))], [], ("work",)),
    ([("A", ()), ("B", ())], [], ()),
    ([("A", ("Work",)), ("B", ("work",))], [], ("work",)),
    ([("A", ("Work",)), ("B", ("home",))], [], ("home", "work")),
    ([("A", ("z", "a")), ("B", ("m", "a"))], [], ("a", "m", "z")),
    ([("A", ("work",)), ("B", ("work",))], [1], ("work",)),
    ([("A", ("work",)), ("B", ("home",))], [1], ("home",)),
    ([("A", ("work",)), ("B", ("home",))], [1, 2], ()),
    ([("A", ("work",)), ("B", ("work",))], [1, 2], ()),
    ([("A", ("Work", "urgent")), ("B", (" Home ",))], [2], ("urgent", "work")),
    ([("A", (" a ", "b")), ("B", ("c", "B"))], [1], ("b", "c")),
]


@pytest.mark.parametrize("specs,deletes,expected", AGGREGATE_CASES)
def test_tags_aggregates_sorted_unique_across_adds_and_deletes(specs, deletes, expected):
    from notes import NoteStore

    store = NoteStore()
    for title, tags in specs:
        store.add(title, tags=tags)
    for note_id in deletes:
        assert store.delete(note_id) is True
    result = store.tags()
    assert result == expected
    assert isinstance(result, tuple)
    assert store.tags() == expected


def _search_store():
    from notes import NoteStore

    store = NoteStore()
    store.add("Pinned Alpha", "hello world", tags=("work",), pinned=True)  # 1
    store.add("Beta", "HELLO there", tags=("home",))                       # 2
    store.add("Gamma", "quarterly report", tags=("work", "home"))          # 3
    store.add("Delta", "hello\nsecond line", tags=("urgent",), pinned=True)  # 4
    store.add("UPPER Title", "mixed Case", tags=(" Work ", "URGENT"))      # 5
    store.add("No match title", "nothing here")                            # 6
    return store


SEARCH_CASES = [
    ("hello", None, ["Pinned Alpha", "Delta", "Beta"]),
    ("HELLO", None, ["Pinned Alpha", "Delta", "Beta"]),
    ("hello", "work", ["Pinned Alpha"]),
    ("hello", " WORK ", ["Pinned Alpha"]),
    ("hello", "home", ["Beta"]),
    ("hello", "urgent", ["Delta"]),
    ("hello", "", []),
    ("hello", "missing", []),
    ("", None, ["Pinned Alpha", "Delta", "Beta", "Gamma",
                "UPPER Title", "No match title"]),
    ("", "work", ["Pinned Alpha", "Gamma", "UPPER Title"]),
    ("   ", "home", ["Beta", "Gamma"]),
    ("   ", "urgent", ["Delta", "UPPER Title"]),
    ("UPPER", None, ["UPPER Title"]),
    ("upper", "work", ["UPPER Title"]),
    ("title", None, ["UPPER Title", "No match title"]),
    ("case", "urgent", ["UPPER Title"]),
    ("second line", None, ["Delta"]),
    ("line", None, ["Delta"]),
    ("nothing", "home", []),
    ("quarterly", "WORK", ["Gamma"]),
]


@pytest.mark.parametrize("query,tag,expected_titles", SEARCH_CASES)
def test_search_notes_query_and_tag_combinations(query, tag, expected_titles):
    from notes import search_notes

    store = _search_store()
    result = search_notes(store, query, tag=tag)
    assert isinstance(result, list)
    assert [n.title for n in result] == expected_titles


def _persist_store():
    from notes import NoteStore

    return NoteStore()


PERSISTENCE_CASES = [
    ([("add", "One", ("Work",)), ("delete", 1)], ()),
    ([("add", "One", ("Work",)), ("delete", 1), ("add", "Two", ("work",))],
     ("work",)),
    ([("add", "One", ("Work",)), ("add", "Two", ("Home",)), ("delete", 1)],
     ("home",)),
    ([("add", "One", ("Work",)), ("add", "Two", ("Home",)),
      ("delete", 2), ("add", "Three", ("home",))], ("home", "work")),
    ([("add", "One", ("Work",)), ("delete", 99)], ("work",)),
    ([("add", "One", ("Work",)), ("add", "Two", ("home",)),
      ("delete", 1), ("delete", 2)], ()),
    ([("add", "One", ("Work", "urgent")), ("delete", 1),
      ("add", "Two", (" Home ",))], ("home",)),
    ([("add", "One", ("Alpha", "beta")), ("add", "Two", ("WORK",)),
      ("delete", 1)], ("work",)),
]


@pytest.mark.parametrize("ops,expected", PERSISTENCE_CASES)
def test_tag_state_persists_correctly_across_delete_and_readd(ops, expected):
    store = _persist_store()
    for op in ops:
        if op[0] == "add":
            _, title, tags = op
            store.add(title, tags=tags)
        else:
            _, note_id = op
            deleted = store.delete(note_id)
            if note_id == 99:
                assert deleted is False
            else:
                assert deleted is True
    assert store.tags() == expected
    for tag in expected:
        assert store.list(tag=tag.upper()) == [
            n for n in store.list() if tag in n.tags]


PINNED_ORDER_CASES = [
    (False, False, ["A", "B"]),
    (True, False, ["A", "B"]),
    (False, True, ["B", "A"]),
    (True, True, ["A", "B"]),
]


@pytest.mark.parametrize("pinned_a,pinned_b,expected_titles", PINNED_ORDER_CASES)
def test_pinned_first_ordering_is_preserved(pinned_a, pinned_b, expected_titles):
    from notes import NoteStore

    store = NoteStore()
    a = store.add("A", tags=("work",), pinned=pinned_a)
    b = store.add("B", tags=("work",), pinned=pinned_b)
    assert [n.title for n in store.list()] == expected_titles
    assert [n.title for n in store.list(tag="WORK")] == expected_titles
    assert {a.id, b.id} == {1, 2}


def test_len_get_delete_and_monotonic_ids():
    from notes import NoteStore

    store = NoteStore()
    a = store.add("A", "body", tags=("x",))
    b = store.add("B", "body")
    assert len(store) == 2
    assert store.get(a.id) == a
    assert store.get(str(a.id)) == a
    assert store.get(999) is None
    assert store.delete(a.id) is True
    assert store.delete(a.id) is False
    assert len(store) == 1
    assert [n.id for n in store.list()] == [b.id]
    c = store.add("C", "body")
    assert c.id == 3
    assert len(store) == 2


def test_list_returns_independent_list_not_internal_storage():
    from notes import NoteStore

    store = NoteStore()
    a = store.add("A", tags=("work",))
    listed = store.list()
    listed.clear()
    assert store.list() == [a]
    assert len(store) == 1


def test_add_returns_note_dataclass_with_expected_fields():
    from notes import Note, NoteStore

    store = NoteStore()
    note = store.add("  Title  ", "Body", tags=(" Work ",), pinned=True)
    assert isinstance(note, Note)
    assert note.id == 1
    assert note.title == "Title"
    assert note.body == "Body"
    assert note.tags == ("work",)
    assert note.pinned is True


@pytest.mark.parametrize("raw_title,expected_title", [
    ("  padded  ", "padded"),
    ("\tTabbed\n", "Tabbed"),
    ("   ", ""),
])
def test_title_is_stripped_with_tag_normalisation(raw_title, expected_title):
    from notes import NoteStore

    store = NoteStore()
    note = store.add(raw_title, tags=("Mixed",))
    assert note.title == expected_title
    assert note.tags == ("mixed",)
    assert [n.id for n in store.list(tag="MIXED")] == [note.id]


@pytest.mark.parametrize("body", ["", "line1\nline2", "  keep  "])
def test_body_is_preserved_verbatim(body):
    from notes import NoteStore

    store = NoteStore()
    note = store.add("Title", body, tags=("Work",))
    assert note.body == body
    assert store.get(note.id).body == body
    assert store.list(tag="WORK")[0].body == body


@pytest.mark.parametrize("pinned", [False, True])
def test_search_returns_store_order_with_pinned_notes(pinned):
    from notes import NoteStore, search_notes

    store = NoteStore()
    store.add("First", "shared term", tags=("work",))
    second = store.add("Second", "shared term", tags=("work",), pinned=pinned)
    store.add("Third", "shared term", tags=("home",))
    result = search_notes(store, "shared", tag="WORK")
    expected_ids = [second.id, 1] if pinned else [1, second.id]
    assert [n.id for n in result] == expected_ids


def test_search_matches_title_with_unicode_and_normalised_tag():
    from notes import NoteStore, search_notes

    store = NoteStore()
    note = store.add("Caf\u00e9 Notes", "plain body", tags=("Caf\u00e9",))
    other = store.add("Tea Notes", "plain body", tags=("tea",))
    assert [n.id for n in search_notes(store, "caf\u00e9", tag=" CAF\u00c9 ")] == [note.id]
    assert [n.id for n in search_notes(store, "CAF\u00c9")] == [note.id]
    assert [n.id for n in search_notes(store, "notes", tag="TEA")] == [other.id]


def test_search_blank_title_still_matches_body_with_tag():
    from notes import NoteStore, search_notes

    store = NoteStore()
    note = store.add("   ", "searchable body", tags=(" Work ",))
    assert note.title == ""
    result = search_notes(store, "SEARCHABLE", tag="WORK")
    assert [n.id for n in result] == [note.id]


def test_search_body_multiline_query_with_normalised_tag():
    from notes import NoteStore, search_notes

    store = NoteStore()
    note = store.add("Note", "line one\nsecond line", tags=("Multi",))
    assert [n.id for n in search_notes(store, "line one\nsecond", tag="MULTI")] == [note.id]
    assert search_notes(store, "line one\nsecond", tag="multi ") == [note]


def test_search_empty_tag_filters_out_untagged_only_notes():
    from notes import NoteStore, search_notes

    store = NoteStore()
    store.add("Tagged", "text", tags=("work",))
    store.add("Untagged", "text")
    assert search_notes(store, "", tag="") == []
    assert search_notes(store, "text", tag="   ") == []


def test_tags_ignores_blank_only_and_whitespace_entries():
    from notes import NoteStore

    store = NoteStore()
    store.add("A", tags=("   ", "\t", ""))
    store.add("B", tags=(" Work ", "WORK", "urgent"))
    assert store.tags() == ("urgent", "work")
    assert store.list(tag="") == []
    assert [n.title for n in store.list(tag="WORK")] == ["B"]


def test_search_notes_equals_store_filtered_subsequence():
    from notes import NoteStore, search_notes

    store = _search_store()
    for query in ("", "hello", "title", "missing"):
        for tag in (None, "work", " HOME ", "urgent", "nope"):
            expected = [
                n.id for n in store.list(tag=tag)
                if not query.strip().lower()
                or query.strip().lower() in f"{n.title}\n{n.body}".lower()
            ]
            assert [n.id for n in search_notes(store, query, tag=tag)] == expected


def test_note_store_tags_method_and_package_exports():
    import inspect
    import notes
    from notes import NoteStore, search_notes

    assert notes.NoteStore is NoteStore
    assert notes.search_notes is search_notes
    assert callable(getattr(NoteStore, "tags", None))
    assert inspect.signature(search_notes).parameters["tag"].default is None
