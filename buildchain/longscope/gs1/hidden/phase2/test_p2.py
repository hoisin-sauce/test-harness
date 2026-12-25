import pytest
from notes.store import NoteStore
from notes.tags import normalize_tag, add_tag, remove_tag


def test_tag_normalization_and_membership():
    assert normalize_tag("A/B") == "a/b"
    assert normalize_tag("Work / Urgent") == "work/urgent"
    for bad in ("", "/", "a//b", "  ", "A/B/"):
        with pytest.raises(ValueError):
            normalize_tag(bad)
    s = NoteStore()
    a = s.add("a")
    b = s.add("b")
    c = s.add("c")
    add_tag(s, a.id, "Work/Urgent")
    add_tag(s, a.id, "Work/Urgent")  # idempotent
    add_tag(s, b.id, "Work/Backlog")
    add_tag(s, b.id, "WorkX")
    add_tag(s, c.id, "Home")
    assert s.get(a.id).tags == ("work/urgent",)
    assert "work/backlog" in s.get(b.id).tags and "workx" in s.get(b.id).tags
    remove_tag(s, a.id, "work/urgent")
    assert s.get(a.id).tags == ()
    remove_tag(s, a.id, "work/urgent")  # idempotent no raise
    assert s.get(a.id).tags == ()
    before_tags = s.get(b.id).tags
    remove_tag(s, b.id, "missing")
    assert s.get(b.id).tags == before_tags
    remove_tag(s, b.id, "work/backlog")
    assert "work/backlog" not in s.get(b.id).tags
    with pytest.raises(ValueError):
        add_tag(s, 999, "x")
    with pytest.raises(ValueError):
        remove_tag(s, 999, "x")


def test_phase2_tag_edges_and_state_transitions():
    from notes import NoteStore
    from notes.tags import normalize_tag, add_tag, remove_tag
    for bad in (None, "", " ", "/", "a//b", "A/B/", " /a"):
        with pytest.raises(ValueError):
            normalize_tag(bad)
    s = NoteStore(); a = s.add("a")
    with pytest.raises(ValueError):
        add_tag(s, 999, "x")
    with pytest.raises(ValueError):
        remove_tag(s, 999, "x")
    with pytest.raises(ValueError):
        add_tag(s, a.id, "bad/")
    add_tag(s, a.id, " Work / Urgent ")
    assert s.get(a.id).tags == ("work/urgent",)
    add_tag(s, a.id, "work/urgent")
    before = s.get(a.id)
    remove_tag(s, a.id, "missing")
    assert s.get(a.id) == before
    remove_tag(s, a.id, "WORK/URGENT")
    assert s.get(a.id).tags == ()
    b = s.add("b")
    add_tag(s, b.id, "Work/Backlog")
    add_tag(s, b.id, "Work/Backlog")
    assert s.get(b.id).tags == ("work/backlog",)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("A", "a"),
        ("A/B", "a/b"),
        ("Work / Urgent", "work/urgent"),
        (" X / Y / Z ", "x/y/z"),
        ("a/b/c", "a/b/c"),
        ("MiXeD/Case", "mixed/case"),
        ("a /b", "a/b"),
        (" Q ", "q"),
    ],
)
def test_phase2_normalize_valid_matrix(raw, expected):
    from notes.tags import normalize_tag
    assert normalize_tag(raw) == expected
    assert normalize_tag(expected) == expected


@pytest.mark.parametrize(
    "bad",
    ["", " ", "/", "//", "a//b", "A/B/", "/a", "a/ /b"],
)
def test_phase2_normalize_invalid_matrix(bad):
    from notes.tags import normalize_tag
    with pytest.raises(ValueError):
        normalize_tag(bad)


@pytest.mark.parametrize(
    "case",
    [
        "add_normalizes_then_duplicate",
        "add_two_tags",
        "remove_one_keeps_other",
        "remove_missing_preserves_note",
        "remove_case_insensitive",
        "unknown_note_errors",
    ],
)
def test_phase2_add_remove_behaviour(case):
    from notes import NoteStore
    from notes.tags import add_tag, remove_tag
    s = NoteStore()
    a = s.add("a")
    if case == "add_normalizes_then_duplicate":
        add_tag(s, a.id, " Work / Urgent ")
        first = s.get(a.id)
        add_tag(s, a.id, "work/urgent")
        assert s.get(a.id) == first
        assert s.get(a.id).tags == ("work/urgent",)
    elif case == "add_two_tags":
        add_tag(s, a.id, "Work/Urgent")
        add_tag(s, a.id, "Home")
        tags = s.get(a.id).tags
        assert set(tags) == {"home", "work/urgent"}
        assert len(tags) == 2
        assert s.get(a.id).id == a.id
    elif case == "remove_one_keeps_other":
        add_tag(s, a.id, "work")
        add_tag(s, a.id, "home")
        remove_tag(s, a.id, "WORK")
        assert set(s.get(a.id).tags) == {"home"}
    elif case == "remove_missing_preserves_note":
        add_tag(s, a.id, "work")
        before = s.get(a.id)
        remove_tag(s, a.id, "missing")
        assert s.get(a.id) == before
        assert s.get(a.id).tags == ("work",)
    elif case == "remove_case_insensitive":
        add_tag(s, a.id, "Work/Backlog")
        remove_tag(s, a.id, " work / backlog ")
        assert s.get(a.id).tags == ()
    else:
        b = s.add("b")
        before_a = s.get(a.id)
        with pytest.raises(ValueError):
            add_tag(s, 999, "x")
        with pytest.raises(ValueError):
            remove_tag(s, 999, "x")
        with pytest.raises(ValueError):
            add_tag(s, a.id, "bad/")
        assert s.get(a.id) == before_a
        assert s.get(b.id) == b
        assert len(s) == 2
