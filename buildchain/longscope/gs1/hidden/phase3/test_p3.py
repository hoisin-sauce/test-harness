import pytest
from notes.store import NoteStore
from notes.tags import normalize_tag, add_tag, remove_tag, rename_tag, by_tag


def test_tags_hierarchy_rename_and_queries():
    s = NoteStore()
    a = s.add("a")
    b = s.add("b")
    c = s.add("c")
    add_tag(s, a.id, "Work/Urgent")
    add_tag(s, b.id, "Work/Backlog")
    add_tag(s, b.id, "WorkX")
    add_tag(s, c.id, "Home")
    assert by_tag(s, "work") == (a.id, b.id)
    assert by_tag(s, "work/urgent") == (a.id,)
    assert by_tag(s, "work/backlog") == (b.id,)
    assert by_tag(s, "WORK") == (a.id, b.id)
    assert by_tag(s, "hom") == ()
    assert by_tag(s, "missing") == ()
    assert rename_tag(s, "work/urgent", "home") == 1
    assert normalize_tag("home") in s.get(a.id).tags
    assert "work/backlog" in s.get(b.id).tags and "workx" in s.get(b.id).tags
    # prefix boundary: WorkX is unaffected by renaming Work
    assert rename_tag(s, "work", "archive") == 1
    assert "archive/backlog" in s.get(b.id).tags
    assert "workx" in s.get(b.id).tags
    assert by_tag(s, "work") == ()
    assert by_tag(s, "archive") == (b.id,)
    assert by_tag(s, "archive/backlog") == (b.id,)
    assert rename_tag(s, "nope", "other") == 0
    remove_tag(s, b.id, "archive/backlog")
    assert "archive/backlog" not in s.get(b.id).tags


def test_phase3_rename_no_match_and_invalid_inputs():
    from notes import NoteStore
    from notes.tags import add_tag, remove_tag, rename_tag, by_tag
    s = NoteStore(); a = s.add("a"); b = s.add("b")
    add_tag(s, a.id, "Work/Urgent")
    add_tag(s, b.id, "Work/Backlog")
    add_tag(s, b.id, "WorkX")
    assert by_tag(s, "WORK") == (a.id, b.id)
    assert by_tag(s, "missing") == ()
    assert rename_tag(s, "nope", "other") == 0
    assert rename_tag(s, "work", "archive") == 2
    assert "archive/urgent" in s.get(a.id).tags
    assert "archive/backlog" in s.get(b.id).tags
    assert "workx" in s.get(b.id).tags
    assert by_tag(s, "archive") == (a.id, b.id)
    assert by_tag(s, "archive/backlog") == (b.id,)
    with pytest.raises(ValueError):
        by_tag(s, "bad/")
    with pytest.raises(ValueError):
        rename_tag(s, "bad/", "x")
    with pytest.raises(ValueError):
        rename_tag(s, "x", "bad/")
    remove_tag(s, a.id, "archive/urgent")
    assert s.get(a.id).tags == ()


@pytest.mark.parametrize(
    "query,expected_keys",
    [
        ("work", [1, 2]),
        ("WORK/URGENT", [1]),
        ("work/urgent/deep", [1]),
        ("work/backlog", [2]),
        ("workx", [2]),
        ("home", [3]),
        ("missing", []),
        ("work/back", []),
    ],
)
def test_phase3_by_tag_matrix(query, expected_keys):
    from notes import NoteStore
    from notes.tags import add_tag, by_tag
    s = NoteStore()
    a = s.add("a"); b = s.add("b"); c = s.add("c"); d = s.add("d")
    ids = {1: a.id, 2: b.id, 3: c.id, 4: d.id}
    add_tag(s, a.id, "Work/Urgent")
    add_tag(s, a.id, "Work/Urgent/Deep")
    add_tag(s, b.id, "Work/Backlog")
    add_tag(s, b.id, "WorkX")
    add_tag(s, c.id, "Home")
    assert by_tag(s, query) == tuple(ids[k] for k in expected_keys)


@pytest.mark.parametrize(
    "tags_per_note,old,new,expected_count,expected_sets",
    [
        ([["work"]], "work", "archive", 1, [{"archive"}]),
        ([["work/a"], ["work/b", "workx"]], "work", "archive", 2,
         [{"archive/a"}, {"archive/b", "workx"}]),
        ([["work/a/b"]], "work/a", "home", 1, [{"home/b"}]),
        ([["home"], ["work/a"]], "work", "home", 1, [{"home"}, {"home/a"}]),
        ([["work", "archive"]], "work", "archive", 1, [{"archive"}]),
        ([["workx/a"], ["work"]], "work", "z", 1, [{"workx/a"}, {"z"}]),
        ([["a/b/c"]], "a/b", "a", 1, [{"a/c"}]),
        ([["work/a"]], " WORK ", " Archive ", 1, [{"archive/a"}]),
    ],
)
def test_phase3_rename_matrix(tags_per_note, old, new, expected_count, expected_sets):
    from notes import NoteStore
    from notes.tags import add_tag, rename_tag
    s = NoteStore()
    notes = [s.add(f"n{i}") for i in range(len(tags_per_note))]
    for note, tags in zip(notes, tags_per_note):
        for tag in tags:
            add_tag(s, note.id, tag)
    assert rename_tag(s, old, new) == expected_count
    for note, expected in zip(notes, expected_sets):
        assert set(s.get(note.id).tags) == expected


@pytest.mark.parametrize(
    "case",
    ["by_tag_bad", "by_tag_slash", "rename_bad_old", "rename_bad_new"],
)
def test_phase3_invalid_tags_preserve_state(case):
    from notes import NoteStore
    from notes.tags import add_tag, by_tag, rename_tag
    s = NoteStore()
    a = s.add("a"); b = s.add("b")
    add_tag(s, a.id, "Work/Urgent")
    add_tag(s, b.id, "Home")
    before_a = s.get(a.id)
    before_b = s.get(b.id)
    if case == "by_tag_bad":
        with pytest.raises(ValueError):
            by_tag(s, "bad/")
    elif case == "by_tag_slash":
        with pytest.raises(ValueError):
            by_tag(s, "/")
    elif case == "rename_bad_old":
        with pytest.raises(ValueError):
            rename_tag(s, "bad/", "x")
    else:
        with pytest.raises(ValueError):
            rename_tag(s, "work", "bad/")
    assert s.get(a.id) == before_a and s.get(b.id) == before_b
    assert by_tag(s, "work") == (a.id,)
