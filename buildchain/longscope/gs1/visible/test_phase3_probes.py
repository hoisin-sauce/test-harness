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
