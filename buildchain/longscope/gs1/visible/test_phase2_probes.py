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
