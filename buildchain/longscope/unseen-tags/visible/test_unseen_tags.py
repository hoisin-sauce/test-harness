from notes import NoteStore, search_notes


def test_tags_are_normalised_and_listed():
    store = NoteStore()
    note = store.add("One", tags=(" Work ", "work", "", "urgent"))
    assert note.tags == ("urgent", "work")
    assert store.tags() == ("urgent", "work")


def test_list_and_search_filter_case_insensitively():
    store = NoteStore()
    a = store.add("Alpha", "hello", tags=("Work",))
    b = store.add("Beta", "hello", tags=("home",))
    assert [n.id for n in store.list(tag="WORK")] == [a.id]
    assert [n.id for n in search_notes(store, "hello", tag="work")] == [a.id]
    assert [n.id for n in search_notes(store, "hello")] == [a.id, b.id]
