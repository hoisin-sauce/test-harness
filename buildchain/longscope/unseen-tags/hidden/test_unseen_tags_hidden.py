from notes import NoteStore, search_notes


def test_tag_listing_deduplicates_across_notes():
    store = NoteStore()
    store.add("A", tags=("Work", "urgent"))
    store.add("B", tags=("work", "home"))
    assert store.tags() == ("home", "urgent", "work")


def test_search_tag_matches_normalised_store_tags():
    store = NoteStore()
    work = store.add("Report", "quarterly numbers", tags=(" Work ",))
    store.add("Recipe", "quarterly dinner", tags=("home",))
    assert [n.id for n in search_notes(store, "quarterly", tag="WORK")] == [work.id]
    assert [n.id for n in search_notes(store, "quarterly", tag="home")] == [2]


def test_add_normalises_sorted_unique_tags_and_list_filters_normally():
    store = NoteStore()
    note = store.add("One", "body",
                     tags=(" Zeta ", "alpha", "ALPHA", "", "   ", "beta"))
    assert note.tags == ("alpha", "beta", "zeta")
    assert store.add("Two", "body").tags == ()
    assert store.tags() == ("alpha", "beta", "zeta")
    assert [n.id for n in store.list(tag=" ALPHA ")] == [note.id]
    assert [n.id for n in store.list(tag="missing")] == []
    assert store.list() == store.list(tag=None)


def test_search_uses_store_filtering_for_empty_and_mixed_tags():
    store = NoteStore()
    a = store.add("Alpha", "hello", tags=("Work",))
    b = store.add("Beta", "hello", tags=("home",))
    c = store.add("Gamma", "hello", tags=("work", "home"))
    assert [n.id for n in search_notes(store, "hello")] == [a.id, b.id, c.id]
    assert [n.id for n in search_notes(store, "hello", tag="WORK")] == [a.id, c.id]
    assert [n.id for n in search_notes(store, "HELLO", tag="home")] == [b.id, c.id]
    assert search_notes(store, "nope") == []
