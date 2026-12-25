from notes import NoteStore, search_notes, link, backlinks, add_tag, by_tag, update_note, history, to_json, from_json

def test_gs1_smoke():
    s=NoteStore(); a=s.add("A","x"); b=s.add("B","y")
    assert link(s,a.id,b.id) is True
    assert backlinks(s,b.id)==(a.id,)
    add_tag(s,a.id,"Work/Urgent")
    assert by_tag(s,"work")==(a.id,)
    old=update_note(s,a.id,title="A2"); assert len(history(s,a.id))>=1
    data=to_json(s); s2=from_json(data); assert s2.get(a.id).title=="A2"
