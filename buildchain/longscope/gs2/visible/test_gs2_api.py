from notes import NoteStore
from notes.query import filter_notes, sort_notes
from notes.pages import page_notes
from notes.audit import record_event, verify_chain
def test_gs2_smoke():
    s=NoteStore(); a=s.add("A","hello",tags=("work",)); s.add("B","world")
    assert [n.id for n in filter_notes(s.list(),"tag:work")]==[a.id]
    page,cur=page_notes(s,limit=1); assert len(page)==1
    assert record_event(s,"seed",{"n":1})==1 and verify_chain(s)
