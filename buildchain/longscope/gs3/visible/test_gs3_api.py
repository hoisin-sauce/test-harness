from notes import NoteStore
from notes.batch import apply_batch
from notes.snapshot import snapshot, restore, diff_snapshots
from notes.merge import merge_snapshots
def test_gs3_smoke():
    s=NoteStore(); s.add("A","x")
    ids=apply_batch(s,[{"op":"add","title":"B","body":"y"},{"op":"update","id":1,"body":"z"}])
    assert len(ids)==2 and s.get(2).title=="B"
    snap=snapshot(s); s2=NoteStore(); restore(s2,snap); assert snapshot(s2)==snap
    assert diff_snapshots(snap,snap)=={"added":[],"removed":[],"changed":[]}
    m=merge_snapshots(snap,snap,snap); assert m["conflicts"]==[]
