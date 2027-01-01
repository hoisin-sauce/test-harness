from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## The recurring `find occurs 0x` is a stale-anchor defect, now fixed

v5 got further (the ValueError was fixed, 510 tests passed) but every phase
still failed, and the rejection record shows the real mechanism:

    phase1-repair1  applied=0 rejected=1
      reject: {'path': 'whack26/research/registry.py', 'why': 'find occurs 0x'}
    phase1-repair2  applied=0 rejected=1
      reject: {'path': 'whack26/research/registry.py', 'why': 'find occurs 0x'}

The cached prefix is a snapshot taken at the **start of the phase**, and the
executor's own act edits the file afterwards. Every later repair turn then
searches for text that no longer exists, so it applies nothing and the defect
survives to the next phase. The code even claimed to handle this ("Append the
CURRENT file text to the (small) suffix") but never did.

Fix: `current_files()` extracts `path.py:LINE` frames from the failure hint and
appends the live window (line-45 .. line+65) of each file, marked
"authoritative; use this text for find". It is also appended to the
retry-after-rejection prompt, using the rejected paths.

Verified against the v5 workspace and the real hint:

    hint: whack26/research/pipeline.py:463: in source_catalog
    -> ===== CURRENT whack26/research/pipeline.py lines 418-527 (authoritative ...)
    chars 3118 (~779 tokens), contains 'def source_catalog': True

A stubbed-server run with a forced failing gate shows two repair prompts, each
carrying that window, so the anchor problem is gone by construction.

v5's actual bug, for the record, was `pipeline.source_catalog()` calling itself:

    whack26/research/pipeline.py:463: in source_catalog
    whack26/research/pipeline.py:463: in source_catalog
    E   RecursionError: maximum recursion depth exceeded

`ls1-selfplan-v6` runs with the manifest in both prompts, traceback frames in
the gate output, and live source windows in every repair/retry turn.
"""
p.write_text(s, encoding="utf-8")
print("recorded the stale-anchor fix")
